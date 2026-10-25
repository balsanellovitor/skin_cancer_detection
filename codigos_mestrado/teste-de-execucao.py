"""
Benchmark do Pipeline — Estimativa de tempo antes de rodar tudo
================================================================
Roda 1 experimento x 1 modelo x TODAS as 18 pipelines x 1 fold
e extrapola o tempo total para a configuração completa.

Como usar:
    python3 benchmark.py

Ao final, imprime:
  - Tempo real medido por pipeline/estratégia/classificador
  - Breakdown: K-Means vs seleção vs treino do clf
  - Estimativa extrapolada para o pipeline completo (7 exp x 6 modelos)
  - Identificação do gargalo principal
"""

import os
import time
import warnings
import numpy as np

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURAÇÃO
# =============================================================================

FEATURE_BASE_FOLDER = "/home/vitorgabriel/Mestrado/skin_cancer_detection/codigos_mestrado/features/"

BENCHMARK_EXPERIMENT = {
    "classe_1": ["CCE", "BCC"],
    "classe_0": ["ACK", "SEK", "NEV", "MEL"],
}
BENCHMARK_MODEL = "swin"

CLASSIFIERS = {
    "SVM": SVC(probability=True, random_state=42),
    "KNN": KNeighborsClassifier(),
    "MLP": MLPClassifier(random_state=42, max_iter=500),
}

WEIGHTED_ALPHA_BETA = [
    (1.0, 0.0),
    (0.8, 0.2),
    (0.5, 0.5),
    (0.2, 0.8),
    (0.0, 1.0),
]

ADAPTIVE_BORDER_THRESH = 0.30

# 18 pipelines — versão completa
PIPELINES = [
    ("none",        None,   {}),
    ("closest",     "min",  {}),
    ("farthest",    "min",  {}),
    ("random",      "min",  {}),
    ("medoid",      "min",  {}),
    ("borderline",  "min",  {}),
    ("adaptive",    "min",  {}),
    *[("weighted",  "min",  {"alpha": a, "beta": b})
      for a, b in WEIGHTED_ALPHA_BETA],
    ("closest",     78,     {}),
    ("closest",     100,    {}),
    ("closest",     159,    {}),
    ("adaptive",    78,     {}),
    ("adaptive",    100,    {}),
    ("adaptive",    159,    {}),
]

# Escopo real para extrapolação
N_EXPERIMENTS_REAL = 7
N_MODELS_REAL      = 6
N_FOLDS_REAL       = 5
N_FOLDS_BENCH      = 1

RANDOM_STATE   = 42
KMEANS_N_INIT  = 3

# =============================================================================
# ANSI
# =============================================================================

class C:
    RESET   = "\033[0m"; BOLD    = "\033[1m"
    WHITE   = "\033[97m"; CYAN   = "\033[96m"; GREEN   = "\033[92m"
    YELLOW  = "\033[93m"; RED    = "\033[91m"; GRAY    = "\033[90m"
    BLUE    = "\033[94m"; MAGENTA= "\033[95m"
    BG_BLUE = "\033[44m"; BG_GREEN= "\033[42m"; BG_CYAN= "\033[46m"

def hr(c="─", color=C.GRAY):
    return f"{color}{c*72}{C.RESET}"

def fmt_time(s):
    if s < 60:   return f"{s:.1f}s"
    if s < 3600: return f"{s/60:.1f}min"
    return f"{s/3600:.1f}h"

def pipe_label(strategy, target, extra):
    if strategy == "none":
        return "unbalanced"
    tgt = "min" if target == "min" else str(target)
    if strategy == "weighted":
        a = extra.get("alpha", 0.5)
        b = extra.get("beta",  0.5)
        return f"kmeans_weighted_a{a:.1f}_b{b:.1f}_{tgt}"
    return f"kmeans_{strategy}_{tgt}"

# =============================================================================
# Carregamento
# =============================================================================

def load_features(feature_folder, class_groups):
    X, y, stats = [], [], {}
    folder_name = os.path.basename(feature_folder)
    for class_name, label in class_groups.items():
        fp = os.path.join(feature_folder, f"{class_name}_features_{folder_name}.npy")
        lp = os.path.join(feature_folder, f"{class_name}_labels_{folder_name}.npy")
        if not (os.path.exists(fp) and os.path.exists(lp)):
            print(f"  {C.YELLOW}[AVISO]{C.RESET} '{class_name}' não encontrado, pulando.")
            continue
        features = np.load(fp)
        stats[class_name] = len(features)
        X.extend(features)
        y.extend([label] * len(features))
    return np.array(X), np.array(y), stats

# =============================================================================
# Normalização
# =============================================================================

def fit_normalizer(X):
    mean = X.mean(axis=0); std = X.std(axis=0) + 1e-8
    Xz = (X - mean) / std
    scaler = MinMaxScaler().fit(Xz)
    return mean, std, scaler

def apply_normalizer(X, mean, std, scaler):
    return scaler.transform((X - mean) / std)

# =============================================================================
# Cache de clustering
# =============================================================================

class ClusterCache:
    def __init__(self):
        self._cache = {}
        self.hits = 0
        self.misses = 0

    def get(self, X_cls, cls_label, n_clusters):
        key = (cls_label, n_clusters)
        if key in self._cache:
            self.hits += 1
            return self._cache[key]
        self.misses += 1
        km = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE,
                    n_init=KMEANS_N_INIT)
        labels  = km.fit_predict(X_cls)
        centers = km.cluster_centers_
        self._cache[key] = (labels, centers)
        return labels, centers

# =============================================================================
# Funções de seleção
# =============================================================================

def _dist_to_other(X_cls, idx, X_other):
    pts = X_cls[idx]
    return np.min(
        np.linalg.norm(pts[:, None, :] - X_other[None, :, :], axis=2), axis=1
    )

def _select_closest(X_cls, idx, center, **_):
    return idx[np.argmin(np.linalg.norm(X_cls[idx] - center, axis=1))]

def _select_farthest(X_cls, idx, center, **_):
    return idx[np.argmax(np.linalg.norm(X_cls[idx] - center, axis=1))]

def _select_random(X_cls, idx, rng, **_):
    return rng.choice(idx)

def _select_medoid(X_cls, idx, **_):
    pts = X_cls[idx]
    return idx[np.argmin(
        np.sum(np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2), axis=1)
    )]

def _select_borderline(X_cls, idx, X_other, **_):
    if X_other is None or len(X_other) == 0:
        return idx[0]
    return idx[np.argmin(_dist_to_other(X_cls, idx, X_other))]

def _select_adaptive(X_cls, idx, center, X_other, all_inter_thresh, **_):
    if X_other is None or len(X_other) == 0:
        return _select_closest(X_cls, idx, center)
    inter_dist = _dist_to_other(X_cls, idx, X_other)
    frac = int(np.sum(inter_dist < all_inter_thresh)) / max(len(idx), 1)
    if frac >= ADAPTIVE_BORDER_THRESH:
        return idx[np.argmin(inter_dist)]
    return idx[np.argmin(np.linalg.norm(X_cls[idx] - center, axis=1))]

def _select_weighted(X_cls, idx, center, X_other, alpha, beta, **_):
    dist_intra = np.linalg.norm(X_cls[idx] - center, axis=1)
    if X_other is not None and len(X_other) > 0 and beta > 0:
        inv_inter = 1.0 / (_dist_to_other(X_cls, idx, X_other) + 1e-8)
    else:
        inv_inter = np.zeros(len(idx))
    def _norm(v):
        r = v.max() - v.min()
        return (v - v.min()) / r if r > 1e-10 else np.zeros_like(v)
    return idx[np.argmin(alpha * _norm(dist_intra) + beta * _norm(inv_inter))]

SELECTION_FNS = {
    "closest":    _select_closest,
    "farthest":   _select_farthest,
    "random":     _select_random,
    "medoid":     _select_medoid,
    "borderline": _select_borderline,
    "adaptive":   _select_adaptive,
    "weighted":   _select_weighted,
}

# =============================================================================
# Balanceamento cronometrado
# =============================================================================

def balance_timed(X, y, target, strategy, cache, extra_params=None, timings=None):
    extra_params = extra_params or {}
    rng          = np.random.default_rng(RANDOM_STATE)
    select_fn    = SELECTION_FNS[strategy]
    unique_cls, counts = np.unique(y, return_counts=True)
    eff_target   = min(target, int(counts.min()))

    X_out, y_out = [], []

    for cls, n_samples in zip(unique_cls, counts):
        X_cls   = X[y == cls]
        y_cls   = y[y == cls]
        X_other = X[y != cls]

        if n_samples <= eff_target:
            X_out.append(X_cls); y_out.append(y_cls)
            continue

        # K-Means (via cache)
        t0 = time.perf_counter()
        cluster_labels, centers = cache.get(X_cls, cls, eff_target)
        if timings is not None:
            timings.setdefault("kmeans", []).append(time.perf_counter() - t0)

        # Pré-cômputo do limiar inter-classe para adaptive
        all_inter_thresh = None
        if strategy == "adaptive":
            t0 = time.perf_counter()
            all_inter = np.min(
                np.linalg.norm(X_cls[:, None, :] - X_other[None, :, :], axis=2),
                axis=1
            )
            all_inter_thresh = np.percentile(all_inter, 25)
            if timings is not None:
                timings.setdefault("adaptive_precomp", []).append(
                    time.perf_counter() - t0
                )

        # Seleção de representantes
        t0 = time.perf_counter()
        selected = []
        for c in range(eff_target):
            idx = np.where(cluster_labels == c)[0]
            if len(idx) == 0:
                continue
            chosen = select_fn(
                X_cls=X_cls, idx=idx, center=centers[c], rng=rng,
                X_other=X_other, all_inter_thresh=all_inter_thresh,
                **extra_params,
            )
            selected.append(chosen)
        if timings is not None:
            timings.setdefault("selection", []).append(time.perf_counter() - t0)

        selected = np.array(selected)
        if len(selected) < eff_target:
            remaining = np.setdiff1d(np.arange(n_samples), selected)
            n_extra   = min(eff_target - len(selected), len(remaining))
            extra     = rng.choice(remaining, n_extra, replace=False)
            selected  = np.concatenate([selected, extra])
        elif len(selected) > eff_target:
            selected = rng.choice(selected, eff_target, replace=False)

        X_out.append(X_cls[selected]); y_out.append(y_cls[selected])

    return np.vstack(X_out), np.hstack(y_out)

def resolve_target(target, y_train):
    if target is None:
        return None
    minority = int(np.unique(y_train, return_counts=True)[1].min())
    if target == "min":
        return minority
    return min(int(target), minority)

# =============================================================================
# Benchmark principal
# =============================================================================

def main():
    print(hr("═", C.CYAN))
    print(f"{C.BG_BLUE}{C.BOLD}{C.WHITE}"
          f"  {'BENCHMARK — PIPELINE COMPLETO (18 PIPELINES)':^68}  {C.RESET}")
    print(f"{C.CYAN}  Modelo: {BENCHMARK_MODEL}  |  "
          f"Pipelines: {len(PIPELINES)}  |  Folds: {N_FOLDS_BENCH} (de {N_FOLDS_REAL}){C.RESET}")
    print(hr("═", C.CYAN))

    # Carrega dados
    feature_folder = os.path.join(FEATURE_BASE_FOLDER, BENCHMARK_MODEL)
    class_groups   = {cls: 1 for cls in BENCHMARK_EXPERIMENT["classe_1"]}
    class_groups.update({cls: 0 for cls in BENCHMARK_EXPERIMENT["classe_0"]})

    print(f"\n  Carregando features de: {feature_folder}")
    X, y, stats = load_features(feature_folder, class_groups)

    if X.size == 0:
        print(f"  {C.RED}[ERRO]{C.RESET} Nenhum dado carregado. Verifique os paths.")
        return

    total_samples = sum(stats.values())
    print(f"  {C.CYAN}[DATA]{C.RESET} {len(stats)} classes  "
          f"{total_samples} amostras  dim={X.shape[1]}")
    mx = max(stats.values())
    for cls, n in stats.items():
        bar = "█" * int(n/mx*24) + "░" * (24 - int(n/mx*24))
        print(f"  {C.GRAY}  {cls:<6} {C.GREEN}{bar}{C.RESET} {n:>5}")

    X_tv, X_te, y_tv, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"\n  Split: Treino+Val={len(X_tv)}  Teste={len(X_te)}")

    skf   = StratifiedKFold(n_splits=max(N_FOLDS_REAL, 2),
                            shuffle=True, random_state=RANDOM_STATE)
    folds = list(skf.split(X_tv, y_tv))[:N_FOLDS_BENCH]

    # Um cache por fold — igual ao pipeline real
    fold_caches = [ClusterCache() for _ in range(N_FOLDS_BENCH)]

    # Cabeçalho da tabela
    print(f"\n{hr()}")
    print(f"  {'Pipeline':<40}  {'Clf':<5}  "
          f"{'KMeans':>7}  {'Select':>7}  {'Treino':>7}  {'Total':>7}")
    print(f"  {C.GRAY}{'.'*72}{C.RESET}")

    results = []

    STRAT_COLORS = {
        "none": C.GRAY, "closest": C.GREEN, "farthest": C.RED,
        "random": C.GRAY, "medoid": C.CYAN, "borderline": C.MAGENTA,
        "adaptive": C.YELLOW, "weighted": C.BLUE,
    }

    for strategy, balance_target, extra in PIPELINES:
        pname = pipe_label(strategy, balance_target, extra)
        sc    = STRAT_COLORS.get(strategy, C.WHITE)

        for clf_name, clf_proto in CLASSIFIERS.items():
            t_kmeans = t_select = t_train = t_total = 0.0

            for fi, (tr_idx, val_idx) in enumerate(folds):
                X_tr, X_val = X_tv[tr_idx], X_tv[val_idx]
                y_tr, y_val = y_tv[tr_idx], y_tv[val_idx]

                mean, std, scaler = fit_normalizer(X_tr)
                X_tr  = apply_normalizer(X_tr,  mean, std, scaler)
                X_val = apply_normalizer(X_val, mean, std, scaler)

                t0      = time.perf_counter()
                timings = {}

                tgt = resolve_target(balance_target, y_tr)
                if strategy != "none" and tgt is not None:
                    X_tr, y_tr = balance_timed(
                        X_tr, y_tr, tgt, strategy,
                        fold_caches[fi], extra, timings
                    )

                t_clf = time.perf_counter()
                clf   = clf_proto.__class__(**clf_proto.get_params())
                clf.fit(X_tr, y_tr)
                t_train += time.perf_counter() - t_clf
                t_total += time.perf_counter() - t0

                t_kmeans += sum(timings.get("kmeans", [0]))
                t_kmeans += sum(timings.get("adaptive_precomp", [0]))
                t_select += sum(timings.get("selection", [0]))

            results.append({
                "pipe":      pname,
                "strategy":  strategy,
                "clf":       clf_name,
                "t_kmeans":  t_kmeans,
                "t_select":  t_select,
                "t_train":   t_train,
                "t_total":   t_total,
            })

            print(f"  {sc}{pname:<40}{C.RESET}  {clf_name:<5}  "
                  f"{fmt_time(t_kmeans):>7}  {fmt_time(t_select):>7}  "
                  f"{fmt_time(t_train):>7}  {fmt_time(t_total):>7}")

    # =========================================================================
    # Análise e extrapolação
    # =========================================================================
    import pandas as pd
    df = pd.DataFrame(results)

    scale_full = N_EXPERIMENTS_REAL * N_MODELS_REAL * (N_FOLDS_REAL + 1) / N_FOLDS_BENCH

    total_bench    = df["t_total"].sum()
    t_kmeans_bench = df["t_kmeans"].sum()
    t_select_bench = df["t_select"].sum()
    t_train_bench  = df["t_train"].sum()
    t_outros       = total_bench - t_kmeans_bench - t_select_bench - t_train_bench
    extrap_full    = total_bench * scale_full
    extrap_one_exp = total_bench * (N_FOLDS_REAL + 1) / N_FOLDS_BENCH

    bottleneck = df.groupby("strategy")["t_total"].sum().sort_values(ascending=False)

    cache_hits   = sum(c.hits   for c in fold_caches)
    cache_misses = sum(c.misses for c in fold_caches)
    cache_total  = cache_hits + cache_misses
    cache_rate   = cache_hits / cache_total * 100 if cache_total else 0

    print(f"\n{hr('═', C.GREEN)}")
    print(f"{C.BG_GREEN}{C.BOLD}{C.WHITE}  {'RESULTADOS DO BENCHMARK':^68}  {C.RESET}")
    print(hr("─"))

    print(f"\n  {C.BOLD}Breakdown de tempo (1 modelo, 1 fold, 18 pipelines, 3 clf):{C.RESET}")
    print(f"  {'Total benchmark':<32}: {C.WHITE}{fmt_time(total_bench)}{C.RESET}")
    pct = lambda v: f"({v/total_bench*100:.1f}%)"
    print(f"  {'  → K-Means + precomp adaptive':<32}: "
          f"{C.CYAN}{fmt_time(t_kmeans_bench)}{C.RESET}  {pct(t_kmeans_bench)}")
    print(f"  {'  → Seleção de representante':<32}: "
          f"{C.CYAN}{fmt_time(t_select_bench)}{C.RESET}  {pct(t_select_bench)}")
    print(f"  {'  → Treino classificador':<32}: "
          f"{C.CYAN}{fmt_time(t_train_bench)}{C.RESET}  {pct(t_train_bench)}")
    print(f"  {'  → Outros (norm, métricas)':<32}: "
          f"{C.GRAY}{fmt_time(t_outros)}{C.RESET}  {pct(t_outros)}")

    print(f"\n  {C.BOLD}Cache de clustering:{C.RESET}")
    print(f"  {C.GREEN}{cache_hits} hits{C.RESET} / {cache_misses} misses  "
          f"({cache_rate:.1f}% de chamadas K-Means evitadas)")

    print(f"\n  {C.BOLD}Tempo por estratégia (acumulado):{C.RESET}")
    max_t = bottleneck.max()
    for strat, t in bottleneck.items():
        bar = "█" * int(t/max_t*30) + "░" * (30 - int(t/max_t*30))
        sc  = STRAT_COLORS.get(strat, C.WHITE)
        pct_str = f"({t/total_bench*100:.1f}%)"
        print(f"  {sc}{strat:<12}{C.RESET}  {bar}  {fmt_time(t):>7}  {C.GRAY}{pct_str}{C.RESET}")

    print(f"\n  {C.BOLD}Extrapolação para o pipeline completo:{C.RESET}")
    print(f"  {'1 experimento, 1 modelo':<42}: "
          f"{C.WHITE}{fmt_time(extrap_one_exp)}{C.RESET}")
    print(f"  {f'{N_EXPERIMENTS_REAL} exp × {N_MODELS_REAL} modelos (pipeline completo)':<42}: ", end="")
    color_ext = C.RED if extrap_full > 28800 else (C.YELLOW if extrap_full > 7200 else C.GREEN)
    print(f"{color_ext}{fmt_time(extrap_full)}{C.RESET}")

    print(f"\n  {C.BOLD}Recomendação:{C.RESET}")
    if extrap_full <= 7200:
        print(f"  {C.GREEN}✓ Pipeline viável na configuração atual (< 2h).{C.RESET}")
    elif extrap_full <= 28800:
        print(f"  {C.YELLOW}⏱ Executável overnight. Rode com:{C.RESET}")
        print(f"  {C.GRAY}  nohup python3 skin_cancer_classification.py > run.log 2>&1 &{C.RESET}")
    else:
        print(f"  {C.RED}✗ Muito longo. Considere reduzir pipelines ou folds.{C.RESET}")
        worst = bottleneck.index[0]
        print(f"  {C.YELLOW}  Maior gargalo: '{worst}' "
              f"({fmt_time(bottleneck.iloc[0])}, "
              f"{bottleneck.iloc[0]/total_bench*100:.1f}% do tempo){C.RESET}")

    print(hr("═", C.GREEN))


if __name__ == "__main__":
    main()