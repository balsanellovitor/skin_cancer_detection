"""
Skin Cancer Classification Pipeline
====================================
Classificação binária de câncer de pele usando features extraídas
por modelos de visão (Swin, ViT, TNT, DeiT, CaiT, DINO).

Estratégias de seleção K-Means implementadas
---------------------------------------------
  closest       → ponto mais próximo do centróide (mais típico)
  farthest      → ponto mais distante do centróide (fronteira do cluster)
  random        → amostra aleatória dentro do cluster (baseline)
  medoid        → ponto real mais central (menor soma de distâncias)
  borderline    → ponto mais próximo da classe oposta
  adaptive      → closest se cluster puro, borderline se misto

Otimizações de performance
-------------------------------------------
  [CACHE]      K-Means calculado uma vez por (classe, n_clusters) por fold,
               reaproveitado entre todas as estratégias.
  [N_INIT]     Reduzido de 10 para 3.
  [PRE-INTER]  Distâncias inter-classe do adaptive calculadas uma única vez
               por classe (fora do loop de clusters), reduzindo de
               n_clusters cálculos para 1 por classe.
  [LOG]        Log de clusters do adaptive desabilitado por padrão.
               Para inspecionar, ative DEBUG_ADAPTIVE_CLUSTERS = True.

Estrutura de saída
------------------
experimentos/
└── <experimento>/
    └── <modelo>/
        ├── unbalanced/
        ├── kmeans_random_min/
        ├── kmeans_closest_min/
        ├── kmeans_adaptive_min/
        │   ├── cv_folds_<clf>.csv
        │   ├── cv_summary_<clf>.txt
        │   ├── roc_curve_<clf>.png
        │   ├── test_metrics_<clf>.csv
        │   └── confusion_matrix_TEST_<clf>.png
        ├── comparison_<clf>.[csv|png]
        ├── strategy_radar_<clf>.png
        └── recall_specificity_tradeoff_<clf>.png
"""

import os
import re
import time
import datetime
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, cohen_kappa_score,
    log_loss, confusion_matrix, roc_curve, auc,
)

warnings.filterwarnings("ignore")


# =============================================================================
# ANSI
# =============================================================================

class C:
    RESET   = "\033[0m";  BOLD    = "\033[1m";  DIM     = "\033[2m"
    WHITE   = "\033[97m"; CYAN    = "\033[96m";  GREEN   = "\033[92m"
    YELLOW  = "\033[93m"; MAGENTA = "\033[95m";  RED     = "\033[91m"
    BLUE    = "\033[94m"; GRAY    = "\033[90m"
    BG_BLUE = "\033[44m"; BG_GREEN= "\033[42m";  BG_CYAN = "\033[46m"
    BG_RED  = "\033[41m"; BG_MAG  = "\033[45m"

def strip_ansi(t: str) -> str:
    return re.sub(r"\033\[[0-9;]*m", "", t)


# =============================================================================
# LOGGER
# =============================================================================

class Logger:
    W = 84

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._f  = open(path, "w", encoding="utf-8")
        self._t0 = time.perf_counter()

    def _elapsed(self) -> str:
        s = int(time.perf_counter() - self._t0)
        return f"{s//3600:02d}:{s%3600//60:02d}:{s%60:02d}"

    def _ts(self) -> str:
        return datetime.datetime.now().strftime("%H:%M:%S")

    def _w(self, raw: str):
        print(raw)
        self._f.write(strip_ansi(raw) + "\n")
        self._f.flush()

    def _hr(self, c: str = "─", color: str = C.GRAY) -> str:
        return f"{color}{c * self.W}{C.RESET}"

    def exp_start(self, n_exp: int, n_models: int, pipelines: list,
                  n_init: int, debug: bool):
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._w(self._hr("═", C.CYAN))
        self._w(f"{C.BG_BLUE}{C.BOLD}{C.WHITE}  {'SKIN CANCER — K-MEANS STRATEGY COMPARISON PIPELINE':^80}  {C.RESET}")
        self._w(f"{C.CYAN}  Experiments: {n_exp}  |  Models: {n_models}  |  "
                f"Pipelines: {len(pipelines)}{C.RESET}")
        self._w(f"{C.GREEN}  [PERF] n_init={n_init}  |  Cache: ATIVO  |  "
                f"Pre-inter: ATIVO  |  "
                f"Debug: {'ATIVO ⚠' if debug else 'off'}{C.RESET}")
        self._w(f"{C.GRAY}  Started: {now}{C.RESET}")
        self._w(self._hr("═", C.CYAN))

    def exp_end(self, total_rows: int, cache_hits: int, cache_misses: int):
        total = cache_hits + cache_misses
        rate  = (cache_hits / total * 100) if total else 0
        self._w(self._hr("═", C.GREEN))
        self._w(f"{C.BG_GREEN}{C.BOLD}{C.WHITE}  {'PIPELINE COMPLETE':^80}  {C.RESET}")
        self._w(f"{C.GREEN}  Total result rows: {total_rows}   "
                f"Wall time: {self._elapsed()}{C.RESET}")
        self._w(f"{C.CYAN}  Cache clustering: {cache_hits} hits / "
                f"{cache_misses} misses  ({rate:.1f}% K-Means evitados){C.RESET}")
        self._w(self._hr("═", C.GREEN))
        self._f.close()

    def experiment_start(self, name: str, idx: int, total: int,
                         classe_1: list, classe_0: list):
        self._w("")
        self._w(self._hr("═", C.MAGENTA))
        self._w(f"{C.BG_MAG}{C.BOLD}{C.WHITE}  EXPERIMENT [{idx}/{total}]  "
                f"{name:<58}  {C.RESET}{C.GRAY}  {self._ts()}{C.RESET}")
        self._w(f"{C.MAGENTA}  Classe 1 (positiva): {C.WHITE}{classe_1}{C.RESET}")
        self._w(f"{C.MAGENTA}  Classe 0 (negativa): {C.WHITE}{classe_0}{C.RESET}")
        self._w(self._hr("═", C.MAGENTA))

    def model_start(self, name: str, idx: int, total: int):
        self._w("")
        self._w(self._hr("─", C.CYAN))
        self._w(f"{C.BOLD}{C.CYAN}  MODEL [{idx}/{total}]  "
                f"{name.upper():<60}{C.RESET}{C.GRAY}  {self._ts()}{C.RESET}")
        self._w(self._hr("─", C.CYAN))

    def data_loaded(self, stats: dict):
        total = sum(stats.values())
        self._w(f"{C.CYAN}  [DATA] {len(stats)} classes  {total} total samples{C.RESET}")
        mx = max(stats.values()) if stats else 1
        for cls, n in stats.items():
            filled = int(n / mx * 28)
            bar    = "█" * filled + "░" * (28 - filled)
            self._w(f"{C.GRAY}         {cls:<6} {C.GREEN}{bar}{C.RESET} {n:>5}")

    def split_info(self, n_tv: int, n_te: int, dist: dict):
        self._w(f"  {C.GRAY}Split:{C.RESET}  Treino+Val={C.WHITE}{n_tv}{C.RESET}  "
                f"Teste={C.WHITE}{n_te}{C.RESET}  Dist={C.GRAY}{dist}{C.RESET}")

    def clf_start(self, clf_name: str):
        self._w("")
        self._w(f"  {C.BOLD}{C.YELLOW}  Classificador: {clf_name:<20}{C.RESET}"
                f"{C.GRAY}  {self._ts()}{C.RESET}")

    def pipeline_start(self, name: str, strategy: str, target, extra: str = ""):
        strat_colors = {
            "closest":    C.GREEN,   "farthest":   C.RED,
            "random":     C.GRAY,    "medoid":     C.CYAN,
            "borderline": C.MAGENTA, "adaptive":   C.YELLOW,
            "weighted":   C.BLUE,    "none":       C.DIM,
        }
        sc  = strat_colors.get(strategy, C.WHITE)
        tgt = str(target) if target is not None else "—"
        self._w(f"    {C.BG_CYAN}{C.BOLD}{C.WHITE}  Pipeline: {name:<36}  "
                f"strategy={sc}{strategy:<10}{C.RESET}"
                f"{C.BG_CYAN}{C.WHITE}  target={tgt:<4}  {extra}  {C.RESET}")

    def fold_progress(self, fold: int, total: int, metrics: dict):
        mcc  = metrics.get("MCC", 0)
        rec  = metrics.get("Recall", 0)
        spe  = metrics.get("Specificity", 0)
        bacc = metrics.get("Balanced_Accuracy", 0)
        mc = C.GREEN if mcc >= 0.5 else (C.YELLOW if mcc >= 0.2 else C.RED)
        rc = C.GREEN if rec >= 0.7 else (C.YELLOW if rec >= 0.4 else C.RED)
        self._w(f"      Fold {C.WHITE}{fold}/{total}{C.RESET}  "
                f"BACC={C.WHITE}{bacc:.4f}{C.RESET}  "
                f"MCC={mc}{mcc:+.4f}{C.RESET}  "
                f"Rec={rc}{rec:.4f}{C.RESET}  "
                f"Spe={C.GRAY}{spe:.4f}{C.RESET}")

    def pipeline_cv_summary(self, pipe_name: str, df_folds: pd.DataFrame):
        bacc = df_folds["Balanced_Accuracy"].mean()
        mcc  = df_folds["MCC"].mean()
        rec  = df_folds["Recall"].mean()
        spe  = df_folds["Specificity"].mean()
        auc_ = df_folds["AUC"].mean()
        mc = C.GREEN if mcc >= 0.5 else (C.YELLOW if mcc >= 0.2 else C.RED)
        rc = C.GREEN if rec >= 0.7 else (C.YELLOW if rec >= 0.4 else C.RED)
        self._w(f"      {C.GRAY}CV [{pipe_name}]:{C.RESET}  "
                f"BACC={C.WHITE}{bacc:.4f}{C.RESET}  "
                f"MCC={mc}{mcc:+.4f}{C.RESET}  "
                f"Rec={rc}{rec:.4f}{C.RESET}  "
                f"Spe={C.GRAY}{spe:.4f}{C.RESET}  "
                f"AUC={C.GRAY}{auc_:.4f}{C.RESET}")

    def balance_info(self, cls_label, n_before: int, n_after: int, strategy: str):
        ratio = n_after / max(n_before, 1) * 100
        color = C.YELLOW if ratio < 30 else (C.GREEN if ratio > 60 else C.WHITE)
        self._w(f"      {C.GRAY}[{strategy:<10}] cls={cls_label}  "
                f"{n_before} → {color}{n_after}{C.RESET}"
                f"{C.GRAY} ({ratio:.0f}% mantido){C.RESET}")

    def adaptive_decision(self, cluster_id: int, n_border: int,
                          total: int, chosen: str):
        """Só chamado quando DEBUG_ADAPTIVE_CLUSTERS = True."""
        pct = n_border / max(total, 1) * 100
        col = C.MAGENTA if chosen == "borderline" else C.GREEN
        self._w(f"      {C.GRAY}  cluster {cluster_id:>3}  "
                f"border={n_border}/{total} ({pct:.0f}%)  "
                f"→ {col}{chosen}{C.RESET}")

    def test_result(self, pipe_name: str, metrics: dict):
        mcc  = metrics.get("MCC", 0)
        rec  = metrics.get("Recall", 0)
        bacc = metrics.get("Balanced_Accuracy", 0)
        spe  = metrics.get("Specificity", 0)
        auc_ = metrics.get("AUC", 0)
        mc = C.GREEN if mcc >= 0.5 else (C.YELLOW if mcc >= 0.2 else C.RED)
        rc = C.GREEN if rec >= 0.7 else (C.YELLOW if rec >= 0.4 else C.RED)
        self._w(f"      {C.BOLD}TEST [{pipe_name}]{C.RESET}  "
                f"BACC={C.WHITE}{bacc:.4f}{C.RESET}  "
                f"MCC={mc}{mcc:+.4f}{C.RESET}  "
                f"Rec={rc}{rec:.4f}{C.RESET}  "
                f"Spe={C.GRAY}{spe:.4f}{C.RESET}  "
                f"AUC={C.GRAY}{auc_:.4f}{C.RESET}")

    def comparison_table(self, clf_name: str, model: str, results: dict):
        self._w("")
        self._w(f"  {C.BOLD}{C.CYAN}Comparativo — {clf_name} ({model}){C.RESET}")
        self._w(f"  {C.GRAY}{'-'*86}{C.RESET}")
        hdr = (f"  {'Pipeline':<38} {'BACC':>7}  {'MCC':>7}  "
               f"{'Recall':>7}  {'Specif':>7}  {'AUC':>7}  {'F1':>7}")
        self._w(f"{C.GRAY}{hdr}{C.RESET}")
        self._w(f"  {C.GRAY}{'.'*86}{C.RESET}")
        best_bacc = max(results, key=lambda k: results[k].get("Balanced_Accuracy", 0))
        best_rec  = max(results, key=lambda k: results[k].get("Recall", 0))
        for pipe_name, m in results.items():
            bacc = m.get("Balanced_Accuracy", 0)
            mcc  = m.get("MCC", 0)
            rec  = m.get("Recall", 0)
            spe  = m.get("Specificity", 0)
            auc_ = m.get("AUC", 0)
            f1   = m.get("F1_Score", 0)
            mc   = C.GREEN if mcc >= 0.5 else (C.YELLOW if mcc >= 0.2 else C.RED)
            rc   = C.GREEN if rec >= 0.7 else (C.YELLOW if rec >= 0.4 else C.RED)
            tags = ""
            if pipe_name == best_bacc: tags += f"{C.GREEN}★B{C.RESET}"
            if pipe_name == best_rec:  tags += f"{C.YELLOW}★R{C.RESET}"
            self._w(f"  {C.WHITE}{pipe_name:<38}{C.RESET} {tags:<4}"
                    f"{C.WHITE}{bacc:>7.4f}{C.RESET}  "
                    f"{mc}{mcc:>+7.4f}{C.RESET}  "
                    f"{rc}{rec:>7.4f}{C.RESET}  "
                    f"{C.GRAY}{spe:>7.4f}{C.RESET}  "
                    f"{C.GRAY}{auc_:>7.4f}{C.RESET}  "
                    f"{C.GRAY}{f1:>7.4f}{C.RESET}")
        self._w(f"  {C.GRAY}{'-'*86}{C.RESET}")
        self._w("")

    def plot_saved(self, p: str): self._w(f"  {C.BLUE}[PLOT]{C.RESET} {C.DIM}{p}{C.RESET}")
    def save(self, p: str):       self._w(f"  {C.GREEN}[SAVE]{C.RESET} {C.DIM}{p}{C.RESET}")
    def info(self, m: str):       self._w(f"  {C.GRAY}[INFO]{C.RESET} {m}")
    def warn(self, m: str):       self._w(f"  {C.YELLOW}[WARN]{C.RESET} {m}")
    def skip(self, m: str):       self._w(f"  {C.DIM}[SKIP]{C.RESET} {C.GRAY}{m}{C.RESET}")


# =============================================================================
# Configurações
# =============================================================================

FEATURE_BASE_FOLDER = "/home/vitorgabriel/Mestrado/skin_cancer_detection/codigos_mestrado/features/"
EXPERIMENTS_ROOT    = "/home/vitorgabriel/Mestrado/skin_cancer_detection/experimentos_fluo/"

MODELS = ["swin", "vit", "tnt", "deit", "cait", "dino"]

EXPERIMENT_CLASSES = {
    "1 - cancer x n-cancer":             (["CCE", "BCC", "MEL"], ["ACK", "SEK", "NEV"]),
    "2 - carcinoma x n-carcinoma":       (["CCE", "BCC"],        ["ACK", "SEK", "NEV", "MEL"]),
    "3 - carcinoma x ack":               (["CCE", "BCC"],        ["ACK"]),
    "4 - carcinomas x keratosis":        (["CCE", "BCC"],        ["ACK", "SEK"]),
    "5 - melanoma x nev":                (["MEL"],               ["NEV"]),
    "6 - seborreic_keratosis x melanoma":(["MEL"],               ["SEK"]),
    "7 - melanoma x nev_sek":            (["MEL"],               ["SEK", "NEV"]),
}

CLASSIFIERS = {
    "SVM": SVC(probability=True, random_state=42),
    "KNN": KNeighborsClassifier(),
    "MLP": MLPClassifier(random_state=42, max_iter=500),
}

ADAPTIVE_BORDER_THRESH = 0.30
KMEANS_N_INIT          = 3

# =============================================================================
# FLAG DE DEBUG
# Quando True: imprime decisão por cluster do adaptive (lento — só para testes)
# Quando False: silencioso (padrão para execução completa)
# =============================================================================
DEBUG_ADAPTIVE_CLUSTERS = False

PIPELINES = [
    ("none",     None,  {}),   # baseline sem balanceamento
    ("random",   "min", {}),   # sub-amostragem aleatória (baseline de balanceamento)
    ("closest",  "min", {}),   # K-Means clássico (proposta original)
    ("adaptive", "min", {}),   # K-Means adaptativo (contribuição nova)
]

N_FOLDS      = 5
RANDOM_STATE = 42
TEST_SIZE    = 0.2


# =============================================================================
# Carregamento de dados
# =============================================================================

def load_features(feature_folder: str, class_groups: dict,
                  logger: Logger) -> tuple[np.ndarray, np.ndarray]:
    X, y        = [], []
    folder_name = os.path.basename(feature_folder)
    stats       = {}
    for class_name, label in class_groups.items():
        feat_path  = os.path.join(feature_folder,
                                  f"{class_name}_features_{folder_name}.npy")
        label_path = os.path.join(feature_folder,
                                  f"{class_name}_labels_{folder_name}.npy")
        if not (os.path.exists(feat_path) and os.path.exists(label_path)):
            logger.warn(f"Arquivos não encontrados para '{class_name}'. Pulando.")
            continue
        features = np.load(feat_path)
        stats[class_name] = len(features)
        X.extend(features)
        y.extend([label] * len(features))
    if stats:
        logger.data_loaded(stats)
    return np.array(X), np.array(y)


# =============================================================================
# Normalização
# =============================================================================

def fit_normalizer(X_train: np.ndarray) -> tuple:
    mean   = X_train.mean(axis=0)
    std    = X_train.std(axis=0) + 1e-8
    X_z    = (X_train - mean) / std
    scaler = MinMaxScaler().fit(X_z)
    return mean, std, scaler

def apply_normalizer(X: np.ndarray, mean: np.ndarray,
                     std: np.ndarray, scaler: MinMaxScaler) -> np.ndarray:
    return scaler.transform((X - mean) / std)


# =============================================================================
# Cache de clustering
# =============================================================================

class ClusterCache:
    """
    Evita recomputar K-Means quando múltiplas estratégias usam o mesmo
    (classe, n_clusters) dentro do mesmo fold.
    """
    def __init__(self, random_state: int, n_init: int):
        self.random_state = random_state
        self.n_init       = n_init
        self._cache       = {}
        self.hits         = 0
        self.misses       = 0

    def get(self, X_cls: np.ndarray, cls_label, n_clusters: int):
        key = (cls_label, n_clusters)
        if key in self._cache:
            self.hits += 1
            return self._cache[key]
        self.misses += 1
        km      = KMeans(n_clusters=n_clusters, random_state=self.random_state,
                         n_init=self.n_init)
        labels  = km.fit_predict(X_cls)
        centers = km.cluster_centers_
        self._cache[key] = (labels, centers)
        return labels, centers


# =============================================================================
# Funções de seleção dentro do cluster
# =============================================================================

def _select_closest(X_cls, idx, center, **_) -> int:
    """Representante mais típico — minimiza distância ao centróide."""
    return idx[np.argmin(np.linalg.norm(X_cls[idx] - center, axis=1))]

def _select_random(X_cls, idx, rng, **_) -> int:
    """Seleção aleatória — baseline sem viés geométrico."""
    return rng.choice(idx)

def _select_adaptive(X_cls, idx, center, inter_dist_cls,
                     adaptive_threshold, cluster_id, logger, **_) -> int:
    """
    Seleção adaptativa baseada na composição do cluster.

    Recebe inter_dist_cls e adaptive_threshold já pré-calculados
    fora do loop de clusters (uma vez por classe), eliminando o
    cálculo redundante da matriz de distâncias inter-classe a cada
    iteração de cluster.

    Lógica:
        inter_dist[idx] = distâncias dos pontos deste cluster à classe oposta
        frac = fração de pontos do cluster abaixo do limiar global
        Se frac >= ADAPTIVE_BORDER_THRESH → borderline (cluster misto)
        Senão → closest (cluster puro)
    """
    inter_dist = inter_dist_cls[idx]   # apenas indexa — não recalcula
    n_border   = int(np.sum(inter_dist < adaptive_threshold))
    frac       = n_border / max(len(idx), 1)
    chosen_fn  = "borderline" if frac >= ADAPTIVE_BORDER_THRESH else "closest"

    if logger and DEBUG_ADAPTIVE_CLUSTERS:
        logger.adaptive_decision(cluster_id, n_border, len(idx), chosen_fn)

    if chosen_fn == "borderline":
        return idx[np.argmin(inter_dist)]
    return idx[np.argmin(np.linalg.norm(X_cls[idx] - center, axis=1))]

SELECTION_FNS = {
    "closest":  _select_closest,
    "random":   _select_random,
    "adaptive": _select_adaptive,
}


# =============================================================================
# Balanceamento por K-Means
# =============================================================================

def balance_with_kmeans(
    X: np.ndarray,
    y: np.ndarray,
    target: int,
    strategy: str,
    cluster_cache: ClusterCache,
    random_state: int = RANDOM_STATE,
    logger: Logger = None,
    extra_params: dict = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sub-amostra classes majoritárias via K-Means até `target` amostras.

    Para a estratégia 'adaptive', as distâncias inter-classe e o limiar
    são calculados UMA VEZ por classe (fora do loop de clusters), e
    passados como argumento para _select_adaptive via inter_dist_cls e
    adaptive_threshold. Isso elimina o cálculo redundante que antes
    ocorria dentro de cada iteração do loop de clusters.
    """
    if strategy not in SELECTION_FNS:
        raise ValueError(f"Strategy '{strategy}' inválida. "
                         f"Opções: {list(SELECTION_FNS.keys())}")

    extra_params = extra_params or {}
    rng          = np.random.default_rng(random_state)
    select_fn    = SELECTION_FNS[strategy]
    unique_cls, counts = np.unique(y, return_counts=True)
    eff_target   = min(target, int(counts.min()))

    X_out, y_out = [], []

    for cls, n_samples in zip(unique_cls, counts):
        X_cls   = X[y == cls]
        y_cls   = y[y == cls]
        X_other = X[y != cls]

        if n_samples <= eff_target:
            if logger:
                logger.balance_info(cls, n_samples, n_samples, strategy)
            X_out.append(X_cls); y_out.append(y_cls)
            continue

        cluster_labels, centers = cluster_cache.get(X_cls, cls, eff_target)

        # [PRE-INTER] Para adaptive: calcula distâncias inter-classe e limiar
        # UMA VEZ por classe, antes do loop de clusters.
        # Antes: era recalculado dentro de _select_adaptive a cada cluster
        #        → n_clusters chamadas à matriz de distâncias por classe.
        # Agora: 1 chamada por classe, resultado indexado dentro do loop.
        inter_dist_cls    = None
        adaptive_threshold = None
        if strategy == "adaptive" and X_other is not None and len(X_other) > 0:
            inter_dist_cls = np.min(
                np.linalg.norm(
                    X_cls[:, None, :] - X_other[None, :, :], axis=2
                ),
                axis=1
            )
            adaptive_threshold = np.percentile(inter_dist_cls, 25)

        selected = []
        for c in range(eff_target):
            idx = np.where(cluster_labels == c)[0]
            if len(idx) == 0:
                continue
            chosen = select_fn(
                X_cls              = X_cls,
                idx                = idx,
                center             = centers[c],
                rng                = rng,
                inter_dist_cls     = inter_dist_cls,
                adaptive_threshold = adaptive_threshold,
                cluster_id         = c,
                logger = logger if DEBUG_ADAPTIVE_CLUSTERS else None,
                **extra_params,
            )
            selected.append(chosen)

        selected = np.array(selected)
        if len(selected) < eff_target:
            remaining = np.setdiff1d(np.arange(n_samples), selected)
            n_extra   = min(eff_target - len(selected), len(remaining))
            extra     = rng.choice(remaining, n_extra, replace=False)
            selected  = np.concatenate([selected, extra])
        elif len(selected) > eff_target:
            selected  = rng.choice(selected, eff_target, replace=False)

        if logger:
            logger.balance_info(cls, n_samples, len(selected), strategy)
        X_out.append(X_cls[selected]); y_out.append(y_cls[selected])

    return np.vstack(X_out), np.hstack(y_out)


# =============================================================================
# Resolução de target e nome da pipeline
# =============================================================================

def resolve_target(target, y_train: np.ndarray):
    if target is None:
        return None
    minority = int(np.unique(y_train, return_counts=True)[1].min())
    if target == "min":
        return minority
    return min(int(target), minority)

def pipeline_label(strategy: str, target, extra: dict) -> str:
    if strategy == "none":
        return "unbalanced"
    tgt = "min" if target == "min" else str(target)
    return f"kmeans_{strategy}_{tgt}"


# =============================================================================
# Métricas
# =============================================================================

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    y_proba: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sensitivity    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity    = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr, tpr, _    = roc_curve(y_true, y_proba)
    roc_auc        = auc(fpr, tpr)
    logloss        = log_loss(y_true, y_proba) \
                     if not np.all(y_proba == 0) else np.nan
    return {
        "Accuracy":          accuracy_score(y_true, y_pred),
        "Balanced_Accuracy": 0.5 * (sensitivity + specificity),
        "Precision":         precision_score(y_true, y_pred, zero_division=0),
        "Recall":            recall_score(y_true, y_pred, zero_division=0),
        "Specificity":       specificity,
        "F1_Score":          f1_score(y_true, y_pred, zero_division=0),
        "MCC":               matthews_corrcoef(y_true, y_pred),
        "Cohen_Kappa":       cohen_kappa_score(y_true, y_pred),
        "AUC":               roc_auc,
        "Log_Loss":          logloss,
        "FPR":               fpr,
        "TPR":               tpr,
    }


# =============================================================================
# Visualizações
# =============================================================================

STRATEGY_COLORS = {
    "unbalanced": "#4C72B0",
    "random":     "#937860",
    "closest":    "#55A868",
    "adaptive":   "#F4C430",
}

def _pipe_color(pipe_name: str) -> str:
    for key, color in STRATEGY_COLORS.items():
        if key in pipe_name:
            return color
    return "#888888"

def plot_roc_curve(fold_curves, clf_name, model, pipe_name,
                   save_path, logger) -> None:
    mean_fpr = np.linspace(0, 1, 100)
    tprs, aucs = [], []
    plt.figure(figsize=(8, 6))
    for i, curve in enumerate(fold_curves):
        interp = np.interp(mean_fpr, curve["fpr"], curve["tpr"])
        interp[0] = 0.0
        tprs.append(interp); aucs.append(curve["auc"])
        plt.plot(curve["fpr"], curve["tpr"], lw=1, alpha=0.3,
                 label=f"Fold {i+1} (AUC={curve['auc']:.2f})")
    mean_tpr = np.mean(tprs, axis=0); mean_tpr[-1] = 1.0
    mean_auc = auc(mean_fpr, mean_tpr)
    std_tpr  = np.std(tprs, axis=0)
    plt.plot(mean_fpr, mean_tpr, "b", lw=2, alpha=0.8,
             label=f"Mean (AUC={mean_auc:.2f}±{np.std(aucs):.2f})")
    plt.fill_between(mean_fpr,
                     np.maximum(mean_tpr - std_tpr, 0),
                     np.minimum(mean_tpr + std_tpr, 1),
                     color="grey", alpha=0.2, label="±1 STD")
    plt.plot([0,1],[0,1],"r--",lw=2,alpha=0.8,label="Chance")
    plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.title(f"Mean ROC — {clf_name} ({model})\n[{pipe_name}]")
    plt.legend(loc="lower right", fontsize=8); plt.tight_layout()
    fname = os.path.join(save_path, f"roc_curve_{clf_name}.png")
    plt.savefig(fname, dpi=150); plt.close(); logger.plot_saved(fname)

def plot_confusion_matrix(cm, clf_name, model, pipe_name,
                          save_path, logger, suffix="TEST") -> None:
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, cmap="Blues"); plt.colorbar(im, ax=ax)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i,j], ha="center", va="center",
                    color="white" if cm[i,j] > cm.max()/2 else "black", fontsize=14)
    ax.set_xticks([0,1]); ax.set_xticklabels(["Pred 0","Pred 1"])
    ax.set_yticks([0,1]); ax.set_yticklabels(["True 0","True 1"])
    ax.set_title(f"CM — {clf_name} ({model})\n[{suffix} | {pipe_name}]")
    plt.tight_layout()
    fname = os.path.join(save_path, f"confusion_matrix_{suffix}_{clf_name}.png")
    plt.savefig(fname, dpi=150); plt.close(); logger.plot_saved(fname)

def plot_comparison_bar(df, clf_name, model, save_path, logger) -> None:
    METRICS   = ["Balanced_Accuracy","Recall","Specificity","F1_Score","MCC","AUC","Accuracy"]
    available = [m for m in METRICS if m in df.columns]
    n_pipes   = len(df); x = np.arange(len(available)); width = 0.8 / n_pipes
    fig, ax   = plt.subplots(figsize=(12, 5))
    for i, (_, row) in enumerate(df.iterrows()):
        vals   = row[available].values.astype(float)
        offset = (i - n_pipes/2 + 0.5) * width
        bars   = ax.bar(x + offset, vals, width, label=row["Pipeline"],
                        color=_pipe_color(row["Pipeline"]), alpha=0.85)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.004,
                    f"{h:.2f}", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(available, rotation=15, ha="right")
    ax.set_ylim(0, 1.24); ax.set_ylabel("Score")
    ax.set_title(f"Comparativo de Pipelines — {clf_name} ({model}) [Test Set]")
    ax.legend(loc="upper right", fontsize=8)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4); ax.set_axisbelow(True)
    plt.tight_layout()
    fname = os.path.join(save_path, f"comparison_{clf_name}.png")
    plt.savefig(fname, dpi=150); plt.close(); logger.plot_saved(fname)

def plot_strategy_radar(df, clf_name, model, save_path, logger) -> None:
    METRICS   = ["Balanced_Accuracy","Recall","Specificity","MCC","AUC","F1_Score"]
    available = [m for m in METRICS if m in df.columns]
    if len(available) < 3: return
    n     = len(available)
    angs  = np.linspace(0, 2*np.pi, n, endpoint=False).tolist(); angs += angs[:1]
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    for _, row in df.iterrows():
        vals  = [float(row[m]) for m in available]; vals += vals[:1]
        color = _pipe_color(row["Pipeline"])
        ls    = "--" if "unbalanced" in row["Pipeline"] else "-"
        ax.plot(angs, vals, ls, lw=2, color=color, label=row["Pipeline"])
        ax.fill(angs, vals, alpha=0.06, color=color)
    ax.set_xticks(angs[:-1]); ax.set_xticklabels(available, size=9)
    ax.set_ylim(0, 1)
    ax.set_title(f"Comparativo de Estratégias\n{clf_name} ({model}) [Test Set]", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.38, 1.1), fontsize=8)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4); plt.tight_layout()
    fname = os.path.join(save_path, f"strategy_radar_{clf_name}.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight"); plt.close(); logger.plot_saved(fname)

def plot_recall_specificity_tradeoff(df, clf_name, model, save_path, logger) -> None:
    if "Recall" not in df.columns: return
    markers = ["o","s","^","D"]
    fig, ax  = plt.subplots(figsize=(7, 6))
    for i, (_, row) in enumerate(df.iterrows()):
        ax.scatter(float(row["Specificity"]), float(row["Recall"]),
                   s=180, color=_pipe_color(row["Pipeline"]),
                   marker=markers[i % len(markers)], label=row["Pipeline"],
                   zorder=3, edgecolors="white", linewidths=0.8)
        ax.annotate(row["Pipeline"],
                    (float(row["Specificity"]), float(row["Recall"])),
                    textcoords="offset points", xytext=(7, 4), fontsize=8)
    ax.axvline(0.5, color="gray", lw=0.8, linestyle="--", alpha=0.4)
    ax.axhline(0.5, color="gray", lw=0.8, linestyle="--", alpha=0.4)
    ax.set_xlabel("Specificity  (↑ menos falsos positivos)")
    ax.set_ylabel("Recall  (↑ menos falsos negativos)")
    ax.set_xlim(0, 1.05); ax.set_ylim(0, 1.05)
    ax.set_title(f"Trade-off Recall vs Specificity\n{clf_name} ({model}) [Test Set]")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(True, alpha=0.25); ax.set_axisbelow(True)
    ax.fill_between([0.5,1.05],[0.5,0.5],[1.05,1.05], alpha=0.05, color="green")
    ax.text(0.97, 0.97, "Ideal", ha="right", va="top", fontsize=9,
            color="green", alpha=0.7)
    plt.tight_layout()
    fname = os.path.join(save_path, f"recall_specificity_tradeoff_{clf_name}.png")
    plt.savefig(fname, dpi=150); plt.close(); logger.plot_saved(fname)


# =============================================================================
# Cross-validation
# =============================================================================

def run_cross_validation(X_trainval, y_trainval, clf_proto,
                         clf_name, model, strategy, balance_target,
                         extra_params, pipe_name, save_path, logger,
                         cache_scope):
    skf             = StratifiedKFold(n_splits=N_FOLDS, shuffle=True,
                                      random_state=RANDOM_STATE)
    fold_metrics    = []
    fold_roc_curves = []

    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X_trainval, y_trainval)):
        X_tr, X_val = X_trainval[tr_idx], X_trainval[val_idx]
        y_tr, y_val = y_trainval[tr_idx], y_trainval[val_idx]

        mean, std, scaler = fit_normalizer(X_tr)
        X_tr  = apply_normalizer(X_tr,  mean, std, scaler)
        X_val = apply_normalizer(X_val, mean, std, scaler)

        target = resolve_target(balance_target, y_tr)
        if strategy != "none" and target is not None:
            X_tr, y_tr = balance_with_kmeans(
                X_tr, y_tr, target=target, strategy=strategy,
                cluster_cache=cache_scope["fold_caches"][fold_idx],
                logger=logger, extra_params=extra_params,
            )

        clf = clf_proto.__class__(**clf_proto.get_params())
        clf.fit(X_tr, y_tr)
        y_pred  = clf.predict(X_val)
        y_proba = (np.clip(clf.predict_proba(X_val)[:, 1], 1e-6, 1 - 1e-6)
                   if hasattr(clf, "predict_proba")
                   else np.zeros_like(y_pred, dtype=float))

        metrics = compute_metrics(y_val, y_pred, y_proba)
        scalar  = {k: v for k, v in metrics.items() if k not in ("FPR","TPR")}
        fold_metrics.append(scalar)
        fold_roc_curves.append({"fpr": metrics["FPR"],
                                 "tpr": metrics["TPR"],
                                 "auc": metrics["AUC"]})
        logger.fold_progress(fold_idx + 1, N_FOLDS, scalar)

    plot_roc_curve(fold_roc_curves, clf_name, model, pipe_name, save_path, logger)

    df_folds = pd.DataFrame(fold_metrics)
    df_folds.insert(0, "Fold", range(1, N_FOLDS + 1))
    fpath = os.path.join(save_path, f"cv_folds_{clf_name}.csv")
    df_folds.to_csv(fpath, index=False); logger.save(fpath)

    with open(os.path.join(save_path, f"cv_summary_{clf_name}.txt"), "w") as f:
        f.write(f"CV Summary — {clf_name} ({model}) [{pipe_name}]\n")
        f.write("=" * 55 + "\n")
        for col in df_folds.columns[1:]:
            vals = df_folds[col].dropna()
            f.write(f"{col:25s}: {vals.mean():.4f} ± {vals.std():.4f}\n")

    logger.pipeline_cv_summary(pipe_name, df_folds)
    return df_folds


# =============================================================================
# Avaliação final no teste
# =============================================================================

def run_test_evaluation(X_trainval, y_trainval, X_test, y_test,
                        clf_proto, clf_name, model, strategy,
                        balance_target, extra_params, pipe_name,
                        save_path, logger, test_cluster_cache):
    mean, std, scaler = fit_normalizer(X_trainval)
    X_tr = apply_normalizer(X_trainval, mean, std, scaler)
    X_te = apply_normalizer(X_test,     mean, std, scaler)
    y_tr = y_trainval

    target = resolve_target(balance_target, y_tr)
    if strategy != "none" and target is not None:
        X_tr, y_tr = balance_with_kmeans(
            X_tr, y_tr, target=target, strategy=strategy,
            cluster_cache=test_cluster_cache,
            logger=logger, extra_params=extra_params,
        )

    clf = clf_proto.__class__(**clf_proto.get_params())
    clf.fit(X_tr, y_tr)
    y_pred  = clf.predict(X_te)
    y_proba = (np.clip(clf.predict_proba(X_te)[:, 1], 1e-6, 1 - 1e-6)
               if hasattr(clf, "predict_proba")
               else np.zeros_like(y_pred, dtype=float))

    metrics        = compute_metrics(y_test, y_pred, y_proba)
    scalar_metrics = {k: v for k, v in metrics.items() if k not in ("FPR","TPR")}

    logger.test_result(pipe_name, scalar_metrics)
    fpath = os.path.join(save_path, f"test_metrics_{clf_name}.csv")
    pd.DataFrame([scalar_metrics]).to_csv(fpath, index=False); logger.save(fpath)

    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm, clf_name, model, pipe_name, save_path, logger)
    return scalar_metrics


# =============================================================================
# Relatório comparativo
# =============================================================================

def save_comparison(results, clf_name, model, save_path, logger) -> None:
    rows = [{"Pipeline": name, **metrics} for name, metrics in results.items()]
    df   = pd.DataFrame(rows)
    fpath = os.path.join(save_path, f"comparison_{clf_name}.csv")
    df.to_csv(fpath, index=False); logger.save(fpath)
    plot_comparison_bar(df, clf_name, model, save_path, logger)
    plot_strategy_radar(df, clf_name, model, save_path, logger)
    plot_recall_specificity_tradeoff(df, clf_name, model, save_path, logger)
    logger.comparison_table(clf_name, model, results)


# =============================================================================
# Helpers
# =============================================================================

def build_class_groups(c1, c0):
    g = {cls: 1 for cls in c1}; g.update({cls: 0 for cls in c0}); return g

def get_experiment_folders(root):
    return [os.path.join(root, d) for d in sorted(os.listdir(root))
            if os.path.isdir(os.path.join(root, d))]


# =============================================================================
# Pipeline principal
# =============================================================================

def main() -> None:
    log_path = os.path.join(EXPERIMENTS_ROOT, "pipeline.log")
    logger   = Logger(log_path)

    exp_folders = get_experiment_folders(EXPERIMENTS_ROOT)
    valid_exps  = [os.path.basename(p) for p in exp_folders
                   if os.path.basename(p) in EXPERIMENT_CLASSES]

    logger.exp_start(len(valid_exps), len(MODELS), PIPELINES,
                     KMEANS_N_INIT, DEBUG_ADAPTIVE_CLUSTERS)

    total_rows = total_cache_hits = total_cache_misses = 0

    for exp_idx, exp_path in enumerate(exp_folders, 1):
        exp_name = os.path.basename(exp_path)
        if exp_name not in EXPERIMENT_CLASSES:
            logger.skip(exp_name); continue

        c1, c0       = EXPERIMENT_CLASSES[exp_name]
        class_groups = build_class_groups(c1, c0)
        logger.experiment_start(exp_name, exp_idx, len(exp_folders), c1, c0)

        for mi, model in enumerate(MODELS, 1):
            feature_folder = os.path.join(FEATURE_BASE_FOLDER, model)
            logger.model_start(model, mi, len(MODELS))

            X, y = load_features(feature_folder, class_groups, logger)
            if X.size == 0:
                logger.warn(f"Nenhum dado para '{model}'. Pulando."); continue

            X_tv, X_te, y_tv, y_te = train_test_split(
                X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
            )
            uq, ct = np.unique(y_tv, return_counts=True)
            logger.split_info(len(X_tv), len(X_te),
                              dict(zip(uq.tolist(), ct.tolist())))

            fold_caches        = [ClusterCache(RANDOM_STATE, KMEANS_N_INIT)
                                  for _ in range(N_FOLDS)]
            test_cluster_cache = ClusterCache(RANDOM_STATE, KMEANS_N_INIT)
            cache_scope        = {"fold_caches": fold_caches}

            for clf_name, clf_proto in CLASSIFIERS.items():
                logger.clf_start(clf_name)
                pipeline_results = {}

                for strategy, balance_target, extra in PIPELINES:
                    pipe_name = pipeline_label(strategy, balance_target, extra)
                    pipe_save = os.path.join(exp_path, model, pipe_name)
                    os.makedirs(pipe_save, exist_ok=True)

                    logger.pipeline_start(pipe_name, strategy, balance_target)

                    run_cross_validation(
                        X_tv, y_tv, clf_proto, clf_name, model,
                        strategy, balance_target, extra,
                        pipe_name, pipe_save, logger, cache_scope,
                    )
                    test_metrics = run_test_evaluation(
                        X_tv, y_tv, X_te, y_te,
                        clf_proto, clf_name, model,
                        strategy, balance_target, extra,
                        pipe_name, pipe_save, logger, test_cluster_cache,
                    )
                    pipeline_results[pipe_name] = test_metrics
                    total_rows += 1

                model_save = os.path.join(exp_path, model)
                save_comparison(pipeline_results, clf_name, model, model_save, logger)

            for fc in fold_caches:
                total_cache_hits   += fc.hits
                total_cache_misses += fc.misses
            total_cache_hits   += test_cluster_cache.hits
            total_cache_misses += test_cluster_cache.misses

    logger.exp_end(total_rows, total_cache_hits, total_cache_misses)


if __name__ == "__main__":
    main()