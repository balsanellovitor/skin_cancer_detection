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

  [NOVAS]
  adaptive      → Nível 1: closest se cluster puro, borderline se misto
  weighted      → Nível 5: score = α×dist_intra + β×(1/dist_inter)
                  α e β controláveis → trade-off representatividade/dificuldade

Estrutura de saída
------------------
experimentos/
└── <experimento>/
    └── <modelo>/
        ├── unbalanced/
        ├── kmeans_closest_min/
        ├── kmeans_adaptive_min/
        ├── kmeans_weighted_a0.5_b0.5_min/
        ├── kmeans_weighted_a0.2_b0.8_min/
        │   ├── cv_folds_<clf>.csv
        │   ├── cv_summary_<clf>.txt
        │   ├── roc_curve_<clf>.png
        │   ├── test_metrics_<clf>.csv
        │   └── confusion_matrix_TEST_<clf>.png
        ├── comparison_<clf>.[csv|png]
        ├── strategy_radar_<clf>.png
        ├── target_vs_metric_<clf>.png
        ├── weighted_ab_heatmap_<clf>.png   ← novo: grade α×β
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

    def exp_start(self, n_exp: int, n_models: int, pipelines: list):
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._w(self._hr("═", C.CYAN))
        self._w(f"{C.BG_BLUE}{C.BOLD}{C.WHITE}  {'SKIN CANCER — K-MEANS STRATEGY COMPARISON PIPELINE':^80}  {C.RESET}")
        self._w(f"{C.CYAN}  Experiments: {n_exp}  |  Models: {n_models}  |  "
                f"Pipelines: {len(pipelines)}{C.RESET}")
        self._w(f"{C.GRAY}  Started: {now}{C.RESET}")
        self._w(self._hr("═", C.CYAN))

    def exp_end(self, total_rows: int):
        self._w(self._hr("═", C.GREEN))
        self._w(f"{C.BG_GREEN}{C.BOLD}{C.WHITE}  {'PIPELINE COMPLETE':^80}  {C.RESET}")
        self._w(f"{C.GREEN}  Total result rows: {total_rows}   "
                f"Wall time: {self._elapsed()}{C.RESET}")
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
            "closest":    C.GREEN,
            "farthest":   C.RED,
            "random":     C.GRAY,
            "medoid":     C.CYAN,
            "borderline": C.MAGENTA,
            "adaptive":   C.YELLOW,
            "weighted":   C.BLUE,
            "none":       C.DIM,
        }
        sc  = strat_colors.get(strategy, C.WHITE)
        tgt = str(target) if target is not None else "—"
        self._w(f"    {C.BG_CYAN}{C.BOLD}{C.WHITE}  Pipeline: {name:<36}  "
                f"strategy={sc}{strategy:<10}{C.RESET}"
                f"{C.BG_CYAN}{C.WHITE}  target={tgt:<4}  "
                f"{extra}  {C.RESET}")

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
    "1 - cancer x n-cancer":              (["CCE", "BCC", "MEL"], ["ACK", "SEK", "NEV"]),
    "2 - carcinoma x n-carcinoma":        (["CCE", "BCC"],        ["ACK", "SEK", "NEV", "MEL"]),
    "3 - carcinoma x ack":                (["CCE", "BCC"],        ["ACK"]),
    "4 - carcinomas x keratosis":         (["CCE", "BCC"],        ["ACK", "SEK"]),
    "5 - melanoma x nev":                 (["MEL"],               ["NEV"]),
    "6 - seborreic_keratosis x melanoma": (["MEL"],               ["SEK"]),
    "7 - melanoma x nev_sek":             (["MEL"],               ["SEK", "NEV"]),
}

CLASSIFIERS = {
    "SVM": SVC(probability=True, random_state=42),
    "KNN": KNeighborsClassifier(),
    "MLP": MLPClassifier(random_state=42, max_iter=500),
}

# Limiar de "cluster misto" para a estratégia adaptive:
# se >= ADAPTIVE_BORDER_THRESH das amostras do cluster estão
# próximas da classe oposta, usa borderline; senão, usa closest.
# "Próxima" = distância à classe oposta < percentil 25 das distâncias inter-classe.
ADAPTIVE_BORDER_THRESH = 0.30

# Grades de α e β para a estratégia weighted
# Score(x) = α × dist_intra(x, centroide)  +  β × (1 / dist_inter(x, classe_oposta))
# α alto → favorece representantes típicos
# β alto → favorece exemplos difíceis (próximos da fronteira)
WEIGHTED_ALPHA_BETA = [
    (1.0, 0.0),   # equivalente ao closest puro
    (0.8, 0.2),   # levemente orientado a dificuldade
    (0.5, 0.5),   # equilíbrio
    (0.2, 0.8),   # fortemente orientado a dificuldade
    (0.0, 1.0),   # equivalente ao borderline puro
]

# Cada entrada: (strategy, target, extra_params)
# strategy → "closest"|"farthest"|"random"|"medoid"|"borderline"|"adaptive"|"weighted"
# target   → None | "min" | int
# extra    → dict com parâmetros adicionais da estratégia (ex: alpha, beta)
PIPELINES = [
    # ── baseline ──────────────────────────────────────────────
    ("none",        None,   {}),

    # ── estratégias clássicas (target = min) ──────────────────
    ("closest",     "min",  {}),
    ("farthest",    "min",  {}),
    ("random",      "min",  {}),
    ("medoid",      "min",  {}),
    ("borderline",  "min",  {}),

    # ── Nível 1: adaptive (target = min) ─────────────────────
    ("adaptive",    "min",  {}),

    # ── Nível 5: weighted com grade α×β (target = min) ───────
    *[("weighted",  "min",  {"alpha": a, "beta": b})
      for a, b in WEIGHTED_ALPHA_BETA],

    # ── closest com diferentes targets ────────────────────────
    ("closest",     78,     {}),
    ("closest",     100,    {}),
    ("closest",     159,    {}),

    # ── adaptive com diferentes targets ───────────────────────
    ("adaptive",    78,     {}),
    ("adaptive",    100,    {}),
    ("adaptive",    159,    {}),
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
# Funções de seleção dentro do cluster
# =============================================================================

def _dist_to_other(X_cls: np.ndarray, idx: np.ndarray,
                   X_other: np.ndarray) -> np.ndarray:
    """Distância mínima de cada ponto em idx até qualquer amostra de X_other."""
    pts = X_cls[idx]
    return np.min(
        np.linalg.norm(pts[:, None, :] - X_other[None, :, :], axis=2),
        axis=1
    )


def _select_closest(X_cls, idx, center, **_) -> int:
    """Representante mais típico — minimiza distância ao centróide."""
    dist = np.linalg.norm(X_cls[idx] - center, axis=1)
    return idx[np.argmin(dist)]


def _select_farthest(X_cls, idx, center, **_) -> int:
    """Representante de fronteira — maximiza distância ao centróide."""
    dist = np.linalg.norm(X_cls[idx] - center, axis=1)
    return idx[np.argmax(dist)]


def _select_random(X_cls, idx, rng, **_) -> int:
    """Seleção aleatória — baseline sem viés geométrico."""
    return rng.choice(idx)


def _select_medoid(X_cls, idx, **_) -> int:
    """
    Medóide: ponto real que minimiza a soma das distâncias
    aos demais pontos do cluster. Mais robusto que o centróide virtual.
    """
    pts  = X_cls[idx]
    dist = np.sum(
        np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2),
        axis=1
    )
    return idx[np.argmin(dist)]


def _select_borderline(X_cls, idx, X_other, **_) -> int:
    """
    Ponto mais próximo da classe oposta.
    Seleciona exemplos na fronteira de decisão inter-classe.
    """
    if X_other is None or len(X_other) == 0:
        return idx[0]
    return idx[np.argmin(_dist_to_other(X_cls, idx, X_other))]


def _select_adaptive(X_cls, idx, center, X_other,
                     cluster_id, logger, **_) -> int:
    """
    Nível 1 — Seleção adaptativa baseada na composição do cluster.

    Lógica:
        1. Calcula a distância de cada ponto do cluster à classe oposta
        2. Define um limiar local = percentil 25 das distâncias inter-classe
           de TODOS os pontos da classe (não só do cluster)
        3. Conta quantos pontos do cluster estão abaixo do limiar
           (ou seja, "próximos" da outra classe → região de fronteira)
        4. Se a fração de pontos próximos >= ADAPTIVE_BORDER_THRESH:
               usa borderline (cluster misto → exemplo difícil)
           Senão:
               usa closest (cluster puro → exemplo típico)

    Justificativa: clusters bem separados beneficiam de representantes
    típicos; clusters na fronteira de decisão beneficiam de exemplos
    difíceis que forçam o classificador a aprender a separação.
    """
    if X_other is None or len(X_other) == 0:
        return _select_closest(X_cls, idx, center)

    inter_dist = _dist_to_other(X_cls, idx, X_other)

    # Limiar: percentil 25 das distâncias inter-classe de toda a classe
    all_inter = np.min(
        np.linalg.norm(X_cls[:, None, :] - X_other[None, :, :], axis=2),
        axis=1
    )
    threshold = np.percentile(all_inter, 25)

    n_border  = int(np.sum(inter_dist < threshold))
    frac      = n_border / max(len(idx), 1)
    chosen_fn = "borderline" if frac >= ADAPTIVE_BORDER_THRESH else "closest"

    if logger:
        logger.adaptive_decision(cluster_id, n_border, len(idx), chosen_fn)

    if chosen_fn == "borderline":
        return idx[np.argmin(inter_dist)]
    else:
        dist_intra = np.linalg.norm(X_cls[idx] - center, axis=1)
        return idx[np.argmin(dist_intra)]


def _select_weighted(X_cls, idx, center, X_other, alpha, beta, **_) -> int:
    """
    Nível 5 — Seleção por score ponderado:

        score(x) = α × dist_intra(x, centróide)
                 + β × (1 / (dist_inter(x, classe_oposta) + ε))

    Minimizar esse score significa:
        - Com α alto → favorece pontos próximos do centróide (típicos)
        - Com β alto → favorece pontos próximos da classe oposta (difíceis)

    O ponto com MENOR score é selecionado.

    Casos extremos:
        α=1, β=0 → equivalente ao closest
        α=0, β=1 → equivalente ao borderline
        α=0.5, β=0.5 → equilíbrio representatividade/dificuldade
    """
    dist_intra = np.linalg.norm(X_cls[idx] - center, axis=1)

    if X_other is not None and len(X_other) > 0 and beta > 0:
        dist_inter = _dist_to_other(X_cls, idx, X_other)
        inv_inter  = 1.0 / (dist_inter + 1e-8)
    else:
        inv_inter = np.zeros(len(idx))

    # Normaliza cada componente para [0,1] para comparação justa
    def _norm(v):
        rng = v.max() - v.min()
        return (v - v.min()) / rng if rng > 1e-10 else np.zeros_like(v)

    score = alpha * _norm(dist_intra) + beta * _norm(inv_inter)
    return idx[np.argmin(score)]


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
# Balanceamento por K-Means
# =============================================================================

def balance_with_kmeans(
    X: np.ndarray,
    y: np.ndarray,
    target: int,
    strategy: str = "closest",
    random_state: int = RANDOM_STATE,
    logger: Logger = None,
    extra_params: dict = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sub-amostra classes majoritárias via K-Means até `target` amostras.
    n_clusters = target → cada cluster entrega 1 representante,
    selecionado pela `strategy` com parâmetros `extra_params`.
    """
    if strategy not in SELECTION_FNS:
        raise ValueError(f"Strategy '{strategy}' inválida. "
                         f"Opções: {list(SELECTION_FNS.keys())}")

    extra_params  = extra_params or {}
    rng           = np.random.default_rng(random_state)
    select_fn     = SELECTION_FNS[strategy]
    unique_cls, counts = np.unique(y, return_counts=True)
    eff_target    = min(target, int(counts.min()))

    X_out, y_out = [], []

    for cls, n_samples in zip(unique_cls, counts):
        X_cls   = X[y == cls]
        y_cls   = y[y == cls]
        X_other = X[y != cls]   # amostras de todas as outras classes

        if n_samples <= eff_target:
            if logger:
                logger.balance_info(cls, n_samples, n_samples, strategy)
            X_out.append(X_cls)
            y_out.append(y_cls)
            continue

        kmeans         = KMeans(n_clusters=eff_target,
                                random_state=random_state, n_init=10)
        cluster_labels = kmeans.fit_predict(X_cls)
        centers        = kmeans.cluster_centers_

        selected = []
        for c in range(eff_target):
            idx = np.where(cluster_labels == c)[0]
            if len(idx) == 0:
                continue
            chosen = select_fn(
                X_cls      = X_cls,
                idx        = idx,
                center     = centers[c],
                rng        = rng,
                X_other    = X_other,
                cluster_id = c,
                logger     = logger,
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

        X_out.append(X_cls[selected])
        y_out.append(y_cls[selected])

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
    if strategy == "weighted":
        a = extra.get("alpha", 0.5)
        b = extra.get("beta",  0.5)
        return f"kmeans_weighted_a{a:.1f}_b{b:.1f}_{tgt}"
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
    "closest":    "#55A868",
    "farthest":   "#C44E52",
    "random":     "#937860",
    "medoid":     "#8172B2",
    "borderline": "#DD8452",
    "adaptive":   "#F4C430",
    "weighted":   "#00868B",
}

def _pipe_color(pipe_name: str) -> str:
    for key, color in STRATEGY_COLORS.items():
        if key in pipe_name:
            return color
    return "#888888"


def plot_roc_curve(fold_curves, clf_name, model, pipe_name,
                   save_path, logger) -> None:
    mean_fpr   = np.linspace(0, 1, 100)
    tprs, aucs = [], []
    plt.figure(figsize=(8, 6))
    for i, curve in enumerate(fold_curves):
        interp        = np.interp(mean_fpr, curve["fpr"], curve["tpr"])
        interp[0]     = 0.0
        tprs.append(interp); aucs.append(curve["auc"])
        plt.plot(curve["fpr"], curve["tpr"], lw=1, alpha=0.3,
                 label=f"Fold {i+1} (AUC={curve['auc']:.2f})")
    mean_tpr     = np.mean(tprs, axis=0); mean_tpr[-1] = 1.0
    mean_auc     = auc(mean_fpr, mean_tpr)
    std_tpr      = np.std(tprs, axis=0)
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
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i,j] > cm.max()/2 else "black",
                    fontsize=14)
    ax.set_xticks([0,1]); ax.set_xticklabels(["Pred 0","Pred 1"])
    ax.set_yticks([0,1]); ax.set_yticklabels(["True 0","True 1"])
    ax.set_title(f"CM — {clf_name} ({model})\n[{suffix} | {pipe_name}]")
    plt.tight_layout()
    fname = os.path.join(save_path, f"confusion_matrix_{suffix}_{clf_name}.png")
    plt.savefig(fname, dpi=150); plt.close(); logger.plot_saved(fname)


def plot_comparison_bar(df, clf_name, model, save_path, logger) -> None:
    METRICS   = ["Balanced_Accuracy","Recall","Specificity",
                 "F1_Score","MCC","AUC","Accuracy"]
    available = [m for m in METRICS if m in df.columns]
    n_pipes   = len(df); x = np.arange(len(available))
    width     = 0.8 / n_pipes
    fig, ax   = plt.subplots(figsize=(15, 5))
    for i, (_, row) in enumerate(df.iterrows()):
        vals   = row[available].values.astype(float)
        offset = (i - n_pipes/2 + 0.5) * width
        bars   = ax.bar(x + offset, vals, width, label=row["Pipeline"],
                        color=_pipe_color(row["Pipeline"]), alpha=0.85)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.004,
                    f"{h:.2f}", ha="center", va="bottom",
                    fontsize=5.5, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(available, rotation=15, ha="right")
    ax.set_ylim(0, 1.24); ax.set_ylabel("Score")
    ax.set_title(f"Comparativo de Pipelines — {clf_name} ({model}) [Test Set]")
    ax.legend(loc="upper right", fontsize=6, ncol=3)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4); ax.set_axisbelow(True)
    plt.tight_layout()
    fname = os.path.join(save_path, f"comparison_{clf_name}.png")
    plt.savefig(fname, dpi=150); plt.close(); logger.plot_saved(fname)


def plot_strategy_radar(df, clf_name, model, save_path, logger) -> None:
    """
    Spider/radar: compara todas as estratégias (target=min) vs baseline.
    Permite ver de uma vez qual estratégia tem o melhor perfil global.
    """
    METRICS   = ["Balanced_Accuracy","Recall","Specificity","MCC","AUC","F1_Score"]
    available = [m for m in METRICS if m in df.columns]
    if len(available) < 3:
        return

    mask  = (df["Pipeline"].str.contains("_min") |
             df["Pipeline"].str.contains("unbalanced"))
    df_r  = df[mask].copy()
    if df_r.empty:
        return

    n     = len(available)
    angs  = np.linspace(0, 2*np.pi, n, endpoint=False).tolist()
    angs += angs[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    for _, row in df_r.iterrows():
        vals  = [float(row[m]) for m in available] ; vals += vals[:1]
        color = _pipe_color(row["Pipeline"])
        ls    = "--" if "unbalanced" in row["Pipeline"] else "-"
        ax.plot(angs, vals, ls, lw=2, color=color, label=row["Pipeline"])
        ax.fill(angs, vals, alpha=0.06, color=color)

    ax.set_xticks(angs[:-1]); ax.set_xticklabels(available, size=9)
    ax.set_ylim(0, 1)
    ax.set_title(f"Estratégias K-Means (target=min)\n"
                 f"{clf_name} ({model}) [Test Set]", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.38, 1.1), fontsize=7)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    fname = os.path.join(save_path, f"strategy_radar_{clf_name}.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(); logger.plot_saved(fname)


def plot_weighted_heatmap(df, clf_name, model, save_path, logger) -> None:
    """
    Heatmap α × β para as métricas principais da estratégia weighted.
    Mostra visualmente qual combinação de α e β é ótima para cada métrica.
    Inclui linha de Balanced Accuracy do baseline como referência.
    """
    METRICS = ["Balanced_Accuracy", "Recall", "Specificity", "MCC", "AUC"]
    avail   = [m for m in METRICS if m in df.columns]

    df_w = df[df["Pipeline"].str.contains("weighted") &
              df["Pipeline"].str.contains("_min")].copy()
    if df_w.empty or len(df_w) < 2:
        return

    # Extrai α e β do nome da pipeline
    def _parse_ab(name):
        try:
            parts = name.split("_")
            a = float([p for p in parts if p.startswith("a")][0][1:])
            b = float([p for p in parts if p.startswith("b")][0][1:])
            return a, b
        except Exception:
            return None, None

    df_w["alpha"] = df_w["Pipeline"].apply(lambda n: _parse_ab(n)[0])
    df_w["beta"]  = df_w["Pipeline"].apply(lambda n: _parse_ab(n)[1])
    df_w = df_w.dropna(subset=["alpha", "beta"])

    alphas = sorted(df_w["alpha"].unique())
    betas  = sorted(df_w["beta"].unique())

    if len(alphas) < 2 and len(betas) < 2:
        return

    n_metrics = len(avail)
    fig, axes = plt.subplots(1, n_metrics, figsize=(4.5 * n_metrics, 4))
    if n_metrics == 1:
        axes = [axes]

    # Baseline BACC (unbalanced)
    unbal_bacc = None
    unbal_row  = df[df["Pipeline"] == "unbalanced"]
    if not unbal_row.empty and "Balanced_Accuracy" in df.columns:
        unbal_bacc = float(unbal_row["Balanced_Accuracy"].values[0])

    for ax, metric in zip(axes, avail):
        # Monta grid: linhas = alpha, colunas = beta
        grid = np.full((len(alphas), len(betas)), np.nan)
        for _, row in df_w.iterrows():
            ai = alphas.index(row["alpha"])
            bi = betas.index(row["beta"])
            grid[ai, bi] = float(row[metric])

        vmin = max(0, np.nanmin(grid) - 0.02)
        vmax = min(1, np.nanmax(grid) + 0.02)
        im   = ax.imshow(grid, cmap="RdYlGn", vmin=vmin, vmax=vmax,
                         aspect="auto")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        for i in range(len(alphas)):
            for j in range(len(betas)):
                val = grid[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                            fontsize=9, fontweight="bold",
                            color="black" if 0.3 < val < 0.8 else "white")

        ax.set_xticks(range(len(betas)))
        ax.set_xticklabels([f"β={b:.1f}" for b in betas], fontsize=8)
        ax.set_yticks(range(len(alphas)))
        ax.set_yticklabels([f"α={a:.1f}" for a in alphas], fontsize=8)
        ax.set_title(metric, fontsize=10)
        ax.set_xlabel("β  (peso dificuldade)", fontsize=8)
        ax.set_ylabel("α  (peso tipicidade)", fontsize=8)

    # Destaque do baseline como anotação no primeiro subplot
    if unbal_bacc is not None:
        axes[0].set_xlabel(
            f"β  (peso dificuldade)\n[baseline BACC = {unbal_bacc:.3f}]",
            fontsize=8
        )

    fig.suptitle(f"Grade α×β — Weighted K-Means (target=min)\n"
                 f"{clf_name} ({model}) [Test Set]", fontsize=11)
    plt.tight_layout()
    fname = os.path.join(save_path, f"weighted_ab_heatmap_{clf_name}.png")
    plt.savefig(fname, dpi=150); plt.close(); logger.plot_saved(fname)


def plot_recall_specificity_tradeoff(df, clf_name, model,
                                     save_path, logger) -> None:
    """Scatter Recall vs Specificity — trade-off clínico."""
    if "Recall" not in df.columns:
        return
    markers = ["o","s","^","D","v","P","X","*","h","H","<",">","8","p"]
    fig, ax  = plt.subplots(figsize=(8, 6))
    for i, (_, row) in enumerate(df.iterrows()):
        ax.scatter(float(row["Specificity"]), float(row["Recall"]),
                   s=150, color=_pipe_color(row["Pipeline"]),
                   marker=markers[i % len(markers)],
                   label=row["Pipeline"], zorder=3,
                   edgecolors="white", linewidths=0.5)
        ax.annotate(row["Pipeline"],
                    (float(row["Specificity"]), float(row["Recall"])),
                    textcoords="offset points", xytext=(6, 4), fontsize=6)
    ax.axvline(0.5, color="gray", lw=0.8, linestyle="--", alpha=0.4)
    ax.axhline(0.5, color="gray", lw=0.8, linestyle="--", alpha=0.4)
    ax.set_xlabel("Specificity  (↑ menos falsos positivos)")
    ax.set_ylabel("Recall  (↑ menos falsos negativos)")
    ax.set_xlim(0, 1.05); ax.set_ylim(0, 1.05)
    ax.set_title(f"Trade-off Recall vs Specificity\n{clf_name} ({model}) [Test Set]")
    ax.legend(loc="lower left", fontsize=6, ncol=2)
    ax.grid(True, alpha=0.25); ax.set_axisbelow(True)
    ax.fill_between([0.5,1.05],[0.5,0.5],[1.05,1.05],alpha=0.05,color="green")
    ax.text(0.97,0.97,"Ideal",ha="right",va="top",fontsize=9,
            color="green",alpha=0.6)
    plt.tight_layout()
    fname = os.path.join(save_path, f"recall_specificity_tradeoff_{clf_name}.png")
    plt.savefig(fname, dpi=150); plt.close(); logger.plot_saved(fname)


# =============================================================================
# Cross-validation
# =============================================================================

def run_cross_validation(X_trainval, y_trainval, clf_proto,
                         clf_name, model, strategy, balance_target,
                         extra_params, pipe_name, save_path, logger):
    skf             = StratifiedKFold(n_splits=N_FOLDS, shuffle=True,
                                      random_state=RANDOM_STATE)
    fold_metrics    = []
    fold_roc_curves = []

    for fold_idx, (tr_idx, val_idx) in enumerate(
            skf.split(X_trainval, y_trainval)):
        X_tr, X_val = X_trainval[tr_idx],  X_trainval[val_idx]
        y_tr, y_val = y_trainval[tr_idx],  y_trainval[val_idx]

        mean, std, scaler = fit_normalizer(X_tr)
        X_tr  = apply_normalizer(X_tr,  mean, std, scaler)
        X_val = apply_normalizer(X_val, mean, std, scaler)

        target = resolve_target(balance_target, y_tr)
        if strategy != "none" and target is not None:
            X_tr, y_tr = balance_with_kmeans(
                X_tr, y_tr, target=target,
                strategy=strategy, logger=logger,
                extra_params=extra_params,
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

    plot_roc_curve(fold_roc_curves, clf_name, model, pipe_name,
                   save_path, logger)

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
                        save_path, logger):
    mean, std, scaler = fit_normalizer(X_trainval)
    X_tr = apply_normalizer(X_trainval, mean, std, scaler)
    X_te = apply_normalizer(X_test,     mean, std, scaler)
    y_tr = y_trainval

    target = resolve_target(balance_target, y_tr)
    if strategy != "none" and target is not None:
        X_tr, y_tr = balance_with_kmeans(
            X_tr, y_tr, target=target,
            strategy=strategy, logger=logger,
            extra_params=extra_params,
        )

    clf = clf_proto.__class__(**clf_proto.get_params())
    clf.fit(X_tr, y_tr)
    y_pred  = clf.predict(X_te)
    y_proba = (np.clip(clf.predict_proba(X_te)[:, 1], 1e-6, 1 - 1e-6)
               if hasattr(clf, "predict_proba")
               else np.zeros_like(y_pred, dtype=float))

    metrics        = compute_metrics(y_test, y_pred, y_proba)
    scalar_metrics = {k: v for k, v in metrics.items()
                      if k not in ("FPR", "TPR")}

    logger.test_result(pipe_name, scalar_metrics)
    fpath = os.path.join(save_path, f"test_metrics_{clf_name}.csv")
    pd.DataFrame([scalar_metrics]).to_csv(fpath, index=False)
    logger.save(fpath)

    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm, clf_name, model, pipe_name,
                          save_path, logger)
    return scalar_metrics


# =============================================================================
# Relatório comparativo
# =============================================================================

def save_comparison(results, clf_name, model, save_path, logger) -> None:
    rows = [{"Pipeline": name, **metrics}
            for name, metrics in results.items()]
    df   = pd.DataFrame(rows)
    fpath = os.path.join(save_path, f"comparison_{clf_name}.csv")
    df.to_csv(fpath, index=False); logger.save(fpath)

    plot_comparison_bar(df, clf_name, model, save_path, logger)
    plot_strategy_radar(df, clf_name, model, save_path, logger)
    plot_weighted_heatmap(df, clf_name, model, save_path, logger)
    plot_recall_specificity_tradeoff(df, clf_name, model, save_path, logger)
    logger.comparison_table(clf_name, model, results)


# =============================================================================
# Helpers
# =============================================================================

def build_class_groups(c1, c0):
    g = {cls: 1 for cls in c1}
    g.update({cls: 0 for cls in c0})
    return g


def get_experiment_folders(root):
    return [os.path.join(root, d)
            for d in sorted(os.listdir(root))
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

    logger.exp_start(len(valid_exps), len(MODELS), PIPELINES)

    total_rows = 0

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
                X, y, test_size=TEST_SIZE,
                stratify=y, random_state=RANDOM_STATE
            )
            uq, ct = np.unique(y_tv, return_counts=True)
            logger.split_info(len(X_tv), len(X_te),
                              dict(zip(uq.tolist(), ct.tolist())))

            for clf_name, clf_proto in CLASSIFIERS.items():
                logger.clf_start(clf_name)
                pipeline_results = {}

                for strategy, balance_target, extra in PIPELINES:
                    pipe_name = pipeline_label(strategy, balance_target, extra)
                    pipe_save = os.path.join(exp_path, model, pipe_name)
                    os.makedirs(pipe_save, exist_ok=True)

                    extra_str = (f"α={extra.get('alpha','')} "
                                 f"β={extra.get('beta','')}"
                                 if extra else "")
                    logger.pipeline_start(pipe_name, strategy,
                                          balance_target, extra_str)

                    run_cross_validation(
                        X_tv, y_tv, clf_proto, clf_name, model,
                        strategy, balance_target, extra,
                        pipe_name, pipe_save, logger,
                    )
                    test_metrics = run_test_evaluation(
                        X_tv, y_tv, X_te, y_te,
                        clf_proto, clf_name, model,
                        strategy, balance_target, extra,
                        pipe_name, pipe_save, logger,
                    )
                    pipeline_results[pipe_name] = test_metrics
                    total_rows += 1

                model_save = os.path.join(exp_path, model)
                save_comparison(pipeline_results, clf_name,
                                model, model_save, logger)

    logger.exp_end(total_rows)


if __name__ == "__main__":
    main()