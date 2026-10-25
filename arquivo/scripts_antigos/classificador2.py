"""
Skin Cancer Classification Pipeline
====================================
Classificação binária de câncer de pele usando features extraídas
por modelos de visão (Swin, ViT, TNT, DeiT, CaiT, DINO).

Estratégias de seleção K-Means implementadas
---------------------------------------------
  closest     → ponto mais próximo do centróide (mais típico)
  farthest    → ponto mais distante do centróide (fronteira do cluster)
  random      → amostra aleatória dentro do cluster (baseline)
  medoid      → ponto real mais central (menor soma de distâncias aos vizinhos)
  borderline  → ponto mais próximo de amostras da classe oposta

Estrutura de saída
------------------
experimentos/
└── <experimento>/
    └── <modelo>/
        ├── unbalanced/
        ├── kmeans_closest_min/
        ├── kmeans_closest_78/
        ├── kmeans_farthest_min/
        ├── kmeans_random_min/
        ├── kmeans_medoid_min/
        ├── kmeans_borderline_min/
        │   ├── cv_folds_<clf>.csv
        │   ├── cv_summary_<clf>.txt
        │   ├── roc_curve_<clf>.png
        │   ├── test_metrics_<clf>.csv
        │   └── confusion_matrix_TEST_<clf>.png
        ├── comparison_<clf>.[csv|png]
        ├── target_vs_metric_<clf>.png
        ├── strategy_comparison_<clf>.png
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

    # ── alto nível ────────────────────────────────────────────────────────────

    def exp_start(self, n_exp: int, n_models: int, pipelines: list):
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._w(self._hr("═", C.CYAN))
        self._w(f"{C.BG_BLUE}{C.BOLD}{C.WHITE}  {'SKIN CANCER — K-MEANS STRATEGY COMPARISON PIPELINE':^80}  {C.RESET}")
        self._w(f"{C.CYAN}  Experiments: {n_exp}  |  Models: {n_models}  |  Pipelines: {len(pipelines)}{C.RESET}")
        self._w(f"{C.GRAY}  Started: {now}{C.RESET}")
        self._w(self._hr("═", C.CYAN))

    def exp_end(self, total_rows: int):
        self._w(self._hr("═", C.GREEN))
        self._w(f"{C.BG_GREEN}{C.BOLD}{C.WHITE}  {'PIPELINE COMPLETE':^80}  {C.RESET}")
        self._w(f"{C.GREEN}  Total result rows: {total_rows}   Wall time: {self._elapsed()}{C.RESET}")
        self._w(self._hr("═", C.GREEN))
        self._f.close()

    def experiment_start(self, name: str, idx: int, total: int,
                         classe_1: list, classe_0: list):
        self._w("")
        self._w(self._hr("═", C.MAGENTA))
        self._w(f"{C.BG_MAG}{C.BOLD}{C.WHITE}  EXPERIMENT [{idx}/{total}]  {name:<58}  {C.RESET}"
                f"{C.GRAY}  {self._ts()}{C.RESET}")
        self._w(f"{C.MAGENTA}  Classe 1 (positiva): {C.WHITE}{classe_1}{C.RESET}")
        self._w(f"{C.MAGENTA}  Classe 0 (negativa): {C.WHITE}{classe_0}{C.RESET}")
        self._w(self._hr("═", C.MAGENTA))

    def model_start(self, name: str, idx: int, total: int):
        self._w("")
        self._w(self._hr("─", C.CYAN))
        self._w(f"{C.BOLD}{C.CYAN}  MODEL [{idx}/{total}]  {name.upper():<60}{C.RESET}"
                f"{C.GRAY}  {self._ts()}{C.RESET}")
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

    def pipeline_start(self, name: str, strategy: str, target):
        strat_colors = {
            "closest":   C.GREEN,
            "farthest":  C.RED,
            "random":    C.GRAY,
            "medoid":    C.CYAN,
            "borderline": C.MAGENTA,
        }
        sc  = strat_colors.get(strategy, C.WHITE)
        tgt = str(target) if target is not None else "—"
        self._w(f"    {C.BG_CYAN}{C.BOLD}{C.WHITE}  Pipeline: {name:<32}  "
                f"strategy={sc}{strategy:<10}{C.RESET}{C.BG_CYAN}{C.WHITE}"
                f"  target={tgt:<6}  {C.RESET}")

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
        self._w(f"      {C.GRAY}CV mean [{pipe_name}]:{C.RESET}  "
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
        self._w(f"  {C.GRAY}{'-'*82}{C.RESET}")
        hdr = (f"  {'Pipeline':<34} {'BACC':>7}  {'MCC':>7}  "
               f"{'Recall':>7}  {'Specif':>7}  {'AUC':>7}  {'F1':>7}")
        self._w(f"{C.GRAY}{hdr}{C.RESET}")
        self._w(f"  {C.GRAY}{'.'*82}{C.RESET}")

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
            if pipe_name == best_bacc: tags += f" {C.GREEN}★BACC{C.RESET}"
            if pipe_name == best_rec:  tags += f" {C.YELLOW}★REC{C.RESET}"
            self._w(f"  {C.WHITE}{pipe_name:<34}{C.RESET}{tags:<2}"
                    f"{C.WHITE}{bacc:>7.4f}{C.RESET}  "
                    f"{mc}{mcc:>+7.4f}{C.RESET}  "
                    f"{rc}{rec:>7.4f}{C.RESET}  "
                    f"{C.GRAY}{spe:>7.4f}{C.RESET}  "
                    f"{C.GRAY}{auc_:>7.4f}{C.RESET}  "
                    f"{C.GRAY}{f1:>7.4f}{C.RESET}")
        self._w(f"  {C.GRAY}{'-'*82}{C.RESET}")
        self._w("")

    def plot_saved(self, path: str):
        self._w(f"  {C.BLUE}[PLOT]{C.RESET} {C.DIM}{path}{C.RESET}")

    def save(self, path: str):
        self._w(f"  {C.GREEN}[SAVE]{C.RESET} {C.DIM}{path}{C.RESET}")

    def info(self, msg: str):  self._w(f"  {C.GRAY}[INFO]{C.RESET} {msg}")
    def warn(self, msg: str):  self._w(f"  {C.YELLOW}[WARN]{C.RESET} {msg}")
    def skip(self, msg: str):  self._w(f"  {C.DIM}[SKIP]{C.RESET} {C.GRAY}{msg}{C.RESET}")


# =============================================================================
# Configurações
# =============================================================================

FEATURE_BASE_FOLDER = "/home/vitorgabriel/Mestrado/skin_cancer_detection/codigos_mestrado/features/"
EXPERIMENTS_ROOT    = "/home/vitorgabriel/Mestrado/skin_cancer_detection/experimentos_fluo/"

MODELS = ["swin", "vit", "tnt", "deit", "cait", "dino"]

EXPERIMENT_CLASSES = {
    "1 - cancer x n-cancer":              (["CCE", "BCC", "MEL"], ["ACK", "SEK", "NEV"]),
    "2 - carcinoma x n-carcinoma":        (["CCE", "BCC"],        ["ACK", "SEK", "NEV", "MEL"]),
    "3 - carcinoma x ack":               (["CCE", "BCC"],        ["ACK"]),
    "4 - carcinomas x keratosis":        (["CCE", "BCC"],        ["ACK", "SEK"]),
    "5 - melanoma x nev":                (["MEL"],               ["NEV"]),
    "6 - seborreic_keratosis x melanoma": (["MEL"],              ["SEK"]),
    "7 - melanoma x nev_sek":            (["MEL"],               ["SEK", "NEV"]),
}

CLASSIFIERS = {
    "SVM": SVC(probability=True, random_state=42),
    "KNN": KNeighborsClassifier(),
    "MLP": MLPClassifier(random_state=42, max_iter=500),
}

# Cada entrada: (strategy, target)
#   strategy → "closest" | "farthest" | "random" | "medoid" | "borderline"
#   target   → None (sem balanceamento) | "min" | int
PIPELINES = [
    # ── baseline ──────────────────────────────────────────────────
    (None,          None),   # sem balanceamento

    # ── estratégias com target = classe minoritária ────────────────
    ("closest",     "min"),  # atual: representante típico
    ("farthest",    "min"),  # representante de fronteira
    ("random",      "min"),  # seleção aleatória (baseline de sub-amostragem)
    ("medoid",      "min"),  # ponto real mais central do cluster
    ("borderline",  "min"),  # ponto mais próximo da classe oposta

    # ── closest com diferentes targets ────────────────────────────
    ("closest",     78),
    ("closest",     100),
    ("closest",     159),

    # ── farthest com diferentes targets ───────────────────────────
    ("farthest",    78),
    ("farthest",    100),
    ("farthest",    159),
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
        feat_path  = os.path.join(feature_folder, f"{class_name}_features_{folder_name}.npy")
        label_path = os.path.join(feature_folder, f"{class_name}_labels_{folder_name}.npy")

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
# Estratégias de seleção dentro do cluster
# =============================================================================

def _select_closest(X_cls: np.ndarray, idx: np.ndarray,
                    center: np.ndarray, **_) -> int:
    """Ponto mais próximo do centróide — mais típico/representativo."""
    dist = np.linalg.norm(X_cls[idx] - center, axis=1)
    return idx[np.argmin(dist)]


def _select_farthest(X_cls: np.ndarray, idx: np.ndarray,
                     center: np.ndarray, **_) -> int:
    """Ponto mais distante do centróide — região de fronteira do cluster."""
    dist = np.linalg.norm(X_cls[idx] - center, axis=1)
    return idx[np.argmax(dist)]


def _select_random(X_cls: np.ndarray, idx: np.ndarray,
                   rng: np.random.Generator, **_) -> int:
    """Amostra aleatória dentro do cluster — baseline sem viés geométrico."""
    return rng.choice(idx)


def _select_medoid(X_cls: np.ndarray, idx: np.ndarray, **_) -> int:
    """
    Ponto real mais central: minimiza a soma das distâncias
    euclidianas aos demais pontos do cluster.
    Mais robusto a outliers que o centróide virtual.
    """
    pts  = X_cls[idx]
    dist = np.sum(
        np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2),
        axis=1
    )
    return idx[np.argmin(dist)]


def _select_borderline(X_cls: np.ndarray, idx: np.ndarray,
                       X_other: np.ndarray, **_) -> int:
    """
    Ponto mais próximo de amostras da classe oposta.
    Seleciona exemplos difíceis na fronteira de decisão inter-classe.
    Requer X_other (amostras de todas as outras classes no fold).
    """
    if X_other is None or len(X_other) == 0:
        # fallback para closest se não houver referência inter-classe
        return idx[0]
    pts      = X_cls[idx]
    # distância mínima de cada ponto até qualquer amostra da outra classe
    min_dist = np.min(
        np.linalg.norm(pts[:, None, :] - X_other[None, :, :], axis=2),
        axis=1
    )
    return idx[np.argmin(min_dist)]


SELECTION_FNS = {
    "closest":    _select_closest,
    "farthest":   _select_farthest,
    "random":     _select_random,
    "medoid":     _select_medoid,
    "borderline": _select_borderline,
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
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sub-amostra classes majoritárias via K-Means até `target` amostras.
    n_clusters = target → cada cluster entrega 1 representante,
    selecionado pela `strategy` escolhida.

    Args:
        X:            Features normalizadas.
        y:            Rótulos binários.
        target:       Número de amostras desejado por classe após balanceamento.
        strategy:     Como selecionar 1 representante por cluster.
                      "closest" | "farthest" | "random" | "medoid" | "borderline"
        random_state: Semente aleatória.
        logger:       Logger opcional para rastreabilidade.
    """
    if strategy not in SELECTION_FNS:
        raise ValueError(f"Strategy '{strategy}' inválida. "
                         f"Opções: {list(SELECTION_FNS.keys())}")

    rng              = np.random.default_rng(random_state)
    select_fn        = SELECTION_FNS[strategy]
    unique_classes, class_counts = np.unique(y, return_counts=True)
    effective_target = min(target, int(class_counts.min()))

    X_out, y_out = [], []

    for cls, n_samples in zip(unique_classes, class_counts):
        X_cls = X[y == cls]
        y_cls = y[y == cls]

        # Amostras de todas as outras classes (para estratégia borderline)
        X_other = X[y != cls] if strategy == "borderline" else None

        if n_samples <= effective_target:
            if logger:
                logger.balance_info(cls, n_samples, n_samples, strategy)
            X_out.append(X_cls)
            y_out.append(y_cls)
            continue

        # K-Means com n_clusters = effective_target
        kmeans         = KMeans(n_clusters=effective_target,
                                random_state=random_state, n_init=10)
        cluster_labels = kmeans.fit_predict(X_cls)
        centers        = kmeans.cluster_centers_

        selected = []
        for c in range(effective_target):
            idx = np.where(cluster_labels == c)[0]
            if len(idx) == 0:
                continue

            chosen = select_fn(
                X_cls   = X_cls,
                idx     = idx,
                center  = centers[c],
                rng     = rng,
                X_other = X_other,
            )
            selected.append(chosen)

        selected = np.array(selected)

        # Ajuste fino para garantir exatamente effective_target amostras
        if len(selected) < effective_target:
            remaining = np.setdiff1d(np.arange(n_samples), selected)
            n_extra   = effective_target - len(selected)
            extra     = rng.choice(remaining,
                                   min(n_extra, len(remaining)),
                                   replace=False)
            selected  = np.concatenate([selected, extra])
        elif len(selected) > effective_target:
            selected = rng.choice(selected, effective_target, replace=False)

        if logger:
            logger.balance_info(cls, n_samples, len(selected), strategy)

        X_out.append(X_cls[selected])
        y_out.append(y_cls[selected])

    return np.vstack(X_out), np.hstack(y_out)


# =============================================================================
# Resolução de target e nome da pipeline
# =============================================================================

def resolve_target(target, y_train: np.ndarray):
    """None → None | 'min' → tamanho minoritária | int → min(int, minoritária)"""
    if target is None:
        return None
    minority = int(np.unique(y_train, return_counts=True)[1].min())
    if target == "min":
        return minority
    return min(int(target), minority)


def pipeline_label(strategy, target) -> str:
    if strategy is None:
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

    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc     = auc(fpr, tpr)
    logloss     = log_loss(y_true, y_proba) if not np.all(y_proba == 0) else np.nan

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
}

def _pipe_color(pipe_name: str) -> str:
    for key, color in STRATEGY_COLORS.items():
        if key in pipe_name:
            return color
    return "#888888"


def plot_roc_curve(fold_curves: list[dict], clf_name: str, model: str,
                   pipe_name: str, save_path: str, logger: Logger) -> None:
    mean_fpr   = np.linspace(0, 1, 100)
    tprs, aucs = [], []

    plt.figure(figsize=(8, 6))
    for i, curve in enumerate(fold_curves):
        interp_tpr    = np.interp(mean_fpr, curve["fpr"], curve["tpr"])
        interp_tpr[0] = 0.0
        tprs.append(interp_tpr)
        aucs.append(curve["auc"])
        plt.plot(curve["fpr"], curve["tpr"], lw=1, alpha=0.3,
                 label=f"Fold {i+1} (AUC={curve['auc']:.2f})")

    mean_tpr     = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    mean_auc     = auc(mean_fpr, mean_tpr)
    std_tpr      = np.std(tprs, axis=0)

    plt.plot(mean_fpr, mean_tpr, color="b", lw=2, alpha=0.8,
             label=f"Mean ROC (AUC={mean_auc:.2f}±{np.std(aucs):.2f})")
    plt.fill_between(mean_fpr,
                     np.maximum(mean_tpr - std_tpr, 0),
                     np.minimum(mean_tpr + std_tpr, 1),
                     color="grey", alpha=0.2, label="±1 STD")
    plt.plot([0, 1], [0, 1], "--", lw=2, color="r", alpha=0.8, label="Chance")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(f"Mean ROC — {clf_name} ({model})\n[{pipe_name}]")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    fname = os.path.join(save_path, f"roc_curve_{clf_name}.png")
    plt.savefig(fname, dpi=150); plt.close()
    logger.plot_saved(fname)


def plot_confusion_matrix(cm: np.ndarray, clf_name: str, model: str,
                          pipe_name: str, save_path: str,
                          logger: Logger, suffix: str = "TEST") -> None:
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=14)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred 0", "Pred 1"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["True 0", "True 1"])
    ax.set_title(f"CM — {clf_name} ({model})\n[{suffix} | {pipe_name}]")
    plt.tight_layout()
    fname = os.path.join(save_path, f"confusion_matrix_{suffix}_{clf_name}.png")
    plt.savefig(fname, dpi=150); plt.close()
    logger.plot_saved(fname)


def plot_comparison_bar(df: pd.DataFrame, clf_name: str, model: str,
                        save_path: str, logger: Logger) -> None:
    """Barras agrupadas: todas as pipelines × todas as métricas."""
    METRICS = ["Balanced_Accuracy", "Recall", "Specificity",
               "F1_Score", "MCC", "AUC", "Accuracy"]
    available = [m for m in METRICS if m in df.columns]

    n_pipes = len(df)
    x       = np.arange(len(available))
    width   = 0.8 / n_pipes

    fig, ax = plt.subplots(figsize=(14, 5))
    for i, (_, row) in enumerate(df.iterrows()):
        vals   = row[available].values.astype(float)
        offset = (i - n_pipes / 2 + 0.5) * width
        color  = _pipe_color(row["Pipeline"])
        bars   = ax.bar(x + offset, vals, width, label=row["Pipeline"],
                        color=color, alpha=0.85)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004,
                    f"{h:.2f}", ha="center", va="bottom",
                    fontsize=6, rotation=90)

    ax.set_xticks(x); ax.set_xticklabels(available, rotation=15, ha="right")
    ax.set_ylim(0, 1.22); ax.set_ylabel("Score")
    ax.set_title(f"Comparativo de Pipelines — {clf_name} ({model}) [Test Set]")
    ax.legend(loc="upper right", fontsize=7, ncol=2)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4); ax.set_axisbelow(True)
    plt.tight_layout()
    fname = os.path.join(save_path, f"comparison_{clf_name}.png")
    plt.savefig(fname, dpi=150); plt.close()
    logger.plot_saved(fname)


def plot_strategy_comparison(df: pd.DataFrame, clf_name: str, model: str,
                             save_path: str, logger: Logger) -> None:
    """
    Radar/spider chart comparando as 5 estratégias K-Means (target=min)
    nas métricas principais. Permite ver de uma vez qual estratégia
    tem o melhor perfil global.
    """
    METRICS  = ["Balanced_Accuracy", "Recall", "Specificity", "MCC", "AUC", "F1_Score"]
    available = [m for m in METRICS if m in df.columns]
    n_metrics = len(available)

    # Filtra apenas pipelines com target=min e unbalanced
    mask = df["Pipeline"].str.contains("_min") | (df["Pipeline"] == "unbalanced")
    df_r = df[mask].copy()
    if df_r.empty or n_metrics < 3:
        return

    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]  # fechar o polígono

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    for _, row in df_r.iterrows():
        vals   = [float(row[m]) for m in available]
        vals  += vals[:1]
        color  = _pipe_color(row["Pipeline"])
        ls     = "--" if row["Pipeline"] == "unbalanced" else "-"
        ax.plot(angles, vals, ls, lw=2, color=color, label=row["Pipeline"])
        ax.fill(angles, vals, alpha=0.07, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(available, size=10)
    ax.set_ylim(0, 1)
    ax.set_title(f"Estratégias K-Means (target=min)\n{clf_name} ({model}) [Test Set]",
                 pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=8)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    fname = os.path.join(save_path, f"strategy_radar_{clf_name}.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight"); plt.close()
    logger.plot_saved(fname)


def plot_target_vs_metric(df: pd.DataFrame, clf_name: str, model: str,
                          save_path: str, logger: Logger) -> None:
    """
    Linhas: eixo X = target, eixo Y = métrica.
    Uma linha por estratégia × métrica. Inclui baseline tracejado.
    """
    KEY_METRICS = ["Balanced_Accuracy", "Recall", "Specificity", "MCC", "AUC"]
    available   = [m for m in KEY_METRICS if m in df.columns]

    # Extrai target numérico do nome da pipeline
    def target_num(name):
        if "min" in name: return 0
        parts = name.split("_")
        for p in reversed(parts):
            if p.isdigit(): return int(p)
        return -1

    df_bal = df[df["Pipeline"] != "unbalanced"].copy()
    df_bal["_t"] = df_bal["Pipeline"].apply(target_num)
    df_bal = df_bal.sort_values("_t")

    strategies = [s for s in ["closest", "farthest", "random", "medoid", "borderline"]
                  if df_bal["Pipeline"].str.contains(s).any()]

    if not strategies:
        return

    fig, axes = plt.subplots(1, len(available), figsize=(4 * len(available), 4),
                             sharey=True)
    if len(available) == 1:
        axes = [axes]

    for ax, metric in zip(axes, available):
        unbal_val = float(df.loc[df["Pipeline"] == "unbalanced", metric].values[0]) \
                    if "unbalanced" in df["Pipeline"].values else None
        if unbal_val is not None:
            ax.axhline(unbal_val, color="gray", lw=1.2,
                       linestyle="--", alpha=0.6, label="unbalanced")

        for strat in strategies:
            sub = df_bal[df_bal["Pipeline"].str.contains(strat)]
            if sub.empty: continue
            x_labels = sub["Pipeline"].str.replace(f"kmeans_{strat}_", "").tolist()
            x_pos    = np.arange(len(x_labels))
            vals     = sub[metric].values.astype(float)
            color    = STRATEGY_COLORS.get(strat, "#888")
            ax.plot(x_pos, vals, "-o", lw=1.8, ms=6,
                    color=color, label=strat)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(x_labels, fontsize=8, rotation=15)

        ax.set_title(metric, fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.yaxis.grid(True, linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Score")
    axes[-1].legend(loc="lower right", fontsize=7)
    fig.suptitle(f"Métricas vs Target por Estratégia — {clf_name} ({model})",
                 fontsize=10)
    plt.tight_layout()
    fname = os.path.join(save_path, f"target_vs_metric_{clf_name}.png")
    plt.savefig(fname, dpi=150); plt.close()
    logger.plot_saved(fname)


def plot_recall_specificity_tradeoff(df: pd.DataFrame, clf_name: str,
                                     model: str, save_path: str,
                                     logger: Logger) -> None:
    """Scatter Recall vs Specificity por pipeline — trade-off clínico."""
    if "Recall" not in df.columns:
        return

    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "H"]
    fig, ax = plt.subplots(figsize=(7, 6))

    for i, (_, row) in enumerate(df.iterrows()):
        rec   = float(row["Recall"])
        spe   = float(row["Specificity"])
        color = _pipe_color(row["Pipeline"])
        ax.scatter(spe, rec, s=140, color=color,
                   marker=markers[i % len(markers)],
                   label=row["Pipeline"], zorder=3,
                   edgecolors="white", linewidths=0.5)
        ax.annotate(row["Pipeline"], (spe, rec),
                    textcoords="offset points", xytext=(6, 4), fontsize=6.5)

    ax.axvline(0.5, color="gray", lw=0.8, linestyle="--", alpha=0.4)
    ax.axhline(0.5, color="gray", lw=0.8, linestyle="--", alpha=0.4)
    ax.set_xlabel("Specificity  (↑ menos falsos positivos)")
    ax.set_ylabel("Recall / Sensibilidade  (↑ menos falsos negativos)")
    ax.set_xlim(0, 1.05); ax.set_ylim(0, 1.05)
    ax.set_title(f"Trade-off Recall vs Specificity\n{clf_name} ({model}) [Test Set]")
    ax.legend(loc="lower left", fontsize=6.5, ncol=2)
    ax.grid(True, alpha=0.25); ax.set_axisbelow(True)
    ax.fill_between([0.5, 1.05], [0.5, 0.5], [1.05, 1.05],
                    alpha=0.05, color="green")
    ax.text(0.97, 0.97, "Ideal", ha="right", va="top",
            fontsize=9, color="green", alpha=0.6)
    plt.tight_layout()
    fname = os.path.join(save_path, f"recall_specificity_tradeoff_{clf_name}.png")
    plt.savefig(fname, dpi=150); plt.close()
    logger.plot_saved(fname)


# =============================================================================
# Cross-validation
# =============================================================================

def run_cross_validation(
    X_trainval: np.ndarray,
    y_trainval: np.ndarray,
    clf_proto,
    clf_name: str,
    model: str,
    strategy,
    balance_target,
    pipe_name: str,
    save_path: str,
    logger: Logger,
) -> pd.DataFrame:
    skf             = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_metrics    = []
    fold_roc_curves = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_trainval, y_trainval)):
        X_tr, X_val = X_trainval[train_idx], X_trainval[val_idx]
        y_tr, y_val = y_trainval[train_idx], y_trainval[val_idx]

        mean, std, scaler = fit_normalizer(X_tr)
        X_tr  = apply_normalizer(X_tr,  mean, std, scaler)
        X_val = apply_normalizer(X_val, mean, std, scaler)

        target = resolve_target(balance_target, y_tr)
        if strategy is not None and target is not None:
            X_tr, y_tr = balance_with_kmeans(
                X_tr, y_tr, target=target,
                strategy=strategy, logger=logger,
            )

        clf = clf_proto.__class__(**clf_proto.get_params())
        clf.fit(X_tr, y_tr)

        y_pred  = clf.predict(X_val)
        y_proba = (
            np.clip(clf.predict_proba(X_val)[:, 1], 1e-6, 1 - 1e-6)
            if hasattr(clf, "predict_proba")
            else np.zeros_like(y_pred, dtype=float)
        )

        metrics = compute_metrics(y_val, y_pred, y_proba)
        scalar  = {k: v for k, v in metrics.items() if k not in ("FPR", "TPR")}
        fold_metrics.append(scalar)
        fold_roc_curves.append({"fpr": metrics["FPR"],
                                 "tpr": metrics["TPR"],
                                 "auc": metrics["AUC"]})
        logger.fold_progress(fold_idx + 1, N_FOLDS, scalar)

    plot_roc_curve(fold_roc_curves, clf_name, model, pipe_name, save_path, logger)

    df_folds = pd.DataFrame(fold_metrics)
    df_folds.insert(0, "Fold", range(1, N_FOLDS + 1))
    fpath = os.path.join(save_path, f"cv_folds_{clf_name}.csv")
    df_folds.to_csv(fpath, index=False)
    logger.save(fpath)

    with open(os.path.join(save_path, f"cv_summary_{clf_name}.txt"), "w") as f:
        f.write(f"Cross-Validation Summary — {clf_name} ({model}) [{pipe_name}]\n")
        f.write("=" * 55 + "\n")
        for col in df_folds.columns[1:]:
            vals = df_folds[col].dropna()
            f.write(f"{col:25s}: {vals.mean():.4f} ± {vals.std():.4f}\n")

    logger.pipeline_cv_summary(pipe_name, df_folds)
    return df_folds


# =============================================================================
# Avaliação final no teste
# =============================================================================

def run_test_evaluation(
    X_trainval: np.ndarray,
    y_trainval: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    clf_proto,
    clf_name: str,
    model: str,
    strategy,
    balance_target,
    pipe_name: str,
    save_path: str,
    logger: Logger,
) -> dict:
    mean, std, scaler = fit_normalizer(X_trainval)
    X_tr = apply_normalizer(X_trainval, mean, std, scaler)
    X_te = apply_normalizer(X_test,     mean, std, scaler)
    y_tr = y_trainval

    target = resolve_target(balance_target, y_tr)
    if strategy is not None and target is not None:
        X_tr, y_tr = balance_with_kmeans(
            X_tr, y_tr, target=target,
            strategy=strategy, logger=logger,
        )

    clf = clf_proto.__class__(**clf_proto.get_params())
    clf.fit(X_tr, y_tr)

    y_pred  = clf.predict(X_te)
    y_proba = (
        np.clip(clf.predict_proba(X_te)[:, 1], 1e-6, 1 - 1e-6)
        if hasattr(clf, "predict_proba")
        else np.zeros_like(y_pred, dtype=float)
    )

    metrics        = compute_metrics(y_test, y_pred, y_proba)
    scalar_metrics = {k: v for k, v in metrics.items() if k not in ("FPR", "TPR")}

    logger.test_result(pipe_name, scalar_metrics)

    pd.DataFrame([scalar_metrics]).to_csv(
        os.path.join(save_path, f"test_metrics_{clf_name}.csv"), index=False
    )
    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm, clf_name, model, pipe_name, save_path, logger)

    return scalar_metrics


# =============================================================================
# Relatório comparativo
# =============================================================================

def save_comparison(results: dict, clf_name: str, model: str,
                    save_path: str, logger: Logger) -> None:
    rows = [{"Pipeline": name, **metrics} for name, metrics in results.items()]
    df   = pd.DataFrame(rows)
    fpath = os.path.join(save_path, f"comparison_{clf_name}.csv")
    df.to_csv(fpath, index=False)
    logger.save(fpath)

    plot_comparison_bar(df, clf_name, model, save_path, logger)
    plot_strategy_comparison(df, clf_name, model, save_path, logger)
    plot_target_vs_metric(df, clf_name, model, save_path, logger)
    plot_recall_specificity_tradeoff(df, clf_name, model, save_path, logger)
    logger.comparison_table(clf_name, model, results)


# =============================================================================
# Helpers
# =============================================================================

def build_class_groups(classe_1: list, classe_0: list) -> dict:
    g = {cls: 1 for cls in classe_1}
    g.update({cls: 0 for cls in classe_0})
    return g


def get_experiment_folders(root: str) -> list[str]:
    return [
        os.path.join(root, d)
        for d in sorted(os.listdir(root))
        if os.path.isdir(os.path.join(root, d))
    ]


# =============================================================================
# Pipeline principal
# =============================================================================

def main() -> None:
    log_path = os.path.join(EXPERIMENTS_ROOT, "pipeline.log")
    logger   = Logger(log_path)

    experiment_folders = get_experiment_folders(EXPERIMENTS_ROOT)
    valid_exps = [os.path.basename(p) for p in experiment_folders
                  if os.path.basename(p) in EXPERIMENT_CLASSES]

    logger.exp_start(
        n_exp     = len(valid_exps),
        n_models  = len(MODELS),
        pipelines = PIPELINES,
    )

    total_rows = 0

    for exp_idx, exp_path in enumerate(experiment_folders, 1):
        exp_name = os.path.basename(exp_path)

        if exp_name not in EXPERIMENT_CLASSES:
            logger.skip(exp_name)
            continue

        classe_1, classe_0 = EXPERIMENT_CLASSES[exp_name]
        class_groups        = build_class_groups(classe_1, classe_0)

        logger.experiment_start(exp_name, exp_idx, len(experiment_folders),
                                classe_1, classe_0)

        for model_idx, model in enumerate(MODELS, 1):
            feature_folder = os.path.join(FEATURE_BASE_FOLDER, model)
            logger.model_start(model, model_idx, len(MODELS))

            X, y = load_features(feature_folder, class_groups, logger)
            if X.size == 0:
                logger.warn(f"Nenhum dado para '{model}'. Pulando.")
                continue

            # Split único e fixo — mesmo para todas as pipelines
            X_trainval, X_test, y_trainval, y_test = train_test_split(
                X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
            )
            unique, counts = np.unique(y_trainval, return_counts=True)
            logger.split_info(len(X_trainval), len(X_test),
                              dict(zip(unique.tolist(), counts.tolist())))

            for clf_name, clf_proto in CLASSIFIERS.items():
                logger.clf_start(clf_name)
                pipeline_results = {}

                for strategy, balance_target in PIPELINES:
                    pipe_name = pipeline_label(strategy, balance_target)
                    pipe_save = os.path.join(exp_path, model, pipe_name)
                    os.makedirs(pipe_save, exist_ok=True)

                    logger.pipeline_start(pipe_name,
                                          strategy or "none",
                                          balance_target)

                    run_cross_validation(
                        X_trainval, y_trainval,
                        clf_proto, clf_name, model,
                        strategy, balance_target,
                        pipe_name, pipe_save, logger,
                    )

                    test_metrics = run_test_evaluation(
                        X_trainval, y_trainval, X_test, y_test,
                        clf_proto, clf_name, model,
                        strategy, balance_target,
                        pipe_name, pipe_save, logger,
                    )
                    pipeline_results[pipe_name] = test_metrics
                    total_rows += 1

                model_save = os.path.join(exp_path, model)
                save_comparison(pipeline_results, clf_name, model,
                                model_save, logger)

    logger.exp_end(total_rows)


if __name__ == "__main__":
    main()