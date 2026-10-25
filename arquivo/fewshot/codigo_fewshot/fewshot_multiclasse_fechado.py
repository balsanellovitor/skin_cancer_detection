"""
Few-Shot Closed-Set Recognition — Multiclass Evaluation
========================================================
Protocol (E. Flores, 2026)

Reformulação closed-set
-----------------------
Versão anterior: open-set — MEL tratada como classe "novel" (label N).
    → Requer suporte novel, threshold τ, Novel_Recall como métrica principal.

Esta versão: closed-set — todas as 6 classes são "known".
    → MEL entra no conjunto de classes known (label fixo como as demais).
    → Sem classe novel, sem τ, sem sigmoid de novidade.
    → Classificação multiclasse pura: qual das N classes é esta amostra?
    → Matriz de confusão N×N.
    → Métricas macro-averaged sobre todas as N classes (sem Novel_Recall).

O que o classificador precisa fazer:
    Classificar corretamente cada amostra em uma das N classes conhecidas.
    Isso mede apenas a qualidade closed-set (discriminação entre classes).

Grupos de classificadores:
    Grupo A — Paramétrico (SVM, KNN, LR, LDA):
        Treino multiclasse balanceado: K medóides por classe.
        Predição multiclasse direta.

    Grupo B — Prototypical (Proto-Euc, Proto-Cos):
        Um protótipo por classe (média de todos os samples de treino).
        predict() retorna o label da classe do protótipo mais próximo.
        predict_proba() retorna softmax sobre todos os protótipos.

    Grupo C — Thresh-* (Cos/Euc-90/95/99):
        No closed-set, o threshold de novidade não tem sentido.
        Estes classificadores são tratados como PrototypicalClassifier
        equivalente (só nearest-prototype, sem rejeição).

Stage 1 — K-Fold estratificado sobre todas as N classes.
    Seleção de configuração por MCC médio nos folds.

Stage 2 — Avaliação final com a melhor configuração,
    usando o conjunto de teste retido (held-out split).
"""

import os
import re
import time
import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings

from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import MinMaxScaler, label_binarize
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold

from gnn_refiner_inductive import GNNRefiner

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)

warnings.filterwarnings("ignore")

# =========================================================
# ANSI
# =========================================================

N_COMPONENTS = 128


class C:
    RESET   = "\033[0m";  BOLD    = "\033[1m";  DIM     = "\033[2m"
    WHITE   = "\033[97m"; CYAN    = "\033[96m";  GREEN   = "\033[92m"
    YELLOW  = "\033[93m"; MAGENTA = "\033[95m";  RED     = "\033[91m"
    BLUE    = "\033[94m"; GRAY    = "\033[90m"
    BG_BLUE = "\033[44m"; BG_GREEN= "\033[42m";  BG_CYAN = "\033[46m"

def strip_ansi(t):
    return re.sub(r"\033\[[0-9;]*m", "", t)

# =========================================================
# LOGGER
# =========================================================

class Logger:
    W = 84

    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._f   = open(path, "w", encoding="utf-8")
        self._t0  = time.perf_counter()
        self._mt0 = None
        self._et0 = None
        self._kt0 = None

    def _elapsed(self):
        s = int(time.perf_counter() - self._t0)
        return f"{s//3600:02d}:{s%3600//60:02d}:{s%60:02d}"

    def _ts(self): return datetime.datetime.now().strftime("%H:%M:%S")

    def _w(self, raw):
        print(raw)
        self._f.write(strip_ansi(raw) + "\n")
        self._f.flush()

    def _hr(self, c="─", color=C.GRAY): return f"{color}{c*self.W}{C.RESET}"

    def exp_start(self, desc):
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._w(self._hr("═", C.CYAN))
        self._w(f"{C.BG_BLUE}{C.BOLD}{C.WHITE}  {'FEW-SHOT CLOSED-SET — MULTICLASS EVALUATION':^80}  {C.RESET}")
        self._w(f"{C.CYAN}  {desc}{C.RESET}")
        self._w(f"{C.GRAY}  Started: {now}{C.RESET}")
        self._w(self._hr("═", C.CYAN))

    def exp_end(self, n_models, n_rows):
        self._w(self._hr("═", C.GREEN))
        self._w(f"{C.BG_GREEN}{C.BOLD}{C.WHITE}  {'COMPLETE':^80}  {C.RESET}")
        self._w(f"{C.GREEN}  Models: {n_models}   Result rows: {n_rows}   Wall time: {self._elapsed()}{C.RESET}")
        self._w(self._hr("═", C.GREEN))
        self._f.close()

    def model_start(self, name, i, total):
        self._mt0 = time.perf_counter()
        self._w(self._hr())
        self._w(f"{C.BOLD}{C.MAGENTA}  MODEL [{i}/{total}]  {name.upper():<60}{C.RESET}{C.GRAY}  {self._ts()}{C.RESET}")
        self._w(self._hr())

    def model_end(self, name, n_folds, n_rows):
        t = time.perf_counter() - self._mt0
        self._w(f"{C.MAGENTA}  Done: {name.upper()}  folds={n_folds}  rows={n_rows}  time={t:.1f}s{C.RESET}")

    def data_loaded(self, stats):
        total = sum(stats.values())
        self._w(f"{C.CYAN}  [DATA] {len(stats)} classes  {total} total samples{C.RESET}")
        mx = max(stats.values())
        for cls, n in stats.items():
            bar = "█" * int(n/mx*28) + "░" * (28 - int(n/mx*28))
            self._w(f"{C.GRAY}         {cls:<6} {C.GREEN}{bar}{C.RESET} {n:>5}")

    def stage(self, label):
        self._w("")
        self._w(f"  {C.BG_CYAN}{C.BOLD}{C.WHITE}  {label:<80}  {C.RESET}")
        self._w("")

    def fold_start(self, i, total, classes):
        self._et0 = time.perf_counter()
        self._w("")
        self._w(f"  {C.BOLD}{C.YELLOW}FOLD {i}/{total}{C.RESET}"
                f"  Classes: {C.BLUE}{', '.join(classes)}{C.RESET}"
                f"{C.GRAY}  {self._ts()}{C.RESET}")
        self._w(f"  {C.GRAY}{'.'*80}{C.RESET}")

    def fold_end(self, i):
        t = time.perf_counter() - self._et0
        self._w(f"  {C.GRAY}Fold {i} done in {t:.1f}s{C.RESET}")

    def kclf_start(self, K, clf):
        self._kt0 = time.perf_counter()
        self._w(f"    {C.BOLD}K={K:<2}{C.RESET}  clf={C.CYAN}{clf:<14}{C.RESET}  running {N_RUNS} runs...")

    def kclf_end(self, K, clf, df_runs):
        t      = time.perf_counter() - self._kt0
        mu_mcc = df_runs["MCC"].mean()
        mu_auc = df_runs["Macro_AUC"].mean()
        mu_f1  = df_runs["Macro_F1"].mean()
        sd_mcc = df_runs["MCC"].std()
        sd_auc = df_runs["Macro_AUC"].std()
        mc = C.GREEN if mu_mcc >= 0.5 else (C.YELLOW if mu_mcc >= 0.2 else C.RED)
        ac = C.GREEN if mu_auc >= 0.75 else (C.YELLOW if mu_auc >= 0.6 else C.RED)
        self._w(f"    {C.GRAY}>{C.RESET} "
                f"MCC={mc}{mu_mcc:+.4f}±{sd_mcc:.4f}{C.RESET}  "
                f"mAUC={ac}{mu_auc:.4f}±{sd_auc:.4f}{C.RESET}  "
                f"mF1={C.WHITE}{mu_f1:.4f}{C.RESET}  "
                f"{C.GRAY}({t:.1f}s){C.RESET}")

    def run(self, r, nr, sup, tst, mcc):
        mc = C.GREEN if mcc >= 0.5 else (C.YELLOW if mcc >= 0.2 else C.RED)
        self._w(f"      run {C.WHITE}{r}/{nr:<4}{C.RESET}"
                f"  sup={C.GRAY}{sup}{C.RESET} tst={C.GRAY}{tst}{C.RESET}  |"
                f"  MCC={mc}{mcc:+.4f}{C.RESET}")

    def best_config(self, cfg):
        self._w("")
        self._w(f"  {C.BOLD}{C.GREEN}BEST CONFIG (by {SELECTION_METRIC} mean over K-Fold CV){C.RESET}")
        self._w(f"  {C.GRAY}{'-'*78}{C.RESET}")
        for k, v in cfg.items():
            self._w(f"    {k:<30}: {C.WHITE}{v}{C.RESET}")
        self._w(f"  {C.GRAY}{'-'*78}{C.RESET}")
        self._w("")

    def summary_table(self, label, df):
        self._w("")
        self._w(f"  {C.BOLD}{C.CYAN}{label}{C.RESET}")
        self._w(f"  {C.GRAY}{'-'*78}{C.RESET}")
        hdr = (f"  {'Clf':<14} {'K':>2}  "
               f"{'MCC':>9}  {'mAUC':>9}  {'mF1':>9}  {'BACC':>9}")
        self._w(f"{C.GRAY}{hdr}{C.RESET}")
        self._w(f"  {C.GRAY}{'.'*78}{C.RESET}")
        for _, r in df.iterrows():
            mc = C.GREEN if r["MCC_mean"] >= 0.5 else (C.YELLOW if r["MCC_mean"] >= 0.2 else C.RED)
            self._w(f"  {r['Classifier']:<14} {int(r['K_Shot']):>2}  "
                    f"{mc}{r['MCC_mean']:>+9.4f}{C.RESET}  "
                    f"{r['Macro_AUC_mean']:>9.4f}  {r['Macro_F1_mean']:>9.4f}  "
                    f"{r['Balanced_Accuracy_mean']:>9.4f}")
        self._w(f"  {C.GRAY}{'-'*78}{C.RESET}")

    def plot_saved(self, path):
        self._w(f"  {C.BLUE}[PLOT]{C.RESET} {C.DIM}{path}{C.RESET}")

    def save(self, path):
        self._w(f"  {C.GREEN}[SAVE]{C.RESET} {C.DIM}{path}{C.RESET}")

    def info(self, msg): self._w(f"  {C.GRAY}[INFO]{C.RESET} {msg}")
    def warn(self, msg): self._w(f"  {C.YELLOW}[WARN]{C.RESET} {msg}")


# =========================================================
# PROTOTYPICAL CLASSIFIER — multiclass closed-set
# =========================================================

class PrototypicalClassifier:
    """
    Nearest-prototype classifier — multiclass closed-set.

    predict()       → label da classe do protótipo mais próximo
    predict_proba() → softmax sobre distâncias negativas, shape (N_samples, N_classes)

    Não há classe novel: fit() usa apenas os labels presentes em y.
    """

    def __init__(self, metric="cosine", temperature=1.0):
        self.metric      = metric
        self.temperature = temperature

    def get_params(self, deep=True):
        return {"metric": self.metric, "temperature": self.temperature}

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self

    def _dist(self, A, b):
        if self.metric == "cosine":
            norms_A = np.linalg.norm(A, axis=1, keepdims=True) + 1e-8
            norm_b  = np.linalg.norm(b) + 1e-8
            return 1.0 - (A / norms_A) @ (b / norm_b)
        return np.linalg.norm(A - b, axis=1)

    def fit(self, X, y):
        self.classes_       = np.unique(y)
        self.prototypes_    = {int(c): X[y == c].mean(axis=0) for c in self.classes_}
        self._sorted_labels = sorted(self.prototypes_.keys())
        return self

    def predict(self, X):
        dists       = np.stack([self._dist(X, self.prototypes_[c])
                                for c in self._sorted_labels], axis=1)
        nearest_idx = np.argmin(dists, axis=1)
        return np.array([self._sorted_labels[i] for i in nearest_idx])

    def predict_proba(self, X):
        dists  = np.stack([self._dist(X, self.prototypes_[c])
                           for c in self._sorted_labels], axis=1)
        logits = -dists / self.temperature
        logits -= logits.max(axis=1, keepdims=True)
        exp_l  = np.exp(logits)
        return exp_l / exp_l.sum(axis=1, keepdims=True)


# =========================================================
# CONFIG
# =========================================================

np.random.seed(42)

FEATURE_BASE_FOLDER = "features"
SAVE_ROOT           = "results_multiclass_panderm_closedset"

MODELS  = [
    "biomedclip",
    "cait",
    "clip_vitb32",
    "convnext_base",
    "deit",
    "densenet121",
    "dermfoundation",
    "dino",
    "efficientnet_b0",
    "efficientnet_b4",
    "panderm",
    "resnet50",
    "resnet101",
    "swin",
    "tnt",
    "vit"
    ]

ALL_CLASSES = ["BCC", "CCE", "ACK", "SEK", "MEL", "NEV"]
# Closed-set: todas as classes são "known" — sem separação novel/known
N_CLASSES   = len(ALL_CLASSES)

K_SHOTS          = [1, 3, 5]
N_RUNS           = 10
N_FOLDS          = 5           # folds para seleção de configuração (Stage 1)
HELD_OUT_FRAC    = 0.20        # fração retida para Stage 2
SELECTION_METRIC = "MCC"
PROTO_METHOD     = "kmedoids"

# Thresh-* no closed-set: tratados como PrototypicalClassifier
# (mesma lógica de nearest-prototype, sem rejeição por threshold)
CLASSIFIERS = {
    "SVM":       SVC(probability=True, random_state=42),
    "KNN":       KNeighborsClassifier(),
    "LR":        LogisticRegression(max_iter=1000, random_state=42, solver="lbfgs"),
    "LDA":       LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    "Proto-Euc": PrototypicalClassifier(metric="euclidean"),
    "Proto-Cos": PrototypicalClassifier(metric="cosine"),
    # Thresh-* → nearest-prototype sem threshold (closed-set não tem rejeição)
    "Thresh-Cos-90": PrototypicalClassifier(metric="cosine"),
    "Thresh-Cos-95": PrototypicalClassifier(metric="cosine"),
    "Thresh-Cos-99": PrototypicalClassifier(metric="cosine"),
    "Thresh-Euc-90": PrototypicalClassifier(metric="euclidean"),
    "Thresh-Euc-95": PrototypicalClassifier(metric="euclidean"),
    "Thresh-Euc-99": PrototypicalClassifier(metric="euclidean"),
}

# Métricas closed-set (sem Novel_Recall, sem Tau_Used)
METRIC_COLS = [
    "Accuracy", "Balanced_Accuracy",
    "Macro_Precision", "Macro_Recall", "Macro_F1",
    "MCC", "Macro_AUC",
]

# =========================================================
# I/O
# =========================================================

def load_class(feature_folder, class_name):
    path = os.path.join(
        feature_folder,
        f"{class_name}_features_{os.path.basename(feature_folder)}.npy"
    )
    return np.load(path) if os.path.exists(path) else None

# =========================================================
# NORMALIZATION
# =========================================================

def normalize_whitened(X_ref, X_train, X_test, n_components=N_COMPONENTS):
    """
    PCA fittado em X_ref (X_train_full_ref — base estável entre runs).
    X_train (protótipos do run) e X_test são apenas transformados.
    Sem leakage: X_test nunca participa do fit.

    X_ref   : (N_all, D) — todos os samples de treino refinados pela GNN
    X_train : (N_sup, D) — protótipos selecionados no run atual
    X_test  : (N_tst, D) — samples de teste (fold externo)
    """
    max_components = min(n_components,
                         X_ref.shape[0] - 1,
                         X_ref.shape[1])
    mean    = X_ref.mean(axis=0)
    X_ref_c = X_ref   - mean
    X_tr_c  = X_train - mean
    X_te_c  = X_test  - mean

    pca = PCA(
        n_components = max_components,
        whiten       = False,
        svd_solver   = "randomized",
        random_state = 42
    )
    pca.fit(X_ref_c)
    return pca.transform(X_tr_c), pca.transform(X_te_c)

# =========================================================
# PROTOTYPE EXTRACTION
# =========================================================

def _kmedoids_prototypes(X, K):
    if len(X) <= K:
        return X, np.arange(len(X))
    D   = pairwise_distances(X, metric="euclidean")
    rng = np.random.RandomState(np.random.randint(0, 100000))
    mid = rng.choice(len(X), K, replace=False)
    for _ in range(100):
        labels  = np.argmin(D[:, mid], axis=1)
        new_mid = mid.copy()
        for k in range(K):
            cl = np.where(labels == k)[0]
            if len(cl) == 0: continue
            new_mid[k] = cl[np.argmin(D[np.ix_(cl, cl)].sum(axis=1))]
        if np.all(new_mid == mid): break
        mid = new_mid
    return X[mid], mid

def _kmeans_prototypes(X, K):
    if len(X) <= K:
        return X, np.arange(len(X))
    km     = KMeans(n_clusters=K, random_state=np.random.randint(0, 100000), n_init=10)
    labels = km.fit_predict(X)
    protos, pidx = [], []
    for c in range(K):
        m = np.where(labels == c)[0]
        if len(m) == 0: continue
        n = m[np.argmin(np.linalg.norm(X[m] - km.cluster_centers_[c], axis=1))]
        protos.append(X[n]); pidx.append(n)
    return np.array(protos), np.array(pidx)

def extract_prototypes(X, K):
    return (_kmedoids_prototypes(X, K) if PROTO_METHOD == "kmedoids"
            else _kmeans_prototypes(X, K))

# =========================================================
# METRICS — multiclasse closed-set
# =========================================================

def compute_metrics(y_true, y_pred, y_proba, n_classes):
    """
    y_true, y_pred : integer labels 0..n_classes-1
    y_proba        : (N_samples, n_classes)
    Sem Novel_Recall, sem Tau_Used.
    """
    labels = list(range(n_classes))
    try:
        auc = roc_auc_score(
            y_true, y_proba,
            multi_class="ovr", average="macro", labels=labels
        )
    except Exception:
        auc = float("nan")

    return {
        "Accuracy":          accuracy_score(y_true, y_pred),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Macro_Precision":   precision_score(y_true, y_pred, labels=labels,
                                             average="macro", zero_division=0),
        "Macro_Recall":      recall_score(y_true, y_pred, labels=labels,
                                          average="macro", zero_division=0),
        "Macro_F1":          f1_score(y_true, y_pred, labels=labels,
                                      average="macro", zero_division=0),
        "MCC":               matthews_corrcoef(y_true, y_pred),
        "Macro_AUC":         auc,
    }

# =========================================================
# TRAIN / TEST BUILDERS — closed-set
# =========================================================

def build_train_parametric(data_train, K):
    """
    Retorna apenas X_train / y_train com K medóides por classe.
    O conjunto de teste vem sempre do fold externo (data_test em run_episode).
    """
    X_train, y_train = [], []
    class_names      = list(data_train.keys())
    for ci, cls in enumerate(class_names):
        protos, _ = extract_prototypes(data_train[cls], K)
        X_train.append(protos)
        y_train.extend([ci] * len(protos))
    return np.vstack(X_train), np.array(y_train)


def build_train_prototypical(data_train):
    """
    Retorna X_train / y_train com todos os samples de data_train.
    Protótipos serão as médias calculadas internamente pelo PrototypicalClassifier.
    O conjunto de teste vem sempre do fold externo (data_test em run_episode).
    """
    X_all, y_all = [], []
    class_names  = list(data_train.keys())
    for ci, cls in enumerate(class_names):
        X_all.append(data_train[cls])
        y_all.extend([ci] * len(data_train[cls]))
    return np.vstack(X_all), np.array(y_all)

# =========================================================
# PLOTS
# =========================================================

def plot_roc_multiclass(plot_data, class_names, K, save_dir, logger):
    n_classes = len(class_names)
    FPR_GRID  = np.linspace(0, 1, 200)

    fig, axes = plt.subplots(1, len(plot_data), figsize=(5.5 * len(plot_data), 5))
    if len(plot_data) == 1:
        axes = [axes]

    for ax, (clf_name, runs) in zip(axes, plot_data.items()):
        ax.plot([0, 1], [0, 1], "k--", lw=0.6)
        tprs_per_class = {c: [] for c in range(n_classes)}
        aucs_per_class = {c: [] for c in range(n_classes)}

        for y_true, y_proba in runs:
            y_bin = label_binarize(y_true, classes=list(range(n_classes)))
            for c in range(n_classes):
                if y_bin[:, c].sum() == 0:
                    continue
                try:
                    fpr, tpr, _ = roc_curve(y_bin[:, c], y_proba[:, c])
                    tprs_per_class[c].append(np.interp(FPR_GRID, fpr, tpr))
                    aucs_per_class[c].append(roc_auc_score(y_bin[:, c], y_proba[:, c]))
                except Exception:
                    pass

        colors = plt.cm.tab10(np.linspace(0, 1, n_classes))
        for c in range(n_classes):
            if not tprs_per_class[c]:
                continue
            mean_tpr = np.mean(tprs_per_class[c], axis=0)
            mu_auc   = np.mean(aucs_per_class[c])
            label    = f"{class_names[c]}  AUC={mu_auc:.3f}"
            ax.plot(FPR_GRID, mean_tpr, lw=1.4, color=colors[c], label=label)

        ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
        ax.set_xlabel("FPR", fontsize=10)
        ax.set_ylabel("TPR", fontsize=10)
        ax.set_title(f"{clf_name}", fontsize=10)
        ax.legend(fontsize=7, framealpha=0.85)
        ax.grid(True, alpha=0.2)

    fig.suptitle(f"ROC OvR — Closed-Set  K={K}  {PROTO_METHOD}", fontsize=11)
    fig.tight_layout()
    fname = os.path.join(save_dir, f"roc_closedset_K{K}.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.plot_saved(fname)


def plot_cm_multiclass(run_cms, class_names, clf_name, K, save_dir, logger):
    agg  = np.sum(run_cms, axis=0).astype(float)
    norm = agg / (agg.sum(axis=1, keepdims=True) + 1e-8)
    n    = len(class_names)

    fig, ax = plt.subplots(figsize=(max(4, n * 1.1), max(3.5, n * 1.0)))
    im = ax.imshow(norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.04)

    ax.set_xticks(range(n)); ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n)); ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted", fontsize=9)
    ax.set_ylabel("True",      fontsize=9)
    ax.set_title(f"CM — {clf_name}  K={K}  {PROTO_METHOD}  Closed-Set", fontsize=9)

    for i in range(n):
        for j in range(n):
            raw_n = int(agg[i, j])
            prop  = norm[i, j]
            color = "white" if prop > 0.55 else "black"
            ax.text(j, i, f"{prop:.2f}\n({raw_n})", ha="center", va="center",
                    fontsize=7 if n > 4 else 9, color=color, fontweight="bold")

    fig.tight_layout()
    fname = os.path.join(save_dir, f"cm_closedset_K{K}_{clf_name}.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.plot_saved(fname)


def generate_fold_plots(fold_plot_data, class_names, save_dir, logger):
    """
    fold_plot_data: {K: {clf_name: [(y_true, y_pred, y_proba), ...]}}
    """
    os.makedirs(save_dir, exist_ok=True)
    for K, clf_dict in fold_plot_data.items():
        roc_input = {clf: [(yt, yp) for yt, _, yp in runs]
                     for clf, runs in clf_dict.items() if runs}
        if roc_input:
            plot_roc_multiclass(roc_input, class_names, K, save_dir, logger)

        for clf_name, runs in clf_dict.items():
            run_cms = []
            for y_true, y_pred, _ in runs:
                cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
                run_cms.append(cm)
            if run_cms:
                plot_cm_multiclass(run_cms, class_names, clf_name,
                                   K, save_dir, logger)

# =========================================================
# EPISODE RUNNER — closed-set
# =========================================================

def run_episode(data_train, data_test, K, clf_name, clf_proto, n_runs, logger):
    """
    data_train : dict {class_name: X_array} — samples de treino por classe
    data_test  : dict {class_name: X_array} — samples de teste por classe

    Pipeline:
        1. GNNRefiner fittado UMA VEZ por episódio em X_train_full.
        2. transform() indutivo: cada ponto de teste é processado
           independentemente, conectado apenas a vizinhos de treino.
           Pontos de teste nunca se conectam entre si — sem leakage.
        3. normalize_whitened fittado em X_train_full refinado.
        4. Classificação sem threshold de novidade (closed-set puro).
    """
    is_proto = isinstance(clf_proto, PrototypicalClassifier)

    if clf_name == "KNN":
        clf_proto = KNeighborsClassifier(n_neighbors=max(1, min(K, 3)))

    logger.kclf_start(K, clf_name)

    class_names  = list(data_train.keys())
    n_classes    = len(class_names)

    # X_train_full: todos os samples de treino, para o GNNRefiner
    X_train_full = np.vstack([data_train[c] for c in class_names])
    y_train_full = np.concatenate([
        np.full(len(data_train[c]), ci) for ci, c in enumerate(class_names)
    ])

    # Montar X_test / y_test fixos (features brutas) — não mudam entre runs
    X_test_fixed, y_test_fixed = [], []
    for ci, cls in enumerate(class_names):
        if cls in data_test and len(data_test[cls]) > 0:
            X_test_fixed.append(data_test[cls])
            y_test_fixed.extend([ci] * len(data_test[cls]))

    if not X_test_fixed:
        logger.warn(f"Empty test set [{clf_name} K={K}]. Skipping.")
        return [], []

    X_test_fixed = np.vstack(X_test_fixed)
    y_test_fixed = np.array(y_test_fixed, dtype=int)

    # GNNRefiner: fit uma vez por episódio (sem leakage)
    # transform() é indutivo — X_test processado ponto a ponto
    _refiner = GNNRefiner(hidden=256, heads=4, layers=2, k=10, epochs=200)
    _refiner.fit(X_train_full, y_train_full, verbose=False)

    X_train_full_ref = _refiner.transform(X_train_full)
    X_test_ref       = _refiner.transform(X_test_fixed)   # indutivo, sem leakage

    metrics_list = []
    plot_tuples  = []

    for run in range(1, n_runs + 1):
        np.random.seed(42 + run)

        if is_proto:
            X_train, y_train = build_train_prototypical(data_train)
        else:
            X_train, y_train = build_train_parametric(data_train, K)

        # Refinar os protótipos selecionados neste run (indutivo sobre treino)
        X_train_ref = _refiner.transform(X_train)

        # PCA: fit em X_train_full_ref (base estável), aplica em protótipos e teste
        X_train_n, X_test_n = normalize_whitened(X_train_full_ref, X_train_ref, X_test_ref)

        clf = clf_proto.__class__(**clf_proto.get_params())
        try:
            clf.fit(X_train_n, y_train)
        except Exception as e:
            logger.warn(f"fit() failed run {run} [{clf_name} K={K}]: {e}. Skipping.")
            continue

        # Predição direta — sem threshold de novidade
        if is_proto:
            y_proba = clf.predict_proba(X_test_n)
            y_pred  = clf.predict(X_test_n)
        else:
            raw_proba = clf.predict_proba(X_test_n)
            col_order = [np.where(clf.classes_ == c)[0][0]
                         for c in range(n_classes)]
            y_proba = raw_proba[:, col_order]
            y_pred  = np.argmax(y_proba, axis=1)

        try:
            metrics = compute_metrics(y_test_fixed, y_pred, y_proba, n_classes)
        except Exception as e:
            logger.warn(f"Metrics failed run {run} [{clf_name}]: {e}. Skipping.")
            continue

        logger.run(run, n_runs, len(X_train), len(X_test_fixed), metrics["MCC"])
        metrics_list.append(metrics)
        plot_tuples.append((y_test_fixed, y_pred, y_proba))

    if metrics_list:
        logger.kclf_end(K, clf_name, pd.DataFrame(metrics_list))

    return metrics_list, plot_tuples

# =========================================================
# AGGREGATION
# =========================================================

def agg_df(df_raw):
    def _agg(g):
        r = {f"{m}_mean": g[m].mean() for m in METRIC_COLS}
        r.update({f"{m}_std": g[m].std() for m in METRIC_COLS})
        r["n_runs"] = len(g)
        return pd.Series(r)
    return (df_raw
            .groupby(["Fold", "K_Shot", "Classifier"], sort=False)
            .apply(_agg)
            .reset_index())

def agg_by(df_raw, group_cols):
    def _agg(g):
        r = {f"{m}_mean": g[m].mean() for m in METRIC_COLS}
        r.update({f"{m}_std": g[m].std() for m in METRIC_COLS})
        return pd.Series(r)
    return df_raw.groupby(group_cols, sort=False).apply(_agg).reset_index()

# =========================================================
# SAVING
# =========================================================

def save_csv(df, path, logger):
    df.to_csv(path, index=False, float_format="%.6f")
    logger.save(path)

def save_stage1(model_dir, raw_rows, logger):
    d      = os.path.join(model_dir, "stage1_cv")
    fold_d = os.path.join(d, "per_fold")
    os.makedirs(fold_d, exist_ok=True)
    df = pd.DataFrame(raw_rows)
    save_csv(df, os.path.join(d, "all_runs_raw.csv"), logger)
    summary = agg_df(df)
    save_csv(summary, os.path.join(d, "summary_by_config.csv"), logger)
    save_csv(agg_by(df, ["Classifier", "K_Shot"]),
             os.path.join(d, "summary_by_classifier.csv"), logger)
    save_csv(agg_by(df, ["K_Shot"]),
             os.path.join(d, "summary_by_kshot.csv"), logger)
    for fold, g in df.groupby("Fold", sort=False):
        save_csv(g, os.path.join(fold_d, f"fold_{fold}.csv"), logger)
    return summary

def save_stage2(model_dir, raw_rows, best_cfg, logger):
    d = os.path.join(model_dir, "stage2_final")
    os.makedirs(d, exist_ok=True)
    df = pd.DataFrame(raw_rows)
    save_csv(df, os.path.join(d, "all_runs_raw.csv"), logger)
    summary = agg_df(df)
    save_csv(summary, os.path.join(d, "summary_by_config.csv"), logger)
    save_csv(pd.DataFrame([best_cfg]),
             os.path.join(d, "best_config_used.csv"), logger)
    return summary

# =========================================================
# CONFIG SELECTION
# =========================================================

def select_best_config(stage1_raw_rows):
    df  = pd.DataFrame(stage1_raw_rows)
    agg = (df.groupby(["Classifier", "K_Shot"], sort=False)[SELECTION_METRIC]
             .mean()
             .reset_index()
             .rename(columns={SELECTION_METRIC: "score"}))
    best = agg.loc[agg["score"].idxmax()]
    return {
        "Classifier":                    best["Classifier"],
        "K_Shot":                        int(best["K_Shot"]),
        "Proto_Method":                  PROTO_METHOD,
        "Evaluation_Mode":               "multiclass_closedset",
        f"{SELECTION_METRIC}_mean_cv":   float(best["score"]),
    }

# =========================================================
# HELD-OUT SPLIT
# =========================================================

def make_held_out_split(data, frac=HELD_OUT_FRAC, seed=42):
    """
    Divide data em (data_pool, data_held) por classe, com frac para held-out.
    data       : dict {class_name: X_array}
    Retorna    : (data_pool, data_held)
    """
    rng       = np.random.RandomState(seed)
    data_pool = {}
    data_held = {}
    for cls, X in data.items():
        n    = len(X)
        perm = rng.permutation(n)
        n_h  = max(1, int(n * frac))
        data_held[cls] = X[perm[:n_h]]
        data_pool[cls] = X[perm[n_h:]]
    return data_pool, data_held

# =========================================================
# MAIN
# =========================================================

def main():
    os.makedirs(SAVE_ROOT, exist_ok=True)
    logger = Logger(os.path.join(SAVE_ROOT, "experiment.log"))

    logger.exp_start(
        f"Models: {len(MODELS)}  |  Classes: {ALL_CLASSES}  |  "
        f"K={K_SHOTS}  |  Runs: {N_RUNS}  |  "
        f"Folds: {N_FOLDS}  |  Proto: {PROTO_METHOD}  |  Mode: MULTICLASS CLOSED-SET"
    )

    consolidated_s1, consolidated_s2 = [], []
    total_rows = 0

    for mi, model_name in enumerate(MODELS, 1):
        logger.model_start(model_name, mi, len(MODELS))

        feature_folder = os.path.join(FEATURE_BASE_FOLDER, model_name)
        model_dir      = os.path.join(SAVE_ROOT, model_name)
        os.makedirs(model_dir, exist_ok=True)

        data = {}
        for cls in ALL_CLASSES:
            X = load_class(feature_folder, cls)
            if X is not None:
                data[cls] = X
            else:
                logger.warn(f"File not found: {cls} / {model_name}")

        if len(data) < 2:
            logger.warn(f"Insufficient classes for {model_name}. Skipping.")
            continue

        logger.data_loaded({c: len(X) for c, X in data.items()})

        # Reservar held-out para Stage 2 antes de qualquer CV
        data_pool, data_held = make_held_out_split(data)

        # =====================================================
        # STAGE 1 — K-Fold estratificado sobre data_pool
        # =====================================================
        logger.stage(f"STAGE 1 — {N_FOLDS}-Fold CV closed-set (configuration selection)")

        # Montar arrays globais para o StratifiedKFold
        class_names_ordered = list(data_pool.keys())
        X_pool = np.vstack([data_pool[c] for c in class_names_ordered])
        y_pool = np.concatenate([
            np.full(len(data_pool[c]), ci)
            for ci, c in enumerate(class_names_ordered)
        ])

        skf        = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
        stage1_raw = []
        plots_s1   = os.path.join(model_dir, "stage1_cv", "plots")

        for fold_i, (train_idx, test_idx) in enumerate(skf.split(X_pool, y_pool), 1):
            logger.fold_start(fold_i, N_FOLDS, class_names_ordered)

            # Reconstruir dicts por fold
            data_fold_train = {}
            data_fold_test  = {}
            for ci, cls in enumerate(class_names_ordered):
                mask_tr = (y_pool[train_idx] == ci)
                mask_te = (y_pool[test_idx]  == ci)
                data_fold_train[cls] = X_pool[train_idx][mask_tr]
                data_fold_test[cls]  = X_pool[test_idx][mask_te]

            fold_plot_data = {K: {} for K in K_SHOTS}

            for K in K_SHOTS:
                for clf_name, clf_proto in CLASSIFIERS.items():
                    metrics_list, plot_tuples = run_episode(
                        data_fold_train, data_fold_test,
                        K, clf_name, clf_proto, N_RUNS, logger
                    )
                    fold_plot_data[K][clf_name] = plot_tuples
                    for rm in metrics_list:
                        stage1_raw.append({
                            "Model": model_name, "Fold": fold_i,
                            "K_Shot": K, "Classifier": clf_name, **rm
                        })

            generate_fold_plots(fold_plot_data, class_names_ordered, plots_s1, logger)
            logger.fold_end(fold_i)

        if not stage1_raw:
            logger.warn(f"No stage 1 results for {model_name}. Skipping.")
            continue

        summary_s1 = save_stage1(model_dir, stage1_raw, logger)
        logger.summary_table(f"STAGE 1 SUMMARY — {model_name.upper()}", summary_s1)

        s1_copy = summary_s1.copy()
        s1_copy.insert(0, "Model", model_name)
        consolidated_s1.append(s1_copy)

        # =====================================================
        # CONFIG SELECTION
        # =====================================================
        best_cfg      = select_best_config(stage1_raw)
        logger.best_config(best_cfg)
        best_clf_name  = best_cfg["Classifier"]
        best_K         = best_cfg["K_Shot"]
        best_clf_proto = CLASSIFIERS[best_clf_name]

        # =====================================================
        # STAGE 2 — Avaliação final no held-out
        # =====================================================
        logger.stage(
            f"STAGE 2 — Final evaluation (held-out {int(HELD_OUT_FRAC*100)}%) "
            f"| Best: {best_clf_name}  K={best_K}"
        )
        logger.fold_start(1, 1, class_names_ordered)

        stage2_raw = []
        plots_s2   = os.path.join(model_dir, "stage2_final", "plots")

        metrics_list, plot_tuples = run_episode(
            data_pool, data_held,
            best_K, best_clf_name, best_clf_proto,
            N_RUNS, logger
        )
        for rm in metrics_list:
            stage2_raw.append({
                "Model": model_name, "Fold": "held_out",
                "K_Shot": best_K, "Classifier": best_clf_name, **rm
            })

        generate_fold_plots(
            {best_K: {best_clf_name: plot_tuples}},
            class_names_ordered, plots_s2, logger
        )
        logger.fold_end("held_out")

        summary_s2 = save_stage2(model_dir, stage2_raw, best_cfg, logger)
        logger.summary_table(
            f"STAGE 2 SUMMARY — {model_name.upper()} / HELD-OUT",
            summary_s2
        )

        s2_copy = summary_s2.copy()
        s2_copy.insert(0, "Model", model_name)
        consolidated_s2.append(s2_copy)

        logger.model_end(model_name, N_FOLDS, len(stage1_raw))
        total_rows += len(stage1_raw)

    if consolidated_s1:
        df = pd.concat(consolidated_s1, ignore_index=True)
        save_csv(df, os.path.join(SAVE_ROOT, "consolidated_stage1_cv.csv"), logger)

    if consolidated_s2:
        df = pd.concat(consolidated_s2, ignore_index=True)
        save_csv(df, os.path.join(SAVE_ROOT, "consolidated_stage2_final.csv"), logger)

    logger.exp_end(len(MODELS), total_rows)


if __name__ == "__main__":
    main()
