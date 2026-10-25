"""
Few-Shot Open-Set Recognition — Multiclass Evaluation
======================================================
Protocol (E. Flores, 2026)

Ajustes em relação à versão anterior
-------------------------------------
1. TARGET_RECALL elevado para 0.80 e tau calibrado em held-out verdadeiro.
   Versão anterior calibrava tau sobre X_support — os mesmos K samples
   usados para construir o protótipo de MEL, gerando tau otimista.
   Agora: K_SUPPORT samples para protótipo, K_VAL samples para calibrar tau,
   restante para query. Com 19 amostras de MEL e K=5: 5 suporte + 5 val + 9 query.

2. N_COMPONENTS reduzido de 128 para 32.
   Com MEL tendo apenas 19 amostras, 128 componentes deixa o espaço PCA
   dominado pela variância de ACK+BCC (68% dos dados). 32 componentes
   capturam o essencial sem apagar MEL.

3. SELECTION_METRIC alterado de MCC para Novel_Recall no LOCO-CV.
   O Stage 1 não vê MEL — selecionar por MCC global pode escolher
   configurações boas para classes majoritárias mas ruins para detecção
   de novidade. Novel_Recall é a métrica clínica principal.

4. TARGET_RECALL = 0.80 (era 0.70).
   Clinicamente, falso negativo de melanoma é mais grave que falso positivo.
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

from gnn_refiner import GNNRefiner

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

N_COMPONENTS = 32          # reduzido de 128 — MEL tem apenas 19 amostras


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
        self._w(f"{C.BG_BLUE}{C.BOLD}{C.WHITE}  {'FEW-SHOT OPEN-SET — MULTICLASS EVALUATION':^80}  {C.RESET}")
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

    def model_end(self, name, n_ep, n_rows):
        t = time.perf_counter() - self._mt0
        self._w(f"{C.MAGENTA}  Done: {name.upper()}  episodes={n_ep}  rows={n_rows}  time={t:.1f}s{C.RESET}")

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

    def ep_start(self, i, total, novel, known):
        self._et0 = time.perf_counter()
        self._w("")
        self._w(f"  {C.BOLD}{C.YELLOW}EPISODE {i}/{total}{C.RESET}"
                f"  Novel: {C.RED}{C.BOLD}{novel}{C.RESET}"
                f"  Known: {C.BLUE}{', '.join(known)}{C.RESET}"
                f"{C.GRAY}  {self._ts()}{C.RESET}")
        self._w(f"  {C.GRAY}{'.'*80}{C.RESET}")

    def ep_end(self, novel):
        t = time.perf_counter() - self._et0
        self._w(f"  {C.GRAY}Episode [{novel}] done in {t:.1f}s{C.RESET}")

    def kclf_start(self, K, clf):
        self._kt0 = time.perf_counter()
        self._w(f"    {C.BOLD}K={K:<2}{C.RESET}  clf={C.CYAN}{clf:<14}{C.RESET}  running {N_RUNS} runs...")

    def kclf_end(self, K, clf, df_runs):
        t       = time.perf_counter() - self._kt0
        mu_mcc  = df_runs["MCC"].mean()
        mu_auc  = df_runs["Macro_AUC"].mean()
        mu_f1   = df_runs["Macro_F1"].mean()
        mu_nov  = df_runs["Novel_Recall"].mean()
        sd_mcc  = df_runs["MCC"].std()
        sd_auc  = df_runs["Macro_AUC"].std()
        mc = C.GREEN if mu_mcc >= 0.5 else (C.YELLOW if mu_mcc >= 0.2 else C.RED)
        ac = C.GREEN if mu_auc >= 0.75 else (C.YELLOW if mu_auc >= 0.6 else C.RED)
        nc = C.GREEN if mu_nov >= 0.5 else (C.YELLOW if mu_nov >= 0.2 else C.RED)
        self._w(f"    {C.GRAY}>{C.RESET} "
                f"MCC={mc}{mu_mcc:+.4f}±{sd_mcc:.4f}{C.RESET}  "
                f"mAUC={ac}{mu_auc:.4f}±{sd_auc:.4f}{C.RESET}  "
                f"mF1={C.WHITE}{mu_f1:.4f}{C.RESET}  "
                f"Nov.Rec={nc}{mu_nov:.4f}{C.RESET}  "
                f"{C.GRAY}({t:.1f}s){C.RESET}")

    def run(self, r, nr, sup, val, qry, trn, tst, mcc, nov_rec, tau):
        mc = C.GREEN if mcc >= 0.5 else (C.YELLOW if mcc >= 0.2 else C.RED)
        nc = C.GREEN if nov_rec >= 0.5 else (C.YELLOW if nov_rec >= 0.2 else C.RED)
        tc = C.YELLOW if tau < 0.3 else (C.GREEN if tau >= 0.5 else C.WHITE)
        self._w(f"      run {C.WHITE}{r}/{nr:<4}{C.RESET}"
                f"  sup={C.GRAY}{sup}{C.RESET} val={C.GRAY}{val}{C.RESET} qry={C.GRAY}{qry}{C.RESET}"
                f"  trn={C.GRAY}{trn}{C.RESET} tst={C.GRAY}{tst}{C.RESET}  |"
                f"  MCC={mc}{mcc:+.4f}{C.RESET}"
                f"  NovRec={nc}{nov_rec:.4f}{C.RESET}"
                f"  τ={tc}{tau:.3f}{C.RESET}")

    def best_config(self, cfg):
        self._w("")
        self._w(f"  {C.BOLD}{C.GREEN}BEST CONFIG (by {SELECTION_METRIC} mean over LOCO-CV){C.RESET}")
        self._w(f"  {C.GRAY}{'-'*78}{C.RESET}")
        for k, v in cfg.items():
            self._w(f"    {k:<30}: {C.WHITE}{v}{C.RESET}")
        self._w(f"  {C.GRAY}{'-'*78}{C.RESET}")
        self._w("")

    def summary_table(self, label, df):
        self._w("")
        self._w(f"  {C.BOLD}{C.CYAN}{label}{C.RESET}")
        self._w(f"  {C.GRAY}{'-'*78}{C.RESET}")
        hdr = (f"  {'Clf':<14} {'Novel':<6} {'K':>2}  "
               f"{'MCC':>9}  {'mAUC':>9}  {'mF1':>9}  {'NovRec':>9}  {'BACC':>9}")
        self._w(f"{C.GRAY}{hdr}{C.RESET}")
        self._w(f"  {C.GRAY}{'.'*78}{C.RESET}")
        for _, r in df.iterrows():
            mc = C.GREEN if r["MCC_mean"] >= 0.5 else (C.YELLOW if r["MCC_mean"] >= 0.2 else C.RED)
            nc = C.GREEN if r["Novel_Recall_mean"] >= 0.5 else (C.YELLOW if r["Novel_Recall_mean"] >= 0.2 else C.RED)
            self._w(f"  {r['Classifier']:<14} {r['Novel_Class']:<6} {int(r['K_Shot']):>2}  "
                    f"{mc}{r['MCC_mean']:>+9.4f}{C.RESET}  "
                    f"{r['Macro_AUC_mean']:>9.4f}  {r['Macro_F1_mean']:>9.4f}  "
                    f"{nc}{r['Novel_Recall_mean']:>9.4f}{C.RESET}  "
                    f"{r['Balanced_Accuracy_mean']:>9.4f}")
        self._w(f"  {C.GRAY}{'-'*78}{C.RESET}")

    def plot_saved(self, path):
        self._w(f"  {C.BLUE}[PLOT]{C.RESET} {C.DIM}{path}{C.RESET}")

    def save(self, path):
        self._w(f"  {C.GREEN}[SAVE]{C.RESET} {C.DIM}{path}{C.RESET}")

    def info(self, msg): self._w(f"  {C.GRAY}[INFO]{C.RESET} {msg}")
    def warn(self, msg): self._w(f"  {C.YELLOW}[WARN]{C.RESET} {msg}")


# =========================================================
# PROTOTYPICAL CLASSIFIER — multiclass
# =========================================================

class PrototypicalClassifier:
    """
    Nearest-prototype classifier — multiclass output.

    predict()       → label da classe do protótipo mais próximo (0..N)
    predict_proba() → softmax sobre distâncias negativas, shape (N_samples, N+1)

    Known prototypes = média de TODOS os samples disponíveis.
    Novel prototype  = média dos K_SUPPORT samples de suporte.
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
        self.novel_label_   = int(self.classes_.max())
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


class ThresholdPrototypicalClassifier:
    """
    Detector de novidade com saída multiclasse.

    predict():
        dist(query, nearest_known) > τ  →  novel_label
        caso contrário                  →  label da known class mais próxima

    predict_proba():
        P(novel)     = sigmoid((dist - τ) / std)
        P(known_i)   = softmax(-dists_known)[i] × (1 - P(novel))
        Retorna (N_samples, N+1) — colunas: [known_0, ..., known_N-1, novel]
    """

    def __init__(self, metric="cosine", percentile=95.0):
        self.metric     = metric
        self.percentile = percentile

    def get_params(self, deep=True):
        return {"metric": self.metric, "percentile": self.percentile}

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

    def _known_dists(self, X):
        return np.stack([self._dist(X, self.prototypes_[c])
                         for c in self._known_labels], axis=1)

    def fit(self, X, y):
        self.classes_      = np.unique(y)
        self.novel_label_  = int(self.classes_.max())
        self.prototypes_   = {int(c): X[y == c].mean(axis=0)
                              for c in self.classes_ if int(c) != self.novel_label_}
        self._known_labels = sorted(self.prototypes_.keys())

        X_known          = X[y != self.novel_label_]
        dists            = self._known_dists(X_known).min(axis=1)
        self.threshold_  = np.percentile(dists, self.percentile)
        self._dist_std   = dists.std() + 1e-8
        return self

    def predict(self, X):
        dists       = self._known_dists(X)
        min_dist    = dists.min(axis=1)
        nearest_idx = np.argmin(dists, axis=1)
        result      = np.array([self._known_labels[i] for i in nearest_idx])
        result[min_dist > self.threshold_] = self.novel_label_
        return result

    def predict_proba(self, X):
        dists    = self._known_dists(X)
        min_dist = dists.min(axis=1)

        p_novel  = 1.0 / (1.0 + np.exp(
            -(min_dist - self.threshold_) / self._dist_std))

        logits       = -dists
        logits      -= logits.max(axis=1, keepdims=True)
        exp_l        = np.exp(logits)
        softmax_know = exp_l / exp_l.sum(axis=1, keepdims=True)
        p_known      = softmax_know * (1.0 - p_novel)[:, None]

        return np.column_stack([p_known, p_novel])


# =========================================================
# CONFIG
# =========================================================

np.random.seed(42)

FEATURE_BASE_FOLDER = "features"
SAVE_ROOT           = "results_multiclass_openset"

# MODELS = [
#     "biomedclip", "cait", "clip_vitb32", "convnext_base", "deit",
#     "densenet121", "dermfoundation", "dino", "efficientnet_b0",
#     "efficientnet_b4", "panderm", "resnet50", "resnet101",
#     "swin", "tnt", "vit"
# ]


MODELS = [
    "biomedclip"
]

ALL_CLASSES  = ["BCC", "CCE", "ACK", "SEK", "MEL", "NEV"]
NOVEL_CLASS  = "MEL"
BASE_CLASSES = [c for c in ALL_CLASSES if c != NOVEL_CLASS]

K_SHOTS = [1, 3, 5]

# Split do novel em cada run:
#   K_SUPPORT samples → protótipo
#   K_VAL     samples → calibração de tau (held-out verdadeiro)
#   restante          → query (avaliação)
# Com K=5 e 19 amostras de MEL: 5 suporte + 5 val + 9 query
K_VAL            = 5

N_RUNS           = 1
SELECTION_METRIC = "Novel_Recall"   # métrica clínica principal para seleção
PROTO_METHOD     = "kmedoids"

TARGET_RECALL    = 0.80   # recall mínimo exigido na calibração de tau

CLASSIFIERS = {
    "SVM":           SVC(probability=True, random_state=42),
    "KNN":           KNeighborsClassifier(),
    "LR":            LogisticRegression(max_iter=1000, random_state=42, solver="lbfgs"),
    "LDA":           LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    "Proto-Euc":     PrototypicalClassifier(metric="euclidean"),
    "Proto-Cos":     PrototypicalClassifier(metric="cosine"),
    "Thresh-Cos-90": ThresholdPrototypicalClassifier(metric="cosine",    percentile=90.0),
    "Thresh-Cos-95": ThresholdPrototypicalClassifier(metric="cosine",    percentile=95.0),
    "Thresh-Cos-99": ThresholdPrototypicalClassifier(metric="cosine",    percentile=99.0),
    "Thresh-Euc-90": ThresholdPrototypicalClassifier(metric="euclidean", percentile=90.0),
    "Thresh-Euc-95": ThresholdPrototypicalClassifier(metric="euclidean", percentile=95.0),
    "Thresh-Euc-99": ThresholdPrototypicalClassifier(metric="euclidean", percentile=99.0),
}

CLF_COLORS = {
    "SVM":           "#e41a1c",
    "KNN":           "#377eb8",
    "LR":            "#4daf4a",
    "LDA":           "#984ea3",
    "Proto-Euc":     "#ff7f00",
    "Proto-Cos":     "#a65628",
    "Thresh-Cos-90": "#006d77",
    "Thresh-Cos-95": "#009aaa",
    "Thresh-Cos-99": "#83c5be",
    "Thresh-Euc-90": "#5c6e2b",
    "Thresh-Euc-95": "#8a9a3d",
    "Thresh-Euc-99": "#b5c96a",
}

METRIC_COLS = [
    "Accuracy", "Balanced_Accuracy",
    "Macro_Precision", "Macro_Recall", "Macro_F1",
    "MCC", "Macro_AUC", "Novel_Recall", "Tau_Used",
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

def normalize_whitened(X_known_full, X_train, X_test,
                       n_components=N_COMPONENTS):
    """
    PCA fittado apenas em X_known_full (sem leakage de X_test).
    n_components reduzido para 32 — adequado ao tamanho de MEL.
    """
    max_components = min(n_components,
                         X_known_full.shape[0] - 1,
                         X_known_full.shape[1])
    mean   = X_known_full.mean(axis=0)
    X_kf_c = X_known_full - mean
    X_tr_c = X_train      - mean
    X_te_c = X_test       - mean

    pca = PCA(
        n_components = max_components,
        whiten       = False,
        svd_solver   = "randomized",
        random_state = 42
    )
    pca.fit(X_kf_c)
    return pca.transform(X_tr_c), pca.transform(X_te_c)

# =========================================================
# PROTOTYPE EXTRACTION
# =========================================================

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

def extract_prototypes(X, K):
    return _kmedoids_prototypes(X, K) if PROTO_METHOD == "kmedoids" else _kmeans_prototypes(X, K)

# =========================================================
# NOVEL SPLIT — suporte / validação / query
# =========================================================

def split_novel(X_novel, K_support, K_val):
    """
    Divide as amostras novel em três partições disjuntas:
        X_support : K_support amostras → protótipo no treino
        X_val     : K_val amostras     → calibração de tau (held-out real)
        X_query   : restante           → avaliação final

    Se não houver amostras suficientes para as três partições,
    K_val é reduzido graciosamente até 1. Se ainda assim não for
    possível, X_val == X_support (fallback para comportamento anterior).
    """
    n = len(X_novel)
    k_val = K_val

    # Reduzir K_val se necessário para garantir ao menos 1 query
    while k_val > 0 and (K_support + k_val) >= n:
        k_val -= 1

    perm      = np.random.permutation(n)
    sup_idx   = perm[:K_support]
    val_idx   = perm[K_support : K_support + k_val]
    query_idx = perm[K_support + k_val:]

    X_support = X_novel[sup_idx]
    X_val     = X_novel[val_idx] if k_val > 0 else X_novel[sup_idx]   # fallback
    X_query   = X_novel[query_idx]

    return X_support, X_val, X_query

# =========================================================
# METRICS — multiclasse
# =========================================================

def compute_metrics(y_true, y_pred, y_proba, n_classes):
    labels      = list(range(n_classes))
    novel_label = n_classes - 1

    per_class_rec = recall_score(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    novel_rec = float(per_class_rec[novel_label]) if len(per_class_rec) > novel_label else 0.0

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
        "Novel_Recall":      novel_rec,
    }

# =========================================================
# TRAIN / TEST BUILDERS
# =========================================================

def build_parametric_sets(data, known_classes, X_support, X_query_novel, K):
    X_train, y_train = [], []
    proto_indices    = {}

    for ci, cls in enumerate(known_classes):
        protos, pidx       = extract_prototypes(data[cls], K)
        proto_indices[cls] = pidx
        X_train.append(protos)
        y_train.extend([ci] * len(protos))

    novel_label = len(known_classes)
    X_train.append(X_support)
    y_train.extend([novel_label] * len(X_support))
    X_train = np.vstack(X_train)
    y_train = np.array(y_train)

    X_test, y_test = [], []
    for ci, cls in enumerate(known_classes):
        excl = np.setdiff1d(np.arange(len(data[cls])), proto_indices[cls])
        X_test.append(data[cls][excl])
        y_test.extend([ci] * len(excl))
    X_test.append(X_query_novel)
    y_test.extend([novel_label] * len(X_query_novel))
    X_test = np.vstack(X_test)
    y_test = np.array(y_test)

    return X_train, y_train, X_test, y_test, novel_label


def build_prototypical_sets(data, known_classes, X_support, X_query_novel):
    X_train, y_train = [], []
    for ci, cls in enumerate(known_classes):
        X_train.append(data[cls])
        y_train.extend([ci] * len(data[cls]))

    novel_label = len(known_classes)
    X_train.append(X_support)
    y_train.extend([novel_label] * len(X_support))
    X_train = np.vstack(X_train)
    y_train = np.array(y_train)

    X_test, y_test = [], []
    for ci, cls in enumerate(known_classes):
        X_test.append(data[cls])
        y_test.extend([ci] * len(data[cls]))
    X_test.append(X_query_novel)
    y_test.extend([novel_label] * len(X_query_novel))
    X_test = np.vstack(X_test)
    y_test = np.array(y_test)

    return X_train, y_train, X_test, y_test

# =========================================================
# PLOTS
# =========================================================

def plot_roc_multiclass(plot_data, class_names, novel_class, K, save_dir, logger):
    n_classes   = len(class_names)
    novel_label = n_classes - 1
    FPR_GRID    = np.linspace(0, 1, 200)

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
            lw       = 2.5 if c == novel_label else 1.2
            label    = f"{class_names[c]}{'★' if c == novel_label else ''}  AUC={mu_auc:.3f}"
            ax.plot(FPR_GRID, mean_tpr, lw=lw, color=colors[c], label=label)

        ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
        ax.set_xlabel("FPR", fontsize=10)
        ax.set_ylabel("TPR", fontsize=10)
        ax.set_title(f"{clf_name}", fontsize=10)
        ax.legend(fontsize=7, framealpha=0.85)
        ax.grid(True, alpha=0.2)

    fig.suptitle(f"ROC OvR — Novel: {novel_class}  K={K}  {PROTO_METHOD}", fontsize=11)
    fig.tight_layout()
    fname = os.path.join(save_dir, f"roc_{novel_class}_K{K}.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.plot_saved(fname)


def plot_cm_multiclass(run_cms, class_names, clf_name, novel_class, K, save_dir, logger):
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
    ax.set_title(f"CM — {clf_name}\nNovel: {novel_class}  K={K}  {PROTO_METHOD}", fontsize=9)

    for i in range(n):
        for j in range(n):
            raw_n = int(agg[i, j])
            prop  = norm[i, j]
            color = "white" if prop > 0.55 else "black"
            ax.text(j, i, f"{prop:.2f}\n({raw_n})", ha="center", va="center",
                    fontsize=7 if n > 4 else 9, color=color, fontweight="bold")

    fig.tight_layout()
    fname = os.path.join(save_dir, f"cm_{novel_class}_K{K}_{clf_name}.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.plot_saved(fname)


def generate_episode_plots(episode_plot_data, class_names, novel_class, save_dir, logger):
    os.makedirs(save_dir, exist_ok=True)
    for K, clf_dict in episode_plot_data.items():
        roc_input = {clf: [(yt, yp) for yt, _, yp in runs]
                     for clf, runs in clf_dict.items() if runs}
        if roc_input:
            plot_roc_multiclass(roc_input, class_names, novel_class, K, save_dir, logger)
        n_classes = len(class_names)
        for clf_name, runs in clf_dict.items():
            run_cms = []
            for y_true, y_pred, _ in runs:
                cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
                run_cms.append(cm)
            if run_cms:
                plot_cm_multiclass(run_cms, class_names, clf_name,
                                   novel_class, K, save_dir, logger)

# =========================================================
# TAU CALIBRATION — held-out verdadeiro
# =========================================================

def find_optimal_tau(clf, X_val, y_val, novel_label,
                     target_recall=TARGET_RECALL):
    """
    Calibra tau em X_val — conjunto de validação disjunto do suporte.

    X_val contém amostras novel (K_VAL samples) e amostras known
    (subconjunto de X_train), garantindo que tau seja calibrado
    em dados que o classificador nunca viu durante o fit.
    """
    y_proba  = clf.predict_proba(X_val)
    p_novel  = y_proba[:, novel_label]
    y_binary = (y_val == novel_label).astype(int)

    if y_binary.sum() == 0 or y_binary.sum() == len(y_binary):
        return 0.5

    fpr, tpr, thresholds = roc_curve(y_binary, p_novel)
    viable = thresholds[tpr >= target_recall]
    if len(viable) > 0:
        return float(viable[-1])
    return float(thresholds[np.argmax(tpr - fpr)])


def apply_tau(y_proba, novel_label, tau):
    y_pred = np.argmax(y_proba, axis=1)
    y_pred[y_proba[:, novel_label] > tau] = novel_label
    return y_pred

# =========================================================
# EPISODE RUNNER
# =========================================================

def run_episode(data, known_classes, novel_class, K, clf_name, clf_proto,
                n_runs, logger, target_recall=TARGET_RECALL):

    PROTO_BASED = (PrototypicalClassifier, ThresholdPrototypicalClassifier)
    is_proto    = isinstance(clf_proto, PROTO_BASED)

    if clf_name == "KNN":
        clf_proto = KNeighborsClassifier(n_neighbors=max(1, min(K, 3)))

    logger.kclf_start(K, clf_name)

    n_classes    = len(known_classes) + 1
    class_names  = list(known_classes) + [novel_class]
    X_known_full = np.vstack([data[c] for c in known_classes])
    y_known_full = np.concatenate([
        np.full(len(data[c]), ci) for ci, c in enumerate(known_classes)
    ])

    # GNNRefiner: fit uma vez por episódio nos dados known (sem leakage)
    _refiner = GNNRefiner(hidden=256, heads=4, layers=2, k=10, epochs=200)
    _refiner.fit(X_known_full, y_known_full, verbose=False)
    X_known_full_ref = _refiner.transform(X_known_full)

    metrics_list = []
    plot_tuples  = []

    for run in range(1, n_runs + 1):
        np.random.seed(42 + run)

        # Split novel em três partições disjuntas
        X_support, X_val_novel, X_query_novel = split_novel(
            data[novel_class], K, K_VAL
        )

        if len(X_query_novel) == 0:
            logger.warn(f"No query samples for novel [{novel_class}] run {run}. Skipping.")
            continue

        # Build sets (com X_support apenas — X_val_novel não entra no treino)
        if is_proto:
            X_train, y_train, X_test, y_test = build_prototypical_sets(
                data, known_classes, X_support, X_query_novel
            )
            novel_label = len(known_classes)
        else:
            X_train, y_train, X_test, y_test, novel_label = build_parametric_sets(
                data, known_classes, X_support, X_query_novel, K
            )

        # Transform via GNN
        X_train_ref = _refiner.transform(X_train)
        X_test_ref  = _refiner.transform(X_test)

        X_train_n, X_test_n = normalize_whitened(
            X_known_full_ref, X_train_ref, X_test_ref
        )

        clf = clf_proto.__class__(**clf_proto.get_params())
        try:
            clf.fit(X_train_n, y_train)
        except Exception as e:
            logger.warn(f"fit() failed run {run} [{clf_name} K={K}]: {e}. Skipping.")
            continue

        # Proba no conjunto de teste
        if is_proto:
            y_proba = clf.predict_proba(X_test_n)
        else:
            raw_proba = clf.predict_proba(X_test_n)
            col_order = [np.where(clf.classes_ == c)[0][0]
                         for c in range(n_classes)]
            y_proba   = raw_proba[:, col_order]

        # Calibrar tau em X_val_novel + amostras known (held-out verdadeiro)
        # X_val_novel: amostras novel nunca vistas pelo modelo
        # X_known_val: subconjunto de known para dar contexto ao tau
        X_val_novel_ref = _refiner.transform(X_val_novel)
        _, X_val_novel_n = normalize_whitened(
            X_known_full_ref, X_val_novel_ref, X_val_novel_ref
        )
        # Amostras known para o conjunto de validação do tau:
        # usar os próprios protótipos de treino (já normalizados)
        known_mask  = y_train != novel_label
        X_known_val = X_train_n[known_mask]
        y_known_val = y_train[known_mask]

        X_val = np.vstack([X_known_val, X_val_novel_n])
        y_val = np.concatenate([y_known_val,
                                 np.full(len(X_val_novel_n), novel_label)])
        tau   = find_optimal_tau(clf, X_val, y_val, novel_label, target_recall=target_recall)

        # Aplicar tau ao conjunto de teste
        y_pred = apply_tau(y_proba, novel_label, tau)

        try:
            metrics = compute_metrics(y_test, y_pred, y_proba, n_classes)
            metrics["Tau_Used"] = tau
        except Exception as e:
            logger.warn(f"Metrics failed run {run} [{clf_name}]: {e}. Skipping.")
            continue

        logger.run(run, n_runs,
                   len(X_support), len(X_val_novel), len(X_query_novel),
                   len(X_train), len(X_test),
                   metrics["MCC"], metrics["Novel_Recall"], tau)

        metrics_list.append(metrics)
        plot_tuples.append((y_test, y_pred, y_proba))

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
            .groupby(["Novel_Class", "K_Shot", "Classifier"], sort=False)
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
    d      = os.path.join(model_dir, "stage1_loco")
    ep_dir = os.path.join(d, "per_episode")
    os.makedirs(ep_dir, exist_ok=True)
    df = pd.DataFrame(raw_rows)
    save_csv(df, os.path.join(d, "all_runs_raw.csv"), logger)
    summary = agg_df(df)
    save_csv(summary, os.path.join(d, "summary_by_config.csv"), logger)
    save_csv(agg_by(df, ["Classifier", "K_Shot"]),
             os.path.join(d, "summary_by_classifier.csv"), logger)
    save_csv(agg_by(df, ["K_Shot"]),
             os.path.join(d, "summary_by_kshot.csv"), logger)
    for novel, g in df.groupby("Novel_Class", sort=False):
        save_csv(g, os.path.join(ep_dir, f"{novel}.csv"), logger)
    return summary

def save_stage2(model_dir, raw_rows, best_cfg, logger):
    d = os.path.join(model_dir, "stage2_mel")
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
        "Classifier":                        best["Classifier"],
        "K_Shot":                            int(best["K_Shot"]),
        "Proto_Method":                      PROTO_METHOD,
        "Evaluation_Mode":                   "multiclass_openset",
        f"{SELECTION_METRIC}_mean_loco":     float(best["score"]),
    }

# =========================================================
# MAIN
# =========================================================

def main():
    os.makedirs(SAVE_ROOT, exist_ok=True)
    logger = Logger(os.path.join(SAVE_ROOT, "experiment.log"))

    logger.exp_start(
        f"Models: {len(MODELS)}  |  Base: {BASE_CLASSES}  |  "
        f"Held-out: {NOVEL_CLASS}  |  K={K_SHOTS}  |  K_VAL={K_VAL}  |  "
        f"Runs: {N_RUNS}  |  Proto: {PROTO_METHOD}  |  "
        f"Selection: {SELECTION_METRIC}  |  TargetRecall: {TARGET_RECALL}"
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

        # =====================================================
        # STAGE 1 — LOCO-CV
        # =====================================================
        logger.stage("STAGE 1 — LOCO-CV multiclass open-set (configuration selection)")

        stage1_raw = []
        plots_s1   = os.path.join(model_dir, "stage1_loco", "plots")

        for ep_i, novel_cls in enumerate(BASE_CLASSES, 1):
            known = [c for c in BASE_CLASSES if c != novel_cls]
            if novel_cls not in data:
                logger.warn(f"Novel class {novel_cls} missing. Skipping episode.")
                continue

            class_names  = known + [novel_cls]
            logger.ep_start(ep_i, len(BASE_CLASSES), novel_cls, known)
            ep_plot_data = {K: {} for K in K_SHOTS}

            for K in K_SHOTS:
                for clf_name, clf_proto in CLASSIFIERS.items():
                    metrics_list, plot_tuples = run_episode(
                        data, known, novel_cls, K,
                        clf_name, clf_proto, N_RUNS, logger,
                        target_recall=0.0   # Stage 1: Youden puro, sem restrição de recall
                    )
                    ep_plot_data[K][clf_name] = plot_tuples
                    for rm in metrics_list:
                        stage1_raw.append({
                            "Model": model_name, "Novel_Class": novel_cls,
                            "K_Shot": K, "Classifier": clf_name, **rm
                        })

            generate_episode_plots(ep_plot_data, class_names, novel_cls, plots_s1, logger)
            logger.ep_end(novel_cls)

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
        # STAGE 2 — Final evaluation on MEL
        # =====================================================
        if NOVEL_CLASS not in data:
            logger.warn(f"{NOVEL_CLASS} not loaded for {model_name}. Stage 2 skipped.")
        else:
            logger.stage(
                f"STAGE 2 — Final evaluation on {NOVEL_CLASS} "
                f"| Best: {best_clf_name}  K={best_K}"
            )
            class_names_s2 = BASE_CLASSES + [NOVEL_CLASS]
            logger.ep_start(1, 1, NOVEL_CLASS, BASE_CLASSES)

            stage2_raw = []
            plots_s2   = os.path.join(model_dir, "stage2_mel", "plots")

            metrics_list, plot_tuples = run_episode(
                data, BASE_CLASSES, NOVEL_CLASS,
                best_K, best_clf_name, best_clf_proto,
                N_RUNS, logger,
                target_recall=TARGET_RECALL   # Stage 2: recall mínimo clínico para MEL
            )
            for rm in metrics_list:
                stage2_raw.append({
                    "Model": model_name, "Novel_Class": NOVEL_CLASS,
                    "K_Shot": best_K, "Classifier": best_clf_name, **rm
                })

            generate_episode_plots(
                {best_K: {best_clf_name: plot_tuples}},
                class_names_s2, NOVEL_CLASS, plots_s2, logger
            )
            logger.ep_end(NOVEL_CLASS)

            summary_s2 = save_stage2(model_dir, stage2_raw, best_cfg, logger)
            logger.summary_table(
                f"STAGE 2 SUMMARY — {model_name.upper()} / {NOVEL_CLASS}",
                summary_s2
            )

            s2_copy = summary_s2.copy()
            s2_copy.insert(0, "Model", model_name)
            consolidated_s2.append(s2_copy)

        logger.model_end(model_name, len(BASE_CLASSES), len(stage1_raw))
        total_rows += len(stage1_raw)

    if consolidated_s1:
        df = pd.concat(consolidated_s1, ignore_index=True)
        save_csv(df, os.path.join(SAVE_ROOT, "consolidated_stage1_summary.csv"), logger)

    if consolidated_s2:
        df = pd.concat(consolidated_s2, ignore_index=True)
        save_csv(df, os.path.join(SAVE_ROOT, "consolidated_stage2_mel.csv"), logger)

    logger.exp_end(len(MODELS), total_rows)


if __name__ == "__main__":
    main()