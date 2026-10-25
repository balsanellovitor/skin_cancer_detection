"""
Few-Shot Adaptation to a Held-Out Diagnostic Class
====================================================
Protocol (E. Flores, 2026) — full ablation version.

Classifiers
-----------
  Parametric  : SVM, KNN, LR (Logistic Regression), LDA (shrinkage)
  Prototypical: Proto-Euc, Proto-Cos

Prototype extraction (parametric classifiers, known classes)
------------------------------------------------------------
  PROTO_METHOD = "kmeans"   → K-means, nearest real sample to each center
  PROTO_METHOD = "kmedoids" → K-medoids (PAM), minimises intra-cluster L2 sum

  Controlled by the PROTO_METHOD config constant.
  Prototypical classifiers always use the full-data class mean; they bypass
  this step entirely.

Plots saved per episode
-----------------------
  roc_{novel}_{K}.png   — all classifiers overlaid (mean ± 1-std band)
  cm_{novel}_{K}_{clf}.png — normalised confusion matrix (aggregated over runs)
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
import matplotlib.gridspec as gridspec
import warnings

from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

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

warnings.filterwarnings("ignore", category=UserWarning)

# =========================================================
# ANSI
# =========================================================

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
        self._w(f"{C.BG_BLUE}{C.BOLD}{C.WHITE}  {'FEW-SHOT — HELD-OUT CLASS PROTOCOL':^80}  {C.RESET}")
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
        self._w(f"    {C.BOLD}K={K:<2}{C.RESET}  clf={C.CYAN}{clf:<12}{C.RESET}  running {N_RUNS} runs...")

    def kclf_end(self, K, clf, df_runs):
        t = time.perf_counter() - self._kt0
        mu_mcc  = df_runs["MCC"].mean();   sd_mcc = df_runs["MCC"].std()
        mu_auc  = df_runs["AUC"].mean();   sd_auc = df_runs["AUC"].std()
        mu_f1   = df_runs["F1"].mean();    sd_f1  = df_runs["F1"].std()
        mu_bacc = df_runs["Balanced_Accuracy"].mean()
        mc = C.GREEN if mu_mcc >= 0.5 else (C.YELLOW if mu_mcc >= 0.2 else C.RED)
        ac = C.GREEN if mu_auc >= 0.75 else (C.YELLOW if mu_auc >= 0.6 else C.RED)
        self._w(f"    {C.GRAY}>{C.RESET} "
                f"MCC={mc}{mu_mcc:+.4f}+-{sd_mcc:.4f}{C.RESET}  "
                f"AUC={ac}{mu_auc:.4f}+-{sd_auc:.4f}{C.RESET}  "
                f"F1={C.WHITE}{mu_f1:.4f}+-{sd_f1:.4f}{C.RESET}  "
                f"BACC={C.WHITE}{mu_bacc:.4f}{C.RESET}  "
                f"{C.GRAY}({t:.1f}s){C.RESET}")

    def run(self, r, nr, sup, qry, trn, tst, mcc, auc):
        mc = C.GREEN if mcc >= 0.5 else (C.YELLOW if mcc >= 0.2 else C.RED)
        ac = C.GREEN if auc >= 0.75 else (C.YELLOW if auc >= 0.6 else C.RED)
        self._w(f"      run {C.WHITE}{r}/{nr:<4}{C.RESET}"
                f"  sup={C.GRAY}{sup}{C.RESET} qry={C.GRAY}{qry}{C.RESET}"
                f"  trn={C.GRAY}{trn}{C.RESET} tst={C.GRAY}{tst}{C.RESET}  |"
                f"  MCC={mc}{mcc:+.4f}{C.RESET}"
                f"  AUC={ac}{auc:.4f}{C.RESET}")

    def best_config(self, cfg):
        self._w("")
        self._w(f"  {C.BOLD}{C.GREEN}BEST CONFIGURATION (by {SELECTION_METRIC} mean over LOCO-CV){C.RESET}")
        self._w(f"  {C.GRAY}{'-'*78}{C.RESET}")
        for k, v in cfg.items():
            self._w(f"    {k:<30}: {C.WHITE}{v}{C.RESET}")
        self._w(f"  {C.GRAY}{'-'*78}{C.RESET}")
        self._w("")

    def summary_table(self, label, df):
        self._w("")
        self._w(f"  {C.BOLD}{C.CYAN}{label}{C.RESET}")
        self._w(f"  {C.GRAY}{'-'*78}{C.RESET}")
        hdr = (f"  {'Clf':<12} {'Novel':<6} {'K':>2}  "
               f"{'MCC':>9}  {'AUC':>9}  {'F1':>9}  {'BACC':>9}  {'Recall':>9}")
        self._w(f"{C.GRAY}{hdr}{C.RESET}")
        self._w(f"  {C.GRAY}{'.'*78}{C.RESET}")
        for _, r in df.iterrows():
            mc = C.GREEN if r["MCC_mean"] >= 0.5 else (C.YELLOW if r["MCC_mean"] >= 0.2 else C.RED)
            self._w(f"  {r['Classifier']:<12} {r['Novel_Class']:<6} {int(r['K_Shot']):>2}  "
                    f"{mc}{r['MCC_mean']:>+9.4f}{C.RESET}  "
                    f"{r['AUC_mean']:>9.4f}  {r['F1_mean']:>9.4f}  "
                    f"{r['Balanced_Accuracy_mean']:>9.4f}  {r['Recall_mean']:>9.4f}")
        self._w(f"  {C.GRAY}{'-'*78}{C.RESET}")

    def plot_saved(self, path):
        self._w(f"  {C.BLUE}[PLOT]{C.RESET} {C.DIM}{path}{C.RESET}")

    def save(self, path):
        self._w(f"  {C.GREEN}[SAVE]{C.RESET} {C.DIM}{path}{C.RESET}")

    def info(self, msg): self._w(f"  {C.GRAY}[INFO]{C.RESET} {msg}")
    def warn(self, msg): self._w(f"  {C.YELLOW}[WARN]{C.RESET} {msg}")


# =========================================================
# PROTOTYPICAL CLASSIFIER
# =========================================================

class PrototypicalClassifier:
    """
    Nearest-prototype classifier for binary few-shot open-set detection.

    fit() receives multi-class integer labels:
        0 … n_known-1  →  known classes (one label per class)
        n_known         →  novel class (highest label, by convention)
    One prototype (class mean) is computed per label.

    predict() returns binary labels: 1 if nearest prototype is the novel one.
    predict_proba() uses softmax over negative distances (Snell et al., 2017).

    For known classes, prototypes are computed from ALL available samples,
    providing the most stable centroid estimate. Novel prototype uses K support
    samples only. This asymmetry reflects the open-set scenario.

    Parameters
    ----------
    metric : {'cosine', 'euclidean'}
    temperature : float  (softmax temperature, 1.0 = standard prototypical loss)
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
        self._novel_idx     = self._sorted_labels.index(self.novel_label_)
        return self

    def predict(self, X):
        dists = np.stack(
            [self._dist(X, self.prototypes_[c]) for c in self._sorted_labels], axis=1
        )
        return (np.argmin(dists, axis=1) == self._novel_idx).astype(int)

    def predict_proba(self, X):
        dists  = np.stack(
            [self._dist(X, self.prototypes_[c]) for c in self._sorted_labels], axis=1
        )
        logits = -dists / self.temperature
        logits -= logits.max(axis=1, keepdims=True)
        exp_l  = np.exp(logits)
        sm     = exp_l / exp_l.sum(axis=1, keepdims=True)
        p_nov  = sm[:, self._novel_idx]
        return np.column_stack([1.0 - p_nov, p_nov])

class ThresholdPrototypicalClassifier:
    """
    Detector de novidade baseado em distância ao protótipo mais próximo
    das classes conhecidas. Não depende de amostras da classe novel para
    tomar a decisão de classificação.
 
    Princípio
    ---------
    Um ponto de query é classificado como "novel" se sua distância ao
    protótipo mais próximo de qualquer classe conhecida exceder um limiar τ.
    Pontos dentro do raio τ das classes conhecidas são classificados como
    "known". Isso reformula o problema de detecção de novidade como anomaly
    detection sobre o espaço das classes conhecidas, sem assumir nada sobre
    a distribuição da classe novel.
 
    Calibração do limiar τ
    ----------------------
    τ é definido como o percentil `percentile` da distribuição de distâncias
    das amostras de treino das classes conhecidas ao seu protótipo mais
    próximo. Isso tem interpretação direta:
 
        percentile=95 → ~5% das amostras conhecidas ficam além de τ
                        (taxa de falso positivo esperada ≈ 0.05 no lado known)
        percentile=90 → ~10% de FP → maior recall de novel, menos especificidade
        percentile=99 → ~1%  de FP → menor recall de novel, mais especificidade
 
    No LOCO-CV, diferentes valores de percentile competem via SELECTION_METRIC
    e o melhor é propagado para o estágio 2 com MEL.
 
    Relação com PrototypicalClassifier
    ------------------------------------
    PrototypicalClassifier precisa de um protótipo de MEL (estimado de K
    amostras) e classifica por vizinho mais próximo entre todos os protótipos.
    O problema é que com K=5 o protótipo de MEL é muito ruidoso e pode estar
    geometricamente mais próximo dos protótipos das classes conhecidas do que
    da maioria das queries de MEL.
 
    ThresholdPrototypicalClassifier ignora completamente as amostras de suporte
    da classe novel durante o fit() — elas são aceitas pela assinatura mas
    descartadas. A decisão é feita apenas pela geometria das classes conhecidas.
 
    predict_proba()
    ---------------
    Usa uma sigmoid centrada em τ e escalada pelo desvio padrão da distribuição
    within-known. Produz escores monotonicamente crescentes com a distância,
    o que é suficiente para computar AUC sem assumir um modelo probabilístico.
 
    Parameters
    ----------
    metric : {'cosine', 'euclidean'}
        Cosine é mais robusto em espaços de alta dimensão (768–1024 dims)
        por conta da concentração de medida que afeta a distância Euclidiana.
    percentile : float em (0, 100)
        Percentil da distribuição within-known usado como limiar.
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
 
    # ----------------------------------------------------------
    def _dist(self, A, b):
        """Distância de cada linha de A ao vetor b."""
        if self.metric == "cosine":
            norms_A = np.linalg.norm(A, axis=1, keepdims=True) + 1e-8
            norm_b  = np.linalg.norm(b) + 1e-8
            return 1.0 - (A / norms_A) @ (b / norm_b)
        return np.linalg.norm(A - b, axis=1)
 
    def _min_known_dist(self, X):
        """Distância de cada amostra em X ao protótipo known mais próximo."""
        dists = np.stack(
            [self._dist(X, self.prototypes_[c]) for c in self._known_labels],
            axis=1
        )                          # shape (N, n_known_classes)
        return dists.min(axis=1)   # shape (N,)
 
    # ----------------------------------------------------------
    def fit(self, X, y):
        """
        Recebe o mesmo formato de build_prototypical_sets:
            y = 0 … n_known-1  para classes conhecidas
            y = n_known         para a classe novel
 
        As amostras de novel (y == novel_label) são completamente ignoradas.
        Protótipos e limiar são derivados exclusivamente das classes conhecidas.
        """
        self.classes_     = np.unique(y)
        self.novel_label_ = int(self.classes_.max())
 
        # Protótipos das classes conhecidas (média de todos os samples)
        self.prototypes_ = {
            int(c): X[y == c].mean(axis=0)
            for c in self.classes_
            if int(c) != self.novel_label_
        }
        self._known_labels = sorted(self.prototypes_.keys())
 
        # Distribuição within-known: distâncias das amostras conhecidas
        # ao seu protótipo mais próximo — base para calibrar τ
        X_known      = X[y != self.novel_label_]
        within_dists = self._min_known_dist(X_known)
 
        self.threshold_ = np.percentile(within_dists, self.percentile)
        self._dist_std  = within_dists.std() + 1e-8
 
        return self
 
    def predict(self, X):
        d = self._min_known_dist(X)
        return (d > self.threshold_).astype(int)
 
    def predict_proba(self, X):
        d = self._min_known_dist(X)
        # Sigmoid centrada em τ, escalada pelo desvio padrão within-known.
        # P(novel) cresce monotonicamente com a distância ao espaço known.
        p_novel = 1.0 / (1.0 + np.exp(-(d - self.threshold_) / self._dist_std))
        return np.column_stack([1.0 - p_novel, p_novel])
 



# =========================================================
# CONFIG
# =========================================================

np.random.seed(42)

FEATURE_BASE_FOLDER = "features"
SAVE_ROOT           = "results-binary"

# MODELS       = ["biomedclip"]
MODELS       = ["swin", "vit", "tnt", "deit", "cait", "dino"]
ALL_CLASSES  = ["BCC", "CCE", "ACK", "SEK", "MEL", "NEV"]
NOVEL_CLASS  = "MEL"
BASE_CLASSES = [c for c in ALL_CLASSES if c != NOVEL_CLASS]

K_SHOTS          = [1, 3, 5]
N_RUNS           = 10
SELECTION_METRIC = "MCC"

# Prototype extraction method for parametric classifiers.
# "kmeans"   : standard K-means, nearest real sample to each cluster center.
# "kmedoids" : PAM K-medoids, minimises total intra-cluster L2 distance.
# Prototypical classifiers always use the full-data class mean regardless.
PROTO_METHOD = "kmedoids"   # "kmeans" | "kmedoids"

# LDA note: solver='lsqr' + shrinkage='auto' applies Ledoit-Wolf covariance
# shrinkage, which is specifically designed for small-n / high-d settings.
# This makes LDA viable even when training set size is smaller than feature dim.
#
# LR note: class_weight='balanced' compensates for the label imbalance between
# K known-class prototypes and K novel support samples in the training set.
CLASSIFIERS = {
    # Grupo A: paramétricos, vários k-means
    "SVM":  SVC(probability=True, random_state=42, class_weight="balanced"),
    "KNN":  KNeighborsClassifier(),
    "LR":   LogisticRegression(max_iter=1000, class_weight="balanced",
                               random_state=42, solver="lbfgs"),
    "LDA":  LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
 
    # Grupo B: prototypical clássico (usa protótipo de K amostras da novel)
    "Proto-Euc": PrototypicalClassifier(metric="euclidean"),
    "Proto-Cos": PrototypicalClassifier(metric="cosine"),
 
    # Grupo C: threshold open-set (ignora amostras da novel no fit)
    "Thresh-Cos-90": ThresholdPrototypicalClassifier(metric="cosine",     percentile=90.0),
    "Thresh-Cos-95": ThresholdPrototypicalClassifier(metric="cosine",     percentile=95.0),
    "Thresh-Cos-99": ThresholdPrototypicalClassifier(metric="cosine",     percentile=99.0),
    "Thresh-Euc-90": ThresholdPrototypicalClassifier(metric="euclidean",  percentile=90.0),
    "Thresh-Euc-95": ThresholdPrototypicalClassifier(metric="euclidean",  percentile=95.0),
    "Thresh-Euc-99": ThresholdPrototypicalClassifier(metric="euclidean",  percentile=99.0),
}


# Colour palette for plots (one colour per classifier, consistent across figures)
CLF_COLORS = {
    "SVM":       "#e41a1c",
    "KNN":       "#377eb8",
    "LR":        "#4daf4a",
    "LDA":       "#984ea3",
    "Proto-Euc": "#ff7f00",
    "Proto-Cos": "#a65628",
}

METRIC_COLS = [
    "Accuracy", "Balanced_Accuracy", "Precision",
    "Recall", "Specificity", "F1", "MCC", "AUC"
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
# Fit on full known-class pool; transform train and test.
# =========================================================

def normalize(X_known_full, X_train, X_test):
    mean = X_known_full.mean(axis=0)
    std  = X_known_full.std(axis=0) + 1e-8

    X_kf_z = (X_known_full - mean) / std
    X_tr_z  = (X_train      - mean) / std
    X_te_z  = (X_test       - mean) / std

    scaler = MinMaxScaler()
    scaler.fit(X_kf_z)

    return scaler.transform(X_tr_z), scaler.transform(X_te_z)

# =========================================================
# PROTOTYPE EXTRACTION
# =========================================================

def _kmeans_prototypes(X, K):
    """
    Returns (prototype_vectors, prototype_indices).
    Prototype = nearest real sample to each K-means cluster centre.
    """
    if len(X) <= K:
        return X, np.arange(len(X))

    km = KMeans(n_clusters=K, random_state=np.random.randint(0, 100000), n_init=10)
    labels  = km.fit_predict(X)
    centers = km.cluster_centers_

    protos, pidx = [], []
    for c in range(K):
        members = np.where(labels == c)[0]
        if len(members) == 0:
            continue
        nearest = members[np.argmin(np.linalg.norm(X[members] - centers[c], axis=1))]
        protos.append(X[nearest])
        pidx.append(nearest)

    return np.array(protos), np.array(pidx)


def _kmedoids_prototypes(X, K):
    """
    PAM (Partitioning Around Medoids) K-medoids.
    Returns (medoid_vectors, medoid_indices).

    Medoid of a cluster = the point that minimises the sum of pairwise L2
    distances to all other points in the same cluster. Unlike K-means centroids,
    medoids are always actual data points, making them robust to outliers and
    meaningful in the original feature space.

    Pairwise distances are computed via sklearn.metrics.pairwise_distances,
    which avoids the O(n·d·n) intermediate array of the naive broadcast approach.
    """
    if len(X) <= K:
        return X, np.arange(len(X))

    n = len(X)
    D = pairwise_distances(X, metric="euclidean")  # (n, n), computed efficiently

    rng = np.random.RandomState(np.random.randint(0, 100000))
    medoid_idx = rng.choice(n, K, replace=False)

    for _ in range(100):
        # Assignment step: each point → nearest medoid
        labels = np.argmin(D[:, medoid_idx], axis=1)

        new_medoids = medoid_idx.copy()
        for k in range(K):
            cluster = np.where(labels == k)[0]
            if len(cluster) == 0:
                continue
            # Update step: pick the cluster member minimising sum of distances
            within_dists = D[np.ix_(cluster, cluster)].sum(axis=1)
            new_medoids[k] = cluster[np.argmin(within_dists)]

        if np.all(new_medoids == medoid_idx):
            break
        medoid_idx = new_medoids

    return X[medoid_idx], medoid_idx


def extract_prototypes(X, K):
    """Dispatch to the configured prototype extraction method."""
    if PROTO_METHOD == "kmedoids":
        return _kmedoids_prototypes(X, K)
    return _kmeans_prototypes(X, K)


# =========================================================
# METRICS
# =========================================================

def compute_metrics(y_true, y_pred, y_proba):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp + 1e-8)

    return {
        "Accuracy":          accuracy_score(y_true, y_pred),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Precision":         precision_score(y_true, y_pred, zero_division=0),
        "Recall":            recall_score(y_true, y_pred, zero_division=0),
        "Specificity":       specificity,
        "F1":                f1_score(y_true, y_pred, zero_division=0),
        "MCC":               matthews_corrcoef(y_true, y_pred),
        "AUC":               roc_auc_score(y_true, y_proba),
    }

# =========================================================
# TRAIN / TEST BUILDERS
# =========================================================

def build_parametric_sets(data, known_classes, X_support, X_query_novel, K):
    """
    For SVM / KNN / LR / LDA.
    Train: K prototypes per known class (label 0) + K novel support (label 1).
    Test : all known samples minus their prototypes (label 0)
           + novel query samples (label 1).
    Prototype method is controlled by the global PROTO_METHOD constant.
    """
    X_train, y_train = [], []
    proto_indices    = {}

    for cls in known_classes:
        protos, pidx = extract_prototypes(data[cls], K)
        proto_indices[cls] = pidx
        X_train.append(protos)
        y_train.extend([0] * len(protos))

    X_train.append(X_support)
    y_train.extend([1] * len(X_support))
    X_train = np.vstack(X_train)
    y_train = np.array(y_train)

    X_test, y_test = [], []
    for cls in known_classes:
        excl = np.setdiff1d(np.arange(len(data[cls])), proto_indices[cls])
        X_test.append(data[cls][excl])
        y_test.extend([0] * len(excl))
    X_test.append(X_query_novel)
    y_test.extend([1] * len(X_query_novel))
    X_test = np.vstack(X_test)
    y_test = np.array(y_test)

    return X_train, y_train, X_test, y_test


def build_prototypical_sets(data, known_classes, X_support, X_query_novel):
    """
    For PrototypicalClassifier.
    Train: ALL samples per known class with per-class integer labels (0…n_known-1)
           + K novel support samples labelled n_known.
           Passing all known-class data maximises centroid stability.
    Test : ALL known-class samples (binary label 0) + novel query (binary label 1).
           No train/test overlap concern: the prototype is the class mean (a
           sufficient statistic), not a memorised training point.
    y_train is multi-class; y_test is binary.
    """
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
    for cls in known_classes:
        X_test.append(data[cls])
        y_test.extend([0] * len(data[cls]))
    X_test.append(X_query_novel)
    y_test.extend([1] * len(X_query_novel))
    X_test = np.vstack(X_test)
    y_test = np.array(y_test)

    return X_train, y_train, X_test, y_test


# =========================================================
# PLOTS
# =========================================================

FPR_GRID = np.linspace(0, 1, 200)


def plot_roc_episode(plot_data, novel_class, K, save_dir, logger):
    """
    Overlay ROC curves for all classifiers in one figure.

    plot_data : dict  { clf_name: [(y_true, y_proba), ...] }  — one tuple per run
    Each classifier's curve is the mean ± 1-std band over runs,
    computed by interpolating individual ROC curves onto FPR_GRID.
    """
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Chance")

    for clf_name, runs in plot_data.items():
        tprs, aucs = [], []
        for y_true, y_proba in runs:
            try:
                fpr, tpr, _ = roc_curve(y_true, y_proba)
                tprs.append(np.interp(FPR_GRID, fpr, tpr))
                aucs.append(roc_auc_score(y_true, y_proba))
            except Exception:
                continue

        if not tprs:
            continue

        mean_tpr = np.mean(tprs, axis=0)
        std_tpr  = np.std(tprs, axis=0)
        mu_auc   = np.mean(aucs)
        sd_auc   = np.std(aucs)
        color    = CLF_COLORS.get(clf_name, None)

        line, = ax.plot(FPR_GRID, mean_tpr, lw=1.8, color=color,
                        label=f"{clf_name}  AUC={mu_auc:.3f}±{sd_auc:.3f}")
        ax.fill_between(FPR_GRID,
                        np.clip(mean_tpr - std_tpr, 0, 1),
                        np.clip(mean_tpr + std_tpr, 0, 1),
                        alpha=0.12, color=line.get_color())

    ax.set_xlim([0, 1]);  ax.set_ylim([0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate",  fontsize=11)
    ax.set_title(f"ROC curves — Novel: {novel_class}  |  K={K}  |  {PROTO_METHOD}",
                 fontsize=11)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    ax.grid(True, alpha=0.25)

    fname = os.path.join(save_dir, f"roc_{novel_class}_K{K}.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.plot_saved(fname)


def plot_cm_classifier(run_cms, clf_name, novel_class, K, save_dir, logger):
    """
    Aggregate confusion matrices from all runs (element-wise sum),
    then normalise by row (true label) to obtain recall-based proportions.

    run_cms : list of 2×2 np.ndarray (one raw CM per run)
    """
    agg  = np.sum(run_cms, axis=0).astype(float)
    norm = agg / (agg.sum(axis=1, keepdims=True) + 1e-8)

    fig, ax = plt.subplots(figsize=(4.0, 3.5))
    im = ax.imshow(norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    labels = ["Known (0)", "Novel (1)"]
    ax.set_xticks([0, 1]);  ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticks([0, 1]);  ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted", fontsize=10)
    ax.set_ylabel("True",      fontsize=10)
    ax.set_title(f"CM — {clf_name}\nNovel: {novel_class}  K={K}  {PROTO_METHOD}",
                 fontsize=9)

    for i in range(2):
        for j in range(2):
            raw_n = int(agg[i, j])
            prop  = norm[i, j]
            text  = f"{prop:.2f}\n(n={raw_n})"
            color = "white" if prop > 0.55 else "black"
            ax.text(j, i, text, ha="center", va="center",
                    fontsize=9, color=color, fontweight="bold")

    fig.tight_layout()
    fname = os.path.join(save_dir, f"cm_{novel_class}_K{K}_{clf_name}.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.plot_saved(fname)


def generate_episode_plots(episode_plot_data, novel_class, save_dir, logger):
    """
    Drives ROC and CM plot generation for one completed LOCO episode.

    episode_plot_data : dict
        { K: { clf_name: [(y_true, y_pred, y_proba), ...] } }
    """
    os.makedirs(save_dir, exist_ok=True)

    for K, clf_dict in episode_plot_data.items():

        # ROC — all classifiers overlaid
        roc_input = {
            clf: [(yt, yp) for yt, _, yp in runs]
            for clf, runs in clf_dict.items()
        }
        plot_roc_episode(roc_input, novel_class, K, save_dir, logger)

        # Confusion matrices — one per classifier
        for clf_name, runs in clf_dict.items():
            run_cms = []
            for y_true, y_pred, _ in runs:
                cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
                run_cms.append(cm)
            if run_cms:
                plot_cm_classifier(run_cms, clf_name, novel_class, K, save_dir, logger)


# =========================================================
# EPISODE RUNNER
# =========================================================

def run_episode(data, known_classes, novel_class, K, clf_name, clf_proto,
                n_runs, logger):
    """
    Runs n_runs repetitions of a K-shot episode.

    Returns
    -------
    metrics_list  : list of metric dicts (one per run)
    plot_tuples   : list of (y_true, y_pred, y_proba) arrays (one per run)
    """
    PROTO_BASED = (PrototypicalClassifier, ThresholdPrototypicalClassifier)
    is_proto = isinstance(clf_proto, PROTO_BASED)

    # KNN: cap n_neighbors to avoid degenerate queries on tiny training sets
    if clf_name == "KNN":
        clf_proto = KNeighborsClassifier(n_neighbors=max(1, min(K, 3)))

    logger.kclf_start(K, clf_name)

    X_known_full = np.vstack([data[c] for c in known_classes])
    metrics_list = []
    plot_tuples  = []

    for run in range(1, n_runs + 1):
        np.random.seed(42 + run)

        perm          = np.random.permutation(len(data[novel_class]))
        X_support     = data[novel_class][perm[:K]]
        X_query_novel = data[novel_class][perm[K:]]

        if is_proto:
            X_train, y_train, X_test, y_test = build_prototypical_sets(
                data, known_classes, X_support, X_query_novel
            )
        else:
            X_train, y_train, X_test, y_test = build_parametric_sets(
                data, known_classes, X_support, X_query_novel, K
            )

        X_train_n, X_test_n = normalize(X_known_full, X_train, X_test)

        clf = clf_proto.__class__(**clf_proto.get_params())

        try:
            clf.fit(X_train_n, y_train)
        except Exception as e:
            logger.warn(f"fit() failed run {run} [{clf_name} K={K}]: {e}. Skipping.")
            continue

        y_pred  = clf.predict(X_test_n)
        y_proba = clf.predict_proba(X_test_n)[:, 1]

        try:
            metrics = compute_metrics(y_test, y_pred, y_proba)
        except Exception as e:
            logger.warn(f"Metrics failed run {run} [{clf_name}]: {e}. Skipping.")
            continue

        logger.run(run, n_runs,
                   len(X_support), len(X_query_novel),
                   len(X_train), len(X_test),
                   metrics["MCC"], metrics["AUC"])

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
        r = {}
        for m in METRIC_COLS:
            r[f"{m}_mean"] = g[m].mean()
            r[f"{m}_std"]  = g[m].std()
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
#
# {SAVE_ROOT}/
# ├── experiment.log
# ├── consolidated_stage1_summary.csv
# ├── consolidated_stage2_mel.csv
# └── {model}/
#     ├── stage1_loco/
#     │   ├── all_runs_raw.csv
#     │   ├── summary_by_config.csv        (novel × K × clf)
#     │   ├── summary_by_classifier.csv    (clf × K)
#     │   ├── summary_by_kshot.csv         (K only)
#     │   ├── per_episode/{novel}.csv
#     │   └── plots/
#     │       ├── roc_{novel}_K{k}.png
#     │       └── cm_{novel}_K{k}_{clf}.png
#     └── stage2_mel/
#         ├── all_runs_raw.csv
#         ├── summary_by_config.csv
#         ├── best_config_used.csv
#         └── plots/
#             ├── roc_MEL_K{k}.png
#             └── cm_MEL_K{k}_{clf}.png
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
        "Classifier":                    best["Classifier"],
        "K_Shot":                        int(best["K_Shot"]),
        "Proto_Method":                  PROTO_METHOD,
        f"{SELECTION_METRIC}_mean_loco": float(best["score"]),
    }


# =========================================================
# MAIN
# =========================================================

def main():
    os.makedirs(SAVE_ROOT, exist_ok=True)
    logger = Logger(os.path.join(SAVE_ROOT, "experiment.log"))

    logger.exp_start(
        f"Models: {len(MODELS)}  |  Base: {BASE_CLASSES}  |  "
        f"Held-out: {NOVEL_CLASS}  |  K={K_SHOTS}  |  "
        f"Runs: {N_RUNS}  |  Proto: {PROTO_METHOD}  |  "
        f"Classifiers: {list(CLASSIFIERS.keys())}"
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
        logger.stage("STAGE 1 — LOCO-CV on base classes (configuration selection)")

        stage1_raw  = []
        plots_s1    = os.path.join(model_dir, "stage1_loco", "plots")

        for ep_i, novel_cls in enumerate(BASE_CLASSES, 1):
            known = [c for c in BASE_CLASSES if c != novel_cls]

            if novel_cls not in data:
                logger.warn(f"Novel class {novel_cls} missing. Skipping episode.")
                continue

            logger.ep_start(ep_i, len(BASE_CLASSES), novel_cls, known)

            # Collect plot data indexed by K then clf_name
            ep_plot_data = {K: {} for K in K_SHOTS}

            for K in K_SHOTS:
                for clf_name, clf_proto in CLASSIFIERS.items():
                    metrics_list, plot_tuples = run_episode(
                        data, known, novel_cls, K,
                        clf_name, clf_proto, N_RUNS, logger
                    )
                    ep_plot_data[K][clf_name] = plot_tuples

                    for rm in metrics_list:
                        stage1_raw.append({
                            "Model": model_name, "Novel_Class": novel_cls,
                            "K_Shot": K, "Classifier": clf_name, **rm
                        })

            # Generate plots for this episode (after all K / clf combinations)
            generate_episode_plots(ep_plot_data, novel_cls, plots_s1, logger)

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
        best_cfg = select_best_config(stage1_raw)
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
            logger.ep_start(1, 1, NOVEL_CLASS, BASE_CLASSES)

            stage2_raw = []
            plots_s2   = os.path.join(model_dir, "stage2_mel", "plots")

            metrics_list, plot_tuples = run_episode(
                data, BASE_CLASSES, NOVEL_CLASS,
                best_K, best_clf_name, best_clf_proto,
                N_RUNS, logger
            )
            for rm in metrics_list:
                stage2_raw.append({
                    "Model": model_name, "Novel_Class": NOVEL_CLASS,
                    "K_Shot": best_K, "Classifier": best_clf_name, **rm
                })

            # Stage 2 plots (single classifier, best config)
            generate_episode_plots(
                {best_K: {best_clf_name: plot_tuples}},
                NOVEL_CLASS, plots_s2, logger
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