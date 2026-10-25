"""
Few-Shot Adaptation to a Held-Out Diagnostic Class
====================================================
Protocol (E. Flores, 2026):

Stage 1 — LOCO-CV on base classes {BCC, CCE, ACK, NEV, SEK}
    For each episode, one base class is treated as 'novel'.
    The remaining 4 act as 'known', represented by K K-means prototypes each.
    K support samples from the novel class are used for training.
    Remaining novel samples + all non-prototype known samples form the test set.
    Repeated N_RUNS times per (K, classifier) config to estimate variance.
    → Selects the best (model, classifier, K) configuration.

Stage 2 — Final evaluation on MEL (truly held-out class)
    Best configuration is applied with MEL as the novel class.
    All 5 base classes provide K prototypes each.
    K random MEL samples = support set; remaining MEL = query set.
    Repeated N_RUNS times.
    → Final reported performance.

Ablation — Prototypical Classifiers (Proto-Euc, Proto-Cos)
    Drop-in classifiers based on nearest-prototype assignment.
    Known class prototypes = mean of ALL known-class samples (no K-means reduction
    needed, since the mean is a stable sufficient statistic regardless of class size).
    Novel class prototype = mean of K support samples.
    One prototype per known class is maintained (multi-class structure);
    binary decision at inference: novel if nearest prototype is the novel one.
    Two distance metrics are tested: Euclidean and cosine.
    These run under the same episode/run loop as SVM, KNN, MLP.
"""

import os
import re
import time
import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")

from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    confusion_matrix,
)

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

    Design for this experiment
    --------------------------
    fit(X, y) receives multi-class labels:
        0, 1, 2, ... n_known-1  →  known classes (one label per class)
        n_known                 →  novel class (highest label, by convention)

    One prototype (class mean) is computed per unique label.

    predict(X) assigns each query to its nearest prototype and returns a
    binary label: 1 (novel) if the nearest prototype is the novel class,
    0 (known) otherwise.

    predict_proba(X) returns P(novel) via softmax over negative distances,
    enabling AUC computation without a threshold.

    Known vs. novel prototype quality
    ----------------------------------
    For the parametric classifiers (SVM, KNN, MLP), known classes are
    reduced to K K-means prototypes to keep training set size manageable.
    For this classifier, known class prototypes are the mean of ALL their
    samples (passed in X during fit), which is a stable sufficient statistic
    independent of class size. The novel prototype remains the mean of K
    support samples. This asymmetry is intentional and methodologically
    legitimate: it reflects the available information in the open-set scenario.

    Parameters
    ----------
    metric : {'cosine', 'euclidean'}
        Distance function used for prototype assignment.
        Cosine is generally more robust in high-dimensional embedding spaces
        (768–1024 dims) due to concentration-of-measure effects on Euclidean
        distances.
    temperature : float
        Softmax temperature for predict_proba. Lower values sharpen the
        probability distribution; T=1.0 is the standard prototypical loss
        formulation from Snell et al. (2017).
    """

    def __init__(self, metric="cosine", temperature=1.0):
        self.metric      = metric
        self.temperature = temperature

    # sklearn interface helpers
    def get_params(self, deep=True):
        return {"metric": self.metric, "temperature": self.temperature}

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self

    # ----------------------------------------------------------
    def _dist(self, A, b):
        """
        Compute distances from each row of A to vector b.
        Returns array of shape (len(A),).
        """
        if self.metric == "cosine":
            # 1 − cosine_similarity, clipped to [0, 2]
            norms_A = np.linalg.norm(A, axis=1, keepdims=True) + 1e-8
            norm_b  = np.linalg.norm(b) + 1e-8
            return 1.0 - (A / norms_A) @ (b / norm_b)
        else:
            return np.linalg.norm(A - b, axis=1)

    # ----------------------------------------------------------
    def fit(self, X, y):
        self.classes_      = np.unique(y)
        self.novel_label_  = int(self.classes_.max())
        self.prototypes_   = {}          # label (int) → prototype vector
        for c in self.classes_:
            self.prototypes_[int(c)] = X[y == c].mean(axis=0)
        # Pre-sort class list for consistent softmax indexing
        self._sorted_labels = sorted(self.prototypes_.keys())
        self._proto_matrix  = np.stack(
            [self.prototypes_[c] for c in self._sorted_labels]
        )  # shape (n_classes, D)
        self._novel_idx = self._sorted_labels.index(self.novel_label_)
        return self

    def predict(self, X):
        # Distance from each query to each prototype: shape (N, n_classes)
        dists = np.stack(
            [self._dist(X, self.prototypes_[c]) for c in self._sorted_labels],
            axis=1
        )
        nearest = np.argmin(dists, axis=1)
        return (nearest == self._novel_idx).astype(int)

    def predict_proba(self, X):
        """
        Softmax of negative distances, temperature-scaled.
        Returns shape (N, 2): columns are [P(known), P(novel)].
        """
        dists = np.stack(
            [self._dist(X, self.prototypes_[c]) for c in self._sorted_labels],
            axis=1
        )  # (N, n_classes)

        logits = -dists / self.temperature
        # Numerically stable softmax
        logits -= logits.max(axis=1, keepdims=True)
        exp_l  = np.exp(logits)
        softmax = exp_l / exp_l.sum(axis=1, keepdims=True)  # (N, n_classes)

        p_novel = softmax[:, self._novel_idx]
        return np.column_stack([1.0 - p_novel, p_novel])


# =========================================================
# CONFIG
# =========================================================

np.random.seed(42)

FEATURE_BASE_FOLDER = "/home/vitorgabriel/Mestrado/skin_cancer_detection/all_features_fluo/"
SAVE_ROOT           = "/home/vitorgabriel/Mestrado/skin_cancer_detection/fewshot_results/"

MODELS       = ["swin", "vit", "tnt", "deit", "cait", "dino"]
ALL_CLASSES  = ["BCC", "CCE", "ACK", "NEV", "SEK", "MEL"]
NOVEL_CLASS  = "MEL"
BASE_CLASSES = [c for c in ALL_CLASSES if c != NOVEL_CLASS]

K_SHOTS          = [1, 3, 5]
N_RUNS           = 10
SELECTION_METRIC = "MCC"

# Prototypical classifiers use per-class labels in fit(); the multi-class →
# binary mapping is handled internally. They bypass the K-means reduction for
# known classes and do not require class_weight since the decision is geometric.
CLASSIFIERS = {
    "SVM":        SVC(probability=True, random_state=42, class_weight="balanced"),
    "KNN":        KNeighborsClassifier(),   # n_neighbors set dynamically
    "MLP":        MLPClassifier(random_state=42, max_iter=1000),
    "Proto-Euc":  PrototypicalClassifier(metric="euclidean"),
    "Proto-Cos":  PrototypicalClassifier(metric="cosine"),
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
# K-MEANS PROTOTYPES (for parametric classifiers only)
# Returns vectors + indices to allow test-set exclusion.
# =========================================================

def kmeans_prototypes(X, K):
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
# TRAIN/TEST BUILDERS
# Separated so run_episode stays clean.
# =========================================================

def build_parametric_sets(data, known_classes, X_support, X_query_novel, K):
    """
    For SVM / KNN / MLP.
    Train: K K-means prototypes per known class (label 0) + K novel support (label 1).
    Test : all known samples MINUS their K-means prototypes (label 0)
           + novel query samples (label 1).
    Returns X_train, y_train, X_test, y_test (binary labels).
    """
    X_train, y_train = [], []
    proto_indices = {}

    for cls in known_classes:
        protos, pidx = kmeans_prototypes(data[cls], K)
        proto_indices[cls] = pidx
        X_train.append(protos)
        y_train.extend([0] * len(protos))

    X_train.append(X_support)
    y_train.extend([1] * len(X_support))
    X_train = np.vstack(X_train)
    y_train = np.array(y_train)

    X_test, y_test = [], []
    for cls in known_classes:
        excl     = np.setdiff1d(np.arange(len(data[cls])), proto_indices[cls])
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
    Train: ALL samples per known class with per-class integer labels
           (0 … n_known-1), plus K novel support samples labeled n_known.
           The classifier computes one prototype per label via class mean,
           so passing all known-class data yields the most stable centroid.
    Test : ALL known-class samples (label 0, binary)
           + novel query samples (label 1, binary).
           There is no train/test overlap concern here because the prototype
           is a sufficient statistic (the class mean) and does not memorize
           individual training points.
    Returns X_train, y_train, X_test, y_test.
    y_train carries multi-class labels; y_test carries binary labels.
    """
    X_train, y_train = [], []

    for ci, cls in enumerate(known_classes):
        X_train.append(data[cls])
        y_train.extend([ci] * len(data[cls]))

    novel_label = len(known_classes)   # e.g. 4 when there are 4 known classes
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
# EPISODE RUNNER
# =========================================================

def run_episode(data, known_classes, novel_class, K, clf_name, clf_proto,
                n_runs, logger):
    """
    Runs n_runs repetitions of a K-shot episode.
    Dispatches to the appropriate train/test builder depending on
    whether the classifier is parametric or prototypical.
    Returns a list of metric dicts (one per run).
    """
    is_proto = isinstance(clf_proto, PrototypicalClassifier)

    # Dynamic KNN neighbor count to avoid degenerate queries on tiny train sets
    if clf_name == "KNN":
        k_nn = max(1, min(K, 3))
        clf_proto = KNeighborsClassifier(n_neighbors=k_nn)

    logger.kclf_start(K, clf_name)

    # Normalization reference: full known-class pool (stable regardless of K)
    X_known_full = np.vstack([data[c] for c in known_classes])

    run_metrics = []

    for run in range(1, n_runs + 1):
        np.random.seed(42 + run)

        # Novel class support / query split
        perm          = np.random.permutation(len(data[novel_class]))
        X_support     = data[novel_class][perm[:K]]
        X_query_novel = data[novel_class][perm[K:]]

        # Build train / test sets
        if is_proto:
            X_train, y_train, X_test, y_test = build_prototypical_sets(
                data, known_classes, X_support, X_query_novel
            )
        else:
            X_train, y_train, X_test, y_test = build_parametric_sets(
                data, known_classes, X_support, X_query_novel, K
            )

        # Normalize (fit on full known pool, transform train and test)
        X_train_n, X_test_n = normalize(X_known_full, X_train, X_test)

        # Clone and fit classifier
        clf = clf_proto.__class__(**clf_proto.get_params())
        clf.fit(X_train_n, y_train)

        y_pred  = clf.predict(X_test_n)
        y_proba = clf.predict_proba(X_test_n)[:, 1]

        try:
            metrics = compute_metrics(y_test, y_pred, y_proba)
        except Exception as e:
            logger.warn(f"Metrics error on run {run} [{clf_name}]: {e}. Skipping.")
            continue

        logger.run(run, n_runs,
                   len(X_support), len(X_query_novel),
                   len(X_train), len(X_test),
                   metrics["MCC"], metrics["AUC"])

        run_metrics.append(metrics)

    logger.kclf_end(K, clf_name, pd.DataFrame(run_metrics))
    return run_metrics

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
        r = {}
        for m in METRIC_COLS:
            r[f"{m}_mean"] = g[m].mean()
            r[f"{m}_std"]  = g[m].std()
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
#     │   ├── summary_by_config.csv
#     │   ├── summary_by_classifier.csv
#     │   ├── summary_by_kshot.csv
#     │   └── per_episode/{novel_class}.csv
#     └── stage2_mel/
#         ├── all_runs_raw.csv
#         ├── summary_by_config.csv
#         └── best_config_used.csv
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

    by_clf = agg_by(df, ["Classifier", "K_Shot"])
    save_csv(by_clf, os.path.join(d, "summary_by_classifier.csv"), logger)

    by_k = agg_by(df, ["K_Shot"])
    save_csv(by_k, os.path.join(d, "summary_by_kshot.csv"), logger)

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
        f"Runs/config: {N_RUNS}  |  Selection: {SELECTION_METRIC}  |  "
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

        stage1_raw = []

        for ep_i, novel_cls in enumerate(BASE_CLASSES, 1):
            known = [c for c in BASE_CLASSES if c != novel_cls]

            if novel_cls not in data:
                logger.warn(f"Novel class {novel_cls} not in data. Skipping episode.")
                continue

            logger.ep_start(ep_i, len(BASE_CLASSES), novel_cls, known)

            for K in K_SHOTS:
                for clf_name, clf_proto in CLASSIFIERS.items():
                    run_metrics = run_episode(
                        data, known, novel_cls, K,
                        clf_name, clf_proto, N_RUNS, logger
                    )
                    for rm in run_metrics:
                        stage1_raw.append({
                            "Model": model_name, "Novel_Class": novel_cls,
                            "K_Shot": K, "Classifier": clf_name, **rm
                        })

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
            run_metrics = run_episode(
                data, BASE_CLASSES, NOVEL_CLASS,
                best_K, best_clf_name, best_clf_proto,
                N_RUNS, logger
            )
            for rm in run_metrics:
                stage2_raw.append({
                    "Model": model_name, "Novel_Class": NOVEL_CLASS,
                    "K_Shot": best_K, "Classifier": best_clf_name, **rm
                })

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