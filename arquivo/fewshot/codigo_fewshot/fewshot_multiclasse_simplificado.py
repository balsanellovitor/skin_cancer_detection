"""
Few-Shot Open-Set Recognition — Backbone Comparison
====================================================
Protocol (E. Flores, 2026)

Objetivo
--------
Comparar 16 backbones pré-treinados na tarefa de detectar melanoma (MEL)
como classe desconhecida (novel) com pouquíssimos exemplos de suporte.

Pergunta de pesquisa
--------------------
"Qual representação visual pré-treinada é mais útil para detecção
few-shot de melanoma como classe desconhecida?"

Simplificações metodológicas justificadas
-----------------------------------------
1. Classificador fixo: Thresh-Cos-95
       Escolha justificada: não requer otimização paramétrica,
       opera diretamente no espaço de features via distância cosseno,
       e o percentil 95 é conservador o suficiente para não colapsar
       as classes known com datasets desbalanceados.
       Elimina o risco de seleção de hiperparâmetros overfittada ao
       LOCO-CV com classes majoritárias.

2. K fixo = 5
       Máximo razoável com 19 amostras de MEL, deixando ~9 para query
       e 5 para validação do tau em cada run.

3. N_RUNS = 30
       Aumentado de 10 para 30 para estabilizar a estimativa com
       poucos dados. Com 19 amostras e permutações aleatórias,
       10 runs produz estimativas de Novel_Recall com desvio padrão
       muito alto.

4. Stage 1 (LOCO-CV) mantido como validação de backbone
       Não é mais usado para selecionar hiperparâmetros (não há o que
       selecionar). É usado para reportar a qualidade do backbone
       na detecção de novidade nas classes known — evidência de que
       o método generaliza além de MEL.

5. Stage 2 = avaliação principal com MEL
       Target recall clínico de 0.80 aplicado apenas aqui.
       Tau calibrado em held-out verdadeiro (K_VAL amostras disjuntas
       do suporte).

Saídas principais
-----------------
- consolidated_backbone_ranking.csv : ranking dos 16 backbones por
  Novel_Recall no Stage 2, com MCC e AUC.
- consolidated_stage1_loco.csv      : desempenho LOCO-CV por backbone.
- consolidated_stage2_mel.csv       : avaliação final MEL por backbone.
- plots/                            : ROC e CM por backbone e episódio.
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

from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import label_binarize
from sklearn.decomposition import PCA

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

N_COMPONENTS = 32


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
        self._w(f"{C.BG_BLUE}{C.BOLD}{C.WHITE}  {'FEW-SHOT OPEN-SET — BACKBONE COMPARISON v2':^80}  {C.RESET}")
        self._w(f"{C.CYAN}  {desc}{C.RESET}")
        self._w(f"{C.GRAY}  Started: {now}{C.RESET}")
        self._w(self._hr("═", C.CYAN))

    def exp_end(self, n_models, n_rows):
        self._w(self._hr("═", C.GREEN))
        self._w(f"{C.BG_GREEN}{C.BOLD}{C.WHITE}  {'COMPLETE':^80}  {C.RESET}")
        self._w(f"{C.GREEN}  Backbones: {n_models}   Rows: {n_rows}   Wall: {self._elapsed()}{C.RESET}")
        self._w(self._hr("═", C.GREEN))
        self._f.close()

    def model_start(self, name, i, total):
        self._mt0 = time.perf_counter()
        self._w(self._hr())
        self._w(f"{C.BOLD}{C.MAGENTA}  BACKBONE [{i}/{total}]  {name.upper():<60}{C.RESET}"
                f"{C.GRAY}  {self._ts()}{C.RESET}")
        self._w(self._hr())

    def model_end(self, name, n_rows):
        t = time.perf_counter() - self._mt0
        self._w(f"{C.MAGENTA}  Done: {name.upper()}  rows={n_rows}  time={t:.1f}s{C.RESET}")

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

    def ep_end(self, novel, mu_nov, mu_mcc):
        t  = time.perf_counter() - self._et0
        nc = C.GREEN if mu_nov >= 0.5 else (C.YELLOW if mu_nov >= 0.2 else C.RED)
        mc = C.GREEN if mu_mcc >= 0.5 else (C.YELLOW if mu_mcc >= 0.2 else C.RED)
        self._w(f"  {C.GRAY}Episode [{novel}]  "
                f"NovRec={nc}{mu_nov:.4f}{C.RESET}  "
                f"MCC={mc}{mu_mcc:+.4f}{C.RESET}  "
                f"({t:.1f}s){C.RESET}")

    def run(self, r, nr, sup, val, qry, mcc, nov_rec, tau, collapsed):
        mc  = C.GREEN if mcc >= 0.5 else (C.YELLOW if mcc >= 0.2 else C.RED)
        nc  = C.GREEN if nov_rec >= 0.5 else (C.YELLOW if nov_rec >= 0.2 else C.RED)
        tc  = C.YELLOW if tau < 0.3 else (C.GREEN if tau >= 0.5 else C.WHITE)
        col = f"  {C.RED}{C.BOLD}[COLLAPSE]{C.RESET}" if collapsed else ""
        self._w(f"    run {C.WHITE}{r}/{nr:<4}{C.RESET}"
                f"  sup={C.GRAY}{sup}{C.RESET} val={C.GRAY}{val}{C.RESET}"
                f" qry={C.GRAY}{qry}{C.RESET}  |"
                f"  MCC={mc}{mcc:+.4f}{C.RESET}"
                f"  NovRec={nc}{nov_rec:.4f}{C.RESET}"
                f"  τ={tc}{tau:.3f}{C.RESET}{col}")

    def backbone_summary(self, df_rank):
        self._w("")
        self._w(f"  {C.BOLD}{C.CYAN}BACKBONE RANKING — Stage 2 / MEL  (sorted by Novel_Recall){C.RESET}")
        self._w(f"  {C.GRAY}{'-'*78}{C.RESET}")
        hdr = (f"  {'#':>2}  {'Backbone':<18}  "
               f"{'NovRec':>8}  {'±':>6}  {'MCC':>8}  {'±':>6}  "
               f"{'mAUC':>8}  {'Collapse':>8}")
        self._w(f"{C.GRAY}{hdr}{C.RESET}")
        self._w(f"  {C.GRAY}{'.'*78}{C.RESET}")
        for rank, (_, r) in enumerate(df_rank.iterrows(), 1):
            nc  = C.GREEN if r["Novel_Recall_mean"] >= 0.5 \
                  else (C.YELLOW if r["Novel_Recall_mean"] >= 0.2 else C.RED)
            mc  = C.GREEN if r["MCC_mean"] >= 0.5 \
                  else (C.YELLOW if r["MCC_mean"] >= 0.2 else C.RED)
            col = r.get("Collapse_Rate", 0.0)
            cc  = C.RED if col >= 0.5 else (C.YELLOW if col > 0.0 else C.GREEN)
            self._w(f"  {rank:>2}.  {r['Model']:<18}  "
                    f"{nc}{r['Novel_Recall_mean']:>8.4f}{C.RESET}  "
                    f"{C.GRAY}{r['Novel_Recall_std']:>6.4f}{C.RESET}  "
                    f"{mc}{r['MCC_mean']:>8.4f}{C.RESET}  "
                    f"{C.GRAY}{r['MCC_std']:>6.4f}{C.RESET}  "
                    f"{r['Macro_AUC_mean']:>8.4f}  "
                    f"{cc}{col:>8.2f}{C.RESET}")
        self._w(f"  {C.GRAY}{'-'*78}{C.RESET}")

    def plot_saved(self, path):
        self._w(f"  {C.BLUE}[PLOT]{C.RESET} {C.DIM}{path}{C.RESET}")

    def save(self, path):
        self._w(f"  {C.GREEN}[SAVE]{C.RESET} {C.DIM}{path}{C.RESET}")

    def warn(self, msg): self._w(f"  {C.YELLOW}[WARN]{C.RESET} {msg}")
    def info(self, msg): self._w(f"  {C.GRAY}[INFO]{C.RESET} {msg}")


# =========================================================
# THRESHOLD PROTOTYPICAL CLASSIFIER
# =========================================================

class ThresholdPrototypicalClassifier:
    """
    Único classificador usado neste experimento: Thresh-Cos-95.

    Protótipos das known classes apenas.
    Se dist(query, nearest_known) > τ_interno → candidato a novel.
    τ_interno é o percentil 95 das distâncias das known ao seu protótipo
    mais próximo — serve como prior geométrico.
    τ_externo (tau) é calibrado separadamente via find_optimal_tau()
    e sobrescreve a decisão via apply_tau().

    predict_proba() → (N, N+1): colunas [known_0..N-1, novel]
    """

    def __init__(self, metric="cosine", percentile=95.0):
        self.metric     = metric
        self.percentile = percentile

    def get_params(self, deep=True):
        return {"metric": self.metric, "percentile": self.percentile}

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
        self.classes_     = np.unique(y)
        self.novel_label_ = int(self.classes_.max())
        self.prototypes_  = {int(c): X[y == c].mean(axis=0)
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
SAVE_ROOT           = "results_backbone_comparison_v2"

MODELS = [
    "biomedclip", "cait", "clip_vitb32", "convnext_base", "deit",
    "densenet121", "dermfoundation", "dino", "efficientnet_b0",
    "efficientnet_b4", "panderm", "resnet50", "resnet101",
    "swin", "tnt", "vit"
]

ALL_CLASSES  = ["BCC", "CCE", "ACK", "SEK", "MEL", "NEV"]
NOVEL_CLASS  = "MEL"
BASE_CLASSES = [c for c in ALL_CLASSES if c != NOVEL_CLASS]

# Configuração fixa — sem seleção de hiperparâmetros
K            = 5       # suporte novel fixo
K_VAL        = 5       # validação tau (disjunto do suporte)
N_RUNS       = 30      # aumentado para estabilidade com n pequeno
PROTO_METHOD = "kmedoids"
CLF_NAME     = "Thresh-Cos-95"
CLF          = ThresholdPrototypicalClassifier(metric="cosine", percentile=95.0)

# Ambos os stages usam Youden puro (target_recall=0.0).
# A restrição de recall clínico era instável com K_VAL=5 amostras de MEL
# — colapsava o classificador para novel=tudo.
# O colapso é agora quantificado via COLLAPSE_THRESHOLD como métrica separada.
TARGET_RECALL     = 0.0    # Youden puro em ambos os stages
COLLAPSE_THRESHOLD = 0.90  # run colapsa se >90% das amostras preditas como novel

METRIC_COLS = [
    "Accuracy", "Balanced_Accuracy",
    "Macro_Precision", "Macro_Recall", "Macro_F1",
    "MCC", "Macro_AUC", "Novel_Recall", "Tau_Used", "Collapsed",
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
    max_components = min(n_components,
                         X_known_full.shape[0] - 1,
                         X_known_full.shape[1])
    mean    = X_known_full.mean(axis=0)
    X_kf_c  = X_known_full - mean
    X_tr_c  = X_train      - mean
    X_te_c  = X_test       - mean
    pca = PCA(n_components=max_components, whiten=False,
              svd_solver="randomized", random_state=42)
    pca.fit(X_kf_c)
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

# =========================================================
# NOVEL SPLIT
# =========================================================

def split_novel(X_novel, K_support, K_val):
    """
    Divide novel em três partições disjuntas:
        X_support : K_support → protótipo
        X_val     : K_val     → calibração tau
        X_query   : restante  → avaliação
    """
    n     = len(X_novel)
    k_val = K_val
    while k_val > 0 and (K_support + k_val) >= n:
        k_val -= 1

    perm      = np.random.permutation(n)
    X_support = X_novel[perm[:K_support]]
    X_val     = X_novel[perm[K_support:K_support + k_val]] if k_val > 0 \
                else X_novel[perm[:K_support]]
    X_query   = X_novel[perm[K_support + k_val:]]
    return X_support, X_val, X_query

# =========================================================
# METRICS
# =========================================================

def compute_metrics(y_true, y_pred, y_proba, n_classes):
    labels      = list(range(n_classes))
    novel_label = n_classes - 1

    per_class_rec = recall_score(y_true, y_pred, labels=labels,
                                 average=None, zero_division=0)
    novel_rec = float(per_class_rec[novel_label]) \
                if len(per_class_rec) > novel_label else 0.0

    try:
        auc = roc_auc_score(y_true, y_proba,
                            multi_class="ovr", average="macro", labels=labels)
    except Exception:
        auc = float("nan")

    novel_pred_rate = (y_pred == novel_label).mean()
    collapsed       = int(novel_pred_rate > COLLAPSE_THRESHOLD)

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
        "Collapsed":         collapsed,
    }

# =========================================================
# TAU CALIBRATION
# =========================================================

def find_optimal_tau(clf, X_val, y_val, novel_label, target_recall=0.0):
    """
    target_recall=0.0  → critério de Youden puro (Stage 1)
    target_recall=0.80 → recall mínimo clínico (Stage 2 / MEL)
    """
    y_proba  = clf.predict_proba(X_val)
    p_novel  = y_proba[:, novel_label]
    y_binary = (y_val == novel_label).astype(int)

    if y_binary.sum() == 0 or y_binary.sum() == len(y_binary):
        return 0.5

    fpr, tpr, thresholds = roc_curve(y_binary, p_novel)

    if target_recall > 0.0:
        viable = thresholds[tpr >= target_recall]
        if len(viable) > 0:
            return float(viable[-1])

    return float(thresholds[np.argmax(tpr - fpr)])


def apply_tau(y_proba, novel_label, tau):
    y_pred = np.argmax(y_proba, axis=1)
    y_pred[y_proba[:, novel_label] > tau] = novel_label
    return y_pred

# =========================================================
# TRAIN / TEST BUILDERS
# =========================================================

def build_sets(data, known_classes, X_support, X_query_novel):
    """
    Treino: todos os samples known (label 0..N-1) + X_support novel (label N).
    Teste : todos os samples known (label 0..N-1) + X_query_novel (label N).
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

def plot_roc(plot_tuples, class_names, novel_class, stage, save_dir, logger):
    n_classes   = len(class_names)
    novel_label = n_classes - 1
    FPR_GRID    = np.linspace(0, 1, 200)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=0.6)

    tprs = {c: [] for c in range(n_classes)}
    aucs = {c: [] for c in range(n_classes)}

    for y_true, _, y_proba in plot_tuples:
        y_bin = label_binarize(y_true, classes=list(range(n_classes)))
        for c in range(n_classes):
            if y_bin[:, c].sum() == 0: continue
            try:
                fpr, tpr, _ = roc_curve(y_bin[:, c], y_proba[:, c])
                tprs[c].append(np.interp(FPR_GRID, fpr, tpr))
                aucs[c].append(roc_auc_score(y_bin[:, c], y_proba[:, c]))
            except Exception:
                pass

    colors = plt.cm.tab10(np.linspace(0, 1, n_classes))
    for c in range(n_classes):
        if not tprs[c]: continue
        mean_tpr = np.mean(tprs[c], axis=0)
        mu_auc   = np.mean(aucs[c])
        lw       = 2.5 if c == novel_label else 1.2
        label    = f"{class_names[c]}{'★' if c == novel_label else ''}  AUC={mu_auc:.3f}"
        ax.plot(FPR_GRID, mean_tpr, lw=lw, color=colors[c], label=label)

    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title(f"ROC — {stage}  Novel: {novel_class}  {CLF_NAME}")
    ax.legend(fontsize=7, framealpha=0.85)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fname = os.path.join(save_dir, f"roc_{stage}_{novel_class}.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.plot_saved(fname)


def plot_cm(plot_tuples, class_names, novel_class, stage, save_dir, logger):
    n_classes = len(class_names)
    run_cms   = []
    for y_true, y_pred, _ in plot_tuples:
        cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
        run_cms.append(cm)

    agg  = np.sum(run_cms, axis=0).astype(float)
    norm = agg / (agg.sum(axis=1, keepdims=True) + 1e-8)

    fig, ax = plt.subplots(figsize=(max(4, n_classes * 1.1),
                                    max(3.5, n_classes * 1.0)))
    im = ax.imshow(norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.04)
    ax.set_xticks(range(n_classes))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n_classes))
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted", fontsize=9)
    ax.set_ylabel("True",      fontsize=9)
    ax.set_title(f"CM — {stage}  Novel: {novel_class}\n{CLF_NAME}  K={K}", fontsize=9)

    for i in range(n_classes):
        for j in range(n_classes):
            prop  = norm[i, j]
            color = "white" if prop > 0.55 else "black"
            ax.text(j, i, f"{prop:.2f}\n({int(agg[i,j])})",
                    ha="center", va="center",
                    fontsize=7 if n_classes > 4 else 9,
                    color=color, fontweight="bold")

    fig.tight_layout()
    fname = os.path.join(save_dir, f"cm_{stage}_{novel_class}.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.plot_saved(fname)


def plot_backbone_ranking(df_rank, save_dir, logger):
    """Gráfico de barras horizontais — backbone ranking por Novel_Recall."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 6))

    # Painel 1 e 2: Novel_Recall e MCC com barras de erro
    for ax, metric, label in zip(
        axes[:2],
        ["Novel_Recall_mean", "MCC_mean"],
        ["Novel Recall (MEL)", "MCC"]
    ):
        colors = ["#2ecc71" if v >= 0.5 else
                  "#f39c12" if v >= 0.2 else
                  "#e74c3c"
                  for v in df_rank[metric]]
        std_col = metric.replace("_mean", "_std")
        bars = ax.barh(df_rank["Model"], df_rank[metric],
                       xerr=df_rank[std_col] if std_col in df_rank else None,
                       color=colors, edgecolor="white", height=0.6,
                       error_kw=dict(ecolor="gray", capsize=3, lw=1))
        ax.set_xlabel(label, fontsize=11)
        ax.set_title(f"Backbone Ranking — {label}", fontsize=11)
        ax.axvline(0, color="gray", lw=0.8, ls="--")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.3)
        for bar, val in zip(bars, df_rank[metric]):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                    f"{val:.3f}", va="center", fontsize=8)

    # Painel 3: Collapse_Rate (0.0–1.0)
    ax3 = axes[2]
    col_vals = df_rank.get("Collapse_Rate", pd.Series([0.0]*len(df_rank)))
    colors3  = ["#e74c3c" if v >= 0.5 else
                "#f39c12" if v > 0.0 else
                "#2ecc71"
                for v in col_vals]
    bars3 = ax3.barh(df_rank["Model"], col_vals,
                     color=colors3, edgecolor="white", height=0.6)
    ax3.set_xlabel("Collapse Rate (frac. of runs)", fontsize=11)
    ax3.set_title("Collapse Rate (>90% predito como novel)", fontsize=11)
    ax3.set_xlim([0, 1])
    ax3.axvline(0.5, color="gray", lw=0.8, ls="--")
    ax3.invert_yaxis()
    ax3.grid(axis="x", alpha=0.3)
    for bar, val in zip(bars3, col_vals):
        ax3.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                 f"{val:.2f}", va="center", fontsize=8)

    fig.suptitle(f"Few-Shot Open-Set — {NOVEL_CLASS} as Novel  K={K}  N={N_RUNS} runs",
                 fontsize=12)
    fig.tight_layout()
    fname = os.path.join(save_dir, "backbone_ranking.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.plot_saved(fname)

# =========================================================
# EPISODE RUNNER
# =========================================================

def run_episode(data, known_classes, novel_class,
                target_recall, logger):
    """
    Roda N_RUNS com o classificador fixo (Thresh-Cos-95) e K fixo.
    Sem GNN — features brutas normalizadas via PCA (normalize_whitened).

    target_recall : 0.0 para Stage 1 (Youden), TARGET_RECALL para Stage 2
    """
    n_classes    = len(known_classes) + 1
    novel_label  = len(known_classes)
    X_known_full = np.vstack([data[c] for c in known_classes])

    metrics_list = []
    plot_tuples  = []

    for run in range(1, N_RUNS + 1):
        np.random.seed(42 + run)

        X_support, X_val_novel, X_query = split_novel(
            data[novel_class], K, K_VAL
        )
        if len(X_query) == 0:
            logger.warn(f"No query samples run {run}. Skipping.")
            continue

        X_train, y_train, X_test, y_test = build_sets(
            data, known_classes, X_support, X_query
        )

        # PCA fittado em X_known_full (features brutas, sem GNN)
        X_train_n, X_test_n = normalize_whitened(
            X_known_full, X_train, X_test
        )

        clf = ThresholdPrototypicalClassifier(metric="cosine", percentile=95.0)
        clf.fit(X_train_n, y_train)

        y_proba = clf.predict_proba(X_test_n)

        # Calibrar tau em held-out verdadeiro
        _, X_val_novel_n = normalize_whitened(
            X_known_full, X_val_novel, X_val_novel
        )
        known_mask = y_train != novel_label
        X_val = np.vstack([X_train_n[known_mask], X_val_novel_n])
        y_val = np.concatenate([y_train[known_mask],
                                np.full(len(X_val_novel_n), novel_label)])
        tau = find_optimal_tau(clf, X_val, y_val, novel_label,
                               target_recall=target_recall)

        y_pred = apply_tau(y_proba, novel_label, tau)

        try:
            metrics = compute_metrics(y_test, y_pred, y_proba, n_classes)
            metrics["Tau_Used"] = tau
        except Exception as e:
            logger.warn(f"Metrics failed run {run}: {e}. Skipping.")
            continue

        logger.run(run, N_RUNS,
                   len(X_support), len(X_val_novel), len(X_query),
                   metrics["MCC"], metrics["Novel_Recall"], tau,
                   metrics["Collapsed"])

        metrics_list.append(metrics)
        plot_tuples.append((y_test, y_pred, y_proba))

    return metrics_list, plot_tuples

# =========================================================
# AGGREGATION & SAVING
# =========================================================

def agg_runs(metrics_list):
    df     = pd.DataFrame(metrics_list)
    result = {f"{m}_mean": df[m].mean() for m in METRIC_COLS}
    result.update({f"{m}_std": df[m].std() for m in METRIC_COLS})
    # Collapse_Rate: fração de runs que colapsaram (0.0–1.0)
    result["Collapse_Rate"] = float(df["Collapsed"].mean())
    result["n_runs"]        = len(df)
    return result

def save_csv(df, path, logger):
    df.to_csv(path, index=False, float_format="%.6f")
    logger.save(path)

# =========================================================
# MAIN
# =========================================================

def main():
    os.makedirs(SAVE_ROOT, exist_ok=True)
    logger = Logger(os.path.join(SAVE_ROOT, "experiment.log"))

    logger.exp_start(
        f"Backbones: {len(MODELS)}  |  Novel: {NOVEL_CLASS}  |  "
        f"Classifier: {CLF_NAME}  |  K={K}  |  K_VAL={K_VAL}  |  "
        f"Runs: {N_RUNS}  |  TargetRecall(S2): {TARGET_RECALL}"
    )

    rows_s1, rows_s2 = [], []

    for mi, model_name in enumerate(MODELS, 1):
        logger.model_start(model_name, mi, len(MODELS))

        feature_folder = os.path.join(FEATURE_BASE_FOLDER, model_name)
        model_dir      = os.path.join(SAVE_ROOT, model_name)
        plots_dir      = os.path.join(model_dir, "plots")
        os.makedirs(plots_dir, exist_ok=True)

        # Carregar features
        data = {}
        for cls in ALL_CLASSES:
            X = load_class(feature_folder, cls)
            if X is not None:
                data[cls] = X
            else:
                logger.warn(f"File not found: {cls} / {model_name}")

        if len(data) < 2:
            logger.warn(f"Insufficient data for {model_name}. Skipping.")
            continue

        logger.data_loaded({c: len(X) for c, X in data.items()})

        # =====================================================
        # STAGE 1 — LOCO-CV (validação do backbone, não seleção)
        # =====================================================
        logger.stage("STAGE 1 — LOCO-CV  (backbone validation on known classes)")

        ep_metrics_s1 = []

        for ep_i, novel_cls in enumerate(BASE_CLASSES, 1):
            known = [c for c in BASE_CLASSES if c != novel_cls]
            if novel_cls not in data:
                logger.warn(f"{novel_cls} missing. Skipping.")
                continue

            logger.ep_start(ep_i, len(BASE_CLASSES), novel_cls, known)

            metrics_list, plot_tuples = run_episode(
                data, known, novel_cls,
                target_recall=0.0,   # Youden — sem restrição de recall
                logger=logger
            )

            if metrics_list:
                agg = agg_runs(metrics_list)
                ep_metrics_s1.append(agg)
                rows_s1.append({
                    "Model": model_name, "Novel_Class": novel_cls, **agg
                })
                logger.ep_end(novel_cls,
                              agg["Novel_Recall_mean"], agg["MCC_mean"])

                # Plots por episódio
                class_names = known + [novel_cls]
                plot_roc(plot_tuples, class_names, novel_cls,
                         f"s1_{model_name}", plots_dir, logger)
                plot_cm(plot_tuples, class_names, novel_cls,
                        f"s1_{model_name}", plots_dir, logger)

        # Salvar Stage 1 deste backbone
        if ep_metrics_s1:
            df_s1 = pd.DataFrame([r for r in rows_s1
                                   if r["Model"] == model_name])
            save_csv(df_s1,
                     os.path.join(model_dir, "stage1_loco.csv"), logger)

        # =====================================================
        # STAGE 2 — Avaliação final em MEL
        # =====================================================
        if NOVEL_CLASS not in data:
            logger.warn(f"{NOVEL_CLASS} not loaded. Stage 2 skipped.")
            logger.model_end(model_name, len(rows_s1))
            continue

        logger.stage(f"STAGE 2 — Final evaluation: {NOVEL_CLASS} as novel")
        logger.ep_start(1, 1, NOVEL_CLASS, BASE_CLASSES)

        metrics_list, plot_tuples = run_episode(
            data, BASE_CLASSES, NOVEL_CLASS,
            target_recall=TARGET_RECALL,   # Youden puro (TARGET_RECALL=0.0)
            logger=logger
        )

        if metrics_list:
            agg = agg_runs(metrics_list)
            rows_s2.append({"Model": model_name, **agg})
            logger.ep_end(NOVEL_CLASS, agg["Novel_Recall_mean"], agg["MCC_mean"])

            df_s2 = pd.DataFrame([rows_s2[-1]])
            save_csv(df_s2,
                     os.path.join(model_dir, "stage2_mel.csv"), logger)

            class_names_s2 = BASE_CLASSES + [NOVEL_CLASS]
            plot_roc(plot_tuples, class_names_s2, NOVEL_CLASS,
                     f"s2_{model_name}", plots_dir, logger)
            plot_cm(plot_tuples, class_names_s2, NOVEL_CLASS,
                    f"s2_{model_name}", plots_dir, logger)

        logger.model_end(model_name, len(rows_s1) + len(rows_s2))

    # =====================================================
    # CONSOLIDAÇÃO FINAL
    # =====================================================
    if rows_s1:
        df = pd.DataFrame(rows_s1)
        save_csv(df, os.path.join(SAVE_ROOT, "consolidated_stage1_loco.csv"), logger)

    if rows_s2:
        df_s2_all = pd.DataFrame(rows_s2)

        # Ranking por Novel_Recall
        df_rank = df_s2_all.sort_values("Novel_Recall_mean",
                                         ascending=False).reset_index(drop=True)
        save_csv(df_rank,
                 os.path.join(SAVE_ROOT, "consolidated_backbone_ranking.csv"), logger)
        save_csv(df_s2_all,
                 os.path.join(SAVE_ROOT, "consolidated_stage2_mel.csv"), logger)

        logger.backbone_summary(df_rank)
        plot_backbone_ranking(df_rank, SAVE_ROOT, logger)

    logger.exp_end(len(MODELS), len(rows_s1) + len(rows_s2))


if __name__ == "__main__":
    main()
