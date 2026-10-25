"""
CLIP-Only Few-Shot Open-Set Recognition — Multiclass LOCO-CV
=============================================================
Protocol (E. Flores, 2026)

Pipeline exclusivamente em embeddings CLIP (ViT-B/32).
Sem backbones CNN. Sem classificadores sklearn paramétricos.
Apenas espaço semântico CLIP com protótipos visuais, textuais e híbridos.

Grupos de classificadores:
    CLIP-Visual      : protótipo = média dos embeddings visuais CLIP.
    CLIP-ZeroShot    : protótipo = text embedding (nenhuma amostra visual usada).
    CLIP-Hybrid-07   : blend α=0.7 visual + 0.3 texto (known); α=0.3 novel.
    CLIP-Hybrid-05   : blend α=0.5 visual + 0.5 texto (known); α=0.2 novel.
    CLIP-Hybrid-03   : blend α=0.3 visual + 0.7 texto (known); α=0.1 novel.

Stage 1 — LOCO-CV sobre BASE_CLASSES (seleção de configuração).
Stage 2 — Avaliação final sobre NOVEL_CLASS (MEL) com melhor config.

Bugs corrigidos em relação ao código original (doc4):
    1. hasattr(__init__) sempre True → instanciação errada de CLIPVisualPrototype.
    2. label_map global (ALL_CLASSES) → labels incorretos por episódio no LOCO-CV.
    3. metrics() sem Novel_Recall → métrica clínica principal ausente.
    4. main() sem LOCO-CV → Stage 2 direto, sem seleção de configuração.
    5. normalize() com referências distintas por split → data leakage implícito.

Pré-requisito:
    pip install git+https://github.com/openai/CLIP.git torch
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
from sklearn.preprocessing import label_binarize

warnings.filterwarnings("ignore")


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
        self._w(f"{C.BG_BLUE}{C.BOLD}{C.WHITE}  {'CLIP-ONLY OPEN-SET — MULTICLASS LOCO-CV':^80}  {C.RESET}")
        self._w(f"{C.CYAN}  {desc}{C.RESET}")
        self._w(f"{C.GRAY}  Started: {now}{C.RESET}")
        self._w(self._hr("═", C.CYAN))

    def exp_end(self, n_rows):
        self._w(self._hr("═", C.GREEN))
        self._w(f"{C.BG_GREEN}{C.BOLD}{C.WHITE}  {'COMPLETE':^80}  {C.RESET}")
        self._w(f"{C.GREEN}  Result rows: {n_rows}   Wall time: {self._elapsed()}{C.RESET}")
        self._w(self._hr("═", C.GREEN))
        self._f.close()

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
        self._w(f"    {C.BOLD}K={K:<2}{C.RESET}  clf={C.CYAN}{clf:<18}{C.RESET}  running {N_RUNS} runs...")

    def kclf_end(self, K, clf, df_runs):
        t      = time.perf_counter() - self._kt0
        mu_mcc = df_runs["MCC"].mean()
        mu_auc = df_runs["AUC"].mean()
        mu_f1  = df_runs["F1"].mean()
        mu_nov = df_runs["Novel_Recall"].mean()
        sd_mcc = df_runs["MCC"].std()
        sd_auc = df_runs["AUC"].std()
        mc = C.GREEN if mu_mcc >= 0.5 else (C.YELLOW if mu_mcc >= 0.2 else C.RED)
        ac = C.GREEN if mu_auc >= 0.75 else (C.YELLOW if mu_auc >= 0.6 else C.RED)
        nc = C.GREEN if mu_nov >= 0.5 else (C.YELLOW if mu_nov >= 0.2 else C.RED)
        self._w(f"    {C.GRAY}>{C.RESET} "
                f"MCC={mc}{mu_mcc:+.4f}±{sd_mcc:.4f}{C.RESET}  "
                f"AUC={ac}{mu_auc:.4f}±{sd_auc:.4f}{C.RESET}  "
                f"F1={C.WHITE}{mu_f1:.4f}{C.RESET}  "
                f"Nov.Rec={nc}{mu_nov:.4f}{C.RESET}  "
                f"{C.GRAY}({t:.1f}s){C.RESET}")

    def run(self, r, nr, sup, qry, trn, tst, mcc, nov_rec):
        mc = C.GREEN if mcc >= 0.5 else (C.YELLOW if mcc >= 0.2 else C.RED)
        nc = C.GREEN if nov_rec >= 0.5 else (C.YELLOW if nov_rec >= 0.2 else C.RED)
        self._w(f"      run {C.WHITE}{r}/{nr:<4}{C.RESET}"
                f"  sup={C.GRAY}{sup}{C.RESET} qry={C.GRAY}{qry}{C.RESET}"
                f"  trn={C.GRAY}{trn}{C.RESET} tst={C.GRAY}{tst}{C.RESET}  |"
                f"  MCC={mc}{mcc:+.4f}{C.RESET}"
                f"  NovRec={nc}{nov_rec:.4f}{C.RESET}")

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
        hdr = (f"  {'Clf':<18} {'Novel':<6} {'K':>2}  "
               f"{'MCC':>9}  {'AUC':>9}  {'F1':>9}  {'NovRec':>9}  {'BAcc':>9}")
        self._w(f"{C.GRAY}{hdr}{C.RESET}")
        self._w(f"  {C.GRAY}{'.'*78}{C.RESET}")
        for _, r in df.iterrows():
            mc = C.GREEN if r["MCC_mean"] >= 0.5 else (C.YELLOW if r["MCC_mean"] >= 0.2 else C.RED)
            nc = C.GREEN if r["Novel_Recall_mean"] >= 0.5 else (C.YELLOW if r["Novel_Recall_mean"] >= 0.2 else C.RED)
            self._w(f"  {r['Classifier']:<18} {r['Novel_Class']:<6} {int(r['K_Shot']):>2}  "
                    f"{mc}{r['MCC_mean']:>+9.4f}{C.RESET}  "
                    f"{r['AUC_mean']:>9.4f}  {r['F1_mean']:>9.4f}  "
                    f"{nc}{r['Novel_Recall_mean']:>9.4f}{C.RESET}  "
                    f"{r['BAcc_mean']:>9.4f}")
        self._w(f"  {C.GRAY}{'-'*78}{C.RESET}")

    def data_loaded(self, stats):
        total = sum(stats.values())
        self._w(f"{C.CYAN}  [DATA] {len(stats)} classes  {total} total samples{C.RESET}")
        mx = max(stats.values())
        for cls, n in stats.items():
            bar = "█" * int(n/mx*28) + "░" * (28 - int(n/mx*28))
            self._w(f"{C.GRAY}         {cls:<6} {C.GREEN}{bar}{C.RESET} {n:>5}")

    def plot_saved(self, path):
        self._w(f"  {C.BLUE}[PLOT]{C.RESET} {C.DIM}{path}{C.RESET}")

    def save(self, path):
        self._w(f"  {C.GREEN}[SAVE]{C.RESET} {C.DIM}{path}{C.RESET}")

    def info(self, msg): self._w(f"  {C.GRAY}[INFO]{C.RESET} {msg}")
    def warn(self, msg): self._w(f"  {C.YELLOW}[WARN]{C.RESET} {msg}")


# =========================================================
# CONFIG
# =========================================================

np.random.seed(42)

FEATURE_FOLDER   = "features/clip_vitb32"   # {cls}_features_clip_vitb32.npy
SAVE_ROOT        = "results_clip_only"
CLIP_MODEL_NAME  = "ViT-B/32"
SELECTION_METRIC = "MCC"

ALL_CLASSES  = ["BCC", "CCE", "ACK", "SEK", "MEL", "NEV"]
NOVEL_CLASS  = "MEL"
BASE_CLASSES = [c for c in ALL_CLASSES if c != NOVEL_CLASS]

K_SHOTS = [1]
N_RUNS  = 10

METRIC_COLS = ["Acc", "BAcc", "F1", "MCC", "AUC", "Novel_Recall"]


# =========================================================
# CLIP TEXT PROMPTS
# =========================================================

CLASS_PROMPTS = {
    "BCC": [
        "fluorescence image of basal cell carcinoma with distinctive red and orange fluorescent spots on dark background",
        "skin lesion under fluorescence showing red porphyrin emission spots within large dark absorbing area",
        "basal cell carcinoma fluorescence with bright cyan regions and scattered red fluorescent foci on green skin",
        "large irregular dark lesion with red orange fluorescent dots and mixed bright areas under green fluorescence imaging",
    ],
    "CCE": [
        "fluorescence image of cutaneous carcinoma with bright granular fluorescent center surrounded by dark peripheral ring",
        "skin lesion under green fluorescence showing bright cyan inner core with darker outer border",
        "asymmetric lesion with mixed bright and dark fluorescence pattern and granular bright central region",
        "cutaneous carcinoma fluorescence with heterogeneous texture and bright green fluorescent center on dark periphery",
    ],
    "ACK": [
        "fluorescence image of actinic keratosis as flat diffuse low contrast brownish patch on green skin",
        "ill-defined poorly demarcated brownish lesion with low fluorescence absorption on bright green background",
        "actinic keratosis under fluorescence showing subtle flat patch with visible skin texture and hairs through lesion",
        "low contrast flat skin lesion with diffuse borders barely distinguishable from surrounding green fluorescent skin",
    ],
    "NEV": [
        "fluorescence image of melanocytic nevus as small rounded dark brown lesion on bright green background",
        "benign nevus under green fluorescence showing uniform dark absorption with moderate contrast and scalloped border",
        "small dark oval lesion with slightly irregular edges and no internal bright spots under fluorescence imaging",
        "melanocytic nevus fluorescence with uniform dark brown appearance and moderate contrast against green skin",
    ],
    "SEK": [
        "fluorescence image of seborrheic keratosis as hyperfluorescent bright white green lesion brighter than surrounding skin",
        "seborrheic keratosis under green fluorescence showing bright granular crinkled texture with thin dark border ring",
        "hyperfluorescent circular lesion with rough grainy bright interior and well defined brown peripheral rim",
        "skin lesion with increased fluorescence intensity showing bright white green warty granular surface under fluorescence imaging",
    ],
    "MEL": [
        "fluorescence image of melanoma as large dark irregular lesion with mixed bright turquoise patches and chaotic texture",
        "melanoma under green fluorescence showing highly asymmetric dark mass with heterogeneous bright cyan fluorescent regions",
        "large irregular dark absorbing lesion with bright reflective areas and highly disorganized internal fluorescence pattern",
        "melanoma fluorescence with very irregular borders mixed dark and bright turquoise zones and satellite dark lesion nearby",
    ],
}

_TEXT_CACHE: dict = {}


def compute_text_embeddings(class_names: list) -> dict:
    """
    Retorna {class_name: np.array (D,)} L2-normalizado, float32.
    Ensemble de prompts: média dos embeddings normalizados, renormalizada.
    Cache em memória — modelo CLIP carregado uma única vez.
    """
    key = frozenset(class_names)
    if key in _TEXT_CACHE:
        return _TEXT_CACHE[key]

    try:
        import torch
        import clip as openai_clip
    except ImportError:
        raise ImportError(
            "Instale com: pip install git+https://github.com/openai/CLIP.git"
        )

    if not hasattr(compute_text_embeddings, "_clip_model"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _ = openai_clip.load(CLIP_MODEL_NAME, device=device)
        model.eval()
        compute_text_embeddings._clip_model    = model
        compute_text_embeddings._clip_lib      = openai_clip
        compute_text_embeddings._clip_device   = device

    model  = compute_text_embeddings._clip_model
    clip   = compute_text_embeddings._clip_lib
    device = compute_text_embeddings._clip_device

    result = {}
    with __import__("torch").no_grad():
        for cls in class_names:
            descs  = CLASS_PROMPTS.get(cls, [f"dermoscopy image of {cls}"])
            tokens = clip.tokenize(descs).to(device)
            embs   = model.encode_text(tokens)
            embs   = embs / embs.norm(dim=-1, keepdim=True)
            mean   = embs.mean(dim=0)
            mean   = mean / (mean.norm() + 1e-8)
            result[cls] = mean.cpu().numpy().astype(np.float32)

    _TEXT_CACHE[key] = result
    return result


# =========================================================
# CLIP CLASSIFIERS
# =========================================================
# Todos têm get_params() / set_params() para suportar clone em run_episode.
# Todos usam similaridade coseno internamente.

class CLIPVisualPrototype:
    """
    Protótipo = média dos embeddings visuais CLIP da classe.
    Nenhuma informação textual utilizada.
    """

    def get_params(self, deep=True): return {}

    def set_params(self, **p):
        for k, v in p.items(): setattr(self, k, v)
        return self

    def _sim(self, X, p):
        nX = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
        np_ = np.linalg.norm(p) + 1e-8
        return (X / nX) @ (p / np_)

    def fit(self, X, y):
        self._labels = sorted(np.unique(y).tolist())
        self._protos = {c: X[y == c].mean(axis=0) for c in self._labels}
        return self

    def predict(self, X):
        sims = np.stack([self._sim(X, self._protos[c]) for c in self._labels], axis=1)
        return np.array([self._labels[i] for i in np.argmax(sims, axis=1)])

    def predict_proba(self, X):
        sims = np.stack([self._sim(X, self._protos[c]) for c in self._labels], axis=1)
        exp  = np.exp(sims - sims.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)


class CLIPZeroShot:
    """
    Protótipo = text embedding CLIP (nenhuma amostra visual de treino usada).
    fit() ignora X — protótipos vêm exclusivamente de CLASS_PROMPTS.
    Fallback para centroide visual se classe não tiver texto.

    Parâmetros
    ----------
    text_emb     : dict {class_name: np.array (D,)}
    label_to_name: dict {int: str} — específico ao episódio.
    """

    def __init__(self, text_emb: dict, label_to_name: dict):
        self.text_emb      = text_emb
        self.label_to_name = label_to_name

    def get_params(self, deep=True):
        return {"text_emb": self.text_emb, "label_to_name": self.label_to_name}

    def set_params(self, **p):
        for k, v in p.items(): setattr(self, k, v)
        return self

    def _sim(self, X, p):
        nX = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
        np_ = np.linalg.norm(p) + 1e-8
        return (X / nX) @ (p / np_)

    def fit(self, X, y):
        self._labels = sorted(np.unique(y).tolist())
        self._protos = {}
        for c in self._labels:
            name = self.label_to_name.get(c)
            if name and name in self.text_emb:
                emb = self.text_emb[name]
                self._protos[c] = emb / (np.linalg.norm(emb) + 1e-8)
            else:
                vm = X[y == c].mean(axis=0)
                self._protos[c] = vm / (np.linalg.norm(vm) + 1e-8)
        return self

    def predict(self, X):
        sims = np.stack([self._sim(X, self._protos[c]) for c in self._labels], axis=1)
        return np.array([self._labels[i] for i in np.argmax(sims, axis=1)])

    def predict_proba(self, X):
        sims = np.stack([self._sim(X, self._protos[c]) for c in self._labels], axis=1)
        exp  = np.exp(sims - sims.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)


class CLIPHybridPrototype:
    """
    Protótipo = normalize(α · v_norm + (1-α) · t_norm).

    Ambos os componentes são L2-normalizados antes do blend.
    Para a novel class, alpha_novel < alpha ancora no texto quando K=1.

    Parâmetros
    ----------
    text_emb     : dict {class_name: np.array (D,)}
    label_to_name: dict {int: str} — específico ao episódio.
    alpha        : float — peso visual para classes known.
    alpha_novel  : float — peso visual para a novel class.
    """

    def __init__(self, text_emb: dict, label_to_name: dict,
                 alpha: float = 0.7, alpha_novel: float = 0.3):
        self.text_emb      = text_emb
        self.label_to_name = label_to_name
        self.alpha         = alpha
        self.alpha_novel   = alpha_novel

    def get_params(self, deep=True):
        return {
            "text_emb":      self.text_emb,
            "label_to_name": self.label_to_name,
            "alpha":         self.alpha,
            "alpha_novel":   self.alpha_novel,
        }

    def set_params(self, **p):
        for k, v in p.items(): setattr(self, k, v)
        return self

    def _sim(self, X, p):
        nX = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
        np_ = np.linalg.norm(p) + 1e-8
        return (X / nX) @ (p / np_)

    def _build(self, visual_mean: np.ndarray, label: int) -> np.ndarray:
        novel_lbl = max(self.label_to_name.keys())
        alpha     = self.alpha_novel if label == novel_lbl else self.alpha
        name      = self.label_to_name.get(label)

        v = visual_mean / (np.linalg.norm(visual_mean) + 1e-8)

        if name and name in self.text_emb:
            t = self.text_emb[name] / (np.linalg.norm(self.text_emb[name]) + 1e-8)
            p = alpha * v + (1.0 - alpha) * t
        else:
            p = v   # fallback visual puro

        return p / (np.linalg.norm(p) + 1e-8)

    def fit(self, X, y):
        self._labels = sorted(np.unique(y).tolist())
        self._protos = {
            c: self._build(X[y == c].mean(axis=0), c)
            for c in self._labels
        }
        return self

    def predict(self, X):
        sims = np.stack([self._sim(X, self._protos[c]) for c in self._labels], axis=1)
        return np.array([self._labels[i] for i in np.argmax(sims, axis=1)])

    def predict_proba(self, X):
        sims = np.stack([self._sim(X, self._protos[c]) for c in self._labels], axis=1)
        exp  = np.exp(sims - sims.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)


def build_episode_classifiers(known_classes: list, novel_class: str) -> dict:
    """
    Constrói o dicionário de classificadores para um episódio específico.

    label_to_name é reconstruído por episódio porque no LOCO-CV
    known_classes muda a cada iteração — os índices inteiros precisam
    refletir a ordem local do episódio, não a ordem global de ALL_CLASSES.

    Correção do Bug 2: label_map era construído sobre ALL_CLASSES (global),
    resultando em índices incorretos para os episódios LOCO-CV onde
    known_classes tem N-1 elementos em ordem diferente.
    """
    all_ep        = list(known_classes) + [novel_class]
    label_to_name = {i: c for i, c in enumerate(all_ep)}
    text_emb      = compute_text_embeddings(all_ep)

    return {
        "CLIP-Visual":    CLIPVisualPrototype(),
        "CLIP-ZeroShot":  CLIPZeroShot(text_emb, label_to_name),
        "CLIP-Hybrid-07": CLIPHybridPrototype(text_emb, label_to_name, alpha=0.7, alpha_novel=0.3),
        "CLIP-Hybrid-05": CLIPHybridPrototype(text_emb, label_to_name, alpha=0.5, alpha_novel=0.2),
        "CLIP-Hybrid-03": CLIPHybridPrototype(text_emb, label_to_name, alpha=0.3, alpha_novel=0.1),
    }


# =========================================================
# I/O
# =========================================================

def load_class(folder: str, cls: str) -> np.ndarray | None:
    """
    Tenta carregar features no formato do pipeline de extração:
        {folder}/{cls}_features_{basename(folder)}.npy
    Fallback para o formato simples do doc4:
        {folder}/{cls}_features.npy
    """
    tag  = os.path.basename(folder)
    path = os.path.join(folder, f"{cls}_features_{tag}.npy")
    if os.path.exists(path):
        return np.load(path)
    # fallback
    path_simple = os.path.join(folder, f"{cls}_features.npy")
    if os.path.exists(path_simple):
        return np.load(path_simple)
    return None


# =========================================================
# NORMALIZATION
# =========================================================

def normalize(X_known_full: np.ndarray,
              X_train: np.ndarray,
              X_test: np.ndarray):
    """
    Centra pelo mean de X_known_full (referência única para train e test),
    depois normaliza cada linha para norma unitária.

    Correção do Bug 5: o código original chamava normalize(X) separadamente
    em X_train e X_test, usando médias distintas — referências inconsistentes
    entre splits. Aqui, o mean é sempre computado sobre X_known_full.
    """
    mean     = X_known_full.mean(axis=0)
    X_tr     = X_train - mean
    X_te     = X_test  - mean
    X_tr_n   = X_tr / (np.linalg.norm(X_tr, axis=1, keepdims=True) + 1e-8)
    X_te_n   = X_te / (np.linalg.norm(X_te, axis=1, keepdims=True) + 1e-8)
    return X_tr_n, X_te_n


# =========================================================
# METRICS
# =========================================================

def compute_metrics(y_true, y_pred, y_proba, n_classes) -> dict:
    """
    Correção do Bug 3: adicionado Novel_Recall — recall da classe novel
    (label = n_classes - 1), que é a métrica clínica principal do protocolo.
    """
    labels      = list(range(n_classes))
    novel_label = n_classes - 1

    per_class_rec = recall_score(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    novel_rec = float(per_class_rec[novel_label]) if len(per_class_rec) > novel_label else 0.0

    try:
        auc = roc_auc_score(
            y_true, y_proba, multi_class="ovr", average="macro", labels=labels
        )
    except Exception:
        auc = float("nan")

    return {
        "Acc":          accuracy_score(y_true, y_pred),
        "BAcc":         balanced_accuracy_score(y_true, y_pred),
        "F1":           f1_score(y_true, y_pred, labels=labels,
                                 average="macro", zero_division=0),
        "MCC":          matthews_corrcoef(y_true, y_pred),
        "AUC":          auc,
        "Novel_Recall": novel_rec,
    }


# =========================================================
# SET BUILDERS
# =========================================================

def build_sets(data: dict, known_classes: list,
               X_support: np.ndarray, X_query_novel: np.ndarray):
    """
    Treino: todos os samples known (label 0..N-1) + K suporte novel (label N).
    Teste : todos os samples known (label 0..N-1) + query novel (label N).
    """
    X_train, y_train, X_test, y_test = [], [], [], []

    for ci, cls in enumerate(known_classes):
        X_train.append(data[cls]); y_train.extend([ci] * len(data[cls]))
        X_test.append(data[cls]);  y_test.extend([ci]  * len(data[cls]))

    novel_label = len(known_classes)
    X_train.append(X_support);    y_train.extend([novel_label] * len(X_support))
    X_test.append(X_query_novel); y_test.extend([novel_label]  * len(X_query_novel))

    return (np.vstack(X_train), np.array(y_train),
            np.vstack(X_test),  np.array(y_test))


# =========================================================
# EPISODE RUNNER
# =========================================================

def run_episode(data: dict, known_classes: list, novel_class: str,
                K: int, clf_name: str, clf_proto,
                n_runs: int, logger: Logger):
    """
    Executa n_runs repetições de um episódio K-shot.

    Correção do Bug 1: instanciação por clone via __class__(**get_params()).
    Todos os classificadores têm get_params() / set_params() compatíveis.
    CLIPVisualPrototype.get_params() retorna {} → clone correto sem argumentos.
    Classifiers com estado (text_emb, label_to_name) passam tudo via get_params().
    """
    logger.kclf_start(K, clf_name)

    n_classes    = len(known_classes) + 1
    X_known_full = np.vstack([data[c] for c in known_classes])

    metrics_list = []
    plot_tuples  = []

    for run in range(1, n_runs + 1):
        np.random.seed(42 + run)

        perm          = np.random.permutation(len(data[novel_class]))
        X_support     = data[novel_class][perm[:K]]
        X_query_novel = data[novel_class][perm[K:]]

        X_train, y_train, X_test, y_test = build_sets(
            data, known_classes, X_support, X_query_novel
        )

        X_train_n, X_test_n = normalize(X_known_full, X_train, X_test)

        # Clone por instanciação com mesmos parâmetros — Bug 1 corrigido.
        clf = clf_proto.__class__(**clf_proto.get_params())
        try:
            clf.fit(X_train_n, y_train)
        except Exception as e:
            logger.warn(f"fit() failed run {run} [{clf_name} K={K}]: {e}. Skipping.")
            continue

        y_pred  = clf.predict(X_test_n)
        y_proba = clf.predict_proba(X_test_n)

        try:
            m = compute_metrics(y_test, y_pred, y_proba, n_classes)
        except Exception as e:
            logger.warn(f"Metrics failed run {run} [{clf_name}]: {e}. Skipping.")
            continue

        logger.run(run, n_runs,
                   len(X_support), len(X_query_novel),
                   len(X_train),   len(X_test),
                   m["MCC"], m["Novel_Recall"])

        metrics_list.append(m)
        plot_tuples.append((y_test, y_pred, y_proba))

    if metrics_list:
        logger.kclf_end(K, clf_name, pd.DataFrame(metrics_list))

    return metrics_list, plot_tuples


# =========================================================
# PLOTS
# =========================================================

def plot_roc(plot_data, class_names, novel_class, K, save_dir, logger):
    n_classes   = len(class_names)
    novel_label = n_classes - 1
    FPR_GRID    = np.linspace(0, 1, 200)

    fig, axes = plt.subplots(1, len(plot_data), figsize=(5.5 * len(plot_data), 5))
    if len(plot_data) == 1:
        axes = [axes]

    for ax, (clf_name, runs) in zip(axes, plot_data.items()):
        ax.plot([0, 1], [0, 1], "k--", lw=0.6)
        tprs = {c: [] for c in range(n_classes)}
        aucs = {c: [] for c in range(n_classes)}

        for y_true, y_proba in runs:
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
        ax.set_xlabel("FPR", fontsize=10); ax.set_ylabel("TPR", fontsize=10)
        ax.set_title(clf_name, fontsize=10)
        ax.legend(fontsize=7, framealpha=0.85)
        ax.grid(True, alpha=0.2)

    fig.suptitle(f"ROC OvR — Novel: {novel_class}  K={K}  CLIP", fontsize=11)
    fig.tight_layout()
    fname = os.path.join(save_dir, f"roc_{novel_class}_K{K}.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.plot_saved(fname)


def plot_cm(run_cms, class_names, clf_name, novel_class, K, save_dir, logger):
    agg  = np.sum(run_cms, axis=0).astype(float)
    norm = agg / (agg.sum(axis=1, keepdims=True) + 1e-8)
    n    = len(class_names)

    fig, ax = plt.subplots(figsize=(max(4, n * 1.1), max(3.5, n * 1.0)))
    im = ax.imshow(norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.04)
    ax.set_xticks(range(n)); ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n)); ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted", fontsize=9); ax.set_ylabel("True", fontsize=9)
    ax.set_title(f"CM — {clf_name}\nNovel: {novel_class}  K={K}  CLIP", fontsize=9)

    for i in range(n):
        for j in range(n):
            prop  = norm[i, j]
            color = "white" if prop > 0.55 else "black"
            ax.text(j, i, f"{prop:.2f}\n({int(agg[i,j])})", ha="center", va="center",
                    fontsize=7 if n > 4 else 9, color=color, fontweight="bold")

    fig.tight_layout()
    fname = os.path.join(save_dir, f"cm_{novel_class}_K{K}_{clf_name}.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.plot_saved(fname)


def generate_plots(ep_plot_data, class_names, novel_class, save_dir, logger):
    os.makedirs(save_dir, exist_ok=True)
    for K, clf_dict in ep_plot_data.items():
        roc_in = {clf: [(yt, yp) for yt, _, yp in runs]
                  for clf, runs in clf_dict.items() if runs}
        if roc_in:
            plot_roc(roc_in, class_names, novel_class, K, save_dir, logger)
        n_classes = len(class_names)
        for clf_name, runs in clf_dict.items():
            cms = [confusion_matrix(yt, yp, labels=list(range(n_classes)))
                   for yt, yp, _ in runs]
            if cms:
                plot_cm(cms, class_names, clf_name, novel_class, K, save_dir, logger)


# =========================================================
# AGGREGATION / SAVING
# =========================================================

def agg_df(df_raw):
    def _agg(g):
        r = {f"{m}_mean": g[m].mean() for m in METRIC_COLS}
        r.update({f"{m}_std": g[m].std() for m in METRIC_COLS})
        r["n_runs"] = len(g)
        return pd.Series(r)
    return (df_raw
            .groupby(["Novel_Class", "K_Shot", "Classifier"], sort=False)
            .apply(_agg).reset_index())

def agg_by(df_raw, group_cols):
    def _agg(g):
        r = {f"{m}_mean": g[m].mean() for m in METRIC_COLS}
        r.update({f"{m}_std": g[m].std() for m in METRIC_COLS})
        return pd.Series(r)
    return df_raw.groupby(group_cols, sort=False).apply(_agg).reset_index()

def save_csv(df, path, logger):
    df.to_csv(path, index=False, float_format="%.6f")
    logger.save(path)

def save_stage1(save_dir, raw_rows, logger):
    ep_dir = os.path.join(save_dir, "per_episode")
    os.makedirs(ep_dir, exist_ok=True)
    df = pd.DataFrame(raw_rows)
    save_csv(df,         os.path.join(save_dir, "all_runs_raw.csv"),       logger)
    summary = agg_df(df)
    save_csv(summary,    os.path.join(save_dir, "summary_by_config.csv"),  logger)
    save_csv(agg_by(df, ["Classifier", "K_Shot"]),
             os.path.join(save_dir, "summary_by_classifier.csv"), logger)
    for novel, g in df.groupby("Novel_Class", sort=False):
        save_csv(g, os.path.join(ep_dir, f"{novel}.csv"), logger)
    return summary

def save_stage2(save_dir, raw_rows, best_cfg, logger):
    os.makedirs(save_dir, exist_ok=True)
    df = pd.DataFrame(raw_rows)
    save_csv(df,                   os.path.join(save_dir, "all_runs_raw.csv"),      logger)
    summary = agg_df(df)
    save_csv(summary,              os.path.join(save_dir, "summary_by_config.csv"), logger)
    save_csv(pd.DataFrame([best_cfg]), os.path.join(save_dir, "best_config_used.csv"), logger)
    return summary


# =========================================================
# CONFIG SELECTION
# =========================================================

def select_best_config(raw_rows: list) -> dict:
    df  = pd.DataFrame(raw_rows)
    agg = (df.groupby(["Classifier", "K_Shot"], sort=False)[SELECTION_METRIC]
             .mean().reset_index().rename(columns={SELECTION_METRIC: "score"}))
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
        f"Backbone: CLIP {CLIP_MODEL_NAME}  |  Base: {BASE_CLASSES}  |  "
        f"Held-out: {NOVEL_CLASS}  |  K={K_SHOTS}  |  Runs: {N_RUNS}"
    )

    # ── Carrega features ──────────────────────────────────
    data = {}
    for cls in ALL_CLASSES:
        X = load_class(FEATURE_FOLDER, cls)
        if X is not None:
            data[cls] = X
        else:
            logger.warn(f"Features não encontradas: {cls} em {FEATURE_FOLDER}")

    if len(data) < 2:
        logger.warn("Classes insuficientes. Encerrando.")
        return

    logger.data_loaded({c: len(X) for c, X in data.items()})

    # =======================================================
    # STAGE 1 — LOCO-CV (seleção de configuração)
    # =======================================================
    # Correção do Bug 4: o código original não implementava LOCO-CV —
    # chamava run_episode diretamente sobre BASE_CLASSES/MEL sem
    # nenhum loop de validação ou seleção de configuração.
    # =======================================================
    logger.stage("STAGE 1 — LOCO-CV (seleção de configuração)")

    s1_dir     = os.path.join(SAVE_ROOT, "stage1_loco")
    s1_raw     = []
    s1_plots   = os.path.join(s1_dir, "plots")

    for ep_i, novel_cls in enumerate(BASE_CLASSES, 1):
        known = [c for c in BASE_CLASSES if c != novel_cls]
        if novel_cls not in data:
            logger.warn(f"Classe novel {novel_cls} ausente. Pulando episódio.")
            continue

        class_names = known + [novel_cls]
        logger.ep_start(ep_i, len(BASE_CLASSES), novel_cls, known)

        # Classificadores construídos com label_to_name correto para o episódio.
        classifiers  = build_episode_classifiers(known, novel_cls)
        ep_plot_data = {K: {} for K in K_SHOTS}

        for K in K_SHOTS:
            for clf_name, clf_proto in classifiers.items():
                metrics_list, plot_tuples = run_episode(
                    data, known, novel_cls, K,
                    clf_name, clf_proto, N_RUNS, logger
                )
                ep_plot_data[K][clf_name] = plot_tuples
                for m in metrics_list:
                    s1_raw.append({
                        "Novel_Class": novel_cls,
                        "K_Shot":      K,
                        "Classifier":  clf_name,
                        **m,
                    })

        generate_plots(ep_plot_data, class_names, novel_cls, s1_plots, logger)
        logger.ep_end(novel_cls)

    if not s1_raw:
        logger.warn("Sem resultados Stage 1. Encerrando.")
        return

    summary_s1 = save_stage1(s1_dir, s1_raw, logger)
    logger.summary_table("STAGE 1 SUMMARY — LOCO-CV", summary_s1)

    # =======================================================
    # CONFIG SELECTION
    # =======================================================
    best_cfg      = select_best_config(s1_raw)
    logger.best_config(best_cfg)
    best_clf_name = best_cfg["Classifier"]
    best_K        = best_cfg["K_Shot"]

    # =======================================================
    # STAGE 2 — Avaliação final sobre MEL
    # =======================================================
    if NOVEL_CLASS not in data:
        logger.warn(f"{NOVEL_CLASS} não carregado. Stage 2 pulado.")
    else:
        logger.stage(
            f"STAGE 2 — Final evaluation on {NOVEL_CLASS} "
            f"| Best: {best_clf_name}  K={best_K}"
        )

        # Reconstrói classificador com known=BASE_CLASSES e novel=NOVEL_CLASS.
        # label_to_name do Stage 2 difere do LOCO-CV (N known, não N-1).
        clfs_s2      = build_episode_classifiers(BASE_CLASSES, NOVEL_CLASS)
        best_clf_s2  = clfs_s2[best_clf_name]

        class_names_s2 = BASE_CLASSES + [NOVEL_CLASS]
        logger.ep_start(1, 1, NOVEL_CLASS, BASE_CLASSES)

        s2_dir  = os.path.join(SAVE_ROOT, "stage2_mel")
        s2_raw  = []
        s2_plots = os.path.join(s2_dir, "plots")

        metrics_list, plot_tuples = run_episode(
            data, BASE_CLASSES, NOVEL_CLASS,
            best_K, best_clf_name, best_clf_s2,
            N_RUNS, logger
        )
        for m in metrics_list:
            s2_raw.append({
                "Novel_Class": NOVEL_CLASS,
                "K_Shot":      best_K,
                "Classifier":  best_clf_name,
                **m,
            })

        generate_plots(
            {best_K: {best_clf_name: plot_tuples}},
            class_names_s2, NOVEL_CLASS, s2_plots, logger
        )
        logger.ep_end(NOVEL_CLASS)

        summary_s2 = save_stage2(s2_dir, s2_raw, best_cfg, logger)
        logger.summary_table(f"STAGE 2 SUMMARY — {NOVEL_CLASS}", summary_s2)

    logger.exp_end(len(s1_raw))


if __name__ == "__main__":
    main()