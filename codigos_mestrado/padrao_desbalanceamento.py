"""
Comparação do baseline com técnicas padrão de desbalanceamento
==============================================================

Baseline (método do artigo): K-Means com G = tamanho da menor classe do treino
e seleção da amostra real mais próxima de cada centróide ("kmeans_closest_min").

Métodos comparados, todos sobre os MESMOS embeddings, partições e normalização
do código original (80/20 estratificado, 5-fold estratificado, seed 42,
Z-score + MinMax ajustados só no treino de cada fold):

  Reamostragem (SVM, KNN, MLP do scikit-learn, mesmas configurações do original)
    unbalanced            sem tratamento
    kmeans_closest_min    baseline do artigo
    random_under_min      subamostragem aleatória para G amostras por classe
                          (controle que isola o efeito do K-Means)
    smote                 SMOTE (imbalanced-learn)
    adasyn                ADASYN (imbalanced-learn)

  Ponderação de classes
    class_weight          SVC(class_weight="balanced")  [só SVM; KNN e o
                          MLPClassifier do scikit-learn não têm class_weight]

  Nível de perda (MLP em PyTorch, 1 camada oculta de 100 neurônios)
    torch_ce              entropia cruzada sem pesos (referência do MLP em PyTorch)
    torch_ce_classweight  entropia cruzada com pesos inversamente proporcionais
                          à frequência
    torch_class_balanced  Class-Balanced Loss (Cui et al., 2019), beta = 0.999
    torch_focal_g2        focal loss, gamma = 2
    torch_focal_g2_alpha  focal loss, gamma = 2, com alfa por classe

ATENÇÃO: o MLP em PyTorch NÃO é idêntico ao MLPClassifier do scikit-learn
(inicialização, regularização e critério de parada diferem). Por isso os métodos
de perda devem ser comparados com "torch_ce", e não com o MLP do scikit-learn.

Saídas (OUTPUT_ROOT)
  <experimento>/<modelo>/<classificador>__<metodo>/metrics.csv
  <experimento>/<modelo>/<classificador>__<metodo>/scores.npz  (escores por amostra)
  results_all.csv, summary_test_AUC.csv, summary_cv_AUC.csv, summary_cv_AUC_gain.csv

Uso
  python teste_desbalanceamento.py
  python teste_desbalanceamento.py --experiments 5,6,7 --models swin
  python teste_desbalanceamento.py --methods unbalanced,smote,adasyn --classifiers SVM
Dependências: numpy, pandas, scikit-learn, imbalanced-learn, torch
"""

import os
import time
import argparse
import warnings
import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, confusion_matrix, roc_auc_score,
)

try:
    from imblearn.over_sampling import SMOTE, ADASYN
    from imblearn.under_sampling import RandomUnderSampler
    HAS_IMBLEARN = True
except ImportError:
    HAS_IMBLEARN = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except Exception:  # ImportError ou instalação corrompida (OSError)
    HAS_TORCH = False

warnings.filterwarnings("ignore")


# =============================================================================
# Configurações (iguais às do código original)
# =============================================================================

FEATURE_BASE_FOLDER = "/home/vitorgabriel/Mestrado/skin_cancer_detection/codigos_mestrado/features/"
OUTPUT_ROOT         = "/home/vitorgabriel/Mestrado/skin_cancer_detection/experimentos_desbalanceamento/"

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

N_FOLDS      = 5
RANDOM_STATE = 42
TEST_SIZE    = 0.2

SK_CLASSIFIERS = ["SVM", "KNN", "MLP"]

METHODS = [
    {"name": "unbalanced",           "kind": "sk",    "sampler": None},
    {"name": "kmeans_closest_min",   "kind": "sk",    "sampler": "kmeans_closest"},
    {"name": "random_under_min",     "kind": "sk",    "sampler": "random_under"},
    {"name": "smote",                "kind": "sk",    "sampler": "smote"},
    {"name": "adasyn",               "kind": "sk",    "sampler": "adasyn"},
    {"name": "class_weight",         "kind": "sk",    "sampler": None, "class_weight": "balanced"},
    {"name": "torch_ce",             "kind": "torch", "loss": "ce"},
    {"name": "torch_ce_classweight", "kind": "torch", "loss": "ce_weighted"},
    {"name": "torch_class_balanced", "kind": "torch", "loss": "cb"},
    {"name": "torch_focal_g2",       "kind": "torch", "loss": "focal", "gamma": 2.0, "alpha": False},
    {"name": "torch_focal_g2_alpha", "kind": "torch", "loss": "focal", "gamma": 2.0, "alpha": True},
]

METRIC_NAMES = ["AUC", "Balanced_Accuracy", "Recall", "Specificity",
                "Precision", "F1_Score", "MCC", "Accuracy"]


# =============================================================================
# Dados e normalização (idênticos ao original)
# =============================================================================

def build_class_groups(c1, c0):
    g = {cls: 1 for cls in c1}
    g.update({cls: 0 for cls in c0})
    return g


def load_features(feature_folder, class_groups):
    X, y = [], []
    folder_name = os.path.basename(feature_folder)
    for class_name, label in class_groups.items():
        feat_path = os.path.join(feature_folder, f"{class_name}_features_{folder_name}.npy")
        lab_path = os.path.join(feature_folder, f"{class_name}_labels_{folder_name}.npy")
        if not (os.path.exists(feat_path) and os.path.exists(lab_path)):
            print(f"  [WARN] arquivos não encontrados para '{class_name}'. Pulando.")
            continue
        features = np.load(feat_path)
        X.extend(features)
        y.extend([label] * len(features))
    return np.array(X), np.array(y)


def fit_normalizer(X_train):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-8
    scaler = MinMaxScaler().fit((X_train - mean) / std)
    return mean, std, scaler


def apply_normalizer(X, mean, std, scaler):
    return scaler.transform((X - mean) / std)


# =============================================================================
# Reamostragem
# =============================================================================

def kmeans_closest_min(X, y, random_state=RANDOM_STATE):
    """Baseline do artigo: G = tamanho da menor classe; amostra real mais
    próxima de cada centróide (mesma lógica do código original)."""
    rng = np.random.default_rng(random_state)
    classes, counts = np.unique(y, return_counts=True)
    target = int(counts.min())
    X_out, y_out = [], []
    for cls, n in zip(classes, counts):
        X_c = X[y == cls]
        y_c = y[y == cls]
        if n <= target:
            X_out.append(X_c)
            y_out.append(y_c)
            continue
        km = KMeans(n_clusters=target, random_state=random_state, n_init=10)
        labels = km.fit_predict(X_c)
        selected = []
        for c in range(target):
            idx = np.where(labels == c)[0]
            if len(idx) == 0:
                continue
            d = np.linalg.norm(X_c[idx] - km.cluster_centers_[c], axis=1)
            selected.append(idx[np.argmin(d)])
        selected = np.array(selected)
        if len(selected) < target:
            remaining = np.setdiff1d(np.arange(n), selected)
            extra = rng.choice(remaining, min(target - len(selected), len(remaining)),
                               replace=False)
            selected = np.concatenate([selected, extra])
        X_out.append(X_c[selected])
        y_out.append(y_c[selected])
    return np.vstack(X_out), np.hstack(y_out)


def resample(sampler, X, y):
    """Retorna (X, y, fallback). fallback=True quando o método não pôde ser
    aplicado e os dados originais foram mantidos."""
    if sampler is None:
        return X, y, False
    if sampler == "kmeans_closest":
        Xr, yr = kmeans_closest_min(X, y)
        return Xr, yr, False
    if not HAS_IMBLEARN:
        raise RuntimeError("Instale imbalanced-learn: pip install imbalanced-learn")
    n_min = int(np.unique(y, return_counts=True)[1].min())
    try:
        if sampler == "random_under":
            Xr, yr = RandomUnderSampler(random_state=RANDOM_STATE).fit_resample(X, y)
        elif sampler == "smote":
            k = max(1, min(5, n_min - 1))
            Xr, yr = SMOTE(random_state=RANDOM_STATE, k_neighbors=k).fit_resample(X, y)
        elif sampler == "adasyn":
            k = max(1, min(5, n_min - 1))
            Xr, yr = ADASYN(random_state=RANDOM_STATE, n_neighbors=k).fit_resample(X, y)
        else:
            raise ValueError(f"sampler desconhecido: {sampler}")
        return Xr, yr, False
    except (RuntimeError, ValueError) as e:
        print(f"      [WARN] {sampler} falhou ({str(e)[:70]}); dados originais mantidos.")
        return X, y, True


# =============================================================================
# Modelos
# =============================================================================

def make_sk_classifier(name, class_weight=None):
    if name == "SVM":
        return SVC(probability=True, random_state=RANDOM_STATE, class_weight=class_weight)
    if name == "KNN":
        return KNeighborsClassifier()
    if name == "MLP":
        return MLPClassifier(random_state=RANDOM_STATE, max_iter=500)
    raise ValueError(name)


if HAS_TORCH:
    class TorchMLP:
        """MLP 1 camada oculta (100, ReLU), Adam, treino em mini-lotes.
        loss: ce | ce_weighted | cb | focal"""

        def __init__(self, loss="ce", gamma=2.0, alpha=False, cb_beta=0.999,
                     hidden=100, lr=1e-3, epochs=200, batch_size=200,
                     weight_decay=1e-4, seed=RANDOM_STATE):
            self.loss, self.gamma, self.alpha, self.cb_beta = loss, gamma, alpha, cb_beta
            self.hidden, self.lr, self.epochs = hidden, lr, epochs
            self.batch_size, self.weight_decay, self.seed = batch_size, weight_decay, seed

        def _class_weights(self, y):
            counts = np.maximum(np.bincount(y, minlength=2).astype(float), 1.0)
            if self.loss == "ce_weighted" or (self.loss == "focal" and self.alpha):
                w = counts.sum() / (2.0 * counts)
            elif self.loss == "cb":
                w = (1.0 - self.cb_beta) / (1.0 - np.power(self.cb_beta, counts))
                w = w / w.sum() * 2.0
            else:
                w = np.ones(2)
            return torch.tensor(w, dtype=torch.float32)

        def _loss(self, logits, yb, w):
            logpt = F.log_softmax(logits, dim=1).gather(1, yb[:, None]).squeeze(1)
            if self.loss == "focal":
                per = -((1.0 - logpt.exp()) ** self.gamma) * logpt
            else:
                per = -logpt
            wi = w[yb]
            return (per * wi).sum() / wi.sum()

        def fit(self, X, y):
            torch.manual_seed(self.seed)
            X_t = torch.tensor(X, dtype=torch.float32)
            y_t = torch.tensor(y, dtype=torch.long)
            self.net = nn.Sequential(nn.Linear(X.shape[1], self.hidden), nn.ReLU(),
                                     nn.Linear(self.hidden, 2))
            opt = torch.optim.Adam(self.net.parameters(), lr=self.lr,
                                   weight_decay=self.weight_decay)
            w = self._class_weights(y.astype(int))
            g = torch.Generator().manual_seed(self.seed)
            n = len(y)
            bs = min(self.batch_size, n)
            self.net.train()
            for _ in range(self.epochs):
                perm = torch.randperm(n, generator=g)
                for i in range(0, n, bs):
                    b = perm[i:i + bs]
                    loss = self._loss(self.net(X_t[b]), y_t[b], w)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            return self

        def predict_proba(self, X):
            self.net.eval()
            with torch.no_grad():
                p = F.softmax(self.net(torch.tensor(X, dtype=torch.float32)), dim=1)
            return p.numpy()

        def predict(self, X):
            return self.predict_proba(X).argmax(axis=1)


def build_model(method, clf_name):
    if method["kind"] == "sk":
        return make_sk_classifier(clf_name, method.get("class_weight"))
    if not HAS_TORCH:
        raise RuntimeError("Instale o PyTorch para os métodos de perda.")
    return TorchMLP(loss=method["loss"], gamma=method.get("gamma", 2.0),
                    alpha=method.get("alpha", False))


def train_predict(method, clf_name, X_tr, y_tr, X_ev):
    t0 = time.perf_counter()
    X_r, y_r, fallback = resample(method.get("sampler"), X_tr, y_tr)
    t1 = time.perf_counter()
    model = build_model(method, clf_name)
    model.fit(X_r, y_r)
    t2 = time.perf_counter()
    y_score = np.clip(model.predict_proba(X_ev)[:, 1], 1e-6, 1 - 1e-6)
    y_pred = model.predict(X_ev)
    t3 = time.perf_counter()
    n_iter = float(getattr(model, "n_iter_", np.nan)) if clf_name == "MLP" else np.nan
    return {"y_pred": y_pred, "y_score": y_score, "fallback": fallback, "n_iter": n_iter,
            "resample_s": t1 - t0, "fit_s": t2 - t1, "predict_s": t3 - t2}


# =============================================================================
# Métricas
# =============================================================================

def compute_metrics(y_true, y_pred, y_score):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "AUC": roc_auc_score(y_true, y_score) if len(np.unique(y_true)) == 2 else np.nan,
        "Balanced_Accuracy": 0.5 * (sens + spec),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "Specificity": spec,
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "F1_Score": f1_score(y_true, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "Accuracy": accuracy_score(y_true, y_pred),
    }


# =============================================================================
# Execução de uma combinação (classificador, método)
# =============================================================================

def run_combo(exp_name, model_name, clf_name, method, X_tv, y_tv, i_tv,
              X_te, y_te, i_te, out_dir):
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_metrics, cv_fold, cv_idx, cv_y, cv_score = [], [], [], [], []
    fallback_folds = 0
    fold_n_iter = []

    for fold, (tr, va) in enumerate(skf.split(X_tv, y_tv), 1):
        mean, std, scaler = fit_normalizer(X_tv[tr])
        X_tr = apply_normalizer(X_tv[tr], mean, std, scaler)
        X_va = apply_normalizer(X_tv[va], mean, std, scaler)
        out = train_predict(method, clf_name, X_tr, y_tv[tr], X_va)
        fallback_folds += int(out["fallback"])
        fold_n_iter.append(out["n_iter"])
        fold_metrics.append(compute_metrics(y_tv[va], out["y_pred"], out["y_score"]))
        cv_fold += [fold] * len(va)
        cv_idx += list(i_tv[va])
        cv_y += list(y_tv[va])
        cv_score += list(out["y_score"])

    mean, std, scaler = fit_normalizer(X_tv)
    X_tr = apply_normalizer(X_tv, mean, std, scaler)
    X_ev = apply_normalizer(X_te, mean, std, scaler)
    out = train_predict(method, clf_name, X_tr, y_tv, X_ev)
    test = compute_metrics(y_te, out["y_pred"], out["y_score"])

    row = {"experiment": exp_name, "model": model_name, "classifier": clf_name,
           "method": method["name"], "n_trainval": len(y_tv), "n_test": len(y_te),
           "fallback_cv_folds": fallback_folds, "fallback_final": int(out["fallback"]),
           "cv_mlp_n_iter_min": np.nanmin(fold_n_iter) if not np.all(np.isnan(fold_n_iter)) else np.nan,
           "final_mlp_n_iter": out["n_iter"],
           "final_resample_s": out["resample_s"], "final_fit_s": out["fit_s"],
           "final_predict_s": out["predict_s"]}
    df_f = pd.DataFrame(fold_metrics)
    for m in METRIC_NAMES:
        row[f"cv_{m}_mean"] = df_f[m].mean()
        row[f"cv_{m}_std"] = df_f[m].std(ddof=1)
        row[f"test_{m}"] = test[m]

    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame([row]).to_csv(os.path.join(out_dir, "metrics.csv"), index=False)
    np.savez_compressed(
        os.path.join(out_dir, "scores.npz"),
        cv_fold=np.array(cv_fold), cv_idx=np.array(cv_idx),
        cv_y=np.array(cv_y), cv_score=np.array(cv_score),
        test_idx=np.array(i_te), test_y=np.array(y_te),
        test_score=out["y_score"], test_pred=out["y_pred"])
    return row


# =============================================================================
# Agregação
# =============================================================================

def aggregate(root):
    rows = []
    for dp, _, files in os.walk(root):
        if "metrics.csv" in files:
            rows.append(pd.read_csv(os.path.join(dp, "metrics.csv")))
    if not rows:
        print("Nenhum resultado para agregar.")
        return
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(os.path.join(root, "results_all.csv"), index=False)

    idx_cols = ["experiment", "model", "classifier"]
    for col, fname in [("test_AUC", "summary_test_AUC.csv"),
                       ("cv_AUC_mean", "summary_cv_AUC.csv")]:
        piv = df.pivot_table(index=idx_cols, columns="method", values=col)
        piv.to_csv(os.path.join(root, fname))
        if col == "cv_AUC_mean":
            gain = piv.copy()
            for ix in piv.index:
                ref = "torch_ce" if ix[2] == "TorchMLP" else "unbalanced"
                if ref in piv.columns:
                    gain.loc[ix] = piv.loc[ix] - piv.loc[ix, ref]
            gain.to_csv(os.path.join(root, "summary_cv_AUC_gain.csv"))
    print(f"Resultados agregados em {root}")


# =============================================================================
# Principal
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--experiments", default="", help="números separados por vírgula, ex.: 5,6,7")
    p.add_argument("--models", default="", help="ex.: swin,deit")
    p.add_argument("--methods", default="", help="nomes separados por vírgula")
    p.add_argument("--classifiers", default="", help="SVM,KNN,MLP,TorchMLP")
    p.add_argument("--no-resume", action="store_true", help="refaz combinações já existentes")
    p.add_argument("--feature-folder", default=FEATURE_BASE_FOLDER)
    p.add_argument("--output-root", default=OUTPUT_ROOT)
    return p.parse_args()


def selected(items, text):
    wanted = [t.strip() for t in text.split(",") if t.strip()]
    return items if not wanted else [i for i in items if i in wanted]


def main():
    args = parse_args()
    exp_nums = [t.strip() for t in args.experiments.split(",") if t.strip()]
    exps = [e for e in EXPERIMENT_CLASSES
            if not exp_nums or e.split(" - ")[0] in exp_nums]
    models = selected(MODELS, args.models)
    method_names = selected([m["name"] for m in METHODS], args.methods)
    methods = [m for m in METHODS if m["name"] in method_names]
    clf_filter = [c.strip() for c in args.classifiers.split(",") if c.strip()]

    jobs = []
    for m in methods:
        if m["kind"] == "sk":
            for c in SK_CLASSIFIERS:
                if m.get("class_weight") and c != "SVM":
                    continue
                if not clf_filter or c in clf_filter:
                    jobs.append((c, m))
        elif not clf_filter or "TorchMLP" in clf_filter:
            jobs.append(("TorchMLP", m))

    if any(m.get("sampler") in ("random_under", "smote", "adasyn") for _, m in jobs) \
            and not HAS_IMBLEARN:
        print("[ERRO] imbalanced-learn não instalado: pip install imbalanced-learn")
        return
    if any(m["kind"] == "torch" for _, m in jobs) and not HAS_TORCH:
        print("[ERRO] PyTorch não instalado.")
        return

    t0 = time.perf_counter()
    total = len(exps) * len(models) * len(jobs)
    done = 0
    for exp_name in exps:
        c1, c0 = EXPERIMENT_CLASSES[exp_name]
        groups = build_class_groups(c1, c0)
        for model_name in models:
            X, y = load_features(os.path.join(args.feature_folder, model_name), groups)
            if X.size == 0:
                print(f"[WARN] sem dados: {exp_name} / {model_name}")
                done += len(jobs)
                continue
            # Mesma partição do código original (seed e estratificação idênticas)
            X_tv, X_te, y_tv, y_te, i_tv, i_te = train_test_split(
                X, y, np.arange(len(y)), test_size=TEST_SIZE,
                stratify=y, random_state=RANDOM_STATE)
            for clf_name, method in jobs:
                done += 1
                out_dir = os.path.join(args.output_root, exp_name, model_name,
                                       f"{clf_name}__{method['name']}")
                tag = f"[{done}/{total}] {exp_name} | {model_name} | {clf_name} | {method['name']}"
                if not args.no_resume and os.path.exists(os.path.join(out_dir, "metrics.csv")):
                    print(f"{tag}  (já existe, pulando)")
                    continue
                r = run_combo(exp_name, model_name, clf_name, method, X_tv, y_tv, i_tv,
                              X_te, y_te, i_te, out_dir)
                print(f"{tag}  CV AUC={r['cv_AUC_mean']:.4f}±{r['cv_AUC_std']:.4f}  "
                      f"test AUC={r['test_AUC']:.4f}  ({time.perf_counter() - t0:.0f}s)")
    aggregate(args.output_root)


if __name__ == "__main__":
    main()