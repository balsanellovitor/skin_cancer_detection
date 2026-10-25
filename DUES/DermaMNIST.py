"""
Classificador com Balanceamento Guiado por Densidade e Incerteza
================================================================
Dataset: DermaMNIST (via medmnist)
  - ~10.015 imagens dermoscópicas, 7 classes
  - Labels: 0=AK/carcinoma intraepitelial, 1=BCC, 2=queratose benigna,
            3=dermatofibroma, 4=melanoma, 5=nevo melanocítico, 6=lesões vasculares
  - Split oficial MedMNIST: 7007 treino / 1003 val / 2005 teste
  - Desbalanceamento real: nevo ~67%, melanoma ~11%, classes raras ~1-5%

Método: Instance weighting combinando densidade inversa no espaço de embeddings
        com incerteza preditiva, aplicado sobre features extraídas de backbones
        Vision Transformer (ViT, Swin, DeiT) do timm.

Pipeline:
  1. Carregamento do DermaMNIST via medmnist (arrays NumPy, sem arquivos de imagem)
  2. Extração de features com backbone pré-treinado (frozen)
  3. Treino inicial do MLP para obter probabilidades calibradas
  4. Cômputo de pesos por densidade (K-Means no espaço de embeddings) e incerteza
  5. Suavização dos pesos por vizinhança no espaço de embeddings
  6. Treinamento final com CrossEntropyLoss ponderada por amostra
  7. Avaliação com cross-validação estratificada + conjunto de teste isolado

Dependências:
  pip install torch torchvision timm scikit-learn pandas matplotlib numpy medmnist
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, roc_auc_score,
    f1_score, matthews_corrcoef, cohen_kappa_score,
    precision_score, recall_score, confusion_matrix, log_loss
)
import matplotlib.pyplot as plt
import timm
from torchvision import transforms
import warnings
warnings.filterwarnings("ignore")

# medmnist: pip install medmnist
import medmnist
from medmnist import DermaMNIST


# ============================================================
# CONFIGURAÇÕES GLOBAIS
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

FEATURE_CACHE_DIR = "./features_cache_dermamnist/"
RESULTS_DIR       = "./resultados_density_uncertainty_dermamnist/"
os.makedirs(FEATURE_CACHE_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Mapeamento de labels do DermaMNIST
DERMAMNIST_LABELS = {
    0: "AK",   # Actinic keratosis / intraepithelial carcinoma
    1: "BCC",  # Basal cell carcinoma
    2: "BKL",  # Benign keratosis-like lesions
    3: "DF",   # Dermatofibroma
    4: "MEL",  # Melanoma
    5: "NV",   # Melanocytic nevi
    6: "VASC", # Vascular lesions
}
N_CLASSES = 7

# Experimentos: (lista de classes "positivas", lista de classes "negativas")
# Usa os índices inteiros do DermaMNIST.
# None → experimento multiclasse com todas as 7 classes.
EXPERIMENT_CLASSES = {
    "multiclasse_7": None,                             # 7 classes, sem binarização
    "melanoma_vs_resto": ([4], [0, 1, 2, 3, 5, 6]),   # MEL vs. demais
    "carcinoma_vs_resto": ([0, 1], [2, 3, 4, 5, 6]),  # AK+BCC vs. demais
}

BACKBONES = [
    "swin_base_patch4_window7_224",
    "vit_base_patch16_224",
    "deit_base_patch16_224",
]

# Hiperparâmetros do MLP
MLP_HIDDEN     = [512, 256]
MLP_DROPOUT    = 0.4
INITIAL_EPOCHS = 15
FINAL_EPOCHS   = 40
LR             = 1e-3
WEIGHT_DECAY   = 1e-4
BATCH_SIZE     = 256

# Hiperparâmetros do balanceamento
N_CLUSTERS_MAX      = 10
MIN_SAMPLES_CLUSTER = 4
N_NEIGHBORS_SMOOTH  = 5
N_CV_FOLDS          = 5

# Tamanho da imagem para os backbones (MedMNIST+ oferece 28/64/128/224)
IMAGE_SIZE = 224   # use 64 para reduzir custo computacional


# ============================================================
# ETAPA 0 — CARREGAMENTO DO DERMAMNIST
# ============================================================

def load_dermamnist(image_size: int = 224):
    """
    Baixa e carrega o DermaMNIST via medmnist.
    Retorna (X_train, y_train, X_val, y_val, X_test, y_test) como arrays NumPy.

    X shape: (N, C, H, W) uint8  →  convertido para float32 [0,1] na extração.
    y shape: (N, 1) int → squeeze para (N,).

    O tamanho `image_size` pode ser 28, 64, 128 ou 224.
    MedMNIST baixa automaticamente em ~/.medmnist/.
    """
    print(f"Carregando DermaMNIST (size={image_size})...")
    kwargs = dict(split="train", download=True, size=image_size)

    train_ds = DermaMNIST(**kwargs)
    val_ds   = DermaMNIST(split="val",  download=True, size=image_size)
    test_ds  = DermaMNIST(split="test", download=True, size=image_size)

    def to_arrays(ds):
        X = ds.imgs   # numpy uint8 (N, H, W, C)
        y = ds.labels.squeeze().astype(np.int64)
        # Transpõe para (N, C, H, W) e normaliza
        X = X.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        return X, y

    X_train, y_train = to_arrays(train_ds)
    X_val,   y_val   = to_arrays(val_ds)
    X_test,  y_test  = to_arrays(test_ds)

    print(f"  Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")
    for lbl, name in DERMAMNIST_LABELS.items():
        cnt = (y_train == lbl).sum()
        print(f"    Classe {lbl} ({name}): {cnt} amostras treino")

    return X_train, y_train, X_val, y_val, X_test, y_test


# ============================================================
# ETAPA 0B — EXTRAÇÃO DE FEATURES COM BACKBONE CONGELADO
# ============================================================

class NumpyImageDataset(Dataset):
    """Dataset que aceita arrays NumPy (N, C, H, W) float32."""
    def __init__(self, X: np.ndarray, transform=None):
        self.X = X
        self.transform = transform

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        img = torch.tensor(self.X[idx])  # (C, H, W)
        if self.transform:
            img = self.transform(img)
        return img, idx


def extract_features_from_arrays(backbone_name: str, X: np.ndarray,
                                  split_name: str, cache_dir: str,
                                  batch_size: int = 64) -> np.ndarray:
    """
    Extrai embeddings de um backbone timm a partir de arrays NumPy.
    Usa cache em disco para evitar recomputação.

    - backbone usado em eval() com parâmetros congelados
    - camada de classificação removida via num_classes=0
    - normalização ImageNet aplicada sobre imagens já em [0,1]
    """
    cache_file = os.path.join(cache_dir, f"{backbone_name}_{split_name}.npy")

    if os.path.exists(cache_file):
        print(f"  Cache encontrado: {cache_file}")
        return np.load(cache_file)

    print(f"  Extraindo features [{split_name}] com {backbone_name}...")

    model = timm.create_model(backbone_name, pretrained=True, num_classes=0)
    model = model.to(DEVICE).eval()

    # Normalização ImageNet (imagens já estão em [0,1])
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    dataset = NumpyImageDataset(X, transform=normalize)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                         num_workers=4, pin_memory=True)

    all_features = []
    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(DEVICE)
            feats = model(imgs)  # (B, D)
            all_features.append(feats.cpu().numpy())

    features = np.vstack(all_features)
    np.save(cache_file, features)
    print(f"    Shape: {features.shape} → salvo em {cache_file}")
    return features


# ============================================================
# ETAPA 1 — MLP COM TREINAMENTO PONDERADO
# ============================================================

class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list, n_classes: int,
                 dropout: float = 0.4):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class WeightedDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, weights: np.ndarray = None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.w = torch.tensor(
            weights if weights is not None else np.ones(len(y), dtype=np.float32),
            dtype=torch.float32
        )

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.w[idx]


def train_epoch(model, loader, optimizer, device):
    """Treino com loss ponderada por amostra."""
    model.train()
    total_loss = 0.0
    criterion  = nn.CrossEntropyLoss(reduction="none")

    for X_batch, y_batch, w_batch in loader:
        X_batch, y_batch, w_batch = (X_batch.to(device), y_batch.to(device),
                                      w_batch.to(device))
        optimizer.zero_grad()
        logits = model(X_batch)
        loss   = (criterion(logits, y_batch) * w_batch).mean()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def predict_proba(model, X: np.ndarray, device, batch_size: int = 512) -> np.ndarray:
    model.eval()
    dataset = WeightedDataset(X, np.zeros(len(X), dtype=np.int64))
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    probs   = []
    for X_batch, _, _ in loader:
        logits = model(X_batch.to(device))
        probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.vstack(probs)


def train_mlp(X_train, y_train, X_val, y_val, weights,
              n_classes, n_epochs, input_dim, device):
    model     = MLP(input_dim, MLP_HIDDEN, n_classes, MLP_DROPOUT).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    train_ds  = WeightedDataset(X_train, y_train, weights)
    train_ldr = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    best_val_loss = np.inf
    best_state    = None
    criterion     = nn.CrossEntropyLoss()

    for _ in range(n_epochs):
        train_epoch(model, train_ldr, optimizer, device)
        scheduler.step()
        model.eval()
        with torch.no_grad():
            X_v = torch.tensor(X_val, dtype=torch.float32).to(device)
            y_v = torch.tensor(y_val, dtype=torch.long).to(device)
            val_loss = criterion(model(X_v), y_v).item()
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)
    return model


# ============================================================
# ETAPAS 2–7 — CÔMPUTO DOS PESOS POR DENSIDADE E INCERTEZA
# ============================================================

def compute_cluster_counts(n_samples: int) -> int:
    n = min(N_CLUSTERS_MAX,
            int(np.sqrt(n_samples)),
            n_samples // MIN_SAMPLES_CLUSTER)
    return max(n, 2)


def compute_density_weights(embeddings: np.ndarray, labels: np.ndarray,
                             random_state: int = 42) -> np.ndarray:
    """
    K-Means por classe → densidade → peso inverso de densidade.
    d_k = n_k / (sigma_k + eps)  ;  w_i = 1 / d_k(cluster de i)
    """
    unique_classes = np.unique(labels)
    weights = np.zeros(len(embeddings))

    for cls in unique_classes:
        mask  = labels == cls
        Z_cls = embeddings[mask]
        n_cls = len(Z_cls)
        n_clus = compute_cluster_counts(n_cls)

        km = KMeans(n_clusters=n_clus, random_state=random_state, n_init=10)
        cluster_labels = km.fit_predict(Z_cls)

        cluster_weights = np.zeros(n_clus)
        for k in range(n_clus):
            mask_k = cluster_labels == k
            n_k    = mask_k.sum()
            if n_k == 0:
                continue
            dists    = np.linalg.norm(Z_cls[mask_k] - km.cluster_centers_[k], axis=1)
            sigma_k  = dists.mean() + 1e-8
            cluster_weights[k] = 1.0 / (n_k / sigma_k)

        weights[mask] = cluster_weights[cluster_labels]

    return weights


def compute_uncertainty_weights(proba: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """u_i = 1 - P(y_i | x_i)"""
    correct_probs = proba[np.arange(len(labels)), labels]
    return 1.0 - correct_probs


def smooth_weights_by_neighbors(weights: np.ndarray, embeddings: np.ndarray,
                                  k: int = N_NEIGHBORS_SMOOTH) -> np.ndarray:
    """Suaviza pesos pela média dos k vizinhos mais próximos."""
    nn_model = NearestNeighbors(n_neighbors=k + 1, algorithm="auto", n_jobs=-1)
    nn_model.fit(embeddings)
    _, indices = nn_model.kneighbors(embeddings)
    return weights[indices[:, 1:]].mean(axis=1)  # exclui o próprio ponto


def compute_sample_weights(embeddings, labels, proba,
                            smooth=True, normalize_intraclass=True) -> np.ndarray:
    """
    Combina densidade inversa e incerteza:
        w_i = w_dens_i * u_i
    Seguido de suavização (opt.), normalização global e intra-classe.
    """
    w_dens   = compute_density_weights(embeddings, labels)
    w_uncert = compute_uncertainty_weights(proba, labels)
    weights  = w_dens * w_uncert

    if smooth:
        weights = smooth_weights_by_neighbors(weights, embeddings)

    mean_w = weights.mean()
    if mean_w > 1e-8:
        weights /= mean_w

    if normalize_intraclass:
        for cls in np.unique(labels):
            mask    = labels == cls
            sum_cls = weights[mask].sum()
            if sum_cls > 1e-8:
                weights[mask] /= sum_cls
        weights /= weights.mean()

    return weights.astype(np.float32)


# ============================================================
# PIPELINE PRINCIPAL
# ============================================================

def normalize_features(X_train, X_val=None):
    """Z-score + MinMax. Fit somente no treino."""
    mean = X_train.mean(axis=0)
    std  = X_train.std(axis=0) + 1e-8
    X_tr = (X_train - mean) / std
    scaler = MinMaxScaler()
    X_tr   = scaler.fit_transform(X_tr)

    if X_val is not None:
        X_v = scaler.transform((X_val - mean) / std)
        return X_tr, X_v, mean, std, scaler

    return X_tr, mean, std, scaler


def evaluate_model(model, X, y, device, n_classes) -> tuple:
    proba  = predict_proba(model, X, device)
    y_pred = proba.argmax(axis=1)
    y_prob = np.clip(proba, 1e-6, 1 - 1e-6)

    metrics = {
        "accuracy":          accuracy_score(y, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y, y_pred),
        "f1_macro":          f1_score(y, y_pred, average="macro", zero_division=0),
        "mcc":               matthews_corrcoef(y, y_pred),
        "kappa":             cohen_kappa_score(y, y_pred),
        "log_loss":          log_loss(y, y_prob),
    }

    if n_classes == 2:
        metrics["auc"]       = roc_auc_score(y, y_prob[:, 1])
        metrics["precision"] = precision_score(y, y_pred, zero_division=0)
        metrics["recall"]    = recall_score(y, y_pred, zero_division=0)
        tn, fp, fn, tp       = confusion_matrix(y, y_pred).ravel()
        metrics["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    else:
        metrics["auc"] = roc_auc_score(
            y, y_prob, multi_class="ovr", average="macro"
        )

    return metrics, y_pred, proba


def plot_roc(mean_fpr, mean_tpr, std_tpr, mean_auc, std_auc,
             fold_curves, title, save_path):
    plt.figure(figsize=(8, 6))
    for fpr, tpr, _ in fold_curves:
        plt.plot(fpr, tpr, lw=1, alpha=0.3)
    plt.plot(mean_fpr, mean_tpr, "b", lw=2,
             label=f"Mean ROC (AUC = {mean_auc:.3f} ± {std_auc:.3f})")
    plt.fill_between(mean_fpr,
                     np.maximum(mean_tpr - std_tpr, 0),
                     np.minimum(mean_tpr + std_tpr, 1),
                     color="grey", alpha=0.2, label="± 1 STD")
    plt.plot([0, 1], [0, 1], "r--", lw=2, label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_confusion_matrix(cm, labels, title, save_path):
    fig, ax = plt.subplots(figsize=(max(5, len(labels) + 1), max(5, len(labels) + 1)))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black", fontsize=9)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels([f"P:{l}" for l in labels], rotation=45, ha="right")
    ax.set_yticklabels([f"T:{l}" for l in labels])
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def filter_and_encode(features, labels, classe_1, classe_0, n_classes_total):
    """
    Para experimentos binários: filtra e binariza (classe_1 → 1, classe_0 → 0).
    Para multiclasse (classe_1=None): usa todos os dados sem alteração.
    Retorna (X, y, n_classes, label_names).
    """
    if classe_1 is None:
        # Multiclasse
        label_names = [DERMAMNIST_LABELS[i] for i in range(n_classes_total)]
        return features, labels, n_classes_total, label_names

    all_idx = classe_1 + classe_0
    mask    = np.isin(labels, all_idx)
    X_filt  = features[mask]
    y_filt  = np.where(np.isin(labels[mask], classe_1), 1, 0)
    label_names = ["neg", "pos"]
    return X_filt, y_filt, 2, label_names


def run_experiment(exp_name, classe_1, classe_0,
                   backbone_name,
                   F_train, y_train,
                   F_val,   y_val,
                   F_test,  y_test,
                   save_root):
    """
    Executa o pipeline completo para um experimento e backbone.

    Usa o split oficial do MedMNIST (train/val/test).
    Cross-validação é feita apenas sobre o conjunto de treino oficial,
    usando val como fold de validação fixo em cada iteração, para
    compatibilidade com o split pré-definido.
    """
    n_classes_total = N_CLASSES

    X_tr, y_tr, n_classes, label_names = filter_and_encode(
        F_train, y_train, classe_1, classe_0, n_classes_total
    )
    X_v,  y_v,  *_                    = filter_and_encode(
        F_val,  y_val,  classe_1, classe_0, n_classes_total
    )
    X_te, y_te, *_                    = filter_and_encode(
        F_test, y_test, classe_1, classe_0, n_classes_total
    )

    print(f"\n  n_classes={n_classes} | Train={len(y_tr)} | Val={len(y_v)} | Test={len(y_te)}")

    save_path = os.path.join(save_root, backbone_name.split("_")[0])
    os.makedirs(save_path, exist_ok=True)

    # -------- Cross-validação estratificada sobre o conjunto de treino --------
    skf         = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=42)
    mean_fpr    = np.linspace(0, 1, 100)
    fold_curves = []
    tprs, aucs  = [], []
    fold_records = []

    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X_tr, y_tr)):
        print(f"  Fold {fold_idx + 1}/{N_CV_FOLDS}...")

        X_f_tr_raw = X_tr[tr_idx]
        X_f_val_raw = X_tr[val_idx]
        y_f_tr = y_tr[tr_idx]
        y_f_val = y_tr[val_idx]

        X_f_tr, X_f_val, *_ = normalize_features(X_f_tr_raw, X_f_val_raw)

        # Etapa 1: treino inicial uniforme
        X_init_tr, X_init_es, y_init_tr, y_init_es = train_test_split(
            X_f_tr, y_f_tr, test_size=0.15, stratify=y_f_tr, random_state=42
        )
        unif = np.ones(len(y_init_tr), dtype=np.float32)
        model_init = train_mlp(X_init_tr, y_init_tr, X_init_es, y_init_es,
                               unif, n_classes, INITIAL_EPOCHS,
                               X_f_tr.shape[1], DEVICE)

        # Etapas 2–7: pesos
        proba_tr = predict_proba(model_init, X_f_tr, DEVICE)
        w = compute_sample_weights(X_f_tr, y_f_tr, proba_tr,
                                   smooth=True, normalize_intraclass=True)

        # Etapa 8: treinamento final
        model_final = train_mlp(X_f_tr, y_f_tr, X_f_val, y_f_val,
                                w, n_classes, FINAL_EPOCHS,
                                X_f_tr.shape[1], DEVICE)

        metrics, _, proba_val = evaluate_model(model_final, X_f_val, y_f_val,
                                               DEVICE, n_classes)

        # Curva ROC (binário: classe 1; multiclasse: macro OvR)
        if n_classes == 2:
            from sklearn.metrics import roc_curve, auc as sk_auc
            fpr, tpr, _ = roc_curve(y_f_val, proba_val[:, 1])
            fold_auc    = sk_auc(fpr, tpr)
        else:
            fpr = mean_fpr
            tpr = np.interp(mean_fpr, np.linspace(0, 1, 100),
                            np.linspace(0, 1, 100))   # placeholder — AUC já em metrics
            fold_auc = metrics["auc"]

        fold_curves.append((fpr, tpr, fold_auc))
        if n_classes == 2:
            interp = np.interp(mean_fpr, fpr, tpr)
            interp[0] = 0.0
            tprs.append(interp)
        aucs.append(fold_auc)

        fold_records.append({"fold": fold_idx + 1, **metrics})
        print(f"    AUC={metrics['auc']:.4f} | BAcc={metrics['balanced_accuracy']:.4f} | MCC={metrics['mcc']:.4f}")

    df_folds = pd.DataFrame(fold_records)
    df_folds.to_csv(os.path.join(save_path, "resultados_folds.csv"), index=False)

    df_summary = df_folds.drop(columns=["fold"]).agg(["mean", "std"])
    print(f"\n  Sumário CV ({backbone_name}):")
    print(df_summary.to_string())
    df_summary.to_csv(os.path.join(save_path, "sumario_cv.csv"))

    if n_classes == 2 and tprs:
        mean_tpr    = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        from sklearn.metrics import auc as sk_auc
        mean_auc = sk_auc(mean_fpr, mean_tpr)
        std_auc  = np.std(aucs)
        std_tpr  = np.std(tprs, axis=0)
        plot_roc(mean_fpr, mean_tpr, std_tpr, mean_auc, std_auc,
                 fold_curves,
                 title=f"Mean ROC CV - {exp_name} - {backbone_name.split('_')[0]}",
                 save_path=os.path.join(save_path, "roc_cv.png"))

    # -------- Avaliação final no conjunto de teste oficial --------
    print(f"\n  Avaliação no TESTE oficial...")

    # Combina train+val oficial para treinar o modelo final
    X_tv = np.concatenate([X_tr, X_v], axis=0)
    y_tv = np.concatenate([y_tr, y_v], axis=0)

    mean_tv = X_tv.mean(axis=0)
    std_tv  = X_tv.std(axis=0) + 1e-8
    scaler_final = MinMaxScaler()
    X_tv_norm  = scaler_final.fit_transform((X_tv - mean_tv) / std_tv)
    X_te_norm  = scaler_final.transform((X_te - mean_tv) / std_tv)

    X_tv_s, X_tv_es, y_tv_s, y_tv_es = train_test_split(
        X_tv_norm, y_tv, test_size=0.1, stratify=y_tv, random_state=42
    )
    unif_full = np.ones(len(y_tv_s), dtype=np.float32)
    model_init_full = train_mlp(X_tv_s, y_tv_s, X_tv_es, y_tv_es,
                                unif_full, n_classes, INITIAL_EPOCHS,
                                X_tv_norm.shape[1], DEVICE)

    proba_tv_full  = predict_proba(model_init_full, X_tv_norm, DEVICE)
    weights_final  = compute_sample_weights(X_tv_norm, y_tv, proba_tv_full,
                                            smooth=True, normalize_intraclass=True)

    model_test = train_mlp(X_tv_norm, y_tv, X_tv_es, y_tv_es,
                           weights_final, n_classes, FINAL_EPOCHS,
                           X_tv_norm.shape[1], DEVICE)

    test_metrics, y_te_pred, _ = evaluate_model(model_test, X_te_norm, y_te,
                                                 DEVICE, n_classes)

    print(f"\n  Resultados no TESTE:")
    for k, v in test_metrics.items():
        print(f"    {k}: {v:.4f}")

    with open(os.path.join(save_path, "resultados_teste.txt"), "w") as f:
        f.write(f"Experimento: {exp_name}\nBackbone: {backbone_name}\n\n")
        for k, v in test_metrics.items():
            f.write(f"{k}: {v:.4f}\n")

    cm = confusion_matrix(y_te, y_te_pred)
    plot_confusion_matrix(cm, label_names,
                          title=f"Confusion Matrix TEST - {exp_name} - {backbone_name.split('_')[0]}",
                          save_path=os.path.join(save_path, "confusion_matrix_test.png"))

    return test_metrics


# ============================================================
# PONTO DE ENTRADA
# ============================================================

if __name__ == "__main__":
    # 1. Carrega dados
    X_train, y_train, X_val, y_val, X_test, y_test = load_dermamnist(IMAGE_SIZE)

    all_results = []

    for backbone_name in BACKBONES:
        print(f"\n{'='*60}")
        print(f"Backbone: {backbone_name}")
        print(f"{'='*60}")

        # 2. Extrai features para cada split
        F_train = extract_features_from_arrays(
            backbone_name, X_train, "train", FEATURE_CACHE_DIR
        )
        F_val   = extract_features_from_arrays(
            backbone_name, X_val,   "val",   FEATURE_CACHE_DIR
        )
        F_test  = extract_features_from_arrays(
            backbone_name, X_test,  "test",  FEATURE_CACHE_DIR
        )

        for exp_name, config in EXPERIMENT_CLASSES.items():
            classe_1 = config[0] if config else None
            classe_0 = config[1] if config else None

            print(f"\n--- Experimento: {exp_name} ---")
            exp_save = os.path.join(RESULTS_DIR, exp_name)
            os.makedirs(exp_save, exist_ok=True)

            metrics = run_experiment(
                exp_name, classe_1, classe_0,
                backbone_name,
                F_train, y_train,
                F_val,   y_val,
                F_test,  y_test,
                exp_save
            )
            all_results.append({
                "experiment": exp_name,
                "backbone":   backbone_name,
                **metrics
            })

    df_all = pd.DataFrame(all_results)
    df_all.to_csv(os.path.join(RESULTS_DIR, "resultados_globais.csv"), index=False)
    print(f"\nTodos os resultados salvos em: {RESULTS_DIR}")
    print(df_all.to_string())