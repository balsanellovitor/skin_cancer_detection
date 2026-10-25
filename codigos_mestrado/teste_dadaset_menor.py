"""
Test script para DUES com dataset sintético mínimo.
Substitui MNIST por dados gaussianos 2D desbalanceados,
eliminando dependência de torchvision e download de dados.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset
from sklearn.cluster import KMeans
import numpy as np
from typing import Optional

# =============================================================================
# Cole aqui o código DUES original (ou importe se estiver em módulo separado)
# =============================================================================

@torch.no_grad()
def extract_embeddings(model, dataloader, device, feature_extractor=None):
    model.eval()
    if feature_extractor is not None:
        feature_extractor.eval()
    all_embeddings, all_probs, all_labels = [], [], []
    for batch in dataloader:
        x, y = batch[0].to(device), batch[1].to(device)
        if feature_extractor is not None:
            z = feature_extractor(x)
        else:
            z = model.get_features(x) if hasattr(model, "get_features") else model(x)
        logits = model(x)
        probs_batch = F.softmax(logits, dim=-1)
        p_correct = probs_batch[torch.arange(len(y)), y]
        all_embeddings.append(z.cpu().float())
        all_probs.append(p_correct.cpu().float())
        all_labels.append(y.cpu())
    embeddings = torch.cat(all_embeddings).numpy()
    probs      = torch.cat(all_probs).numpy()
    labels     = torch.cat(all_labels).numpy()
    return embeddings, probs, labels


def cluster_and_density(embeddings, labels, n_clusters_per_class, eps=1e-8, random_state=42):
    classes = np.unique(labels)
    w_dens  = np.zeros(len(labels), dtype=np.float32)
    for c in classes:
        mask  = labels == c
        Z_c   = embeddings[mask]
        idx_c = np.where(mask)[0]
        K_c = (
            n_clusters_per_class
            if isinstance(n_clusters_per_class, int)
            else n_clusters_per_class.get(c, 5)
        )
        K_c = min(K_c, len(Z_c))
        km = KMeans(n_clusters=K_c, random_state=random_state, n_init="auto")
        cluster_ids = km.fit_predict(Z_c)
        for k in range(K_c):
            mask_k   = cluster_ids == k
            Z_k      = Z_c[mask_k]
            n_k      = len(Z_k)
            centroid = Z_k.mean(axis=0)
            sigma_k  = np.linalg.norm(Z_k - centroid, axis=1).mean()
            d_k      = n_k / (sigma_k + eps)
            w_k      = 1.0 / (d_k + eps)
            global_idx = idx_c[mask_k]
            w_dens[global_idx] = w_k
    w_dens /= (w_dens.max() + eps)
    return w_dens


def compute_uncertainty(probs):
    return (1.0 - probs).astype(np.float32)


def compute_final_weights(w_dens, uncertainty, embeddings=None, k_neighbors=5, smooth=False, eps=1e-8):
    weights = w_dens * uncertainty
    if smooth and embeddings is not None:
        from sklearn.neighbors import NearestNeighbors
        nn_model = NearestNeighbors(n_neighbors=k_neighbors + 1, metric="euclidean")
        nn_model.fit(embeddings)
        _, indices = nn_model.kneighbors(embeddings)
        neighbor_idx = indices[:, 1:]
        weights = weights[neighbor_idx].mean(axis=1)
    mean_w   = weights.mean()
    weights /= (mean_w + eps)
    return weights.astype(np.float32)


class WeightedCrossEntropyLoss(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets, weights):
        loss = F.cross_entropy(logits, targets, reduction="none")
        loss = loss * weights
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class IndexedDataset(Dataset):
    def __init__(self, base_dataset):
        self.dataset = base_dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        x, y = self.dataset[idx]
        return x, y, idx


class DUESTrainer:
    def __init__(self, model, optimizer, dataloader, device,
                 warmup_epochs=5, n_clusters_per_class=10,
                 k_neighbors=5, smooth=True, eps=1e-8,
                 feature_extractor=None):
        self.model              = model
        self.optimizer          = optimizer
        self.dataloader         = dataloader
        self.device             = device
        self.warmup_epochs      = warmup_epochs
        self.n_clusters         = n_clusters_per_class
        self.k_neighbors        = k_neighbors
        self.smooth             = smooth
        self.eps                = eps
        self.feature_extractor  = feature_extractor
        self.criterion_plain    = nn.CrossEntropyLoss()
        self.criterion_weighted = WeightedCrossEntropyLoss()
        self.sample_weights     = None

    def fit(self, total_epochs):
        for epoch in range(1, total_epochs + 1):
            if epoch == self.warmup_epochs + 1:
                print(f"\n[DUES] Época {epoch}: calculando pesos...")
                self._compute_weights()
                print("[DUES] Pesos calculados. Iniciando treinamento ponderado.\n")
            if epoch <= self.warmup_epochs:
                loss = self._train_epoch_plain()
                print(f"Época {epoch:3d}/{total_epochs} [warmup]   loss={loss:.4f}")
            else:
                loss = self._train_epoch_weighted()
                print(f"Época {epoch:3d}/{total_epochs} [weighted] loss={loss:.4f}")

    def _train_epoch_plain(self):
        self.model.train()
        total_loss = 0.0
        for batch in self.dataloader:
            x, y = batch[0].to(self.device), batch[1].to(self.device)
            self.optimizer.zero_grad()
            logits = self.model(x)
            loss   = self.criterion_plain(logits, y)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(self.dataloader)

    def _train_epoch_weighted(self):
        self.model.train()
        total_loss = 0.0
        weights_t  = torch.tensor(self.sample_weights, device=self.device)
        for batch in self.dataloader:
            x, y, idx = batch[0].to(self.device), batch[1].to(self.device), batch[2]
            w = weights_t[idx]
            self.optimizer.zero_grad()
            logits = self.model(x)
            loss   = self.criterion_weighted(logits, y, w)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(self.dataloader)

    def _compute_weights(self):
        embeddings, probs, labels = extract_embeddings(
            self.model, self.dataloader, self.device, self.feature_extractor
        )
        w_dens      = cluster_and_density(embeddings, labels, self.n_clusters, self.eps)
        uncertainty = compute_uncertainty(probs)
        self.sample_weights = compute_final_weights(
            w_dens, uncertainty, embeddings,
            k_neighbors=self.k_neighbors,
            smooth=self.smooth,
            eps=self.eps,
        )


# =============================================================================
# Dataset sintético: gaussianas 2D, 4 classes desbalanceadas
# =============================================================================

def make_synthetic_dataset(n_majority=300, n_minority=30, n_features=16, seed=0):
    """
    Gera dataset tabular sintético com desbalanceamento controlado.
    
    4 classes:
      - Classe 0: n_majority amostras  (majoritária)
      - Classe 1: n_majority amostras  (majoritária)
      - Classe 2: n_minority amostras  (minoritária)
      - Classe 3: n_minority amostras  (minoritária)

    Cada classe é uma gaussiana em R^n_features com centro distinto.
    Retorna TensorDataset (X: float32, y: long).
    """
    rng = np.random.default_rng(seed)
    centers = np.eye(4, n_features) * 3.0   # centros ortogonais escalados

    X_list, y_list = [], []
    counts = [n_majority, n_majority, n_minority, n_minority]
    for c, n in enumerate(counts):
        X_c = rng.normal(loc=centers[c], scale=1.0, size=(n, n_features))
        X_list.append(X_c)
        y_list.append(np.full(n, c, dtype=np.int64))

    X = np.concatenate(X_list).astype(np.float32)
    y = np.concatenate(y_list)

    # shuffle
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]

    print(f"Dataset sintético gerado:")
    for c in range(4):
        print(f"  Classe {c}: {(y == c).sum()} amostras")
    print(f"  Shape X: {X.shape}\n")

    return TensorDataset(torch.from_numpy(X), torch.from_numpy(y))


# =============================================================================
# Modelo: MLP simples com get_features exposto
# =============================================================================

class SimpleMLP(nn.Module):
    def __init__(self, in_features=16, hidden=32, n_classes=4):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.head = nn.Linear(hidden, n_classes)

    def get_features(self, x):
        return self.backbone(x)

    def forward(self, x):
        return self.head(self.backbone(x))


# =============================================================================
# Execução
# =============================================================================

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}\n")

    # --- Dataset ---
    base_ds  = make_synthetic_dataset(n_majority=300, n_minority=30, n_features=16)
    indexed  = IndexedDataset(base_ds)
    loader   = DataLoader(indexed, batch_size=64, shuffle=True, num_workers=0)

    # --- Modelo e otimizador ---
    model     = SimpleMLP(in_features=16, hidden=32, n_classes=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # --- Treinador DUES ---
    trainer = DUESTrainer(
        model=model,
        optimizer=optimizer,
        dataloader=loader,
        device=device,
        warmup_epochs=3,
        n_clusters_per_class=3,   # pequeno: dataset tem poucos samples por classe
        k_neighbors=5,
        smooth=True,
    )

    trainer.fit(total_epochs=10)

    # --- Inspeção dos pesos calculados ---
    print("\n--- Inspeção dos pesos DUES ---")
    w = trainer.sample_weights
    print(f"shape    : {w.shape}")
    print(f"min      : {w.min():.4f}")
    print(f"max      : {w.max():.4f}")
    print(f"mean     : {w.mean():.4f}")
    print(f"std      : {w.std():.4f}")

    # Distribuição por classe
    _, y_all = zip(*[(x, y) for x, y in base_ds])   # ordem original pode diferir
    # Reconstrói labels na ordem do dataset indexed (sem shuffle)
    loader_ordered = DataLoader(indexed, batch_size=256, shuffle=False, num_workers=0)
    labels_ordered = []
    for batch in loader_ordered:
        labels_ordered.append(batch[1].numpy())
    labels_ordered = np.concatenate(labels_ordered)

    print("\nPeso médio por classe:")
    for c in range(4):
        mask = labels_ordered == c
        print(f"  Classe {c} (n={mask.sum():3d}): mean_weight={w[mask].mean():.4f}")

    print("\nTeste concluido sem erros.")