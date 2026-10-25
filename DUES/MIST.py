"""
DUES - Density, Uncertainty, and Structure Guided Sample Balancing
==================================================================
Implementação completa com:
  - Avaliação por época (accuracy global, macro-F1, weighted-F1, G-Mean, per-class recall)
  - Comparação direta entre Baseline (CE padrão) e DUES

Métricas escolhidas:
  - Accuracy global        : referência geral (pode ser enganosa com desbalanceamento)
  - Macro-F1               : F1 médio sem considerar suporte — penaliza classes minoritárias igualmente
  - Weighted-F1            : F1 ponderado pelo suporte — favorece classes majoritárias
  - G-Mean                 : raiz n-ésima do produto dos recalls por classe — zero se qualquer classe
                             tiver recall zero; métrica canônica para desbalanceamento
  - Per-class Recall       : recall individual de cada classe
"""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from sklearn.cluster import KMeans
from sklearn.metrics import (
    f1_score,
    classification_report,
    confusion_matrix,
    recall_score,
)
import numpy as np
from typing import Optional
from scipy.stats import gmean


# =============================================================================
# Métricas
# =============================================================================

def compute_metrics(
    all_targets: np.ndarray,
    all_preds: np.ndarray,
    classes: Optional[list] = None,
) -> dict:
    """
    Computa o conjunto completo de métricas para avaliação de desbalanceamento.

    Args:
        all_targets : (N,) labels verdadeiros
        all_preds   : (N,) predições do modelo
        classes     : lista de classes (para per-class recall ordenado)

    Returns:
        dict com accuracy, macro_f1, weighted_f1, g_mean, per_class_recall
    """
    accuracy     = (all_preds == all_targets).mean()
    macro_f1     = f1_score(all_targets, all_preds, average="macro",    zero_division=0)
    weighted_f1  = f1_score(all_targets, all_preds, average="weighted", zero_division=0)

    recalls_per_class = recall_score(
        all_targets, all_preds, average=None, zero_division=0,
        labels=classes,
    )
    # G-Mean: média geométrica dos recalls — sensível a qualquer classe com recall 0
    # Usa gmean do scipy para estabilidade numérica com muitas classes
    g_mean = gmean(recalls_per_class + 1e-9)  # eps evita log(0)

    return {
        "accuracy"         : float(accuracy),
        "macro_f1"         : float(macro_f1),
        "weighted_f1"      : float(weighted_f1),
        "g_mean"           : float(g_mean),
        "per_class_recall" : recalls_per_class,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    classes: Optional[list] = None,
) -> dict:
    """
    Roda inferência no dataloader e retorna as métricas completas.
    O dataloader pode retornar (x, y) ou (x, y, idx) — ambos suportados.
    """
    model.eval()
    all_preds, all_targets = [], []

    for batch in dataloader:
        x, y = batch[0].to(device), batch[1].to(device)
        logits = model(x)
        preds  = logits.argmax(dim=-1)
        all_preds.append(preds.cpu().numpy())
        all_targets.append(y.cpu().numpy())

    all_preds   = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    return compute_metrics(all_targets, all_preds, classes=classes)


def print_metrics(metrics: dict, prefix: str = ""):
    """Imprime métricas de forma tabular."""
    print(f"{prefix}Accuracy={metrics['accuracy']:.4f} | "
          f"Macro-F1={metrics['macro_f1']:.4f} | "
          f"Weighted-F1={metrics['weighted_f1']:.4f} | "
          f"G-Mean={metrics['g_mean']:.4f}")


def print_comparison_table(
    history_baseline: list[dict],
    history_dues: list[dict],
    warmup_epochs: int,
):
    """
    Imprime tabela comparativa epoch-a-epoch entre Baseline e DUES.
    Épocas com warmup (ambos usam CE padrão) são marcadas com [W].
    """
    print("\n" + "=" * 100)
    print(f"{'Época':>6} | {'Modo':>8} | "
          f"{'Acc Baseline':>12} | {'Acc DUES':>9} | "
          f"{'MacF1 Base':>10} | {'MacF1 DUES':>10} | "
          f"{'G-Mean Base':>11} | {'G-Mean DUES':>11}")
    print("-" * 100)

    for i, (bm, dm) in enumerate(zip(history_baseline, history_dues)):
        epoch = i + 1
        mode  = "[W]" if epoch <= warmup_epochs else "   "
        print(
            f"{epoch:>6} | {mode:>8} | "
            f"{bm['accuracy']:>12.4f} | {dm['accuracy']:>9.4f} | "
            f"{bm['macro_f1']:>10.4f} | {dm['macro_f1']:>10.4f} | "
            f"{bm['g_mean']:>11.4f} | {dm['g_mean']:>11.4f}"
        )
    print("=" * 100)


def print_per_class_comparison(
    metrics_baseline: dict,
    metrics_dues: dict,
    classes: list,
):
    """Imprime recall por classe lado a lado no final do treinamento."""
    print("\n--- Recall por classe (final) ---")
    print(f"{'Classe':>8} | {'Recall Baseline':>15} | {'Recall DUES':>11} | {'Delta':>8}")
    print("-" * 55)
    for c, rb, rd in zip(
        classes,
        metrics_baseline["per_class_recall"],
        metrics_dues["per_class_recall"],
    ):
        delta = rd - rb
        print(f"{c:>8} | {rb:>15.4f} | {rd:>11.4f} | {delta:>+8.4f}")


# =============================================================================
# Extração de embeddings
# =============================================================================

@torch.no_grad()
def extract_embeddings(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    feature_extractor: Optional[nn.Module] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extrai embeddings, probabilidade da classe correta e labels.

    Returns:
        embeddings : (N, D)
        probs      : (N,)
        labels     : (N,)
    """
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

        logits  = model(x)
        p_batch = F.softmax(logits, dim=-1)
        p_correct = p_batch[torch.arange(len(y)), y]

        all_embeddings.append(z.cpu().float())
        all_probs.append(p_correct.cpu().float())
        all_labels.append(y.cpu())

    return (
        torch.cat(all_embeddings).numpy(),
        torch.cat(all_probs).numpy(),
        torch.cat(all_labels).numpy(),
    )


# =============================================================================
# Clusterização e densidade
# =============================================================================

def cluster_and_density(
    embeddings: np.ndarray,
    labels: np.ndarray,
    n_clusters_per_class: int | dict,
    eps: float = 1e-8,
    random_state: int = 42,
) -> np.ndarray:
    """
    K-Means por classe → peso de densidade inversa.

    d_k^c = n_k^c / (sigma_k^c + eps)
    w_i^dens = 1 / d_k^c

    Clusters densos e populosos recebem peso baixo; regiões esparsas recebem peso alto.
    """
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

            d_k = n_k / (sigma_k + eps)
            w_k = 1.0 / (d_k + eps)

            global_idx = idx_c[mask_k]
            w_dens[global_idx] = w_k

    w_dens /= (w_dens.max() + eps)
    return w_dens


# =============================================================================
# Incerteza
# =============================================================================

def compute_uncertainty(probs: np.ndarray) -> np.ndarray:
    """u_i = 1 - p_i  (alta incerteza → alta probabilidade de erro)"""
    return (1.0 - probs).astype(np.float32)


# =============================================================================
# Pesos finais
# =============================================================================

def compute_final_weights(
    w_dens: np.ndarray,
    uncertainty: np.ndarray,
    embeddings: Optional[np.ndarray] = None,
    k_neighbors: int = 5,
    smooth: bool = False,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    w_i = w_i^dens * u_i
    Suavização estrutural: substitui w_i pela média dos vizinhos em embedding space.
    Reduz ruído em pesos individuais sem perder a estrutura global.
    """
    weights = w_dens * uncertainty

    if smooth and embeddings is not None:
        from sklearn.neighbors import NearestNeighbors
        nn_model = NearestNeighbors(n_neighbors=k_neighbors + 1, metric="euclidean")
        nn_model.fit(embeddings)
        _, indices = nn_model.kneighbors(embeddings)
        neighbor_idx = indices[:, 1:]
        weights = weights[neighbor_idx].mean(axis=1)

    mean_w  = weights.mean()
    weights /= (mean_w + eps)
    return weights.astype(np.float32)


# =============================================================================
# Loss ponderada
# =============================================================================

class WeightedCrossEntropyLoss(nn.Module):
    """L = mean_i( w_i * CE(y_i, ŷ_i) )"""
    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        loss = F.cross_entropy(logits, targets, reduction="none")
        loss = loss * weights
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# =============================================================================
# Dataset com índices
# =============================================================================

class IndexedDataset(Dataset):
    """Wrapper que retorna (x, y, idx) para rastreamento de pesos por amostra."""
    def __init__(self, base_dataset: Dataset):
        self.dataset = base_dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        x, y = self.dataset[idx]
        return x, y, idx


# =============================================================================
# Treinador Baseline (CE padrão, sem qualquer balanceamento)
# =============================================================================

class BaselineTrainer:
    """
    Treinamento com CrossEntropyLoss padrão — sem nenhum mecanismo de balanceamento.
    Serve como controle experimental para comparação com DUES.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        classes: Optional[list] = None,
    ):
        self.model        = model
        self.optimizer    = optimizer
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.device       = device
        self.classes      = classes
        self.criterion    = nn.CrossEntropyLoss()
        self.history: list[dict] = []

    def fit(self, total_epochs: int) -> list[dict]:
        print("\n" + "=" * 60)
        print("BASELINE — CrossEntropy sem balanceamento")
        print("=" * 60)

        for epoch in range(1, total_epochs + 1):
            train_loss = self._train_epoch()
            metrics    = evaluate(self.model, self.val_loader, self.device, self.classes)
            self.history.append(metrics)
            print(f"Época {epoch:3d}/{total_epochs} | loss={train_loss:.4f} | ", end="")
            print_metrics(metrics)

        return self.history

    def _train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        for batch in self.train_loader:
            # Suporta (x, y) e (x, y, idx)
            x, y = batch[0].to(self.device), batch[1].to(self.device)
            self.optimizer.zero_grad()
            loss = self.criterion(self.model(x), y)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(self.train_loader)


# =============================================================================
# Treinador DUES
# =============================================================================

class DUESTrainer:
    """
    Orquestra warmup (CE padrão) + treinamento ponderado por densidade,
    incerteza e estrutura (DUES).
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        warmup_epochs: int = 5,
        n_clusters_per_class: int | dict = 10,
        k_neighbors: int = 5,
        smooth: bool = True,
        eps: float = 1e-8,
        feature_extractor: Optional[nn.Module] = None,
        classes: Optional[list] = None,
    ):
        self.model             = model
        self.optimizer         = optimizer
        self.train_loader      = train_loader
        self.val_loader        = val_loader
        self.device            = device
        self.warmup_epochs     = warmup_epochs
        self.n_clusters        = n_clusters_per_class
        self.k_neighbors       = k_neighbors
        self.smooth            = smooth
        self.eps               = eps
        self.feature_extractor = feature_extractor
        self.classes           = classes

        self.criterion_plain    = nn.CrossEntropyLoss()
        self.criterion_weighted = WeightedCrossEntropyLoss()
        self.sample_weights: Optional[np.ndarray] = None
        self.history: list[dict] = []

    def fit(self, total_epochs: int) -> list[dict]:
        print("\n" + "=" * 60)
        print("DUES — Density + Uncertainty + Structure Balancing")
        print("=" * 60)

        for epoch in range(1, total_epochs + 1):

            if epoch == self.warmup_epochs + 1:
                print(f"\n[DUES] Época {epoch}: calculando pesos DUES...")
                self._compute_weights()
                w_stats = self.sample_weights
                print(
                    f"[DUES] Pesos calculados — "
                    f"min={w_stats.min():.4f} | max={w_stats.max():.4f} | "
                    f"mean={w_stats.mean():.4f} | std={w_stats.std():.4f}\n"
                )

            if epoch <= self.warmup_epochs:
                train_loss = self._train_epoch_plain()
                tag = "warmup"
            else:
                train_loss = self._train_epoch_weighted()
                tag = "weighted"

            metrics = evaluate(self.model, self.val_loader, self.device, self.classes)
            self.history.append(metrics)
            print(f"Época {epoch:3d}/{total_epochs} [{tag:>8}] | loss={train_loss:.4f} | ", end="")
            print_metrics(metrics)

        return self.history

    def _train_epoch_plain(self) -> float:
        self.model.train()
        total_loss = 0.0
        for batch in self.train_loader:
            x, y = batch[0].to(self.device), batch[1].to(self.device)
            self.optimizer.zero_grad()
            loss = self.criterion_plain(self.model(x), y)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(self.train_loader)

    def _train_epoch_weighted(self) -> float:
        self.model.train()
        total_loss = 0.0
        weights_t  = torch.tensor(self.sample_weights, device=self.device)

        for batch in self.train_loader:
            x, y, idx = batch[0].to(self.device), batch[1].to(self.device), batch[2]
            w = weights_t[idx]
            self.optimizer.zero_grad()
            loss = self.criterion_weighted(self.model(x), y, w)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(self.train_loader)

    def _compute_weights(self):
        embeddings, probs, labels = extract_embeddings(
            self.model, self.train_loader, self.device, self.feature_extractor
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
# Função de comparação completa
# =============================================================================

def run_comparison(
    model_factory,        # callable que retorna um modelo novo (reinicializado)
    optimizer_factory,    # callable(model) que retorna um optimizer
    train_dataset: Dataset,
    val_dataset: Dataset,
    classes: list,
    total_epochs: int = 20,
    warmup_epochs: int = 5,
    batch_size: int = 256,
    n_clusters_per_class: int = 10,
    k_neighbors: int = 5,
    smooth: bool = True,
    device: Optional[torch.device] = None,
    num_workers: int = 2,
):
    """
    Executa Baseline e DUES com modelos inicializados identicamente
    (mesma arquitetura, pesos copiados antes do treinamento) e compara métricas.

    IMPORTANTE: ambos partem do mesmo estado inicial para garantir comparação justa.
    O modelo DUES é uma cópia profunda (deepcopy) do modelo Baseline pré-inicializado.

    Args:
        model_factory    : função sem argumentos que retorna nn.Module inicializado
        optimizer_factory: função (model) → Optimizer
        train_dataset    : dataset de treino (sem IndexedDataset wrapper)
        val_dataset      : dataset de validação/teste
        classes          : lista ordenada de classes (e.g. list(range(10)))
        total_epochs     : épocas totais de treinamento
        warmup_epochs    : épocas de warmup para DUES
        ...
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Inicialização comum ---
    base_model = model_factory().to(device)

    # DataLoaders
    plain_train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    indexed_train = IndexedDataset(train_dataset)
    dues_train_loader = DataLoader(
        indexed_train, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_dataset, batch_size=512, shuffle=False, num_workers=num_workers
    )

    # ---- BASELINE ----
    baseline_model = copy.deepcopy(base_model)
    baseline_opt   = optimizer_factory(baseline_model)
    baseline_trainer = BaselineTrainer(
        model=baseline_model,
        optimizer=baseline_opt,
        train_loader=plain_train_loader,
        val_loader=val_loader,
        device=device,
        classes=classes,
    )
    history_baseline = baseline_trainer.fit(total_epochs)

    # ---- DUES ----
    dues_model = copy.deepcopy(base_model)
    dues_opt   = optimizer_factory(dues_model)
    dues_trainer = DUESTrainer(
        model=dues_model,
        optimizer=dues_opt,
        train_loader=dues_train_loader,
        val_loader=val_loader,
        device=device,
        warmup_epochs=warmup_epochs,
        n_clusters_per_class=n_clusters_per_class,
        k_neighbors=k_neighbors,
        smooth=smooth,
        classes=classes,
    )
    history_dues = dues_trainer.fit(total_epochs)

    # ---- Comparação ----
    print_comparison_table(history_baseline, history_dues, warmup_epochs)
    print_per_class_comparison(history_baseline[-1], history_dues[-1], classes)

    # Sumário final
    bm_final = history_baseline[-1]
    dm_final = history_dues[-1]
    print("\n--- Sumário Final ---")
    print(f"{'Métrica':<15} | {'Baseline':>10} | {'DUES':>10} | {'Delta (DUES - Base)':>20}")
    print("-" * 65)
    for key in ("accuracy", "macro_f1", "weighted_f1", "g_mean"):
        delta = dm_final[key] - bm_final[key]
        print(
            f"{key:<15} | {bm_final[key]:>10.4f} | {dm_final[key]:>10.4f} | "
            f"{delta:>+20.4f}"
        )

    # Classification report detalhado
    print("\n--- Classification Report Baseline ---")
    baseline_preds = _get_all_preds(baseline_model, val_loader, device)
    baseline_true  = _get_all_targets(val_dataset)
    print(classification_report(baseline_true, baseline_preds, zero_division=0))

    print("--- Classification Report DUES ---")
    dues_preds = _get_all_preds(dues_model, val_loader, device)
    print(classification_report(baseline_true, dues_preds, zero_division=0))

    return {
        "history_baseline" : history_baseline,
        "history_dues"     : history_dues,
        "model_baseline"   : baseline_model,
        "model_dues"       : dues_model,
    }


@torch.no_grad()
def _get_all_preds(model, dataloader, device):
    model.eval()
    preds = []
    for batch in dataloader:
        x = batch[0].to(device)
        preds.append(model(x).argmax(dim=-1).cpu().numpy())
    return np.concatenate(preds)


def _get_all_targets(dataset):
    """Extrai labels do dataset sem forward pass."""
    targets = []
    for item in dataset:
        y = item[1] if not isinstance(item[1], torch.Tensor) else item[1].item()
        targets.append(int(y))
    return np.array(targets)


# =============================================================================
# Demo (MNIST desbalanceado artificialmente)
# =============================================================================

if __name__ == "__main__":
    import torchvision
    import torchvision.transforms as T

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")

    transform = T.Compose([T.ToTensor(), T.Normalize((0.1307,), (0.3081,))])
    full_train = torchvision.datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    full_val = torchvision.datasets.MNIST(
        root="./data", train=False, download=True, transform=transform
    )

    # Desbalanceamento: classe 0 com 100%, demais com 10%
    # Cria desequilíbrio severo (~10:1) para tornar o efeito do balanceamento mensurável
    indices = []
    for c in range(10):
        idx_c = [i for i, (_, y) in enumerate(full_train) if y == c]
        keep  = idx_c if c == 0 else idx_c[: len(idx_c) // 10]
        indices.extend(keep)
    np.random.shuffle(indices)

    train_dataset = Subset(full_train, indices)
    val_dataset   = full_val  # validação balanceada (padrão MNIST)

    classes = list(range(10))

    class SimpleCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            )
            self.fc = nn.Linear(64 * 7 * 7, 10)

        def get_features(self, x):
            return self.conv(x).flatten(1)

        def forward(self, x):
            return self.fc(self.get_features(x))

    # Semente fixa para reprodutibilidade
    torch.manual_seed(42)
    np.random.seed(42)

    results = run_comparison(
        model_factory=SimpleCNN,
        optimizer_factory=lambda m: torch.optim.Adam(m.parameters(), lr=1e-3),
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        classes=classes,
        total_epochs=20,
        warmup_epochs=5,
        batch_size=256,
        n_clusters_per_class=5,
        k_neighbors=5,
        smooth=True,
        device=device,
        num_workers=2,
    )
