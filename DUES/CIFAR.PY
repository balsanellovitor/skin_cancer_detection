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
# CIFAR-100 Long-Tail (LT) — protocolo padrão da literatura
# =============================================================================

def make_cifar100_lt(
    root: str = "./data",
    imbalance_ratio: float = 100.0,
    n_max: int = 500,
    random_state: int = 42,
) -> tuple[Subset, Dataset]:
    """
    Gera CIFAR-100-LT com decaimento exponencial por classe.

    Protocolo:
        n_c = n_max * (1 / imbalance_ratio) ** (c / (C - 1))

    Com n_max=500 e imbalance_ratio=100:
        classe 0  → 500 amostras  (majoritária)
        classe 49 →  ~22 amostras (intermediária)
        classe 99 →   5 amostras  (mais rara)

    Razão efetiva 100:1 entre classe 0 e classe 99.
    Total aproximado: ~13.000 amostras de treino (vs 50.000 originais).

    O conjunto de validação usa o test set padrão do CIFAR-100 (100 por classe,
    perfeitamente balanceado), que é o protocolo correto: avaliar sem viés.

    Args:
        root            : diretório para download
        imbalance_ratio : razão entre a classe mais frequente e a mais rara
        n_max           : número máximo de amostras (classe 0)
        random_state    : semente para seleção reprodutível das amostras

    Returns:
        train_subset : Subset com desbalanceamento aplicado
        val_dataset  : test set completo e balanceado
    """
    import torchvision
    import torchvision.transforms as T

    rng = np.random.RandomState(random_state)

    # Normalização padrão CIFAR-100
    train_transform = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean=(0.5071, 0.4867, 0.4408),
                    std=(0.2675, 0.2565, 0.2761)),
    ])
    val_transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=(0.5071, 0.4867, 0.4408),
                    std=(0.2675, 0.2565, 0.2761)),
    ])

    full_train = torchvision.datasets.CIFAR100(
        root=root, train=True, download=True, transform=train_transform
    )
    val_dataset = torchvision.datasets.CIFAR100(
        root=root, train=False, download=True, transform=val_transform
    )

    targets = np.array(full_train.targets)
    C       = 100

    # n_c para cada classe segundo decaimento exponencial
    n_per_class = [
        max(1, int(n_max * (1.0 / imbalance_ratio) ** (c / (C - 1))))
        for c in range(C)
    ]

    selected_indices = []
    for c in range(C):
        idx_c    = np.where(targets == c)[0]
        n_keep   = min(n_per_class[c], len(idx_c))
        chosen   = rng.choice(idx_c, size=n_keep, replace=False)
        selected_indices.extend(chosen.tolist())

    rng.shuffle(selected_indices)

    # Log da distribuição resultante
    counts = [min(n_per_class[c], 500) for c in range(C)]
    print(f"[CIFAR-100-LT] Imbalance ratio={imbalance_ratio:.0f}:1")
    print(f"[CIFAR-100-LT] Total treino: {sum(counts):,} amostras")
    print(f"[CIFAR-100-LT] Classe 0 (max): {counts[0]} | "
          f"Classe 49 (mid): {counts[49]} | "
          f"Classe 99 (min): {counts[99]}")

    return Subset(full_train, selected_indices), val_dataset


# =============================================================================
# ResNet-32 para CIFAR — arquitetura padrão em benchmarks de long-tail
# =============================================================================

class MLP(nn.Module):
    """
    MLP com BatchNorm e Dropout por camada oculta.

    Defaults escolhidos para classificação com desbalanceamento:
      - 2 camadas ocultas de 512 neurônios: capacidade suficiente sem overfitting
        excessivo em datasets com classes minoritárias de poucos exemplos.
      - BatchNorm antes da ativação: estabiliza treinamento com batches
        heterogêneos em distribuição (comum sob desbalanceamento severo).
      - Dropout=0.3: regularização moderada; valores acima de 0.5 prejudicam
        o aprendizado de classes raras por subamostragem excessiva das ativações.
      - ReLU: padrão para MLPs de classificação.

    get_features() retorna a representação da última camada oculta — o espaço
    onde DUES calcula densidade e vizinhança. É o embedding natural do modelo
    antes da projeção linear para logits.

    Args:
        input_dim  : dimensão da entrada (número de features tabulares,
                     ou produto das dimensões espaciais para imagens flattenadas)
        hidden_dims: neurônios por camada oculta
        num_classes: número de classes de saída
        dropout    : taxa de dropout após cada camada oculta
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int] = (512, 512),
        num_classes: int = 100,
        dropout: float = 0.3,
    ):
        super().__init__()

        dims   = [input_dim] + list(hidden_dims)
        layers = []
        for i in range(len(dims) - 1):
            layers += [
                nn.Linear(dims[i], dims[i + 1]),
                nn.BatchNorm1d(dims[i + 1]),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
        self.backbone = nn.Sequential(*layers)
        self.fc       = nn.Linear(dims[-1], num_classes)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Embedding da última camada oculta — usado pelo DUES."""
        return self.backbone(x.flatten(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.get_features(x))


# =============================================================================
# Correção 1: clipping de pesos no compute_final_weights
# =============================================================================

def compute_final_weights_clipped(
    w_dens: np.ndarray,
    uncertainty: np.ndarray,
    embeddings: Optional[np.ndarray] = None,
    k_neighbors: int = 5,
    smooth: bool = False,
    clip_percentile: float = 95.0,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Extensão de compute_final_weights com clipping por percentil.

    O clipping é necessário porque w_dens * uncertainty pode produzir outliers
    extremos (observado: max=50x a média no experimento MNIST). Sem clipping,
    amostras com peso muito alto dominam o gradiente do batch inteiro, degradando
    o sinal das demais amostras — efeito contrário ao pretendido.

    Clipping no percentil 95 remove os 5% mais extremos sem eliminar a seletividade
    do método. A normalização posterior preserva a escala relativa.

    Args:
        clip_percentile: percentil máximo permitido (recomendado: 90–97)
    """
    weights = w_dens * uncertainty

    if smooth and embeddings is not None:
        from sklearn.neighbors import NearestNeighbors
        nn_model = NearestNeighbors(n_neighbors=k_neighbors + 1, metric="euclidean")
        nn_model.fit(embeddings)
        _, indices = nn_model.kneighbors(embeddings)
        neighbor_idx = indices[:, 1:]
        weights = weights[neighbor_idx].mean(axis=1)

    # Clipping antes da normalização
    cap = np.percentile(weights, clip_percentile)
    weights = np.clip(weights, 0.0, cap)

    mean_w  = weights.mean()
    weights /= (mean_w + eps)
    return weights.astype(np.float32)


# =============================================================================
# Correção 2: DUESTrainer com recálculo periódico e clipping
# =============================================================================

class DUESTrainerV2(DUESTrainer):
    """
    Extensão do DUESTrainer com duas correções críticas:

    1. Recálculo periódico dos pesos (recompute_every épocas):
       Pesos calculados uma única vez ficam obsoletos conforme o modelo evolui.
       Amostras incertas no warmup podem estar bem aprendidas 10 épocas depois,
       mas continuam recebendo peso alto — gerando ruído puro na loss.

    2. Clipping por percentil (clip_percentile):
       Evita dominância de gradiente por outliers de peso extremo.
    """

    def __init__(
        self,
        *args,
        recompute_every: int = 5,
        clip_percentile: float = 95.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.recompute_every  = recompute_every
        self.clip_percentile  = clip_percentile

    def fit(self, total_epochs: int) -> list[dict]:
        print("\n" + "=" * 60)
        print("DUES v2 — com recálculo periódico e clipping")
        print("=" * 60)

        for epoch in range(1, total_epochs + 1):
            is_first_weighted = (epoch == self.warmup_epochs + 1)
            epochs_since_warmup = epoch - self.warmup_epochs
            should_recompute = (
                is_first_weighted or
                (epoch > self.warmup_epochs and epochs_since_warmup % self.recompute_every == 0)
            )

            if should_recompute:
                print(f"\n[DUES v2] Época {epoch}: recalculando pesos...")
                self._compute_weights()
                w = self.sample_weights
                print(
                    f"[DUES v2] min={w.min():.4f} | max={w.max():.4f} | "
                    f"mean={w.mean():.4f} | std={w.std():.4f}\n"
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

    def _compute_weights(self):
        embeddings, probs, labels = extract_embeddings(
            self.model, self.train_loader, self.device, self.feature_extractor
        )
        w_dens      = cluster_and_density(embeddings, labels, self.n_clusters, self.eps)
        uncertainty = compute_uncertainty(probs)
        self.sample_weights = compute_final_weights_clipped(
            w_dens, uncertainty, embeddings,
            k_neighbors=self.k_neighbors,
            smooth=self.smooth,
            clip_percentile=self.clip_percentile,
            eps=self.eps,
        )


# =============================================================================
# Demo CIFAR-100-LT
# =============================================================================

if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}\n")

    # --- Dataset ---
    train_dataset, val_dataset = make_cifar100_lt(
        root="./data",
        imbalance_ratio=100.0,
        n_max=500,
    )
    classes = list(range(100))

    # --- Configuração do experimento ---
    TOTAL_EPOCHS   = 20
    WARMUP_EPOCHS  = 5
    BATCH_SIZE     = 32
    N_CLUSTERS     = 5    # por classe; reduzido pois classes raras têm <10 amostras
    RECOMPUTE_EVERY= 10   # recalcular pesos a cada 10 épocas pós-warmup

    INPUT_DIM = 3 * 32 * 32  # CIFAR-100 flattenado; trocar pela dim real do dataset tabular
    base_model = MLP(input_dim=INPUT_DIM, hidden_dims=(512, 512), num_classes=100, dropout=0.3).to(device)
    # DataLoaders
    plain_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=0, pin_memory=False
    )

    indexed_train = IndexedDataset(train_dataset)
    dues_loader = DataLoader(
        indexed_train, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=0, pin_memory=False
    )

    val_loader = DataLoader(
        val_dataset, batch_size=512, shuffle=False,
        num_workers=0, pin_memory=False
    )

    # Adam com weight decay leve — preferível ao SGD para MLPs porque não depende
    # de ajuste de momentum; CosineAnnealing decai o LR suavemente até zero.
    def make_optimizer_scheduler(model):
        opt   = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TOTAL_EPOCHS)
        return opt, sched






    # ---- BASELINE ----
    print("=" * 60)
    print("BASELINE — CrossEntropy sem balanceamento")
    print("=" * 60)
    baseline_model = copy.deepcopy(base_model)
    baseline_opt, baseline_sched = make_optimizer_scheduler(baseline_model)
    baseline_trainer = BaselineTrainer(
        model=baseline_model,
        optimizer=baseline_opt,
        train_loader=plain_loader,
        val_loader=val_loader,
        device=device,
        classes=classes,
    )

    # Monkey-patch para integrar scheduler
    _orig_baseline_epoch = baseline_trainer._train_epoch
    def _baseline_epoch_with_sched():
        loss = _orig_baseline_epoch()
        baseline_sched.step()
        return loss
    baseline_trainer._train_epoch = _baseline_epoch_with_sched
    history_baseline = baseline_trainer.fit(TOTAL_EPOCHS)

    # ---- DUES v2 ----
    dues_model = copy.deepcopy(base_model)
    dues_opt, dues_sched = make_optimizer_scheduler(dues_model)
    dues_trainer = DUESTrainerV2(
        model=dues_model,
        optimizer=dues_opt,
        train_loader=dues_loader,
        val_loader=val_loader,
        device=device,
        warmup_epochs=WARMUP_EPOCHS,
        n_clusters_per_class=N_CLUSTERS,
        k_neighbors=5,
        smooth=True,
        classes=classes,
        recompute_every=RECOMPUTE_EVERY,
        clip_percentile=95.0,
    )

    _orig_dues_plain = dues_trainer._train_epoch_plain
    _orig_dues_weighted = dues_trainer._train_epoch_weighted
    def _dues_plain_sched():
        loss = _orig_dues_plain()
        dues_sched.step()
        return loss
    def _dues_weighted_sched():
        loss = _orig_dues_weighted()
        dues_sched.step()
        return loss
    dues_trainer._train_epoch_plain    = _dues_plain_sched
    dues_trainer._train_epoch_weighted = _dues_weighted_sched
    history_dues = dues_trainer.fit(TOTAL_EPOCHS)

    # ---- Comparação final ----
    print_comparison_table(history_baseline, history_dues, WARMUP_EPOCHS)
    print_per_class_comparison(history_baseline[-1], history_dues[-1], classes)

    bm = history_baseline[-1]
    dm = history_dues[-1]
    print("\n--- Sumário Final ---")
    print(f"{'Métrica':<15} | {'Baseline':>10} | {'DUES v2':>10} | {'Delta':>20}")
    print("-" * 65)
    for key in ("accuracy", "macro_f1", "weighted_f1", "g_mean"):
        delta = dm[key] - bm[key]
        print(f"{key:<15} | {bm[key]:>10.4f} | {dm[key]:>10.4f} | {delta:>+20.4f}")

    print("\n--- Classification Report Baseline ---")
    baseline_preds = _get_all_preds(baseline_model, val_loader, device)
    baseline_true  = np.array(val_dataset.targets)
    print(classification_report(baseline_true, baseline_preds, zero_division=0))

    print("--- Classification Report DUES v2 ---")
    dues_preds = _get_all_preds(dues_model, val_loader, device)
    print(classification_report(baseline_true, dues_preds, zero_division=0))