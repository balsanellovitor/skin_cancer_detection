"""
gnn_refiner.py
==============
GNN drop-in para refinar features antes do pipeline few-shot open-set.

Correções em relação à versão anterior
---------------------------------------
Versão anterior: transform() concatenava TODOS os pontos novos com X_fit
    e construía um único grafo global. Isso criava arestas entre amostras
    novel (suporte, query, validação), propagando informação entre elas
    antes da classificação — leakage que não existe em produção.

Esta versão: transform() separa os pontos em dois grupos:
    - Known (index < N_fit após concatenação): processados em batch único,
      pois conectam apenas a outros known — sem leakage.
    - Novel (index >= N_fit): processados ponto a ponto. Cada ponto novel
      conecta-se apenas a k-vizinhos de X_fit, nunca a outros novel.
      Isso elimina o leakage entre amostras novel.

O NearestNeighbors é cacheado no fit() e reutilizado em todo transform(),
eliminando o overhead de refitar em cada chamada.

Uso:
    from gnn_refiner import GNNRefiner

    refiner = GNNRefiner(hidden=256, heads=4, layers=2, k=10, epochs=200)
    refiner.fit(X_known_full, y_known)   # treina só nas known classes
    X_ref = refiner.transform(X_any)     # transforma qualquer split sem leakage
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from sklearn.neighbors import kneighbors_graph, NearestNeighbors
from scipy.sparse import coo_matrix


# ──────────────────────────────────────────────
# Graph builder
# ──────────────────────────────────────────────

def build_edge_index(X: np.ndarray, k: int = 10) -> torch.Tensor:
    """Constrói grafo kNN simétrico. Retorna edge_index (2, E)."""
    A   = kneighbors_graph(X, k, mode="connectivity",
                           metric="cosine", include_self=False)
    A   = (A + A.T).astype(bool).astype(float)
    coo = coo_matrix(A)
    src = torch.tensor(coo.row, dtype=torch.long)
    dst = torch.tensor(coo.col, dtype=torch.long)
    return torch.stack([src, dst], dim=0)


# ──────────────────────────────────────────────
# GATv2 layer (sem dependência de PyG)
# ──────────────────────────────────────────────

class GATv2Layer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, heads: int = 4,
                 dropout: float = 0.3):
        super().__init__()
        self.heads   = heads
        self.out_dim = out_dim
        self.d_head  = out_dim // heads

        self.W_src = nn.Linear(in_dim, out_dim, bias=False)
        self.W_dst = nn.Linear(in_dim, out_dim, bias=False)
        self.a     = nn.Parameter(torch.empty(1, heads, self.d_head))
        self.bias  = nn.Parameter(torch.zeros(out_dim))
        nn.init.xavier_uniform_(self.a)

        self.drop = nn.Dropout(dropout)
        self.act  = nn.LeakyReLU(0.2)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        N               = x.size(0)
        src_idx, dst_idx = edge_index[0], edge_index[1]

        h_src = self.W_src(x).view(N, self.heads, self.d_head)
        h_dst = self.W_dst(x).view(N, self.heads, self.d_head)

        e = self.act((h_src[src_idx] + h_dst[dst_idx]) * self.a)
        e = e.sum(dim=-1)                                           # (E, heads)

        e_max = torch.zeros(N, self.heads, device=x.device)
        e_max.scatter_reduce_(0, dst_idx.unsqueeze(1).expand_as(e),
                              e, reduce="amax", include_self=True)
        e_exp = torch.exp(e - e_max[dst_idx])

        norm  = torch.zeros(N, self.heads, device=x.device)
        norm.scatter_add_(0, dst_idx.unsqueeze(1).expand_as(e_exp), e_exp)
        alpha = e_exp / (norm[dst_idx] + 1e-8)
        alpha = self.drop(alpha)

        msg = alpha.unsqueeze(-1) * h_src[src_idx]
        out = torch.zeros(N, self.heads, self.d_head, device=x.device)
        out.scatter_add_(0, dst_idx.view(-1, 1, 1).expand_as(msg), msg)

        return out.view(N, self.heads * self.d_head) + self.bias


# ──────────────────────────────────────────────
# GNN model
# ──────────────────────────────────────────────

class GATv2(nn.Module):
    def __init__(self, in_dim: int, hidden: int, n_classes: int,
                 heads: int = 4, layers: int = 2, dropout: float = 0.3):
        super().__init__()
        assert hidden % heads == 0, "hidden deve ser divisível por heads"

        dims       = [in_dim] + [hidden] * layers
        self.convs = nn.ModuleList([
            GATv2Layer(dims[i], dims[i+1], heads, dropout)
            for i in range(layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.head  = nn.Linear(hidden, n_classes)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor,
                edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        for conv, norm in zip(self.convs, self.norms):
            x = norm(F.gelu(conv(x, edge_index)))
            x = self.drop(x)
        return self.head(x), x      # logits, embeddings


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────

class GNNRefiner:
    """
    Treina GATv2 nas known classes e exporta embeddings refinados.

    transform() sem leakage entre amostras novel:
        - Pontos cujas features existem em X_fit (known) → batch único.
        - Pontos novel (não vistos no fit) → processados ponto a ponto,
          cada um conectado apenas a k-vizinhos de X_fit, nunca entre si.

    Parameters
    ----------
    hidden   : dimensão interna (divisível por heads)
    heads    : cabeças de atenção
    layers   : número de camadas GATv2
    k        : vizinhos no grafo kNN
    epochs   : épocas de treino
    lr       : taxa de aprendizado
    device   : "cuda" | "cpu" | "auto"
    """

    def __init__(self, hidden: int = 256, heads: int = 4,
                 layers: int = 2, k: int = 10,
                 epochs: int = 300, lr: float = 1e-3,
                 device: str = "auto"):
        self.hidden  = hidden
        self.heads   = heads
        self.layers  = layers
        self.k       = k
        self.epochs  = epochs
        self.lr      = lr

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self._model      = None
        self._edge_index = None     # grafo do conjunto de treino (known)
        self._X_fit      = None     # features normalizadas do treino
        self._x_fit_t    = None     # tensor de treino em device (cacheado)
        self._nn_model   = None     # NearestNeighbors cacheado — não refita a cada transform
        self._ei_fit_np  = None     # edge_index de treino em numpy — para subgrafos novel
        self._mean       = None
        self._std        = None

    def _preprocess(self, X: np.ndarray) -> np.ndarray:
        return (X - self._mean) / (self._std + 1e-8)

    # ── fit ─────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray, verbose: bool = True):
        """
        X : (N, D)  features das known classes
        y : (N,)    labels inteiros 0..C-1
        Novel class nunca entra aqui.
        """
        self._mean = X.mean(axis=0)
        self._std  = X.std(axis=0)

        X_norm      = self._preprocess(X)
        self._X_fit = X_norm.copy()

        n_classes = int(y.max()) + 1
        in_dim    = X.shape[1]

        edge_index       = build_edge_index(X_norm, k=self.k)
        self._edge_index = edge_index.to(self.device)
        self._ei_fit_np  = edge_index.cpu().numpy()   # cache numpy

        x_t           = torch.tensor(X_norm, dtype=torch.float32).to(self.device)
        self._x_fit_t = x_t                           # cache tensor
        y_t           = torch.tensor(y, dtype=torch.long).to(self.device)

        self._model = GATv2(in_dim, self.hidden, n_classes,
                            self.heads, self.layers).to(self.device)
        opt   = torch.optim.AdamW(self._model.parameters(),
                                  lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)

        self._model.train()
        for ep in range(1, self.epochs + 1):
            opt.zero_grad()
            logits, _ = self._model(x_t, self._edge_index)
            loss = F.cross_entropy(logits, y_t)
            loss.backward()
            opt.step()
            sched.step()
            if verbose and ep % 50 == 0:
                acc = (logits.argmax(1) == y_t).float().mean().item()
                print(f"  [GNN] ep {ep:>3}/{self.epochs}  "
                      f"loss={loss.item():.4f}  acc={acc:.4f}")

        self._model.eval()

        # Cachear NearestNeighbors — reutilizado em todo transform()
        self._nn_model = NearestNeighbors(
            n_neighbors=self.k, metric="cosine", algorithm="brute"
        ).fit(self._X_fit)

        return self

    # ── transform ───────────────────────────────────────────

    @torch.no_grad()
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transforma X sem leakage entre amostras novel.

        Estratégia:
            1. Identificar quais linhas de X são known (existem em X_fit)
               e quais são novel.
            2. Known → batch único com o grafo de treino original.
               Sem leakage: known samples só se conectam a outros known.
            3. Novel → ponto a ponto. Cada ponto novel conecta-se apenas
               a k-vizinhos de X_fit. Pontos novel nunca se conectam entre si.
            4. Recombinar na ordem original de X.
        """
        X_norm = self._preprocess(X)
        N      = len(X_norm)

        # Identificar known vs novel por comparação com X_fit
        # Um ponto é "known" se existir exatamente em X_fit
        known_mask = _find_known_mask(X_norm, self._X_fit)

        embeddings     = np.empty((N, self.hidden), dtype=np.float32)
        known_indices  = np.where(known_mask)[0]
        novel_indices  = np.where(~known_mask)[0]

        # ── Batch known: usar grafo de treino intacto ──────────────────
        if len(known_indices) > 0:
            X_known = X_norm[known_indices]
            # Mapear índices globais de X_fit para índices locais em X_known
            # (X_known é um subconjunto de X_fit, possivelmente reordenado)
            fit_positions = _find_fit_positions(X_known, self._X_fit)

            # Subgrafo: apenas arestas entre os nós presentes em X_known
            fit_set  = set(fit_positions.tolist())
            ei       = self._ei_fit_np
            mask_sub = np.isin(ei[0], list(fit_set)) & \
                       np.isin(ei[1], list(fit_set))
            ei_sub   = ei[:, mask_sub]

            # Remapear para índices locais 0..len(X_known)-1
            pos_to_local = {int(p): i for i, p in enumerate(fit_positions)}
            if ei_sub.shape[1] > 0:
                local_src = np.array([pos_to_local[int(s)] for s in ei_sub[0]])
                local_dst = np.array([pos_to_local[int(d)] for d in ei_sub[1]])
                edge_index_known = torch.tensor(
                    np.stack([local_src, local_dst]), dtype=torch.long
                ).to(self.device)
            else:
                # Sem arestas: grafo vazio — embeddings via projeção linear apenas
                edge_index_known = torch.zeros((2, 0), dtype=torch.long,
                                               device=self.device)

            x_known_t = torch.tensor(X_known, dtype=torch.float32).to(self.device)
            _, emb_k  = self._model(x_known_t, edge_index_known)
            embeddings[known_indices] = emb_k.cpu().numpy()

        # ── Ponto a ponto novel: sem conexão entre novel ───────────────
        if len(novel_indices) > 0:
            X_novel = X_norm[novel_indices]
            _, neigh_idxs = self._nn_model.kneighbors(X_novel)  # (N_novel, k)

            for i, q_norm in enumerate(X_novel):
                nbrs     = neigh_idxs[i]
                k_actual = len(nbrs)

                # Subgrafo: [q_i (nó 0)] + [k vizinhos de X_fit (nós 1..k)]
                global_to_local = {int(nbrs[j]): j + 1 for j in range(k_actual)}

                X_sub = np.vstack([q_norm[None, :], self._X_fit[nbrs]])
                x_sub = torch.tensor(X_sub, dtype=torch.float32).to(self.device)

                # Arestas q_i ↔ cada vizinho (bidirecional)
                new_src = list(range(1, k_actual + 1)) + [0] * k_actual
                new_dst = [0] * k_actual + list(range(1, k_actual + 1))

                # Arestas entre vizinhos de treino (herdadas do grafo de treino)
                nbrs_set = set(nbrs.tolist())
                ei       = self._ei_fit_np
                mask     = np.isin(ei[0], list(nbrs_set)) & \
                           np.isin(ei[1], list(nbrs_set))
                ei_sub   = ei[:, mask]

                if ei_sub.shape[1] > 0:
                    local_src = [global_to_local[int(s)] for s in ei_sub[0]]
                    local_dst = [global_to_local[int(d)] for d in ei_sub[1]]
                    new_src.extend(local_src)
                    new_dst.extend(local_dst)

                edge_index_sub = torch.tensor(
                    [new_src, new_dst], dtype=torch.long
                ).to(self.device)

                _, emb_sub = self._model(x_sub, edge_index_sub)
                embeddings[novel_indices[i]] = emb_sub[0].cpu().numpy()

        return embeddings    # (N, hidden)

    def fit_transform(self, X: np.ndarray, y: np.ndarray,
                      verbose: bool = True) -> np.ndarray:
        self.fit(X, y, verbose)
        return self.transform(X)


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _find_known_mask(X_norm: np.ndarray, X_fit: np.ndarray) -> np.ndarray:
    """
    Retorna máscara booleana: True se a linha de X_norm existe em X_fit.
    Comparação por norma L2 da diferença com tolerância numérica.
    """
    mask = np.zeros(len(X_norm), dtype=bool)
    for i, x in enumerate(X_norm):
        diffs = np.linalg.norm(X_fit - x, axis=1)
        if diffs.min() < 1e-6:
            mask[i] = True
    return mask


def _find_fit_positions(X_known: np.ndarray, X_fit: np.ndarray) -> np.ndarray:
    """
    Para cada linha de X_known (subconjunto de X_fit), retorna seu
    índice em X_fit.
    """
    positions = np.empty(len(X_known), dtype=int)
    for i, x in enumerate(X_known):
        diffs        = np.linalg.norm(X_fit - x, axis=1)
        positions[i] = int(diffs.argmin())
    return positions