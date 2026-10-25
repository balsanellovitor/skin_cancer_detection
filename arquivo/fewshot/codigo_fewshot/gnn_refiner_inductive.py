"""
gnn_refiner_inductive.py
========================
Variante do GNNRefiner para o pipeline closed-set.

Diferença crítica em relação ao gnn_refiner.py original
--------------------------------------------------------
transform() original (open-set):
    Concatena TODOS os pontos novos com X_fit e constrói um grafo único.
    Isso cria arestas entre pontos de teste, que propagam informação
    entre si antes da classificação — leakage de teste no closed-set.

transform() novo (closed-set / indutivo):
    Cada ponto novo é conectado apenas aos seus k-vizinhos de TREINO.
    Pontos de teste nunca se conectam entre si.
    O grafo de cada ponto novo é construído independentemente,
    garantindo que a inferência seja estritamente indutiva.

O restante da API (fit, fit_transform, parâmetros) é idêntico ao original,
permitindo drop-in replacement no pipeline closed-set.

Uso:
    from gnn_refiner_inductive import GNNRefiner

    refiner = GNNRefiner(hidden=256, heads=4, layers=2, k=10, epochs=200)
    refiner.fit(X_train, y_train)       # treina nos dados de treino do fold
    X_ref = refiner.transform(X_test)   # inferência indutiva sem leakage
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from sklearn.neighbors import kneighbors_graph, NearestNeighbors
from scipy.sparse import coo_matrix


# ──────────────────────────────────────────────
# Graph builder — grafo de treino
# ──────────────────────────────────────────────

def build_edge_index(X: np.ndarray, k: int = 10) -> torch.Tensor:
    """
    Constrói grafo kNN simétrico a partir de X.
    Retorna edge_index shape (2, E).
    """
    A = kneighbors_graph(X, k, mode="connectivity",
                         metric="cosine", include_self=False)
    A   = (A + A.T).astype(bool).astype(float)
    coo = coo_matrix(A)
    src = torch.tensor(coo.row, dtype=torch.long)
    dst = torch.tensor(coo.col, dtype=torch.long)
    return torch.stack([src, dst], dim=0)          # (2, E)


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

        self.W_src = nn.Linear(in_dim,  out_dim, bias=False)
        self.W_dst = nn.Linear(in_dim,  out_dim, bias=False)
        self.a     = nn.Parameter(torch.empty(1, heads, self.d_head))
        self.bias  = nn.Parameter(torch.zeros(out_dim))
        nn.init.xavier_uniform_(self.a)

        self.drop = nn.Dropout(dropout)
        self.act  = nn.LeakyReLU(0.2)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        N    = x.size(0)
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
    Treina uma GATv2 nos dados de treino e exporta embeddings refinados.

    transform() usa inferência estritamente indutiva:
        - Cada ponto novo é conectado apenas a k-vizinhos do conjunto de treino.
        - Pontos de teste nunca se conectam entre si.
        - Sem leakage de informação entre amostras de teste.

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
        self._edge_index = None     # grafo do conjunto de treino
        self._X_fit      = None     # features normalizadas usadas no fit
        self._x_fit_t    = None     # tensor de treino em device (cacheado)
        self._nn_model   = None     # NearestNeighbors fittado em X_fit
        self._mean       = None
        self._std        = None

    # ── pré-processamento ────────────────────────────────────

    def _preprocess(self, X: np.ndarray) -> np.ndarray:
        return (X - self._mean) / (self._std + 1e-8)

    # ── fit ─────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray, verbose: bool = True):
        """
        X : (N, D)  features de treino
        y : (N,)    labels inteiros 0..C-1
        """
        self._mean = X.mean(axis=0)
        self._std  = X.std(axis=0)

        X_norm      = self._preprocess(X)
        self._X_fit = X_norm.copy()

        n_classes = int(y.max()) + 1
        in_dim    = X.shape[1]

        edge_index       = build_edge_index(X_norm, k=self.k)
        self._edge_index = edge_index.to(self.device)

        x_t          = torch.tensor(X_norm, dtype=torch.float32).to(self.device)
        self._x_fit_t = x_t                            # cachear para transform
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

        # Pré-fitar o NearestNeighbors em X_fit para reusar no transform
        self._nn_model = NearestNeighbors(
            n_neighbors=self.k, metric="cosine", algorithm="brute"
        ).fit(self._X_fit)

        return self

    # ── transform indutivo ───────────────────────────────────

    @torch.no_grad()
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Inferência estritamente indutiva para closed-set.

        Para cada ponto novo q_i:
            1. Encontra os k-vizinhos de q_i dentro de X_fit (treino).
            2. Constrói um subgrafo local: [q_i] + k vizinhos de treino.
               Arestas: q_i → cada vizinho e cada vizinho → q_i.
               As arestas entre os vizinhos de treino são herdadas do
               grafo de treino original (contexto local estável).
            3. Passa o subgrafo pela GNN e extrai o embedding de q_i (nó 0).

        Pontos de teste NUNCA se conectam entre si — sem leakage.
        """
        X_norm    = self._preprocess(X)
        N_fit     = len(self._X_fit)
        embeddings = []

        # Embeddings de treino já calculados (grafo completo de treino)
        _, emb_fit = self._model(self._x_fit_t, self._edge_index)
        # Converter edge_index de treino para numpy uma vez
        ei_fit = self._edge_index.cpu().numpy()  # (2, E_fit)

        # Processar cada ponto de teste individualmente
        _, neigh_idxs = self._nn_model.kneighbors(X_norm)   # (N_new, k)

        for i, q_norm in enumerate(X_norm):
            nbrs = neigh_idxs[i]        # índices dos k-vizinhos em X_fit
            k_actual = len(nbrs)

            # Nós do subgrafo: [ponto novo (índice 0)] + [k vizinhos (índices 1..k)]
            # Mapeamento: índice global → índice local no subgrafo
            global_to_local = {int(nbrs[j]): j + 1 for j in range(k_actual)}

            # Features do subgrafo: q_i concatenado com seus vizinhos de treino
            X_sub = np.vstack([q_norm[None, :], self._X_fit[nbrs]])
            x_sub = torch.tensor(X_sub, dtype=torch.float32).to(self.device)

            # Arestas: q_i ↔ cada vizinho (bidirecional)
            new_src = list(range(1, k_actual + 1)) + [0] * k_actual
            new_dst = [0] * k_actual + list(range(1, k_actual + 1))

            # Arestas entre vizinhos de treino — herdadas do grafo de treino
            # Filtra apenas arestas cujos dois extremos estão em `nbrs`
            nbrs_set = set(nbrs.tolist())
            mask     = np.isin(ei_fit[0], list(nbrs_set)) & \
                       np.isin(ei_fit[1], list(nbrs_set))
            ei_sub   = ei_fit[:, mask]

            if ei_sub.shape[1] > 0:
                local_src = [global_to_local[int(s)] for s in ei_sub[0]]
                local_dst = [global_to_local[int(d)] for d in ei_sub[1]]
                new_src.extend(local_src)
                new_dst.extend(local_dst)

            edge_index_sub = torch.tensor(
                [new_src, new_dst], dtype=torch.long
            ).to(self.device)

            _, emb_sub = self._model(x_sub, edge_index_sub)
            # Embedding do ponto novo é o nó 0
            embeddings.append(emb_sub[0].cpu().numpy())

        return np.vstack(embeddings)    # (N_new, hidden)

    # ── fit_transform ────────────────────────────────────────

    def fit_transform(self, X: np.ndarray, y: np.ndarray,
                      verbose: bool = True) -> np.ndarray:
        self.fit(X, y, verbose)
        return self.transform(X)
