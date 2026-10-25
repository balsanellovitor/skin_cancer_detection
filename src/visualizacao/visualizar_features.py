"""
Visualização de features no espaço 2D
======================================
Reduz as features extraídas de cada modelo para 2D via UMAP e t-SNE
e gera um plot por modelo com todas as classes coloridas.

Dependências:
    pip install umap-learn scikit-learn matplotlib numpy

Saída:
    {SAVE_ROOT}/
    └── {model}/
        ├── umap_all_classes.png
        ├── tsne_all_classes.png
        └── umap_tsne_comparison.png
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # acha config.py
from config import FEATURES_DIR, VIZ_DIR
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import sklearn

try:
    import umap.umap_ as umap
    HAS_UMAP = True
except ImportError:
    print("[WARN] umap-learn não instalado. Rodando apenas t-SNE.")
    print("       Instale com: pip install umap-learn")
    HAS_UMAP = False

# =========================================================
# CONFIG
# =========================================================

FEATURE_BASE_FOLDER = str(FEATURES_DIR)
SAVE_ROOT           = str(VIZ_DIR)

MODELS      = ["panderm"]
ALL_CLASSES = ["BCC", "CCE", "ACK", "NEV", "SEK", "MEL"]

CLASS_COLORS = {
    "BCC": "#984ea3",
    "CCE": "#ff7f00",
    "ACK": "#4daf4a",
    "NEV": "#377eb8",
    "SEK": "#a65628",
    "MEL": "#e41a1c",
}

CLASS_SIZES = {cls: 18 for cls in ALL_CLASSES}
CLASS_SIZES["MEL"] = 55

CLASS_MARKERS = {cls: "o" for cls in ALL_CLASSES}
CLASS_MARKERS["MEL"] = "*"

UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST    = 0.1
UMAP_METRIC      = "cosine"

TSNE_PERPLEXITY  = 15
TSNE_MAX_ITER    = 1000

RANDOM_STATE = 42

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
# NORMALIZAÇÃO
# =========================================================

def preprocess(X):
    return StandardScaler().fit_transform(X)

# =========================================================
# TSNE — compatível com sklearn antigo e novo
# =========================================================

def make_tsne(perplexity, max_iter, random_state):
    """
    sklearn < 1.5 usa n_iter; sklearn >= 1.5 usa max_iter.
    Tenta o parâmetro correto automaticamente.
    """
    sk_version = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
    if sk_version >= (1, 5):
        return TSNE(
            n_components=2,
            perplexity=perplexity,
            max_iter=max_iter,
            random_state=random_state,
            metric="cosine",
            init="pca"
        )
    else:
        return TSNE(
            n_components=2,
            perplexity=perplexity,
            n_iter=max_iter,
            random_state=random_state,
            metric="cosine",
            init="pca"
        )

# =========================================================
# PLOT
# =========================================================

def plot_embedding(ax, coords, labels, class_names, title, n_per_class):
    for ci, cls in enumerate(class_names):
        mask = labels == ci
        if not mask.any():
            continue
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=CLASS_COLORS[cls],
            s=CLASS_SIZES[cls],
            marker=CLASS_MARKERS[cls],
            alpha=0.90 if cls == "MEL" else 0.55,
            linewidths=0.4,
            edgecolors="white" if cls == "MEL" else "none",
            zorder=3 if cls == "MEL" else 2,
        )
    ax.set_title(title, fontsize=11, pad=8)
    ax.set_xticks([]);  ax.set_yticks([])
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)

def make_legend(ax, class_names, n_per_class):
    handles = [
        mpatches.Patch(color=CLASS_COLORS[cls],
                       label=f"{cls}  (n={n_per_class.get(cls, 0)})")
        for cls in class_names
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=8,
              framealpha=0.85, edgecolor="lightgray")

# =========================================================
# MAIN
# =========================================================

def main():
    os.makedirs(SAVE_ROOT, exist_ok=True)
    print(f"scikit-learn {sklearn.__version__}")

    for model_name in MODELS:
        print(f"\n{'='*60}")
        print(f"  MODEL: {model_name.upper()}")
        print(f"{'='*60}")

        feature_folder = os.path.join(FEATURE_BASE_FOLDER, model_name)
        save_dir       = os.path.join(SAVE_ROOT, model_name)
        os.makedirs(save_dir, exist_ok=True)

        # Carregar features
        X_list, y_list, names_loaded = [], [], []
        n_per_class = {}

        for ci, cls in enumerate(ALL_CLASSES):
            X = load_class(feature_folder, cls)
            if X is None:
                print(f"  [WARN] {cls} não encontrada — pulando.")
                continue
            X_list.append(X)
            y_list.append(np.full(len(X), ci))
            names_loaded.append(cls)
            n_per_class[cls] = len(X)
            print(f"  {cls}: {len(X)} amostras  ({X.shape[1]}D)")

        if len(X_list) < 2:
            print(f"  [SKIP] Dados insuficientes para {model_name}.")
            continue

        X_all    = np.vstack(X_list)
        y_all    = np.concatenate(y_list).astype(int)
        label_map = {cls: i for i, cls in enumerate(names_loaded)}
        y_remap  = np.array([label_map[ALL_CLASSES[yi]] for yi in y_all])
        n_total  = len(X_all)
        print(f"\n  Total: {n_total} amostras  Dim: {X_all.shape[1]}")

        X_scaled = preprocess(X_all)

        # ---- UMAP ----
        coords_umap = None
        if HAS_UMAP:
            print(f"\n  Calculando UMAP...")
            reducer = umap.UMAP(
                n_neighbors=UMAP_N_NEIGHBORS,
                min_dist=UMAP_MIN_DIST,
                metric=UMAP_METRIC,
                random_state=RANDOM_STATE,
                n_components=2,
            )
            coords_umap = reducer.fit_transform(X_scaled)
            print(f"  UMAP concluído.")

        # ---- t-SNE ----
        perp = min(TSNE_PERPLEXITY, n_total // 3, min(n_per_class.values()) - 1)
        perp = max(5, perp)
        print(f"\n  Calculando t-SNE (perplexity={perp})...")
        tsne        = make_tsne(perp, TSNE_MAX_ITER, RANDOM_STATE)
        coords_tsne = tsne.fit_transform(X_scaled)
        print(f"  t-SNE concluído.")

        # ---- Plots individuais ----
        for coords, tag in [
            (coords_umap, "umap"),
            (coords_tsne, "tsne"),
        ]:
            if coords is None:
                continue
            fig, ax = plt.subplots(figsize=(7, 6))
            plot_embedding(ax, coords, y_remap, names_loaded,
                           title=f"{tag.upper()} — {model_name.upper()}",
                           n_per_class=n_per_class)
            make_legend(ax, names_loaded, n_per_class)
            fig.tight_layout()
            path = os.path.join(save_dir, f"{tag}_all_classes.png")
            fig.savefig(path, dpi=180, bbox_inches="tight")
            plt.close(fig)
            print(f"  [SAVE] {path}")

        # ---- Plot comparativo ----
        plots = [(c, t) for c, t in [
            (coords_umap, f"UMAP  (metric={UMAP_METRIC})"),
            (coords_tsne, f"t-SNE  (perplexity={perp})"),
        ] if c is not None]

        fig, axes = plt.subplots(1, len(plots), figsize=(7 * len(plots), 6))
        if len(plots) == 1:
            axes = [axes]

        for ax, (coords, title) in zip(axes, plots):
            plot_embedding(ax, coords, y_remap, names_loaded,
                           title=title, n_per_class=n_per_class)

        make_legend(axes[-1], names_loaded, n_per_class)
        fig.suptitle(
            f"{model_name.upper()} — espaço de features 2D\n"
            f"MEL (★ vermelho) = classe novel retida",
            fontsize=12, y=1.02
        )
        fig.tight_layout()
        path = os.path.join(save_dir, "umap_tsne_comparison.png")
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"  [SAVE] {path}")

    print(f"\nConcluído. Resultados em: {SAVE_ROOT}")


if __name__ == "__main__":
    main()