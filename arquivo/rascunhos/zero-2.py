import numpy as np
import torch
import torch.nn as nn
import open_clip
import os

from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize
from sklearn.neighbors import NearestNeighbors

# =========================================================
# CONFIG
# =========================================================

feature_base_folder = "/home/vitorgabriel/Mestrado/skin_cancer_detection/all_features_fluo/"

CLASS_TEXTS = {
    1: "malignant melanoma skin lesion with irregular borders and asymmetric pigmentation",
    0: "benign basal cell carcinoma skin lesion with regular structure and uniform pigmentation"
}

models = ["swin"]  # não importa mais o ViT externo (mantido só para loop)

# =========================================================
# CLIP MODEL (CORRETO: IMAGE + TEXT NO MESMO ESPAÇO)
# =========================================================

class CLIPEncoder:

    def __init__(self):

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32",
            pretrained="openai"
        )

        self.tokenizer = open_clip.get_tokenizer("ViT-B-32")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = self.model.to(self.device)

    def encode_text(self, texts):

        tokens = self.tokenizer(texts).to(self.device)

        with torch.no_grad():
            emb = self.model.encode_text(tokens)

        return normalize(emb.cpu().numpy())

    def encode_image(self, X):

        X = torch.tensor(X).float().to(self.device)

        with torch.no_grad():
            emb = self.model.encode_image(X)

        return normalize(emb.cpu().numpy())

# =========================================================
# GRAPH (KNN)
# =========================================================

def build_graph(X, k=10):

    nn = NearestNeighbors(n_neighbors=k, metric="cosine")
    nn.fit(X)

    _, idx = nn.kneighbors(X)

    n = len(X)

    A = np.zeros((n, n))

    for i in range(n):
        for j in idx[i]:
            A[i, j] = 1.0

    A = (A + A.T) / 2

    A = A / (A.sum(axis=1, keepdims=True) + 1e-8)

    return A

# =========================================================
# GNN
# =========================================================

class GNNLayer(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.linear = nn.Linear(dim, dim)

    def forward(self, X, A):

        X = torch.matmul(A, X)
        X = self.linear(X)
        return torch.relu(X)


class GNN(nn.Module):

    def __init__(self, dim, layers=2):
        super().__init__()

        self.layers = nn.ModuleList([
            GNNLayer(dim) for _ in range(layers)
        ])

    def forward(self, X, A):

        for layer in self.layers:
            X = layer(X, A)

        return X

# =========================================================
# ZSL + GNN MODEL
# =========================================================

class CLIP_GNN_ZSL:

    def __init__(self):

        self.clip = CLIPEncoder()
        self.gnn = None
        self.text_embeddings = None

    def fit(self, X_train):

        # =====================================================
        # 1. IMAGE EMBEDDINGS (CLIP SPACE)
        # =====================================================
        V = self.clip.encode_image(X_train)

        # =====================================================
        # 2. TEXT EMBEDDINGS (SAME SPACE!)
        # =====================================================
        texts = [CLASS_TEXTS[c] for c in sorted(CLASS_TEXTS.keys())]

        self.text_embeddings = self.clip.encode_text(texts)

        # =====================================================
        # 3. GRAPH
        # =====================================================
        A = build_graph(V, k=10)

        V_t = torch.tensor(V).float()
        A_t = torch.tensor(A).float()

        # =====================================================
        # 4. GNN TRAINING (unsupervised smoothing)
        # =====================================================
        self.gnn = GNN(dim=V.shape[1])

        optimizer = torch.optim.Adam(self.gnn.parameters(), lr=1e-3)

        for _ in range(20):

            Z = self.gnn(V_t, A_t)

            loss = torch.mean((Z - V_t) ** 2)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    def predict(self, X_test):

        V = self.clip.encode_image(X_test)

        A = build_graph(V, k=10)

        V_t = torch.tensor(V).float()
        A_t = torch.tensor(A).float()

        Z = self.gnn(V_t, A_t).detach().numpy()

        Z = normalize(Z)

        sims = Z @ self.text_embeddings.T

        return np.argmax(sims, axis=1)

    def predict_proba(self, X_test):

        V = self.clip.encode_image(X_test)

        A = build_graph(V, k=10)

        V_t = torch.tensor(V).float()
        A_t = torch.tensor(A).float()

        Z = self.gnn(V_t, A_t).detach().numpy()

        Z = normalize(Z)

        sims = Z @ self.text_embeddings.T

        exp = np.exp(sims)

        return exp / np.sum(exp, axis=1, keepdims=True)

# =========================================================
# EXECUTION
# =========================================================

for model in models:

    print("\n====================")
    print("Modelo:", model)
    print("====================")

    # OBS: agora NÃO usamos mais features ViT externas
    # apenas placeholder (substituir pelo loader real de imagens se tiver)

    X_dummy = np.random.randn(200, 3, 224, 224)  # placeholder

    y_dummy = np.array([1]*100 + [0]*100)

    X_train, X_test, y_train, y_test = train_test_split(
        X_dummy,
        y_dummy,
        test_size=0.2,
        stratify=y_dummy,
        random_state=42
    )

    model_zsl = CLIP_GNN_ZSL()
    model_zsl.fit(X_train)

    y_pred = model_zsl.predict(X_test)
    y_proba = model_zsl.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    cm = confusion_matrix(y_test, y_pred)

    tn, fp, fn, tp = cm.ravel()

    recall = tp / (tp + fn + 1e-8)
    specificity = tn / (tn + fp + 1e-8)

    mcc = (tp*tn - fp*fn) / np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn) + 1e-8)

    print(f"Acurácia: {acc:.4f}")
    print(f"AUC: {auc:.4f}")
    print(f"Recall (MEL): {recall:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"MCC: {mcc:.4f}")