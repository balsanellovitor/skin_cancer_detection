import numpy as np
import os
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

# =========================================================
# CONFIG
# =========================================================

feature_base_folder = "/home/vitorgabriel/Mestrado/skin_cancer_detection/all_features_fluo/"

models = ["swin", "vit", "tnt", "deit", "cait", "dino"]

CLASS_TEXTS = {
    1: "malignant melanoma skin lesion with irregular borders and asymmetric pigmentation",
    0: "benign basal cell carcinoma or non-melanoma skin lesion with more regular structure"
}

# =========================================================
# LOAD DATA
# =========================================================

def load_data(feature_folder, class_groups):
    X, y = [], []

    for class_name, label in class_groups.items():

        feature_file = os.path.join(
            feature_folder,
            f"{class_name}_features_{os.path.basename(feature_folder)}.npy"
        )

        if os.path.exists(feature_file):

            features = np.load(feature_file)

            X.append(features)
            y.append(np.full(len(features), label))

    return np.vstack(X), np.hstack(y)

# =========================================================
# ZERO-SHOT COM ALIGNAMENTO
# =========================================================

class ZeroShotAligned:

    def __init__(self):

        self.text_model = SentenceTransformer("all-MiniLM-L6-v2")

        self.proj = Ridge(alpha=1.0)  # ViT -> text space

        self.class_embeddings = None

    def fit(self, X_train):

        # ---------- TEXT EMBEDDINGS ----------
        texts = [CLASS_TEXTS[c] for c in sorted(CLASS_TEXTS.keys())]

        T = self.text_model.encode(texts)

        T = normalize(T)

        self.class_embeddings = T

        # ---------- CRIA ALVO POR CLASSE ----------
        # usamos embeddings textuais como "targets"
        y_text = np.array([T[y] for y in range(len(T))])

        # Como não temos labels diretos por amostra aqui,
        # usamos pseudo-alinhamento supervisionado simples:
        # (média por classe depois será usada)

        self.text_targets = T

    def fit_projection(self, X, y):

        # média por classe (importante para estabilidade)
        X_proj_targets = []

        for c in sorted(CLASS_TEXTS.keys()):

            X_c = X[y == c]

            X_mean = np.mean(X_c, axis=0)

            X_proj_targets.append(X_mean)

        X_proj_targets = np.array(X_proj_targets)

        # aprende projeção ViT -> espaço textual
        self.proj.fit(X_proj_targets, self.text_targets)

    def predict(self, X):

        X_proj = self.proj.predict(X)

        X_proj = normalize(X_proj)

        sims = X_proj @ self.class_embeddings.T

        return np.argmax(sims, axis=1)

    def predict_proba(self, X):

        X_proj = self.proj.predict(X)

        X_proj = normalize(X_proj)

        sims = X_proj @ self.class_embeddings.T

        exp = np.exp(sims)
        return exp / np.sum(exp, axis=1, keepdims=True)

# =========================================================
# EXECUÇÃO
# =========================================================

for model in models:

    print(f"\n====================")
    print(f"Modelo: {model}")
    print(f"====================")

    feature_folder = os.path.join(feature_base_folder, model)

    class_groups = {
        "MEL": 1,
        "BCC": 0
    }

    X, y = load_data(feature_folder, class_groups)

    if len(X) == 0:
        print("Sem dados")
        continue

    # =====================================================
    # SPLIT
    # =====================================================

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    # =====================================================
    # MODEL
    # =====================================================

    zsl = ZeroShotAligned()

    zsl.fit(X_train)
    zsl.fit_projection(X_train, y_train)

    # =====================================================
    # PREDICTION
    # =====================================================

    y_pred = zsl.predict(X_test)
    y_proba = zsl.predict_proba(X_test)[:, 1]

    # =====================================================
    # METRICS
    # =====================================================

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