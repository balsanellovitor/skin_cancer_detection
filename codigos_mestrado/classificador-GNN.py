"""
Skin Cancer Classification Pipeline
====================================
Classificação binária de câncer de pele usando features extraídas
por modelos de visão (Swin, ViT, TNT, DeiT, CaiT, DINO).

Etapas:
    1. Carregamento de features por classe e modelo
    2. Split treino+val / teste (80/20)
    3. Cross-validation estratificada (5 folds)
    4. Normalização Z-score + MinMax (fit só no treino)
    5. (Opcional) Balanceamento por K-Means
    6. Avaliação final no conjunto de teste
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, cohen_kappa_score,
    log_loss, confusion_matrix, roc_curve, auc,
)


# =============================================================================
# Configurações
# =============================================================================

USE_BALANCAMENTO = False

FEATURE_BASE_FOLDER = "/home/vitorgabriel/Mestrado/skin_cancer_detection/all_features_fluo/"
EXPERIMENTS_ROOT    = "/home/vitorgabriel/Mestrado/skin_cancer_detection/experimentos_fluo/"

MODELS = ["swin", "vit", "tnt", "deit", "cait", "dino"]

EXPERIMENT_CLASSES = {
    "8 - melanoma x ack": (["MEL"], ["BCC"]),
    # Descomente para habilitar outros experimentos:
    # "1 - cancer x n-cancer":       (["CCE", "BCC", "MEL"], ["ACK", "SEK", "NEV"]),
    # "2 - carcinoma x n-carcinoma": (["CCE", "BCC"],        ["ACK", "SEK", "NEV", "MEL"]),
    # "3 - carcinoma x ack":         (["CCE", "BCC"],        ["ACK"]),
    # "4 - carcinomas x keratosis":  (["CCE", "BCC"],        ["ACK", "SEK"]),
    # "5 - melanoma x nev":          (["MEL"],               ["NEV"]),
    # "6 - seborreic_keratosis x melanoma": (["MEL"],        ["SEK"]),
    # "7 - melanoma x nev_sek":      (["MEL"],               ["SEK", "NEV"]),
}

CLASSIFIERS = {
    "SVM": SVC(probability=True, random_state=42),
    "KNN": KNeighborsClassifier(),
    "MLP": MLPClassifier(),
}

N_FOLDS      = 5
RANDOM_STATE = 42
TEST_SIZE    = 0.2


# =============================================================================
# Carregamento de dados
# =============================================================================

def load_features(feature_folder: str, class_groups: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    Carrega features e rótulos de cada classe a partir de arquivos .npy.

    Args:
        feature_folder: Pasta contendo os arquivos de features do modelo.
        class_groups:   Dicionário {nome_da_classe: label (0 ou 1)}.

    Returns:
        X: Array de features (n_samples, n_features).
        y: Array de rótulos (n_samples,).
    """
    X, y = [], []
    folder_name = os.path.basename(feature_folder)

    for class_name, label in class_groups.items():
        feat_path  = os.path.join(feature_folder, f"{class_name}_features_{folder_name}.npy")
        label_path = os.path.join(feature_folder, f"{class_name}_labels_{folder_name}.npy")

        if not (os.path.exists(feat_path) and os.path.exists(label_path)):
            print(f"  [AVISO] Arquivos não encontrados para classe '{class_name}'. Pulando.")
            continue

        features = np.load(feat_path)
        labels   = np.load(label_path)
        print(f"  Carregado {len(features)} amostras da classe '{class_name}' (label={label})")
        X.extend(features)
        y.extend([label] * len(features))

    return np.array(X), np.array(y)


# =============================================================================
# Normalização
# =============================================================================

def fit_normalizer(X_train: np.ndarray) -> tuple:
    """
    Ajusta os parâmetros de normalização Z-score + MinMax no conjunto de treino.

    Returns:
        mean, std, scaler  — a serem aplicados em qualquer split subsequente.
    """
    mean   = X_train.mean(axis=0)
    std    = X_train.std(axis=0) + 1e-8
    X_z    = (X_train - mean) / std
    scaler = MinMaxScaler().fit(X_z)
    return mean, std, scaler


def apply_normalizer(X: np.ndarray, mean: np.ndarray, std: np.ndarray, scaler: MinMaxScaler) -> np.ndarray:
    """Aplica normalização Z-score + MinMax usando parâmetros já ajustados."""
    return scaler.transform((X - mean) / std)


# =============================================================================
# Balanceamento por K-Means
# =============================================================================

def balance_with_kmeans(
    X: np.ndarray,
    y: np.ndarray,
    max_clusters: int = 10,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sub-amostra as classes majoritárias usando K-Means para preservar
    a distribuição interna de cada cluster.

    Args:
        X:            Features.
        y:            Rótulos.
        max_clusters: Número máximo de clusters por classe.
        random_state: Semente aleatória.

    Returns:
        X_bal, y_bal: Dados balanceados.
    """
    print("  Aplicando balanceamento K-Means...")
    rng = np.random.default_rng(random_state)

    unique_classes, class_counts = np.unique(y, return_counts=True)
    target = class_counts.min()

    X_out, y_out = [], []

    for cls, n_samples in zip(unique_classes, class_counts):
        X_cls = X[y == cls]
        y_cls = y[y == cls]

        if n_samples <= target:
            X_out.append(X_cls)
            y_out.append(y_cls)
            continue

        n_clusters = min(max_clusters, int(np.sqrt(n_samples)), max(2, n_samples // 4))
        kmeans     = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        cluster_labels = kmeans.fit_predict(X_cls)
        centers    = kmeans.cluster_centers_

        cluster_sizes = np.bincount(cluster_labels)
        quota = np.floor(cluster_sizes / cluster_sizes.sum() * target).astype(int)

        selected = []
        for c in range(n_clusters):
            idx = np.where(cluster_labels == c)[0]
            k   = min(quota[c], len(idx))
            if k == 0:
                continue
            dist   = np.linalg.norm(X_cls[idx] - centers[c], axis=1)
            chosen = idx[np.argsort(dist)[:k]]
            selected.extend(chosen)

        selected = np.array(selected)
        if len(selected) < target:
            remaining = np.setdiff1d(np.arange(n_samples), selected)
            extra     = rng.choice(remaining, target - len(selected), replace=False)
            selected  = np.concatenate([selected, extra])
        elif len(selected) > target:
            selected = rng.choice(selected, target, replace=False)

        X_out.append(X_cls[selected])
        y_out.append(y_cls[selected])

    return np.vstack(X_out), np.hstack(y_out)


# =============================================================================
# Métricas
# =============================================================================

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict:
    """
    Calcula o conjunto completo de métricas de classificação binária.

    Args:
        y_true:  Rótulos verdadeiros.
        y_pred:  Predições do modelo.
        y_proba: Probabilidade da classe positiva.

    Returns:
        Dicionário com todas as métricas.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    sensitivity  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity  = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    bacc         = 0.5 * (sensitivity + specificity)

    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc     = auc(fpr, tpr)

    logloss = (
        log_loss(y_true, y_proba)
        if not np.all(y_proba == 0)
        else np.nan
    )

    return {
        "Accuracy":         accuracy_score(y_true, y_pred),
        "Balanced_Accuracy": bacc,
        "Precision":        precision_score(y_true, y_pred, zero_division=0),
        "Recall":           recall_score(y_true, y_pred, zero_division=0),
        "Specificity":      specificity,
        "F1_Score":         f1_score(y_true, y_pred, zero_division=0),
        "MCC":              matthews_corrcoef(y_true, y_pred),
        "Cohen_Kappa":      cohen_kappa_score(y_true, y_pred),
        "AUC":              roc_auc,
        "Log_Loss":         logloss,
        "FPR":              fpr,
        "TPR":              tpr,
    }


# =============================================================================
# Visualizações
# =============================================================================

def plot_roc_curve(
    fold_curves: list[dict],
    clf_name: str,
    model: str,
    save_path: str,
) -> None:
    """
    Plota a curva ROC média com banda de ±1 desvio padrão.

    Args:
        fold_curves: Lista de dicts com chaves 'fpr', 'tpr', 'auc' por fold.
        clf_name:    Nome do classificador.
        model:       Nome do modelo de features.
        save_path:   Pasta de destino da imagem.
    """
    mean_fpr = np.linspace(0, 1, 100)
    tprs, aucs = [], []

    plt.figure(figsize=(8, 6))

    for i, curve in enumerate(fold_curves):
        interp_tpr    = np.interp(mean_fpr, curve["fpr"], curve["tpr"])
        interp_tpr[0] = 0.0
        tprs.append(interp_tpr)
        aucs.append(curve["auc"])
        plt.plot(curve["fpr"], curve["tpr"], lw=1, alpha=0.3,
                 label=f"Fold {i + 1} (AUC = {curve['auc']:.2f})")

    mean_tpr      = np.mean(tprs, axis=0)
    mean_tpr[-1]  = 1.0
    mean_auc      = auc(mean_fpr, mean_tpr)
    std_auc       = np.std(aucs)
    std_tpr       = np.std(tprs, axis=0)

    plt.plot(mean_fpr, mean_tpr, color="b", lw=2, alpha=0.8,
             label=f"Mean ROC (AUC = {mean_auc:.2f} ± {std_auc:.2f})")
    plt.fill_between(mean_fpr,
                     np.maximum(mean_tpr - std_tpr, 0),
                     np.minimum(mean_tpr + std_tpr, 1),
                     color="grey", alpha=0.2, label="± 1 STD")
    plt.plot([0, 1], [0, 1], linestyle="--", lw=2, color="r", alpha=0.8, label="Chance")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"Mean ROC — {clf_name} ({model})")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f"roc_curve_{clf_name}.png"))
    plt.close()


def plot_confusion_matrix(
    cm: np.ndarray,
    clf_name: str,
    model: str,
    save_path: str,
    suffix: str = "TEST",
) -> None:
    """Plota e salva uma matriz de confusão."""
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")

    ax.set_xticks([0, 1]);  ax.set_xticklabels(["Pred 0", "Pred 1"])
    ax.set_yticks([0, 1]);  ax.set_yticklabels(["True 0", "True 1"])
    ax.set_title(f"Confusion Matrix — {clf_name} ({model}) [{suffix}]")

    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f"confusion_matrix_{suffix}_{clf_name}.png"))
    plt.close()


# =============================================================================
# Cross-validation
# =============================================================================

def run_cross_validation(
    X_trainval: np.ndarray,
    y_trainval: np.ndarray,
    clf_proto,
    clf_name: str,
    model: str,
    save_path: str,
) -> None:
    """
    Executa 5-fold stratified cross-validation para um classificador e
    salva as métricas e a curva ROC média.
    """
    skf        = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_metrics    = []
    fold_roc_curves = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_trainval, y_trainval)):
        print(f"    Fold {fold_idx + 1}/{N_FOLDS}...")

        X_tr, X_val = X_trainval[train_idx], X_trainval[val_idx]
        y_tr, y_val = y_trainval[train_idx], y_trainval[val_idx]

        # Normalização fit somente no treino do fold
        mean, std, scaler = fit_normalizer(X_tr)
        X_tr  = apply_normalizer(X_tr,  mean, std, scaler)
        X_val = apply_normalizer(X_val, mean, std, scaler)

        if USE_BALANCAMENTO:
            X_tr, y_tr = balance_with_kmeans(X_tr, y_tr)

        # Treino
        clf = clf_proto.__class__(**clf_proto.get_params())
        clf.fit(X_tr, y_tr)

        # Predição
        y_pred  = clf.predict(X_val)
        y_proba = (
            np.clip(clf.predict_proba(X_val)[:, 1], 1e-6, 1 - 1e-6)
            if hasattr(clf, "predict_proba")
            else np.zeros_like(y_pred, dtype=float)
        )

        metrics = compute_metrics(y_val, y_pred, y_proba)
        fold_metrics.append({k: v for k, v in metrics.items() if k not in ("FPR", "TPR")})
        fold_roc_curves.append({"fpr": metrics["FPR"], "tpr": metrics["TPR"], "auc": metrics["AUC"]})

    # Curva ROC média
    plot_roc_curve(fold_roc_curves, clf_name, model, save_path)

    # DataFrame com métricas por fold
    df_folds = pd.DataFrame(fold_metrics)
    df_folds.insert(0, "Fold", range(1, N_FOLDS + 1))
    df_folds.to_csv(os.path.join(save_path, f"cv_folds_{clf_name}.csv"), index=False)

    # Resumo em texto
    summary_path = os.path.join(save_path, f"cv_summary_{clf_name}.txt")
    with open(summary_path, "w") as f:
        f.write(f"Cross-Validation Summary — {clf_name} ({model})\n")
        f.write("=" * 50 + "\n")
        for col in df_folds.columns[1:]:
            vals = df_folds[col].dropna()
            f.write(f"{col:25s}: {vals.mean():.4f} ± {vals.std():.4f}\n")

    print(f"    CV concluído. Resultados salvos em: {save_path}")


# =============================================================================
# Avaliação final no conjunto de teste
# =============================================================================

def run_test_evaluation(
    X_trainval: np.ndarray,
    y_trainval: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    clf_proto,
    clf_name: str,
    model: str,
    save_path: str,
) -> None:
    """
    Treina com todo o conjunto treino+val (normalizado), avalia no teste
    e salva a matriz de confusão e as métricas.
    """
    mean, std, scaler = fit_normalizer(X_trainval)
    X_tr_norm   = apply_normalizer(X_trainval, mean, std, scaler)
    X_test_norm = apply_normalizer(X_test,     mean, std, scaler)

    y_tr = y_trainval
    if USE_BALANCAMENTO:
        X_tr_norm, y_tr = balance_with_kmeans(X_tr_norm, y_tr)

    clf = clf_proto.__class__(**clf_proto.get_params())
    clf.fit(X_tr_norm, y_tr)

    y_pred  = clf.predict(X_test_norm)
    y_proba = (
        np.clip(clf.predict_proba(X_test_norm)[:, 1], 1e-6, 1 - 1e-6)
        if hasattr(clf, "predict_proba")
        else np.zeros_like(y_pred, dtype=float)
    )

    metrics = compute_metrics(y_test, y_pred, y_proba)
    scalar_metrics = {k: v for k, v in metrics.items() if k not in ("FPR", "TPR")}

    print(f"\n  Teste — {clf_name} ({model}):")
    for k, v in scalar_metrics.items():
        print(f"    {k:25s}: {v:.4f}")

    # Salva métricas
    pd.DataFrame([scalar_metrics]).to_csv(
        os.path.join(save_path, f"test_metrics_{clf_name}.csv"), index=False
    )

    # Matriz de confusão
    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm, clf_name, model, save_path)


# =============================================================================
# Pipeline principal
# =============================================================================

def get_experiment_folders(root: str) -> list[str]:
    return [
        os.path.join(root, d)
        for d in os.listdir(root)
        if os.path.isdir(os.path.join(root, d))
    ]


def main() -> None:
    experiment_folders = get_experiment_folders(EXPERIMENTS_ROOT)

    for exp_path in experiment_folders:
        exp_name = os.path.basename(exp_path)

        if exp_name not in EXPERIMENT_CLASSES:
            print(f"\n[AVISO] Sem configuração para '{exp_name}'. Pulando.")
            continue

        classe_1, classe_0 = EXPERIMENT_CLASSES[exp_name]
        class_groups = {cls: 1 for cls in classe_1}
        class_groups.update({cls: 0 for cls in classe_0})

        print(f"\n{'=' * 60}")
        print(f"Experimento : {exp_name}")
        print(f"Classe 1    : {classe_1}")
        print(f"Classe 0    : {classe_0}")
        print(f"{'=' * 60}")

        for model in MODELS:
            feature_folder = os.path.join(FEATURE_BASE_FOLDER, model)
            save_path = os.path.join(exp_path, model, "resultados-unbalanced")
            os.makedirs(save_path, exist_ok=True)

            print(f"\n[Modelo: {model}] Carregando features de: {feature_folder}")
            X, y = load_features(feature_folder, class_groups)

            if X.size == 0:
                print(f"  [AVISO] Nenhum dado encontrado para {model}. Pulando.")
                continue

            # Split treino+val / teste
            X_trainval, X_test, y_trainval, y_test = train_test_split(
                X, y,
                test_size=TEST_SIZE,
                stratify=y,
                random_state=RANDOM_STATE,
            )
            print(f"  Treino+Val: {X_trainval.shape} | Teste: {X_test.shape}")

            # Cross-validation e avaliação final para cada classificador
            for clf_name, clf_proto in CLASSIFIERS.items():
                print(f"\n  [Classificador: {clf_name}]")
                run_cross_validation(X_trainval, y_trainval, clf_proto, clf_name, model, save_path)
                run_test_evaluation(X_trainval, y_trainval, X_test, y_test, clf_proto, clf_name, model, save_path)

    print("\n✅ Pipeline concluído! Resultados salvos para todos os experimentos.")


if __name__ == "__main__":
    main()