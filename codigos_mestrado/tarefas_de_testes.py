import numpy as np
import os
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
# from tensorflow.keras.applications import InceptionResNetV2
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    matthews_corrcoef, cohen_kappa_score,
    log_loss, accuracy_score, confusion_matrix,
    roc_curve, auc
)
import matplotlib.pyplot as plt

# ========== Configurações ==========
USE_BALANCAMENTO = True

feature_base_folder = "/home/vitorgabriel/Mestrado/skin_cancer_detection/all_features_fluo/"
EXPERIMENTS_ROOT = "/home/vitorgabriel/Mestrado/skin_cancer_detection/experimentos_alt/"
experiment_folders = [
    os.path.join(EXPERIMENTS_ROOT, d)
    for d in os.listdir(EXPERIMENTS_ROOT)
    if os.path.isdir(os.path.join(EXPERIMENTS_ROOT, d))
]

models = ["swin"]
models = ["swin", "vit", "tnt", "deit", "cait", "dino"]

# classe_1 = ["CCE", "BCC"]
# classe_0 = ["SEK", "NEV", "ACK", "MEL"]

EXPERIMENT_CLASSES = {

 # Combinações 1x1
    "1 - melanoma x nev": (["MEL"], ["NEV"]),
    "2 - melanoma x sek": (["MEL"], ["SEK"]),
    "3 - melanoma x ack": (["MEL"], ["ACK"]),
    "4 - melanoma x bcc": (["MEL"], ["BCC"]),
    "5 - melanoma x cce": (["MEL"], ["CCE"]),

    # Combinações 1x2
    "6 - melanoma x nev_sek": (["MEL"], ["NEV", "SEK"]),
    "7 - melanoma x nev_ack": (["MEL"], ["NEV", "ACK"]),
    "8 - melanoma x nev_bcc": (["MEL"], ["NEV", "BCC"]),
    "9 - melanoma x nev_cce": (["MEL"], ["NEV", "CCE"]),

    "10 - melanoma x sek_ack": (["MEL"], ["SEK", "ACK"]),
    "11 - melanoma x sek_bcc": (["MEL"], ["SEK", "BCC"]),
    "12 - melanoma x sek_cce": (["MEL"], ["SEK", "CCE"]),

    "13 - melanoma x ack_bcc": (["MEL"], ["ACK", "BCC"]),
    "14 - melanoma x ack_cce": (["MEL"], ["ACK", "CCE"]),

    "15 - melanoma x bcc_cce": (["MEL"], ["BCC", "CCE"]),

    # Combinações 1x3
    "16 - melanoma x nev_sek_ack": (["MEL"], ["NEV", "SEK", "ACK"]),
    "17 - melanoma x nev_sek_bcc": (["MEL"], ["NEV", "SEK", "BCC"]),
    "18 - melanoma x nev_sek_cce": (["MEL"], ["NEV", "SEK", "CCE"]),

    "19 - melanoma x nev_ack_bcc": (["MEL"], ["NEV", "ACK", "BCC"]),
    "20 - melanoma x nev_ack_cce": (["MEL"], ["NEV", "ACK", "CCE"]),

    "21 - melanoma x nev_bcc_cce": (["MEL"], ["NEV", "BCC", "CCE"]),

    "22 - melanoma x sek_ack_bcc": (["MEL"], ["SEK", "ACK", "BCC"]),
    "23 - melanoma x sek_ack_cce": (["MEL"], ["SEK", "ACK", "CCE"]),

    "24 - melanoma x sek_bcc_cce": (["MEL"], ["SEK", "BCC", "CCE"]),

    "25 - melanoma x ack_bcc_cce": (["MEL"], ["ACK", "BCC", "CCE"]),

    # Combinações 1x4
    "26 - melanoma x nev_sek_ack_bcc": (
        ["MEL"],
        ["NEV", "SEK", "ACK", "BCC"]
    ),

    "27 - melanoma x nev_sek_ack_cce": (
        ["MEL"],
        ["NEV", "SEK", "ACK", "CCE"]
    ),

    "28 - melanoma x nev_sek_bcc_cce": (
        ["MEL"],
        ["NEV", "SEK", "BCC", "CCE"]
    ),

    "29 - melanoma x nev_ack_bcc_cce": (
        ["MEL"],
        ["NEV", "ACK", "BCC", "CCE"]
    ),

    "30 - melanoma x sek_ack_bcc_cce": (
        ["MEL"],
        ["SEK", "ACK", "BCC", "CCE"]
    ),

    "31 - melanoma x all": (
        ["MEL"],
        ["NEV", "SEK", "ACK", "BCC", "CCE"] 
    ),    
}

# ========== Funções Auxiliares ==========    
def load_data(feature_folder, class_groups):
    X, y = [], []
    for class_name, label in class_groups.items():
        feature_file = os.path.join(feature_folder, f"{class_name}_features_{os.path.basename(feature_folder)}.npy")
        label_file = os.path.join(feature_folder, f"{class_name}_labels_{os.path.basename(feature_folder)}.npy")

        if os.path.exists(feature_file) and os.path.exists(label_file):
            features = np.load(feature_file)
            labels = np.load(label_file)
            print(f"Carregado {len(features)} imagens da classe {class_name} ({label})")
            y.extend([label] * len(features))
            X.extend(features)
    return np.array(X), np.array(y)


def normalize_z_max(X, scaler=None):
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0) + 1e-8
    X = (X - mean) / std
    if scaler is None:
        scaler = MinMaxScaler()
        X = scaler.fit_transform(X)
    else:
        X = scaler.transform(X)
    return X, scaler


def balance_with_kmeans(
    X,
    y,
    max_clusters=10,
    random_state=42
):

    unique_classes, class_counts = np.unique(y, return_counts=True)
    target = class_counts.min()

    print("Aplicando K-means...")
    rng = np.random.default_rng(random_state)

    X_out = []
    y_out = []

    for cls, n_samples in zip(unique_classes, class_counts):

        X_class = X[y == cls]
        y_class = y[y == cls]

        if n_samples <= target:
            X_out.append(X_class)
            y_out.append(y_class)
            continue

        n_clusters = min(
            max_clusters,
            int(np.sqrt(n_samples)),
            max(2, n_samples // 4)
        )

        kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            n_init=10
        )

        labels = kmeans.fit_predict(X_class)
        centers = kmeans.cluster_centers_

        cluster_sizes = np.bincount(labels)

        quota = np.floor(
            cluster_sizes / cluster_sizes.sum() * target
        ).astype(int)

        selected = []

        for c in range(n_clusters):
            idx = np.where(labels == c)[0]

            if len(idx) == 0:
                continue

            k = min(quota[c], len(idx))
            if k == 0:
                continue

            centroid = centers[c]

            dist = np.linalg.norm(X_class[idx] - centroid, axis=1)
            chosen = idx[np.argsort(dist)[:k]]

            selected.extend(chosen)


        selected = np.array(selected)
        if len(selected) < target:
            remaining = np.setdiff1d(np.arange(n_samples), selected)
            extra = rng.choice(
                remaining,
                target - len(selected),
                replace=False
            )
            selected = np.concatenate([selected, extra])

        elif len(selected) > target:
            selected = rng.choice(selected, target, replace=False)

        X_out.append(X_class[selected])
        y_out.append(y_class[selected])

    return np.vstack(X_out), np.hstack(y_out)

# ========== Execução Principal ==========

def normalize_apply(X, mean, std, scaler):
    X = (X - mean) / std
    return scaler.transform(X)

for experiment_path in experiment_folders:
    exp_name = os.path.basename(experiment_path)

    if exp_name not in EXPERIMENT_CLASSES:
        print(f"⚠️ Classes não definidas para {exp_name}. Pulando.")
        continue

    classe_1, classe_0 = EXPERIMENT_CLASSES[exp_name]

    class_groups = {cls: 1 for cls in classe_1}
    class_groups.update({cls: 0 for cls in classe_0})

    print(f"\n==============================")
    print(f"Experimento: {exp_name}")
    print(f"Classe 1: {classe_1}")
    print(f"Classe 0: {classe_0}")
    print(f"==============================")

    class_groups = {cls: 1 for cls in classe_1}
    class_groups.update({cls: 0 for cls in classe_0})
 
    for model in models:
        feature_folder = os.path.join(feature_base_folder, model)
        save_path = os.path.join(experiment_path, model, "blanced")
        os.makedirs(save_path, exist_ok=True)

        print(f"\nCarregando características de: {feature_folder}")
        X, y = load_data(feature_folder, class_groups)
        if X.size == 0 or y.size == 0:
            print(f"Aviso: Nenhum dado encontrado para o modelo {model}. Pulando para o próximo.")
            continue

        # --- Dividir 80% treino+validação e 20% teste (isolado) ---
        X_trainval, X_test, y_trainval, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
        print(f"Tamanho treino+validação: {X_trainval.shape}, Tamanho teste: {X_test.shape}")

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        classifiers = {
             "SVM": SVC(probability=True, random_state=42),
             "KNN": KNeighborsClassifier(),
             "MLP": MLPClassifier()
        }

        for clf_name, clf_proto in classifiers.items():
            print(f"\nAvaliando {clf_name} com cross-validation para {model}...")

            accuracies, baccs, aucs = [], [], []

            tprs = []
            aucs_roc = []
            mean_fpr = np.linspace(0, 1, 100)

            plt.figure(figsize=(8, 6))

            precisions, recalls, specificities = [], [], []
            f1s, mccs, kappas, loglosses = [], [], [], []

            for fold_idx, (train_index, val_index) in enumerate(skf.split(X_trainval, y_trainval)):
                print(f"  Fold {fold_idx + 1}/5...")

                X_train_fold, X_val_fold = X_trainval[train_index], X_trainval[val_index]
                y_train_fold, y_val_fold = y_trainval[train_index], y_trainval[val_index]

                # Normalização no treino, aplicar no val
                mean = np.mean(X_train_fold, axis=0)
                std = np.std(X_train_fold, axis=0) + 1e-8

                # Z-score
                X_train_z = (X_train_fold - mean) / std
                X_val_z = (X_val_fold - mean) / std

                # MinMax SOMENTE no treino
                scaler = MinMaxScaler()
                X_train_fold = scaler.fit_transform(X_train_z)
                X_val_fold = scaler.transform(X_val_z)

                # Balanceamento apenas no treino
                if USE_BALANCAMENTO:
                    X_train_fold, y_train_fold = balance_with_kmeans(X_train_fold, y_train_fold)

                clf = clf_proto.__class__(**clf_proto.get_params())
                clf.fit(X_train_fold, y_train_fold)

                y_pred = clf.predict(X_val_fold)
                y_proba = clf.predict_proba(X_val_fold)[:, 1] if hasattr(clf, "predict_proba") else np.zeros_like(y_pred)
                y_proba = np.clip(y_proba, 1e-6, 1 - 1e-6)


                fpr, tpr, _ = roc_curve(y_val_fold, y_proba)
                roc_auc = auc(fpr, tpr)

                plt.plot(fpr, tpr, lw=1, alpha=0.3, label=f"Fold {fold_idx + 1} (AUC = {roc_auc:.2f})")

                interp_tpr = np.interp(mean_fpr, fpr, tpr)
                interp_tpr[0] = 0.0
                tprs.append(interp_tpr)
                aucs_roc.append(roc_auc)

                tn, fp, fn, tp = confusion_matrix(y_val_fold, y_pred).ravel()

                accuracy = accuracy_score(y_val_fold, y_pred)
                bacc = 0.5 * ((tp / (tp + fn)) + (tn / (tn + fp)))

                precision = precision_score(y_val_fold, y_pred, zero_division=0)
                recall = recall_score(y_val_fold, y_pred, zero_division=0)
                specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
                f1 = f1_score(y_val_fold, y_pred, zero_division=0)
                mcc = matthews_corrcoef(y_val_fold, y_pred)
                kappa = cohen_kappa_score(y_val_fold, y_pred)
                logloss = log_loss(y_val_fold, y_proba) if not np.all(y_proba == 0) else np.nan

                accuracies.append(accuracy)
                baccs.append(bacc)
                aucs.append(roc_auc)
                precisions.append(precision)
                recalls.append(recall)
                specificities.append(specificity)
                f1s.append(f1)
                mccs.append(mcc)
                kappas.append(kappa)
                loglosses.append(logloss)

            
            mean_tpr = np.mean(tprs, axis=0)
            mean_tpr[-1] = 1.0
            mean_auc = auc(mean_fpr, mean_tpr)
            std_auc = np.std(aucs_roc)

            plt.plot(
                mean_fpr,
                mean_tpr,
                color="b",
                label=r"Mean ROC Curve (AUC = %0.2f ± %0.2f)" % (mean_auc, std_auc),
                lw=2,
                alpha=0.8,
            )

            std_tpr = np.std(tprs, axis=0)
            tpr_upper = np.minimum(mean_tpr + std_tpr, 1)
            tpr_lower = np.maximum(mean_tpr - std_tpr, 0)

            plt.fill_between(
                mean_fpr,
                tpr_lower,
                tpr_upper,
                color="grey",
                alpha=0.2,
                label=r"± 1 STD",
            )

            plt.plot([0, 1], [0, 1], linestyle="--", lw=2, color="r", label="Chance", alpha=0.8)

            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title(f"Mean ROC - {clf_name} ({model})")
            plt.legend(loc="lower right")
            plt.savefig(os.path.join(save_path, f"roc_curve_media_{clf_name}.png"))
            plt.close()
            
            avg_accuracy = np.mean(accuracies)
            avg_bacc = np.mean(baccs)
            avg_auc = np.mean(aucs)

            with open(os.path.join(save_path, f"relatorio_cv_{clf_name}.txt"), "w") as f:
                f.write(f"Cross-Validation Results ({clf_name} - {model}):\n")
                f.write(f"Mean accuracy: {avg_accuracy:.4f}\n")
                f.write(f"Mean Balanced Accuracy: {avg_bacc:.4f}\n")
                f.write(f"Mean AUC-ROC: {avg_auc:.4f}\n")

            df_folds = pd.DataFrame({
                'Fold': [1, 2, 3, 4, 5],
                'Accuracy': accuracies,
                'Balanced_Accuracy': baccs,
                'AUC': aucs,
                'Precision': precisions,
                'Recall': recalls,
                'Specificity': specificities,
                'F1_Score': f1s,
                'MCC': mccs,
                'Cohen_Kappa': kappas,
                'Log_Loss': loglosses
            })
            df_folds.to_csv(os.path.join(save_path, f"resultados_folds_{clf_name}.csv"), index=False)

        
        print(f"\nAvaliação final no conjunto de TESTE (20%) para {model}")
        
        mean = np.mean(X_trainval, axis=0)
        std = np.std(X_trainval, axis=0) + 1e-8

        X_trainval_z = (X_trainval - mean) / std
        X_test_z = (X_test - mean) / std

        scaler_final = MinMaxScaler()
        X_trainval_norm = scaler_final.fit_transform(X_trainval_z)
        X_test_norm = scaler_final.transform(X_test_z)

        if USE_BALANCAMENTO:
            X_trainval_norm, y_trainval_bal = balance_with_kmeans(X_trainval_norm, y_trainval)
        else:
            y_trainval_bal = y_trainval

        for clf_name, clf_proto in classifiers.items():
            clf_final = clf_proto.__class__(**clf_proto.get_params())
            clf_final.fit(X_trainval_norm, y_trainval_bal)

            y_test_pred = clf_final.predict(X_test_norm)
            y_test_proba = clf_final.predict_proba(X_test_norm)[:, 1] if hasattr(clf_final, "predict_proba") else np.zeros_like(y_test_pred)

            print(f"\nResultados no TESTE para {clf_name} - {model}:")
            print(f"Acurácia: {accuracy_score(y_test, y_test_pred):.4f}")
            print(f"AUC: {auc(*roc_curve(y_test, y_test_proba)[:2]):.4f}")
            print(f"Balanced Accuracy: {0.5 * (np.sum((y_test_pred == y_test) & (y_test == 1)) / np.sum(y_test == 1) + np.sum((y_test_pred == y_test) & (y_test == 0)) / np.sum(y_test == 0)):.4f}")

            cm = confusion_matrix(y_test, y_test_pred)

            plt.figure(figsize=(4, 4))
            plt.imshow(cm, cmap="Blues")
            plt.colorbar()

            for i in range(2):
                for j in range(2):
                    plt.text(
                        j, i, cm[i, j],
                        ha="center", va="center", color="black"
                    )

            plt.xticks([0, 1], ["Pred 0", "Pred 1"])
            plt.yticks([0, 1], ["True 0", "True 1"])
            plt.title(f"Confusion Matrix - {clf_name} ({model})")

            plt.tight_layout()
            plt.savefig(
                os.path.join(
                    save_path,
                    f"confusion_matrix_TEST_{clf_name}.png"
                )
            )
            plt.close()

    print("\n✅ Treinamento, curvas ROC e resultados dos folds salvos para todos os modelos!")
 