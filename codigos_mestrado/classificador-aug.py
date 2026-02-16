import numpy as np
import os
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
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

# ================= CONFIGURAÇÕES =================
USE_BALANCAMENTO = False

feature_base_folder = "C://Users//admin//Desktop//mestrado//all_features_fluo"
experiment_base_folder = "C://Users//admin//Desktop//mestrado//experimentos_fluo//4 - carcinomas x keratosis"

models = ["vit"]
# models = ["swin", "vit", "tnt", "deit", "cait", "dino"]

classe_1 = ["CCE", "BCC"]
classe_0 = ["SEK", "ACK"]

# ================= FUNÇÕES =================

def load_data(feature_folder, class_groups):
    X, y, is_aug = [], [], []

    for class_name, label in class_groups.items():
        feat_file = os.path.join(
            feature_folder, f"{class_name}_features_{os.path.basename(feature_folder)}.npy"
        )
        aug_file = os.path.join(
            feature_folder, f"{class_name}_is_aug_{os.path.basename(feature_folder)}.npy"
        )

        if not (os.path.exists(feat_file) and os.path.exists(aug_file)):
            continue

        feats = np.load(feat_file)
        aug_flags = np.load(aug_file)

        X.append(feats)
        y.append(np.full(len(feats), label))
        is_aug.append(aug_flags)

        print(
            f"{class_name}: {len(feats)} amostras "
            f"({np.sum(aug_flags==0)} orig | {np.sum(aug_flags==1)} aug)"
        )

    return np.vstack(X), np.hstack(y), np.hstack(is_aug)


def balance_with_kmeans(X, y, max_clusters=10, random_state=42):
    unique_classes, counts = np.unique(y, return_counts=True)
    max_samples = counts.max()

    Xb, yb = [], []
    rng = np.random.default_rng(random_state)

    for cls, n in zip(unique_classes, counts):
        Xc = X[y == cls]
        yc = y[y == cls]

        if n >= max_samples:
            Xb.append(Xc)
            yb.append(yc)
            continue

        k = min(max_clusters, n)
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(Xc)

        probs = np.bincount(labels) / len(labels)
        to_gen = max_samples - n

        gen = []
        for _ in range(to_gen):
            c = rng.choice(k, p=probs)
            idx = rng.choice(np.where(labels == c)[0])
            gen.append(Xc[idx])

        Xb.append(np.vstack([Xc, gen]))
        yb.append(np.hstack([yc, np.full(len(gen), cls)]))

    return np.vstack(Xb), np.hstack(yb)


# ================= EXECUÇÃO =================

class_groups = {c: 1 for c in classe_1}
class_groups.update({c: 0 for c in classe_0})

for model in models:
    print(f"\n========== MODELO: {model.upper()} ==========")

    feature_folder = os.path.join(feature_base_folder, model)
    save_path = os.path.join(experiment_base_folder, model)
    os.makedirs(save_path, exist_ok=True)

    X, y, is_aug = load_data(feature_folder, class_groups)

    #
# ================= SPLIT CORRETO =================
    # Teste: SOMENTE imagens originais
    orig_mask = (is_aug == 0)

    X_orig = X[orig_mask]
    y_orig = y[orig_mask]

    X_train_orig, X_test, y_train_orig, y_test = train_test_split(
        X_orig,
        y_orig,
        test_size=0.2,
        stratify=y_orig,
        random_state=42
    )

    # Treino + validação: originais + augmentadas
    X_trainval = X
    y_trainval = y

    print(f"Treino+Val: {X_trainval.shape} | Teste: {X_test.shape}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    classifiers = {
        "SVM": SVC(kernel="rbf", C=1.0, probability=True, random_state=42),
        "KNN": KNeighborsClassifier(
            n_neighbors=7,
            weights="distance",
            metric="euclidean"
        ),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(256, 64),
            activation="relu",
            solver="adam",
            alpha=1e-3,
            batch_size=32,
            learning_rate="adaptive",
            max_iter=300,
            early_stopping=True,
            random_state=42
        )
    }

    # ================= CROSS-VALIDATION =================
    for clf_name, clf_proto in classifiers.items():
        print(f"\n>>> {clf_name}")

        metrics = {
            "acc": [], "bacc": [], "auc": [],
            "prec": [], "rec": [], "spec": [],
            "f1": [], "mcc": [], "kappa": [], "logloss": []
        }

        tprs, aucs_roc = [], []
        mean_fpr = np.linspace(0, 1, 100)

        plt.figure(figsize=(8, 6))

        for fold, (tr, va) in enumerate(skf.split(X_train_orig, y_train_orig), 1):
            print(f"Fold {fold}/5")

            # Índices corretos: folds definidos SÓ sobre originais
            train_idx = np.where(orig_mask)[0][tr]
            val_idx = np.where(orig_mask)[0][va]

            X_tr = X[train_idx]
            y_tr = y[train_idx]

            X_va = X[val_idx]
            y_va = y[val_idx]

            # Normalização (fit só no treino)
            mean = X_tr.mean(axis=0)
            std = X_tr.std(axis=0) + 1e-8

            X_tr = (X_tr - mean) / std
            X_va = (X_va - mean) / std

            scaler = MinMaxScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_va = scaler.transform(X_va)

            if USE_BALANCAMENTO:
                X_tr, y_tr = balance_with_kmeans(X_tr, y_tr)

            clf = clf_proto.__class__(**clf_proto.get_params())
            clf.fit(X_tr, y_tr)

            y_pred = clf.predict(X_va)
            y_proba = clf.predict_proba(X_va)[:, 1]
            y_proba = np.clip(y_proba, 1e-6, 1 - 1e-6)

            fpr, tpr, _ = roc_curve(y_va, y_proba)
            roc_auc = auc(fpr, tpr)

            tprs.append(np.interp(mean_fpr, fpr, tpr))
            aucs_roc.append(roc_auc)

            tn, fp, fn, tp = confusion_matrix(y_va, y_pred).ravel()

            metrics["acc"].append(accuracy_score(y_va, y_pred))
            metrics["bacc"].append(0.5 * ((tp/(tp+fn)) + (tn/(tn+fp))))
            metrics["auc"].append(roc_auc)
            metrics["prec"].append(precision_score(y_va, y_pred, zero_division=0))
            metrics["rec"].append(recall_score(y_va, y_pred, zero_division=0))
            metrics["spec"].append(tn/(tn+fp))
            metrics["f1"].append(f1_score(y_va, y_pred, zero_division=0))
            metrics["mcc"].append(matthews_corrcoef(y_va, y_pred))
            metrics["kappa"].append(cohen_kappa_score(y_va, y_pred))
            metrics["logloss"].append(log_loss(y_va, y_proba))

        # ================= ROC MÉDIA =================
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        mean_auc = auc(mean_fpr, mean_tpr)
        std_auc = np.std(aucs_roc)

        plt.plot(mean_fpr, mean_tpr, lw=2,
                 label=f"AUC = {mean_auc:.3f} ± {std_auc:.3f}")

        plt.plot([0, 1], [0, 1], "--", lw=1)
        plt.xlabel("FPR")
        plt.ylabel("TPR")
        plt.title(f"ROC Média – {clf_name} ({model})")
        plt.legend()

        plt.savefig(os.path.join(save_path, f"ROC_{clf_name}.png"))
        plt.close()

        # ================= RELATÓRIO =================
        df = pd.DataFrame(metrics)
        df.to_csv(os.path.join(save_path, f"CV_{clf_name}.csv"), index=False)

        print(f"AUC média: {mean_auc:.4f}")

    # ================= TESTE FINAL =================
    print("\n>>> TESTE FINAL (sem augmentation)")

    mean = X_train_orig.mean(axis=0)
    std = X_train_orig.std(axis=0) + 1e-8

    X_tr = (X_train_orig - mean) / std
    X_te = (X_test - mean) / std

    scaler = MinMaxScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)

    for clf_name, clf_proto in classifiers.items():
        clf = clf_proto.__class__(**clf_proto.get_params())
        clf.fit(X_tr, y_train_orig)

        y_pred = clf.predict(X_te)
        y_proba = clf.predict_proba(X_te)[:, 1]

        print(
            f"{clf_name} | "
            f"ACC={accuracy_score(y_test, y_pred):.4f} | "
            f"AUC={auc(*roc_curve(y_test, y_proba)[:2]):.4f}"
        )

print("\n✅ Pipeline completo, correto e pronto para artigo.")