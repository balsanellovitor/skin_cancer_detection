import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_curve, auc
import os

feature_base = "/home/vitorgabriel/Mestrado/skin_cancer_detection/codigos_mestrado/features/swin"

# Carrega MEL e SEK exatamente como o código antigo
X, y = [], []
for cls, label in [("MEL", 1), ("SEK", 0)]:
    fp = os.path.join(feature_base, f"{cls}_features_swin.npy")
    X.extend(np.load(fp)); y.extend([label]*len(np.load(fp)))
X, y = np.array(X), np.array(y)
print(f"Total: {len(X)} amostras — MEL={sum(y==1)}, SEK={sum(y==0)}")

X_tv, X_te, y_tv, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print(f"Treino+Val: {len(X_tv)}, Teste: {len(X_te)}")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
aucs = []
for i, (tr, val) in enumerate(skf.split(X_tv, y_tv)):
    X_tr, X_v = X_tv[tr], X_tv[val]
    y_tr, y_v = y_tv[tr], y_tv[val]
    mean = X_tr.mean(0); std = X_tr.std(0)+1e-8
    X_tr = MinMaxScaler().fit_transform((X_tr-mean)/std)
    X_v  = MinMaxScaler().fit_transform((X_v-mean)/std)
    clf = SVC(probability=True, random_state=42).fit(X_tr, y_tr)
    fpr, tpr, _ = roc_curve(y_v, clf.predict_proba(X_v)[:,1])
    aucs.append(auc(fpr, tpr))
    print(f"Fold {i+1}: AUC={aucs[-1]:.4f}")
print(f"Média AUC: {np.mean(aucs):.4f}")