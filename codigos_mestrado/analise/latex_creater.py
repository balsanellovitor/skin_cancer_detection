import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # acha config.py
from config import E01_DIR
import os
import pandas as pd
import numpy as np

# ========= CONFIG =========
BASE_DIR = str(E01_DIR / "7 - melanoma x nev_sek")
SUBPASTA = "resultados-balanced"   # ou "resultados-unbalanced"
MODELS = ["cait", "deit", "dino", "swin", "vit", "tnt"]
CLASSIFIERS = ["SVM", "KNN", "MLP"]

MODEL_NAMES_LATEX = {
    "cait": "CaiT",
    "deit": "Deit",
    "dino": "DINO",
    "swin": "Swin",
    "vit": "Padrão",
    "tnt": "TNT"
}

# ========= COLETA =========
results = {}

for model in MODELS:
    model_path = os.path.join(
        BASE_DIR, model, SUBPASTA
    )
    if not os.path.exists(model_path):
        continue

    for clf in CLASSIFIERS:
        
        csv_path = os.path.join(model_path, f"resultados_folds_{clf}.csv")
        if not os.path.exists(csv_path):
            continue

        df = pd.read_csv(csv_path)
        mean_auc = df["AUC"].mean() * 100

        results.setdefault(clf, {})
        results[clf][MODEL_NAMES_LATEX[model]] = mean_auc

# ========= LATEX =========
vit_order = ["CaiT", "Deit", "DINO", "Swin", "Padrão", "TNT"]

latex = []

best_auc = max(
    val for clf in results.values() for val in clf.values()
)

for clf in CLASSIFIERS:
    row = [clf]
    for vit in vit_order:
        val = results[clf].get(vit, np.nan)
        if np.isnan(val):
            row.append("--")
        elif val == best_auc:
            row.append(f"\\textbf{{{val:.2f}\\%}}")
        else:
            row.append(f"{val:.2f}\\%")

    latex.append(" & ".join(row) + " \\\\")
    latex.append("\\hline")

print("\n".join(latex))
