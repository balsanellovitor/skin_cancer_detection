import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # acha config.py
from config import E01_DIR
import os
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare
import scikit_posthocs as sp
import matplotlib.pyplot as plt

# Tarefa e subpasta lidas (o classificador.py gera resultados-balanced/-unbalanced nas tarefas 6 e 7)
TAREFA = "6 - seborreic_keratosis x melanoma"
SUBPASTA = "resultados-balanced"
base_path = str(E01_DIR / TAREFA)

modelos = ["SVM", "KNN", "MLP"]
arquiteturas = sorted(d for d in os.listdir(base_path)
                       if os.path.isdir(os.path.join(base_path, d)) and not d.startswith("--"))  # "--" = versões antigas

colunas = [] 
folds_data = [[] for _ in range(5)]


for arq in arquiteturas:
    arq_path = os.path.join(base_path, arq, SUBPASTA)
    
    for modelo in modelos:
        nome_coluna = f"{modelo}_{arq}"
        colunas.append(nome_coluna)

        file_name = f"resultados_folds_{modelo}.csv"
        csv_path = os.path.join(arq_path, file_name)

        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            aucs = df["AUC"].values

            if len(aucs) != 5:
                raise ValueError(f"A coluna 'AUC' em {csv_path} não tem 5 valores (folds)")

            for i in range(5):
                folds_data[i].append(aucs[i])
        else:
            raise FileNotFoundError(f"Arquivo não encontrado: {csv_path}")

dados = pd.DataFrame(folds_data, columns=colunas)

stat, p = friedmanchisquare(*[dados[col] for col in dados.columns])

print(f"\nEstatística de Friedman: {stat:.4f}")
print(f"Valor-p: {p:.4f}")

nemenyi = sp.posthoc_nemenyi_friedman(dados.values)
nemenyi.index = dados.columns
nemenyi.columns = dados.columns
print("\nResultado do Nemenyi:\n", nemenyi.round(4))

plt.figure(figsize=(12, 3))
mean_ranks = dados.rank(axis=1, ascending=False).mean()
print(mean_ranks.sort_values())