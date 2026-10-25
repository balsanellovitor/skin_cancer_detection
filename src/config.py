"""Caminhos do projeto em um único lugar.

Tudo é calculado a partir da posição deste arquivo, então o projeto pode ser
movido ou clonado em outra máquina sem editar nenhum script.
"""
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent      # .../src
ROOT = CODE_DIR.parent                          # raiz do repositório

# Dados e modelos (fora do git)
FEATURES_DIR = CODE_DIR / "features"            # <modelo>/<CLASSE>_features_<modelo>.npy
IMAGES_DIR = CODE_DIR / "imagens"               # <CLASSE>/FLUO_*.jpg
MODELS_DIR = CODE_DIR / "modelos"               # pesos (DermFoundation, PanDerm)
PANDERM_DIR = ROOT / "arquivo" / "PanDerm"      # código de terceiros (fica no arquivo, fora do git)

# Saídas (fora do git)
EXPERIMENTS_DIR = ROOT / "experimentos"
E01_DIR = EXPERIMENTS_DIR / "E01_binario"       # resultados das tarefas binárias
E03_DIR = EXPERIMENTS_DIR / "E03_desbalanceamento"  # comparação com SMOTE/ADASYN/focal etc.
CUSTO_DIR = CODE_DIR / "custo_computacional_resultados"  # custo dos backbones (artigo)
VIZ_DIR = EXPERIMENTS_DIR / "visualizacao_features"

# Diagramas de diferença crítica usados por analise/combinar_diagramas.py (não versionados)
FRIEDMAN_DIR = EXPERIMENTS_DIR / "figuras_friedman"
