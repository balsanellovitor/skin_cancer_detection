# Detecção de câncer de pele — experimentos de mestrado

Classificação de lesões de pele (dataset fluorescente FLUO-SC: ACK, BCC, CCE, MEL, NEV, SEK)
a partir de features extraídas por backbones (swin, vit, tnt, deit, cait, dino) e classificadas
com SVM, KNN e MLP, com e sem balanceamento por K-Means.

## Estrutura

```
codigos_mestrado/
  config.py                         # TODOS os caminhos do projeto
  classificador_binario.py          # classificador binário OFICIAL
  comparacao_desbalanceamento.py    # baseline x SMOTE/ADASYN/focal loss (usado pela medição de custo)
  medicao_custo_computacional.py    # custo dos backbones e do pipeline (artigo, Seção IV-E)
  custo_computacional_resultados/   # saídas da medição de custo (versionadas)
  extracao/                         # extrator_{transformers,cnn,biomedclip,dermfoundation,panderm}.py
  visualizacao/visualizar_features.py   # UMAP / t-SNE por modelo
  analise/                          # teste_friedman.py, gerar_tabela_latex.py, combinar_diagramas.py
  features/<modelo>/                # features .npy por classe          [fora do git]
  imagens/<CLASSE>/                 # imagens originais                 [fora do git]
  modelos/                          # pesos: DermFoundation, PanDerm    [fora do git]
  PanDerm/                          # código de terceiros               [fora do git]
experimentos/                       # resultados (E01_binario/, ...)    [fora do git]
figuras/friedman/                   # diagramas de diferença crítica
referencias/estado_da_arte/         # artigos e script de comparação
docs/                               # registro_experimentos.md, plano_organizacao.md
arquivo/                            # nada foi apagado; ver docs/registro_experimentos.md
```

## Convenções
- Arquivos e pastas em `snake_case`, sem acentos, espaços ou hífens (módulos Python importáveis).
- Caminhos só em `codigos_mestrado/config.py`; nenhum script usa caminho absoluto.
- Um script oficial por experimento; versões antigas ficam em `arquivo/` (e no histórico do git).
- Dados, modelos e resultados grandes ficam fora do git (`.gitignore`).

## Como rodar
1. Ambiente: `pip install -r requirements.txt`.
2. Classificador binário: ajuste `USE_BALANCAMENTO` (True/False) e as tarefas ativas em
   `EXPERIMENT_CLASSES` (hoje só 6 e 7), depois `python codigos_mestrado/classificador_binario.py`.
   Lê `codigos_mestrado/features/` e grava em `experimentos/E01_binario/<tarefa>/<modelo>/resultados-{balanced,unbalanced}/`.
3. Extrair features: `python codigos_mestrado/extracao/extrator_<familia>.py` (grava em `features/<modelo>/`).
4. Visualizar features: `python codigos_mestrado/visualizacao/visualizar_features.py`.
5. Friedman / tabela LaTeX: `python codigos_mestrado/analise/teste_friedman.py` (requer `scikit-posthocs`) e `gerar_tabela_latex.py`.
6. Custo computacional: `python codigos_mestrado/medicao_custo_computacional.py --help`.

## Documentos
- `docs/registro_experimentos.md` — qual script gerou cada pasta de resultados.
- `docs/plano_organizacao.md` — diagnóstico, decisões, mapa de renomeações e histórico da reorganização.
