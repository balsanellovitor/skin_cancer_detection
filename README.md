# Detecção de câncer de pele — experimentos de mestrado

Classificação de lesões de pele (dataset fluorescente FLUO-SC: ACK, BCC, CCE, MEL, NEV, SEK)
a partir de features extraídas por backbones (swin, vit, tnt, deit, cait, dino) e classificadas
com SVM, KNN e MLP, com e sem balanceamento por K-Means.

## Estrutura

```
codigos_mestrado/
  config.py             # TODOS os caminhos do projeto (calculados a partir deste arquivo)
  classificador.py      # classificador binário OFICIAL
  extracao/             # extratores de features (um por família de backbone)
  visualizacao/         # visualizar_features.py (UMAP / t-SNE por modelo)
  analise/              # friedman.py, latex_creater.py, image_combiner.py
  features/<modelo>/    # features .npy por classe          [fora do git]
  imagens/<CLASSE>/     # imagens originais                 [fora do git]
  modelos/              # pesos: DermFoundation, PanDerm    [fora do git]
  PanDerm/              # código de terceiros               [fora do git]
experimentos/           # resultados (E01_binario/, visualizacao_features/)   [fora do git]
teste_de_friedman/      # diagramas de diferença crítica
comparacao_estado_da_arte/
arquivo/                # nada foi apagado; ver REGISTRO_EXPERIMENTOS.md
  scripts_antigos/ rascunhos/ fewshot/   # código versionado
  paralelos/ resultados_fewshot/ experimentos_fluo_complex_backup/ logs/ few-shot.git/   # fora do git
```

## Como rodar

1. Ambiente: `pip install -r requirements.txt`.
2. Classificador binário: ajuste `USE_BALANCAMENTO` (True/False) e as tarefas ativas em
   `EXPERIMENT_CLASSES` (hoje só 6 e 7), depois `python codigos_mestrado/classificador.py`.
   Lê `codigos_mestrado/features/` e grava em `experimentos/E01_binario/<tarefa>/<modelo>/resultados-{balanced,unbalanced}/`.
3. Extrair features: `python codigos_mestrado/extracao/<extrator>.py` (grava em `features/<modelo>/`).
4. Visualizar features: `python codigos_mestrado/visualizacao/visualizar_features.py`.
5. Friedman / tabela LaTeX: `python codigos_mestrado/analise/friedman.py` (precisa de `scikit-posthocs`) e `latex_creater.py`.

Os caminhos vêm de `config.py`; nenhum script depende do diretório onde é executado.

## Documentos
- `REGISTRO_EXPERIMENTOS.md` — qual script gerou cada pasta de resultados.
- `PLANO_DE_ORGANIZACAO.md` — diagnóstico, decisões e histórico da reorganização.
