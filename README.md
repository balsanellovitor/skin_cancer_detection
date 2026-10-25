# Detecção de câncer de pele — experimentos de mestrado

Classificação de lesões de pele (dataset fluorescente FLUO-SC: ACK, BCC, CCE, MEL, NEV, SEK)
a partir de features extraídas por backbones (swin, vit, tnt, deit, cait, dino) e classificadas
com SVM, KNN e MLP, com e sem balanceamento por K-Means.

## Estrutura

```
codigos_mestrado/
  classificador.py      # classificador binário OFICIAL (único usado na dissertação)
  extracao/             # extratores de features (um por família de backbone)
  extrator.py           # extrator antigo (mantido)
  features/<modelo>/    # features .npy por classe          [fora do git]
  imagens/<CLASSE>/     # imagens originais                 [fora do git]
  modelos/              # pesos (DermFoundation, 2 GB)      [fora do git]
  PanDerm/              # código de terceiros               [fora do git]
experimentos/           # resultados (E01_binario/…)        [fora do git]
arquivo/                # versões antigas e few-shot; nada foi apagado (código versionado; resultados e .git antigo fora do git)
DUES/ experimentos_alt/ experimentos_desbalanceamento/ feature_viz/   # a classificar (ver PLANO)
friedman.py, pesquisa.py, teste_de_friedman/, comparacao_estado_da_arte/
```

## Como rodar o classificador binário

1. Ambiente: `pip install -r requirements.txt`.
2. Features: `codigos_mestrado/features/<modelo>/<CLASSE>_features_<modelo>.npy` (e `_labels_`).
3. Em `classificador.py` ajuste `USE_BALANCAMENTO` (True/False) e as tarefas ativas em
   `EXPERIMENT_CLASSES` (hoje só 6 e 7; as demais estão comentadas).
4. `python codigos_mestrado/classificador.py`
   Saída: `experimentos/E01_binario/<tarefa>/<modelo>/resultados-{balanced,unbalanced}/`.

Os caminhos ainda são absolutos no topo de cada script (próximo passo: `config.py`).

## Documentos
- `REGISTRO_EXPERIMENTOS.md` — qual script gerou cada pasta de resultados.
- `PLANO_DE_ORGANIZACAO.md` — diagnóstico, decisões e pendências da reorganização.
