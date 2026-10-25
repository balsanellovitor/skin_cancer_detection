# Registro de experimentos

Legenda: **[confirmado]** = visto no código/log; **[inferido]** = deduzido da estrutura das pastas, confirmar.

## Dados
| Item | Local | Observação |
|---|---|---|
| Imagens FLUO-SC | `codigos_mestrado/imagens/<CLASSE>` | 1563 imagens (ACK, BCC, CCE, MEL, NEV, SEK) |
| Features | `codigos_mestrado/features/<modelo>/` | 16 backbones; 1563 amostras por modelo [confirmado] |

## Experimentos

| ID | Período | Script | Entrada | Saída | Notas |
|---|---|---|---|---|---|
| E01-oficial | 06/07/2026 | `codigos_mestrado/classificador_binario.py` [confirmado] | features de 6 modelos | `experimentos/E01_binario/{6,7}*/<modelo>/resultados-{balanced,unbalanced}` | Tarefas 6 (SEK x MEL) e 7 (MEL x NEV+SEK). SVM/KNN/MLP, 5-fold CV, balanceamento K-Means "closest". **Único resultado usado na dissertação.** |
| E01-kmeans-ablacao | 25/06–02/07/2026 | `arquivo/scripts_antigos/classificador_kmeans_ablacao.py` [inferido] | idem | `experimentos/E01_binario/{1,2}*/<modelo>/kmeans_*` | 20 pipelines (farthest, medoid, borderline, weighted α×β, alvos 78/100/159). Não usado na dissertação. |
| E01-kmeans-rapido | 02/07/2026 | `arquivo/scripts_antigos/classificador_kmeans_rapido.py` [inferido; `pipeline.log`: 4 pipelines, 8h05 de execução] | idem | `experimentos/E01_binario/{3,4,5,6}*/<modelo>/kmeans_*` | none/random/closest/adaptive. Não usado na dissertação. |
| E02 | 08/05/2026 | [inferido] `arquivo/paralelos/tarefas_de_testes.py` | features | `arquivo/paralelos/experimentos_alt/` (31 tarefas melanoma x …) | Fora da dissertação; arquivado. |
| E03 | — | `codigos_mestrado/comparacao_desbalanceamento.py` | features | `arquivo/paralelos/experimentos_desbalanceamento/` (novas execuções: `experimentos/E03_desbalanceamento/`) | Comparação com SMOTE/ADASYN/focal loss. Resultados fora da dissertação (arquivados); **o script é usado pela medição de custo (E09)**. |
| E04 | 05–06/2026 | `arquivo/fewshot/protocolo_loco/fewshot_loco_ablacao.py` [confirmado pelo log] | features sem NEV | `arquivo/resultados_fewshot/fewshot_results` | Few-shot, protocolo LOCO, 100 execuções. Arquivado. |
| E04b | 05/2026 | `arquivo/fewshot/protocolo_loco/fewshot_loco_ablacao_com_nev.py` [confirmado pelo log] | features com NEV | `arquivo/resultados_fewshot/fewshot_results_WITHMEL` | 10 execuções. Arquivado. |
| E05 | 05–06/2026 | `arquivo/fewshot/codigo_fewshot/fewshot_multiclasse_*.py` | features | `arquivo/resultados_fewshot/results*` | Few-shot multiclasse/open-set. Arquivado. |
| E09 | 17/10/2026 | `codigos_mestrado/medicao_custo_computacional.py` [confirmado] | features + imagens | `codigos_mestrado/custo_computacional_resultados/` | Custo dos backbones e do pipeline (Seção IV-E do artigo); usado na revisão do artigo. Versionado. |
| E10 | — | `arquivo/paralelos/DUES/*.py` | CIFAR / MNIST / DermaMNIST | `arquivo/paralelos/DUES/resultados_density_uncertainty` | Fora da dissertação; arquivado. |
| E11 | 05/2026 | `codigos_mestrado/visualizacao/visualizar_features.py` | `features/` | `experimentos/visualizacao_features/` (UMAP/t-SNE); versão anterior em `arquivo/paralelos/feature_viz/` | Script mantido. |

## Atenção: o que a pasta `experimentos/E01_binario/` contém
- Tarefas **1–5** têm só pastas `kmeans_*` (de outros scripts); **não** têm resultados do `classificador_binario.py`.
- Tarefas **6 e 7** têm `resultados-*` (do `classificador_binario.py`). A tarefa 7 **não** tem `kmeans_*` aqui; elas estão em `arquivo/experimentos_fluo_complex_backup/` (que, por sua vez, não tem `resultados-*`). As duas cópias têm dados que a outra não tem.

- As subpastas com prefixo `--` (ex.: `--cait`, 37 no total) são versões antigas de resultados marcadas por você; não foram alteradas. `analise/friedman.py` as ignora.
- `arquivo/paralelos/` reúne o que ficou fora da dissertação (DUES, experimentos_alt, experimentos_desbalanceamento, feature_viz, MNIST_data e seus scripts). Está no `.gitignore`.
