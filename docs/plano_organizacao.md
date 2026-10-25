# Plano de Organização do Repositório — skin_cancer_detection

> Status: **EXECUTADO ATÉ A ETAPA 5** em 25/10/2026 (ver seção 7). Nenhum arquivo foi apagado; tudo que saiu do caminho está em `arquivo/`.
> Diagnóstico: 25/10/2026 · Revisão com as decisões do autor: 25/10/2026

---

## 1. Decisões já tomadas

| # | Decisão |
|---|---|
| D1 | **Classificador binário oficial: `codigos_mestrado/classificador.py`.** É o único que gerou resultados usados na dissertação. |
| D2 | `classificador-complexo`, `-otimizacao`, `-basic`/`classificador2`, `-GNN` → `arquivo/` (exploração de estratégias K-Means, não usada). |
| D3 | **Tudo de few-shot / zero-shot → backup** (`arquivo/`): pasta `zero-shot/`, scripts `multi-class-*`, `gnn_refiner*`, `view.py`, `fewshot_results*`, `results/`, `results_multiclass/`, `results_*` do few-shot. |
| D4 | `experimentos_fluo_complex/` **e** `experimentos_fluo_complex_backup/` → backup (ver ponto de atenção A1). |
| D5 | **Features atuais:** `codigos_mestrado/few-shot/features/` (é de onde o `classificador.py` lê). `all_features_fluo/` e `experimentos_fluo/1..7` foram descartados. |
| D6 | **Unificar o repositório `few-shot` no `skin_cancer_detection`.** O `.git` de 2,8 GB é arquivado, não apagado. |

## 2. Pontos de atenção (a confirmar antes de mover)

- **A1 — Resultados do `classificador.py`.** Eles estão em `experimentos_fluo_complex/<tarefa>/<modelo>/resultados-{balanced,unbalanced}`. Como você usa **só** esses resultados, arquivá-los significa que a dissertação passa a apontar para `arquivo/`. Proposta: mover para `experimentos/E01_binario/` (acessível) e arquivar só o `_backup`.
- **A2 — `few-shot/features/` e `few-shot/data/` não podem ir para o backup junto com o código few-shot**: o `classificador.py` depende das features (137 MB), e os extratores dependem das imagens (625 MB). Proposta: `dados/features/` e `dados/imagens/`.
- **A3 — `few-shot/extractors/`** (gera as features) é few-shot só pelo local; na prática é a **extração**, usada pelo pipeline oficial. Proposta: `src/extracao/`.
- **A4 — `few-shot/models/dermfoundation` (2 GB)** é necessário para extrair features do DermFoundation. Proposta: `modelos/` (fora do git).
- **A5 — Pendentes sem decisão:** `DUES/`, `experimentos_alt/` (31 tarefas "melanoma x …"), `experimentos_desbalanceamento/`, `feature_viz/`, `PanDerm/`, `medicao_memoria.py`, `padrao_desbalanceamento.py`, `tarefas_de_testes.py`, `teste*.py`, `zero-1/2.py`, `smadt.py`.
- **A6 — Segurança:** a maior parte do trabalho de fev–out/2026 **só existe neste computador** (repo raiz: último push 19/02; few-shot: 08/06). A etapa 0 abaixo resolve isso.

## 3. Estrutura proposta

```
skin_cancer_detection/
├── README.md                    # visão geral + como reproduzir
├── REGISTRO_EXPERIMENTOS.md     # ID | data | script | commit | parâmetros | saída | conclusão
├── requirements.txt
├── .gitignore                   # dados, modelos, experimentos, arquivo, *.npy, *.pth, __pycache__
├── config.py                    # TODOS os caminhos (hoje são absolutos e fixos nos scripts)
│
├── src/                         # código ativo (versionado)
│   ├── extracao/                # extrator.py + few-shot/extractors/*.py   (A3)
│   ├── binario/                 # classificador.py   (D1)
│   └── analise/                 # friedman.py, pesquisa.py, latex_creater.py, image_combiner.py
│
├── dados/                       # fora do git
│   ├── features/                # ← few-shot/features   (D5, A2)
│   └── imagens/                 # ← few-shot/data       (A2)
├── modelos/                     # fora do git  ← few-shot/models (A4)
├── experimentos/                # saídas (fora do git)
│   └── E01_binario/             # ← experimentos_fluo_complex   (A1)
├── referencias/                 # PDFs + comparacao_estado_da_arte + teste_de_friedman
│
└── arquivo/                     # backup — nada é apagado
    ├── scripts_antigos/         # classificador-{complexo,otimizacao,basic,GNN}, classificador2, teste*.py, ...
    ├── fewshot/                 # zero-shot/, multi-class-*, gnn_refiner*, view.py, depracated/   (D3)
    ├── resultados_fewshot/      # fewshot_results*, results, results_multiclass, results_* do few-shot
    ├── experimentos_fluo_complex_backup/
    └── few-shot.git/            # o .git de 2,8 GB   (D6)
```

## 4. Gerência de configuração (git)

1. Remover o `.git` **vazio** de `codigos_mestrado/` (zero commits; nada se perde).
2. Unificar `few-shot` (D6): o código entra no repo principal; o `.git` antigo vai para `arquivo/few-shot.git/`. O GitHub `balsanellovitor/few-shot` permanece como histórico.
3. `.gitignore` para dados, modelos, experimentos, `arquivo/`, `*.npy`, `*.pth`, `__pycache__`, `desktop.ini`, `*.log`.
4. **Repo raiz é público no GitHub**: antes do push, decidir o que pode ir (PDFs de artigos de terceiros, `PanDerm/`).
5. Commits pequenos; **tags** nos marcos (`qualificacao`, `defesa`).
6. Backup dos dados/modelos grandes fora do git (HD externo/Drive).

## 5. Execução em etapas (cada uma só com a sua aprovação)

| Etapa | Ação | Risco |
|---|---|---|
| 0 | Commit de segurança do código atual (sem dados grandes) + `git push` se você autorizar | nenhum |
| 1 | `.gitignore`, `README.md`, `REGISTRO_EXPERIMENTOS.md`, `requirements.txt` | nenhum |
| 2 | Arquivar `few-shot/.git` e remover o `.git` vazio de `codigos_mestrado/` | baixo |
| 3 | Criar pastas e **mover** (não copiar, não apagar) conforme seção 3 | médio |
| 4 | `config.py` + trocar os caminhos absolutos no `classificador.py` e nos extratores; rodar para validar | médio |
| 5 | `LEIAME.md` por experimento + preencher o registro | nenhum |
| 6 | Commit final + tag `organizacao-2026-10` | nenhum |

## 6. Perguntas em aberto

1. **A1:** posso mover `experimentos_fluo_complex/` para `experimentos/E01_binario/` (acessível) em vez de `arquivo/`?
2. **A2–A4:** concorda em manter `features`, `imagens`, `extractors` e `models` fora do backup?
3. **A5:** `DUES/`, `experimentos_alt/`, `experimentos_desbalanceamento/`, `feature_viz/`, `PanDerm/` e os scripts soltos fazem parte da dissertação?
4. Posso fazer a etapa 0 (commit de segurança) e dar `push`?

---

## 7. O que foi feito (25/10/2026)

**Ajuste de rota:** `features/` e `imagens/` ficaram em `codigos_mestrado/` (decisão do autor), então `codigos_mestrado/` virou o centro do código e **não** foram criados `src/` nem `dados/`.

| Etapa | Situação |
|---|---|
| 0 | Feita: commits `f55c088` (raiz) e `08adbe5` (few-shot). **Sem push.** |
| 1 | Feita: `.gitignore`, `README.md`, `REGISTRO_EXPERIMENTOS.md`, `requirements.txt`. |
| 2 | Feita: `few-shot/.git` (2,8 GB) → `arquivo/few-shot.git/`; `.git` vazio de `codigos_mestrado/` removido (0 objetos). |
| 3 | Feita: ver mapa abaixo. |
| 4 | Parcial: caminhos de `classificador.py`, extratores e `dermfoundation` corrigidos; `config.py` **ainda não** criado. |
| 5 | Parcial: `REGISTRO_EXPERIMENTOS.md` preenchido (itens marcados [inferido] precisam de confirmação). |
| 6 | Pendente: commit final + tag. |

**Mapa de movimentações**

| Antes | Depois |
|---|---|
| `codigos_mestrado/few-shot/features` | `codigos_mestrado/features` |
| `codigos_mestrado/few-shot/data` | `codigos_mestrado/imagens` |
| `codigos_mestrado/few-shot/extractors/*.py` | `codigos_mestrado/extracao/` |
| `codigos_mestrado/few-shot/models/dermfoundation` | `codigos_mestrado/modelos/dermfoundation` |
| `codigos_mestrado/few-shot/` (resto) | `arquivo/fewshot/codigo_few-shot/` |
| `codigos_mestrado/zero-shot/` | `arquivo/fewshot/zero-shot/` |
| `codigos_mestrado/few-shot/results_*` | `arquivo/resultados_fewshot/` |
| `fewshot_results*`, `results`, `results_multiclass` | `arquivo/resultados_fewshot/` |
| `classificador-{complexo,otimizacao,basic,GNN}.py`, `classificador2.py` | `arquivo/scripts_antigos/` |
| `teste*.py`, `zero-1/2.py`, `teste_dadaset_menor.py` | `arquivo/rascunhos/` |
| `experimentos_fluo_complex/` | `experimentos/E01_binario/` |
| `experimentos_fluo_complex_backup/` | `arquivo/experimentos_fluo_complex_backup/` |
| `experimentos_fluo/pipeline.log` | `arquivo/logs/` |

**Decisão tomada por mim (reversível):** `experimentos_fluo_complex/` foi para `experimentos/E01_binario/` (acessível) e não para o backup, porque o `classificador.py` lê e grava nele. Só o `_backup` foi arquivado.

**Pendências:** `DUES/`, `experimentos_alt/`, `experimentos_desbalanceamento/`, `feature_viz/`, `PanDerm/`, `smadt.py`, `tarefas_de_testes.py`, `medicao_memoria.py`, `padrao_desbalanceamento.py` continuam no lugar; as remoções de `all_features_fluo/` e `experimentos_fluo/1..7` continuam **sem commit**; `latex_creater.py`, `classificador-aug.py` e `friedman.py` ainda têm caminhos do Windows.

---

## 8. Ajustes antes do push (25/10/2026)

- **Remoções antigas:** `all_features_fluo/` e `experimentos_fluo/1..7` (1163 arquivos) foram deixadas para trás: a remoção entra no commit; o histórico do git preserva os arquivos.
- **Fora da dissertação** (decisão do autor) → `arquivo/paralelos/`, no `.gitignore`: `DUES/`, `experimentos_alt/`, `experimentos_desbalanceamento/`, `feature_viz/`, dados MNIST, `tarefas_de_testes.py`, `padrao_desbalanceamento.py`. `PanDerm/` continua em `codigos_mestrado/` (o extrator precisa dele), ignorado pelo git.
- **Mantido:** só o script de visualização de features → `codigos_mestrado/visualizacao/visualizar_features.py` (saída em `experimentos/visualizacao_features/`).
- **`config.py`** criado; `classificador.py`, extratores, visualização e análises usam `config.py` (sem caminhos absolutos nem do Windows).
- **Análises** em `codigos_mestrado/analise/`: `friedman.py` (tarefa 6, `resultados-balanced`, ignora pastas `--`), `latex_creater.py` (tarefa 7) e `image_combiner.py` (lê `teste_de_friedman/`).
- **Arquivados:** `classificador-aug.py`, `extrator.py` (versões do Windows) e `smadt.py`, `pesquisa.py` (protótipo ViT+GNN, caminho do Windows, exige `torch_geometric`).
- **Checkpoint PanDerm** (343 MB) movido de `~/Downloads/` para `codigos_mestrado/modelos/`.
- **Decidido:** `medicao_memoria.py` e `custo_computacional_resultados/` ficam em `codigos_mestrado/` (revisão do artigo); ver seção 9.

---

## 9. Renomeações (25/10/2026)

Padrão: `snake_case`, sem acentos/espaços/hífens, nome pelo que o arquivo **faz**. Feito com `git mv` (histórico preservado).
`medicao_*` e `custo_computacional_resultados/` foram **mantidos** em `codigos_mestrado/` (uso na revisão do artigo).

| Antes | Depois |
|---|---|
| `codigos_mestrado/classificador.py` | `codigos_mestrado/classificador_binario.py` |
| `codigos_mestrado/medicao_memoria.py` | `codigos_mestrado/medicao_custo_computacional.py` |
| `arquivo/paralelos/padrao_desbalanceamento.py` (restaurado) | `codigos_mestrado/comparacao_desbalanceamento.py` |
| `extracao/features-extractor.py` | `extracao/extrator_transformers.py` |
| `extracao/features-extractor-cnn.py` | `extracao/extrator_cnn.py` |
| `extracao/biomed-extractor.py` | `extracao/extrator_biomedclip.py` |
| `extracao/dermfoundation-extractor.py` | `extracao/extrator_dermfoundation.py` |
| `extracao/panderm-extractor.py` | `extracao/extrator_panderm.py` |
| `analise/friedman.py` | `analise/teste_friedman.py` |
| `analise/latex_creater.py` | `analise/gerar_tabela_latex.py` |
| `analise/image_combiner.py` | `analise/combinar_diagramas.py` |
| `teste_de_friedman/tarefa_N.png` | `figuras/friedman/diagrama_cd_tarefa_N.png` |
| `comparacao_estado_da_arte/` | `referencias/estado_da_arte/` (script e PDFs renomeados) |
| `PLANO_DE_ORGANIZACAO.md`, `REGISTRO_EXPERIMENTOS.md` | `docs/plano_organizacao.md`, `docs/registro_experimentos.md` |
| `arquivo/scripts_antigos/classificador-complexo.py` | `classificador_kmeans_ablacao.py` |
| `arquivo/scripts_antigos/classificador-otimizacao.py` | `classificador_kmeans_rapido.py` |
| `arquivo/scripts_antigos/classificador-basic.py` | `classificador_kmeans_estrategias.py` |
| `arquivo/scripts_antigos/classificador-GNN.py` | `classificador_sem_balanceamento.py` (não tinha GNN) |
| `arquivo/scripts_antigos/classificador-aug.py`, `extrator.py` | `classificador_aug_windows.py`, `extrator_legado.py` |
| `arquivo/rascunhos/teste-de-execucao.py`, `teste.py`, `zero-1/2.py`, `pesquisa.py` | `teste_execucao.py`, `teste_carga_mel_sek.py`, `zero_shot_rascunho_1/2.py`, `prototipo_vit_gnn.py` |
| `arquivo/fewshot/zero-shot/` | `arquivo/fewshot/protocolo_loco/` (os scripts são few-shot, não zero-shot) |
| `…/classificador.py`, `-geometrico`, `-v1`, `-v1---` | `fewshot_loco_baseline.py`, `_prototipos.py`, `_ablacao.py`, `_ablacao_com_nev.py` |
| `arquivo/fewshot/codigo_few-shot/multi-class-{closed,openset,simplified}.py` | `codigo_fewshot/fewshot_multiclasse_{fechado,aberto,simplificado}.py` |
| `…/depracated/{binary,clip-multi-class}.py` | `…/deprecated/{fewshot_binario,clip_multiclasse}.py` |

**Duplicados idênticos removidos** (mesmo MD5, continuam no histórico do git): `classificador2.py` (= `classificador-basic.py`), `teste_dadaset_menor.py` (= `smadt.py`), `multi-class-simplifiedv1.py` (= `multi-class-simplified.py`).

**Não renomeado:** as pastas de resultados dentro de `experimentos/` (ex.: `6 - seborreic_keratosis x melanoma`), porque o `classificador_binario.py` as encontra por esse nome em `EXPERIMENT_CLASSES` e elas estão fora do git.

---

## 10. Agente de organização (25/10/2026)

- `ferramentas/auditar_projeto.py` (biblioteca padrão): verifica documentação obrigatória, nomes `snake_case`, binários/arquivos grandes no git, duplicados (MD5), experimentos sem registro, caminhos absolutos, segredos, sintaxe, código no nível do módulo, `except:` genérico, `import *`, funções/arquivos longos, código comentado, falta de semente, e `ruff` quando instalado. Exceção pontual: `# noqa: auditoria`.
- `.claude/agents/organizador-projeto.md`: agente que roda a auditoria, diagnostica, propõe plano, executa só o aprovado e documenta. Regras fixas: nunca apagar, `git mv`, sem push/tag/commit sem pedido, não alterar lógica científica.
- `.claude/commands/organizar.md`: comando `/organizar [auditar|corrigir|registrar|estrita]`.
- Estado na criação: 1 bloqueante, 17 alertas, 63 dicas (principalmente: `classificador_binario.py` sem `main()`, funções longas nos extratores, ausência de `tests/`, `pyproject.toml` e `LICENSE`).
- **Observação:** `codigos_mestrado/PanDerm/` foi movido para `arquivo/PanDerm/` (fora desta sessão). `config.PANDERM_DIR` e `extrator_panderm.py` ainda apontam para o caminho antigo.

---

## 11. Pasta `codigos_mestrado/` renomeada para `main/` (25/10/2026)

Renomeada pelo autor. As seções 1–10 deste documento são um registro histórico e continuam usando o nome antigo `codigos_mestrado/`; leia-o como `main/`. Atualizados: `README.md`, `.gitignore`, `docs/registro_experimentos.md`, `ferramentas/auditar_projeto.py` e o agente `organizador-projeto`. Os scripts não precisaram mudar: os caminhos vêm de `main/config.py`, calculado a partir da posição do próprio arquivo.

---

## 12. `main/` → `src/` e arquivo fora do git (25/10/2026)

- A pasta de código passou de `main/` para `src/` (nome convencional; evita confusão com a branch `main`). As seções 1–11 usam os nomes antigos (`codigos_mestrado/`, `main/`); leia-os como `src/`. Os scripts não mudaram, pois os caminhos vêm de `src/config.py`.
- **`arquivo/` deixou de ser versionado** (`.gitignore`): nada novo nem modificado ali entra em commits. O que já foi commitado antes permanece no histórico.
- **`PanDerm/`** (código de terceiros) fica em `arquivo/PanDerm/`; `config.PANDERM_DIR` aponta para lá, então `extrator_panderm.py` continua funcionando, mas depende de uma pasta fora do git — baixe o PanDerm de novo ao clonar o projeto em outra máquina.
- Ficaram **de fora do commit** (apagados do disco por fora da sessão, ainda no histórico): `figuras/friedman/*.png`, `referencias/estado_da_arte/*`.

---

## 13. Decisões de publicação (25/10/2026)

- **Registrada a remoção** de `figuras/friedman/*.png` (7), `referencias/estado_da_arte/*` (2 PDFs e `comparacao_estado_da_arte.py`). Seguem no histórico do git; não há mais cópia no disco. `FRIEDMAN_DIR` passou a apontar para `experimentos/figuras_friedman/` (não versionado); `analise/combinar_diagramas.py` precisa que os diagramas sejam gerados de novo.
- **`arquivo/` removido do índice** (`git rm --cached`): 24 scripts antigos deixam de ser rastreados, mas continuam no disco e no histórico.
- **Histórico público não será reescrito** (decisão do autor): o GitHub continua com os PDFs de terceiros e `all_features_fluo/*.npy` do commit `6953539`; os commits novos não os reintroduzem.
- README: nova seção "Dados e dependências fora do git" (imagens, features, modelos, PanDerm, resultados).
