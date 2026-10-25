# Detecção de câncer de pele — experimentos de mestrado

Classificação de lesões de pele (dataset fluorescente FLUO-SC: ACK, BCC, CCE, MEL, NEV, SEK)
a partir de features extraídas por backbones (swin, vit, tnt, deit, cait, dino) e classificadas
com SVM, KNN e MLP, com e sem balanceamento por K-Means.

## Estrutura

```
src/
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
docs/                               # registro_experimentos.md, plano_organizacao.md
ferramentas/auditar_projeto.py      # auditoria de organização e qualidade (somente leitura)
.claude/                            # agente organizador-projeto e comando /organizar
arquivo/                            # nada foi apagado; fora do git daqui em diante (histórico, backups, PanDerm)
```

## Convenções
- Arquivos e pastas em `snake_case`, sem acentos, espaços ou hífens (módulos Python importáveis).
- Caminhos só em `src/config.py`; nenhum script usa caminho absoluto.
- Um script oficial por experimento; versões antigas ficam em `arquivo/` (e no histórico do git).
- Dados, modelos e resultados grandes ficam fora do git (`.gitignore`).

## Dados e dependências fora do git
O repositório guarda só código e documentação. Para reproduzir em outra máquina:
- **Imagens** (`src/imagens/<CLASSE>/`): dataset FLUO-SC (ACK, BCC, CCE, MEL, NEV, SEK); obtenha com a fonte do dataset.
- **Features** (`src/features/<modelo>/`): regeneradas com `src/extracao/extrator_*.py` a partir das imagens.
- **Modelos** (`src/modelos/`): pesos do DermFoundation e checkpoint do PanDerm.
- **PanDerm** (código de terceiros): clone https://github.com/SiyuanYan1/PanDerm em `arquivo/PanDerm/`
  (`config.PANDERM_DIR`; só o `extrator_panderm.py` precisa dele).
- **Resultados** (`experimentos/`): gerados pelos scripts; origem de cada pasta em `docs/registro_experimentos.md`.

## Como rodar
1. Ambiente: `pip install -r requirements.txt`.
2. Classificador binário: ajuste `USE_BALANCAMENTO` (True/False) e as tarefas ativas em
   `EXPERIMENT_CLASSES` (hoje só 6 e 7), depois `python src/classificador_binario.py`.
   Lê `src/features/` e grava em `experimentos/E01_binario/<tarefa>/<modelo>/resultados-{balanced,unbalanced}/`.
3. Extrair features: `python src/extracao/extrator_<familia>.py` (grava em `features/<modelo>/`).
4. Visualizar features: `python src/visualizacao/visualizar_features.py`.
5. Friedman / tabela LaTeX: `python src/analise/teste_friedman.py` (requer `scikit-posthocs`) e `gerar_tabela_latex.py`.
6. Custo computacional: `python src/medicao_custo_computacional.py --help`.

## Manter o projeto organizado
- `python ferramentas/auditar_projeto.py` — auditoria rápida (nomes, caminhos absolutos, binários no git, duplicados,
  experimentos sem registro, qualidade do código). Falha (exit 1) se houver item BLOQUEANTE; `--strict` reprova alertas também.
- `/organizar` (Claude Code) — aciona o agente `organizador-projeto`: `auditar` (padrão, só leitura), `corrigir`
  (plano + aprovação antes de mexer), `registrar` (atualiza o registro de experimentos), `estrita`.
- Regra de ouro: rode `/organizar` antes de cada commit grande e antes de qualquer `push`.

## Documentos
- `docs/registro_experimentos.md` — qual script gerou cada pasta de resultados.
- `docs/plano_organizacao.md` — diagnóstico, decisões, mapa de renomeações e histórico da reorganização.
