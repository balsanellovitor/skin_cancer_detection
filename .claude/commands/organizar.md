---
description: Audita e organiza o repositório de experimentos com o agente organizador-projeto (relatório rígido de qualidade + dicas)
argument-hint: "[auditar | corrigir | registrar | estrita | <pedido livre>]"
---

Acione o agente **organizador-projeto** (Agent tool, `subagent_type: organizador-projeto`) para trabalhar neste repositório. Repasse a ele o modo abaixo, conforme `$ARGUMENTS`, e **mostre ao usuário o relatório final do agente** (o resultado do agente não aparece sozinho).

Modo (`$ARGUMENTS`):

- **vazio ou `auditar`** — somente leitura. Rodar `python ferramentas/auditar_projeto.py`, diagnosticar e devolver o relatório: bloqueantes/alertas/dicas, plano sugerido e os 3 próximos passos. **Não alterar nenhum arquivo.**
- **`corrigir`** — auditar, apresentar o plano (passos, risco, reversibilidade) e **pedir aprovação** antes de executar. Aplicar só o aprovado, em lotes pequenos, verificando após cada um (`py_compile`, nova auditoria). Atualizar `docs/`. **Não commitar nem dar push.**
- **`registrar`** — só documentação: incluir em `docs/registro_experimentos.md` todo diretório novo de `experimentos/` que ainda não consta (script, commit, parâmetros, data), perguntando o que não for possível deduzir. Marcar como `[inferido]` o que for dedução.
- **`estrita`** — como `auditar`, mas com `--strict` (alertas também reprovam) e indicando se o projeto está apto para commit/push.
- **qualquer outro texto** — tratar como pedido livre dentro do escopo de organização/qualidade, seguindo as regras do agente (nunca apagar, `git mv`, sem push/tag/commit sem pedido explícito).

Contexto adicional do usuário, se houver: $ARGUMENTS
