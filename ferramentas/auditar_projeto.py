"""Auditoria de organização e qualidade do repositório (somente leitura).

Roda as mesmas verificações sempre, para que o resultado seja comparável entre
execuções. Usa apenas a biblioteca padrão.

Severidades
  BLOQUEANTE  viola uma regra do projeto; deve ser corrigido antes de commit/push
  ALERTA      dívida técnica que degrada a qualidade; corrigir em seguida
  DICA        melhoria recomendada

Uso
  python ferramentas/auditar_projeto.py            # relatório legível
  python ferramentas/auditar_projeto.py --json     # saída para outras ferramentas
  python ferramentas/auditar_projeto.py --strict   # ALERTA também reprova (exit 1)

Exceção pontual: uma linha com o comentário `# noqa: auditoria` é ignorada pelas regras
de caminho absoluto e de segredo (use só quando houver justificativa, e comente o motivo).

Código de saída: 1 se houver BLOQUEANTE (ou ALERTA com --strict); 0 caso contrário.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Código ativo = o que é mantido. arquivo/ e terceiros ficam de fora das regras de código.
ACTIVE_EXCLUDES = ("arquivo/",)
DOCS_OBRIGATORIOS = ["README.md", "requirements.txt", ".gitignore",
                     "docs/registro_experimentos.md", "src/config.py"]
BINARIOS_PROIBIDOS = {".npy", ".npz", ".pth", ".pt", ".ckpt", ".h5", ".pkl",
                      ".zip", ".tar", ".gz", ".7z", ".safetensors", ".onnx"}
MAX_BYTES_VERSIONADO = 1_000_000
MAX_LINHAS_FUNCAO = 80
MAX_LINHAS_ARQUIVO = 800
NOMES_LIVRES = {"README.md", "LICENSE", "CHANGELOG.md", "CONTRIBUTING.md", ".gitignore",
                ".gitattributes", "requirements.txt", "pyproject.toml", "Makefile"}
# Diretórios cujos nomes são ditados por ferramentas externas (não aplicar snake_case).
PASTAS_DE_FERRAMENTA = (".claude/", ".github/", ".vscode/")
SNAKE = re.compile(r"^[a-z0-9_]+(\.[a-z0-9]+)?$")
ABS_PATH = re.compile(
    r"(/home/[A-Za-z0-9_.-]+/|/Users/[A-Za-z0-9_.-]+/|[A-Za-z]:[/\\]{1,2}(Users|Windows)|~/)")  # noqa: auditoria
SEGREDO = re.compile(r"(api[_-]?key|secret|passw(or)?d|token)\s*[=:]\s*['\"][A-Za-z0-9_\-]{12,}['\"]|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}", re.I)


@dataclass
class Achado:
    severidade: str
    regra: str
    local: str
    detalhe: str
    dica: str = ""


achados: list[Achado] = []


def add(sev: str, regra: str, local: str, detalhe: str, dica: str = "") -> None:
    achados.append(Achado(sev, regra, local, detalhe, dica))


def git(*args: str) -> list[str]:
    out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
    return [linha for linha in out.stdout.splitlines() if linha]


def e_ativo(rel: str) -> bool:
    return not rel.startswith(ACTIVE_EXCLUDES)


def ler(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8", errors="replace")


# --------------------------------------------------------------------------- estrutura
def checar_documentacao() -> None:
    for rel in DOCS_OBRIGATORIOS:
        if not (ROOT / rel).exists():
            add("BLOQUEANTE", "doc-ausente", rel, "arquivo obrigatório não existe",
                "Crie-o; ver docs/plano_organizacao.md para o papel de cada documento.")
    for rel, dica in [("pyproject.toml", "Centralize configuração de ruff/pytest e metadados do projeto."),
                      ("tests", "Crie tests/ com testes das funções puras (normalização, métricas, seleção)."),
                      ("LICENSE", "Defina a licença antes de tornar o repositório público/citável.")]:
        if not (ROOT / rel).exists():
            add("DICA", "boas-praticas", rel, "ausente", dica)


def checar_nomes(tracked: list[str]) -> None:
    for rel in tracked:
        p = Path(rel)
        if not e_ativo(rel) and not rel.startswith("arquivo/"):
            continue
        if p.name in NOMES_LIVRES or rel.startswith(PASTAS_DE_FERRAMENTA):
            continue
        sev = "BLOQUEANTE" if e_ativo(rel) else "ALERTA"
        if not SNAKE.match(p.name):
            add(sev, "nome-nao-snake_case", rel, "nome fora do padrão snake_case ASCII (sem espaços/hífens/maiúsculas)",
                "Renomeie com `git mv` para preservar o histórico.")
        for parte in p.parts[:-1]:
            if not re.match(r"^[a-z0-9_]+$", parte):
                add(sev, "pasta-nao-snake_case", rel, f"pasta '{parte}' fora do padrão", "Renomeie a pasta.")
                break


def checar_versionamento(tracked: list[str]) -> None:
    for rel in tracked:
        path = ROOT / rel
        if not path.exists():
            continue
        if path.suffix.lower() in BINARIOS_PROIBIDOS:
            add("BLOQUEANTE", "binario-versionado", rel, "dado/modelo binário no git",
                "Remova do índice (`git rm --cached`) e inclua no .gitignore; guarde fora do git ou use DVC.")
        elif path.stat().st_size > MAX_BYTES_VERSIONADO and path.suffix.lower() not in {".py", ".md"}:
            add("ALERTA", "arquivo-grande", rel, f"{path.stat().st_size / 1e6:.1f} MB versionado",
                "Arquivos > 1 MB pertencem a Git LFS/DVC ou ficam fora do repositório.")


def checar_duplicados(tracked: list[str]) -> None:
    por_hash: dict[str, list[str]] = defaultdict(list)
    for rel in tracked:
        if rel.endswith(".py") and (ROOT / rel).exists():
            por_hash[hashlib.md5((ROOT / rel).read_bytes()).hexdigest()].append(rel)
    for arquivos in por_hash.values():
        if len(arquivos) > 1:
            add("BLOQUEANTE", "arquivo-duplicado", ", ".join(arquivos), "conteúdo idêntico (mesmo MD5)",
                "Mantenha um; o histórico do git preserva o outro.")


def checar_experimentos() -> None:
    exp = ROOT / "experimentos"
    reg = ROOT / "docs" / "registro_experimentos.md"
    if not exp.exists() or not reg.exists():
        return
    texto = reg.read_text(encoding="utf-8")
    for d in sorted(p for p in exp.iterdir() if p.is_dir()):
        if d.name not in texto:
            add("BLOQUEANTE", "experimento-sem-registro", f"experimentos/{d.name}",
                "pasta de resultados não consta em docs/registro_experimentos.md",
                "Registre script, commit, parâmetros e data; resultado sem origem não é reprodutível.")


# --------------------------------------------------------------------------- código
def checar_python(tracked: list[str]) -> None:
    """Analisa o código ativo: sintaxe, caminhos, segredos, estrutura, tamanho e reprodutibilidade."""
    for rel in tracked:
        if not rel.endswith(".py") or not e_ativo(rel) or not (ROOT / rel).exists():
            continue
        src = ler(rel)
        try:
            tree = ast.parse(src, filename=rel)
        except SyntaxError as e:
            add("BLOQUEANTE", "erro-de-sintaxe", f"{rel}:{e.lineno}", str(e.msg))
            continue
        linhas = src.count("\n") + 1
        if linhas > MAX_LINHAS_ARQUIVO:
            add("ALERTA", "arquivo-longo", rel, f"{linhas} linhas (limite {MAX_LINHAS_ARQUIVO})",
                "Separe em módulos: carga de dados, métricas, gráficos, CLI.")
        for i, linha in enumerate(src.splitlines(), 1):
            if "noqa: auditoria" in linha:
                continue
            if ABS_PATH.search(linha) and not linha.lstrip().startswith("#"):
                add("BLOQUEANTE", "caminho-absoluto", f"{rel}:{i}", linha.strip()[:90],
                    "Use src/config.py (pathlib); nenhum caminho de máquina no código.")
            if SEGREDO.search(linha):
                add("BLOQUEANTE", "possivel-segredo", f"{rel}:{i}", "padrão de credencial", "Remova e rotacione a chave.")
        # execução no nível do módulo sem guarda __main__
        tem_guarda = any(isinstance(n, ast.If) and "__name__" in ast.dump(n.test) for n in tree.body)
        efeitos = [n for n in tree.body if isinstance(n, (ast.For, ast.While, ast.With, ast.Try))
                   or (isinstance(n, ast.Expr) and isinstance(n.value, ast.Call))]
        if efeitos and not tem_guarda:
            add("ALERTA", "execucao-no-import", f"{rel}:{efeitos[0].lineno}",
                "código executável no nível do módulo, sem `if __name__ == \"__main__\"`",
                "Encapsule em `main()`; assim o módulo é importável e testável.")
        for no in ast.walk(tree):
            if isinstance(no, ast.ExceptHandler) and no.type is None:
                add("ALERTA", "except-generico", f"{rel}:{no.lineno}", "`except:` sem tipo", "Capture a exceção específica.")
            if isinstance(no, ast.ImportFrom) and any(a.name == "*" for a in no.names):
                add("ALERTA", "import-curinga", f"{rel}:{no.lineno}", f"from {no.module} import *", "Importe nomes explícitos.")
            if isinstance(no, (ast.FunctionDef, ast.AsyncFunctionDef)):
                tam = (no.end_lineno or no.lineno) - no.lineno + 1
                if tam > MAX_LINHAS_FUNCAO:
                    add("ALERTA", "funcao-longa", f"{rel}:{no.lineno}", f"`{no.name}` tem {tam} linhas (limite {MAX_LINHAS_FUNCAO})",
                        "Extraia etapas em funções com um único propósito.")
                if ast.get_docstring(no) is None and not no.name.startswith("_") and tam > 15:
                    add("DICA", "sem-docstring", f"{rel}:{no.lineno}", f"`{no.name}` sem docstring", "Documente entrada, saída e efeitos.")
                if no.returns is None and not no.name.startswith("_") and tam > 15:
                    add("DICA", "sem-type-hint", f"{rel}:{no.lineno}", f"`{no.name}` sem anotação de retorno", "Anote tipos; habilita mypy.")
        comentado = sum(1 for linha in src.splitlines()
                        if re.match(r"\s*#\s*(import |from \w+ import|[a-z_]+\s*=\s*|for |if |def |return )", linha))
        if comentado >= 5:
            add("ALERTA", "codigo-comentado", rel, f"{comentado} linhas de código comentado",
                "Apague: o git guarda o histórico. Para alternar comportamento use parâmetros/CLI.")
        if len(re.findall(r"^\s*print\(", src, re.M)) > 10 and "logging" not in src:
            add("DICA", "print-em-vez-de-logging", rel, "muitos print() e nenhum logging", "Use `logging` com níveis.")
        if re.search(r"train_test_split|KFold|\bshuffle\b|np\.random|random\.", src) and "random_state" not in src \
                and "seed" not in src.lower() and "default_rng" not in src:
            add("ALERTA", "sem-semente", rel, "usa aleatoriedade sem random_state/seed visível",
                "Fixe e registre a semente (reprodutibilidade).")


def checar_ruff() -> None:
    try:
        r = subprocess.run(["ruff", "check", "src", "ferramentas",
                            "--statistics", "--quiet"], cwd=ROOT, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        add("DICA", "ruff-ausente", "ambiente", "ruff não instalado; lint e formatação não verificados",
            "pip install ruff && ruff check . && ruff format .")
        return
    if r.stdout.strip():
        add("ALERTA", "ruff", "src", "ruff encontrou problemas:\n" + r.stdout.strip()[:600], "Rode `ruff check --fix`.")


# --------------------------------------------------------------------------- saída
def relatar(como_json: bool) -> None:
    """Imprime os achados agrupados por severidade e regra (ou em JSON)."""
    ordem = {"BLOQUEANTE": 0, "ALERTA": 1, "DICA": 2}
    achados.sort(key=lambda a: (ordem[a.severidade], a.regra, a.local))
    if como_json:
        print(json.dumps([asdict(a) for a in achados], ensure_ascii=False, indent=2))
        return
    contagem = {s: sum(a.severidade == s for a in achados) for s in ordem}
    print(f"Auditoria de {ROOT.name}: {contagem['BLOQUEANTE']} bloqueante(s), "
          f"{contagem['ALERTA']} alerta(s), {contagem['DICA']} dica(s)\n")
    por_regra: dict[tuple[str, str], list[Achado]] = defaultdict(list)
    for a in achados:
        por_regra[(a.severidade, a.regra)].append(a)
    for (sev, regra), itens in por_regra.items():
        print(f"[{sev}] {regra}  ({len(itens)})")
        for a in itens[:8]:
            print(f"   - {a.local}: {a.detalhe}")
        if len(itens) > 8:
            print(f"   ... e mais {len(itens) - 8}")
        if itens[0].dica:
            print(f"   > {itens[0].dica}")
        print()


def main() -> int:
    """Executa todas as verificações e devolve o código de saída."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--strict", action="store_true", help="ALERTA também reprova")
    args = ap.parse_args()

    tracked = git("ls-files")
    checar_documentacao()
    checar_nomes(tracked)
    checar_versionamento(tracked)
    checar_duplicados(tracked)
    checar_experimentos()
    checar_python(tracked)
    checar_ruff()
    relatar(args.json)

    reprova = {"BLOQUEANTE", "ALERTA"} if args.strict else {"BLOQUEANTE"}
    return 1 if any(a.severidade in reprova for a in achados) else 0


if __name__ == "__main__":
    sys.exit(main())
