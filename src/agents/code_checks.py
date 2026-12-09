"""Verificações determinísticas (sem LLM) ao script generate_charts.py da Fase 1.

Devolve uma lista de falhas; lista vazia significa que o código cumpre as regras.
"""

import ast
import re

OBRIGATORIO = {
    "sns.scatterplot(": "Fig. 1: usa sns.scatterplot (e não ax.scatter).",
    "sns.barplot(": "Fig. 3: usa sns.barplot (e não ax.barh).",
    "sns.heatmap(": "Fig. 2: usa sns.heatmap.",
    "LogNorm(": "Fig. 2: a cor do heatmap tem de usar LogNorm.",
    "TwoSlopeNorm(": "Fig. 3: a cor das barras tem de usar escala divergente centrada em 0 com "
    "TwoSlopeNorm (não cores fixas por sinal).",
    "def titulo(": "Define e usa a função titulo() descrita nas regras de layout.",
    "def fmt_pt(": "Define e usa a função fmt_pt() descrita nas regras de rigor.",
}

PROIBIDO = {
    "plt.suptitle(": "Não uses plt.suptitle: usa a função titulo().",
    "fig.text(": "Não uses fig.text: usa a função titulo() ou ax.annotate.",
    ".barh(": "Não uses .barh(: usa sns.barplot.",
    ".scatter(": "Não uses .scatter(: usa sns.scatterplot.",
    "subplots_adjust(": "Não uses subplots_adjust: usa plt.tight_layout() e savefig(..., bbox_inches=\"tight\").",
}

PALAVRAS_COR = re.compile(r"\b(azul|azuis|vermelh\w*)\b", re.IGNORECASE)
PALAVRAS_SEM_SUPORTE = re.compile(r"\b(dom[eé]stic\w*|industri\w*|comerci\w*)\b", re.IGNORECASE)


def _e_calculado(no, atribuicoes, vistos=frozenset()):
    """True se o nó é uma f-string com pelo menos um valor calculado (resolve nomes de variáveis)."""
    if isinstance(no, ast.Name) and no.id in atribuicoes and no.id not in vistos:
        return _e_calculado(atribuicoes[no.id], atribuicoes, vistos | {no.id})
    return isinstance(no, ast.JoinedStr) and any(isinstance(v, ast.FormattedValue) for v in no.values)


def _argumento_titulo(chamada):
    for palavra in chamada.keywords:
        if palavra.arg == "texto_titulo":
            return palavra.value
    return chamada.args[1] if len(chamada.args) >= 2 else None


def verificar_codigo(codigo: str) -> list[str]:
    falhas = [msg for padrao, msg in OBRIGATORIO.items() if padrao not in codigo]
    falhas += [msg for padrao, msg in PROIBIDO.items() if padrao in codigo]

    try:
        arvore = ast.parse(codigo)
    except SyntaxError as erro:
        return falhas + [f"O script tem um erro de sintaxe: {erro}"]

    atribuicoes = {}
    for no in ast.walk(arvore):
        if isinstance(no, ast.Assign):
            for alvo in no.targets:
                if isinstance(alvo, ast.Name):
                    atribuicoes[alvo.id] = no.value

    n_titulos = 0
    n_e_outros = 0
    cores_em_texto = set()
    sem_suporte = set()
    for no in ast.walk(arvore):
        if isinstance(no, ast.Constant) and isinstance(no.value, str):
            if "e_outros" in no.value:
                n_e_outros += 1
            cores_em_texto.update(m.lower() for m in PALAVRAS_COR.findall(no.value))
            sem_suporte.update(m.lower() for m in PALAVRAS_SEM_SUPORTE.findall(no.value))
        elif isinstance(no, ast.Attribute) and no.attr == "e_outros":
            n_e_outros += 1
        elif isinstance(no, ast.Call):
            if isinstance(no.func, ast.Name) and no.func.id == "titulo":
                arg = _argumento_titulo(no)
                if arg is None:
                    continue
                n_titulos += 1
                if not _e_calculado(arg, atribuicoes):
                    falhas.append(
                        f"Linha {no.lineno}: o título passado a titulo() tem de ser uma f-string com pelo "
                        "menos um valor calculado nos dados (percentagem, rácio, nome do distrito com o "
                        "máximo...)."
                    )
            elif isinstance(no.func, ast.Attribute) and no.func.attr == "barplot":
                if not any(k.arg == "edgecolor" for k in no.keywords):
                    falhas.append(
                        f"Linha {no.lineno}: sns.barplot precisa de edgecolor=\"#555555\" e linewidth=0.6, "
                        "porque as barras perto de 0 ficam quase brancas e invisíveis."
                    )

    if n_titulos < 3:
        falhas.append(f"Chama titulo() uma vez por figura (3 chamadas); encontrei {n_titulos}.")
    if n_e_outros != 1:
        falhas.append(
            f"A coluna e_outros só deve ser usada UMA vez (filtro da fig. 1, ao nível do concelho); "
            f"encontrei {n_e_outros} usos (contam também menções em textos). As figuras 2 e 3 são totais "
            "por distrito e usam todas as linhas, incluindo as 'OUTROS'."
        )
    if cores_em_texto:
        falhas.append(
            f"Não descrevas cores em texto (encontrei: {', '.join(sorted(cores_em_texto))}). O sinal lê-se "
            "pela posição das barras face à linha 0 e pelos rótulos numéricos."
        )
    if sem_suporte:
        falhas.append(
            f"Palavras sem suporte nos dados (encontrei: {', '.join(sorted(sem_suporte))}). Os dados só "
            "distinguem 'Baixa tensão' e 'Média/Alta/Muito Alta tensão'; não os chames doméstico, comercial "
            "ou industrial."
        )
    return falhas