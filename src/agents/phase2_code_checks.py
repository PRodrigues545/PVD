"""Verificações determinísticas (sem LLM) ao script generate_charts_p2.py da Fase 2.

Recebe o código e o plano aprovado (lista de dicionários com id, figura, geometria, escala_log) e devolve
uma lista de falhas; lista vazia significa que o código cumpre as regras e o plano.
"""

import ast
import re

from src.agents.code_checks import _argumento_titulo, _e_calculado, _tem_formato_ingles

# Chamadas que implementam cada geometria. Cada geometria do plano tem de aparecer o número exato de vezes
# previsto (e as que o plano não inclui não podem aparecer), o que impede, por exemplo, barras onde o plano
# pede um dot plot.
CHAMADA_DA_GEOMETRIA = {
    "barras": "sns.barplot",
    "barras_agrupadas": "sns.barplot",
    "dot_plot": "sns.pointplot",
    "dot_plot_topn": "sns.pointplot",
    "heatmap": "sns.heatmap",
    "histograma_densidade": "sns.histplot",
    "strip": "sns.stripplot",
    "violin": "sns.violinplot",
    "boxplot": "sns.boxplot",
    "ridgeline": "ridgeline",
    "treemap": "treemap_aninhado",
    "mosaic": "mosaic",
}
TODAS_AS_CHAMADAS = sorted(set(CHAMADA_DA_GEOMETRIA.values()))

FUNCOES_AUXILIARES = {"ridgeline": "def ridgeline(", "treemap": "def treemap_aninhado("}

PROIBIDO = {
    "plt.suptitle(": "Não uses plt.suptitle: usa a função titulo().",
    "fig.text(": "Não uses fig.text: usa a função titulo() ou ax.annotate.",
    ".bar(": "Não uses .bar(: usa sns.barplot.",
    ".barh(": "Não uses .barh(: usa sns.barplot.",
    ".hist(": "Não uses .hist(: usa sns.histplot.",
    ".scatter(": "Não uses .scatter(: esta fase não tem dispersões.",
    "plt.pie(": "Não uses gráficos circulares.",
    "subplots_adjust(": "Não uses subplots_adjust: usa plt.tight_layout() e savefig(..., bbox_inches=\"tight\").",
    "projection=\"3d\"": "Sem gráficos 3D.",
    "ascending=True": "Ordena sempre do maior para o menor (ascending=False): o maior fica em cima.",
    "}%": "Escreve as percentagens com espaço antes do símbolo: {valor} %, nunca {valor}%.",
}

PALETAS_PROIBIDAS = re.compile(r"\b(jet|rainbow|hsv|Spectral|gist_rainbow|nipy_spectral|turbo)\b")
PALAVRAS_COR = re.compile(r"\b(azul|azuis|vermelh\w*|laranja)\b", re.IGNORECASE)
PALAVRAS_SEM_SUPORTE = re.compile(r"\b(dom[eé]stic\w*|industri\w*|comerci\w*)\b", re.IGNORECASE)


def _nome_chamada(no: ast.Call) -> str:
    """'sns.barplot' para sns.barplot(...), 'ridgeline' para ridgeline(...), '' se for outra coisa."""
    f = no.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        if isinstance(f.value, ast.Name):
            return f"{f.value.id}.{f.attr}"
        return f.attr
    return ""


def _kw(chamada: ast.Call, nome: str):
    for k in chamada.keywords:
        if k.arg == nome:
            return k.value
    return None


def _e_zero(no) -> bool:
    return isinstance(no, ast.Constant) and no.value in (0, 0.0)


def verificar_codigo_fase2(codigo: str, plano: list[dict]) -> list[str]:
    falhas = [msg for padrao, msg in PROIBIDO.items() if padrao in codigo]
    if "def fmt_pt(" not in codigo:
        falhas.append("Define e usa a função fmt_pt() descrita nas regras.")
    if "def titulo(" not in codigo:
        falhas.append("Define e usa a função titulo() descrita nas regras.")
    geometrias = [p["geometria"] for p in plano]
    for geo, assinatura in (("ridgeline", FUNCOES_AUXILIARES["ridgeline"]), ("treemap", FUNCOES_AUXILIARES["treemap"])):
        if geo in geometrias and assinatura not in codigo:
            falhas.append(f"O plano inclui {geo}: define a função {assinatura[4:-1]}() exatamente como nas regras.")
    if "u2212" not in codigo and "\u2212" not in codigo:
        falhas.append(
            "fmt_pt tem de escrever o sinal negativo com o sinal de menos (U+2212): .replace(\"-\", \"\\u2212\")."
        )
    for p in plano:
        if p["figura"] not in codigo:
            falhas.append(f"{p['id']}: não encontrei o nome do ficheiro '{p['figura']}' em nenhum savefig.")
    if PALETAS_PROIBIDAS.search(codigo):
        falhas.append(f"Paleta proibida no código: {', '.join(sorted(set(PALETAS_PROIBIDAS.findall(codigo))))}.")

    try:
        arvore = ast.parse(codigo)
    except SyntaxError as erro:
        return falhas + [f"O script tem um erro de sintaxe: {erro}"]

    n_prints = sum(1 for no in ast.walk(arvore) if isinstance(no, ast.Call) and _nome_chamada(no) == "print")
    if n_prints < 6:
        falhas.append(
            f"Imprime os valores de cada título com print() (um por figura, no mínimo 6; encontrei {n_prints}): "
            "o resumo final só pode citar números impressos."
        )

    atribuicoes = {}
    for no in ast.walk(arvore):
        if isinstance(no, ast.Assign):
            for alvo in no.targets:
                if isinstance(alvo, ast.Name):
                    atribuicoes[alvo.id] = no.value

    dentro_de_funcoes = {id(n) for f in ast.walk(arvore) if isinstance(f, ast.FunctionDef) for n in ast.walk(f)}
    contagem = {nome: 0 for nome in TODAS_AS_CHAMADAS}
    chamadas = {nome: [] for nome in TODAS_AS_CHAMADAS}
    n_titulos = 0
    n_e_outros = 0
    zeros = 0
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
            nome = _nome_chamada(no)
            if nome in contagem:
                contagem[nome] += 1
                chamadas[nome].append(no)
            if (nome.endswith(".set_ylim") or nome.endswith(".set_xlim")) and id(no) not in dentro_de_funcoes:
                if (no.args and _e_zero(no.args[0])) or _e_zero(_kw(no, "bottom")) or _e_zero(_kw(no, "left")):
                    zeros += 1
            if nome == "titulo":
                arg = _argumento_titulo(no)
                if arg is None:
                    continue
                n_titulos += 1
                textos = [arg] + ([no.args[2]] if len(no.args) >= 3 else [])
                if any(_tem_formato_ingles(t, atribuicoes) for t in textos):
                    falhas.append(
                        f"Linha {no.lineno}: o título ou subtítulo usa especificadores como :.1f, que escrevem "
                        "o ponto decimal. Usa fmt_pt(valor, casas) dentro da f-string."
                    )
                if not _e_calculado(arg, atribuicoes):
                    falhas.append(
                        f"Linha {no.lineno}: o título passado a titulo() tem de ser uma f-string com pelo "
                        "menos um valor calculado nos dados."
                    )

    # O plano manda: cada geometria o número exato de vezes, e nenhuma outra.
    esperado = {nome: 0 for nome in TODAS_AS_CHAMADAS}
    for geo in geometrias:
        esperado[CHAMADA_DA_GEOMETRIA[geo]] += 1
    for nome in TODAS_AS_CHAMADAS:
        if contagem[nome] != esperado[nome]:
            falhas.append(
                f"O plano aprovado prevê {esperado[nome]} figura(s) com {nome}() e encontrei {contagem[nome]} "
                "chamada(s). Usa a geometria do plano em cada figura, e só essa."
            )

    # Requisitos específicos de cada geometria
    for geo in ("histograma_densidade",):
        for c in chamadas["sns.histplot"]:
            kde = _kw(c, "kde")
            if not (isinstance(kde, ast.Constant) and kde.value is True):
                falhas.append(f"Linha {c.lineno}: sns.histplot tem de levar kde=True (histograma com curva de densidade).")
            escala = any(p["escala_log"] for p in plano if p["geometria"] == geo)
            log = _kw(c, "log_scale")
            tem_log = log is not None and not (isinstance(log, ast.Constant) and log.value in (False, None))
            if escala and not tem_log:
                falhas.append(f"Linha {c.lineno}: o plano pede escala logarítmica: sns.histplot(..., log_scale=True).")
            if tem_log and not escala:
                falhas.append(f"Linha {c.lineno}: o plano não pede escala logarítmica: tira o log_scale.")
    for c in chamadas["sns.pointplot"]:
        ls = _kw(c, "linestyle")
        if not (isinstance(ls, ast.Constant) and ls.value in ("none", "None", "")):
            falhas.append(f"Linha {c.lineno}: o dot plot é um sns.pointplot sem linha: acrescenta linestyle=\"none\".")
    n_barras = sum(1 for g in geometrias if g in ("barras", "barras_agrupadas"))
    n_dot = sum(1 for g in geometrias if g in ("dot_plot", "dot_plot_topn"))
    if zeros < n_barras + n_dot:
        falhas.append(
            "As barras (e, nesta implementação, o dot plot) têm de ter o eixo do valor a começar em zero: "
            "ax.set_ylim(0, ...) nas barras verticais e ax.set_xlim(0, ...) no dot plot. "
            f"Esperava {n_barras + n_dot} chamadas a set_ylim/set_xlim com 0 e encontrei {zeros}."
        )
    for c in chamadas["sns.barplot"]:
        if _kw(c, "edgecolor") is None:
            falhas.append(f"Linha {c.lineno}: sns.barplot precisa de edgecolor=\"#555555\" e linewidth=0.6.")

    if n_titulos < len(plano):
        falhas.append(f"Chama titulo() uma vez por figura ({len(plano)} chamadas); encontrei {n_titulos}.")
    if n_e_outros != 1:
        falhas.append(
            f"A coluna e_outros só deve ser usada UMA vez (conc = df[~df['e_outros']], para as figuras ao nível do "
            f"concelho); encontrei {n_e_outros} usos (contam também menções em textos)."
        )
    if cores_em_texto:
        falhas.append(f"Não descrevas cores em texto (encontrei: {', '.join(sorted(cores_em_texto))}).")
    if sem_suporte:
        falhas.append(
            f"Palavras sem suporte nos dados (encontrei: {', '.join(sorted(sem_suporte))}). Os dados só "
            "distinguem 'Baixa tensão' e 'Média/Alta/Muito Alta tensão'."
        )
    return falhas
