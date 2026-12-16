"""Regras determinísticas de escolha da geometria (Fase 2), a partir do perfil dos dados.

Não usa modelos de linguagem. É a fonte de verdade que o nó verificador_plano usa para confirmar
(ou corrigir) as escolhas do planeador (LLM), segundo Wilke (caps. 6 a 11).
Só depende da biblioteca padrão: corre no computador, sem pandas.
"""

LIMITE_BARRAS = 10  # até 10 categorias: barras; acima, as barras ficam longas e pesadas
LIMITE_DOT_PLOT = 30  # 11 a 30 categorias: dot plot; acima, só as N maiores
MIN_N_HISTOGRAMA = 30  # com menos observações, o histograma é instável
LIMITE_VIOLIN = 6  # até 6 grupos: violin; 7 a 25: ridgeline; acima, boxplot
LIMITE_RIDGELINE = 25
MIN_N_RIDGELINE = 5  # observações mínimas por grupo para uma densidade
LIMITE_MOSAIC = 6  # até 6 categorias no nível exterior: mosaic; acima, treemap
LIMITE_HEATMAP_LINHAS = 30
LIMITE_HEATMAP_CELULAS = 400

GEOMETRIAS = [
    "barras",
    "dot_plot",
    "dot_plot_topn",
    "heatmap",
    "barras_agrupadas",
    "histograma_densidade",
    "strip",
    "violin",
    "ridgeline",
    "boxplot",
    "treemap",
    "mosaic",
]

TIPOS = ["quantidade_1d", "matriz_2d", "distribuicao_1d", "distribuicao_por_grupo", "proporcoes_aninhadas"]


def geometria_esperada(analise: dict) -> tuple[str, str]:
    """Devolve (geometria, razão) para uma análise do perfil. A razão cita o critério numérico."""
    t = analise["tipo"]
    if t == "quantidade_1d":
        k = analise["k"]
        if k <= LIMITE_BARRAS:
            return "barras", f"{k} categorias (≤ {LIMITE_BARRAS}): barras, com eixo a começar em zero"
        if k <= LIMITE_DOT_PLOT:
            return "dot_plot", f"{k} categorias ({LIMITE_BARRAS + 1} a {LIMITE_DOT_PLOT}): dot plot ordenado"
        return "dot_plot_topn", f"{k} categorias (> {LIMITE_DOT_PLOT}): dot plot só com as maiores"
    if t == "matriz_2d":
        kl, kc = analise["k_linhas"], analise["k_colunas"]
        if kl * kc <= LIMITE_HEATMAP_CELULAS and kl <= LIMITE_HEATMAP_LINHAS and kl > 4:
            return "heatmap", f"matriz {kl}x{kc} ({kl * kc} células): heatmap"
        return "barras_agrupadas", f"matriz {kl}x{kc} fora dos limites do heatmap: barras agrupadas"
    if t == "distribuicao_1d":
        n = analise["n"]
        if n >= MIN_N_HISTOGRAMA:
            return "histograma_densidade", f"{n} observações (≥ {MIN_N_HISTOGRAMA}): histograma com densidade"
        return "strip", f"{n} observações (< {MIN_N_HISTOGRAMA}): pontos individuais"
    if t == "distribuicao_por_grupo":
        k, mn = analise["k"], analise["n_min_grupo"]
        if k <= LIMITE_VIOLIN:
            return "violin", f"{k} grupos (≤ {LIMITE_VIOLIN}): violin plot"
        if k <= LIMITE_RIDGELINE and mn >= MIN_N_RIDGELINE:
            return "ridgeline", f"{k} grupos ({LIMITE_VIOLIN + 1} a {LIMITE_RIDGELINE}), cada um com pelo menos {MIN_N_RIDGELINE} observações: ridgeline"
        return "boxplot", f"{k} grupos fora dos limites do ridgeline: boxplot"
    if t == "proporcoes_aninhadas":
        k = analise["k_exterior"]
        if k <= LIMITE_MOSAIC:
            return "mosaic", f"{k} categorias exteriores (≤ {LIMITE_MOSAIC}): mosaic"
        return "treemap", f"{k} categorias exteriores (> {LIMITE_MOSAIC}): treemap aninhado"
    raise ValueError(f"tipo desconhecido: {t}")


def escala_log(analise: dict) -> bool:
    """Distribuições muito assimétricas pedem escala logarítmica (Wilke, cap. 3)."""
    return bool(analise.get("assimetria", 0) > 1.0 and analise.get("razao_max_min", 1) > 10)


def plano_por_regras(perfil: dict) -> list[dict]:
    plano = []
    for a in perfil["analises"]:
        geo, razao = geometria_esperada(a)
        plano.append(
            {
                "id": a["id"],
                "figura": a["figura"],
                "geometria": geo,
                "justificacao": razao,
                "escala_log": escala_log(a),
            }
        )
    return plano


def comparar_planos(proposto: list[dict], perfil: dict) -> list[str]:
    """Devolve as divergências entre o plano proposto (LLM) e as regras. Lista vazia = plano válido."""
    erros = []
    esperado = {p["id"]: p for p in plano_por_regras(perfil)}
    dado = {d["id"]: d for d in proposto}
    for i, e in esperado.items():
        if i not in dado:
            erros.append(f"{i}: falta a decisão (esperado: {e['geometria']}).")
        elif dado[i]["geometria"] != e["geometria"]:
            erros.append(
                f"{i}: escolheste '{dado[i]['geometria']}', mas o critério dá '{e['geometria']}' ({e['justificacao']})."
            )
        elif bool(dado[i].get("escala_log", False)) != e["escala_log"]:
            erros.append(
                f"{i}: escala_log={dado[i].get('escala_log', False)}, mas o critério dá {e['escala_log']} "
                "(assimetria superior a 1 e razão máximo/mínimo superior a 10)."
            )
    for i in dado:
        if i not in esperado:
            erros.append(f"{i}: análise inexistente no perfil.")
    return erros
