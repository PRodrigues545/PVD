"""Grafo LangGraph da Parte I, Fase 2: quantidades, distribuições e proporções (caps. 6 a 11 de Wilke).

Fluxo:
    START -> perfilador -> planeador -> verificador_plano
        verificador_plano reprova -> planeador (com as divergências); após o limite, usa o plano das regras
        verificador_plano aprova  -> agente
    agente <-> ferramentas (Docker)
    agente (sem chamadas a ferramentas) -> validador_codigo -> auditoria_cores -> revisor_visual -> END
    Se o validador, a auditoria ou o revisor reprovam, o controlo volta ao agente com instruções de correção.

A geometria de cada figura (barras, dot plot, heatmap, histograma, ridgeline, treemap...) não é escolhida
pelo agente que escreve o código: sai do perfil dos dados (cardinalidade e volume), é proposta por um LLM
(planeador), confirmada por regras determinísticas (verificador_plano) e depois imposta ao código pelo
validador. Falhas temporárias da API (503, 504) são repetidas com espera crescente (RetryPolicy).

Correr da raiz do projeto (com o contentor analysis-sandbox ativo):
    python -m src.agents.phase2_graph
"""

import base64
import json
import shutil
from pathlib import Path
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import RetryPolicy
from pydantic import BaseModel, Field

from src.agents.docker_tools import FERRAMENTAS, executar_comando_terminal, guardar_script_python
from src.agents.phase2_code_checks import verificar_codigo_fase2
from src.agents.phase2_prompts import (
    PROMPT_AUDITOR_CORES,
    PROMPT_PLANEADOR,
    PROMPT_REVISOR_VISUAL,
    SCRIPT_FINAL,
    SYSTEM_PROMPT,
)
from src.agents.geometry_rules import comparar_planos, plano_por_regras
from src.llm import com_reserva

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT / "workspace"
SAIDA = ROOT / "outputs" / "figures" / "phase2"
SAIDA_SCRIPTS = ROOT / "outputs" / "scripts" / "phase2"
LOGS = ROOT / "outputs" / "logs"
SCRIPT = SCRIPT_FINAL
PERFILADOR = Path(__file__).with_name("profiler.py")

MAX_PLANOS = 2  # máximo de reprovações do verificador do plano (depois usa-se o plano das regras)
MAX_VALIDACOES_CODIGO = 3  # máximo de reprovações do validador de código
MAX_AUDITORIAS = 2  # máximo de reprovações do auditor de cores
MAX_REVISOES_VISUAIS = 4  # máximo de reprovações do revisor visual

# Repetição de um nó quando o LLM falha (sobrecarga, tempo limite): espera 5, 10, 20, 40 s
RETRY = RetryPolicy(
    max_attempts=5,
    initial_interval=5.0,
    backoff_factor=2.0,
    max_interval=60.0,
    retry_on=Exception,
)


# --------------------------------------------------------------------------------------
# Estado e esquemas estruturados
# --------------------------------------------------------------------------------------
class Estado(MessagesState):
    perfil: dict
    plano: list
    feedback_plano: str
    tentativas_plano: int
    aprovado_plano: bool
    aprovado_codigo: bool
    aprovado_cores: bool
    aprovado_visualmente: bool
    tentativas_codigo: int
    tentativas_cores: int
    tentativas_visuais: int


class DecisaoGeometria(BaseModel):
    id: str = Field(description="Identificador da análise, ex.: Q1")
    geometria: Literal[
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
    justificacao: str = Field(description="Uma frase que cita os números do perfil (cardinalidade, n...)")
    escala_log: bool = Field(description="True se a variável pede escala logarítmica; False quando não se aplica")


class PlanoGeometrias(BaseModel):
    decisoes: list[DecisaoGeometria]


class AuditoriaFigura(BaseModel):
    figura: str = Field(description="Nome do ficheiro da figura, ex.: fig6_seasonality.png")
    variavel_cor: str = Field(description="Variável mapeada para a cor (ou 'nenhuma')")
    natureza: Literal["categorica_nominal", "continua_sequencial", "continua_divergente", "outra"]
    paleta_usada: str = Field(description="Paleta ou cor encontrada no código")
    adequada: bool
    problema: str = Field(description="Problema encontrado, ou texto vazio se adequada")


class AuditoriaCores(BaseModel):
    figuras: list[AuditoriaFigura]
    aprovado: bool = Field(description="True só se TODAS as figuras tiverem cores adequadas")
    instrucoes_correcao: str = Field(
        description="Alterações concretas ao código (paletas e parâmetros) para corrigir os problemas"
    )


class AvaliacaoVisual(BaseModel):
    aprovado: bool = Field(
        description="True só se as 6 figuras forem legíveis, sem texto cortado ou sobreposto, "
        "com unidades nos eixos"
    )
    problemas_detetados: list[str]
    instrucoes_correcao_seaborn: str = Field(
        description="Instruções exatas de código Seaborn/Matplotlib para corrigir os defeitos"
    )


# --------------------------------------------------------------------------------------
# Modelos (principal + reserva). O revisor visual não usa cache: as imagens são muito grandes.
# --------------------------------------------------------------------------------------
llm_agente = com_reserva(lambda m: m.bind_tools(FERRAMENTAS))
llm_planeador = com_reserva(lambda m: m.with_structured_output(PlanoGeometrias))
llm_auditor = com_reserva(lambda m: m.with_structured_output(AuditoriaCores))
llm_revisor = com_reserva(lambda m: m.with_structured_output(AvaliacaoVisual), cache=False)


# --------------------------------------------------------------------------------------
# Nós: perfil e plano de geometrias
# --------------------------------------------------------------------------------------
def no_perfilador(state: Estado):
    """Calcula o perfil dos dados dentro do contentor (cardinalidades, n, assimetria). Sem LLM."""
    print(f"\n{'=' * 70}\n[PERFILADOR] a analisar /data/clean_consumption.csv no contentor\n{'=' * 70}")
    guardar_script_python.invoke({"nome_ficheiro": "profiler.py", "codigo": PERFILADOR.read_text(encoding="utf-8")})
    saida = executar_comando_terminal.invoke({"comando": "python3 /workspace/profiler.py"})
    if "<<PERFIL>>" not in saida or "<<FIM>>" not in saida:
        raise RuntimeError(f"O perfilador falhou:\n{saida}")
    bruto = saida.split("<<PERFIL>>", 1)[1].split("<<FIM>>", 1)[0].strip()
    perfil = json.loads(bruto)
    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / "phase2_profile.json").write_text(json.dumps(perfil, ensure_ascii=False, indent=2), encoding="utf-8")
    for a in perfil["analises"]:
        resumo = {k: v for k, v in a.items() if k in ("k", "n", "k_linhas", "k_colunas", "k_exterior", "n_min_grupo")}
        print(f"  {a['id']} {a['tipo']}: {resumo}")
    print()
    return {"perfil": perfil, "tentativas_plano": 0}


def no_planeador(state: Estado):
    """LLM: escolhe a geometria de cada análise a partir do perfil (com as divergências anteriores, se houver)."""
    tentativa = state.get("tentativas_plano", 0) + 1
    print(f"\n{'=' * 70}\n[PLANEADOR] a escolher geometrias (proposta {tentativa})\n{'=' * 70}")
    pedido = "PERFIL DOS DADOS:\n" + json.dumps(state["perfil"], ensure_ascii=False, indent=1)
    if state.get("feedback_plano"):
        pedido += "\n\nA tua proposta anterior foi reprovada:\n" + state["feedback_plano"] + "\nCorrige-a."
    try:
        plano: PlanoGeometrias | None = llm_planeador.invoke(
            [SystemMessage(content=PROMPT_PLANEADOR), HumanMessage(content=pedido)]
        )
    except Exception as erro:  # falha da API ou de parsing: o verificador trata do resto
        print(f"[PLANEADOR] falhou tecnicamente: {erro}")
        plano = None
    decisoes = [d.model_dump() for d in plano.decisoes] if plano is not None else []
    for d in decisoes:
        print(f"  {d['id']}: {d['geometria']} (log={d['escala_log']}) - {d['justificacao']}")
    return {"plano": decisoes}


def _texto_plano(plano: list[dict], perfil: dict) -> str:
    perguntas = {a["id"]: a["pergunta"] for a in perfil["analises"]}
    linhas = ["[PLANO APROVADO DE GEOMETRIAS] Implementa exatamente estas geometrias, uma por figura:"]
    for p in plano:
        linhas.append(
            f"- {p['id']} -> {p['figura']}: {p['geometria']} (escala logarítmica: {'sim' if p['escala_log'] else 'não'}). "
            f"Pergunta: {perguntas[p['id']]} Razão: {p['justificacao']}"
        )
    linhas.append(f"\nProduz as {len(plano)} figuras num único {SCRIPT} e corre-o.")
    return "\n".join(linhas)


def no_verificador_plano(state: Estado):
    """Determinístico: o plano proposto cumpre os critérios de cardinalidade e volume? Senão, volta ao planeador."""
    tentativa = state.get("tentativas_plano", 0) + 1
    perfil = state["perfil"]
    proposto = state.get("plano", [])
    erros = comparar_planos(proposto, perfil)
    print(f"\n{'=' * 70}\n[VERIFICADOR DO PLANO] proposta {tentativa}\n{'=' * 70}")

    if not erros:
        print("[VERIFICADOR DO PLANO] -> APROVADO\n")
        origem = "planeador (aprovado pelas regras)"
        final = plano_por_regras(perfil)
        just = {d["id"]: d["justificacao"] for d in proposto}
        for p in final:
            p["justificacao"] = just.get(p["id"], p["justificacao"])
    elif tentativa >= MAX_PLANOS:
        for e in erros:
            print(f"  - {e}")
        print("[VERIFICADOR DO PLANO] limite de reprovações atingido; a usar o plano das regras.\n")
        origem = f"regras (o planeador falhou {tentativa} vezes)"
        final = plano_por_regras(perfil)
    else:
        for e in erros:
            print(f"  - {e}")
        print("[VERIFICADOR DO PLANO] -> REPROVADO\n")
        return {
            "aprovado_plano": False,
            "tentativas_plano": tentativa,
            "feedback_plano": "\n".join(f"- {e}" for e in erros),
        }

    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / "phase2_plan.json").write_text(
        json.dumps({"origem": origem, "tentativas": tentativa, "plano": final}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "plano": final,
        "aprovado_plano": True,
        "messages": [HumanMessage(content=_texto_plano(final, perfil))],
    }


# --------------------------------------------------------------------------------------
# Nós: agente e avaliadores
# --------------------------------------------------------------------------------------
def no_agente(state: Estado):
    mensagens = state["messages"]
    if not mensagens or not isinstance(mensagens[0], SystemMessage):
        mensagens = [SystemMessage(content=SYSTEM_PROMPT)] + mensagens
    return {"messages": [llm_agente.invoke(mensagens)]}


no_ferramentas = ToolNode(FERRAMENTAS)


def no_validador_codigo(state: Estado):
    """Verificação determinística (sem LLM): o script cumpre as regras e o plano aprovado?"""
    tentativa = state.get("tentativas_codigo", 0) + 1
    caminho = WORKSPACE / SCRIPT

    if not caminho.exists():
        return {
            "messages": [
                HumanMessage(
                    content=f"[VALIDADOR DE CÓDIGO]: não encontrei {SCRIPT} em /workspace. "
                    "Cria-o com guardar_script_python e corre-o."
                )
            ],
            "aprovado_codigo": False,
            "tentativas_codigo": tentativa,
        }

    codigo = caminho.read_text(encoding="utf-8")
    print(f"\n{'=' * 70}\n[VALIDADOR DE CÓDIGO] a verificar {SCRIPT} (tentativa {tentativa})\n{'=' * 70}")

    falhas = verificar_codigo_fase2(codigo, state["plano"])

    if not falhas:
        print("[VALIDADOR DE CÓDIGO] -> APROVADO\n")
        return {"aprovado_codigo": True, "tentativas_codigo": 0}

    for falha in falhas:
        print(f"  - {falha}")
    print("[VALIDADOR DE CÓDIGO] -> REPROVADO\n")

    feedback = HumanMessage(
        content=(
            f"[VALIDAÇÃO DE CÓDIGO REPROVADA - tentativa {tentativa}/{MAX_VALIDACOES_CODIGO}]\n"
            + "\n".join(f"- {f}" for f in falhas)
            + f"\n\nAltera '{SCRIPT}', corre-o outra vez para sobrescrever os PNG e resume."
        )
    )
    return {"messages": [feedback], "aprovado_codigo": False, "tentativas_codigo": tentativa}


def no_auditoria_cores(state: Estado):
    """Lê o código gerado e valida se as cores se adequam à natureza dos dados."""
    tentativa = state.get("tentativas_cores", 0) + 1
    caminho = WORKSPACE / SCRIPT

    if not caminho.exists():
        return {
            "messages": [
                HumanMessage(
                    content=f"[AUDITOR DE CORES]: não encontrei {SCRIPT} em /workspace. "
                    "Cria-o com guardar_script_python e corre-o."
                )
            ],
            "aprovado_cores": False,
            "tentativas_cores": tentativa,
        }

    codigo = caminho.read_text(encoding="utf-8")
    print(f"\n{'=' * 70}\n[AUDITORIA DE CORES] a analisar {SCRIPT} (tentativa {tentativa})\n{'=' * 70}")

    try:
        auditoria: AuditoriaCores | None = llm_auditor.invoke(
            [
                SystemMessage(content=PROMPT_AUDITOR_CORES),
                HumanMessage(content=f"Código a auditar:\n```python\n{codigo}\n```"),
            ]
        )
    except Exception as erro:  # falha da API ou de parsing: não bloqueia o grafo
        print(f"[AUDITORIA DE CORES] falhou tecnicamente: {erro}")
        auditoria = None

    if auditoria is None:
        print("[AUDITORIA DE CORES] sem resultado válido; a seguir para o revisor visual.")
        return {"aprovado_cores": False, "tentativas_cores": MAX_AUDITORIAS}

    for f in auditoria.figuras:
        estado = "OK" if f.adequada else "PROBLEMA"
        print(f"  [{estado}] {f.figura}: cor={f.variavel_cor} ({f.natureza}), paleta={f.paleta_usada}")
        if not f.adequada:
            print(f"      -> {f.problema}")

    if auditoria.aprovado:
        print("[AUDITORIA DE CORES] -> APROVADO\n")
        return {"aprovado_cores": True, "tentativas_cores": 0}

    feedback = HumanMessage(
        content=(
            f"[AUDITORIA DE CORES REPROVADA - tentativa {tentativa}/{MAX_AUDITORIAS}]\n"
            + "\n".join(f"- {f.figura}: {f.problema}" for f in auditoria.figuras if not f.adequada)
            + f"\n\nCorreções obrigatórias:\n{auditoria.instrucoes_correcao}\n\n"
            f"Altera '{SCRIPT}', corre-o outra vez para sobrescrever os PNG e resume."
        )
    )
    print("[AUDITORIA DE CORES] -> REPROVADO\n")
    return {"messages": [feedback], "aprovado_cores": False, "tentativas_cores": tentativa}


def no_revisor_visual(state: Estado):
    """Envia os PNG ao Gemini (multimodal) e avalia a qualidade visual."""
    tentativa = state.get("tentativas_visuais", 0) + 1
    ficheiros = sorted(WORKSPACE.glob("*.png"))

    if not ficheiros:
        return {
            "messages": [
                HumanMessage(
                    content="[REVISOR VISUAL]: não encontrei nenhum .png em /workspace. "
                    f"Corre o {SCRIPT} para criar as imagens."
                )
            ],
            "aprovado_visualmente": False,
            "tentativas_visuais": tentativa,
        }

    blocos = [{"type": "text", "text": PROMPT_REVISOR_VISUAL}]
    for png in ficheiros:
        img_b64 = base64.b64encode(png.read_bytes()).decode("utf-8")
        blocos.append({"type": "text", "text": f"--- Imagem: {png.name} ---"})
        blocos.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}})

    nomes = [p.name for p in ficheiros]
    print(f"\n{'=' * 70}\n[VISUAL QA] a enviar {nomes} ao Gemini (tentativa {tentativa})\n{'=' * 70}")

    try:
        avaliacao: AvaliacaoVisual | None = llm_revisor.invoke([HumanMessage(content=blocos)])
    except Exception as erro:
        print(f"[VISUAL QA] falhou tecnicamente: {erro}")
        avaliacao = None

    if avaliacao is None:
        return {
            "messages": [
                HumanMessage(
                    content="[REVISOR VISUAL]: a avaliação falhou tecnicamente. "
                    f"Confirma que os PNG existem e volta a correr o {SCRIPT}."
                )
            ],
            "aprovado_visualmente": False,
            "tentativas_visuais": tentativa,
        }

    if avaliacao.aprovado:
        print("[VISUAL QA] -> APROVADO\n")
        return {"aprovado_visualmente": True, "tentativas_visuais": tentativa}

    print("[VISUAL QA] -> REPROVADO:")
    for problema in avaliacao.problemas_detetados:
        print(f"  - {problema}")
    print(f"  * Correção pedida: {avaliacao.instrucoes_correcao_seaborn}\n")

    feedback = HumanMessage(
        content=(
            f"[REVISÃO VISUAL REPROVADA - tentativa {tentativa}/{MAX_REVISOES_VISUAIS}]\n"
            f"Problemas nas imagens {nomes}:\n"
            + "\n".join(f"- {p}" for p in avaliacao.problemas_detetados)
            + f"\n\nCorreções obrigatórias:\n{avaliacao.instrucoes_correcao_seaborn}\n\n"
            f"Altera '{SCRIPT}', corre-o outra vez para sobrescrever os PNG e resume."
        )
    )
    return {"messages": [feedback], "aprovado_visualmente": False, "tentativas_visuais": tentativa}


# --------------------------------------------------------------------------------------
# Arestas condicionais
# --------------------------------------------------------------------------------------
def rota_apos_plano(state: Estado) -> Literal["planeador", "agente"]:
    return "agente" if state.get("aprovado_plano", False) else "planeador"


def rota_apos_agente(state: Estado) -> Literal["ferramentas", "validador_codigo"]:
    if state["messages"][-1].tool_calls:
        return "ferramentas"
    return "validador_codigo"


def rota_apos_validacao(state: Estado) -> Literal["agente", "auditoria_cores"]:
    if state.get("aprovado_codigo", False):
        return "auditoria_cores"
    if state.get("tentativas_codigo", 0) >= MAX_VALIDACOES_CODIGO:
        print("[VALIDADOR DE CÓDIGO] limite de reprovações atingido; a seguir para a auditoria de cores.")
        return "auditoria_cores"
    return "agente"


def rota_apos_auditoria(state: Estado) -> Literal["agente", "revisor_visual"]:
    if state.get("aprovado_cores", False):
        return "revisor_visual"
    if state.get("tentativas_cores", 0) >= MAX_AUDITORIAS:
        print("[AUDITORIA DE CORES] limite de reprovações atingido; a seguir para o revisor visual.")
        return "revisor_visual"
    return "agente"


def rota_apos_revisao(state: Estado) -> Literal["agente", "__end__"]:
    if state.get("aprovado_visualmente", False):
        return "__end__"
    if state.get("tentativas_visuais", 0) >= MAX_REVISOES_VISUAIS:
        print("[VISUAL QA] limite de revisões atingido; a terminar.")
        return "__end__"
    return "agente"


# --------------------------------------------------------------------------------------
# Construção do grafo
# --------------------------------------------------------------------------------------
construtor = StateGraph(Estado)
construtor.add_node("perfilador", no_perfilador)
construtor.add_node("planeador", no_planeador, retry_policy=RETRY)
construtor.add_node("verificador_plano", no_verificador_plano)
construtor.add_node("agente", no_agente, retry_policy=RETRY)
construtor.add_node("ferramentas", no_ferramentas)
construtor.add_node("validador_codigo", no_validador_codigo)
construtor.add_node("auditoria_cores", no_auditoria_cores, retry_policy=RETRY)
construtor.add_node("revisor_visual", no_revisor_visual, retry_policy=RETRY)

construtor.add_edge(START, "perfilador")
construtor.add_edge("perfilador", "planeador")
construtor.add_edge("planeador", "verificador_plano")
construtor.add_conditional_edges("verificador_plano", rota_apos_plano)
construtor.add_conditional_edges("agente", rota_apos_agente)
construtor.add_edge("ferramentas", "agente")
construtor.add_conditional_edges("validador_codigo", rota_apos_validacao)
construtor.add_conditional_edges("auditoria_cores", rota_apos_auditoria)
construtor.add_conditional_edges("revisor_visual", rota_apos_revisao, {"agente": "agente", "__end__": END})

grafo = construtor.compile()

PEDIDO = (
    "Produz as 6 figuras da Fase 2 a partir de /data/clean_consumption.csv, seguindo o plano de geometrias "
    "aprovado que recebes a seguir. Começa por explorar os dados."
)


def limpar_workspace() -> None:
    """Apaga scripts e imagens de execuções anteriores (a cópia final fica em outputs/)."""
    WORKSPACE.mkdir(exist_ok=True)
    for padrao in ("*.png", "*.py", "profile.json"):
        for antigo in WORKSPACE.glob(padrao):
            antigo.unlink()


def exportar_resultados() -> None:
    """Copia figuras e scripts do workspace para outputs/."""
    SAIDA.mkdir(parents=True, exist_ok=True)
    SAIDA_SCRIPTS.mkdir(parents=True, exist_ok=True)

    figuras = [p.name for p in sorted(WORKSPACE.glob("*.png"))]
    for png in WORKSPACE.glob("*.png"):
        shutil.copy2(png, SAIDA / png.name)

    final = WORKSPACE / SCRIPT
    if final.exists():
        shutil.copy2(final, SAIDA / SCRIPT)

    # Só os scripts que fazem parte do fluxo (perfil e figuras); os rascunhos do agente (explore.py, etc.) ficam de fora.
    scripts = []
    for nome in ("profiler.py", SCRIPT):
        origem = WORKSPACE / nome
        if origem.exists():
            shutil.copy2(origem, SAIDA_SCRIPTS / nome)
            scripts.append(nome)

    print(f"\nFiguras exportadas para {SAIDA}: {figuras}")
    print(f"Scripts exportados para {SAIDA_SCRIPTS}: {scripts}")


if __name__ == "__main__":
    limpar_workspace()  # evita avaliar imagens ou reaproveitar scripts de execuções anteriores

    print("A iniciar o grafo da Fase 2...\n")
    ultimo = None
    for evento in grafo.stream(
        {
            "messages": [HumanMessage(content=PEDIDO)],
            "tentativas_plano": 0,
            "tentativas_codigo": 0,
            "tentativas_cores": 0,
            "tentativas_visuais": 0,
        },
        config={"recursion_limit": 200},
        stream_mode="values",
    ):
        evento["messages"][-1].pretty_print()
        ultimo = evento

    exportar_resultados()

    if ultimo is not None:
        print("\nResumo da validação:")
        print(f"  Plano aprovado:   {ultimo.get('aprovado_plano', False)}")
        print(f"  Código aprovado:  {ultimo.get('aprovado_codigo', False)}")
        print(f"  Cores aprovadas:  {ultimo.get('aprovado_cores', False)}")
        print(f"  Visual aprovado:  {ultimo.get('aprovado_visualmente', False)}")
        if not ultimo.get("aprovado_visualmente", False):
            print("  AVISO: o revisor visual não aprovou. Confirma as figuras manualmente.")
