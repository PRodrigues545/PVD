"""Grafo LangGraph da Parte I, Fase 1: mapeamento estético, coordenadas e cor.

Fluxo:
    START -> agente <-> ferramentas (Docker)
    agente (sem chamadas a ferramentas) -> validador_codigo -> auditoria_cores -> revisor_visual -> END
    Se o validador, a auditoria ou o revisor reprovam, o controlo volta ao agente com instruções de correção.
    Há um limite de iterações para cada um dos três avaliadores.
    Falhas temporárias da API (503, 504) são repetidas com espera crescente (RetryPolicy).

Correr da raiz do projeto (com o contentor analysis-sandbox ativo):
    python -m src.agents.phase1_graph
"""

import base64
import shutil
from pathlib import Path
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import RetryPolicy
from pydantic import BaseModel, Field

from src.agents.phase1_code_checks import verificar_codigo
from src.agents.docker_tools import FERRAMENTAS
from src.agents.phase1_prompts import PROMPT_AUDITOR_CORES, PROMPT_REVISOR_VISUAL, SYSTEM_PROMPT
from src.llm import com_reserva

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT / "workspace"
SAIDA = ROOT / "outputs" / "figures" / "phase1"
SAIDA_SCRIPTS = ROOT / "outputs" / "scripts" / "phase1"
SCRIPT = "generate_charts.py"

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
    aprovado_codigo: bool
    aprovado_cores: bool
    aprovado_visualmente: bool
    tentativas_codigo: int
    tentativas_cores: int
    tentativas_visuais: int


class AuditoriaFigura(BaseModel):
    figura: str = Field(description="Nome do ficheiro da figura, ex.: fig1_scatter_loglog.png")
    variavel_cor: str = Field(description="Variável mapeada para a cor")
    natureza: Literal["categorica_nominal", "continua_sequencial", "continua_divergente", "outra"]
    paleta_usada: str = Field(description="Paleta ou colormap encontrado no código")
    adequada: bool
    problema: str = Field(description="Problema encontrado, ou texto vazio se adequada")


class AuditoriaCores(BaseModel):
    figuras: list[AuditoriaFigura]
    aprovado: bool = Field(description="True só se TODAS as figuras tiverem escalas de cor adequadas")
    instrucoes_correcao: str = Field(
        description="Alterações concretas ao código (paletas e parâmetros) para corrigir os problemas"
    )


class AvaliacaoVisual(BaseModel):
    aprovado: bool = Field(
        description="True só se as 3 figuras forem legíveis, sem texto cortado ou sobreposto, "
        "com unidades nos eixos e a cumprir as regras de cada figura"
    )
    problemas_detetados: list[str]
    instrucoes_correcao_seaborn: str = Field(
        description="Instruções exatas de código Seaborn/Matplotlib para corrigir os defeitos"
    )


# --------------------------------------------------------------------------------------
# Modelos (principal + reserva). O revisor visual não usa cache: as imagens são muito grandes.
# --------------------------------------------------------------------------------------
llm_agente = com_reserva(lambda m: m.bind_tools(FERRAMENTAS))
llm_auditor = com_reserva(lambda m: m.with_structured_output(AuditoriaCores))
llm_revisor = com_reserva(lambda m: m.with_structured_output(AvaliacaoVisual), cache=False)


# --------------------------------------------------------------------------------------
# Nós
# --------------------------------------------------------------------------------------
def no_agente(state: Estado):
    mensagens = state["messages"]
    if not mensagens or not isinstance(mensagens[0], SystemMessage):
        mensagens = [SystemMessage(content=SYSTEM_PROMPT)] + mensagens
    return {"messages": [llm_agente.invoke(mensagens)]}


no_ferramentas = ToolNode(FERRAMENTAS)


def no_validador_codigo(state: Estado):
    """Verificação determinística (sem LLM): o script cumpre as regras de src/agents/code_checks.py?"""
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

    falhas = verificar_codigo(codigo)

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
    """Lê o código gerado e valida se as escalas de cor se adequam à natureza dos dados."""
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
        # sem veredicto: segue para o revisor visual, mas fica registado que não foi validado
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
construtor.add_node("agente", no_agente, retry_policy=RETRY)
construtor.add_node("ferramentas", no_ferramentas)
construtor.add_node("validador_codigo", no_validador_codigo)
construtor.add_node("auditoria_cores", no_auditoria_cores, retry_policy=RETRY)
construtor.add_node("revisor_visual", no_revisor_visual, retry_policy=RETRY)

construtor.add_edge(START, "agente")
construtor.add_conditional_edges("agente", rota_apos_agente)
construtor.add_edge("ferramentas", "agente")
construtor.add_conditional_edges("validador_codigo", rota_apos_validacao)
construtor.add_conditional_edges("auditoria_cores", rota_apos_auditoria)
construtor.add_conditional_edges("revisor_visual", rota_apos_revisao, {"agente": "agente", "__end__": END})

grafo = construtor.compile()

PEDIDO = (
    "Produz as 3 figuras da Fase 1 descritas no teu prompt, a partir de /data/clean_consumption.csv. "
    "Começa por explorar os dados."
)


def limpar_workspace() -> None:
    """Apaga scripts e imagens de execuções anteriores (a cópia final fica em outputs/)."""
    WORKSPACE.mkdir(exist_ok=True)
    for padrao in ("*.png", "*.py"):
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

    scripts = [p.name for p in sorted(WORKSPACE.glob("*.py"))]
    for py in WORKSPACE.glob("*.py"):
        shutil.copy2(py, SAIDA_SCRIPTS / py.name)

    print(f"\nFiguras exportadas para {SAIDA}: {figuras}")
    print(f"Scripts do agente exportados para {SAIDA_SCRIPTS}: {scripts}")


if __name__ == "__main__":
    limpar_workspace()  # evita avaliar imagens ou reaproveitar scripts de execuções anteriores

    print("A iniciar o grafo da Fase 1...\n")
    ultimo = None
    for evento in grafo.stream(
        {
            "messages": [HumanMessage(content=PEDIDO)],
            "tentativas_codigo": 0,
            "tentativas_cores": 0,
            "tentativas_visuais": 0,
        },
        config={"recursion_limit": 150},
        stream_mode="values",
    ):
        evento["messages"][-1].pretty_print()
        ultimo = evento

    exportar_resultados()

    if ultimo is not None:
        print("\nResumo da validação:")
        print(f"  Código aprovado:  {ultimo.get('aprovado_codigo', False)}")
        print(f"  Cores aprovadas:  {ultimo.get('aprovado_cores', False)}")
        print(f"  Visual aprovado:  {ultimo.get('aprovado_visualmente', False)}")
        if not ultimo.get("aprovado_visualmente", False):
            print("  AVISO: o revisor visual não aprovou. Confirma as figuras manualmente.")