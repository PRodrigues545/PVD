"""Ferramentas do agente: executam dentro do contentor Docker `analysis-sandbox`.

Adaptado do exemplo do professor.
"""

import io
import tarfile

import docker
from langchain_core.tools import tool

CONTAINER_NAME = "analysis-sandbox"
TIMEOUT_COMANDO = "60s"


def _obter_contentor():
    # O cliente é criado aqui (e não ao importar) para só ligar ao Docker quando é preciso
    try:
        return docker.from_env().containers.get(CONTAINER_NAME)
    except docker.errors.NotFound:
        raise RuntimeError(
            f"Contentor '{CONTAINER_NAME}' não encontrado. Corre o 'docker run' do README."
        )


@tool
def listar_ficheiros_workspace() -> str:
    """Lista os ficheiros em /workspace (scripts e imagens) e em /data (dados, só leitura)."""
    container = _obter_contentor()
    _, output = container.exec_run("ls -la /workspace /data")
    return output.decode("utf-8", errors="replace")


@tool
def guardar_script_python(nome_ficheiro: str, codigo: str) -> str:
    """
    Guarda um script Python dentro de /workspace no contentor Docker.
    Usa esta ferramenta para escrever os scripts de exploração e de geração de gráficos.
    """
    if not nome_ficheiro.endswith(".py"):
        nome_ficheiro += ".py"

    # Só o nome do ficheiro: evita caminhos relativos
    nome_limpo = nome_ficheiro.replace("\\", "/").split("/")[-1]
    container = _obter_contentor()

    # Ficheiro tar em memória (forma segura de escrever ficheiros com o Docker SDK)
    tar_stream = io.BytesIO()
    with tarfile.open(fileobj=tar_stream, mode="w") as tar:
        dados_bytes = codigo.encode("utf-8")
        tarinfo = tarfile.TarInfo(name=nome_limpo)
        tarinfo.size = len(dados_bytes)
        tar.addfile(tarinfo, io.BytesIO(dados_bytes))

    tar_stream.seek(0)
    container.put_archive("/workspace", tar_stream)
    return f"Ficheiro '/workspace/{nome_limpo}' guardado com sucesso."


@tool
def executar_comando_terminal(comando: str) -> str:
    """
    Executa um comando bash dentro do contentor, em /workspace, e devolve o resultado.
    Se um script Python falhar, devolve o Traceback completo para corrigires o código.
    """
    container = _obter_contentor()
    cmd_seguro = ["timeout", TIMEOUT_COMANDO, "bash", "-c", comando]

    exit_code, output = container.exec_run(
        cmd_seguro,
        workdir="/workspace",
        user="root",  # evita erros de permissões nos volumes montados
        environment={"PYTHONWARNINGS": "ignore"},
        demux=True,
    )

    stdout, stderr = output
    texto_stdout = stdout.decode("utf-8", errors="replace") if stdout else ""
    texto_stderr = stderr.decode("utf-8", errors="replace") if stderr else ""

    # Torna os ficheiros gerados (.png) acessíveis ao utilizador
    container.exec_run("chmod -R 777 /workspace", user="root")

    resultado = f"Exit Code: {exit_code}\n"
    if exit_code == 124:
        resultado += f"(Tempo limite de {TIMEOUT_COMANDO} excedido.)\n"
    if texto_stdout:
        resultado += f"--- STDOUT ---\n{texto_stdout}\n"
    if texto_stderr:
        resultado += f"--- STDERR / TRACEBACK ---\n{texto_stderr}\n"
    return resultado


FERRAMENTAS = [listar_ficheiros_workspace, guardar_script_python, executar_comando_terminal]