"""Criação centralizada do LLM (Gemini), com cache em disco e modelo de reserva.

Uso:
    from src.llm import get_llm, com_reserva
    llm = get_llm()
    chain = prompt | llm | StrOutputParser()
    agente = com_reserva(lambda m: m.bind_tools(FERRAMENTAS))  # com modelo de reserva

Variáveis de ambiente (.env):
    GOOGLE_API_KEY         chave da API (obrigatória)
    GEMINI_MODEL           modelo principal (obrigatório)
    GEMINI_FALLBACK_MODEL  modelo de reserva, usado se o principal falhar (opcional)
    LLM_TIMEOUT            tempo limite de cada pedido, em segundos (opcional, por defeito 240)
"""

import os
import sqlite3
import warnings
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.caches import RETURN_VAL_TYPE, BaseCache
from langchain_core.globals import set_llm_cache
from langchain_core.load import dumps, loads
from langchain_google_genai import ChatGoogleGenerativeAI

# `loads` está em beta no langchain-core; o aviso é irrelevante aqui
warnings.filterwarnings("ignore", message="The function `loads` is in beta")
# Alguns modelos (ex.: flash-lite) ignoram a temperature; o aviso só enche o terminal
warnings.filterwarnings("ignore", message=".*uses fixed sampling defaults.*")

ROOT = Path(__file__).resolve().parents[1]
CACHE_PATH = ROOT / ".llm_cache" / "cache.db"


class DiskCache(BaseCache):
    """Cache de respostas do LLM em SQLite (biblioteca padrão do Python).

    Pedidos idênticos (mesmo prompt e mesma configuração do modelo) são
    respondidos a partir do disco, sem chamar a API. Isto poupa quota e
    permite repetir o pipeline sem rede.
    """

    def __init__(self, path: Path = CACHE_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS cache ("
            "prompt TEXT, llm TEXT, response TEXT, PRIMARY KEY (prompt, llm))"
        )
        self._conn.commit()

    def lookup(self, prompt: str, llm_string: str) -> RETURN_VAL_TYPE | None:
        row = self._conn.execute(
            "SELECT response FROM cache WHERE prompt = ? AND llm = ?",
            (prompt, llm_string),
        ).fetchone()
        return loads(row[0], allowed_objects="core") if row else None

    def update(self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO cache VALUES (?, ?, ?)",
            (prompt, llm_string, dumps(return_val)),
        )
        self._conn.commit()

    def clear(self, **kwargs) -> None:
        self._conn.execute("DELETE FROM cache")
        self._conn.commit()


def _build(model: str, cache: bool | None = None) -> ChatGoogleGenerativeAI:
    # temperature=0 para respostas o mais determinísticas possível
    # cache=False desliga a cache neste modelo (útil para pedidos com imagens grandes)
    return ChatGoogleGenerativeAI(
        model=model,
        temperature=0,
        timeout=int(os.getenv("LLM_TIMEOUT", "240")),  # segundos; pedidos grandes demoram
        max_retries=3,
        cache=cache,
    )


def _config() -> str:
    load_dotenv()
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("Falta GOOGLE_API_KEY no ficheiro .env")
    model = os.getenv("GEMINI_MODEL")
    if not model:
        raise RuntimeError("Falta GEMINI_MODEL no ficheiro .env")
    return model


def get_llm(use_cache: bool = True, cache: bool | None = None) -> ChatGoogleGenerativeAI:
    """Devolve o modelo principal (aceita .bind_tools e .with_structured_output).

    use_cache: liga a cache global em disco.
    cache:     False desliga a cache só neste modelo; None segue a cache global.
    """
    model = _config()
    if use_cache:
        set_llm_cache(DiskCache())
    return _build(model, cache)


def com_reserva(montar, cache: bool | None = None):
    """Aplica `montar` ao modelo principal e ao de reserva e encadeia os dois.

    O resultado de `with_fallbacks` não tem .bind_tools nem .with_structured_output,
    por isso a configuração do modelo é passada como função:

        agente = com_reserva(lambda m: m.bind_tools(FERRAMENTAS))
        avaliador = com_reserva(lambda m: m.with_structured_output(Avaliacao))

    Sem GEMINI_FALLBACK_MODEL no .env, devolve só o principal.
    Com cache=False, estes modelos não usam a cache em disco.
    """
    principal = montar(get_llm(cache=cache))
    reserva = os.getenv("GEMINI_FALLBACK_MODEL")
    if reserva and reserva != os.getenv("GEMINI_MODEL"):
        return principal.with_fallbacks([montar(_build(reserva, cache))])
    return principal