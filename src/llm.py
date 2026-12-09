"""Criação centralizada do LLM (Gemini) com cache em disco, tempo limite alargado e modelo de reserva.

- GEMINI_MODEL: modelo principal (ex.: gemini-3.8-flash)
- GEMINI_FALLBACK_MODEL: modelo de reserva usado quando o principal falha (ex.: gemini-3.5-flash-lite)
- LLM_TIMEOUT: tempo limite por pedido, em segundos (por defeito 240)

Uso:
    from src.llm import get_llm, com_reserva
"""

import json
import os
import sqlite3
import warnings
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from dotenv import load_dotenv
from langchain_core.caches import RETURN_VAL_TYPE, BaseCache
from langchain_core.load import dumps, loads
from langchain_google_genai import ChatGoogleGenerativeAI

# O gemini-3.5-flash-lite ignora "temperature"; o aviso é inofensivo.
warnings.filterwarnings("ignore", message=".*uses fixed sampling defaults.*")

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / ".llm_cache"
CACHE_DB = CACHE_DIR / "cache.db"


# --------------------------------------------------------------------------------------
# Cache em disco (SQLite), sem depender do langchain-community
# --------------------------------------------------------------------------------------
class DiskCache(BaseCache):
    """Guarda as respostas do LLM em SQLite, para repetir execuções sem voltar a pagar/esperar."""

    def __init__(self, caminho: Path = CACHE_DB):
        caminho.parent.mkdir(parents=True, exist_ok=True)
        self.caminho = str(caminho)
        with self._ligar() as con:
            con.execute(
                "CREATE TABLE IF NOT EXISTS cache ("
                "prompt TEXT NOT NULL, llm TEXT NOT NULL, valor TEXT NOT NULL, "
                "PRIMARY KEY (prompt, llm))"
            )

    def _ligar(self) -> sqlite3.Connection:
        return sqlite3.connect(self.caminho)

    def lookup(self, prompt: str, llm_string: str) -> Optional[RETURN_VAL_TYPE]:
        with self._ligar() as con:
            linha = con.execute(
                "SELECT valor FROM cache WHERE prompt = ? AND llm = ?", (prompt, llm_string)
            ).fetchone()
        if linha is None:
            return None
        try:
            return [loads(g, allowed_objects="core") for g in json.loads(linha[0])]
        except Exception:
            return None  # entrada ilegível: trata como se não existisse

    def update(self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE) -> None:
        try:
            valor = json.dumps([dumps(g) for g in return_val])
        except Exception:
            return  # se não der para serializar, simplesmente não guarda
        with self._ligar() as con:
            con.execute(
                "INSERT OR REPLACE INTO cache (prompt, llm, valor) VALUES (?, ?, ?)",
                (prompt, llm_string, valor),
            )

    def clear(self, **kwargs: Any) -> None:
        with self._ligar() as con:
            con.execute("DELETE FROM cache")


_CACHE = DiskCache()


# --------------------------------------------------------------------------------------
# Construção dos modelos
# --------------------------------------------------------------------------------------
def _config() -> tuple[str, Optional[str]]:
    """Carrega o .env e devolve (modelo principal, modelo de reserva ou None)."""
    load_dotenv()
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY não definida. Preenche-a no ficheiro .env.")
    principal = os.getenv("GEMINI_MODEL")
    if not principal:
        raise RuntimeError("GEMINI_MODEL não definido. Preenche-o no ficheiro .env.")
    reserva = os.getenv("GEMINI_FALLBACK_MODEL") or None
    return principal, reserva


def _build(model: str, cache: Optional[BaseCache] = None) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=model,
        temperature=0,
        timeout=int(os.getenv("LLM_TIMEOUT", "240")),
        max_retries=3,
        cache=cache,
    )


def get_llm(use_cache: bool = True, cache: Optional[BaseCache] = None) -> ChatGoogleGenerativeAI:
    """Modelo principal simples (sem reserva)."""
    principal, _ = _config()
    if cache is None and use_cache:
        cache = _CACHE
    return _build(principal, cache)


def com_reserva(montar: Callable[[Any], Any], cache: Optional[BaseCache] = None, use_cache: bool = True):
    """Aplica `montar` (ex.: bind_tools, with_structured_output) ao modelo principal e ao de reserva.

    O with_fallbacks() devolve um objeto sem .bind_tools nem .with_structured_output, por isso
    a configuração é feita primeiro em cada modelo e só depois são ligados em cadeia.
    """
    principal, reserva = _config()
    if cache is None and use_cache:
        cache = _CACHE

    modelo_principal = montar(_build(principal, cache))
    if not reserva or reserva == principal:
        return modelo_principal

    modelo_reserva = montar(_build(reserva, cache))
    return modelo_principal.with_fallbacks([modelo_reserva])