"""Corre o grafo da Fase 2 e guarda tudo o que aparece no terminal em outputs/logs/phase2_run.txt (UTF-8).

Uso (da raiz do projeto, com o contentor analysis-sandbox ativo):
    python run_phase2.py
"""

import runpy
import sys
from datetime import datetime
from pathlib import Path

LOG = Path(__file__).resolve().parent / "outputs" / "logs" / "phase2_run.txt"


class Tee:
    """Escreve no terminal e no ficheiro de log ao mesmo tempo."""

    def __init__(self, terminal, ficheiro):
        self.terminal = terminal
        self.ficheiro = ficheiro

    def write(self, texto):
        self.terminal.write(texto)
        self.ficheiro.write(texto)
        self.ficheiro.flush()
        return len(texto)

    def flush(self):
        self.terminal.flush()
        self.ficheiro.flush()

    def __getattr__(self, nome):
        return getattr(self.terminal, nome)


if __name__ == "__main__":
    LOG.parent.mkdir(parents=True, exist_ok=True)
    for fluxo in (sys.__stdout__, sys.__stderr__):
        try:
            fluxo.reconfigure(errors="replace")  # nunca rebentar por causa de um carácter no terminal
        except Exception:
            pass
    with open(LOG, "w", encoding="utf-8") as ficheiro:
        sys.stdout = Tee(sys.__stdout__, ficheiro)
        sys.stderr = Tee(sys.__stderr__, ficheiro)
        print(f"# Execução iniciada em {datetime.now():%Y-%m-%d %H:%M:%S}")
        try:
            runpy.run_module("src.agents.phase2_graph", run_name="__main__")
        finally:
            sys.stdout = sys.__stdout__
            sys.stderr = sys.__stderr__
