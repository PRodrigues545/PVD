FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
# Backend sem ecrã para o Matplotlib
ENV MPLBACKEND=Agg

# Versões fixas: são as usadas para gerar as figuras finais da Fase 2
RUN pip install --no-cache-dir \
    pandas==3.1.2 \
    numpy==2.4.6 \
    seaborn==0.13.2 \
    matplotlib==3.11.2 \
    scipy==1.17.1 \
    statsmodels==0.15.0 \
    squarify==0.4.5 \
    colorspacious==1.1.2 \
    tabulate==0.10.0

RUN useradd -m -s /bin/bash sandboxuser

WORKDIR /workspace
RUN chown -R sandboxuser:sandboxuser /workspace

USER sandboxuser

# Mantém o contentor vivo à espera de comandos do agente
CMD ["tail", "-f", "/dev/null"]