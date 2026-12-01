# PVD



# Programação para Visualização de Dados — Projeto de Avaliação

Mestrado em Engenharia Informática (IPCA/EST), 2026/2027.
Portefólio reprodutível de gráficos estáticos com pipelines LangChain/LangGraph,
sobre os consumos faturados de energia elétrica por município (E-REDES).

## Preparar o ambiente

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Cria um ficheiro `.env` a partir do `.env.example` e preenche `GOOGLE_API_KEY` e `GEMINI_MODEL`.

## Dados

Descarrega o CSV "Consumos faturados por município" no portal Open Data da E-REDES
(https://e-redes.opendatasoft.com, separador Exportar, depois CSV)
e coloca-o em `data/raw/`.

## Teste rápido da API

```powershell
python -m src.smoke_test
```
