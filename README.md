
# PVD

# Programação para Visualização de Dados — Projeto de Avaliação

Pipeline reprodutível que gera gráficos estáticos sobre os consumos faturados de energia
elétrica por município (E-REDES). Um agente LangGraph com Gemini escreve e executa o código
Python (seaborn) num contentor Docker isolado, e o resultado passa por validadores antes de
ser aceite. As escolhas visuais seguem *Fundamentals of Data Visualization* (Claus Wilke).

## Requisitos

- Python 3.11 ou superior
- Docker
- Chave da API Google Gemini

## Instalação

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Cria um ficheiro `.env` na raiz a partir do `.env.example`:

| Variável                 | Obrigatória | Descrição                                    |
| ------------------------- | ------------ | ---------------------------------------------- |
| `GOOGLE_API_KEY`        | sim          | chave da API Gemini                            |
| `GEMINI_MODEL`          | sim          | modelo principal                               |
| `GEMINI_FALLBACK_MODEL` | não         | modelo de reserva, usado se o principal falhar |

O `.env` não é versionado.

## Dados

Fonte: E-REDES, Open Data, "Consumos faturados por município".
https://e-redes.opendatasoft.com/explore/dataset/3-consumos-faturados-por-municipio-ultimos-10-anos/

Descarrega o CSV (separador Exportar, depois CSV) e coloca-o em `data/raw/`.
Data de descarga: 27-11-2026. O dataset é atualizado, por isso os valores podem mudar.

Limpeza:

```powershell
python -m src.data.clean
```

Normaliza colunas e tipos e grava `data/processed/consumos_limpo.csv`.
Nenhuma linha é apagada: os casos problemáticos ficam marcados em colunas próprias.

| Coluna                 | Significado                                                                      |
| ---------------------- | -------------------------------------------------------------------------------- |
| `e_outros`           | linhas "OUTROS <Distrito></distrito>", que agregam consumo e não são concelhos |
| `freguesia_em_falta` | linhas sem freguesia identificada                                                |
| `valor_negativo`     | correções de faturação (energia negativa)                                    |

## Sandbox Docker

O código gerado pelo agente corre no contentor `analysis-sandbox`, com os dados em `/data`
(só de leitura) e os resultados em `/workspace`.

```powershell
docker compose build
```

## Executar

```powershell
python run_phase1.py
```

O comando corre o grafo, mostra o progresso no terminal e guarda o registo completo em
`outputs/logs/phase1_run.txt`. No fim, imprime o estado dos três validadores.

### Arquitetura

O grafo (LangGraph) tem 5 nós:

| Nó                  | Tipo              | Função                                          |
| -------------------- | ----------------- | ------------------------------------------------- |
| `agente`           | LLM (Gemini)      | explora os dados e escreve `generate_charts.py` |
| `ferramentas`      | código           | executa os comandos no sandbox (60 s por comando) |
| `validador_codigo` | código (`ast`) | verifica as regras de rigor, sem LLM              |
| `auditoria_cores`  | LLM               | audita a escolha de paletas                       |
| `revisor_visual`   | LLM multimodal    | revê os PNG gerados, sem cache                   |

Cada validador tem um limite de reprovações, para o grafo não entrar em ciclo infinito.
As falhas são devolvidas ao agente como mensagens, e este corrige o script e volta a correr.

Tudo o que se consegue verificar por código é verificado por código
(`src/agents/code_checks.py`): funções `sns.*` obrigatórias, escalas `LogNorm` e
`TwoSlopeNorm`, títulos calculados a partir dos dados, formatação numérica portuguesa,
sinal de menos tipográfico, ordenação das barras e posição das anotações.
Os modelos de linguagem só avaliam o que exige olhar para a imagem.

## Figuras

| Ficheiro                           | Conteúdo                                                                             |
| ---------------------------------- | ------------------------------------------------------------------------------------- |
| `fig1_scatter_loglog.png`        | consumo em Baixa tensão vs Média/Alta/Muito Alta por concelho (2025), em escala log |
| `fig2_heatmap_district_year.png` | consumo anual por distrito e ano (2021–2025), com escala de cor logarítmica         |
| `fig3_growth_deviation.png`      | desvio do crescimento de cada distrito em 2025 face ao crescimento nacional           |

Resultados em:

| Caminho                         | Conteúdo                                                            |
| ------------------------------- | -------------------------------------------------------------------- |
| `outputs/figures/phase1/`     | figuras finais (PNG, 200 dpi)                                        |
| `outputs/scripts/phase1/`     | scripts gerados pelo agente (`explore.py`, `generate_charts.py`) |
| `outputs/logs/phase1_run.txt` | log da última execução                                            |

## Estrutura do projeto

```text
.
├── data/
│   ├── raw/                  CSV da E-REDES (não versionado)
│   └── processed/            CSV limpo (não versionado)
├── docker/                   Dockerfile do sandbox
├── docker-compose.yml
├── outputs/
│   ├── figures/phase1/
│   ├── scripts/phase1/
│   └── logs/
├── src/
│   ├── data/clean.py         limpeza do dataset
│   ├── llm.py                Gemini, cache SQLite e modelo de reserva
│   └── agents/
│       ├── phase1_graph.py   grafo LangGraph de 5 nós
│       ├── code_checks.py    validador determinístico (ast)
│       ├── docker_tools.py   ferramentas do agente no sandbox
│       └── prompts.py        prompts do agente e dos avaliadores
├── run_phase1.py             ponto de entrada, com registo em ficheiro
├── requirements.txt
└── .env.example
```

## Reprodutibilidade

- Os dados brutos não estão no repositório. A fonte e a data de descarga estão acima.
- As respostas do LLM ficam em cache local (`.llm_cache/`), exceto as do revisor visual.
- O LLM não é determinístico: duas execuções podem gerar scripts diferentes.
  Os scripts que produziram as figuras guardadas estão em `outputs/scripts/phase1/`
  e podem ser corridos diretamente no sandbox, sem chamar o modelo.

## Teste rápido da API

```powershell
python -m src.smoke_test
```
