"""Perfil dos dados (Fase 2). Corre DENTRO do contentor: lê /data/clean_consumption.csv e escreve /workspace/profile.json.

Só calcula (sem modelos de linguagem): cardinalidades, contagens, assimetria. As decisões de
geometria ficam noutro nó, com regras em src/agents/geometry_rules.py.
"""

import json

import pandas as pd

df = pd.read_csv(
    "/data/clean_consumption.csv",
    dtype=dict(cod_distrito=str, cod_concelho=str, cod_freguesia=str),
    parse_dates=["data"],
)
df = df[df["ano"].between(2021, 2025)].copy()
df["gwh"] = df["energia_ativa"] / 1e6

conc = df[~df["e_outros"]]  # concelhos reais (as linhas 'OUTROS <Distrito>' não são concelhos)
conc25 = conc[conc["ano"] == 2025].groupby(["distrito", "concelho"])["gwh"].sum().reset_index()
dist25 = df[df["ano"] == 2025].groupby("distrito")["gwh"].sum()
por_ano = df.groupby("ano")["gwh"].sum()
n_por_distrito = conc25.groupby("distrito").size()


def f(x):
    return float(round(x, 4))


perfil = {
    "n_linhas": int(len(df)),
    "anos": sorted(int(a) for a in df["ano"].unique()),
    "colunas_categoricas": {c: int(df[c].nunique()) for c in ["ano", "mes", "distrito", "concelho", "nivel_tensao"]},
    "analises": [
        {
            "id": "Q1",
            "figura": "fig4_year.png",
            "tipo": "quantidade_1d",
            "pergunta": "Quanto se consome em cada ano?",
            "categoria": "ano",
            "k": int(df["ano"].nunique()),
            "medida": "soma do consumo (GWh)",
            "razao_max_min": f(por_ano.max() / por_ano.min()),
        },
        {
            "id": "Q2",
            "figura": "fig5_districts.png",
            "tipo": "quantidade_1d",
            "pergunta": "Quanto consome cada distrito em 2025?",
            "categoria": "distrito",
            "k": int(dist25.shape[0]),
            "medida": "soma do consumo em 2025 (GWh)",
            "razao_max_min": f(dist25.max() / dist25.min()),
        },
        {
            "id": "Q3",
            "figura": "fig6_seasonality.png",
            "tipo": "matriz_2d",
            "pergunta": "Como se reparte o consumo anual pelos meses, em cada distrito?",
            "linhas": "distrito",
            "colunas": "mes",
            "k_linhas": int(df["distrito"].nunique()),
            "k_colunas": int(df["mes"].nunique()),
            "medida": "% do consumo anual de cada distrito (média 2021-2025)",
        },
        {
            "id": "Q4",
            "figura": "fig7_distribution.png",
            "tipo": "distribuicao_1d",
            "pergunta": "Como se distribui o consumo de 2025 pelos concelhos?",
            "variavel": "consumo anual por concelho, 2025 (GWh)",
            "n": int(conc25.shape[0]),
            "assimetria": f(conc25["gwh"].skew()),
            "razao_max_min": f(conc25["gwh"].max() / conc25["gwh"].min()),
        },
        {
            "id": "Q5",
            "figura": "fig8_district_distributions.png",
            "tipo": "distribuicao_por_grupo",
            "pergunta": "Como varia a distribuição do consumo dos concelhos entre distritos?",
            "variavel": "consumo anual por concelho, 2025 (GWh)",
            "grupo": "distrito",
            "k": int(n_por_distrito.shape[0]),
            "n_min_grupo": int(n_por_distrito.min()),
            "n_max_grupo": int(n_por_distrito.max()),
            "assimetria": f(conc25["gwh"].skew()),
            "razao_max_min": f(conc25["gwh"].max() / conc25["gwh"].min()),
        },
        {
            "id": "Q6",
            "figura": "fig9_composition.png",
            "tipo": "proporcoes_aninhadas",
            "pergunta": "Que parte do consumo de cada distrito é Baixa tensão e que parte é Média/Alta/Muito Alta?",
            "exterior": "distrito",
            "interior": "nivel_tensao",
            "k_exterior": int(df["distrito"].nunique()),
            "k_interior": int(df["nivel_tensao"].nunique()),
        },
    ],
}

with open("/workspace/profile.json", "w", encoding="utf-8") as ficheiro:
    json.dump(perfil, ficheiro, ensure_ascii=False, indent=2)
print("<<PERFIL>>")
print(json.dumps(perfil, ensure_ascii=False))
print("<<FIM>>")
