"""Limpeza do dataset de consumos faturados por município (E-REDES).

Lê o CSV bruto de data/raw/, normaliza colunas e tipos, marca (sem apagar)
os casos problemáticos e grava data/processed/clean_consumption.csv.

Correr da raiz do projeto:
    python -m src.data.clean
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_FILE = ROOT / "data" / "raw" / "3-consumos-faturados-por-municipio-ultimos-10-anos.csv"
OUT_FILE = ROOT / "data" / "processed" / "clean_consumption.csv"

COLUNAS = {
    "Ano": "ano",
    "Mês": "mes",
    "Data": "data",
    "Distrito": "distrito",
    "Concelho": "concelho",
    "Freguesia": "freguesia",
    "Nível de Tensão": "nivel_tensao",
    "Energia Ativa": "energia_ativa",  # unidade provável: kWh (confirmar na ficha do dataset)
    "coddistrito": "cod_distrito",
    "coddistritoconcelho": "cod_concelho",
    "coddistritoconcelhofreguesia": "cod_freguesia",
}

# Etiquetas curtas para os gráficos
NIVEIS_TENSAO = {
    "Baixa Tensão": "Baixa",
    "Muito Alta, Alta e Média Tensões": "Média/Alta/Muito Alta",
}


def carregar_bruto(caminho: Path = RAW_FILE) -> pd.DataFrame:
    if not caminho.exists():
        raise FileNotFoundError(
            f"CSV não encontrado em {caminho}. Descarrega-o conforme o README."
        )
    return pd.read_csv(
        caminho,
        sep=";",
        encoding="utf-8-sig",  # o ficheiro tem BOM
        # os códigos têm zeros à esquerda, por isso são lidos como texto
        dtype={
            "coddistrito": str,
            "coddistritoconcelho": str,
            "coddistritoconcelhofreguesia": str,
        },
    )


def limpar(df: pd.DataFrame) -> pd.DataFrame:
    esperadas = set(COLUNAS)
    em_falta = esperadas - set(df.columns)
    if em_falta:
        raise ValueError(f"Colunas em falta no CSV: {sorted(em_falta)}")

    # mes_int repete "Mês"; fica só o que está em COLUNAS
    df = df[list(COLUNAS)].rename(columns=COLUNAS).copy()

    # Texto: remover espaços nas pontas
    for col in ["distrito", "concelho", "freguesia", "nivel_tensao"]:
        df[col] = df[col].str.strip()

    # Datas: "AAAA-MM" -> primeiro dia do mês
    df["data"] = pd.to_datetime(df["data"], format="%Y-%m")

    # Níveis de tensão com etiquetas curtas
    df["nivel_tensao"] = df["nivel_tensao"].map(NIVEIS_TENSAO).fillna(df["nivel_tensao"])

    # Códigos sempre com o comprimento certo (2, 4 e 6 dígitos)
    df["cod_distrito"] = df["cod_distrito"].str.zfill(2)
    df["cod_concelho"] = df["cod_concelho"].str.zfill(4)
    df["cod_freguesia"] = df["cod_freguesia"].str.zfill(6)

    # --- Marcas de qualidade (nenhuma linha é apagada) ---
    # Agregados por privacidade ("OUTROS <Distrito>"): não são concelhos reais
    df["e_outros"] = df["concelho"].str.startswith("OUTROS", na=False) | df[
        "freguesia"
    ].str.startswith("OUTROS", na=False)
    df["freguesia_em_falta"] = df["freguesia"].isna()
    # Valores negativos: provavelmente correções de faturação
    df["valor_negativo"] = df["energia_ativa"] < 0
    # Coluna pronta para escala logarítmica: só valores estritamente positivos
    df["energia_log"] = df["energia_ativa"].where(df["energia_ativa"] > 0)

    return df.sort_values(["data", "cod_freguesia", "nivel_tensao"]).reset_index(drop=True)


def validar(df: pd.DataFrame) -> None:
    chave = ["data", "cod_freguesia", "nivel_tensao"]
    duplicados = df.duplicated(chave).sum()
    assert duplicados == 0, f"{duplicados} linhas duplicadas na chave {chave}"
    assert df["energia_ativa"].notna().all(), "Há energia_ativa em falta"
    assert df["cod_distrito"].str.len().eq(2).all(), "cod_distrito com tamanho errado"


def resumo(df: pd.DataFrame) -> None:
    print(f"Linhas: {len(df):,}")
    print(f"Período: {df['data'].min():%Y-%m} a {df['data'].max():%Y-%m}")
    print(f"Distritos: {df['distrito'].nunique()}")
    print(f"Concelhos reais: {df.loc[~df['e_outros'], 'concelho'].nunique()}")
    print(f"Linhas 'OUTROS' (agregados): {int(df['e_outros'].sum()):,}")
    print(f"Freguesia em falta: {int(df['freguesia_em_falta'].sum()):,}")
    print(f"Valores negativos: {int(df['valor_negativo'].sum()):,}")
    print(f"Valores zero: {int((df['energia_ativa'] == 0).sum()):,}")


def main() -> None:
    df = limpar(carregar_bruto())
    validar(df)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_FILE, index=False)
    resumo(df)
    print(f"Gravado em {OUT_FILE}")


if __name__ == "__main__":
    main()