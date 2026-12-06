import pandas as pd
import numpy as np

# Leitura conforme especificação
df = pd.read_csv('/data/clean_consumption.csv', dtype={'cod_distrito': str, 'cod_concelho': str, 'cod_freguesia': str}, parse_dates=['data'])

print("--- INFO ---")
print(df.info())

print("\n--- HEAD ---")
print(df.head())

print("\n--- VALORES EM FALTA ---")
print(df.isnull().sum())

print("\n--- ANOS E MESES ---")
print(df.groupby('ano')['mes'].unique())

print("\n--- NÍVEIS DE TENSÃO ---")
print(df['nivel_tensao'].value_counts(dropna=False))

print("\n--- E_OUTROS ---")
print(df['e_outros'].value_counts(dropna=False))

print("\n--- DISTRITOS ---")
distritos = df['distrito'].unique()
print(f"Total distritos: {len(distritos)}")
print(distritos)

print("\n--- TOTAIS POR DISTRITO (2021-2025) ---")
df_21_25 = df[df['ano'].between(2021, 2025)]
district_tot = df_21_25.groupby('distrito')['energia_ativa'].sum() / 1e6
print(district_tot.sort_values(ascending=False))

print("\n--- TOP 6 DISTRITOS (para fig1) em 2025 ---")
df_2025 = df[df['ano'] == 2025]
top6_2025 = (df_2025.groupby('distrito')['energia_ativa'].sum() / 1e6).sort_values(ascending=False).head(6)
print(top6_2025)

print("\n--- CONCELHOS EM 2025 (sem e_outros) ---")
df_2025_concelhos = df_2025[~df_2025['e_outros']]
concelho_piv = df_2025_concelhos.pivot_table(index=['distrito', 'concelho'], columns='nivel_tensao', values='energia_ativa', aggfunc='sum') / 1e6
print("Número de concelhos reais:", len(concelho_piv))
print("Valores <= 0 ou nulos por nível de tensão:")
print((concelho_piv <= 0).sum())
print(concelho_piv.isnull().sum())
print(concelho_piv.describe())

print("\n--- CONTAGEM DE FREGUESIAS POR CONCELHO ---")
freg_count = df_2025_concelhos.groupby(['distrito', 'concelho'])['cod_freguesia'].nunique()
print("Resumo freguesias por concelho:")
print(freg_count.describe())
