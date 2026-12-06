import pandas as pd
import numpy as np

# Leitura recomendada
df = pd.read_csv('/data/clean_consumption.csv', 
                 dtype={'cod_distrito': str, 'cod_concelho': str, 'cod_freguesia': str}, 
                 parse_dates=['data'])

print("--- INFO ---")
df.info()

print("\n--- HEAD ---")
print(df.head())

print("\n--- VALORES EM FALTA ---")
print(df.isnull().sum())

print("\n--- ANOS DISPONÍVEIS E LINHAS ---")
print(df['ano'].value_counts().sort_index())

print("\n--- NÍVEL DE TENSÃO ---")
print(df['nivel_tensao'].value_counts())

print("\n--- DISTRITOS (total únicos) ---")
print(df['distrito'].unique())
print(f"Total distritos: {df['distrito'].nunique()}")

print("\n--- E_OUTROS ---")
print(df['e_outros'].value_counts())

# Testar agregações para cada figura
print("\n--- TOP DISTRITOS EM CONSUMO TOTAL (2021-2025) ---")
df_21_25 = df[(df['ano'] >= 2021) & (df['ano'] <= 2025)]
distrito_totais = df_21_25.groupby('distrito')['energia_ativa'].sum() / 1e6
print(distrito_totais.sort_values(ascending=False))

print("\n--- FIGURA 1: DADOS 2025 CONCELHOS ---")
df_2025 = df[(df['ano'] == 2025) & (~df['e_outros'])].copy()
concelho_nt = df_2025.groupby(['distrito', 'concelho', 'nivel_tensao'])['energia_ativa'].sum().unstack() / 1e6
print("Exemplo concelhos 2025 pivot:")
print(concelho_nt.head(10))
print("Quantos concelhos no pivot:", len(concelho_nt))
print("Concelhos com valores nulos ou <=0 em Baixa ou Média/Alta/Muito Alta:")
print((concelho_nt <= 0).sum())
print(concelho_nt.isna().sum())

# Contagem de freguesias por concelho
freg_count = df[~df['e_outros']].groupby(['distrito', 'concelho'])['cod_freguesia'].nunique()
print("Exemplo freguesias por concelho:")
print(freg_count.head())

print("\n--- FIGURA 2: HEATMAP DISTRITO X ANO (2021-2025) ---")
heatmap_data = df_21_25.groupby(['distrito', 'ano'])['energia_ativa'].sum().unstack() / 1e6
print(heatmap_data.head())

print("\n--- FIGURA 3: CRESCIMENTO E DESVIO ---")
cons_dist_ano = df_21_25.groupby(['distrito', 'ano'])['energia_ativa'].sum().unstack() / 1e6
media_21_24 = cons_dist_ano[[2021, 2022, 2023, 2024]].mean(axis=1)
cons_2025 = cons_dist_ano[2025]
growth_dist = (cons_2025 - media_21_24) / media_21_24

# Total nacional
total_nacional_ano = df_21_25.groupby('ano')['energia_ativa'].sum() / 1e6
media_nac_21_24 = total_nacional_ano[[2021, 2022, 2023, 2024]].mean()
cons_nac_2025 = total_nacional_ano[2025]
growth_nac = (cons_nac_2025 - media_nac_21_24) / media_nac_21_24

desvio_dist = (growth_dist - growth_nac) * 100 # pontos percentuais
print(f"Crescimento nacional: {growth_nac*100:.2f}%")
print("Desvios dos distritos (pp):")
print(desvio_dist.sort_values(ascending=False))
