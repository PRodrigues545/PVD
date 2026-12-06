import pandas as pd
import numpy as np

df = pd.read_csv('/data/clean_consumption.csv', dtype={'cod_distrito': str, 'cod_concelho': str, 'cod_freguesia': str}, parse_dates=['data'])

# Concelhos com missing em 2025:
df_2025_concelhos = df[(df['ano'] == 2025) & (~df['e_outros'])]
piv_2025 = df_2025_concelhos.pivot_table(index=['distrito', 'concelho'], columns='nivel_tensao', values='energia_ativa', aggfunc='sum') / 1e6
missing_concelhos = piv_2025[piv_2025['Média/Alta/Muito Alta'].isnull() | piv_2025['Baixa'].isnull()]
print("Concelhos com valores nulos:")
print(missing_concelhos)

# Total de concelhos reais:
print(f"Total concelhos reais: {len(piv_2025)}, Concelhos válidos com ambos os níveis: {len(piv_2025.dropna())}")

# Verificação Fig 2:
# Heatmap: linhas = 18 distritos (ordenados pelo consumo total 2021-2025), colunas = anos 2021 a 2025,
# valor = consumo total anual (GWh), com os números dentro das células.
# Para totais por DISTRITO, mantém as linhas e_outros (fazem parte do total do distrito).
df_21_25 = df[df['ano'].between(2021, 2025)]
heat_data = df_21_25.pivot_table(index='distrito', columns='ano', values='energia_ativa', aggfunc='sum') / 1e6
district_order = heat_data.sum(axis=1).sort_values(ascending=False).index
heat_data = heat_data.loc[district_order]
print("\nHeatmap data (GWh):")
print(heat_data)

# Verificação Fig 3:
# Crescimento = (consumo de 2025 - média de 2021 a 2024) / média de 2021 a 2024.
# Desvio = crescimento do distrito - crescimento nacional (somando todos os distritos).
# Vamos verificar os valores:
df_dist_annual = df_21_25.groupby(['distrito', 'ano'])['energia_ativa'].sum().unstack() / 1e6
mean_21_24 = df_dist_annual[[2021, 2022, 2023, 2024]].mean(axis=1)
cons_2025 = df_dist_annual[2025]
growth_dist = (cons_2025 - mean_21_24) / mean_21_24

# Nacional:
nat_annual = df_21_25.groupby('ano')['energia_ativa'].sum() / 1e6
nat_mean_21_24 = nat_annual[[2021, 2022, 2023, 2024]].mean()
nat_2025 = nat_annual[2025]
growth_nat = (nat_2025 - nat_mean_21_24) / nat_mean_21_24

deviation_pp = (growth_dist - growth_nat) * 100 # em pontos percentuais

print("\nCrescimento nacional (%):", growth_nat * 100)
print("\nDesvio do crescimento dos distritos (p.p.):")
print(deviation_pp.sort_values(ascending=False))
