import pandas as pd
import numpy as np

df = pd.read_csv('/data/clean_consumption.csv', dtype=dict(cod_distrito=str, cod_concelho=str, cod_freguesia=str), parse_dates=['data'])
df_5y = df[df['ano'].between(2021, 2025)].copy()

# Fig 2: Heatmap distrito x ano
dist_ano = df_5y.groupby(['distrito', 'ano'])['energia_ativa'].sum().unstack(fill_value=0) / 1e3 # GWh? Espera: 1 GWh = 1e6 kWh. energia_ativa está em kWh.
# Vamos verificar a ordem de grandeza: Lisboa total 5 anos ~44.000 GWh. 
# Se somar 5 anos, por ano Lisboa tem ~8.800 GWh.
# Vamos calcular por ano:
dist_ano_gwh = df_5y.groupby(['distrito', 'ano'])['energia_ativa'].sum().unstack(fill_value=0) / 1e6
print("Consumo anual por distrito (GWh) - Anos 2021-2025:")
print(dist_ano_gwh.head())

# Ordenar distritos por consumo total 2021-2025 (maior em cima no heatmap)
tot_dist = dist_ano_gwh.sum(axis=1).sort_values(ascending=True) # Ascending para o maior ficar em cima no seaborn heatmap (ou o inverso)
print("\nOrdem dos distritos (crescente para heatmap):")
print(tot_dist)

# Fig 3: Growth deviation 2025 vs 2021-2024
# Crescimento de 2025 face à média 2021-2024 por distrito
# Média 2021-2024 por distrito
med_2124 = df_5y[df_5y['ano'].between(2021, 2024)].groupby('distrito')['energia_ativa'].sum() / 4.0
tot_2025 = df_5y[df_5y['ano'] == 2025].groupby('distrito')['energia_ativa'].sum()

cresc_dist = (tot_2025 - med_2124) / med_2124 * 100.0

# Crescimento nacional
med_2124_nat = df_5y[df_5y['ano'].between(2021, 2024)]['energia_ativa'].sum() / 4.0
tot_2025_nat = df_5y[df_5y['ano'] == 2025]['energia_ativa'].sum()
cresc_nat = (tot_2025_nat - med_2124_nat) / med_2124_nat * 100.0

desvio = cresc_dist - cresc_nat
print("\nCrescimento nacional (%):", cresc_nat)
print("Desvio por distrito (pontos percentuais):")
print(desvio.sort_values())
