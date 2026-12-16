import pandas as pd
import numpy as np

df = pd.read_csv('/data/clean_consumption.csv', dtype=dict(cod_distrito=str, cod_concelho=str, cod_freguesia=str), parse_dates=['data'])
df = df[df['ano'].between(2021, 2025)].copy()
df['gwh'] = df['energia_ativa'] / 1e6

# Q1: Consumo por ano
por_ano = df.groupby('ano')['gwh'].sum().reset_index()
print("Q1 - Consumo por ano (GWh):")
print(por_ano)

# Q2: Consumo por distrito em 2025
d25 = df[df['ano'] == 2025].groupby('distrito')['gwh'].sum().reset_index()
d25 = d25.sort_values(by='gwh', ascending=False)
print("\nQ2 - Top distritos 2025:")
print(d25.head(5))

# Q3: Sazonalidade (distrito x mês, média 2021-2025)
# Soma mensal por distrito e ano
mensal_dist = df.groupby(['distrito', 'ano', 'mes'])['gwh'].sum().reset_index()
total_dist_ano = df.groupby(['distrito', 'ano'])['gwh'].sum().reset_index().rename(columns={'gwh': 'gwh_anual'})
mensal_dist = mensal_dist.merge(total_dist_ano, on=['distrito', 'ano'])
mensal_dist['pct'] = mensal_dist['gwh'] / mensal_dist['gwh_anual'] * 100
saz = mensal_dist.groupby(['distrito', 'mes'])['pct'].mean().reset_index()
print("\nQ3 - Sazonalidade sample:")
print(saz.head(3))

# Q4 e Q5: Concelhos em 2025 (excluir e_outros)
conc = df[~df['e_outros']]
conc25 = conc[conc['ano'] == 2025].groupby(['cod_concelho', 'concelho', 'distrito'])['gwh'].sum().reset_index()
print("\nQ4 - Concelhos 2025 estatísticas:")
print("Número de concelhos:", len(conc25))
print("Mediana:", conc25['gwh'].median())
print("Máximo/Mínimo:", conc25['gwh'].max(), conc25['gwh'].min())

# Q6: Composição por nível de tensão e distrito (2021-2025)
comp = df.groupby(['distrito', 'nivel_tensao'])['gwh'].sum().unstack(fill_value=0)
print("\nQ6 - Composição por distrito (GWh):")
print(comp.head())
