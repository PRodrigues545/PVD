import pandas as pd
import numpy as np

df = pd.read_csv('/data/clean_consumption.csv', dtype=dict(cod_distrito=str, cod_concelho=str, cod_freguesia=str), parse_dates=['data'])
df = df[df['ano'].between(2021, 2025)].copy()
df['energia_gwh'] = df['energia_ativa'] / 1e6

df_conc = df[~df['e_outros']].copy()
piv_f1 = df_conc[df_conc['ano'] == 2025].pivot_table(
    index=['cod_distrito', 'distrito', 'cod_concelho', 'concelho'],
    columns='nivel_tensao',
    values='energia_gwh',
    aggfunc='sum'
).reset_index()

freg_count = df_conc[df_conc['ano'] == 2025].groupby(['cod_concelho'])['freguesia'].nunique().reset_index(name='n_freguesias')
piv_f1 = piv_f1.merge(freg_count, on='cod_concelho')
piv_f1_clean = piv_f1.dropna(subset=['Baixa', 'Média/Alta/Muito Alta']).copy()
piv_f1_clean = piv_f1_clean[(piv_f1_clean['Baixa'] > 0) & (piv_f1_clean['Média/Alta/Muito Alta'] > 0)]

piv_f1_clean['total'] = piv_f1_clean['Baixa'] + piv_f1_clean['Média/Alta/Muito Alta']
piv_f1_clean['ratio'] = piv_f1_clean['Média/Alta/Muito Alta'] / piv_f1_clean['Baixa']

# Top 2 total
d_sorted = piv_f1_clean.sort_values('total', ascending=False)
print("Top 2 por consumo total:")
print(d_sorted[['concelho', 'distrito', 'total']].head(3))

# Top 3 ratio
r_sorted = piv_f1_clean.sort_values('ratio', ascending=False)
print("Top 3 por rácio:")
print(r_sorted[['concelho', 'distrito', 'ratio']].head(4))
