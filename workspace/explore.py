import pandas as pd
import numpy as np

df = pd.read_csv('/data/clean_consumption.csv', dtype=dict(cod_distrito=str, cod_concelho=str, cod_freguesia=str), parse_dates=['data'])
df = df[df['ano'].isin([2021, 2022, 2023, 2024, 2025])].copy()

# Converter kWh para GWh
df['energia_gwh'] = df['energia_ativa'] / 1e6

print("=== FIGURA 1 ===")
# Fig 1: 2025, por concelho (excluir e_outros=True)
df_2025 = df[(df['ano'] == 2025) & (df['e_outros'] == False)].copy()
# Pivot por nivel_tensao
piv_2025 = df_2025.pivot_table(index=['cod_distrito', 'distrito', 'cod_concelho', 'concelho'], 
                                columns='nivel_tensao', values='energia_gwh', aggfunc='sum').reset_index()
piv_2025.columns.name = None
piv_2025 = piv_2025.rename(columns={'Baixa': 'baixa', 'Média/Alta/Muito Alta': 'media_alta'})
piv_2025['baixa'] = piv_2025['baixa'].fillna(0)
piv_2025['media_alta'] = piv_2025['media_alta'].fillna(0)

# Contar freguesias por concelho em 2025
freq_count = df_2025.groupby(['cod_distrito', 'cod_concelho'])['freguesia'].nunique().reset_index(name='n_freguesias')
piv_2025 = piv_2025.merge(freq_count, on=['cod_distrito', 'cod_concelho'])

print(f"Total concelhos em 2025: {len(piv_2025)}")
# Excluir concelhos sem consumo num dos níveis para log
valid_log = piv_2025[(piv_2025['baixa'] > 0) & (piv_2025['media_alta'] > 0)].copy()
excluidos_fig1 = len(piv_2025) - len(valid_log)
print(f"Concelhos excluídos por ter 0 em Baixa ou Média/Alta: {excluidos_fig1}")

# Percentagem em que Baixa supera Média/Alta
valid_log['baixa_supera'] = valid_log['baixa'] > valid_log['media_alta']
pct_baixa_supera = (valid_log['baixa_supera'].sum() / len(valid_log)) * 100
print(f"Percentagem de concelhos em que Baixa > Média/Alta: {pct_baixa_supera:.1f}%")

# 6 distritos com maior consumo total 2021-2025
tot_dist = df.groupby('distrito')['energia_gwh'].sum().reset_index()
top6_dist = tot_dist.sort_values('energia_gwh', ascending=False).head(6)['distrito'].tolist()
print(f"Top 6 distritos: {top6_dist}")

# Anotações Fig 1:
# Total consumo por concelho
valid_log['total_cons'] = valid_log['baixa'] + valid_log['media_alta']
valid_log['ratio'] = valid_log['media_alta'] / valid_log['baixa']

top2_total = valid_log.sort_values('total_cons', ascending=False).head(2)
print("Top 2 total consumo:")
print(top2_total[['concelho', 'distrito', 'total_cons']])

top_ratio = valid_log.sort_values('ratio', ascending=False).head(3)
print("Top 3 ratio media_alta / baixa:")
print(top_ratio[['concelho', 'distrito', 'ratio']])


print("\n=== FIGURA 2 ===")
# Fig 2: heatmap distrito x ano (2021-2025), usa TODAS as linhas (incluindo e_outros)
piv_heatmap = df.pivot_table(index='distrito', columns='ano', values='energia_gwh', aggfunc='sum')
# Ordenar linhas por consumo total (maior em cima)
tot_dist_fig2 = df.groupby('distrito')['energia_gwh'].sum().sort_values(ascending=False)
piv_heatmap = piv_heatmap.loc[tot_dist_fig2.index]
print(piv_heatmap)

total_geral = df['energia_gwh'].sum()
lisboa_porto = piv_heatmap.loc[['Lisboa', 'Porto']].sum().sum()
peso_lp = (lisboa_porto / total_geral) * 100
print(f"Peso de Lisboa e Porto no total: {peso_lp:.1f}%")

max_dist = tot_dist_fig2.index[0]
min_dist = tot_dist_fig2.index[-1]
racio_max_min = tot_dist_fig2.iloc[0] / tot_dist_fig2.iloc[-1]
print(f"Racio entre maior ({max_dist}) e menor ({min_dist}) distrito: {racio_max_min:.1f}x")


print("\n=== FIGURA 3 ===")
# Fig 3: crescimento 2025 face média 2021-2024, por distrito, face nacional
# Consumo anual por distrito (todas as linhas)
cons_dist_ano = df.groupby(['distrito', 'ano'])['energia_gwh'].sum().unstack()
media_21_24 = cons_dist_ano[[2021, 2022, 2023, 2024]].mean(axis=1)
cons_2025 = cons_dist_ano[2025]
crescimento_dist = ((cons_2025 - media_21_24) / media_21_24) * 100

# Crescimento nacional
cons_nac_ano = df.groupby('ano')['energia_gwh'].sum()
media_nac_21_24 = cons_nac_ano[[2021, 2022, 2023, 2024]].mean()
cons_nac_2025 = cons_nac_ano[2025]
crescimento_nac = ((cons_nac_2025 - media_nac_21_24) / media_nac_21_24) * 100
print(f"Crescimento nacional 2025 vs média 2021-2024: {crescimento_nac:.2f}%")

desvio_dist = crescimento_dist - crescimento_nac
desvio_df = desvio_dist.reset_index(name='desvio')
desvio_df = desvio_df.sort_values('desvio', ascending=True) # para barplot horizontal maior em cima
print(desvio_df)
