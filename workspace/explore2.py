import pandas as pd

df = pd.read_csv('/data/clean_consumption.csv', 
                 dtype={'cod_distrito': str, 'cod_concelho': str, 'cod_freguesia': str}, 
                 parse_dates=['data'])

# Análise de 2025 concelhos
df_2025 = df[(df['ano'] == 2025) & (~df['e_outros'])].copy()
piv = df_2025.groupby(['distrito', 'concelho', 'nivel_tensao'])['energia_ativa'].sum().unstack() / 1e6

print("Concelhos sem valor em Baixa ou Média/Alta/Muito Alta:")
print(piv[piv.isna().any(axis=1)])

# Contagem de freguesias por concelho em 2025
freg_2025 = df_2025.groupby(['distrito', 'concelho'])['cod_freguesia'].nunique()
print("\nDistribuição do número de freguesias:")
print(freg_2025.describe())

# Top 6 distritos em 2025 vs 2021-2025
top_dist_2025 = df[(df['ano'] == 2025)].groupby('distrito')['energia_ativa'].sum().sort_values(ascending=False)
top_dist_total = df[(df['ano'] >= 2021) & (df['ano'] <= 2025)].groupby('distrito')['energia_ativa'].sum().sort_values(ascending=False)
print("\nTop 6 em 2025:", top_dist_2025.head(6).index.tolist())
print("Top 6 em 2021-2025:", top_dist_total.head(6).index.tolist())

# Valores de consumo no heatmap para formatação
heatmap_data = df[(df['ano'] >= 2021) & (df['ano'] <= 2025)].groupby(['distrito', 'ano'])['energia_ativa'].sum().unstack() / 1e6
heatmap_data = heatmap_data.loc[top_dist_total.index] # ordenados
print("\nHeatmap min e max:", heatmap_data.min().min(), heatmap_data.max().max())
print("\nHeatmap sample:")
print(heatmap_data.round(1))
