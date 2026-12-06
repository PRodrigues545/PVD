import pandas as pd
import numpy as np

df = pd.read_csv('/data/clean_consumption.csv', 
                 dtype={'cod_distrito': str, 'cod_concelho': str, 'cod_freguesia': str}, 
                 parse_dates=['data'])

df_21_25 = df[(df['ano'] >= 2021) & (df['ano'] <= 2025)]

cons_dist_ano = df_21_25.groupby(['distrito', 'ano'])['energia_ativa'].sum().unstack() / 1e6
print("Index dos distritos em cons_dist_ano:")
print(cons_dist_ano.index.tolist())
print("Tamanho do index:", len(cons_dist_ano.index))
print("Valores únicos:", len(set(cons_dist_ano.index)))

media_21_24 = cons_dist_ano[[2021, 2022, 2023, 2024]].mean(axis=1)
cons_2025 = cons_dist_ano[2025]
growth_dist = (cons_2025 - media_21_24) / media_21_24

total_nacional_ano = df_21_25.groupby('ano')['energia_ativa'].sum() / 1e6
media_nac_21_24 = total_nacional_ano[[2021, 2022, 2023, 2024]].mean()
cons_nac_2025 = total_nacional_ano[2025]
growth_nac = (cons_nac_2025 - media_nac_21_24) / media_nac_21_24

desvio_dist = ((growth_dist - growth_nac) * 100).sort_values(ascending=True)
print("\ndesvio_dist index:")
print(list(desvio_dist.index))
print("Valores:")
print(desvio_dist)
