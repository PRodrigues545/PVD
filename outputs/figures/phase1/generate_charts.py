import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import LogNorm, TwoSlopeNorm
import seaborn as sns

# Configuração global de estilo Seaborn
sns.set_theme(style='whitegrid', context='talk')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

# Leitura dos dados
df = pd.read_csv('/data/clean_consumption.csv', 
                 dtype={'cod_distrito': str, 'cod_concelho': str, 'cod_freguesia': str}, 
                 parse_dates=['data'])

# ==============================================================================
# FIGURA 1: fig1_scatter_loglog.png
# ==============================================================================
fig, ax = plt.subplots(figsize=(13, 9))
fig.subplots_adjust(top=0.85) # Espaço adequado para o subtítulo

df_2025_concelhos = df[(df['ano'] == 2025) & (~df['e_outros'])].copy()
pivot_concelhos = df_2025_concelhos.groupby(['distrito', 'concelho', 'nivel_tensao'])['energia_ativa'].sum().unstack() / 1e6

freg_count = df_2025_concelhos.groupby(['distrito', 'concelho'])['cod_freguesia'].nunique()
pivot_concelhos['n_freguesias'] = freg_count

total_concelhos = len(pivot_concelhos)
valid_mask = (pivot_concelhos['Baixa'] > 0) & (pivot_concelhos['Média/Alta/Muito Alta'] > 0)
df_scatter = pivot_concelhos[valid_mask].reset_index()
excluidos_count = total_concelhos - len(df_scatter)

df_21_25 = df[(df['ano'] >= 2021) & (df['ano'] <= 2025)]
top6_distritos = df_21_25.groupby('distrito')['energia_ativa'].sum().nlargest(6).index.tolist()

df_scatter['categoria_distrito'] = df_scatter['distrito'].apply(lambda d: d if d in top6_distritos else 'Outros distritos')

cores_top6 = {
    'Lisboa': '#0072B2',
    'Porto': '#D55E00',
    'Setúbal': '#009E73',
    'Aveiro': '#CC79A7',
    'Braga': '#E69F00',
    'Coimbra': '#56B4E9',
    'Outros distritos': '#A0A0A0'
}

scale_factor = 14
df_scatter['scatter_size'] = df_scatter['n_freguesias'] * scale_factor

outros_df = df_scatter[df_scatter['categoria_distrito'] == 'Outros distritos']
ax.scatter(outros_df['Baixa'], outros_df['Média/Alta/Muito Alta'],
           s=outros_df['scatter_size'], c=cores_top6['Outros distritos'],
           alpha=0.55, edgecolors='white', linewidth=0.8, zorder=2, label='Outros distritos')

for dist in top6_distritos:
    dist_df = df_scatter[df_scatter['categoria_distrito'] == dist]
    ax.scatter(dist_df['Baixa'], dist_df['Média/Alta/Muito Alta'],
               s=dist_df['scatter_size'], c=cores_top6[dist],
               alpha=0.85, edgecolors='black', linewidth=0.8, zorder=3, label=dist)

ax.set_xscale('log')
ax.set_yscale('log')

min_val = 0.8
max_val = 2500
ax.set_xlim(min_val, max_val)
ax.set_ylim(min_val, max_val)

ax.plot([min_val, max_val], [min_val, max_val], ls='--', color='#444444', lw=1.6, zorder=1)

for axis in [ax.xaxis, ax.yaxis]:
    axis.set_major_locator(ticker.LogLocator(base=10.0, subs=(1.0,), numticks=6))
    axis.set_major_formatter(ticker.FuncFormatter(lambda y, _: f'{int(y):,}' if y >= 1 else f'{y:g}'))
    axis.set_minor_locator(ticker.LogLocator(base=10.0, subs=(0.2, 0.5), numticks=6))
    axis.set_minor_formatter(ticker.NullFormatter())

ax.annotate('Linha de Paridade: y = x\n(Consumo em Baixa Tensão = Média/Alta/MA)', 
            xy=(35, 35), xytext=(2, 120),
            arrowprops=dict(facecolor='#333333', arrowstyle='->', lw=1.2),
            fontsize=11, fontweight='bold', color='#333333',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='#cccccc', alpha=0.9))

ax.text(1.2, 700, 'Predomínio Industrial e Serviços\n(Média/Alta/Muito Alta Tensão > Baixa)', 
        fontsize=10.5, fontstyle='italic', color='#444444')
ax.text(120, 1.3, 'Predomínio Residencial e Comercial\n(Baixa Tensão > Média/Alta/Muito Alta)', 
        fontsize=10.5, fontstyle='italic', color='#444444')

pontos_destaque = [
    ('Lisboa', 'Lisboa', (1200, 1050)),
    ('Porto', 'Porto', (450, 480)),
    ('Sines', 'Setúbal', (28, 550)),
    ('Vila Nova de Gaia', 'Porto', (430, 180)),
    ('Braga', 'Braga', (290, 410))
]

for nome_c, dist_c, pos_txt in pontos_destaque:
    row = df_scatter[(df_scatter['concelho'] == nome_c) & (df_scatter['distrito'] == dist_c)]
    if not row.empty:
        x_pt = row['Baixa'].values[0]
        y_pt = row['Média/Alta/Muito Alta'].values[0]
        ax.annotate(nome_c, xy=(x_pt, y_pt), xytext=(x_pt * 1.15, y_pt * 0.88),
                    fontsize=10, fontweight='bold', color='#111111',
                    arrowprops=dict(arrowstyle='-', color='#666666', lw=0.8))

ax.set_xlabel('Consumo Total Anual em Baixa Tensão (GWh) — Escala Logarítmica', labelpad=10, fontsize=12, fontweight='bold')
ax.set_ylabel('Consumo Total Anual em Média / Alta / Muito Alta Tensão (GWh) — Escala Logarítmica', labelpad=10, fontsize=12, fontweight='bold')

ax.set_title('Perfil de Consumo Elétrico por Concelho e Nível de Tensão (2025)', fontsize=16, fontweight='bold', pad=20, loc='left')
fig.text(0.125, 0.88, 'Escala log-log adoptada devido à forte assimetria: consumo varia mais de 3 ordens de grandeza entre concelhos rurais e grandes polos.', 
         fontsize=11, color='#444444', ha='left')

handles, labels = ax.get_legend_handles_labels()
leg1 = ax.legend(handles, labels, title='Distritos Principais', loc='upper left', bbox_to_anchor=(1.02, 1),
                 frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=11, title_fontsize=12)

tamanhos_ref = [5, 15, 30, 60]
leg_handles_tamanho = [plt.scatter([], [], s=t * scale_factor, c='#666666', alpha=0.7, edgecolors='black', linewidth=0.8) 
                       for t in tamanhos_ref]
leg2 = ax.legend(leg_handles_tamanho, [f'{t} freguesias' for t in tamanhos_ref],
                 title='Tamanho (Área):\nNº de Freguesias', loc='lower left', bbox_to_anchor=(1.02, 0.35),
                 frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=11, title_fontsize=12, labelspacing=1.3)
ax.add_artist(leg1)

fig.text(0.125, 0.01, 
         f'Nota: Excluídos {excluidos_count} concelhos sem consumo em Média/Alta/Muito Alta Tensão em 2025 (Carrazeda de Ansiães e Vimioso, distrito de Bragança). Total de concelhos representados: {len(df_scatter)}.', 
         fontsize=10, color='#666666', ha='left')

sns.despine(ax=ax, top=True, right=True)
plt.savefig('/workspace/fig1_scatter_loglog.png', dpi=200, bbox_inches='tight')
plt.close()
print("Fig 1 gerada.")

# ==============================================================================
# FIGURA 2: fig2_heatmap_district_year.png
# ==============================================================================
fig, ax = plt.subplots(figsize=(12, 10))
fig.subplots_adjust(top=0.85)

df_heatmap = df_21_25.groupby(['distrito', 'ano'])['energia_ativa'].sum().unstack() / 1e6
total_por_distrito = df_heatmap.sum(axis=1).sort_values(ascending=False)
df_heatmap = df_heatmap.loc[total_por_distrito.index]

vmin = df_heatmap.values.min()
vmax = df_heatmap.values.max()
norm = LogNorm(vmin=vmin, vmax=vmax)
cmap = sns.color_palette("crest", as_cmap=True)

sns.heatmap(df_heatmap, ax=ax, cmap=cmap, norm=norm, annot=True, fmt='.0f',
            linewidths=0.8, linecolor='white',
            cbar_kws={'label': 'Consumo Anual (GWh, escala logarítmica)', 'pad': 0.05, 'shrink': 0.8},
            annot_kws={'fontsize': 10.5, 'fontweight': 'bold'})

cbar = ax.collections[0].colorbar
cbar.set_ticks([400, 700, 1200, 2500, 5000, 9000])
cbar.set_ticklabels(['400', '700', '1 200', '2 500', '5 000', '9 000'])
cbar.ax.tick_params(labelsize=10.5)
cbar.set_label('Consumo Anual (GWh, escala logarítmica)', labelpad=15, fontsize=11, fontweight='bold')

ax.set_title('Consumo Anual de Eletricidade por Distrito (2021–2025)', fontsize=16, fontweight='bold', pad=20, loc='left')
fig.text(0.125, 0.88, 'Normalização logarítmica (LogNorm) aplicada na cor para evidenciar a dinâmica interna dos distritos com menor consumo face à escala de Lisboa e Porto.',
         fontsize=11, color='#444444', ha='left')

ax.set_xlabel('Ano', labelpad=10, fontsize=12, fontweight='bold')
ax.set_ylabel('Distrito (ordenado por consumo total acumulado)', labelpad=10, fontsize=12, fontweight='bold')
ax.tick_params(axis='y', labelsize=11)
ax.tick_params(axis='x', labelsize=11)

plt.savefig('/workspace/fig2_heatmap_district_year.png', dpi=200, bbox_inches='tight')
plt.close()
print("Fig 2 gerada.")

# ==============================================================================
# FIGURA 3: fig3_growth_deviation.png
# ==============================================================================
fig, ax = plt.subplots(figsize=(12, 9))
fig.subplots_adjust(top=0.85, bottom=0.12)

cons_dist_ano = df_21_25.groupby(['distrito', 'ano'])['energia_ativa'].sum().unstack() / 1e6
media_21_24 = cons_dist_ano[[2021, 2022, 2023, 2024]].mean(axis=1)
cons_2025 = cons_dist_ano[2025]
growth_dist = (cons_2025 - media_21_24) / media_21_24

total_nacional_ano = df_21_25.groupby('ano')['energia_ativa'].sum() / 1e6
media_nac_21_24 = total_nacional_ano[[2021, 2022, 2023, 2024]].mean()
cons_nac_2025 = total_nacional_ano[2025]
growth_nac = (cons_nac_2025 - media_nac_21_24) / media_nac_21_24

desvio_dist = ((growth_dist - growth_nac) * 100).sort_values(ascending=True)

norm_div = TwoSlopeNorm(vcenter=0, vmin=desvio_dist.min(), vmax=desvio_dist.max())
cmap_div = sns.color_palette("vlag", as_cmap=True)
bar_colors = [cmap_div(norm_div(val)) for val in desvio_dist.values]

y_positions = np.arange(len(desvio_dist))
bars = ax.barh(y_positions, desvio_dist.values, color=bar_colors, edgecolor='#555555', linewidth=0.7, height=0.72)

ax.axvline(0, color='#222222', linestyle='-', linewidth=1.2, zorder=3)

ax.set_yticks(y_positions)
ax.set_yticklabels(desvio_dist.index, fontsize=11, fontweight='bold')

for bar, val in zip(bars, desvio_dist.values):
    text_val = f'{val:+.2f} pp'
    if val >= 0:
        ax.text(val + 0.18, bar.get_y() + bar.get_height()/2, text_val,
                va='center', ha='left', fontsize=10, fontweight='bold', color='#1a5276')
    else:
        ax.text(val - 0.18, bar.get_y() + bar.get_height()/2, text_val,
                va='center', ha='right', fontsize=10, fontweight='bold', color='#922b21')

ax.set_xlim(desvio_dist.min() - 2.0, desvio_dist.max() + 2.0)

ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:+.1f} pp' if x != 0 else '0 pp'))
ax.set_xlabel('Desvio Face à Taxa de Crescimento Nacional (pontos percentuais, pp)', labelpad=10, fontsize=12, fontweight='bold')

ax.set_title('Castelo Branco e Faro Destacam-se no Crescimento Energético em 2025; Aveiro Regista Maior Queda Relativa',
             fontsize=14.5, fontweight='bold', pad=20, loc='left')
fig.text(0.125, 0.88, f'Crescimento relativo em 2025 vs. média 2021–2024 subtraído do crescimento médio nacional (+{growth_nac*100:.2f}%). Linha zero marca paridade nacional.',
         fontsize=11, color='#444444', ha='left')

ax.text(0.98, 0.05, 'Barras azuis: Crescimento acima da média nacional\nBarras vermelhas: Crescimento abaixo da média nacional',
        transform=ax.transAxes, ha='right', va='bottom', fontsize=10,
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#f8f9fa', edgecolor='#cccccc', alpha=0.9))

sns.despine(ax=ax, top=True, right=True)
plt.savefig('/workspace/fig3_growth_deviation.png', dpi=200, bbox_inches='tight')
plt.close()
print("Fig 3 gerada com sucesso.")
