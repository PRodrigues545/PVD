import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.lines as mlines
import seaborn as sns
from matplotlib.colors import LogNorm, TwoSlopeNorm
import textwrap

# Configuração global
sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

# Função de formatação numérica pt
def fmt_pt(x, casas=0):
    return format(x, ",.%df" % casas).replace(",", " ").replace(".", ",")

# Função de título obrigatória
def titulo(ax, texto_titulo, texto_subtitulo, largura=95):
    linhas = textwrap.wrap(texto_subtitulo, largura)
    ax.annotate("\n".join(linhas), xy=(0, 1), xycoords="axes fraction", xytext=(0, 6), textcoords="offset points", ha="left", va="bottom", fontsize=10.5, color="#444444", linespacing=1.3)
    ax.set_title("\n".join(textwrap.wrap(texto_titulo, 60)), loc="left", fontsize=15, fontweight="bold", pad=14 + 15 * len(linhas))

# ---------------------------------------------------------
# CARREGAR E PREPARAR DADOS
# ---------------------------------------------------------
df = pd.read_csv('/data/clean_consumption.csv', dtype=dict(cod_distrito=str, cod_concelho=str, cod_freguesia=str), parse_dates=['data'])
df = df[df['ano'].isin([2021, 2022, 2023, 2024, 2025])].copy()
df['energia_gwh'] = df['energia_ativa'] / 1e6

# ---------------------------------------------------------
# FIGURA 1: fig1_scatter_loglog.png
# ---------------------------------------------------------
df_2025 = df[(df['ano'] == 2025) & (df['e_outros'] == False)].copy()
piv_2025 = df_2025.pivot_table(index=['cod_distrito', 'distrito', 'cod_concelho', 'concelho'], 
                                columns='nivel_tensao', values='energia_gwh', aggfunc='sum').reset_index()
piv_2025.columns.name = None
piv_2025 = piv_2025.rename(columns={'Baixa': 'baixa', 'Média/Alta/Muito Alta': 'media_alta'})
piv_2025['baixa'] = piv_2025['baixa'].fillna(0)
piv_2025['media_alta'] = piv_2025['media_alta'].fillna(0)

freq_count = df_2025.groupby(['cod_distrito', 'cod_concelho'])['freguesia'].nunique().reset_index(name='n_freguesias')
piv_2025 = piv_2025.merge(freq_count, on=['cod_distrito', 'cod_concelho'])

total_concelhos_raw = len(piv_2025)
valid_log = piv_2025[(piv_2025['baixa'] > 0) & (piv_2025['media_alta'] > 0)].copy()
excluidos_fig1 = total_concelhos_raw - len(valid_log)

valid_log['baixa_supera'] = valid_log['baixa'] > valid_log['media_alta']
pct_baixa_supera = (valid_log['baixa_supera'].sum() / len(valid_log)) * 100

# Top 6 distritos por consumo total 2021-2025
tot_dist = df.groupby('distrito')['energia_gwh'].sum().reset_index()
top6_dist = tot_dist.sort_values('energia_gwh', ascending=False).head(6)['distrito'].tolist()

# Paleta Okabe-Ito para top 6, cinzento para outros
okabe_ito = ['#E69F00', '#56B4E9', '#009E73', '#F0E442', '#0072B2', '#D55E00']
distrito_palette = {}
for i, d in enumerate(top6_dist):
    distrito_palette[d] = okabe_ito[i]
# Para os outros distritos
outros_distritos = [d for d in valid_log['distrito'].unique() if d not in top6_dist]
for d in outros_distritos:
    distrito_palette[d] = '#999999'

valid_log['cor_distrito'] = valid_log['distrito'].apply(lambda x: distrito_palette[x])

fig, ax = plt.subplots(figsize=(9, 7))

# Mapeamento de tamanho seaborn: area s = 35 + (n - n_min)/(n_max - n_min)*(320 - 35)
n_min = valid_log['n_freguesias'].min()
n_max = valid_log['n_freguesias'].max()

sns.scatterplot(
    data=valid_log,
    x='baixa',
    y='media_alta',
    hue='distrito',
    palette=distrito_palette,
    size='n_freguesias',
    sizes=(35, 320),
    alpha=0.8,
    edgecolor='#333333',
    linewidth=0.5,
    legend=False,
    ax=ax
)

# Linha y = x
lim_min = min(valid_log['baixa'].min(), valid_log['media_alta'].min()) / 1.5
lim_max = max(valid_log['baixa'].max(), valid_log['media_alta'].max()) * 1.5
ax.set_xlim(lim_min, lim_max)
ax.set_ylim(lim_min, lim_max)
ax.plot([lim_min, lim_max], [lim_min, lim_max], color='#777777', linestyle='--', linewidth=1, alpha=0.7, zorder=1)

ax.set_xscale('log')
ax.set_yscale('log')

formatter = ticker.FuncFormatter(lambda v, _: fmt_pt(v, 1 if v < 1 else 0))
ax.xaxis.set_major_formatter(formatter)
ax.yaxis.set_major_formatter(formatter)

ax.set_xlabel('Consumo anual em Baixa tensão (GWh, escala log)', fontsize=11, fontweight='bold')
ax.set_ylabel('Consumo anual em Média/Alta/Muito Alta tensão (GWh, escala log)', fontsize=11, fontweight='bold')

titulo(ax, 
       f"Em {pct_baixa_supera:.1f}% dos concelhos, o consumo em Baixa tensão supera a Média/Alta/Muito Alta", 
       "Consumo anual por concelho em 2025 (E-REDES). Linha tracejada indica igualdade entre os dois níveis de tensão.")

# Anotações de concelhos (Top 2 total consumo e Top 3 ratio)
valid_log['total_cons'] = valid_log['baixa'] + valid_log['media_alta']
valid_log['ratio'] = valid_log['media_alta'] / valid_log['baixa']

top2_total = valid_log.sort_values('total_cons', ascending=False).head(2)
top_ratio = valid_log.sort_values('ratio', ascending=False).head(3)
anotar_df = pd.concat([top2_total, top_ratio]).drop_duplicates(subset=['cod_concelho'])

for _, row in anotar_df.iterrows():
    x_val = row['baixa']
    y_val = row['media_alta']
    nome = row['concelho']
    ha_val = 'right' if x_val > 500 else 'left'
    xy_text_off = (-35, 15) if x_val > 500 else (35, -15)
    ax.annotate(nome, xy=(x_val, y_val), xytext=xy_text_off, textcoords='offset points',
                ha=ha_val, va='center', fontsize=9, fontweight='bold', color='#222222',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='#ffffff', edgecolor='#aaaaaa', alpha=0.8),
                arrowprops=dict(arrowstyle='-', color='#555555', lw=0.8))

# Legenda de tamanho manual
sizes_leg = [n_min, int((n_min + n_max)/2), n_max]
handles_size = []
for s_val in sizes_leg:
    area = 35 + (s_val - n_min) / (n_max - n_min) * (320 - 35)
    ms = area ** 0.5
    handles_size.append(mlines.Line2D([], [], color='#777777', marker='s', linestyle='', markersize=ms, label=f'{s_val} freguesias'))

leg = ax.legend(handles=handles_size, title="N.º de freguesias", loc="upper left", bbox_to_anchor=(1.02, 1), frameon=True, fontsize=9, title_fontsize=9.5)
ax.add_artist(leg)

ax.annotate(f"Nota: Excluem-se {excluidos_fig1} concelhos com consumo nulo num dos níveis de tensão. Cores identificam os 6 distritos com maior consumo total (2021-2025).", 
            xy=(0, 0), xycoords='axes fraction', xytext=(0, -65), textcoords='offset points', ha='left', va='top', fontsize=8.5, color='#555555')

plt.tight_layout()
plt.savefig('/workspace/fig1_scatter_loglog.png', dpi=200, bbox_inches='tight')
plt.close()


# ---------------------------------------------------------
# FIGURA 2: fig2_heatmap_district_year.png
# ---------------------------------------------------------
piv_heatmap = df.pivot_table(index='distrito', columns='ano', values='energia_gwh', aggfunc='sum')
tot_dist_fig2 = df.groupby('distrito')['energia_gwh'].sum().sort_values(ascending=False)
piv_heatmap = piv_heatmap.loc[tot_dist_fig2.index]

total_geral = df['energia_gwh'].sum()
lisboa_porto = piv_heatmap.loc[['Lisboa', 'Porto']].sum().sum()
peso_lp = (lisboa_porto / total_geral) * 100

vmin = piv_heatmap.min().min()
vmax = piv_heatmap.max().max()

fig, ax = plt.subplots(figsize=(9, 7))

# Dataframe de texto formatado (usando map em vez de applymap)
annot_df = piv_heatmap.map(lambda v: fmt_pt(v, 0))

sns.heatmap(
    piv_heatmap,
    cmap='crest',
    norm=LogNorm(vmin=vmin, vmax=vmax),
    annot=annot_df,
    fmt='',
    cbar_kws={'label': 'Consumo anual (GWh, escala log)'},
    linewidths=0.5,
    linecolor='#ffffff',
    ax=ax
)

ax.set_xlabel('Ano', fontsize=11, fontweight='bold')
ax.set_ylabel('Distrito', fontsize=11, fontweight='bold')

titulo(ax,
       f"Lisboa e Porto concentram {peso_lp:.1f}% da energia faturada em Portugal continental (2021-2025)",
       "Consumo anual total por distrito (GWh), ordenados por volume total decrescente. Escala de cores logarítmica.")

cbar = ax.collections[0].colorbar
cbar.ax.yaxis.set_minor_locator(ticker.NullLocator())
cbar.ax.yaxis.set_minor_formatter(ticker.NullFormatter())
cbar_ticks = [t for t in [400, 800, 1500, 3000, 6000, 10000] if vmin <= t <= vmax]
cbar.set_ticks(cbar_ticks)
cbar.set_ticklabels([fmt_pt(t, 0) for t in cbar_ticks])

ax.annotate("Nota: Valores em GWh por distrito e ano, incluindo todas as categorias e freguesias. Ordenação decrescente pelo total acumulado no período.",
            xy=(0, 0), xycoords='axes fraction', xytext=(0, -55), textcoords='offset points', ha='left', va='top', fontsize=8.5, color='#555555')

plt.tight_layout()
plt.savefig('/workspace/fig2_heatmap_district_year.png', dpi=200, bbox_inches='tight')
plt.close()


# ---------------------------------------------------------
# FIGURA 3: fig3_growth_deviation.png
# ---------------------------------------------------------
cons_dist_ano = df.groupby(['distrito', 'ano'])['energia_gwh'].sum().unstack()
media_21_24 = cons_dist_ano[[2021, 2022, 2023, 2024]].mean(axis=1)
cons_2025 = cons_dist_ano[2025]
crescimento_dist = ((cons_2025 - media_21_24) / media_21_24) * 100

cons_nac_ano = df.groupby('ano')['energia_gwh'].sum()
media_nac_21_24 = cons_nac_ano[[2021, 2022, 2023, 2024]].mean()
cons_nac_2025 = cons_nac_ano[2025]
crescimento_nac = ((cons_nac_2025 - media_nac_21_24) / media_nac_21_24) * 100

desvio_dist = crescimento_dist - crescimento_nac
desvio_df = desvio_dist.reset_index(name='desvio')
desvio_df = desvio_df.sort_values('desvio', ascending=False)

max_desv_pos = desvio_df.iloc[0]['distrito']
max_desv_pos_val = desvio_df.iloc[0]['desvio']
max_desv_neg = desvio_df.iloc[-1]['distrito']
max_desv_neg_val = desvio_df.iloc[-1]['desvio']

norm_div = TwoSlopeNorm(vcenter=0, vmin=desvio_df['desvio'].min(), vmax=desvio_df['desvio'].max())
cmap_div = sns.color_palette("vlag", as_cmap=True)

district_palette_fig3 = {}
for _, row in desvio_df.iterrows():
    district_palette_fig3[row['distrito']] = cmap_div(norm_div(row['desvio']))

fig, ax = plt.subplots(figsize=(9, 8))

sns.barplot(
    data=desvio_df,
    x='desvio',
    y='distrito',
    hue='distrito',
    palette=district_palette_fig3,
    order=desvio_df['distrito'].tolist(),
    orient='h',
    legend=False,
    edgecolor='#555555',
    linewidth=0.6,
    ax=ax
)

ax.axvline(0, color='#333333', linestyle='-', linewidth=1, zorder=2)

val_min = desvio_df['desvio'].min()
val_max = desvio_df['desvio'].max()
amplitude = val_max - val_min
xmin = min(0, val_min) - 0.20 * amplitude
xmax = max(0, val_max) + 0.20 * amplitude
ax.set_xlim(xmin, xmax)

ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: fmt_pt(v, 1) + " p.p."))
ax.set_xlabel('Desvio face à média de crescimento nacional (pontos percentuais)', fontsize=11, fontweight='bold')
ax.set_ylabel('Distrito', fontsize=11, fontweight='bold')

titulo(ax,
       f"Castelo Branco lidera com maior desvio positivo (+{max_desv_pos_val:.1f} p.p.) e Aveiro o negativo ({max_desv_neg_val:.1f} p.p.)",
       "Desvio em pontos percentuais (p.p.) entre o crescimento do consumo em 2025 (vs. média 2021-2024) e o crescimento nacional.")

for p in ax.patches:
    width = p.get_width()
    y_pos = p.get_y() + p.get_height() / 2.0
    if np.isnan(width):
        continue
    offset_x = 6 if width >= 0 else -6
    ha_pos = 'left' if width >= 0 else 'right'
    val_str = fmt_pt(width, 1) + " p.p."
    ax.annotate(val_str, xy=(width, y_pos), xytext=(offset_x, 0), textcoords='offset points',
                ha=ha_pos, va='center', fontsize=9, fontweight='bold', color='#333333')

ax.annotate("Nota: Crescimento nacional de referência em 2025: +5,27% face à média 2021-2024. Valores ordenados por desvio decrescente.",
            xy=(0, 0), xycoords='axes fraction', xytext=(0, -55), textcoords='offset points', ha='left', va='top', fontsize=8.5, color='#555555')

plt.tight_layout()
plt.savefig('/workspace/fig3_growth_deviation.png', dpi=200, bbox_inches='tight')
plt.close()

print("Todas as figuras geradas com sucesso!")
