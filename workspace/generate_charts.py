import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.lines as mlines
from matplotlib.colors import LogNorm, TwoSlopeNorm
import seaborn as sns
import textwrap

# Configuração global
sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'

def fmt_pt(x, casas=0):
    x = round(x, casas) + 0.0
    return format(x, ",.%df" % casas).replace(",", " ").replace(".", ",").replace("-", "\u2212")

def titulo(ax, texto_titulo, texto_subtitulo, largura=95):
    linhas = textwrap.wrap(texto_subtitulo, largura)
    ax.annotate("\n".join(linhas), xy=(0, 1), xycoords="axes fraction", xytext=(0, 6), textcoords="offset points", ha="left", va="bottom", fontsize=10.5, color="#444444", linespacing=1.3)
    ax.set_title("\n".join(textwrap.wrap(texto_titulo, 60)), loc="left", fontsize=15, fontweight="bold", pad=14 + 15 * len(linhas))

# Carregar dados
df = pd.read_csv('/data/clean_consumption.csv', dtype=dict(cod_distrito=str, cod_concelho=str, cod_freguesia=str), parse_dates=['data'])
df = df[df['ano'].between(2021, 2025)].copy()
df['energia_gwh'] = df['energia_ativa'] / 1e6

# ==========================================
# FIGURA 1: Scatter log-log por concelho (2025)
# ==========================================
df_conc = df[~df['e_outros']].copy()
piv_f1 = df_conc[df_conc['ano'] == 2025].pivot_table(
    index=['cod_distrito', 'distrito', 'cod_concelho', 'concelho'],
    columns='nivel_tensao',
    values='energia_gwh',
    aggfunc='sum'
).reset_index()

freg_count = df_conc[df_conc['ano'] == 2025].groupby(['cod_concelho'])['freguesia'].nunique().reset_index(name='n_freguesias')
piv_f1 = piv_f1.merge(freg_count, on='cod_concelho')

n_excluidos = int(piv_f1['Baixa'].isna().sum() | piv_f1['Média/Alta/Muito Alta'].isna().sum() | (piv_f1['Baixa'] <= 0).sum() | (piv_f1['Média/Alta/Muito Alta'] <= 0).sum())
piv_f1_clean = piv_f1.dropna(subset=['Baixa', 'Média/Alta/Muito Alta']).copy()
piv_f1_clean = piv_f1_clean[(piv_f1_clean['Baixa'] > 0) & (piv_f1_clean['Média/Alta/Muito Alta'] > 0)].copy()

piv_f1_clean['total'] = piv_f1_clean['Baixa'] + piv_f1_clean['Média/Alta/Muito Alta']
piv_f1_clean['ratio'] = piv_f1_clean['Média/Alta/Muito Alta'] / piv_f1_clean['Baixa']

baixa_supera_pct = (piv_f1_clean['Baixa'] > piv_f1_clean['Média/Alta/Muito Alta']).mean() * 100

dist_totais = df.groupby('distrito')['energia_gwh'].sum().sort_values(ascending=False)
top6_distritos = dist_totais.head(6).index.tolist()

piv_f1_clean['distrito_grupo'] = piv_f1_clean['distrito'].apply(lambda d: d if d in top6_distritos else 'Outros distritos')

okabe_ito = {
    top6_distritos[0]: "#0072B2",
    top6_distritos[1]: "#D55E00",
    top6_distritos[2]: "#009E73",
    top6_distritos[3]: "#CC79A7",
    top6_distritos[4]: "#E69F00",
    top6_distritos[5]: "#56B4E9",
    'Outros distritos': "#888888"
}

fig, ax = plt.subplots(figsize=(10, 7.5))

sns.scatterplot(
    data=piv_f1_clean,
    x='Baixa',
    y='Média/Alta/Muito Alta',
    hue='distrito_grupo',
    palette=okabe_ito,
    size='n_freguesias',
    sizes=(35, 320),
    alpha=0.85,
    edgecolor='#333333',
    linewidth=0.5,
    legend=False,
    ax=ax
)

ax.set_xscale('log')
ax.set_yscale('log')

xmin, xmax = piv_f1_clean['Baixa'].min() / 1.5, piv_f1_clean['Baixa'].max() * 1.5
ymin, ymax = piv_f1_clean['Média/Alta/Muito Alta'].min() / 1.5, piv_f1_clean['Média/Alta/Muito Alta'].max() * 1.5
ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)

line_min = min(xmin, ymin)
line_max = max(xmax, ymax)
ax.plot([line_min, line_max], [line_min, line_max], color='#aaaaaa', linestyle='--', lw=1, zorder=1)

ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: fmt_pt(v, 1 if v < 1 else 0)))
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: fmt_pt(v, 1 if v < 1 else 0)))

ax.set_xlabel("Baixa tensão (GWh, escala log)", fontsize=11, fontweight='bold', labelpad=8)
ax.set_ylabel("Média/Alta/Muito Alta tensão (GWh, escala log)", fontsize=11, fontweight='bold', labelpad=8)

titulo(ax, f"Em {fmt_pt(baixa_supera_pct, 1)}% dos concelhos, o consumo em Baixa tensão supera o das restantes tensões", 
       "Consumo anual por concelho (2025). A linha diagonal marca a igualdade entre níveis de tensão.")

handles_dist = [mlines.Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor=okabe_ito[d], markeredgecolor="#333333", markeredgewidth=0.5, label=d) for d in top6_distritos + ['Outros distritos']]
leg1 = ax.legend(handles=handles_dist, title="Distrito", loc="upper left", bbox_to_anchor=(1.02, 1), frameon=True, fontsize=9, title_fontsize=10)
ax.add_artist(leg1)

n_min = piv_f1_clean['n_freguesias'].min()
n_max = piv_f1_clean['n_freguesias'].max()
tamanhos_amostra = [int(n_min), int((n_min + n_max) / 2), int(n_max)]
handles_size = []
for val in tamanhos_amostra:
    s = 35 + (val - n_min) / (n_max - n_min) * (320 - 35) if n_max > n_min else 35
    ms = s ** 0.5
    handles_size.append(mlines.Line2D([], [], marker="o", linestyle="", markersize=ms, markerfacecolor="#888888", markeredgecolor="#333333", markeredgewidth=0.5, label=str(val)))

ax.legend(handles=handles_size, title="N.º de freguesias", loc="upper left", bbox_to_anchor=(1.02, 0.55), frameon=True, fontsize=9, title_fontsize=10, labelspacing=2.0, borderpad=1.2, handletextpad=1.5)

SLOTS = {"e1": (0.04, 0.90, "left"), "e2": (0.04, 0.78, "left"), "e3": (0.04, 0.66, "left"), "d1": (0.80, 0.22, "right"), "d2": (0.97, 0.22, "right")}
def anotar(ax, texto, xy, slot):
    x, y, ha = SLOTS[slot]
    ax.annotate(texto, xy=xy, xycoords="data", xytext=(x, y), textcoords="axes fraction", ha=ha, va="center", fontsize=9, fontweight="bold", color="#222222", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#888888", alpha=0.95), arrowprops=dict(arrowstyle="->", color="#555555", lw=1, shrinkA=2, shrinkB=4, connectionstyle="arc3,rad=0"), zorder=5)

d_sorted = piv_f1_clean.sort_values('total', ascending=False).head(2).sort_values('Baixa')
anotar(ax, f"{d_sorted.iloc[0]['concelho']}\n{fmt_pt(d_sorted.iloc[0]['total'], 0)} GWh", (d_sorted.iloc[0]['Baixa'], d_sorted.iloc[0]['Média/Alta/Muito Alta']), "d1")
anotar(ax, f"{d_sorted.iloc[1]['concelho']}\n{fmt_pt(d_sorted.iloc[1]['total'], 0)} GWh", (d_sorted.iloc[1]['Baixa'], d_sorted.iloc[1]['Média/Alta/Muito Alta']), "d2")

r_sorted = piv_f1_clean.sort_values('ratio', ascending=False).head(3).sort_values('Média/Alta/Muito Alta', ascending=False)
slots_ratio = ["e1", "e2", "e3"]
for idx, row in r_sorted.iterrows():
    slot = slots_ratio.pop(0)
    anotar(ax, f"{row['concelho']}\nRácio: {fmt_pt(row['ratio'], 1)}", (row['Baixa'], row['Média/Alta/Muito Alta']), slot)

nota_f1 = textwrap.fill(f"Nota: Excluídos {n_excluidos} concelhos sem consumo registado num dos níveis de tensão em 2025. Dados E-REDES.", 110)
ax.annotate(nota_f1, xy=(0, 0), xycoords="axes fraction", xytext=(0, -65), textcoords="offset points", ha="left", va="top", fontsize=8.5, color="#555555")

plt.tight_layout()
plt.savefig('/workspace/fig1_scatter_loglog.png', dpi=200, bbox_inches='tight')
plt.close()


# ==========================================
# FIGURA 2: Heatmap distrito x ano (2021-2025)
# ==========================================
piv_f2 = df.groupby(['distrito', 'ano'])['energia_gwh'].sum().unstack(fill_value=0)
dist_total = piv_f2.sum(axis=1).sort_values(ascending=False)
piv_f2 = piv_f2.loc[dist_total.index]

total_geral_f2 = piv_f2.values.sum()
top2_peso_f2 = piv_f2.loc[dist_total.index[:2]].values.sum() / total_geral_f2 * 100

vmin_f2, vmax_f2 = piv_f2.values.min(), piv_f2.values.max()

annot_df = piv_f2.map(lambda v: fmt_pt(v, 0))

fig, ax = plt.subplots(figsize=(10, 8))

norm = LogNorm(vmin=vmin_f2, vmax=vmax_f2)

sns.heatmap(
    piv_f2,
    cmap="mako",
    norm=norm,
    annot=annot_df,
    fmt="",
    cbar_kws={'label': 'Consumo anual (GWh, escala log)'},
    linewidths=0.5,
    linecolor='#ffffff',
    ax=ax
)

titulo(ax, f"Lisboa e Porto concentram {fmt_pt(top2_peso_f2, 1)}% do consumo total de eletricidade do país",
       "Consumo anual por distrito e ano (2021–2025). Escala de cores logarítmica.")

ax.set_xlabel("Ano", fontsize=11, fontweight='bold', labelpad=8)
ax.set_ylabel("Distrito", fontsize=11, fontweight='bold', labelpad=8)
ax.set_xticklabels([str(int(c)) for c in piv_f2.columns], rotation=0)
ax.set_yticklabels(piv_f2.index, rotation=0)

cbar = ax.collections[0].colorbar
cbar.ax.yaxis.set_minor_locator(ticker.NullLocator())
cbar.ax.yaxis.set_minor_formatter(ticker.NullFormatter())
ticks_desejados = [t for t in [200, 500, 1000, 2000, 5000, 10000, 20000, 40000] if vmin_f2 <= t <= vmax_f2]
cbar.set_ticks(ticks_desejados)
cbar.set_ticklabels([fmt_pt(t, 0) for t in ticks_desejados])

nota_f2 = textwrap.fill("Nota: Inclui todas as faturas e categorias geográficas (incluindo 'OUTROS <Distrito>'). Dados E-REDES.", 110)
ax.annotate(nota_f2, xy=(0, 0), xycoords="axes fraction", xytext=(0, -55), textcoords="offset points", ha="left", va="top", fontsize=8.5, color="#555555")

plt.tight_layout()
plt.savefig('/workspace/fig2_heatmap_district_year.png', dpi=200, bbox_inches='tight')
plt.close()


# ==========================================
# FIGURA 3: Growth deviation (barras horizontais)
# ==========================================
df_dist_ano = df.groupby(['distrito', 'ano'])['energia_gwh'].sum().reset_index()
df_med = df_dist_ano[df_dist_ano['ano'].between(2021, 2024)].groupby('distrito')['energia_gwh'].mean().rename('media_21_24')
df_2025 = df_dist_ano[df_dist_ano['ano'] == 2025].set_index('distrito')['energia_gwh'].rename('val_2025')

df_cres = pd.DataFrame({'media_21_24': df_med, 'val_2025': df_2025})
df_cres['cres_dist'] = (df_cres['val_2025'] - df_cres['media_21_24']) / df_cres['media_21_24'] * 100

nac_med = df[df['ano'].between(2021, 2024)]['energia_gwh'].sum() / 4.0
nac_2025 = df[df['ano'] == 2025]['energia_gwh'].sum()
cres_nac = (nac_2025 - nac_med) / nac_med * 100

df_cres['desvio'] = df_cres['cres_dist'] - cres_nac
df_cres = df_cres.sort_values('desvio', ascending=False)

distritos_ord = df_cres.index.tolist()
max_desvio_dist = distritos_ord[0]
min_desvio_dist = distritos_ord[-1]
max_desvio_val = df_cres.loc[max_desvio_dist, 'desvio']
min_desvio_val = df_cres.loc[min_desvio_dist, 'desvio']

norm_div = TwoSlopeNorm(vcenter=0, vmin=df_cres['desvio'].min(), vmax=df_cres['desvio'].max())
cmap_div = sns.color_palette("vlag", as_cmap=True)
palette_dict = {d: cmap_div(norm_div(v)) for d, v in df_cres['desvio'].items()}

fig, ax = plt.subplots(figsize=(10, 8.5))

sns.barplot(
    data=df_cres.reset_index(),
    x='desvio',
    y='distrito',
    hue='distrito',
    palette=palette_dict,
    order=distritos_ord,
    orient="h",
    legend=False,
    edgecolor="#555555",
    linewidth=0.6,
    ax=ax
)

ax.axvline(0, color='#333333', linestyle='-', linewidth=1, zorder=2)

amp = df_cres['desvio'].max() - df_cres['desvio'].min()
xmin_f3 = min(0, df_cres['desvio'].min()) - 0.30 * amp
xmax_f3 = max(0, df_cres['desvio'].max()) + 0.30 * amp
ax.set_xlim(xmin_f3, xmax_f3)

ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: ("+" if v > 0 else "") + fmt_pt(v, 1)))

ax.set_xlabel("Desvio face à média nacional (pontos percentuais)", fontsize=11, fontweight='bold', labelpad=8)
ax.set_ylabel("Distrito", fontsize=11, fontweight='bold', labelpad=8)

titulo(ax, f"{max_desvio_dist} lidera o desvio positivo no crescimento do consumo em 2025 ({fmt_pt(max_desvio_val, 1)} p.p.)",
       f"Diferença entre a taxa de crescimento de 2025 (face à média 2021–2024) e a média nacional ({fmt_pt(cres_nac, 1)}%).")

for i, v in enumerate(df_cres['desvio']):
    ax.annotate(("+" if v >= 0 else "") + fmt_pt(v, 1), 
                xy=(v, i), 
                xytext=(6 if v >= 0 else -6, 0), 
                textcoords="offset points", 
                ha="left" if v >= 0 else "right", 
                va="center", 
                fontsize=9, 
                fontweight="bold", 
                color="#333333")

nota_f3 = textwrap.fill(f"Nota: Crescimento nacional de referência em 2025: {fmt_pt(cres_nac, 1)}% face à média 2021–2024. Dados E-REDES.", 110)
ax.annotate(nota_f3, xy=(0, 0), xycoords="axes fraction", xytext=(0, -55), textcoords="offset points", ha="left", va="top", fontsize=8.5, color="#555555")

plt.tight_layout()
plt.savefig('/workspace/fig3_growth_deviation.png', dpi=200, bbox_inches='tight')
plt.close()

print("Gráficos gerados com sucesso (com loop exato de anotações solicitado)!")
