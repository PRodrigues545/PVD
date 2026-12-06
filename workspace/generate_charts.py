import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.lines as mlines
from matplotlib.colors import LogNorm, TwoSlopeNorm
import seaborn as sns
import textwrap

# Configurações globais de estilo
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

def titulo(ax, texto_titulo, texto_subtitulo, largura=90):
    linhas = textwrap.wrap(texto_subtitulo, largura)
    ax.annotate("\n".join(linhas), xy=(0, 1), xycoords="axes fraction", xytext=(0, 6), textcoords="offset points", ha="left", va="bottom", fontsize=10.5, color="#444444", linespacing=1.3)
    ax.set_title("\n".join(textwrap.wrap(texto_titulo, 65)), loc="left", fontsize=14, fontweight="bold", pad=14 + 15 * len(linhas))

def fmt_milhares(x, pos):
    return f"{x:,.0f}".replace(",", " ")

# Carregar dados
df = pd.read_csv('/data/clean_consumption.csv', dtype=dict(cod_distrito=str, cod_concelho=str, cod_freguesia=str), parse_dates=['data'])
df_5y = df[df['ano'].between(2021, 2025)].copy()

# ==========================================
# FIGURA 1: Scatter Log-Log (2025)
# ==========================================
df_2025 = df_5y[(df_5y['ano'] == 2025) & (~df_5y['e_outros'])].copy()
piv_2025 = df_2025.pivot_table(index=['distrito', 'concelho'], columns='nivel_tensao', values='energia_ativa', aggfunc='sum', fill_value=0) / 1e6
piv_2025.columns = ['Baixa', 'Media_Alta']
num_freg = df_2025.groupby(['distrito', 'concelho'])['freguesia'].nunique().rename('n_freguesias')
piv_2025 = piv_2025.join(num_freg).reset_index()

excluidos_fig1 = piv_2025[(piv_2025['Baixa'] <= 0) | (piv_2025['Media_Alta'] <= 0)]
piv_2025 = piv_2025[(piv_2025['Baixa'] > 0) & (piv_2025['Media_Alta'] > 0)]

tot_dist = df_5y.groupby('distrito')['energia_ativa'].sum().sort_values(ascending=False)
top6 = tot_dist.head(6).index.tolist()

okabe_ito = {
    'Lisboa': '#E69F00',   # Laranja
    'Porto': '#56B4E9',    # Azul claro
    'Setúbal': '#009E73',  # Verde azulado
    'Aveiro': '#F0E442',   # Amarelo
    'Braga': '#0072B2',    # Azul escuro
    'Coimbra': '#D55E00',  # Vermelho alaranjado
}
cinzento_outros = '#999999'

piv_2025['cor_distrito'] = piv_2025['distrito'].apply(lambda d: okabe_ito[d] if d in top6 else cinzento_outros)

fig, ax = plt.subplots(figsize=(10, 8))

lims = [max(piv_2025['Baixa'].min(), piv_2025['Media_Alta'].min()), max(piv_2025['Baixa'].max(), piv_2025['Media_Alta'].max())]
ax.plot([1e-2, 1e4], [1e-2, 1e4], color='#aaaaaa', linestyle='--', linewidth=1, zorder=1, label='Consumo igual em ambos os níveis')

for d in top6:
    subset = piv_2025[piv_2025['distrito'] == d]
    ax.scatter(subset['Baixa'], subset['Media_Alta'], s=subset['n_freguesias']*5, color=okabe_ito[d], alpha=0.85, edgecolor='black', linewidth=0.5, label=d, zorder=3)

subset_outros = piv_2025[~piv_2025['distrito'].isin(top6)]
ax.scatter(subset_outros['Baixa'], subset_outros['Media_Alta'], s=subset_outros['n_freguesias']*5, color=cinzento_outros, alpha=0.6, edgecolor='black', linewidth=0.4, label='Outros distritos', zorder=2)

ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlim(0.5, 300)
ax.set_ylim(0.5, 1000)

ax.xaxis.set_major_formatter(ticker.FuncFormatter(fmt_milhares))
ax.yaxis.set_major_formatter(ticker.FuncFormatter(fmt_milhares))

ax.set_xlabel('Consumo anual em Baixa tensão (GWh/ano, escala log)', fontsize=11, fontweight='bold')
ax.set_ylabel('Consumo anual em Média/Alta/Muito Alta tensão (GWh/ano, escala log)', fontsize=11, fontweight='bold')

titulo(ax, "Concelhos industriais destacam-se no consumo em alta tensão face à baixa tensão", 
       "Consumo anual por concelho em 2025 (GWh). Linha diagonal indica igualdade entre níveis de tensão. Excluímos 3 concelhos sem registo num dos níveis.")

concelhos_anotar = ['Lisboa', 'Porto', 'Sines', 'Aveiro', 'Palmela', 'Sintra']
for _, row in piv_2025[piv_2025['concelho'].isin(concelhos_anotar)].iterrows():
    offset_x, offset_y = 1.15, 1.05
    if row['concelho'] == 'Lisboa':
        offset_x, offset_y = 1.15, 0.7
    elif row['concelho'] == 'Porto':
        offset_x, offset_y = 1.15, 1.2
    ax.annotate(row['concelho'], (row['Baixa'], row['Media_Alta']), xytext=(row['Baixa']*offset_x, row['Media_Alta']*offset_y),
                fontsize=9, fontweight='bold', color='#222222',
                arrowprops=dict(arrowstyle="-", color='#666666', lw=0.8, connectionstyle="arc3"))

handles_cor = [mlines.Line2D([], [], color=okabe_ito[d], marker='o', linestyle='', markersize=8, label=d) for d in top6]
handles_cor.append(mlines.Line2D([], [], color=cinzento_outros, marker='o', linestyle='', markersize=8, label='Outros distritos'))

leg1 = ax.legend(handles=handles_cor, title='Distrito', loc='upper left', frameon=True, facecolor='white', framealpha=0.9, fontsize=9, title_fontsize=10)
ax.add_artist(leg1)

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig('/workspace/fig1_scatter_loglog.png', dpi=200)
plt.close()


# ==========================================
# FIGURA 2: Heatmap Distrito x Ano
# ==========================================
dist_ano_gwh = df_5y.groupby(['distrito', 'ano'])['energia_ativa'].sum().unstack(fill_value=0) / 1e6
tot_dist_fig2 = dist_ano_gwh.sum(axis=1).sort_values(ascending=False)
dist_ano_gwh = dist_ano_gwh.loc[tot_dist_fig2.index]

fig, ax = plt.subplots(figsize=(10, 8))

sns.heatmap(dist_ano_gwh, annot=True, fmt=".0f", cmap='mako', norm=LogNorm(vmin=dist_ano_gwh.values.min(), vmax=dist_ano_gwh.values.max()),
            cbar_kws={'label': 'Consumo anual (GWh, escala log)'}, ax=ax, linewidths=0.5, linecolor='white')

ax.set_xlabel('Ano', fontsize=11, fontweight='bold')
ax.set_ylabel('Distrito', fontsize=11, fontweight='bold')

titulo(ax, "Lisboa e Porto lideram o consumo elétrico nacional, com estabilidade entre 2021 e 2025",
       "Consumo anual total por distrito (GWh). Valores anotados nas células. Escala de cor logarítmica devido à assimetria territorial.")

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig('/workspace/fig2_heatmap_district_year.png', dpi=200)
plt.close()


# ==========================================
# FIGURA 3: Growth Deviation (Desvio de Crescimento)
# ==========================================
med_2124 = df_5y[df_5y['ano'].between(2021, 2024)].groupby('distrito')['energia_ativa'].sum() / 4.0
tot_2025 = df_5y[df_5y['ano'] == 2025].groupby('distrito')['energia_ativa'].sum()
cresc_dist = (tot_2025 - med_2124) / med_2124 * 100.0

med_2124_nat = df_5y[df_5y['ano'].between(2021, 2024)]['energia_ativa'].sum() / 4.0
tot_2025_nat = df_5y[df_5y['ano'] == 2025]['energia_ativa'].sum()
cresc_nat = (tot_2025_nat - med_2124_nat) / med_2124_nat * 100.0

desvio = (cresc_dist - cresc_nat).sort_values()

fig, ax = plt.subplots(figsize=(10, 9))

norm = TwoSlopeNorm(vcenter=0, vmin=desvio.min(), vmax=desvio.max())
cmap = plt.get_cmap('vlag')
colors = [cmap(norm(val)) for val in desvio.values]

bars = ax.barh(desvio.index, desvio.values, color=colors, edgecolor='#444444', linewidth=0.6)
ax.axvline(0, color='#333333', linewidth=1.2, linestyle='-', zorder=3)

for bar, val in zip(bars, desvio.values):
    width = bar.get_width()
    ha = 'left' if width >= 0 else 'right'
    offset = 0.3 if width >= 0 else -0.3
    ax.text(width + offset, bar.get_y() + bar.get_height()/2., f"{val:+.1f} pp",
            ha=ha, va='center', fontsize=9.5, color='#333333', fontweight='bold')

ax.set_xlabel('Desvio face à média de crescimento nacional (pontos percentuais)', fontsize=11, fontweight='bold')
ax.set_ylabel('Distrito', fontsize=11, fontweight='bold')

max_abs = max(abs(desvio.min()), abs(desvio.max()))
ax.set_xlim(-max_abs * 1.3, max_abs * 1.3)

titulo(ax, "Crescimento do consumo em 2025 diverge acentuadamente entre o interior dinâmico e o litoral industrial",
       f"Desvio percentual do crescimento em 2025 (face à média 2021-2024) comparado com a média nacional (+{cresc_nat:.1f}%).")

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig('/workspace/fig3_growth_deviation.png', dpi=200)
plt.close()

print("Todas as figuras regeneradas com sucesso após ajuste do layout (rect=[0, 0, 1, 0.93]).")
