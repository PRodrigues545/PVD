import textwrap
import numpy as np
import pandas as pd
import seaborn as sns
import squarify
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.patches import Rectangle
from scipy.stats import gaussian_kde

def fmt_pt(x, casas=0):
    x = round(x, casas) + 0.0
    return format(x, ",.%df" % casas).replace(",", "\u00a0").replace(".", ",").replace("-", "\u2212")

def titulo(ax, texto_titulo, texto_subtitulo, largura=95):
    linhas = textwrap.wrap(texto_subtitulo, largura)
    ax.annotate("\n".join(linhas), xy=(0, 1), xycoords="axes fraction", xytext=(0, 6), textcoords="offset points", ha="left", va="bottom", fontsize=10.5, color="#444444", linespacing=1.3)
    ax.set_title("\n".join(textwrap.wrap(texto_titulo, 60)), loc="left", fontsize=15, fontweight="bold", pad=14 + 15 * len(linhas))

def nota(ax, texto):
    ax.annotate(textwrap.fill(texto, 110), xy=(0, 0), xycoords="axes fraction", xytext=(0, -55), textcoords="offset points", ha="left", va="top", fontsize=8.5, color="#555555")

def ridgeline(ax, grupos, cor="#0072B2", sobreposicao=2.2, xs_n=400):
    todos = np.concatenate([v for _, v in grupos])
    xs = np.linspace(todos.min() - 0.9, todos.max() + 0.9, xs_n)
    n = len(grupos)
    for i, (nome, v) in enumerate(grupos):
        y = gaussian_kde(v)(xs)
        y = y / y.max() * sobreposicao
        base = n - 1 - i
        ax.fill_between(xs, base, base + y, color=cor, alpha=0.85, ec="white", lw=1.0, zorder=i + 2)
        ax.plot(v, np.full(len(v), base - 0.06), "|", color="#333333", ms=5, mew=0.6, zorder=i + 2)
    ax.set_yticks(range(n))
    ax.set_yticklabels([nome for nome, _ in grupos][::-1])
    ax.set_ylim(-0.3, n - 1 + sobreposicao + 0.1)
    ax.set_xlim(xs.min(), xs.max())
    ax.grid(axis="y", visible=False)
    marcas = [t for t in (1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000) if xs.min() <= np.log10(t) <= xs.max()]
    ax.set_xticks([np.log10(t) for t in marcas])
    ax.set_xticklabels([fmt_pt(t) for t in marcas])

def treemap_aninhado(ax, tabela, cores):
    totais = tabela.sum(axis=1).sort_values(ascending=False)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ext = squarify.squarify(squarify.normalize_sizes(totais.values, 100, 100), 0, 0, 100, 100)
    sem_rotulo = []
    for (nome, tot), r in zip(totais.items(), ext):
        sub = tabela.loc[nome].sort_values(ascending=False)
        inner = squarify.squarify(squarify.normalize_sizes(sub.values, r["dx"], r["dy"]), r["x"], r["y"], r["dx"], r["dy"])
        for (nivel, v), s in zip(sub.items(), inner):
            ax.add_patch(Rectangle((s["x"], s["y"]), s["dx"], s["dy"], fc=cores[nivel], ec="white", lw=0.8))
        ax.add_patch(Rectangle((r["x"], r["y"]), r["dx"], r["dy"], fill=False, ec="#222222", lw=1.3))
        # Limiar ainda mais exigente (dx >= 15 e dy >= 12) e fonte menor (7.5pt) para que Viana do Castelo não tenha quebras indesejadas
        if r["dx"] >= 15 and r["dy"] >= 12:
            ax.text(r["x"] + r["dx"] / 2, r["y"] + r["dy"] / 2, nome + "\n" + fmt_pt(100 * tot / totais.sum(), 1) + " %", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#111111", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
        else:
            sem_rotulo.append(nome)
    return sem_rotulo

sns.set_theme(style="whitegrid")

df = pd.read_csv('/data/clean_consumption.csv', dtype=dict(cod_distrito=str, cod_concelho=str, cod_freguesia=str), parse_dates=['data'])
df = df[df['ano'].isin([2021, 2022, 2023, 2024, 2025])].copy()
df['gwh'] = df['energia_ativa'] / 1e6

# Q1: Barras - consumo total por ano
por_ano = df.groupby('ano')['gwh'].sum().reset_index()
ano_min = int(por_ano['ano'].min())
ano_max = int(por_ano['ano'].max())
delta_anos = ano_max - ano_min
gwh_min = por_ano.loc[por_ano['ano'] == ano_min, 'gwh'].values[0]
gwh_max = por_ano.loc[por_ano['ano'] == ano_max, 'gwh'].values[0]
cresc_pct = (gwh_max - gwh_min) / gwh_min * 100

fig, ax = plt.subplots(figsize=(8, 5))
titulo(ax, f"O consumo faturado aumentou {fmt_pt(cresc_pct, 1)} % em {fmt_pt(delta_anos)} anos", "Consumo total anual em Portugal continental (GWh)")
sns.barplot(data=por_ano, x="ano", y="gwh", color="#0072B2", edgecolor="#555555", linewidth=0.6, ax=ax)
ax.set_ylim(0, por_ano['gwh'].max() * 1.12)
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: fmt_pt(v)))
ax.set_xlabel("Ano", fontsize=11)
ax.set_ylabel("Consumo faturado (GWh)", fontsize=11)
ax.tick_params(labelsize=10)
for p in ax.patches:
    val = p.get_height()
    ax.annotate(fmt_pt(val), (p.get_x() + p.get_width() / 2, val), xytext=(0, 5), textcoords="offset points", ha="center", va="bottom", fontsize=10)
plt.tight_layout()
plt.savefig('/workspace/fig4_year.png', dpi=160, bbox_inches="tight")
plt.close(fig)

# Q2: Dot plot - consumo de 2025 por distrito
d25 = df[df['ano'] == 2025].groupby('distrito')['gwh'].sum().reset_index()
d25 = d25.sort_values(by='gwh', ascending=False).reset_index(drop=True)
ordem = d25['distrito'].tolist()
total_25 = d25['gwh'].sum()
top2_gwh = d25.iloc[:2]['gwh'].sum()
top2_pct = (top2_gwh / total_25) * 100
dist1 = d25.iloc[0]['distrito']
dist2 = d25.iloc[1]['distrito']
max_d25 = d25['gwh'].max()

fig, ax = plt.subplots(figsize=(9, 7))
titulo(ax, f"{dist1} e {dist2} concentram {fmt_pt(top2_pct, 1)} % do consumo faturado em 2025", "Consumo total faturado por distrito em 2025 (GWh)")
sns.pointplot(data=d25, x="gwh", y="distrito", order=ordem, linestyle="none", color="#0072B2", markers="o", ax=ax)
ax.set_xlim(0, max_d25 * 1.12)
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: fmt_pt(v)))
ax.set_xlabel("Consumo faturado (GWh)", fontsize=11)
ax.set_ylabel("Distrito", fontsize=11)
ax.tick_params(labelsize=10)
val_por_dist = dict(zip(d25['distrito'], d25['gwh']))
for i, d in enumerate(ordem):
    val = val_por_dist[d]
    ax.annotate(fmt_pt(val), (val, i), xytext=(8, 0), textcoords="offset points", ha="left", va="center", fontsize=9.5)
plt.tight_layout()
plt.savefig('/workspace/fig5_districts.png', dpi=160, bbox_inches="tight")
plt.close(fig)

# Q3: Heatmap - sazonalidade distrito x mês
mensal_dist_ano = df.groupby(['distrito', 'ano', 'mes'])['gwh'].sum().reset_index()
tot_dist_ano = df.groupby(['distrito', 'ano'])['gwh'].sum().reset_index().rename(columns={'gwh': 'gwh_ano'})
mensal_dist_ano = mensal_dist_ano.merge(tot_dist_ano, on=['distrito', 'ano'])
mensal_dist_ano['pct'] = (mensal_dist_ano['gwh'] / mensal_dist_ano['gwh_ano']) * 100
media_mes = mensal_dist_ano.groupby(['distrito', 'mes'])['pct'].mean().reset_index()

ordem_dist_total = df.groupby('distrito')['gwh'].sum().sort_values(ascending=False).index
piv = media_mes.pivot(index='distrito', columns='mes', values='pct').reindex(ordem_dist_total)
piv.columns = ['Jan', 'Fev', 'Mar', 'Abr', 'Mai', 'Jun', 'Jul', 'Ago', 'Set', 'Out', 'Nov', 'Dez']

media_colunas = piv.mean(axis=0)
val_pico = media_colunas.max()

texto = piv.copy()
for c in piv.columns:
    texto[c] = piv[c].apply(lambda x: fmt_pt(x, 1))

fig, ax = plt.subplots(figsize=(9, 7.5))
titulo(ax, f"Janeiro regista o maior peso médio mensal, com {fmt_pt(val_pico, 1)} % do consumo anual", "Percentagem média do consumo anual faturado por mês e distrito (2021\u22122025)")
sns.heatmap(piv, cmap="crest", annot=texto, fmt="", annot_kws={"fontsize": 8}, linewidths=0.4, linecolor="white", cbar_kws={"label": "% do consumo anual", "shrink": 0.8}, ax=ax)
ax.set_xlabel("Mês", fontsize=11)
ax.set_ylabel("Distrito", fontsize=11)
ax.tick_params(labelsize=10, rotation=0)
plt.tight_layout()
plt.savefig('/workspace/fig6_seasonality.png', dpi=160, bbox_inches="tight")
plt.close(fig)

# Q4: Histograma com densidade - concelhos 2025
conc = df[~df['e_outros']].copy()
conc25 = conc[conc['ano'] == 2025].groupby('concelho')['gwh'].sum().reset_index()
n_concelhos = len(conc25)
mediana_25 = conc25['gwh'].median()

fig, ax = plt.subplots(figsize=(8, 5))
titulo(ax, f"Metade dos {fmt_pt(n_concelhos)} concelhos consome menos de {fmt_pt(mediana_25, 1)} GWh em 2025", "Distribuição do consumo faturado anual por concelho em 2025 (GWh)")
sns.histplot(data=conc25, x="gwh", log_scale=True, kde=True, bins=20, color="#0072B2", edgecolor="white", ax=ax)
ax.axvline(mediana_25, color="#222222", linestyle="--", linewidth=1.2, label=f"Mediana: {fmt_pt(mediana_25, 1)} GWh")
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: fmt_pt(v)))
ax.xaxis.set_minor_formatter(ticker.NullFormatter())
ax.set_xlabel("Consumo anual por concelho (GWh, escala log)", fontsize=11)
ax.set_ylabel("Número de concelhos", fontsize=11)
ax.legend(loc="upper right", frameon=True, fontsize=10)
ax.tick_params(labelsize=10)
plt.tight_layout()
plt.savefig('/workspace/fig7_distribution.png', dpi=160, bbox_inches="tight")
plt.close(fig)

# Q5: Ridgeline - concelhos por distrito 2025
conc25_dist = conc[conc['ano'] == 2025].groupby(['distrito', 'concelho'])['gwh'].sum().reset_index()
conc25_dist['log_gwh'] = np.log10(conc25_dist['gwh'])
medianas_dist = conc25_dist.groupby('distrito')['gwh'].median().sort_values(ascending=False)
dist_ordem_med = medianas_dist.index.tolist()
grupos = [(d, conc25_dist[conc25_dist['distrito'] == d]['log_gwh'].values) for d in dist_ordem_med]
dist_max_med = dist_ordem_med[0]
dist_min_med = dist_ordem_med[-1]
val_max_med = medianas_dist.iloc[0]
val_min_med = medianas_dist.iloc[-1]

fig, ax = plt.subplots(figsize=(9, 8.5))
titulo(ax, f"A mediana varia entre {fmt_pt(val_min_med, 1)} GWh em {dist_min_med} e {fmt_pt(val_max_med, 1)} GWh em {dist_max_med}", "Distribuição do consumo anual dos concelhos por distrito em 2025")
ridgeline(ax, grupos, cor="#0072B2", sobreposicao=2.2, xs_n=400)
ax.set_xlabel("Consumo anual por concelho (GWh, escala log)", fontsize=11)
ax.tick_params(labelsize=10)
plt.tight_layout()
plt.savefig('/workspace/fig8_district_distributions.png', dpi=160, bbox_inches="tight")
plt.close(fig)

# Q6: Treemap aninhado - composição distrito x nivel_tensao (2021-2025)
tab = df.pivot_table(index='distrito', columns='nivel_tensao', values='gwh', aggfunc='sum')
cores = {"Baixa": "#0072B2", "Média/Alta/Muito Alta": "#E69F00"}
tot_global = tab.sum().sum()
tot_baixa = tab['Baixa'].sum()
pct_baixa = (tot_baixa / tot_global) * 100

fig, ax = plt.subplots(figsize=(10, 7.5))
titulo(ax, f"A Baixa tensão representa {fmt_pt(pct_baixa, 1)} % do consumo total faturado", "Consumo acumulado por distrito e nível de tensão (2021\u22122025, GWh)")
sem_rotulo = treemap_aninhado(ax, tab, cores)
handles = [Rectangle((0, 0), 1, 1, facecolor=cores["Baixa"], edgecolor="white"),
           Rectangle((0, 0), 1, 1, facecolor=cores["Média/Alta/Muito Alta"], edgecolor="white")]
ax.legend(handles, ["Baixa", "Média/Alta/Muito Alta"], loc="upper left", bbox_to_anchor=(1.01, 1), frameon=True, fontsize=10, title="Nível de tensão")
if sem_rotulo:
    nota(ax, f"Distritos não rotulados por reduzida dimensão: {', '.join(sem_rotulo)}.")
plt.tight_layout()
plt.savefig('/workspace/fig9_composition.png', dpi=160, bbox_inches="tight")
plt.close(fig)

print("Todas as 6 figuras geradas com sucesso (treemap ajustado para Viana do Castelo)!")
