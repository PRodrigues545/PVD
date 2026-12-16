import textwrap
import numpy as np
import pandas as pd
import seaborn as sns
import squarify
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.patches import Rectangle
from scipy.stats import gaussian_kde

sns.set_theme(style="whitegrid")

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
    niveis = list(tabela.columns)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ext = squarify.squarify(squarify.normalize_sizes(totais.values, 100, 100), 0, 0, 100, 100)
    for nome, r in zip(totais.index, ext):
        x = r["x"]
        for nivel in niveis:
            larg = r["dx"] * tabela.loc[nome, nivel] / totais[nome]
            ax.add_patch(Rectangle((x, r["y"]), larg, r["dy"], fc=cores[nivel], ec="white", lw=0.8))
            x += larg
        ax.add_patch(Rectangle((r["x"], r["y"]), r["dx"], r["dy"], fill=False, ec="#222222", lw=1.3))
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc=cores[n], ec="white") for n in niveis], labels=niveis, title="Nível de tensão", loc="upper left", bbox_to_anchor=(1.01, 1), frameon=True, fontsize=10)
    ax.figure.tight_layout()
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    sem_rotulo = []
    for nome, r in zip(totais.index, ext):
        pct = fmt_pt(100 * totais[nome] / totais.sum(), 1)
        txt = ax.text(r["x"] + r["dx"] / 2, r["y"] + r["dy"] / 2, nome + "\n" + pct + " %", ha="center", va="center", fontsize=8, fontweight="bold", color="#111111", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
        caixa = txt.get_window_extent(renderer)
        (x0, y0), (x1, y1) = ax.transData.transform([(r["x"], r["y"]), (r["x"] + r["dx"], r["y"] + r["dy"])])
        if caixa.width > 0.85 * abs(x1 - x0) or caixa.height > 0.85 * abs(y1 - y0):
            txt.remove()
            sem_rotulo.append(nome + " (" + pct + " %)")
    return sem_rotulo

# Carregar dados
df = pd.read_csv('/data/clean_consumption.csv', dtype=dict(cod_distrito=str, cod_concelho=str, cod_freguesia=str), parse_dates=['data'])
df['gwh'] = df['energia_ativa'] / 1e6
df_anos = df[(df['ano'] >= 2021) & (df['ano'] <= 2025)].copy()

# ==========================================
# FIGURA 1 (Q1 -> fig4_year.png): BARRAS
# ==========================================
fig, ax = plt.subplots(figsize=(8, 5.5))
por_ano = df_anos.groupby('ano')['gwh'].sum().reset_index()
primeiro_ano = int(por_ano.iloc[0]['ano'])
ultimo_ano = int(por_ano.iloc[-1]['ano'])
gwh_primeiro = por_ano.iloc[0]['gwh']
gwh_ultimo = por_ano.iloc[-1]['gwh']
cresc = (gwh_ultimo - gwh_primeiro) / gwh_primeiro * 100
n_anos = len(por_ano)

print(f"Q1: crescimento {cresc:.2f} % entre {primeiro_ano} e {ultimo_ano} ({n_anos} anos)")

sns.barplot(data=por_ano, x="ano", y="gwh", color="#0072B2", edgecolor="#555555", linewidth=0.6, ax=ax)
for p in ax.patches:
    h = p.get_height()
    ax.annotate(fmt_pt(h, 1) + " GWh", (p.get_x() + p.get_width() / 2., h), xytext=(0, 5), textcoords="offset points", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#222222")

ax.set_ylim(0, por_ano['gwh'].max() * 1.12)
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: fmt_pt(v)))
ax.set_xlabel("Ano")
ax.set_ylabel("Consumo total (GWh)")

titulo(ax, f"Consumo total de energia cresceu {fmt_pt(cresc, 1)} % entre {primeiro_ano} e {ultimo_ano}", f"Evolução anual do consumo faturado em Portugal continental nos {n_anos} anos analisados.")
plt.tight_layout()
plt.savefig('/workspace/fig4_year.png', dpi=160, bbox_inches='tight')
plt.close()

# ==========================================
# FIGURA 2 (Q2 -> fig5_districts.png): DOT PLOT
# ==========================================
fig, ax = plt.subplots(figsize=(8, 7))
d25 = df_anos[df_anos['ano'] == 2025].groupby('distrito')['gwh'].sum().reset_index()
d25 = d25.sort_values(by="gwh", ascending=False)
ordem = d25["distrito"].tolist()

total_2025 = d25['gwh'].sum()
top2_gwh = d25.iloc[0]['gwh'] + d25.iloc[1]['gwh']
top2_pct = top2_gwh / total_2025 * 100
dist1 = d25.iloc[0]['distrito']
dist2 = d25.iloc[1]['distrito']

print(f"Q2: top 2 distritos ({dist1} e {dist2}) representam {top2_pct:.2f} % do consumo de 2025")

sns.pointplot(data=d25, x="gwh", y="distrito", order=ordem, linestyle="none", color="#0072B2", markers="o", ax=ax)

for i, row in d25.reset_index().iterrows():
    ax.annotate(fmt_pt(row['gwh'], 1) + " GWh", (row['gwh'], i), xytext=(8, 0), textcoords="offset points", ha="left", va="center", fontsize=9.5, fontweight="bold", color="#222222")

ax.set_xlim(0, d25['gwh'].max() * 1.12)
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: fmt_pt(v)))
ax.set_xlabel("Consumo anual (GWh)")
ax.set_ylabel("Distrito")

titulo(ax, f"Lisboa e Porto concentram {fmt_pt(top2_pct, 1)} % do consumo em 2025", f"Consumo faturado por distrito no ano de 2025, ordenado do maior para o menor.")
plt.tight_layout()
plt.savefig('/workspace/fig5_districts.png', dpi=160, bbox_inches='tight')
plt.close()

# ==========================================
# FIGURA 3 (Q3 -> fig6_seasonality.png): HEATMAP
# ==========================================
meses_nomes = {1: "Janeiro", 2: "Fevereiro", 3: "Março", 4: "Abril", 5: "Maio", 6: "Junho", 7: "Julho", 8: "Agosto", 9: "Setembro", 10: "Outubro", 11: "Novembro", 12: "Dezembro"}
df_mes = df_anos.groupby(['distrito', 'ano', 'mes'])['gwh'].sum().reset_index()
tot_dist_ano = df_anos.groupby(['distrito', 'ano'])['gwh'].sum().reset_index().rename(columns={'gwh': 'gwh_total'})
df_mes = df_mes.merge(tot_dist_ano, on=['distrito', 'ano'])
df_mes['pct'] = df_mes['gwh'] / df_mes['gwh_total'] * 100

seas = df_mes.groupby(['distrito', 'mes'])['pct'].mean().reset_index()
piv = seas.pivot(index='distrito', columns='mes', values='pct')
piv_total = df_anos.groupby('distrito')['gwh'].sum().sort_values(ascending=False)
piv = piv.reindex(piv_total.index)

# Encontrar mês com maior peso médio
media_meses = seas.groupby('mes')['pct'].mean()
mes_max_num = int(media_meses.idxmax())
mes_max_val = media_meses.max()
mes_max_nome = meses_nomes[mes_max_num]

print(f"Q3: mês com maior peso médio é {mes_max_nome} com {mes_max_val:.2f} %")

texto_anot = piv.map(lambda x: fmt_pt(x, 1) + " %")

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(piv, cmap="crest", annot=texto_anot, fmt="", annot_kws={"fontsize": 8}, linewidths=0.4, linecolor="white", cbar_kws={"label": "% do consumo anual", "shrink": 0.8}, ax=ax)

ax.set_xticklabels(["Jan", "Fev", "Mar", "Abr", "Mai", "Jun", "Jul", "Ago", "Set", "Out", "Nov", "Dez"], rotation=0)
ax.set_xlabel("Mês")
ax.set_ylabel("Distrito")

titulo(ax, f"Mês de {mes_max_nome} regista a maior média mensal com {fmt_pt(mes_max_val, 1)} % do consumo anual", f"Distribuição percentual do consumo mensal por distrito (média de 2021 a 2025).")
plt.tight_layout()
plt.savefig('/workspace/fig6_seasonality.png', dpi=160, bbox_inches='tight')
plt.close()

# ==========================================
# FIGURA 4 (Q4 -> fig7_distribution.png): HISTOGRAMA COM DENSIDADE
# ==========================================
conc = df_anos[~df_anos['e_outros']]
conc25 = conc[conc['ano'] == 2025].groupby(['cod_concelho', 'concelho'])['gwh'].sum().reset_index()
n_concelhos = len(conc25)
mediana_2025 = conc25['gwh'].median()

print(f"Q4: metade dos {n_concelhos} concelhos consome menos de {mediana_2025:.2f} GWh")

fig, ax = plt.subplots(figsize=(8, 5))
sns.histplot(data=conc25, x="gwh", log_scale=True, kde=True, bins=20, color="#0072B2", edgecolor="white", ax=ax)

ax.axvline(mediana_2025, color="#D55E00", linestyle="--", linewidth=1.8, label=f"Mediana: {fmt_pt(mediana_2025, 1)} GWh")
ax.xaxis.set_minor_formatter(ticker.NullFormatter())
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: fmt_pt(v)))
ax.set_xlabel("Consumo anual por concelho (GWh, escala log)")
ax.set_ylabel("Número de concelhos")
ax.legend(loc="upper right", frameon=True)

titulo(ax, f"Metade dos {n_concelhos} concelhos consome menos de {fmt_pt(mediana_2025, 1)} GWh em 2025", f"Distribuição do consumo anual por concelho em 2025 (escala logarítmica).")
nota(ax, "Valores de consumo anual por concelho em 2025, excluindo registos globais sem desagregação concelhia.")
plt.tight_layout()
plt.savefig('/workspace/fig7_distribution.png', dpi=160, bbox_inches='tight')
plt.close()

# ==========================================
# FIGURA 5 (Q5 -> fig8_district_distributions.png): RIDGELINE
# ==========================================
dist_medianas = conc25.merge(df_anos[['cod_concelho', 'distrito']].drop_duplicates(), on='cod_concelho')
dist_med_val = dist_medianas.groupby('distrito')['gwh'].median().sort_values(ascending=False)

grupos = []
for dist in dist_med_val.index:
    vals = dist_medianas[dist_medianas['distrito'] == dist]['gwh'].values
    vals_log = np.log10(vals)
    grupos.append((dist, vals_log))

maior_dist = dist_med_val.index[0]
maior_med = dist_med_val.iloc[0]
menor_dist = dist_med_val.index[-1]
menor_med = dist_med_val.iloc[-1]

print(f"Q5: mediana mais alta em {maior_dist} ({maior_med:.2f} GWh) e mais baixa em {menor_dist} ({menor_med:.2f} GWh)")

fig, ax = plt.subplots(figsize=(9, 8))
ridgeline(ax, grupos, cor="#0072B2", sobreposicao=2.2)

ax.set_xlabel("Consumo anual por concelho (GWh, escala log)")
ax.set_ylabel("")

titulo(ax, f"Mediana varia entre {fmt_pt(maior_med, 1)} GWh em {maior_dist} e {fmt_pt(menor_med, 1)} GWh em {menor_dist}", f"Distribuição logarítmica do consumo anual dos concelhos por distrito em 2025.")
nota(ax, "Cada linha representa a densidade de concelhos do distrito; marcas verticais indicam os concelhos individuais.")
plt.tight_layout()
plt.savefig('/workspace/fig8_district_distributions.png', dpi=160, bbox_inches='tight')
plt.close()

# ==========================================
# FIGURA 6 (Q6 -> fig9_composition.png): TREEMAP
# ==========================================
comp = df_anos.groupby(['distrito', 'nivel_tensao'])['gwh'].sum().unstack(fill_value=0)
if 'Baixa' not in comp.columns:
    comp['Baixa'] = 0
if 'Média/Alta/Muito Alta' not in comp.columns:
    comp['Média/Alta/Muito Alta'] = 0

comp = comp[['Baixa', 'Média/Alta/Muito Alta']]

total_geral = comp.sum().sum()
total_baixa = comp['Baixa'].sum()
pct_baixa = total_baixa / total_geral * 100

print(f"Q6: peso da Baixa tensão no total é {pct_baixa:.2f} %")

cores = {"Baixa": "#0072B2", "Média/Alta/Muito Alta": "#E69F00"}

fig, ax = plt.subplots(figsize=(9, 6.5))
titulo(ax, f"Baixa tensão representa {fmt_pt(pct_baixa, 1)} % do consumo total entre 2021 e 2025", f"Composição do consumo por distrito e nível de tensão (2021 a 2025).")
sem_rotulo = treemap_aninhado(ax, comp, cores)

if sem_rotulo:
    nota(ax, "Sem rótulo por falta de espaço: " + ", ".join(sem_rotulo) + ".")

plt.savefig('/workspace/fig9_composition.png', dpi=160, bbox_inches='tight')
plt.close()

print("Todas as figuras geradas com sucesso!")
