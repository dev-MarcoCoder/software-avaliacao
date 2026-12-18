# figuras.py - gera as figuras do artigo (vírgula decimal, largura de uma coluna)
# Usa resultados/embeddings_lfw.npz, dados/pairs.txt e resultados/limiares.csv.
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

PASTA = Path(__file__).parent
SAIDA = PASTA / "resultados" / "figuras"
SAIDA.mkdir(parents=True, exist_ok=True)
LIMIAR_SRA = 0.62
virgula = FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",").replace("-", "−"))
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 8})

# --- similaridades dos 6.000 pares oficiais (mesma leitura do verificacao.py)
z = np.load(PASTA / "resultados" / "embeddings_lfw.npz")
indice = {a: i for i, a in enumerate(z["arquivo"])}
vetor = z["vetor"]
caminho = lambda nome, n: f"{nome}/{nome}_{int(n):04d}.jpg"
linhas = [l for l in (PASTA / "dados" / "pairs.txt").read_text().splitlines() if l.strip()]
a, b, mesma = [], [], []
for linha in linhas[1:]:
    c = linha.split()
    if len(c) == 3:
        a.append(indice[caminho(c[0], c[1])]); b.append(indice[caminho(c[0], c[2])]); mesma.append(True)
    else:
        a.append(indice[caminho(c[0], c[1])]); b.append(indice[caminho(c[2], c[3])]); mesma.append(False)
a, b, mesma = map(np.array, (a, b, mesma))
sim = np.sum(vetor[a] * vetor[b], axis=1)

# --- Figura: distribuição das similaridades
fig, ax = plt.subplots(figsize=(3.4, 2.4))
faixas = np.linspace(np.floor(sim.min() * 20) / 20, 1.0, 61)
ax.hist(sim[~mesma], faixas, alpha=.65, label="pessoas diferentes")
ax.hist(sim[mesma], faixas, alpha=.65, label="mesma pessoa")
ax.axvline(LIMIAR_SRA, color="k", ls="--", lw=1, label="limiar do SRA (0,62)")
ax.set_xlabel("similaridade de cosseno")
ax.set_ylabel("número de pares")
ax.xaxis.set_major_formatter(virgula)
ax.legend(loc="upper left", frameon=False)
fig.tight_layout()
fig.savefig(SAIDA / "distribuicao.png", dpi=300)
plt.close(fig)

# --- Figura: efeito do limiar (dois painéis empilhados)
dados = np.genfromtxt(PASTA / "resultados" / "limiares.csv", delimiter=";", names=True)
fig, eixos = plt.subplots(2, 1, figsize=(3.4, 4.2), sharex=True)
for k, estilo in zip((1, 3, 5), (":", "--", "-")):
    d = dados[dados["cadastro"] == k]
    eixos[0].plot(d["limiar"], d["nao_reconhecido_media"], estilo, marker="o", ms=2.5, label=f"{k} foto" + ("s" if k > 1 else ""))
    eixos[1].plot(d["limiar"], d["intruso_aceito_media"], estilo, marker="o", ms=2.5)
for eixo, titulo in zip(eixos, ("(a) aluno não reconhecido (%)", "(b) intruso aceito (%)")):
    eixo.axvline(LIMIAR_SRA, color="k", lw=0.8, ls="--")
    eixo.set_title(titulo, loc="left")
    eixo.grid(alpha=.3)
    eixo.xaxis.set_major_formatter(virgula)
    eixo.yaxis.set_major_formatter(virgula)
eixos[0].legend(title="cadastro", frameon=False)
eixos[1].set_xlabel("limiar de similaridade")
fig.tight_layout()
fig.savefig(SAIDA / "limiares.png", dpi=300)
plt.close(fig)
print("Figuras salvas em", SAIDA)
