# limiares.py - repete a simulação de turma (turma.py) com vários limiares
# Os sorteios são idênticos aos do turma.py (mesma semente e mesma ordem),
# então a linha do limiar 0,62 reproduz exatamente turma_limiar_0.62.txt.
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PASTA = Path(__file__).parent
LIMIARES = [0.40, 0.45, 0.50, 0.55, 0.60, 0.62, 0.65, 0.70, 0.75, 0.80]
MARGEM = 0.05
ALUNOS, CADASTROS, FOTOS_NA_CHAMADA, INTRUSOS, REPETICOES = 40, [1, 3, 5], 5, 200, 20
rng = np.random.default_rng(42)

z = np.load(PASTA / "resultados" / "embeddings_lfw.npz")
vetor = z["vetor"]
fotos = defaultdict(list)
for i, (pessoa, ok) in enumerate(zip(z["pessoa"], z["detectado"])):
    if ok:
        fotos[str(pessoa)].append(i)
maior = max(CADASTROS)
elegiveis = sorted(p for p, f in fotos.items() if len(f) >= maior + 1)
todas = sorted(fotos)


def decidir(sims, limiar):
    ordem = np.argsort(-sims)
    melhor = sims[ordem[0]]
    segundo = sims[ordem[1]] if len(sims) > 1 else 0.0
    if melhor >= limiar and melhor - segundo >= MARGEM:
        return ordem[0]
    return None


# resultado[k][limiar][taxa] -> lista com uma taxa por turma
resultado = {k: {t: defaultdict(list) for t in LIMIARES} for k in CADASTROS}
for rep in range(REPETICOES):
    # mesmos sorteios, na mesma ordem, que o turma.py
    turma = list(rng.choice(elegiveis, ALUNOS, replace=False))
    na_turma = set(turma)
    embaralhadas = {p: rng.permutation(fotos[p]) for p in turma}
    de_fora = [p for p in todas if p not in na_turma]
    intrusos = [rng.choice(fotos[p]) for p in rng.choice(de_fora, INTRUSOS, replace=False)]

    for k in CADASTROS:
        cadastro = [vetor[embaralhadas[p][:k]] for p in turma]

        def similaridades(v):
            return np.array([np.max(g @ v) for g in cadastro])

        consultas = [(aluno, similaridades(vetor[i]))
                     for aluno, p in enumerate(turma)
                     for i in embaralhadas[p][maior:maior + FOTOS_NA_CHAMADA]]
        sims_intrusos = [similaridades(vetor[i]) for i in intrusos]

        for t in LIMIARES:
            c = defaultdict(int)
            for aluno, s in consultas:
                escolhido = decidir(s, t)
                if escolhido is None:
                    c["nao_reconhecido"] += 1
                elif escolhido == aluno:
                    c["certo"] += 1
                else:
                    c["trocado"] += 1
            for s in sims_intrusos:
                c["intruso_aceito"] += int(decidir(s, t) is not None)
            for chave in ("certo", "nao_reconhecido", "trocado"):
                resultado[k][t][chave].append(c[chave] / len(consultas))
            resultado[k][t]["intruso_aceito"].append(c["intruso_aceito"] / len(intrusos))

# --- relatório
TAXAS = ("certo", "nao_reconhecido", "trocado", "intruso_aceito")
linhas = [f"Variação do limiar: {REPETICOES} turmas de {ALUNOS} alunos, margem {MARGEM}, semente 42",
          "média ± desvio padrão das 20 turmas"]
csv = ["cadastro;limiar;" + ";".join(f"{x}_media;{x}_desvio" for x in TAXAS)]
for k in CADASTROS:
    linhas += ["", f"Cadastro com {k} foto(s)",
               "limiar | certo | não reconhecido | trocado | intruso aceito"]
    for t in LIMIARES:
        r = resultado[k][t]
        linhas.append(f"{t:.2f}   | " + " | ".join(
            f"{100*np.mean(r[x]):6.2f}% ± {100*np.std(r[x]):.2f}" for x in TAXAS))
        csv.append(f"{k};{t:.2f};" + ";".join(
            f"{100*np.mean(r[x]):.2f};{100*np.std(r[x]):.2f}" for x in TAXAS))
texto = "\n".join(linhas)
print(texto)
(PASTA / "resultados" / "limiares.txt").write_text(texto, encoding="utf-8")
(PASTA / "resultados" / "limiares.csv").write_text("\n".join(csv), encoding="utf-8")

# --- gráfico: não reconhecido x intruso aceito, para cada tamanho de cadastro
fig, eixos = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
for k, estilo in zip(CADASTROS, (":", "--", "-")):
    nr = [100 * np.mean(resultado[k][t]["nao_reconhecido"]) for t in LIMIARES]
    ia = [100 * np.mean(resultado[k][t]["intruso_aceito"]) for t in LIMIARES]
    eixos[0].plot(LIMIARES, nr, estilo, marker="o", ms=3, label=f"{k} foto(s)")
    eixos[1].plot(LIMIARES, ia, estilo, marker="o", ms=3, label=f"{k} foto(s)")
for eixo, titulo in zip(eixos, ("Aluno não reconhecido (%)", "Intruso aceito (%)")):
    eixo.axvline(0.62, color="k", lw=0.8, ls="--")
    eixo.set_title(titulo, fontsize=10)
    eixo.set_xlabel("limiar de similaridade")
    eixo.grid(alpha=.3)
eixos[0].legend(title="cadastro", fontsize=8)
plt.tight_layout()
plt.savefig(PASTA / "resultados" / "limiares.png", dpi=200)
