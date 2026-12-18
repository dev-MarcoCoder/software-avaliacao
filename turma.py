# turma.py - simula a chamada do SRA com turmas sorteadas da LFW
from collections import defaultdict
from pathlib import Path

import numpy as np

PASTA = Path(__file__).parent
LIMIAR, MARGEM = 0.62, 0.05       # regra do sistema (services/matching.py)
ALUNOS = 40                       # tamanho da turma
CADASTROS = [1, 3, 5]             # fotos de cadastro por aluno a comparar
FOTOS_NA_CHAMADA = 5              # fotos de cada aluno apresentadas na chamada
INTRUSOS = 200                    # fotos de pessoas de fora da turma
REPETICOES = 20                   # turmas sorteadas
rng = np.random.default_rng(42)   # semente fixa: quem repetir obtém o mesmo

z = np.load(PASTA / "resultados" / "embeddings_lfw.npz")
vetor = z["vetor"]
fotos = defaultdict(list)          # pessoa -> índices das fotos com rosto detectado
for i, (pessoa, ok) in enumerate(zip(z["pessoa"], z["detectado"])):
    if ok:
        fotos[str(pessoa)].append(i)
maior = max(CADASTROS)
elegiveis = sorted(p for p, f in fotos.items() if len(f) >= maior + 1)
todas = sorted(fotos)
print(f"{len(elegiveis)} pessoas com {maior + 1}+ fotos podem ser 'alunos'")

def decidir(sims):
    """Mesma regra do SRA: melhor >= limiar e margem >= 0,05 sobre o 2º."""
    ordem = np.argsort(-sims)
    melhor = sims[ordem[0]]
    segundo = sims[ordem[1]] if len(sims) > 1 else 0.0
    if melhor >= LIMIAR and melhor - segundo >= MARGEM:
        return ordem[0]
    return None

resultado = {k: defaultdict(list) for k in CADASTROS}
for rep in range(REPETICOES):
    turma = list(rng.choice(elegiveis, ALUNOS, replace=False))
    na_turma = set(turma)
    embaralhadas = {p: rng.permutation(fotos[p]) for p in turma}
    de_fora = [p for p in todas if p not in na_turma]
    intrusos = [rng.choice(fotos[p]) for p in rng.choice(de_fora, INTRUSOS, replace=False)]

    for k in CADASTROS:
        cadastro = [vetor[embaralhadas[p][:k]] for p in turma]

        def similaridades(v):     # melhor foto de cadastro de cada aluno
            return np.array([np.max(g @ v) for g in cadastro])

        c = defaultdict(int)
        for aluno, p in enumerate(turma):
            for i in embaralhadas[p][maior:maior + FOTOS_NA_CHAMADA]:
                s = similaridades(vetor[i])
                escolhido = decidir(s)
                c["total"] += 1
                c["rank1"] += int(np.argmax(s) == aluno)
                if escolhido is None:
                    c["nao_reconhecido"] += 1
                elif escolhido == aluno:
                    c["certo"] += 1
                else:
                    c["trocado"] += 1
        for i in intrusos:
            c["intruso_aceito"] += int(decidir(similaridades(vetor[i])) is not None)

        for chave in ("rank1", "certo", "nao_reconhecido", "trocado"):
            resultado[k][chave].append(c[chave] / c["total"])
        resultado[k]["intruso_aceito"].append(c["intruso_aceito"] / len(intrusos))

linhas = [f"Simulação: {REPETICOES} turmas de {ALUNOS} alunos, limiar {LIMIAR}, margem {MARGEM}",
          "cadastro | rank-1 | certo | não reconhecido | trocado | intruso aceito"]
for k in CADASTROS:
    r = resultado[k]
    linhas.append(f"{k} foto(s) | " + " | ".join(
        f"{100*np.mean(r[x]):.2f}% ± {100*np.std(r[x]):.2f}"
        for x in ("rank1", "certo", "nao_reconhecido", "trocado", "intruso_aceito")))
texto = "\n".join(linhas)
print(texto)
(PASTA / "resultados" / f"turma_limiar_{LIMIAR}.txt").write_text(texto, encoding="utf-8")