# verificacao.py - teste oficial da LFW: "estas duas fotos são da mesma pessoa?"
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PASTA = Path(__file__).parent
LIMIAR_SRA = 0.62                       # o mesmo do sistema (core/config.py)

z = np.load(PASTA / "resultados" / "embeddings_lfw.npz")
indice = {a: i for i, a in enumerate(z["arquivo"])}
vetor, detectado = z["vetor"], z["detectado"]

def caminho(nome, numero):
    return f"{nome}/{nome}_{int(numero):04d}.jpg"

# --- lê os 6.000 pares oficiais
linhas = [l for l in (PASTA / "dados" / "pairs.txt").read_text().splitlines() if l.strip()]
n_partes, por_parte = map(int, linhas[0].split())
a, b, mesma, parte = [], [], [], []
for i, linha in enumerate(linhas[1:]):
    c = linha.split()
    if len(c) == 3:                     # Nome  1  4      -> mesma pessoa
        a.append(indice[caminho(c[0], c[1])]); b.append(indice[caminho(c[0], c[2])])
        mesma.append(True)
    else:                               # Nome1 1 Nome2 3 -> pessoas diferentes
        a.append(indice[caminho(c[0], c[1])]); b.append(indice[caminho(c[2], c[3])])
        mesma.append(False)
    parte.append(i // (2 * por_parte))
a, b, mesma, parte = map(np.array, (a, b, mesma, parte))

# --- similaridade de cosseno (os vetores já vêm normalizados)
sim = np.sum(vetor[a] * vetor[b], axis=1)

def acuracia(s, r, t):
    return np.mean((s >= t) == r)

def melhor_limiar(s, r):
    candidatos = np.unique(np.round(s, 3))
    return candidatos[np.argmax([acuracia(s, r, t) for t in candidatos])]

# --- validação cruzada: escolhe o limiar em 9 partes, testa na 10ª
acc_cv, acc_sra, limiares = [], [], []
for k in range(n_partes):
    treino, teste = parte != k, parte == k
    t = melhor_limiar(sim[treino], mesma[treino])
    limiares.append(t)
    acc_cv.append(acuracia(sim[teste], mesma[teste], t))
    acc_sra.append(acuracia(sim[teste], mesma[teste], LIMIAR_SRA))

far_sra = np.mean(sim[~mesma] >= LIMIAR_SRA)    # pessoas diferentes aceitas
frr_sra = np.mean(sim[mesma] < LIMIAR_SRA)      # mesma pessoa recusada

# --- curva ROC, AUC, EER e TAR@FAR
ordem = np.argsort(-sim)
tar = np.concatenate([[0], np.cumsum(mesma[ordem]) / mesma.sum()])
far = np.concatenate([[0], np.cumsum(~mesma[ordem]) / (~mesma).sum()])
auc = np.trapz(tar, far)
i = np.argmin(np.abs(far - (1 - tar)))
eer = (far[i] + 1 - tar[i]) / 2

def tar_em_far(alvo):
    impostores = np.sort(sim[~mesma])[::-1]
    t = impostores[int(alvo * len(impostores))]
    return np.mean(sim[mesma] > t)

sem_rosto = int(np.sum(~detectado[np.unique(np.concatenate([a, b]))]))
relatorio = f"""LFW - verificação ({len(sim)} pares, {n_partes} partes)
Acurácia (validação cruzada): {100*np.mean(acc_cv):.2f}% ± {100*np.std(acc_cv):.2f}
Limiar escolhido na validação: {np.mean(limiares):.3f} ± {np.std(limiares):.3f}
Acurácia com o limiar do SRA ({LIMIAR_SRA}): {100*np.mean(acc_sra):.2f}% ± {100*np.std(acc_sra):.2f}
FAR no limiar do SRA: {100*far_sra:.2f}%    FRR no limiar do SRA: {100*frr_sra:.2f}%
AUC: {auc:.4f}    EER: {100*eer:.2f}%
TAR @ FAR=1%: {100*tar_em_far(0.01):.2f}%    TAR @ FAR=0,1%: {100*tar_em_far(0.001):.2f}%
Fotos do teste sem rosto detectado: {sem_rosto}
"""
print(relatorio)
(PASTA / "resultados" / "verificacao.txt").write_text(relatorio, encoding="utf-8")

# --- gráficos
plt.figure(figsize=(5, 4.5))
plt.plot(far, tar, lw=2)
plt.xscale("log"); plt.xlim(1e-3, 1); plt.ylim(0, 1.01); plt.grid(alpha=.3)
plt.xlabel("FAR (pessoas diferentes aceitas)"); plt.ylabel("TAR (mesma pessoa aceita)")
plt.title(f"Curva ROC - LFW (AUC {auc:.4f})")
plt.tight_layout(); plt.savefig(PASTA / "resultados" / "roc.png", dpi=200); plt.close()

plt.figure(figsize=(6, 4))
faixas = np.linspace(-0.3, 1, 66)
plt.hist(sim[mesma], faixas, alpha=.6, label="mesma pessoa")
plt.hist(sim[~mesma], faixas, alpha=.6, label="pessoas diferentes")
plt.axvline(LIMIAR_SRA, color="k", ls="--", label=f"limiar do SRA ({LIMIAR_SRA})")
plt.xlabel("similaridade de cosseno"); plt.ylabel("pares"); plt.legend()
plt.tight_layout(); plt.savefig(PASTA / "resultados" / "distribuicao.png", dpi=200); plt.close()