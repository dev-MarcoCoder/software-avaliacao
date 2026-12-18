# Avaliação do reconhecimento facial do SRA na base LFW

Este repositório traz os *scripts* usados para avaliar o módulo de
reconhecimento facial do **SRA – Sistema de Registro Acadêmico** na base
pública *Labeled Faces in the Wild* (LFW). São os resultados do artigo
**"Reconhecimento facial com MTCNN e FaceNet para registro de presença:
avaliação em base pública"**.

Nenhum participante foi envolvido: todas as imagens vêm da LFW, uma base
pública para pesquisa.

## O que é avaliado

O pipeline é o mesmo do SRA, e o código de visão computacional do sistema
está copiado sem alterações na pasta [`app/`](app):

1. **Detecção** com o MTCNN (*facenet-pytorch*);
2. **Alinhamento** pelos 5 pontos do rosto para 160 × 160 *pixels*;
3. **Extração** do vetor de 512 dimensões com o FaceNet (InceptionResnetV1
   treinada na VGGFace2);
4. **Comparação** por similaridade de cosseno, com o limiar do sistema
   (0,62) e margem mínima de 0,05 sobre o segundo colocado.

Os testes são dois:

| Teste | Script | Pergunta |
|---|---|---|
| Verificação (protocolo oficial da LFW) | `verificacao.py` | Estas duas fotos são da mesma pessoa? (6.000 pares, 10 partes) |
| Simulação de chamada em turma | `turma.py` | Numa turma de 40 alunos, a presença vai para a pessoa certa? Alguém de fora ganha presença? |

E uma análise complementar:

| Análise | Script | Pergunta |
|---|---|---|
| Sensibilidade do limiar | `limiares.py` | Como os erros mudam com limiares de 0,40 a 0,80? |

## Requisitos

- Python **3.11** (o PyTorch 2.2 usado não funciona no 3.13 ou 3.14);
- cerca de 3 GB livres;
- não precisa de placa de vídeo: tudo roda no processador.

## Instalação

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

Se o Windows bloquear o `Activate.ps1` ("a execução de scripts foi
desabilitada"), libere só para a janela atual e ative de novo:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Baixar a base LFW

As fotos **não** estão neste repositório: a licença da LFW não permite
redistribuí-las. Crie a pasta `dados` (`mkdir dados`), baixe as cópias
mantidas pela biblioteca *scikit-learn* e coloque os dois arquivos nela:

| Arquivo | Link | SHA-256 |
|---|---|---|
| `lfw.tgz` | https://ndownloader.figshare.com/files/5976018 | `055F7D9C632D7370E6FB4AFC7468D40F970C34A80D4C6F50FFEC63F5A8D536C0` |
| `pairs.txt` | https://ndownloader.figshare.com/files/5976006 | `EA42330C62C92989F9D7C03237ED5D591365E89B3E649747777B70E692DC1592` |

Confira a integridade e descompacte:

```powershell
Get-FileHash dados\lfw.tgz
Get-FileHash dados\pairs.txt
tar -xzf dados\lfw.tgz -C dados
```

Devem ficar 5.749 pastas e 13.233 fotos em `dados/lfw`.

## Como rodar

Com a `.venv` ativa, nesta ordem:

```powershell
python extrair.py        # extrai os vetores das 13.233 fotos (15 min a 2 h)
python verificacao.py    # Teste 1: verificação
python turma.py          # Teste 2: simulação de turma
python limiares.py       # análise de sensibilidade do limiar
python figuras.py        # figuras do artigo
```

`python extrair.py 100` processa só as 100 primeiras fotos, para um teste
rápido da instalação.

O `extrair.py` grava os vetores em `resultados/embeddings_lfw.npz`. Esse
arquivo **não** é publicado: são dados biométricos de pessoas reais.

## Resultados esperados

A simulação usa a semente fixa 42, então quem rodar obtém exatamente os
mesmos números. Os arquivos estão em [`resultados/`](resultados).

**Verificação** (`resultados/verificacao.txt`):

| Medida | Valor |
|---|---|
| Acurácia, limiar por validação cruzada | 99,12% (desvio padrão 0,53; erro padrão 0,18) |
| Acurácia, limiar do SRA (0,62) | 94,52% |
| FAR / FRR no limiar 0,62 | 0,07% / 10,90% |
| AUC / EER | 0,9994 / 0,80% |
| TAR com FAR = 1% / 0,1% | 99,20% / 98,07% |

**Simulação de turma** (`resultados/turma_limiar_0.62.txt`, 20 turmas de
40 alunos, limiar 0,62, margem 0,05):

| Fotos de cadastro | Presença certa | Não reconhecido | Aluno trocado | Intruso aceito |
|---|---|---|---|---|
| 1 | 89,25% | 10,72% | 0,03% | 1,35% |
| 3 | 97,27% | 2,67% | 0,07% | 2,12% |
| 5 | 98,89% | 1,04% | 0,07% | 2,63% |

A análise do limiar está em `resultados/limiares.txt`, `limiares.csv` e
`limiares.png`.

Ambiente usado: Intel Core i5-13420H, 16 GB, Windows 11, só CPU, com as
versões de [`requirements.txt`](requirements.txt). O MTCNN detectou rosto
em todas as 13.233 fotos.

## Estrutura

```
app/              código de visão do SRA (detector e embedder), sem alterações
extrair.py        extrai os vetores das fotos
verificacao.py    Teste 1: protocolo oficial de verificação da LFW
turma.py          Teste 2: simulação de chamada em turma
limiares.py       análise de sensibilidade do limiar
figuras.py        figuras do artigo (vírgula decimal)
dados/            a LFW baixada (fora do Git)
resultados/       resultados em texto, tabelas e gráficos
```

## Como citar a LFW

Huang, G. B.; Mattar, M.; Berg, T.; Learned-Miller, E. Labeled Faces in the
Wild: A Database for Studying Face Recognition in Unconstrained
Environments. *Workshop on Faces in 'Real-Life' Images: Detection,
Alignment, and Recognition*, Marseille, 2008.

## Licença

O código deste repositório está sob a licença MIT (ver [`LICENSE`](LICENSE)).
A base LFW e os pesos do FaceNet seguem as licenças dos seus autores.
