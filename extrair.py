# extrair.py - passa as fotos da LFW pelo reconhecimento do SRA e guarda os vetores
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PASTA = Path(__file__).parent                       # a pasta do repositório
os.environ.setdefault("TORCH_THREADS", str(max(1, (os.cpu_count() or 2) - 1)))
sys.path.insert(0, str(PASTA))                      # usa o código do SRA copiado em app/

from app.vision.detector import detector            # MTCNN + alinhamento
from app.vision.embedder import embedder            # FaceNet

detector._load()
embedder._load()
if detector.backend != "mtcnn" or embedder.backend != "facenet-pytorch":
    sys.exit("ERRO: o MTCNN ou o FaceNet não carregou. Confira a instalação (README).")

# "python extrair.py 100" processa só 100 fotos (teste rápido)
limite = int(sys.argv[1]) if len(sys.argv) > 1 else None
fotos = sorted((PASTA / "dados" / "lfw").glob("*/*.jpg"))[:limite]
print(f"{len(fotos)} fotos para processar")

arquivos, pessoas, vetores, detectados = [], [], [], []
inicio = time.time()
for n, foto in enumerate(fotos, 1):
    rgb = np.asarray(Image.open(foto).convert("RGB"))
    rostos = detector.detect(rgb)
    if rostos:
        # a pessoa rotulada está sempre no centro da foto
        cx, cy = rgb.shape[1] / 2, rgb.shape[0] / 2
        rosto = min(rostos, key=lambda r: (r.center[0] - cx) ** 2 + (r.center[1] - cy) ** 2)
        alinhado = rosto.aligned
    else:
        # nenhum rosto achado: recorte fixo do centro (e a foto fica marcada)
        h, w = rgb.shape[:2]
        lado = min(h, w) // 2
        y0, x0 = (h - lado) // 2, (w - lado) // 2
        alinhado = cv2.resize(rgb[y0:y0 + lado, x0:x0 + lado], (160, 160))

    arquivos.append(foto.relative_to(PASTA / "dados" / "lfw").as_posix())

    pessoas.append(foto.parent.name)
    vetores.append(embedder.embed([alinhado])[0])
    detectados.append(bool(rostos))

    if n % 500 == 0:
        falta = (time.time() - inicio) / n * (len(fotos) - n) / 60
        print(f"{n}/{len(fotos)} fotos (faltam ~{falta:.0f} min)")

(PASTA / "resultados").mkdir(exist_ok=True)
np.savez(PASTA / "resultados" / "embeddings_lfw.npz",
         arquivo=np.array(arquivos), pessoa=np.array(pessoas),
         vetor=np.stack(vetores).astype(np.float32), detectado=np.array(detectados))
print(f"Pronto. Rosto detectado em {sum(detectados)} de {len(fotos)} fotos.")