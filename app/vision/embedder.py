"""Extração de embeddings com FaceNet (InceptionResnetV1).

Saída: vetor 512-D **L2-normalizado**. Com vetores unitários, a similaridade de
cosseno é o simples produto escalar e a relação com a distância euclidiana é
    d_euclid^2 = 2 * (1 - cos_sim)
o que permite usar o mesmo threshold nas duas métricas (ver `services/matching`).

O batch é importante: processar 20 rostos em um único forward pass custa muito
menos que 20 forwards (ver docs/OTIMIZACAO.md).
"""
from __future__ import annotations

import hashlib
import logging

import numpy as np

from app.core.config import settings

logger = logging.getLogger(__name__)


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    out = arr / norms
    return out[0] if single else out


class FaceEmbedder:
    """Carga tardia do FaceNet; modelo residente no processo."""

    def __init__(self) -> None:
        self._model = None
        self._torch = None
        self.backend = "facenet-pytorch"

    def _load(self) -> None:
        if self._model is not None or self.backend == "dev-stub":
            return
        try:
            import torch
            from facenet_pytorch import InceptionResnetV1

            torch.set_num_threads(settings.TORCH_THREADS)
            model = InceptionResnetV1(pretrained=settings.FACENET_WEIGHTS).eval()
            if settings.DEVICE != "cpu":
                model = model.to(settings.DEVICE)
            # inference_mode + sem grad em toda a inferência
            self._torch = torch
            self._model = model
            logger.info(
                "FaceNet carregado (%s, device=%s)",
                settings.FACENET_WEIGHTS, settings.DEVICE,
            )
        except Exception as exc:  # noqa: BLE001
            if settings.ENV == "prod":
                raise
            logger.warning(
                "FaceNet indisponível (%s). Usando stub determinístico de DEV — "
                "o match NÃO é biometricamente válido neste modo.", exc,
            )
            self.backend = "dev-stub"

    # ------------------------------------------------------------------ API --
    def embed(self, aligned_faces: list[np.ndarray]) -> np.ndarray:
        """`aligned_faces`: lista de (160,160,3) RGB uint8. Retorna (N, 512)."""
        if not aligned_faces:
            return np.zeros((0, settings.EMBEDDING_DIM), dtype=np.float32)
        self._load()
        if self.backend == "dev-stub":
            return self._embed_stub(aligned_faces)

        torch = self._torch
        batch = np.stack(aligned_faces).astype(np.float32)        # N,H,W,C
        batch = (batch - 127.5) / 128.0                           # normalização FaceNet
        tensor = torch.from_numpy(batch).permute(0, 3, 1, 2)      # N,C,H,W
        if settings.DEVICE != "cpu":
            tensor = tensor.to(settings.DEVICE)
        with torch.inference_mode():
            out = self._model(tensor).cpu().numpy()
        return l2_normalize(out)

    def embed_one(self, aligned_face: np.ndarray) -> np.ndarray:
        return self.embed([aligned_face])[0]

    def _embed_stub(self, faces: list[np.ndarray]) -> np.ndarray:
        """Embedding pseudo-aleatório estável por conteúdo (apenas DEV/CI)."""
        out = np.zeros((len(faces), settings.EMBEDDING_DIM), dtype=np.float32)
        for i, face in enumerate(faces):
            small = face[::8, ::8].astype(np.uint8).tobytes()
            seed = int.from_bytes(hashlib.sha256(small).digest()[:8], "big")
            rng = np.random.default_rng(seed)
            out[i] = rng.normal(size=settings.EMBEDDING_DIM)
        return l2_normalize(out)


embedder = FaceEmbedder()
