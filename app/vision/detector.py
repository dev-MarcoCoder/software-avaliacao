"""Detecção facial com MTCNN + alinhamento + métricas de qualidade.

MTCNN (Zhang et al., 2016) é uma cascata P-Net -> R-Net -> O-Net que entrega,
além da bounding box, 5 pontos fiduciais (olho esq., olho dir., nariz, canto
esq. e dir. da boca). Esses pontos são usados aqui para duas coisas:

1. **Alinhamento** por transformada de similaridade para 160x160, que é a
   entrada esperada pelo FaceNet — alinhar reduz o erro de verificação
   significativamente em relação a recortar a bbox crua.
2. **Liveness** — o deslocamento temporal dos landmarks é um dos sinais de vida
   (ver `vision/liveness.py`).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

from app.core.config import settings

logger = logging.getLogger(__name__)

# Template canônico (ArcFace/MTCNN 5 pontos em 112x112) reescalado para 160x160.
_REF_112 = np.array(
    [
        [38.2946, 51.6963],   # olho esquerdo
        [73.5318, 51.5014],   # olho direito
        [56.0252, 71.7366],   # nariz
        [41.5493, 92.3655],   # canto esquerdo da boca
        [70.7299, 92.2041],   # canto direito da boca
    ],
    dtype=np.float32,
)
FACE_SIZE = 160
REF_LANDMARKS = _REF_112 * (FACE_SIZE / 112.0)


@dataclass
class DetectedFace:
    bbox: tuple[int, int, int, int]          # x1, y1, x2, y2 (no frame original)
    prob: float                              # confiança do detector
    landmarks: np.ndarray                    # (5, 2) float32
    aligned: np.ndarray                      # (160, 160, 3) RGB uint8
    quality: float                           # 0..1
    quality_detail: dict[str, float] = field(default_factory=dict)

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]

    @property
    def center(self) -> tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2, (self.bbox[1] + self.bbox[3]) / 2)


# --------------------------------------------------------------- qualidade ---
def _blur_variance(gray: np.ndarray) -> float:
    """Variância do Laplaciano — baixa = desfocado (ou foto de foto borrada)."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _brightness_score(gray: np.ndarray) -> float:
    """1.0 quando o brilho médio está na faixa confortável (80-180)."""
    mean = float(gray.mean())
    if 80 <= mean <= 180:
        return 1.0
    return float(max(0.0, 1.0 - abs(mean - 130) / 130.0))


def _pose_score(landmarks: np.ndarray) -> float:
    """Frontalidade: nariz centralizado entre os olhos e olhos nivelados."""
    le, re, nose = landmarks[0], landmarks[1], landmarks[2]
    eye_dist = float(np.linalg.norm(re - le)) or 1.0
    eye_mid = (le + re) / 2.0
    yaw = abs(float(nose[0] - eye_mid[0])) / eye_dist        # 0 = frontal
    roll = abs(float(re[1] - le[1])) / eye_dist
    return float(max(0.0, 1.0 - (yaw * 1.8 + roll * 1.2)))


def compute_quality(aligned_bgr_gray: np.ndarray, landmarks_local: np.ndarray,
                    face_px: int) -> tuple[float, dict[str, float]]:
    blur = _blur_variance(aligned_bgr_gray)
    detail = {
        "blur_variance": blur,
        "blur": float(min(1.0, blur / 180.0)),
        "brilho": _brightness_score(aligned_bgr_gray),
        "pose": _pose_score(landmarks_local),
        "tamanho": float(min(1.0, face_px / 160.0)),
    }
    score = (
        0.35 * detail["blur"]
        + 0.20 * detail["brilho"]
        + 0.30 * detail["pose"]
        + 0.15 * detail["tamanho"]
    )
    return float(round(score, 4)), detail


# ------------------------------------------------------------- alinhamento ---
def align_face(rgb: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Transformada de similaridade dos 5 landmarks para o template canônico."""
    src = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
    matrix, _ = cv2.estimateAffinePartial2D(
        src, REF_LANDMARKS, method=cv2.LMEDS
    )
    if matrix is None:  # fallback: recorte simples
        x1, y1 = int(src[:, 0].min()), int(src[:, 1].min())
        x2, y2 = int(src[:, 0].max()), int(src[:, 1].max())
        crop = rgb[max(0, y1):y2 + 1, max(0, x1):x2 + 1]
        if crop.size == 0:
            crop = rgb
        return cv2.resize(crop, (FACE_SIZE, FACE_SIZE))
    return cv2.warpAffine(
        rgb, matrix, (FACE_SIZE, FACE_SIZE), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )


# ---------------------------------------------------------------- detector ---
class FaceDetector:
    """Wrapper do MTCNN com carga tardia (lazy) do modelo.

    `keep_all=True` para cenário de sala de aula (múltiplos rostos por frame).
    O modelo fica residente no processo: carregar a cada request custaria ~1 s.
    """

    def __init__(self) -> None:
        self._mtcnn = None
        self._fallback: cv2.CascadeClassifier | None = None
        self.backend = "mtcnn"

    def _load(self):
        if self._mtcnn is not None or self._fallback is not None:
            return
        try:
            import torch
            from facenet_pytorch import MTCNN

            torch.set_num_threads(settings.TORCH_THREADS)
            self._mtcnn = MTCNN(
                image_size=FACE_SIZE,
                min_face_size=settings.MTCNN_MIN_FACE_SIZE,
                thresholds=settings.mtcnn_thresholds,
                factor=settings.MTCNN_FACTOR,
                post_process=False,
                keep_all=True,
                select_largest=False,
                device=settings.DEVICE,
            )
            logger.info("MTCNN carregado (device=%s)", settings.DEVICE)
        except Exception as exc:  # noqa: BLE001
            if settings.ENV == "prod":
                raise
            logger.warning(
                "MTCNN indisponível (%s). Fallback Haar Cascade apenas para DEV.",
                exc,
            )
            self._fallback = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            self.backend = "haar-dev-fallback"

    # ------------------------------------------------------------------ API --
    def detect(self, rgb: np.ndarray) -> list[DetectedFace]:
        self._load()
        if self._mtcnn is not None:
            return self._detect_mtcnn(rgb)
        return self._detect_haar(rgb)

    def _detect_mtcnn(self, rgb: np.ndarray) -> list[DetectedFace]:
        boxes, probs, points = self._mtcnn.detect(rgb, landmarks=True)
        if boxes is None:
            return []
        faces: list[DetectedFace] = []
        h, w = rgb.shape[:2]
        order = np.argsort(-(probs if probs is not None else np.zeros(len(boxes))))
        for idx in order[: settings.MAX_FACES_PER_FRAME]:
            box, prob, lm = boxes[idx], float(probs[idx]), points[idx]
            x1, y1, x2, y2 = (
                int(max(0, box[0])), int(max(0, box[1])),
                int(min(w, box[2])), int(min(h, box[3])),
            )
            if x2 <= x1 or y2 <= y1:
                continue
            aligned = align_face(rgb, lm)
            gray = cv2.cvtColor(aligned, cv2.COLOR_RGB2GRAY)
            # landmarks no referencial do recorte alinhado
            quality, detail = compute_quality(gray, REF_LANDMARKS, min(x2 - x1, y2 - y1))
            faces.append(
                DetectedFace(
                    bbox=(x1, y1, x2, y2), prob=prob,
                    landmarks=np.asarray(lm, dtype=np.float32),
                    aligned=aligned, quality=quality, quality_detail=detail,
                )
            )
        return faces

    def _detect_haar(self, rgb: np.ndarray) -> list[DetectedFace]:
        """Só para desenvolvimento sem PyTorch instalado."""
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        rects = self._fallback.detectMultiScale(gray, 1.15, 5,
                                                minSize=(settings.MTCNN_MIN_FACE_SIZE,) * 2)
        faces: list[DetectedFace] = []
        for (x, y, w_, h_) in rects[: settings.MAX_FACES_PER_FRAME]:
            # landmarks aproximados pela geometria média do rosto
            lm = np.array(
                [
                    [x + 0.31 * w_, y + 0.40 * h_],
                    [x + 0.69 * w_, y + 0.40 * h_],
                    [x + 0.50 * w_, y + 0.60 * h_],
                    [x + 0.35 * w_, y + 0.78 * h_],
                    [x + 0.65 * w_, y + 0.78 * h_],
                ],
                dtype=np.float32,
            )
            aligned = align_face(rgb, lm)
            g = cv2.cvtColor(aligned, cv2.COLOR_RGB2GRAY)
            quality, detail = compute_quality(g, REF_LANDMARKS, min(w_, h_))
            faces.append(
                DetectedFace(
                    bbox=(int(x), int(y), int(x + w_), int(y + h_)), prob=0.90,
                    landmarks=lm, aligned=aligned,
                    quality=quality, quality_detail=detail,
                )
            )
        return faces

    def passes_quality_gate(self, face: DetectedFace) -> tuple[bool, str | None]:
        if min(face.width, face.height) < settings.MIN_FACE_PIXELS:
            return False, (
                f"rosto muito pequeno ({min(face.width, face.height)}px < "
                f"{settings.MIN_FACE_PIXELS}px) — aproxime a câmera"
            )
        if face.quality_detail.get("blur_variance", 0) < settings.MIN_BLUR_VARIANCE:
            return False, "imagem desfocada"
        if face.quality_detail.get("brilho", 0) < 0.35:
            return False, "iluminação inadequada"
        if face.quality_detail.get("pose", 0) < 0.25:
            return False, "rosto muito de perfil — olhe para a câmera"
        return True, None


detector = FaceDetector()
