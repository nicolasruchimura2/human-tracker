"""Motor de pose MediaPipe PoseLandmarker (BlazePose, 33 pontos).

Encontra as pessoas sozinho (não precisa de caixas), por isso corre em paralelo com o
detetor de pessoas; quem só for encontrado pela pose também é marcado como pessoa.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .esqueletos import MEDIAPIPE_33
from .modelos import garantir_recurso
from .pose import PontoCorporal, PoseCorporal, SuavizadorPoses
from .suavizacao import Caixa

if TYPE_CHECKING:
    from .fontes import Fotograma

MODELOS_MEDIAPIPE = ("mediapipe-lite", "mediapipe-full", "mediapipe-heavy")


class DetetorPoseMediaPipe:
    """Deteta várias poses por fotograma (coordenadas normalizadas).

    Args:
        modelo: ``"mediapipe-lite"``, ``"mediapipe-full"`` ou ``"mediapipe-heavy"``.
        max_pessoas: número máximo de poses por fotograma.
        confianca_minima: limiar de deteção/presença/rastreio do MediaPipe.
        suavizar: aplica o filtro *One Euro* às articulações.
    """

    requer_caixas = False
    esqueleto = MEDIAPIPE_33

    def __init__(
        self,
        modelo: str = "mediapipe-full",
        max_pessoas: int = 5,
        confianca_minima: float = 0.45,
        suavizar: bool = True,
    ) -> None:
        from mediapipe.tasks.python import BaseOptions, vision

        if modelo not in MODELOS_MEDIAPIPE:
            raise ValueError(f"Modelo de pose desconhecido: {modelo!r} (opções: {', '.join(MODELOS_MEDIAPIPE)})")
        caminho = garantir_recurso(modelo)
        opcoes = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=caminho.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=max_pessoas,
            min_pose_detection_confidence=confianca_minima,
            min_pose_presence_confidence=confianca_minima,
            min_tracking_confidence=confianca_minima,
        )
        self._detetor = vision.PoseLandmarker.create_from_options(opcoes)
        self._ultimo_ts_ms = -1
        self.nome = modelo
        self.suavizador: SuavizadorPoses | None = SuavizadorPoses() if suavizar else None

    def reiniciar_suavizacao(self) -> None:
        """Esquece o histórico das poses (ex.: ao espelhar a imagem)."""
        if self.suavizador is not None:
            self.suavizador.reiniciar()

    def estimar(self, fotograma: Fotograma, alvos: list[tuple[int, Caixa]] | None = None) -> list[PoseCorporal]:
        """Devolve as poses do fotograma (``alvos`` é ignorado: o MediaPipe encontra as pessoas)."""
        import mediapipe as mp

        imagem = mp.Image(image_format=mp.ImageFormat.SRGB, data=fotograma.rgb)
        ts_ms = max(self._ultimo_ts_ms + 1, int(fotograma.instante * 1000))
        self._ultimo_ts_ms = ts_ms
        resultado = self._detetor.detect_for_video(imagem, ts_ms)

        poses: list[PoseCorporal] = []
        for landmarks in resultado.pose_landmarks:
            pontos = tuple(
                PontoCorporal(
                    x=float(ponto.x),
                    y=float(ponto.y),
                    visibilidade=float(np.clip(getattr(ponto, "visibility", 0.0) or 0.0, 0.0, 1.0)),
                )
                for ponto in landmarks
            )
            if len(pontos) == MEDIAPIPE_33.n_pontos:
                poses.append(PoseCorporal(pontos, MEDIAPIPE_33))
        if self.suavizador is not None:
            poses = self.suavizador.atualizar(poses, fotograma.instante)
        return poses

    def fechar(self) -> None:
        self._detetor.close()
