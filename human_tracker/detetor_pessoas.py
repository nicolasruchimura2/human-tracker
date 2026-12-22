"""Deteções de pessoas: tipos comuns, detetor EfficientDet (MediaPipe), fusão e desenho.

Os detetores devolvem **todas** as deteções acima de um limiar baixo (0,25). Quem
decide o que é fiável é o rastreador (:mod:`human_tracker.rastreador_pessoas`), que
usa as deteções de confiança alta para criar pessoas e as de confiança baixa só para
continuar a seguir pessoas já conhecidas (estratégia do ByteTrack).

Nada é gravado em disco: os fotogramas são processados em memória e descartados.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import cv2
import numpy as np

from .modelos import garantir_recurso
from .suavizacao import Caixa

if TYPE_CHECKING:
    from .fontes import Fotograma

COR_PESSOA = (70, 220, 100)  # BGR, partilhada com o desenho da pose


@dataclass(frozen=True)
class Deteccao:
    """Uma pessoa detetada num fotograma."""

    caixa: Caixa
    confianca: float


class DetetorPessoas(Protocol):
    """Interface comum aos detetores de pessoas."""

    nome: str

    def detetar(self, fotograma: Fotograma) -> list[Deteccao]: ...

    def fechar(self) -> None: ...


def calcular_iou(a: Caixa, b: Caixa) -> float:
    """Interseção sobre união de duas caixas ``(x0, y0, x1, y1)``."""
    largura = min(a[2], b[2]) - max(a[0], b[0])
    altura = min(a[3], b[3]) - max(a[1], b[1])
    if largura <= 0 or altura <= 0:
        return 0.0
    intersecao = largura * altura
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersecao / max(1e-9, area_a + area_b - intersecao)


def _contem(caixa: Caixa, x: float, y: float) -> bool:
    return caixa[0] <= x <= caixa[2] and caixa[1] <= y <= caixa[3]


def fundir_deteccoes(
    deteccoes: list[Deteccao], caixas_extra: list[Caixa], confianca_extra: float = 0.5, iou_maximo: float = 0.3
) -> list[Deteccao]:
    """Acrescenta às deteções as caixas extra (ex.: vindas da pose) que não correspondem a nenhuma.

    Uma caixa extra é considerada a mesma pessoa que uma deteção se se sobrepuserem
    (IoU ≥ ``iou_maximo``) ou se o centro de uma estiver dentro da outra (caso de
    uma pose só de meio corpo dentro da caixa do corpo inteiro).
    """
    resultado = list(deteccoes)
    for extra in caixas_extra:
        cx, cy = (extra[0] + extra[2]) / 2, (extra[1] + extra[3]) / 2
        repetida = any(
            calcular_iou(extra, d.caixa) >= iou_maximo
            or _contem(d.caixa, cx, cy)
            or _contem(extra, (d.caixa[0] + d.caixa[2]) / 2, (d.caixa[1] + d.caixa[3]) / 2)
            for d in resultado
        )
        if not repetida:
            resultado.append(Deteccao(extra, confianca_extra))
    return resultado


def recortar_caixa(x0: float, y0: float, x1: float, y1: float, largura: int, altura: int) -> Caixa | None:
    """Limita a caixa à imagem; devolve ``None`` se ficar com menos de 4 px de lado."""
    x0, x1 = float(np.clip(x0, 0, largura - 1)), float(np.clip(x1, 0, largura - 1))
    y0, y1 = float(np.clip(y0, 0, altura - 1)), float(np.clip(y1, 0, altura - 1))
    if x1 - x0 > 4 and y1 - y0 > 4:
        return (x0, y0, x1, y1)
    return None


class DetetorEfficientDet:
    """Deteta pessoas com o ``ObjectDetector`` do MediaPipe (EfficientDet-Lite0/Lite2, COCO).

    Args:
        modelo: ``"efficientdet-lite0"`` (rápido) ou ``"efficientdet-lite2"`` (mais pessoas
            pequenas/distantes, ~3× mais lento).
        confianca_minima: limiar abaixo do qual as deteções são descartadas.
        max_pessoas: número máximo de deteções por fotograma.
    """

    def __init__(self, modelo: str = "efficientdet-lite0", confianca_minima: float = 0.25, max_pessoas: int = 15) -> None:
        from mediapipe.tasks.python import BaseOptions, vision

        caminho = garantir_recurso(modelo)
        opcoes = vision.ObjectDetectorOptions(
            base_options=BaseOptions(model_asset_buffer=caminho.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            max_results=max_pessoas,
            score_threshold=confianca_minima,
            category_allowlist=["person"],
        )
        self._detetor = vision.ObjectDetector.create_from_options(opcoes)
        self.nome = modelo
        self.confianca_minima = confianca_minima
        self._ultimo_ts_ms = -1

    def detetar(self, fotograma: Fotograma) -> list[Deteccao]:
        """Devolve as pessoas detetadas no fotograma."""
        import mediapipe as mp

        imagem = mp.Image(image_format=mp.ImageFormat.SRGB, data=fotograma.rgb)
        ts_ms = max(self._ultimo_ts_ms + 1, int(fotograma.instante * 1000))
        self._ultimo_ts_ms = ts_ms
        resultado = self._detetor.detect_for_video(imagem, ts_ms)

        deteccoes: list[Deteccao] = []
        for item in resultado.detections:
            confianca = max((c.score for c in item.categories), default=0.0)
            if confianca < self.confianca_minima:
                continue
            b = item.bounding_box
            caixa = recortar_caixa(
                b.origin_x, b.origin_y, b.origin_x + b.width, b.origin_y + b.height, fotograma.largura, fotograma.altura
            )
            if caixa is not None:
                deteccoes.append(Deteccao(caixa, float(confianca)))
        return deteccoes

    def fechar(self) -> None:
        """Liberta os recursos do MediaPipe."""
        self._detetor.close()


def desenhar_pessoas(imagem: np.ndarray, pessoas: list, mostrar_caixas: bool = True) -> None:
    """Desenha caixas e etiquetas ``human`` sem expor IDs ou confiança."""
    altura, largura = imagem.shape[:2]
    espessura = max(2, min(largura, altura) // 320)
    for pessoa in pessoas:
        x0, y0, x1, y1 = (int(round(v)) for v in pessoa.caixa)
        if mostrar_caixas:
            cv2.rectangle(imagem, (x0, y0), (x1, y1), COR_PESSOA, espessura, cv2.LINE_AA)
        texto_y = max(22, y0 - 8)
        cv2.putText(imagem, "human", (x0, texto_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COR_PESSOA, max(2, espessura), cv2.LINE_AA)
