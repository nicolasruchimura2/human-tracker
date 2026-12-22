"""Fontes de imagem (webcam ou ficheiro de vídeo) e o fotograma partilhado pelo pipeline.

* **Webcam**: lida numa thread própria (:class:`CamaraAssincrona`); processa-se sempre
  o fotograma mais recente e o instante é o relógio monotónico do sistema.
* **Ficheiro de vídeo**: todos os fotogramas são processados por ordem e o instante é
  ``índice / fps`` do vídeo. Os resultados são, por isso, reproduzíveis — é o que
  permite avaliar e comparar configurações (``python -m human_tracker.avaliacao``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .camara import Camara, ErroCamara
from .camara_assincrona import CamaraAssincrona


class FimDoVideo(Exception):
    """O ficheiro de vídeo chegou ao fim."""


@dataclass
class Fotograma:
    """Um fotograma BGR com o seu instante (s); a versão RGB é calculada uma única vez."""

    bgr: np.ndarray
    instante: float
    indice: int = 0

    @cached_property
    def rgb(self) -> np.ndarray:
        # Partilhada pelos modelos que precisam de RGB (MediaPipe, RTMPose).
        return cv2.cvtColor(self.bgr, cv2.COLOR_BGR2RGB)

    @property
    def largura(self) -> int:
        return int(self.bgr.shape[1])

    @property
    def altura(self) -> int:
        return int(self.bgr.shape[0])


class Fonte(Protocol):
    """Origem de fotogramas."""

    descricao: str
    e_camara: bool

    def ler(self) -> tuple[np.ndarray, float]:
        """Devolve ``(imagem BGR, instante em segundos)``."""
        ...

    def fechar(self) -> None: ...


class FonteWebcam:
    """Webcam lida em segundo plano (entrega sempre o fotograma mais recente)."""

    e_camara = True

    def __init__(self, indice: int | None = None) -> None:
        self._camara = CamaraAssincrona(Camara(indice))
        self.descricao = "webcam" if indice is None else f"webcam {indice}"

    def ler(self) -> tuple[np.ndarray, float]:
        imagem = self._camara.ler()
        return imagem, time.monotonic()

    @property
    def fotogramas_descartados(self) -> int:
        return self._camara.fotogramas_descartados

    def fechar(self) -> None:
        self._camara.fechar()


class FonteFicheiro:
    """Ficheiro de vídeo lido fotograma a fotograma, com tempo do próprio vídeo."""

    e_camara = False

    def __init__(self, caminho: str | Path, max_fotogramas: int | None = None) -> None:
        self.caminho = Path(caminho)
        if not self.caminho.is_file():
            raise ErroCamara(f"O ficheiro de vídeo não existe: {self.caminho}")
        self._captura = cv2.VideoCapture(str(self.caminho))
        if not self._captura.isOpened():
            raise ErroCamara(f"Não foi possível abrir o vídeo {self.caminho} (formato não suportado?).")
        fps = float(self._captura.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = fps if 1.0 <= fps <= 240.0 else 30.0
        self.max_fotogramas = max_fotogramas
        self._indice = 0
        self.descricao = self.caminho.name

    def ler(self) -> tuple[np.ndarray, float]:
        if self.max_fotogramas is not None and self._indice >= self.max_fotogramas:
            raise FimDoVideo
        ok, imagem = self._captura.read()
        if not ok or imagem is None or imagem.size == 0:
            raise FimDoVideo
        instante = self._indice / self.fps
        self._indice += 1
        return imagem, instante

    def fechar(self) -> None:
        self._captura.release()


def ler_imagem(caminho: str | Path) -> np.ndarray:
    """Lê uma imagem BGR, mesmo com caracteres não ASCII no caminho.

    ``cv2.imread`` falha no Windows com caminhos como ``Área de Trabalho``; ler os bytes
    com o NumPy e descodificar com ``cv2.imdecode`` evita o problema.
    """
    dados = np.fromfile(str(caminho), dtype=np.uint8)
    imagem = cv2.imdecode(dados, cv2.IMREAD_COLOR) if dados.size else None
    if imagem is None:
        raise ValueError(f"Não foi possível ler a imagem {caminho}.")
    return imagem


def abrir_fonte(fonte: str | int | None, max_fotogramas: int | None = None) -> FonteWebcam | FonteFicheiro:
    """Abre ``fonte``: ``None`` (webcam automática), um índice de câmara ou um caminho de vídeo."""
    if fonte is None:
        return FonteWebcam()
    if isinstance(fonte, int) or str(fonte).isdigit():
        return FonteWebcam(int(fonte))
    return FonteFicheiro(fonte, max_fotogramas=max_fotogramas)
