"""Abertura robusta da webcam com mensagens de erro claras."""

from __future__ import annotations

import logging
import platform
import time

import cv2
import numpy as np

registo = logging.getLogger(__name__)

E_WINDOWS = platform.system() == "Windows"


class ErroCamara(RuntimeError):
    """A câmara não pode ser aberta ou deixou de responder."""


class Camara:
    """Envolve ``cv2.VideoCapture`` com abertura robusta e mensagens amigáveis.

    Se ``indice`` for ``None``, experimenta as câmaras 0 a 3. No Windows tenta
    primeiro o *backend* DirectShow (arranque mais rápido) e depois o Media Foundation.
    """

    def __init__(
        self,
        indice: int | None = None,
        largura: int = 1280,
        altura: int = 720,
        max_falhas_seguidas: int = 30,
    ) -> None:
        self._captura = self._abrir(indice, largura, altura)
        self._max_falhas = max_falhas_seguidas
        self._falhas = 0

    @staticmethod
    def _abrir(indice: int | None, largura: int, altura: int) -> cv2.VideoCapture:
        indices = [indice] if indice is not None else [0, 1, 2, 3]
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if E_WINDOWS else [cv2.CAP_ANY]

        for i in indices:
            for backend in backends:
                captura = cv2.VideoCapture(i, backend)
                if not captura.isOpened():
                    captura.release()
                    continue
                captura.set(cv2.CAP_PROP_FRAME_WIDTH, largura)
                captura.set(cv2.CAP_PROP_FRAME_HEIGHT, altura)
                captura.set(cv2.CAP_PROP_FPS, 30)
                # Algumas câmaras devolvem fotogramas vazios nos primeiros instantes.
                for _ in range(15):
                    ok, fotograma = captura.read()
                    if ok and fotograma is not None and fotograma.size > 0:
                        alt, larg = fotograma.shape[:2]
                        registo.info("Câmara %d aberta (%dx%d).", i, larg, alt)
                        return captura
                    time.sleep(0.05)
                captura.release()

        if indice is not None:
            raise ErroCamara(
                f"Não foi possível abrir a câmara n.º {indice}. Experimente outro índice "
                "(ex.: --fonte 0) ou verifique se a câmara está ligada."
            )
        raise ErroCamara(
            "Nenhuma câmara encontrada. Verifique se a webcam está ligada, se não está a ser "
            "usada por outra aplicação (Teams, Zoom, navegador) e, no Windows, se o acesso está "
            "autorizado em Definições > Privacidade e segurança > Câmara."
        )

    def ler(self) -> np.ndarray:
        """Lê um fotograma BGR. Levanta ``ErroCamara`` se a câmara deixar de responder."""
        while True:
            ok, fotograma = self._captura.read()
            if ok and fotograma is not None and fotograma.size > 0:
                self._falhas = 0
                return fotograma
            self._falhas += 1
            if self._falhas >= self._max_falhas:
                raise ErroCamara(
                    "A câmara deixou de enviar imagens. Verifique se foi desligada ou se outra "
                    "aplicação passou a usá-la."
                )
            time.sleep(0.01)

    def libertar(self) -> None:
        """Liberta o dispositivo de captura."""
        if self._captura is not None:
            self._captura.release()

    def __enter__(self) -> Camara:
        return self

    def __exit__(self, *_: object) -> None:
        self.libertar()
