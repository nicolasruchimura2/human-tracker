"""Leitura da câmara numa thread própria, entregando sempre o fotograma mais recente.

Sem isto, enquanto os modelos processam um fotograma (~50 ms), o controlador da
câmara acumula fotogramas num *buffer*; o ciclo principal passa a ler imagens
cada vez mais antigas e as caixas/articulações ficam desfasadas da realidade.
Aqui a thread lê continuamente e guarda só o último fotograma; os antigos são
descartados (nada é gravado em disco).
"""

from __future__ import annotations

import threading

import numpy as np

from .utilitarios import Camara, ErroCamara


class CamaraAssincrona:
    """Envolve uma :class:`Camara` e lê-a em segundo plano."""

    def __init__(self, camara: Camara, tempo_limite: float = 3.0) -> None:
        self._camara = camara
        self._tempo_limite = tempo_limite
        self._condicao = threading.Condition()
        self._fotograma: np.ndarray | None = None
        self._capturados = 0  # fotogramas lidos da câmara
        self._entregues = 0  # fotogramas devolvidos por ler()
        self._ultimo_entregue = 0  # valor de _capturados na última entrega
        self._erro: BaseException | None = None
        self._parar = threading.Event()
        self._thread = threading.Thread(target=self._ciclo, name="leitor-camara", daemon=True)
        self._thread.start()

    def _ciclo(self) -> None:
        while not self._parar.is_set():
            try:
                fotograma = self._camara.ler()
            except BaseException as erro:  # noqa: BLE001 - entregue ao ciclo principal em ler()
                with self._condicao:
                    self._erro = erro
                    self._condicao.notify_all()
                return
            with self._condicao:
                self._fotograma = fotograma
                self._capturados += 1
                self._condicao.notify_all()

    @property
    def fotogramas_descartados(self) -> int:
        """Fotogramas capturados que nunca chegaram a ser processados (por estarem desatualizados)."""
        with self._condicao:
            return max(0, self._capturados - self._entregues)

    def ler(self) -> np.ndarray:
        """Espera por um fotograma **novo** (nunca devolve o mesmo duas vezes) e devolve-o."""
        with self._condicao:
            novo = self._condicao.wait_for(
                lambda: self._erro is not None or self._capturados > self._ultimo_entregue,
                timeout=self._tempo_limite,
            )
            if self._erro is not None:
                raise self._erro
            if not novo or self._fotograma is None:
                raise ErroCamara("A câmara deixou de enviar imagens.")
            self._entregues += 1
            self._ultimo_entregue = self._capturados
            return self._fotograma

    def fechar(self) -> None:
        """Para a thread e liberta a câmara."""
        self._parar.set()
        self._thread.join(timeout=2.0)
        self._camara.libertar()

    def __enter__(self) -> "CamaraAssincrona":
        return self

    def __exit__(self, *_: object) -> None:
        self.fechar()
