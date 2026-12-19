"""Motor do olhar: câmara → rastreador → modelo de calibração → filtro EMA.

Concentra num só sítio o ciclo comum aos modos de rastreio, mapa de calor e
controlo de rato, incluindo o tratamento de piscadelas e de perda do rosto.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .calibracao import ModeloOlhar
from .rastreador_ocular import DetetorPiscadela, RastreadorOcular, ResultadoRastreio
from .suavizacao import FiltroEMA
from .utilitarios import Camara


@dataclass(frozen=True)
class LeituraOlhar:
    """Resultado de um ciclo do motor."""

    fotograma: np.ndarray
    resultado: ResultadoRastreio | None
    ponto: tuple[float, float] | None  # posição suavizada no ecrã (última válida se a atual falhar)
    ponto_bruto: tuple[float, float] | None  # previsão sem suavização deste fotograma
    olhos_fechados: bool
    piscadela_intencional: bool
    instante: float
    motivo: str  # explicação quando não há rosto utilizável

    @property
    def valido(self) -> bool:
        """``True`` se este fotograma produziu uma previsão nova e fiável."""
        return self.ponto_bruto is not None


class MotorOlhar:
    """Produz, fotograma a fotograma, a posição suavizada do olhar no ecrã."""

    def __init__(
        self,
        rastreador: RastreadorOcular,
        camara: Camara,
        modelo: ModeloOlhar,
        filtro: FiltroEMA | None = None,
        tempo_reinicio_filtro: float = 0.6,
    ) -> None:
        self.rastreador = rastreador
        self.camara = camara
        self.modelo = modelo
        self.filtro = filtro or FiltroEMA()
        self.detetor_piscadela = DetetorPiscadela(limiar_ear=modelo.limiar_ear)
        self._tempo_reinicio_filtro = tempo_reinicio_filtro
        self._ultimo_valido: float | None = None

    def ler(self) -> LeituraOlhar:
        """Lê um fotograma e devolve a leitura do olhar."""
        fotograma = self.camara.ler()
        resultado = self.rastreador.processar(fotograma)
        agora = time.monotonic()

        ear_minimo = resultado.ear_minimo if resultado is not None else None
        ear_maximo = resultado.ear_maximo if resultado is not None else None
        piscadela = self.detetor_piscadela.atualizar(ear_maximo, agora)
        olhos_fechados = ear_minimo is not None and ear_minimo < self.modelo.limiar_ear

        ponto_bruto: tuple[float, float] | None = None
        if resultado is not None and not olhos_fechados:
            # Após uma ausência longa (rosto perdido), recomeça o filtro para não
            # arrastar o cursor desde uma posição antiga.
            if self._ultimo_valido is not None and agora - self._ultimo_valido > self._tempo_reinicio_filtro:
                self.filtro.reiniciar()
            ponto_bruto = self.modelo.prever(resultado.vetor_caracteristicas())
            self.filtro.atualizar(*ponto_bruto, instante=agora)
            self._ultimo_valido = agora

        return LeituraOlhar(
            fotograma=fotograma,
            resultado=resultado,
            ponto=self.filtro.valor,
            ponto_bruto=ponto_bruto,
            olhos_fechados=olhos_fechados,
            piscadela_intencional=piscadela,
            instante=agora,
            motivo=self.rastreador.ultimo_motivo,
        )
