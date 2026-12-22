"""Filtros temporais: One Euro (articulações) e Kalman (caixas das pessoas).

``FiltroUmEuro``
----------------
Filtro *One Euro* (Casiez, Roussel & Vogel, CHI 2012): passa-baixo cuja frequência
de corte cresce com a velocidade do sinal. Parado, o tremor desaparece; em movimento
rápido, o atraso é mínimo. Usado nas coordenadas das articulações.

``FiltroKalmanCaixa``
---------------------
Filtro de Kalman de velocidade constante para caixas, na formulação usada pelos
rastreadores SORT / ByteTrack / BoT-SORT. Estado de 8 dimensões::

    x = [cx, cy, w, h, vx, vy, vw, vh]

O ruído de processo e de medição é proporcional ao tamanho da caixa (``w`` para as
componentes horizontais, ``h`` para as verticais), por isso os mesmos parâmetros
servem para uma pessoa a 1 m ou a 20 m da câmara. Em relação a uma média exponencial
simples, o Kalman (1) prevê onde a pessoa estará no fotograma seguinte, o que melhora a
associação e o recorte para a pose, e (2) pondera automaticamente a medição contra a
previsão conforme a incerteza de cada uma.
"""

from __future__ import annotations

import math
import time

import numpy as np

Caixa = tuple[float, float, float, float]  # (x0, y0, x1, y1) em píxeis


class FiltroUmEuro:
    """Filtro *One Euro* para vários pontos ao mesmo tempo.

    É um passa-baixo cuja frequência de corte cresce com a velocidade do sinal::

        f_c = f_c,min + β · |ẋ|

    Cada passo usa ``α = 1 / (1 + τ/Δt)`` com ``τ = 1 / (2π f_c)``, pelo que o
    resultado não depende da taxa de fotogramas.

    Args:
        frequencia_corte_min: ``f_c,min`` em Hz (menor → mais estável quando parado).
        beta: ganho de velocidade (maior → menos atraso em movimentos rápidos).
        frequencia_corte_derivada: corte usado para suavizar a própria velocidade.
    """

    def __init__(self, frequencia_corte_min: float = 1.2, beta: float = 0.02, frequencia_corte_derivada: float = 1.0) -> None:
        self.frequencia_corte_min = frequencia_corte_min
        self.beta = beta
        self.frequencia_corte_derivada = frequencia_corte_derivada
        self._valor: np.ndarray | None = None
        self._derivada: np.ndarray | None = None
        self._instante: float | None = None

    @staticmethod
    def _alfa(frequencia_corte: np.ndarray | float, dt: float) -> np.ndarray | float:
        tau = 1.0 / (2.0 * math.pi * frequencia_corte)
        return 1.0 / (1.0 + tau / dt)

    def reiniciar(self) -> None:
        """Esquece o histórico; a próxima medição é aceite tal como vem."""
        self._valor = self._derivada = self._instante = None

    def atualizar(self, valores: np.ndarray, instante: float | None = None) -> np.ndarray:
        """Filtra ``valores`` (qualquer forma, ex.: ``(N, 2)``) e devolve o resultado suavizado."""
        agora = time.monotonic() if instante is None else instante
        valores = np.asarray(valores, dtype=np.float64)
        if self._valor is None or self._instante is None or self._valor.shape != valores.shape:
            self._valor, self._derivada, self._instante = valores.copy(), np.zeros_like(valores), agora
            return self._valor.copy()
        dt = max(1e-3, agora - self._instante)
        self._instante = agora

        derivada = (valores - self._valor) / dt
        a_d = self._alfa(self.frequencia_corte_derivada, dt)
        self._derivada = a_d * derivada + (1.0 - a_d) * self._derivada
        frequencia_corte = self.frequencia_corte_min + self.beta * np.abs(self._derivada)
        a = self._alfa(frequencia_corte, dt)
        self._valor = a * valores + (1.0 - a) * self._valor
        return self._valor.copy()


_TRANSICAO = np.eye(8)
_TRANSICAO[:4, 4:] = np.eye(4)  # posição += velocidade (1 fotograma)
_OBSERVACAO = np.eye(4, 8)


def _caixa_para_medicao(caixa: Caixa) -> np.ndarray:
    x0, y0, x1, y1 = caixa
    return np.array([(x0 + x1) / 2, (y0 + y1) / 2, max(1.0, x1 - x0), max(1.0, y1 - y0)], dtype=np.float64)


class FiltroKalmanCaixa:
    """Kalman de velocidade constante para uma caixa ``(x0, y0, x1, y1)``.

    Os desvios-padrão são frações do tamanho da caixa. O BoT-SORT usa 1/20 para o ruído
    de processo da posição e 1/160 para o da velocidade, valores pensados só para a
    associação. Aqui a caixa filtrada também é **mostrada**, por isso o ruído de processo
    foi afinado por simulação (caixa com ruído de medição σ = 4 px, parada e a arrancar/
    parar): com 1/80 para posição e velocidade, o erro da caixa desce 36 % parada e 28 %
    em movimento, contra 30 % e 22 % com os valores do BoT-SORT (``docs/DECISOES.md``).

    Args:
        caixa: primeira medição.
        ruido_medicao: desvio-padrão da medição (posição e tamanho).
        ruido_posicao: desvio-padrão do ruído de processo da posição/tamanho por fotograma.
        ruido_velocidade: desvio-padrão do ruído de processo da velocidade por fotograma.
    """

    def __init__(
        self,
        caixa: Caixa,
        ruido_medicao: float = 1 / 20,
        ruido_posicao: float = 1 / 80,
        ruido_velocidade: float = 1 / 80,
    ) -> None:
        self.ruido_medicao = ruido_medicao
        self.ruido_posicao = ruido_posicao
        self.ruido_velocidade = ruido_velocidade
        medicao = _caixa_para_medicao(caixa)
        self.media = np.concatenate([medicao, np.zeros(4)])
        self.covariancia = np.diag(
            np.concatenate([self._desvio_tamanho(2 * ruido_medicao), self._desvio_tamanho(10 * ruido_velocidade)]) ** 2
        )

    def _desvio_tamanho(self, peso: float) -> np.ndarray:
        w, h = self.media[2], self.media[3]
        return np.array([peso * w, peso * h, peso * w, peso * h])

    def prever(self, congelar_tamanho: bool = False) -> Caixa:
        """Avança um fotograma. ``congelar_tamanho`` anula a variação de tamanho (pessoa perdida)."""
        if congelar_tamanho:
            self.media[6:8] = 0.0
        ruido = np.diag(np.concatenate([self._desvio_tamanho(self.ruido_posicao), self._desvio_tamanho(self.ruido_velocidade)]) ** 2)
        self.media = _TRANSICAO @ self.media
        self.covariancia = _TRANSICAO @ self.covariancia @ _TRANSICAO.T + ruido
        self.media[2:4] = np.maximum(self.media[2:4], 1.0)
        return self.caixa

    def atualizar(self, caixa: Caixa) -> Caixa:
        """Incorpora a medição ``caixa`` e devolve a caixa filtrada."""
        medicao = _caixa_para_medicao(caixa)
        ruido_medicao = np.diag(self._desvio_tamanho(self.ruido_medicao) ** 2)
        projetada = _OBSERVACAO @ self.media
        s = _OBSERVACAO @ self.covariancia @ _OBSERVACAO.T + ruido_medicao
        ganho = np.linalg.solve(s, _OBSERVACAO @ self.covariancia).T  # P Hᵀ S⁻¹ (S simétrica)
        self.media = self.media + ganho @ (medicao - projetada)
        self.covariancia = (np.eye(8) - ganho @ _OBSERVACAO) @ self.covariancia
        self.media[2:4] = np.maximum(self.media[2:4], 1.0)
        return self.caixa

    @property
    def caixa(self) -> Caixa:
        cx, cy, w, h = self.media[:4]
        return (float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2))

    @property
    def velocidade(self) -> tuple[float, float]:
        """Deslocação estimada do centro, em píxeis por fotograma."""
        return float(self.media[4]), float(self.media[5])
