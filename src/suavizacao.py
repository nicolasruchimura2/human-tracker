"""Filtros de suavização temporal de coordenadas (EMA e One Euro).

``FiltroEMA``
-------------
A Média Móvel Exponencial (EMA) clássica combina a nova medição ``z_t`` com o
valor suavizado anterior::

    s_t = α · z_t + (1 − α) · s_{t−1},      0 < α ≤ 1

* ``α`` perto de 1 → resposta rápida, mas com mais tremor;
* ``α`` perto de 0 → posição muito estável, mas com atraso.

Independência da taxa de fotogramas: o ``α`` é definido para uma taxa de
referência (30 fps). Se o intervalo real ``Δt`` for diferente, o ``α`` efetivo
é corrigido para que a constante de tempo se mantenha::

    α_ef = 1 − (1 − α) ^ (Δt / Δt_ref)

Com ``adaptativo=True``, ``α`` cresce com a distância entre a medição e o valor
suavizado::

    α = α_min + (α_max − α_min) · min(1, ‖z_t − s_{t−1}‖ / d_ref)

Assim, pequenos tremores são fortemente filtrados e deslocamentos rápidos são
seguidos quase de imediato.

``FiltroUmEuro``
----------------
Filtro *One Euro* (Casiez, Roussel & Vogel, CHI 2012) para suavizar múltiplos
pontos ao mesmo tempo (ex.: articulações da pose corporal) ajustando a
frequência de corte conforme a velocidade do sinal.
"""

from __future__ import annotations

import math
import time

import numpy as np


class FiltroEMA:
    """Filtro EMA bidimensional configurável para estabilizar ``(x, y)`` no ecrã."""

    def __init__(
        self,
        alpha: float = 0.25,
        adaptativo: bool = True,
        alpha_min: float = 0.08,
        alpha_max: float = 0.6,
        distancia_referencia: float = 250.0,
        fps_referencia: float = 30.0,
    ) -> None:
        """Cria o filtro.

        Args:
            alpha: fator de suavização fixo (usado quando ``adaptativo=False``).
            adaptativo: ativa o ``α`` dependente da distância (ver docstring do módulo).
            alpha_min: ``α`` usado em fixações (movimentos muito pequenos).
            alpha_max: ``α`` usado em sacadas (saltos ≥ ``distancia_referencia``).
            distancia_referencia: distância em píxeis a partir da qual se usa ``alpha_max``.
            fps_referencia: taxa de fotogramas para a qual os ``α`` foram afinados.
        """
        for nome, valor in (("alpha", alpha), ("alpha_min", alpha_min), ("alpha_max", alpha_max)):
            if not 0.0 < valor <= 1.0:
                raise ValueError(f"O parâmetro '{nome}' tem de estar em ]0, 1] (recebido: {valor}).")
        if alpha_min > alpha_max:
            raise ValueError("'alpha_min' não pode ser maior do que 'alpha_max'.")
        self.alpha = alpha
        self.adaptativo = adaptativo
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.distancia_referencia = max(1e-6, distancia_referencia)
        self._dt_ref = 1.0 / fps_referencia
        self._estado: np.ndarray | None = None
        self._ultimo_instante: float | None = None

    @property
    def valor(self) -> tuple[float, float] | None:
        """Último valor suavizado, ou ``None`` se ainda não houve medições."""
        if self._estado is None:
            return None
        return float(self._estado[0]), float(self._estado[1])

    def reiniciar(self) -> None:
        """Esquece o histórico (ex.: depois de o rosto sair do enquadramento)."""
        self._estado = None
        self._ultimo_instante = None

    def ajustar_suavizacao(self, fator: float) -> None:
        """Multiplica todos os ``α`` por ``fator`` (``< 1`` suaviza mais, ``> 1`` menos)."""
        self.alpha = float(np.clip(self.alpha * fator, 0.01, 1.0))
        self.alpha_min = float(np.clip(self.alpha_min * fator, 0.01, 1.0))
        self.alpha_max = float(np.clip(self.alpha_max * fator, self.alpha_min, 1.0))

    def _alpha_base(self, medicao: np.ndarray) -> float:
        if not self.adaptativo or self._estado is None:
            return self.alpha
        distancia = float(np.linalg.norm(medicao - self._estado))
        fracao = min(1.0, distancia / self.distancia_referencia)
        return self.alpha_min + (self.alpha_max - self.alpha_min) * fracao

    def atualizar(self, x: float, y: float, instante: float | None = None) -> tuple[float, float]:
        """Incorpora uma nova medição e devolve as coordenadas suavizadas.

        Args:
            x, y: coordenadas brutas previstas (píxeis do ecrã).
            instante: tempo da medição em segundos (``time.monotonic()`` por omissão).
        """
        agora = time.monotonic() if instante is None else instante
        medicao = np.array([x, y], dtype=np.float64)

        if self._estado is None or not np.all(np.isfinite(self._estado)):
            self._estado = medicao
            self._ultimo_instante = agora
            return float(x), float(y)

        alpha = self._alpha_base(medicao)
        if self._ultimo_instante is not None:
            dt = max(1e-4, agora - self._ultimo_instante)
            alpha = 1.0 - math.pow(1.0 - alpha, dt / self._dt_ref)

        self._estado = alpha * medicao + (1.0 - alpha) * self._estado
        self._ultimo_instante = agora
        return float(self._estado[0]), float(self._estado[1])


class FiltroUmEuro:
    """Filtro *One Euro* (Casiez, Roussel & Vogel, CHI 2012) para vários pontos ao mesmo tempo.

    É um passa-baixo cuja frequência de corte cresce com a velocidade do sinal::

        f_c = f_c,min + β · |ẋ|

    Parado, ``f_c`` é baixa e o tremor desaparece; em movimento rápido, ``f_c`` sobe
    e o atraso é mínimo. Cada passo usa ``α = 1 / (1 + τ/Δt)`` com ``τ = 1 / (2π f_c)``,
    pelo que o resultado não depende da taxa de fotogramas.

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
