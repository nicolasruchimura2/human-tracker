"""Suavização das coordenadas do olhar com uma Média Móvel Exponencial (EMA).

Matemática
----------
A EMA clássica combina a nova medição ``z_t`` com o valor suavizado anterior::

    s_t = α · z_t + (1 − α) · s_{t−1},      0 < α ≤ 1

* ``α`` perto de 1 → resposta rápida, mas com mais tremor;
* ``α`` perto de 0 → cursor muito estável, mas com atraso.

Independência da taxa de fotogramas
-----------------------------------
O ``α`` é definido para uma taxa de referência (30 fps). Se o intervalo real
``Δt`` for diferente, o ``α`` efetivo é corrigido para que a constante de tempo
se mantenha::

    α_ef = 1 − (1 − α) ^ (Δt / Δt_ref)

EMA adaptativa (opcional)
-------------------------
O olhar humano alterna entre fixações (o olho quase parado, onde queremos
muita suavização) e sacadas (saltos rápidos, onde queremos pouca latência).
Com ``adaptativo=True`` o ``α`` cresce com a distância entre a medição e o
valor suavizado::

    α = α_min + (α_max − α_min) · min(1, ‖z_t − s_{t−1}‖ / d_ref)

Assim, pequenos tremores (distância pequena) são fortemente filtrados e os
saltos grandes são seguidos quase de imediato.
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
