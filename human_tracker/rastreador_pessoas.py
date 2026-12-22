"""Rastreamento de várias pessoas: Kalman + associação ótima em duas fases (estilo ByteTrack).

Fluxo por fotograma
-------------------
1. **Previsão** — cada pessoa conhecida tem um :class:`FiltroKalmanCaixa`; a caixa é
   prevista para o instante atual (posição, tamanho e velocidade).
2. **1.ª associação** — deteções de confiança **alta** contra todas as pessoas. A
   atribuição é **ótima** (algoritmo húngaro, ``scipy.optimize.linear_sum_assignment``)
   em vez de gulosa: quando duas pessoas se cruzam, a escolha que maximiza a semelhança
   total não troca identidades só porque um par isolado parecia melhor.
3. **2.ª associação** — deteções de confiança **baixa** (pessoa parcialmente tapada,
   desfocada pelo movimento) só podem *continuar* pessoas já confirmadas que ficaram
   sem par, nunca criar pessoas novas. Isto recupera pessoas que o detetor quase perdeu
   sem aumentar os falsos positivos (Zhang et al., *ByteTrack*, ECCV 2022).
4. **Gestão** — deteções altas sem par criam pessoas *tentativas*; uma pessoa só é
   mostrada após 2 deteções seguidas. Uma pessoa perdida continua visível 3 fotogramas
   na posição prevista (sem piscar) e é lembrada ~0,5 s para manter a associação.

A semelhança é o IoU entre a caixa prevista e a deteção; para pessoas pequenas e
rápidas (IoU baixo entre fotogramas) usa-se como reserva a distância entre centros
relativa ao tamanho, com pontuação sempre inferior a qualquer associação por IoU.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .detetor_pessoas import Deteccao, calcular_iou
from .suavizacao import Caixa, FiltroKalmanCaixa


@dataclass
class Pessoa:
    """Uma pessoa acompanhada ao longo dos fotogramas."""

    numero: int
    caixa: Caixa
    confianca: float
    deteccoes_seguidas: int = 1
    fotogramas_perdidos: int = 0
    filtro: FiltroKalmanCaixa | None = field(default=None, repr=False, compare=False)

    @property
    def velocidade(self) -> tuple[float, float]:
        """Deslocação estimada do centro por fotograma (px)."""
        return self.filtro.velocidade if self.filtro is not None else (0.0, 0.0)


class RastreadorPessoas:
    """Associa deteções entre fotogramas e atribui um número estável a cada pessoa.

    Args:
        iou_minimo: IoU mínimo para associar uma deteção alta pela sobreposição.
        max_fotogramas_perdidos: durante quantos fotogramas uma pessoa perdida é lembrada.
        deteccoes_para_mostrar: deteções seguidas necessárias para confirmar uma pessoa.
        max_fotogramas_visivel_perdida: durante quantos fotogramas uma pessoa perdida continua visível.
        distancia_centros_relativa: limite da associação por distância (fração da diagonal da caixa).
        confianca_alta: deteções a partir deste valor podem criar pessoas.
        iou_minimo_baixa: IoU mínimo para associar uma deteção de confiança baixa.
    """

    def __init__(
        self,
        iou_minimo: float = 0.25,
        max_fotogramas_perdidos: int = 15,
        deteccoes_para_mostrar: int = 2,
        max_fotogramas_visivel_perdida: int = 3,
        distancia_centros_relativa: float = 0.5,
        confianca_alta: float = 0.45,
        iou_minimo_baixa: float = 0.4,
    ) -> None:
        self.iou_minimo = iou_minimo
        self.max_fotogramas_perdidos = max_fotogramas_perdidos
        self.deteccoes_para_mostrar = deteccoes_para_mostrar
        self.max_fotogramas_visivel_perdida = max_fotogramas_visivel_perdida
        self.distancia_centros_relativa = distancia_centros_relativa
        self.confianca_alta = confianca_alta
        self.iou_minimo_baixa = iou_minimo_baixa
        self.pistas_criadas = 0  # pessoas criadas, incluindo tentativas descartadas
        self.identidades_confirmadas = 0  # pessoas que chegaram a ser mostradas
        self._pessoas: list[Pessoa] = []
        self._previsto = False

    # ------------------------------------------------------------------ semelhança
    def _semelhanca(self, pessoa: Pessoa, deteccao: Deteccao) -> float:
        """Pontuação da associação (0 = incompatível). IoU tem prioridade sobre a distância."""
        prevista, caixa = pessoa.caixa, deteccao.caixa
        iou = calcular_iou(prevista, caixa)
        if iou >= self.iou_minimo:
            return 1.0 + iou
        cx_p, cy_p = (prevista[0] + prevista[2]) / 2, (prevista[1] + prevista[3]) / 2
        cx_d, cy_d = (caixa[0] + caixa[2]) / 2, (caixa[1] + caixa[3]) / 2
        diagonal = float(np.hypot(prevista[2] - prevista[0], prevista[3] - prevista[1]))
        distancia = float(np.hypot(cx_p - cx_d, cy_p - cy_d))
        limite = self.distancia_centros_relativa * diagonal
        area_p = (prevista[2] - prevista[0]) * (prevista[3] - prevista[1])
        area_d = (caixa[2] - caixa[0]) * (caixa[3] - caixa[1])
        tamanho_parecido = 0.4 <= area_d / max(1e-9, area_p) <= 2.5
        if distancia < limite and tamanho_parecido:
            return 1.0 - distancia / limite  # sempre < 1: abaixo de qualquer associação por IoU
        return 0.0

    def _semelhanca_baixa(self, pessoa: Pessoa, deteccao: Deteccao) -> float:
        iou = calcular_iou(pessoa.caixa, deteccao.caixa)
        return iou if iou >= self.iou_minimo_baixa else 0.0

    @staticmethod
    def _associar(
        pessoas: list[Pessoa], deteccoes: list[Deteccao], semelhanca: Callable[[Pessoa, Deteccao], float]
    ) -> list[tuple[int, int]]:
        """Atribuição ótima (húngaro) que maximiza a semelhança total; ignora pares incompatíveis."""
        if not pessoas or not deteccoes:
            return []
        matriz = np.array([[semelhanca(p, d) for d in deteccoes] for p in pessoas])
        custo = np.where(matriz > 0, -matriz, 1e6)
        linhas, colunas = linear_sum_assignment(custo)
        return [(int(i), int(j)) for i, j in zip(linhas, colunas) if matriz[i, j] > 0]

    # ------------------------------------------------------------------ ciclo
    def reiniciar(self) -> None:
        """Esquece todas as pessoas."""
        self._pessoas.clear()
        self._previsto = False

    def _numero_livre(self) -> int:
        usados = {p.numero for p in self._pessoas}
        numero = 1
        while numero in usados:
            numero += 1
        return numero

    def _confirmada(self, pessoa: Pessoa) -> bool:
        return pessoa.deteccoes_seguidas >= self.deteccoes_para_mostrar

    def prever(self) -> list[tuple[int, Caixa]]:
        """Avança o Kalman de todas as pessoas para o fotograma atual.

        Devolve ``(número, caixa prevista)`` das pessoas que serão mostradas, o que permite
        estimar a pose **em paralelo** com a deteção. Se não for chamado, :meth:`atualizar`
        faz a previsão sozinho.
        """
        if not self._previsto:
            for pessoa in self._pessoas:
                assert pessoa.filtro is not None
                pessoa.caixa = pessoa.filtro.prever(congelar_tamanho=pessoa.fotogramas_perdidos > 0)
            self._previsto = True
        return [
            (p.numero, p.caixa)
            for p in self._pessoas
            if self._confirmada(p) and p.fotogramas_perdidos <= self.max_fotogramas_visivel_perdida
        ]

    def atualizar(self, deteccoes: list[Deteccao]) -> list[Pessoa]:
        """Integra as deteções do fotograma atual e devolve as pessoas a mostrar."""
        self.prever()
        self._previsto = False

        altas = [d for d in deteccoes if d.confianca >= self.confianca_alta]
        baixas = [d for d in deteccoes if d.confianca < self.confianca_alta]

        pares = self._associar(self._pessoas, altas, self._semelhanca)
        usadas = {i for i, _ in pares}
        altas_usadas = {j for _, j in pares}

        restantes = [i for i, p in enumerate(self._pessoas) if i not in usadas and self._confirmada(p)]
        pares_baixos = self._associar([self._pessoas[i] for i in restantes], baixas, self._semelhanca_baixa)

        associacoes = [(i, altas[j]) for i, j in pares] + [(restantes[k], baixas[j]) for k, j in pares_baixos]
        for i, deteccao in associacoes:
            pessoa = self._pessoas[i]
            assert pessoa.filtro is not None
            pessoa.caixa = pessoa.filtro.atualizar(deteccao.caixa)
            pessoa.confianca = deteccao.confianca
            pessoa.deteccoes_seguidas += 1
            pessoa.fotogramas_perdidos = 0
            if pessoa.deteccoes_seguidas == self.deteccoes_para_mostrar:
                self.identidades_confirmadas += 1
            usadas.add(i)

        sobreviventes: list[Pessoa] = []
        for i, pessoa in enumerate(self._pessoas):
            if i not in usadas:
                if not self._confirmada(pessoa):
                    continue  # tentativa que não se repetiu: provável falso positivo
                pessoa.fotogramas_perdidos += 1
            if pessoa.fotogramas_perdidos <= self.max_fotogramas_perdidos:
                sobreviventes.append(pessoa)
        self._pessoas = sobreviventes

        for j, deteccao in enumerate(altas):
            if j not in altas_usadas:
                self._pessoas.append(
                    Pessoa(self._numero_livre(), deteccao.caixa, deteccao.confianca, filtro=FiltroKalmanCaixa(deteccao.caixa))
                )
                self.pistas_criadas += 1
                if self.deteccoes_para_mostrar <= 1:
                    self.identidades_confirmadas += 1

        visiveis = [
            p for p in self._pessoas if self._confirmada(p) and p.fotogramas_perdidos <= self.max_fotogramas_visivel_perdida
        ]
        return sorted(visiveis, key=lambda p: p.numero)
