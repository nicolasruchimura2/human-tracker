"""Tipos da pose corporal, suavização temporal e desenho — independentes do motor de pose.

Motores disponíveis (:data:`MOTORES_POSE`):

* ``mediapipe-*`` (:mod:`human_tracker.pose_mediapipe`): 33 pontos; encontra as pessoas
  sozinho, por isso corre em paralelo com o detetor e serve também para *encontrar*
  pessoas que o detetor falhe.
* ``rtmpose-*`` (:mod:`human_tracker.pose_rtmpose`): 17 pontos COCO, *top-down*: estima a
  pose dentro da caixa de cada pessoa seguida pelo rastreador. Mais preciso, e cada pose
  fica ligada ao número da pessoa.

Suavização
----------
As coordenadas de cada pessoa passam por um filtro *One Euro* próprio. Com o RTMPose
o filtro é escolhido pelo número da pessoa no rastreador (identidade exata); com o
MediaPipe, pela pose mais próxima do fotograma anterior (centro do tronco).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

import cv2
import numpy as np

from .esqueletos import MEDIAPIPE_33, Esqueleto
from .suavizacao import Caixa, FiltroUmEuro

if TYPE_CHECKING:
    from .fontes import Fotograma

MOTORES_POSE = ("mediapipe-lite", "mediapipe-full", "mediapipe-heavy", "rtmpose-s", "rtmpose-m")


@dataclass(frozen=True)
class PontoCorporal:
    """Coordenada normalizada (0–1) e visibilidade/confiança (0–1) de uma articulação."""

    x: float
    y: float
    visibilidade: float


@dataclass(frozen=True)
class PoseCorporal:
    """Articulações de uma pessoa, na ordem definida por ``esqueleto``.

    Attributes:
        pontos: uma entrada por articulação do esqueleto.
        esqueleto: topologia (MediaPipe 33 ou COCO 17).
        numero: número da pessoa no rastreador, quando o motor o conhece (RTMPose).
    """

    pontos: tuple[PontoCorporal, ...]
    esqueleto: Esqueleto = MEDIAPIPE_33
    numero: int | None = None


class MotorPose(Protocol):
    """Interface comum aos motores de pose."""

    nome: str
    esqueleto: Esqueleto
    requer_caixas: bool  # True: estima a pose nas caixas dadas (top-down)

    def estimar(self, fotograma: Fotograma, alvos: list[tuple[int, Caixa]] | None = None) -> list[PoseCorporal]:
        """Poses do fotograma. ``alvos`` = ``(número, caixa)`` das pessoas, se ``requer_caixas``."""
        ...

    def reiniciar_suavizacao(self) -> None: ...

    def fechar(self) -> None: ...


def centro_pose(pose: PoseCorporal, limiar_visibilidade: float = 0.3) -> tuple[float, float] | None:
    """Centro do tronco (ou, sem tronco visível, de todos os pontos visíveis), em coordenadas normalizadas."""
    for indices in (pose.esqueleto.indices_tronco, range(len(pose.pontos))):
        visiveis = [pose.pontos[i] for i in indices if pose.pontos[i].visibilidade >= limiar_visibilidade]
        if visiveis:
            return float(np.mean([p.x for p in visiveis])), float(np.mean([p.y for p in visiveis]))
    return None


def caixa_pose(pose: PoseCorporal, largura: int, altura: int, limiar_visibilidade: float = 0.5) -> Caixa | None:
    """Caixa ``(x0, y0, x1, y1)`` em píxeis que envolve as articulações visíveis, com margem.

    Devolve ``None`` com menos de 4 articulações visíveis (pose pouco fiável).
    """
    visiveis = [p for p in pose.pontos if p.visibilidade >= limiar_visibilidade]
    if len(visiveis) < 4:
        return None
    xs = np.clip([p.x * largura for p in visiveis], 0, largura - 1)
    ys = np.clip([p.y * altura for p in visiveis], 0, altura - 1)
    x0, x1, y0, y1 = float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())
    margem_x, margem_y = 0.12 * (x1 - x0) + 4, 0.08 * (y1 - y0) + 4
    # Os pontos da cabeça (olhos, orelhas) ficam abaixo do topo da cabeça: margem extra em cima.
    return (
        max(0.0, x0 - margem_x),
        max(0.0, y0 - 2.5 * margem_y),
        min(largura - 1.0, x1 + margem_x),
        min(altura - 1.0, y1 + margem_y),
    )


@dataclass
class _Pista:
    filtro: FiltroUmEuro
    visibilidade: np.ndarray | None = None
    centro: tuple[float, float] | None = None
    perdidos: int = 0
    numero: int | None = field(default=None)


class SuavizadorPoses:
    """Filtro *One Euro* por pessoa.

    Args:
        frequencia_corte_min, beta: parâmetros do :class:`FiltroUmEuro`.
        distancia_maxima: distância máxima (normalizada) para associar poses sem número.
        max_fotogramas_perdidos: fotogramas até esquecer uma pessoa que deixou de aparecer.
    """

    _ESCALA = 1000.0  # o filtro trabalha em milésimos da imagem (parâmetros independentes da resolução)

    def __init__(
        self,
        frequencia_corte_min: float = 1.0,
        beta: float = 0.03,
        distancia_maxima: float = 0.15,
        max_fotogramas_perdidos: int = 5,
    ) -> None:
        self.frequencia_corte_min = frequencia_corte_min
        self.beta = beta
        self.distancia_maxima = distancia_maxima
        self.max_fotogramas_perdidos = max_fotogramas_perdidos
        self._pistas: list[_Pista] = []

    def reiniciar(self) -> None:
        """Esquece todas as pessoas (ex.: ao espelhar a imagem)."""
        self._pistas.clear()

    def _nova_pista(self, numero: int | None = None) -> _Pista:
        return _Pista(FiltroUmEuro(self.frequencia_corte_min, self.beta), numero=numero)

    def _suavizar(self, pista: _Pista, pose: PoseCorporal, agora: float) -> PoseCorporal:
        coordenadas = np.array([(p.x, p.y) for p in pose.pontos]) * self._ESCALA
        suavizadas = pista.filtro.atualizar(coordenadas, agora) / self._ESCALA
        visibilidade = np.array([p.visibilidade for p in pose.pontos])
        if pista.visibilidade is not None and pista.visibilidade.shape == visibilidade.shape:
            visibilidade = 0.5 * visibilidade + 0.5 * pista.visibilidade
        pista.visibilidade = visibilidade
        pista.perdidos = 0
        suave = PoseCorporal(
            tuple(PontoCorporal(float(x), float(y), float(v)) for (x, y), v in zip(suavizadas, visibilidade)),
            pose.esqueleto,
            pose.numero,
        )
        pista.centro = centro_pose(pose) or centro_pose(suave) or pista.centro or (0.5, 0.5)
        return suave

    def atualizar(self, poses: list[PoseCorporal], instante: float | None = None) -> list[PoseCorporal]:
        """Devolve as poses suavizadas, pela mesma ordem.

        Poses com ``numero`` usam a pista desse número; as restantes são associadas pela
        proximidade do centro do tronco (atribuição gulosa do par mais próximo).
        """
        agora = time.monotonic() if instante is None else instante
        atribuicao: dict[int, _Pista] = {}
        usadas: set[int] = set()

        por_numero = {p.numero: p for p in self._pistas if p.numero is not None}
        sem_numero: list[int] = []
        for i, pose in enumerate(poses):
            if pose.numero is None:
                sem_numero.append(i)
            elif pose.numero in por_numero:
                atribuicao[i] = por_numero[pose.numero]
                usadas.add(id(atribuicao[i]))

        livres = [p for p in self._pistas if p.numero is None and p.centro is not None]
        centros = {i: centro_pose(poses[i]) for i in sem_numero}
        pares = sorted(
            (float(np.hypot(c[0] - pista.centro[0], c[1] - pista.centro[1])), i, j)  # type: ignore[index]
            for i, c in centros.items()
            if c is not None
            for j, pista in enumerate(livres)
        )
        for distancia, i, j in pares:
            if distancia > self.distancia_maxima:
                break
            if i not in atribuicao and id(livres[j]) not in usadas:
                atribuicao[i] = livres[j]
                usadas.add(id(livres[j]))

        for pista in self._pistas:
            if id(pista) not in usadas:
                pista.perdidos += 1
        novas: list[_Pista] = []
        resultado: list[PoseCorporal] = []
        for i, pose in enumerate(poses):
            pista = atribuicao.get(i)
            if pista is None:
                pista = self._nova_pista(pose.numero)
                novas.append(pista)
            resultado.append(self._suavizar(pista, pose, agora))
        self._pistas = [p for p in self._pistas if p.perdidos <= self.max_fotogramas_perdidos] + novas
        return resultado


def desenhar_poses(imagem: np.ndarray, poses: list[PoseCorporal], limiar_visibilidade: float = 0.4) -> None:
    """Desenha as articulações visíveis e as ligações entre elas."""
    from .detetor_pessoas import COR_PESSOA

    altura, largura = imagem.shape[:2]
    espessura = max(2, min(largura, altura) // 320)

    for pose in poses:
        pontos = pose.pontos
        if len(pontos) != pose.esqueleto.n_pontos:
            continue
        visiveis = [p.visibilidade >= limiar_visibilidade for p in pontos]
        coordenadas = [
            (int(np.clip(round(p.x * largura), 0, largura - 1)), int(np.clip(round(p.y * altura), 0, altura - 1)))
            for p in pontos
        ]
        for inicio, fim in pose.esqueleto.ligacoes:
            if visiveis[inicio] and visiveis[fim]:
                cv2.line(imagem, coordenadas[inicio], coordenadas[fim], COR_PESSOA, espessura, cv2.LINE_AA)
        for visivel, coordenada in zip(visiveis, coordenadas):
            if visivel:
                cv2.circle(imagem, coordenada, espessura + 1, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(imagem, coordenada, espessura, COR_PESSOA, -1, cv2.LINE_AA)
