"""Estimativa e desenho das articulações visíveis do corpo com MediaPipe Pose.

Precisão
--------
* Três modelos à escolha (``lite``, ``full``, ``heavy``): os maiores tremem menos e
  localizam melhor as articulações, à custa de tempo de processamento.
* As coordenadas de cada pessoa passam por um filtro *One Euro*: cada pose é
  associada à pose mais próxima do fotograma anterior (pelo centro do tronco) e
  tem o seu próprio filtro. Parada, o tremor desaparece; em movimento rápido, o
  atraso é mínimo. A visibilidade é suavizada para os membros não piscarem.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from .modelos import garantir_modelo
from .suavizacao import FiltroUmEuro

URL_MODELO_POSE = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
CAMINHO_MODELO_POSE = Path(__file__).resolve().parent.parent / "modelos" / "pose_landmarker_lite.task"

# nome do modelo → descrição (os ficheiros seguem o mesmo padrão de URL).
MODELOS_POSE: dict[str, str] = {
    "lite": "PoseLandmarker Lite (~5,8 MB)",
    "full": "PoseLandmarker Full (~9,4 MB)",
    "heavy": "PoseLandmarker Heavy (~31 MB)",
}


def _modelo_pose(nome: str) -> tuple[str, Path, str]:
    """Devolve ``(url, caminho, descrição)`` do modelo de pose ``nome``."""
    if nome not in MODELOS_POSE:
        raise ValueError(f"Modelo de pose desconhecido: {nome!r} (opções: {', '.join(MODELOS_POSE)})")
    ficheiro = f"pose_landmarker_{nome}"
    url = f"https://storage.googleapis.com/mediapipe-models/pose_landmarker/{ficheiro}/float16/1/{ficheiro}.task"
    return url, CAMINHO_MODELO_POSE.with_name(f"{ficheiro}.task"), MODELOS_POSE[nome]


# Ombros e ancas: o centro do tronco é a referência mais estável para associar poses.
_INDICES_TRONCO = (11, 12, 23, 24)

LIGACOES_CORPORAIS = tuple(
    (ligacao.start, ligacao.end) for ligacao in vision.PoseLandmarksConnections.POSE_LANDMARKS
)


@dataclass(frozen=True)
class PontoCorporal:
    """Coordenada normalizada e visibilidade de uma articulação."""

    x: float
    y: float
    visibilidade: float


@dataclass(frozen=True)
class PoseCorporal:
    """Landmarks de uma pessoa, na ordem estável de 33 pontos do MediaPipe Pose."""

    pontos: tuple[PontoCorporal, ...]


def centro_pose(pose: PoseCorporal, limiar_visibilidade: float = 0.3) -> tuple[float, float] | None:
    """Centro do tronco (ou, sem tronco visível, de todos os pontos visíveis), em coordenadas normalizadas."""
    for indices in (_INDICES_TRONCO, range(len(pose.pontos))):
        visiveis = [pose.pontos[i] for i in indices if pose.pontos[i].visibilidade >= limiar_visibilidade]
        if visiveis:
            return float(np.mean([p.x for p in visiveis])), float(np.mean([p.y for p in visiveis]))
    return None


def caixa_pose(
    pose: PoseCorporal, largura: int, altura: int, limiar_visibilidade: float = 0.5
) -> tuple[float, float, float, float] | None:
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


class SuavizadorPoses:
    """Filtro *One Euro* por pessoa, com associação entre fotogramas pelo centro do tronco."""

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
        self._pistas: list[dict] = []  # {"centro", "filtro", "visibilidade", "perdidos"}

    def reiniciar(self) -> None:
        """Esquece todas as pessoas (ex.: ao espelhar a imagem)."""
        self._pistas.clear()

    def atualizar(self, poses: list[PoseCorporal], instante: float | None = None) -> list[PoseCorporal]:
        """Devolve as poses suavizadas, pela mesma ordem."""
        agora = time.monotonic() if instante is None else instante
        centros = [centro_pose(p) for p in poses]
        pares = sorted(
            (float(np.hypot(c[0] - pista["centro"][0], c[1] - pista["centro"][1])), i, j)
            for i, c in enumerate(centros)
            if c is not None
            for j, pista in enumerate(self._pistas)
        )
        atribuicao: dict[int, int] = {}
        pistas_usadas: set[int] = set()
        for distancia, i, j in pares:
            if distancia > self.distancia_maxima:
                break
            if i not in atribuicao and j not in pistas_usadas:
                atribuicao[i] = j
                pistas_usadas.add(j)

        for j, pista in enumerate(self._pistas):
            if j not in pistas_usadas:
                pista["perdidos"] += 1
        novas: list[dict] = []
        resultado: list[PoseCorporal] = []
        for i, pose in enumerate(poses):
            if i in atribuicao:
                pista = self._pistas[atribuicao[i]]
            else:
                pista = {
                    "filtro": FiltroUmEuro(self.frequencia_corte_min, self.beta),
                    "visibilidade": None,
                    "perdidos": 0,
                }
                novas.append(pista)
            coordenadas = np.array([(p.x, p.y) for p in pose.pontos]) * self._ESCALA
            suavizadas = pista["filtro"].atualizar(coordenadas, agora) / self._ESCALA
            visibilidade = np.array([p.visibilidade for p in pose.pontos])
            if pista["visibilidade"] is not None and pista["visibilidade"].shape == visibilidade.shape:
                visibilidade = 0.5 * visibilidade + 0.5 * pista["visibilidade"]
            pista["visibilidade"] = visibilidade
            pista["perdidos"] = 0
            if centros[i] is not None:
                pista["centro"] = centros[i]
            pose_suave = PoseCorporal(
                tuple(PontoCorporal(float(x), float(y), float(v)) for (x, y), v in zip(suavizadas, visibilidade))
            )
            resultado.append(pose_suave)
            if "centro" not in pista:
                pista["centro"] = centro_pose(pose_suave) or (0.5, 0.5)
        self._pistas = [p for p in self._pistas if p["perdidos"] <= self.max_fotogramas_perdidos] + novas
        return resultado


class DetetorPose:
    """Deteta várias poses por fotograma e conserva coordenadas normalizadas.

    Args:
        max_pessoas: número máximo de poses por fotograma.
        confianca_minima: limiar de deteção/presença/rastreio do MediaPipe.
        modelo: ``"lite"``, ``"full"`` (por omissão) ou ``"heavy"``.
        suavizar: aplica o filtro *One Euro* às articulações.
    """

    def __init__(
        self,
        max_pessoas: int = 5,
        confianca_minima: float = 0.45,
        modelo: str = "full",
        suavizar: bool = True,
    ) -> None:
        url, caminho, descricao = _modelo_pose(modelo)
        modelo = garantir_modelo(caminho, url, descricao)
        opcoes = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=modelo.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=max_pessoas,
            min_pose_detection_confidence=confianca_minima,
            min_pose_presence_confidence=confianca_minima,
            min_tracking_confidence=confianca_minima,
        )
        self._detetor = vision.PoseLandmarker.create_from_options(opcoes)
        self._ultimo_ts_ms = -1
        self.suavizador: SuavizadorPoses | None = SuavizadorPoses() if suavizar else None

    def reiniciar_suavizacao(self) -> None:
        """Esquece o histórico das poses (ex.: ao espelhar a imagem)."""
        if self.suavizador is not None:
            self.suavizador.reiniciar()

    def detetar(self, fotograma_bgr: np.ndarray, instante: float | None = None) -> list[PoseCorporal]:
        """Devolve as poses do fotograma (suavizadas, se ``suavizar=True``)."""
        agora = time.monotonic() if instante is None else instante
        rgb = cv2.cvtColor(fotograma_bgr, cv2.COLOR_BGR2RGB)
        imagem = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = max(self._ultimo_ts_ms + 1, int(agora * 1000))
        self._ultimo_ts_ms = ts_ms
        resultado = self._detetor.detect_for_video(imagem, ts_ms)

        poses: list[PoseCorporal] = []
        for landmarks in resultado.pose_landmarks:
            pontos = tuple(
                PontoCorporal(
                    x=float(ponto.x),
                    y=float(ponto.y),
                    visibilidade=float(np.clip(getattr(ponto, "visibility", 0.0) or 0.0, 0.0, 1.0)),
                )
                for ponto in landmarks
            )
            if len(pontos) == 33:
                poses.append(PoseCorporal(pontos))
        if self.suavizador is not None:
            poses = self.suavizador.atualizar(poses, agora)
        return poses

    def fechar(self) -> None:
        self._detetor.close()


def desenhar_poses(
    imagem: np.ndarray,
    poses: list[PoseCorporal],
    limiar_visibilidade: float = 0.4,
) -> None:
    """Desenha as articulações visíveis, incluindo braços, tronco e pernas."""
    altura, largura = imagem.shape[:2]
    cor = (70, 220, 100)
    espessura = max(2, min(largura, altura) // 320)

    for pose in poses:
        pontos = pose.pontos
        if len(pontos) != 33:
            continue
        visiveis = [p.visibilidade >= limiar_visibilidade for p in pontos]
        coordenadas = [
            (
                int(np.clip(round(p.x * largura), 0, largura - 1)),
                int(np.clip(round(p.y * altura), 0, altura - 1)),
            )
            for p in pontos
        ]
        for inicio, fim in LIGACOES_CORPORAIS:
            if visiveis[inicio] and visiveis[fim]:
                cv2.line(imagem, coordenadas[inicio], coordenadas[fim], cor, espessura, cv2.LINE_AA)
        for visivel, coordenada in zip(visiveis, coordenadas):
            if visivel:
                cv2.circle(imagem, coordenada, espessura + 1, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(imagem, coordenada, espessura, cor, -1, cv2.LINE_AA)
