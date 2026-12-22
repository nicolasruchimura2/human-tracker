"""Motor de pose RTMPose (OpenMMLab) via ONNX Runtime — 17 pontos COCO, *top-down*.

Porque RTMPose
--------------
O RTMPose (Jiang et al., 2023, arXiv:2303.07399) é um estimador *top-down*: recebe a
caixa de cada pessoa, recorta-a e estima as articulações nesse recorte. Os modelos
usados aqui foram treinados em 7 conjuntos públicos (Body7) e obtêm, segundo a
tabela oficial do projeto, **69,7 AP (RTMPose-s)** e **74,9 AP (RTMPose-m)** no COCO
val2017 — o padrão de referência para pose multipessoa. Como a pose é calculada dentro
da caixa de uma pessoa seguida pelo rastreador, cada pose fica ligada a essa pessoa
(suavização por identidade exata, sem confundir pessoas próximas).

Implementação
-------------
Segue o ``pipeline.json`` incluído em cada modelo (mmdeploy):

1. caixa → centro e escala, com margem de 25 % (``padding=1.25``) e proporção 3:4;
2. transformação afim para 192×256, conversão **BGR→RGB** e normalização ImageNet;
3. o modelo devolve duas distribuições 1-D por articulação (SimCC, com 2 posições por
   píxel); a coordenada é o máximo de cada eixo e a confiança é a média dos dois máximos;
4. as coordenadas voltam ao espaço da imagem pela transformação inversa.

Todas as pessoas do fotograma são processadas num só *batch* (o eixo 0 do modelo é
dinâmico).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from .esqueletos import COCO_17
from .inferencia_onnx import criar_sessao
from .modelos import garantir_recurso
from .pose import PontoCorporal, PoseCorporal, SuavizadorPoses
from .suavizacao import Caixa

if TYPE_CHECKING:
    from .fontes import Fotograma

MODELOS_RTMPOSE = ("rtmpose-s", "rtmpose-m")
TAMANHO_ENTRADA = (192, 256)  # (largura, altura) — igual para os modelos s e m
MEDIA_RGB = np.array([123.675, 116.28, 103.53], dtype=np.float32)
DESVIO_RGB = np.array([58.395, 57.12, 57.375], dtype=np.float32)
MARGEM_CAIXA = 1.25
RAZAO_SIMCC = 2.0


def transformacao_recorte(caixa: Caixa, tamanho: tuple[int, int] = TAMANHO_ENTRADA, margem: float = MARGEM_CAIXA):
    """Matriz afim imagem→recorte, centro ``(cx, cy)`` e escala ``(w, h)`` da região recortada.

    A região é a caixa alargada por ``margem`` e ajustada à proporção da entrada do
    modelo (sem deformar a pessoa), como ``TopDownGetBboxCenterScale`` + ``TopDownAffine``.
    """
    x0, y0, x1, y1 = caixa
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    w, h = max(1.0, (x1 - x0) * margem), max(1.0, (y1 - y0) * margem)
    largura_in, altura_in = tamanho
    proporcao = largura_in / altura_in
    if w > h * proporcao:
        h = w / proporcao
    else:
        w = h * proporcao
    k = largura_in / w
    matriz = np.array([[k, 0.0, largura_in / 2.0 - k * cx], [0.0, k, altura_in / 2.0 - k * cy]], dtype=np.float32)
    return matriz, np.array([cx, cy]), np.array([w, h])


def preparar_lote(rgb: np.ndarray, caixas: list[Caixa], tamanho: tuple[int, int] = TAMANHO_ENTRADA):
    """Recorta e normaliza cada caixa. Devolve ``(tensor (N,3,H,W), centros (N,2), escalas (N,2))``."""
    recortes, centros, escalas = [], [], []
    for caixa in caixas:
        matriz, centro, escala = transformacao_recorte(caixa, tamanho)
        recorte = cv2.warpAffine(rgb, matriz, tamanho, flags=cv2.INTER_LINEAR)
        recortes.append(((recorte.astype(np.float32) - MEDIA_RGB) / DESVIO_RGB).transpose(2, 0, 1))
        centros.append(centro)
        escalas.append(escala)
    return np.ascontiguousarray(np.stack(recortes), dtype=np.float32), np.array(centros), np.array(escalas)


def descodificar_simcc(
    simcc_x: np.ndarray,
    simcc_y: np.ndarray,
    centros: np.ndarray,
    escalas: np.ndarray,
    tamanho: tuple[int, int] = TAMANHO_ENTRADA,
    razao: float = RAZAO_SIMCC,
) -> tuple[np.ndarray, np.ndarray]:
    """Converte as distribuições SimCC em coordenadas da imagem.

    Returns:
        ``(pontos (N, K, 2) em píxeis da imagem, confianças (N, K))``.
    """
    indice_x = np.argmax(simcc_x, axis=2)
    indice_y = np.argmax(simcc_y, axis=2)
    confianca = 0.5 * (np.max(simcc_x, axis=2) + np.max(simcc_y, axis=2))
    no_recorte = np.stack([indice_x, indice_y], axis=-1).astype(np.float64) / razao  # píxeis do recorte
    pontos = no_recorte / np.array(tamanho) * escalas[:, None, :] + centros[:, None, :] - escalas[:, None, :] / 2
    return pontos, np.where(confianca > 0, confianca, 0.0)


class EstimadorRTMPose:
    """Estima a pose (COCO 17) dentro das caixas das pessoas.

    Args:
        modelo: ``"rtmpose-s"`` (rápido) ou ``"rtmpose-m"`` (mais preciso).
        dispositivo: ``"auto"``, ``"cpu"``, ``"cuda"``, ``"directml"`` ou ``"coreml"``.
        suavizar: aplica o filtro *One Euro* por pessoa.
        confianca_minima_pose: confiança média mínima para aceitar a pose (evita esqueletos
            "fantasma" quando a caixa prevista já não contém ninguém).
        threads: threads de CPU da sessão.
        sessao: sessão já criada (para testes).
    """

    requer_caixas = True
    esqueleto = COCO_17

    def __init__(
        self,
        modelo: str = "rtmpose-s",
        dispositivo: str = "auto",
        suavizar: bool = True,
        confianca_minima_pose: float = 0.35,
        threads: int | None = None,
        sessao: Any | None = None,
    ) -> None:
        if modelo not in MODELOS_RTMPOSE:
            raise ValueError(f"Modelo RTMPose desconhecido: {modelo!r} (opções: {', '.join(MODELOS_RTMPOSE)})")
        self._sessao = sessao if sessao is not None else criar_sessao(garantir_recurso(modelo), dispositivo, threads)
        self._nome_entrada = self._sessao.get_inputs()[0].name
        self.nome = modelo
        self.confianca_minima_pose = confianca_minima_pose
        self.suavizador: SuavizadorPoses | None = SuavizadorPoses() if suavizar else None

    def reiniciar_suavizacao(self) -> None:
        if self.suavizador is not None:
            self.suavizador.reiniciar()

    def estimar(self, fotograma: Fotograma, alvos: list[tuple[int, Caixa]] | None = None) -> list[PoseCorporal]:
        """Poses das pessoas ``alvos`` = ``[(número, caixa), ...]``."""
        poses: list[PoseCorporal] = []
        if alvos:
            tensor, centros, escalas = preparar_lote(fotograma.rgb, [caixa for _, caixa in alvos])
            simcc_x, simcc_y = self._sessao.run(None, {self._nome_entrada: tensor})
            pontos, confiancas = descodificar_simcc(np.asarray(simcc_x), np.asarray(simcc_y), centros, escalas)
            largura, altura = fotograma.largura, fotograma.altura
            for (numero, _), xy, conf in zip(alvos, pontos, confiancas):
                if float(conf.mean()) < self.confianca_minima_pose:
                    continue
                poses.append(
                    PoseCorporal(
                        tuple(
                            PontoCorporal(float(x / largura), float(y / altura), float(np.clip(c, 0.0, 1.0)))
                            for (x, y), c in zip(xy, conf)
                        ),
                        COCO_17,
                        numero,
                    )
                )
        if self.suavizador is not None:
            poses = self.suavizador.atualizar(poses, fotograma.instante)
        return poses

    def fechar(self) -> None:
        """Nada a libertar explicitamente."""
