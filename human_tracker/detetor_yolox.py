"""Detetor de pessoas YOLOX (OpenMMLab, treinado no Human-Art) via ONNX Runtime.

Porque YOLOX em vez de EfficientDet
-----------------------------------
O EfficientDet-Lite do MediaPipe é um detetor genérico (80 classes do COCO). Os
modelos YOLOX usados aqui foram treinados **só para pessoas**, no conjunto Human-Art
(fotografias reais + pinturas, esculturas, desenhos), com o pipeline do RTMPose. No
vídeo de peões de referência, o YOLOX-tiny encontrou 37 % mais pessoas por fotograma
que o EfficientDet-Lite0, a uma velocidade semelhante, e separa pessoas lado a lado
que o EfficientDet junta numa só caixa (ver ``docs/AVALIACAO.md``).

Pré-processamento (igual ao ``pipeline.json`` oficial do modelo): imagem **BGR** sem
normalização, redimensionada mantendo a proporção e completada a cinzento (114) até
ao quadrado de entrada. O NMS já faz parte do grafo ONNX exportado.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from .detetor_pessoas import Deteccao, recortar_caixa
from .inferencia_onnx import criar_sessao
from .modelos import garantir_recurso

if TYPE_CHECKING:
    from .fontes import Fotograma

MODELOS_YOLOX = ("yolox-tiny", "yolox-m")
VALOR_PREENCHIMENTO = 114


def preparar_yolox(bgr: np.ndarray, tamanho: int) -> tuple[np.ndarray, float]:
    """Redimensiona mantendo a proporção e completa até ``tamanho``×``tamanho``.

    Returns:
        ``(tensor (1, 3, tamanho, tamanho) float32, razão de escala)``.
    """
    altura, largura = bgr.shape[:2]
    razao = min(tamanho / altura, tamanho / largura)
    nova_l, nova_a = max(1, int(largura * razao)), max(1, int(altura * razao))
    quadrado = np.full((tamanho, tamanho, 3), VALOR_PREENCHIMENTO, dtype=np.uint8)
    quadrado[:nova_a, :nova_l] = cv2.resize(bgr, (nova_l, nova_a), interpolation=cv2.INTER_LINEAR)
    return quadrado.transpose(2, 0, 1)[None].astype(np.float32), razao


class DetetorYOLOX:
    """Deteta pessoas com YOLOX (ONNX).

    Args:
        modelo: ``"yolox-tiny"`` (416×416, tempo real em CPU) ou ``"yolox-m"`` (640×640, mais
            preciso; recomendado só com GPU).
        confianca_minima: limiar baixo; a decisão final é do rastreador.
        dispositivo: ``"auto"``, ``"cpu"``, ``"cuda"``, ``"directml"`` ou ``"coreml"``.
        threads: threads de CPU da sessão (``None`` = ONNX Runtime decide).
        sessao: sessão já criada (para testes).
    """

    def __init__(
        self,
        modelo: str = "yolox-tiny",
        confianca_minima: float = 0.25,
        dispositivo: str = "auto",
        threads: int | None = None,
        sessao: Any | None = None,
    ) -> None:
        if modelo not in MODELOS_YOLOX:
            raise ValueError(f"Modelo YOLOX desconhecido: {modelo!r} (opções: {', '.join(MODELOS_YOLOX)})")
        self._sessao = sessao if sessao is not None else criar_sessao(garantir_recurso(modelo), dispositivo, threads)
        entrada = self._sessao.get_inputs()[0]
        self._nome_entrada = entrada.name
        self.tamanho_entrada = int(entrada.shape[2])
        self.nome = modelo
        self.confianca_minima = confianca_minima

    def detetar(self, fotograma: Fotograma) -> list[Deteccao]:
        """Devolve as pessoas detetadas no fotograma, em píxeis da imagem original."""
        tensor, razao = preparar_yolox(fotograma.bgr, self.tamanho_entrada)
        caixas, _rotulos = self._sessao.run(None, {self._nome_entrada: tensor})
        deteccoes: list[Deteccao] = []
        for x0, y0, x1, y1, confianca in np.asarray(caixas)[0]:
            if confianca < self.confianca_minima:
                continue
            caixa = recortar_caixa(x0 / razao, y0 / razao, x1 / razao, y1 / razao, fotograma.largura, fotograma.altura)
            if caixa is not None:
                deteccoes.append(Deteccao(caixa, float(confianca)))
        return deteccoes

    def fechar(self) -> None:
        """Nada a libertar explicitamente (a sessão é recolhida pelo Python)."""
