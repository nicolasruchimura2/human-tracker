"""Deteção ao vivo de pessoas, com IDs apenas para associação interna.

Fluxo
-----
1. **Deteção**: o ``ObjectDetector`` do MediaPipe (modelo EfficientDet-Lite0, treinado
   no COCO) procura objetos da classe ``person`` em cada fotograma e devolve
   caixas delimitadoras com uma confiança.
2. **Associação**: cada pessoa conhecida tem uma velocidade estimada; a caixa é
   primeiro *prevista* para onde a pessoa deve estar agora e só depois comparada
   com as deteções novas (sobreposição IoU, com a distância entre centros como
   reserva para pessoas pequenas a andar depressa ou fotogramas saltados).
3. **Estabilidade**: as caixas são suavizadas (média exponencial); uma pessoa só
   aparece após 2 deteções seguidas. Se deixar de ser detetada, continua visível
   só por 3 fotogramas (na última posição) para não piscar, mas é lembrada
   durante ~0,5 s para manter a mesma associação se voltar a aparecer.
4. **Fusão**: pessoas encontradas só pelo modelo de pose (ex.: muito perto da
   câmara, onde o detetor de objetos falha) são acrescentadas às deteções
   (:func:`fundir_deteccoes`), para que ninguém fique por marcar.

Nada é gravado em disco: os fotogramas são processados em memória e descartados.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

import mediapipe as mp

from .modelos import garantir_modelo

URL_MODELO_PESSOAS = (
    "https://storage.googleapis.com/mediapipe-models/object_detector/"
    "efficientdet_lite0/int8/latest/efficientdet_lite0.tflite"
)
CAMINHO_MODELO_PESSOAS = Path(__file__).resolve().parent.parent / "modelos" / "efficientdet_lite0.tflite"

# nome → descrição. O Lite2 encontra mais pessoas pequenas/distantes (≈ +18 % num
# vídeo de peões), mas é ~3× mais lento que o Lite0.
MODELOS_PESSOAS: dict[str, str] = {
    "lite0": "EfficientDet-Lite0 (~4,6 MB)",
    "lite2": "EfficientDet-Lite2 (~7,5 MB)",
}


def _modelo_pessoas(nome: str) -> tuple[str, Path, str]:
    """Devolve ``(url, caminho, descrição)`` do detetor ``nome``."""
    if nome not in MODELOS_PESSOAS:
        raise ValueError(f"Detetor desconhecido: {nome!r} (opções: {', '.join(MODELOS_PESSOAS)})")
    ficheiro = f"efficientdet_{nome}"
    url = f"https://storage.googleapis.com/mediapipe-models/object_detector/{ficheiro}/int8/latest/{ficheiro}.tflite"
    return url, CAMINHO_MODELO_PESSOAS.with_name(f"{ficheiro}.tflite"), MODELOS_PESSOAS[nome]

Caixa = tuple[float, float, float, float]  # (x0, y0, x1, y1) em píxeis


@dataclass(frozen=True)
class Deteccao:
    """Uma pessoa detetada num fotograma."""

    caixa: Caixa
    confianca: float


@dataclass
class Pessoa:
    """Uma pessoa acompanhada ao longo dos fotogramas."""

    numero: int
    caixa: Caixa
    confianca: float
    deteccoes_seguidas: int = 1
    fotogramas_perdidos: int = 0
    velocidade: tuple[float, float] = (0.0, 0.0)  # deslocação do centro por fotograma, em píxeis

    def caixa_prevista(self, fotogramas: int = 1) -> Caixa:
        """Caixa deslocada pela velocidade estimada ``fotogramas`` à frente."""
        dx, dy = self.velocidade[0] * fotogramas, self.velocidade[1] * fotogramas
        x0, y0, x1, y1 = self.caixa
        return (x0 + dx, y0 + dy, x1 + dx, y1 + dy)


def _contem(caixa: Caixa, x: float, y: float) -> bool:
    return caixa[0] <= x <= caixa[2] and caixa[1] <= y <= caixa[3]


def fundir_deteccoes(
    deteccoes: list[Deteccao], caixas_extra: list[Caixa], confianca_extra: float = 0.5, iou_maximo: float = 0.3
) -> list[Deteccao]:
    """Acrescenta às deteções as caixas extra (ex.: vindas da pose) que não correspondem a nenhuma.

    Uma caixa extra é considerada a mesma pessoa que uma deteção se se sobrepuserem
    (IoU ≥ ``iou_maximo``) ou se o centro de uma estiver dentro da outra (caso de
    uma pose só de meio corpo dentro da caixa do corpo inteiro).
    """
    resultado = list(deteccoes)
    for extra in caixas_extra:
        cx, cy = (extra[0] + extra[2]) / 2, (extra[1] + extra[3]) / 2
        repetida = False
        for deteccao in resultado:
            caixa = deteccao.caixa
            if (
                calcular_iou(extra, caixa) >= iou_maximo
                or _contem(caixa, cx, cy)
                or _contem(extra, (caixa[0] + caixa[2]) / 2, (caixa[1] + caixa[3]) / 2)
            ):
                repetida = True
                break
        if not repetida:
            resultado.append(Deteccao(extra, confianca_extra))
    return resultado


def calcular_iou(a: Caixa, b: Caixa) -> float:
    """Interseção sobre união de duas caixas ``(x0, y0, x1, y1)``."""
    largura = min(a[2], b[2]) - max(a[0], b[0])
    altura = min(a[3], b[3]) - max(a[1], b[1])
    if largura <= 0 or altura <= 0:
        return 0.0
    intersecao = largura * altura
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersecao / max(1e-9, area_a + area_b - intersecao)


class RastreadorPessoas:
    """Associa deteções entre fotogramas e atribui um número estável a cada pessoa."""

    def __init__(
        self,
        iou_minimo: float = 0.25,
        max_fotogramas_perdidos: int = 15,
        deteccoes_para_mostrar: int = 2,
        suavizacao: float = 0.5,
        max_fotogramas_visivel_perdida: int = 3,
        distancia_centros_relativa: float = 0.5,
    ) -> None:
        self.iou_minimo = iou_minimo
        self.max_fotogramas_perdidos = max_fotogramas_perdidos
        self.deteccoes_para_mostrar = deteccoes_para_mostrar
        self.suavizacao = suavizacao  # peso da caixa nova (1 = sem suavização)
        self.max_fotogramas_visivel_perdida = max_fotogramas_visivel_perdida
        self.distancia_centros_relativa = distancia_centros_relativa
        self._pessoas: list[Pessoa] = []

    def _semelhanca(self, pessoa: Pessoa, deteccao: Deteccao) -> float:
        """Pontuação da associação (0 = incompatível). IoU tem prioridade sobre a distância."""
        prevista = pessoa.caixa_prevista(pessoa.fotogramas_perdidos + 1)
        iou = calcular_iou(prevista, deteccao.caixa)
        if iou >= self.iou_minimo:
            return 1.0 + iou
        # Reserva: centros próximos, relativamente ao tamanho da pessoa.
        cx_p, cy_p = (prevista[0] + prevista[2]) / 2, (prevista[1] + prevista[3]) / 2
        cx_d, cy_d = (deteccao.caixa[0] + deteccao.caixa[2]) / 2, (deteccao.caixa[1] + deteccao.caixa[3]) / 2
        diagonal = float(np.hypot(prevista[2] - prevista[0], prevista[3] - prevista[1]))
        distancia = float(np.hypot(cx_p - cx_d, cy_p - cy_d))
        limite = self.distancia_centros_relativa * diagonal
        area_p = (prevista[2] - prevista[0]) * (prevista[3] - prevista[1])
        area_d = (deteccao.caixa[2] - deteccao.caixa[0]) * (deteccao.caixa[3] - deteccao.caixa[1])
        tamanho_parecido = 0.4 <= area_d / max(1e-9, area_p) <= 2.5
        if distancia < limite and tamanho_parecido:
            return 1.0 - distancia / limite  # sempre < 1: abaixo de qualquer associação por IoU
        return 0.0

    def reiniciar(self) -> None:
        """Esquece todas as pessoas."""
        self._pessoas.clear()

    def _numero_livre(self) -> int:
        usados = {p.numero for p in self._pessoas}
        numero = 1
        while numero in usados:
            numero += 1
        return numero

    def atualizar(self, deteccoes: list[Deteccao]) -> list[Pessoa]:
        """Integra as deteções do fotograma atual e devolve as pessoas a mostrar."""
        pares = sorted(
            (
                (self._semelhanca(pessoa, deteccao), i, j)
                for i, pessoa in enumerate(self._pessoas)
                for j, deteccao in enumerate(deteccoes)
            ),
            reverse=True,
        )
        pessoas_associadas: set[int] = set()
        deteccoes_associadas: set[int] = set()
        for semelhanca, i, j in pares:  # associação gulosa, do par mais parecido para o menos
            if semelhanca <= 0.0:
                break
            if i in pessoas_associadas or j in deteccoes_associadas:
                continue
            pessoas_associadas.add(i)
            deteccoes_associadas.add(j)
            pessoa, deteccao = self._pessoas[i], deteccoes[j]
            passos = pessoa.fotogramas_perdidos + 1
            anterior = pessoa.caixa_prevista(passos)
            a = self.suavizacao
            pessoa.caixa = tuple(a * n + (1 - a) * v for n, v in zip(deteccao.caixa, anterior))  # type: ignore[assignment]
            # Velocidade = deslocação observada do centro por fotograma, suavizada.
            dx = ((deteccao.caixa[0] + deteccao.caixa[2]) - (anterior[0] + anterior[2])) / 2 / passos
            dy = ((deteccao.caixa[1] + deteccao.caixa[3]) - (anterior[1] + anterior[3])) / 2 / passos
            vx, vy = pessoa.velocidade
            pessoa.velocidade = (vx + 0.5 * dx, vy + 0.5 * dy)
            pessoa.confianca = deteccao.confianca
            pessoa.deteccoes_seguidas += 1
            pessoa.fotogramas_perdidos = 0

        for i, pessoa in enumerate(self._pessoas):
            if i not in pessoas_associadas:
                pessoa.fotogramas_perdidos += 1
                pessoa.deteccoes_seguidas = 0 if pessoa.deteccoes_seguidas < self.deteccoes_para_mostrar else pessoa.deteccoes_seguidas
        self._pessoas = [p for p in self._pessoas if p.fotogramas_perdidos <= self.max_fotogramas_perdidos]

        for j, deteccao in enumerate(deteccoes):
            if j not in deteccoes_associadas:
                self._pessoas.append(Pessoa(self._numero_livre(), deteccao.caixa, deteccao.confianca))

        visiveis = [
            p
            for p in self._pessoas
            if p.deteccoes_seguidas >= self.deteccoes_para_mostrar
            and p.fotogramas_perdidos <= self.max_fotogramas_visivel_perdida
        ]
        return sorted(visiveis, key=lambda p: p.numero)


class DetetorPessoas:
    """Deteta pessoas num fotograma BGR com o ``ObjectDetector`` do MediaPipe."""

    def __init__(self, confianca_minima: float = 0.45, max_pessoas: int = 10, modelo: str = "lite0") -> None:
        url, caminho, descricao = _modelo_pessoas(modelo)
        modelo = garantir_modelo(caminho, url, descricao)
        # Limiar baixo no modelo; o filtro ajustável é aplicado em Python (teclas +/-).
        opcoes = vision.ObjectDetectorOptions(
            base_options=BaseOptions(model_asset_buffer=modelo.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            max_results=max_pessoas,
            score_threshold=0.2,
            category_allowlist=["person"],
        )
        self._detetor = vision.ObjectDetector.create_from_options(opcoes)
        self.confianca_minima = confianca_minima
        self._ultimo_ts_ms = -1

    def ajustar_confianca(self, delta: float) -> None:
        """Altera o limiar de confiança (entre 0,2 e 0,9)."""
        self.confianca_minima = float(min(0.9, max(0.2, self.confianca_minima + delta)))

    def detetar(self, fotograma_bgr: np.ndarray) -> list[Deteccao]:
        """Devolve as pessoas detetadas no fotograma."""
        rgb = cv2.cvtColor(fotograma_bgr, cv2.COLOR_BGR2RGB)
        imagem = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = max(self._ultimo_ts_ms + 1, int(time.monotonic() * 1000))
        self._ultimo_ts_ms = ts_ms
        resultado = self._detetor.detect_for_video(imagem, ts_ms)

        altura, largura = fotograma_bgr.shape[:2]
        deteccoes: list[Deteccao] = []
        for item in resultado.detections:
            confianca = max((c.score for c in item.categories), default=0.0)
            if confianca < self.confianca_minima:
                continue
            caixa = item.bounding_box
            x0 = float(np.clip(caixa.origin_x, 0, largura - 1))
            y0 = float(np.clip(caixa.origin_y, 0, altura - 1))
            x1 = float(np.clip(caixa.origin_x + caixa.width, 0, largura - 1))
            y1 = float(np.clip(caixa.origin_y + caixa.height, 0, altura - 1))
            if x1 - x0 > 4 and y1 - y0 > 4:
                deteccoes.append(Deteccao((x0, y0, x1, y1), confianca))
        return deteccoes

    def fechar(self) -> None:
        """Liberta os recursos do MediaPipe."""
        self._detetor.close()


def desenhar_pessoas(imagem: np.ndarray, pessoas: list[Pessoa], mostrar_caixas: bool = True) -> None:
    """Desenha caixas e etiquetas ``human`` sem expor IDs ou confiança."""
    altura, largura = imagem.shape[:2]
    cor = (70, 220, 100)
    espessura = max(2, min(largura, altura) // 320)
    for pessoa in pessoas:
        x0, y0, x1, y1 = (int(round(v)) for v in pessoa.caixa)
        if mostrar_caixas:
            cv2.rectangle(imagem, (x0, y0), (x1, y1), cor, espessura, cv2.LINE_AA)
        texto_y = max(22, y0 - 8)
        cv2.putText(
            imagem,
            "human",
            (x0, texto_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            cor,
            max(2, espessura),
            cv2.LINE_AA,
        )
