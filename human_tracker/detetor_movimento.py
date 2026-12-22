"""Deteção de regiões em movimento, independente da deteção de corpo.

Melhorias de precisão
---------------------
* **Imagem reduzida**: a subtração de fundo (MOG2) corre numa cópia com no máximo
  ``largura_processamento`` píxeis de largura. É mais rápido e o ruído do sensor
  (grão) é atenuado pela redução; as caixas voltam à resolução original.
* **Mudanças globais**: quando a "máscara de movimento" cobre quase toda a imagem
  (luz acesa/apagada, exposição automática da webcam, câmara deslocada), não é
  movimento de pessoas: nada é assinalado e o fundo é reaprendido rapidamente.
* **Fusão de regiões**: um corpo em movimento costuma dar vários pedaços (braço,
  cabeça, tronco); regiões que se tocam ou estão muito próximas são unidas.
"""

from __future__ import annotations

import cv2
import numpy as np

RegiaoMovimento = tuple[int, int, int, int]  # (x, y, largura, altura) em píxeis


def fundir_regioes(regioes: list[RegiaoMovimento], distancia: float) -> list[RegiaoMovimento]:
    """Une regiões que se sobrepõem ou estão a menos de ``distancia`` píxeis umas das outras."""
    caixas = [[x, y, x + w, y + h] for x, y, w, h in regioes]
    houve_fusao = True
    while houve_fusao:
        houve_fusao = False
        for i in range(len(caixas)):
            for j in range(i + 1, len(caixas)):
                a, b = caixas[i], caixas[j]
                if (
                    a[0] - distancia <= b[2]
                    and b[0] - distancia <= a[2]
                    and a[1] - distancia <= b[3]
                    and b[1] - distancia <= a[3]
                ):
                    caixas[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del caixas[j]
                    houve_fusao = True
                    break
            if houve_fusao:
                break
    return [(x0, y0, x1 - x0, y1 - y0) for x0, y0, x1, y1 in caixas]


class DetetorMovimento:
    """Encontra regiões móveis mesmo quando não há uma pessoa inteira visível."""

    def __init__(
        self,
        area_minima_relativa: float = 0.0005,
        fotogramas_aquecimento: int = 12,
        largura_processamento: int = 480,
        fracao_mudanca_global: float = 0.7,
        distancia_fusao_relativa: float = 0.03,
        taxa_aprendizagem: float = 0.005,
    ) -> None:
        self.area_minima_relativa = area_minima_relativa
        self.fotogramas_aquecimento = fotogramas_aquecimento
        self.largura_processamento = largura_processamento
        self.fracao_mudanca_global = fracao_mudanca_global
        self.distancia_fusao_relativa = distancia_fusao_relativa
        self.taxa_aprendizagem = taxa_aprendizagem
        self.mudanca_global = False  # True no fotograma em que foi detetada uma mudança global
        self.reiniciar()

    def reiniciar(self) -> None:
        """Reinicia o fundo aprendido, por exemplo ao espelhar a imagem."""
        self._fotogramas = 0
        self._reaprender = 0
        self._fundo = cv2.createBackgroundSubtractorMOG2(history=240, varThreshold=24, detectShadows=False)

    def atualizar(self, fotograma_bgr: np.ndarray) -> list[RegiaoMovimento]:
        """Devolve as regiões em movimento ``(x, y, w, h)`` na resolução do fotograma."""
        altura, largura = fotograma_bgr.shape[:2]
        escala = min(1.0, self.largura_processamento / float(largura))
        if escala < 1.0:
            pequeno = cv2.resize(fotograma_bgr, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
        else:
            pequeno = fotograma_bgr

        # Após uma mudança global, aprende o novo fundo depressa em vez de ~200 fotogramas.
        taxa = 0.25 if self._reaprender > 0 else self.taxa_aprendizagem
        mascara = self._fundo.apply(pequeno, learningRate=taxa)
        self._fotogramas += 1
        self.mudanca_global = False
        if self._reaprender > 0:
            self._reaprender -= 1
            return []
        if self._fotogramas <= self.fotogramas_aquecimento:
            return []

        mascara = cv2.medianBlur(mascara, 5)
        _, mascara = cv2.threshold(mascara, 200, 255, cv2.THRESH_BINARY)
        if cv2.countNonZero(mascara) > self.fracao_mudanca_global * mascara.size:
            self.mudanca_global = True
            self._reaprender = 8
            return []

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel)
        mascara = cv2.dilate(mascara, kernel, iterations=2)

        alt_p, larg_p = mascara.shape[:2]
        area_minima = max(25.0, larg_p * alt_p * self.area_minima_relativa)
        contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        grandes = [c for c in contornos if cv2.contourArea(c) >= area_minima]
        grandes = sorted(grandes, key=cv2.contourArea, reverse=True)[:40]  # limita o custo da fusão
        regioes = fundir_regioes([cv2.boundingRect(c) for c in grandes], self.distancia_fusao_relativa * larg_p)

        resultado: list[RegiaoMovimento] = []
        for x, y, w, h in regioes:
            x0, y0 = int(x / escala), int(y / escala)
            x1, y1 = min(largura, int(np.ceil((x + w) / escala))), min(altura, int(np.ceil((y + h) / escala)))
            resultado.append((x0, y0, x1 - x0, y1 - y0))
        return resultado


def desenhar_movimento(imagem: np.ndarray, regioes: list[RegiaoMovimento]) -> None:
    """Destaca as áreas em movimento sem adicionar IDs ou valores numéricos."""
    altura, largura = imagem.shape[:2]
    espessura = max(2, min(largura, altura) // 320)
    for x, y, w, h in regioes:
        cv2.rectangle(imagem, (x, y), (x + w, y + h), (0, 0, 255), espessura, cv2.LINE_AA)
