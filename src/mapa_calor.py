"""Geração do mapa de calor (heatmap) do olhar.

Matemática
----------
1. As posições do olhar ``(x, y)`` são acumuladas num histograma 2D, numa grelha
   reduzida (fator 4) para ser rápido. Como cada amostra corresponde a um
   fotograma, o histograma é proporcional ao **tempo** passado a olhar cada zona.
2. O histograma é convoluído com um núcleo gaussiano (``scipy.ndimage.gaussian_filter``),
   com σ ≈ 3 % da diagonal do ecrã, o que corresponde aproximadamente à
   imprecisão típica de um rastreador por webcam e à área da fóvea.
3. A densidade é normalizada para ``[0, 1]``, colorida com o mapa ``JET`` e
   sobreposta à imagem de fundo com opacidade proporcional à densidade
   (zonas nunca olhadas ficam transparentes).
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from .utilitarios import COR_TEXTO, escrever_texto

registo = logging.getLogger(__name__)


def capturar_ecra(largura: int, altura: int) -> np.ndarray | None:
    """Captura o ecrã principal (BGR, redimensionado para ``largura × altura``)."""
    try:
        from PIL import ImageGrab

        imagem = ImageGrab.grab()
    except Exception as erro:  # noqa: BLE001 - depende do sistema/ambiente gráfico
        registo.warning("Não foi possível capturar o ecrã: %s", erro)
        return None
    bgr = cv2.cvtColor(np.asarray(imagem.convert("RGB")), cv2.COLOR_RGB2BGR)
    if bgr.shape[1] != largura or bgr.shape[0] != altura:
        bgr = cv2.resize(bgr, (largura, altura), interpolation=cv2.INTER_AREA)
    return bgr


def carregar_imagem_fundo(caminho: Path, largura: int, altura: int) -> np.ndarray:
    """Carrega uma imagem e ajusta-a ao ecrã mantendo a proporção (barras escuras)."""
    dados = np.fromfile(str(caminho), dtype=np.uint8)  # suporta caminhos com acentos no Windows
    imagem = cv2.imdecode(dados, cv2.IMREAD_COLOR)
    if imagem is None:
        raise ValueError(f"Não foi possível ler a imagem: {caminho}")
    alt, larg = imagem.shape[:2]
    escala = min(largura / larg, altura / alt)
    nova = cv2.resize(imagem, (max(1, int(larg * escala)), max(1, int(alt * escala))), interpolation=cv2.INTER_AREA)
    tela = np.full((altura, largura, 3), 20, dtype=np.uint8)
    x0 = (largura - nova.shape[1]) // 2
    y0 = (altura - nova.shape[0]) // 2
    tela[y0 : y0 + nova.shape[0], x0 : x0 + nova.shape[1]] = nova
    return tela


def calcular_densidade(
    pontos: np.ndarray, largura: int, altura: int, sigma_relativo: float = 0.03, fator_reducao: int = 4
) -> np.ndarray:
    """Devolve a densidade do olhar normalizada em ``[0, 1]``, com o tamanho do ecrã."""
    larg_r, alt_r = max(1, largura // fator_reducao), max(1, altura // fator_reducao)
    pts = np.asarray(pontos, dtype=np.float64).reshape(-1, 2)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) == 0:
        return np.zeros((altura, largura), dtype=np.float32)

    histograma, _, _ = np.histogram2d(
        pts[:, 1] / fator_reducao, pts[:, 0] / fator_reducao, bins=(alt_r, larg_r), range=((0, alt_r), (0, larg_r))
    )
    sigma = sigma_relativo * float(np.hypot(larg_r, alt_r))
    densidade = gaussian_filter(histograma, sigma=sigma, mode="constant")
    maximo = densidade.max()
    if maximo > 0:
        densidade /= maximo
    return np.clip(cv2.resize(densidade.astype(np.float32), (largura, altura), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)


def gerar_mapa_calor(
    pontos: np.ndarray,
    largura: int,
    altura: int,
    fundo: np.ndarray | None = None,
    opacidade_maxima: float = 0.65,
    titulo: str | None = None,
) -> np.ndarray:
    """Cria a imagem final do mapa de calor sobreposto ao fundo."""
    densidade = calcular_densidade(pontos, largura, altura)
    cores = cv2.applyColorMap((densidade * 255).astype(np.uint8), cv2.COLORMAP_JET)

    if fundo is None:
        fundo = np.full((altura, largura, 3), 40, dtype=np.uint8)
    elif fundo.shape[:2] != (altura, largura):
        fundo = cv2.resize(fundo, (largura, altura))

    alfa = (opacidade_maxima * np.clip(densidade * 1.6, 0.0, 1.0))[..., None]
    resultado = (fundo.astype(np.float32) * (1.0 - alfa) + cores.astype(np.float32) * alfa).astype(np.uint8)
    _desenhar_legenda(resultado, titulo)
    return resultado


def _desenhar_legenda(imagem: np.ndarray, titulo: str | None) -> None:
    """Desenha uma barra de cores (menos → mais tempo) e um título no canto inferior direito."""
    altura, largura = imagem.shape[:2]
    larg_barra, alt_barra = 260, 18
    x0, y0 = largura - larg_barra - 40, altura - 70
    gradiente = np.tile(np.linspace(0, 255, larg_barra, dtype=np.uint8), (alt_barra, 1))
    barra = cv2.applyColorMap(gradiente, cv2.COLORMAP_JET)
    cv2.rectangle(imagem, (x0 - 16, y0 - 50), (x0 + larg_barra + 16, y0 + alt_barra + 34), (25, 25, 25), -1)
    imagem[y0 : y0 + alt_barra, x0 : x0 + larg_barra] = barra
    escrever_texto(imagem, "menos tempo", (x0, y0 + alt_barra + 6), 16, COR_TEXTO)
    escrever_texto(imagem, "mais tempo", (x0 + larg_barra, y0 + alt_barra + 6), 16, COR_TEXTO, "direita")
    if titulo:
        escrever_texto(imagem, titulo, (x0 + larg_barra // 2, y0 - 40), 18, COR_TEXTO, "centro")


def guardar_resultados(
    imagem: np.ndarray, pontos: list[tuple[float, float, float]], pasta: Path, prefixo: str
) -> tuple[Path, Path]:
    """Guarda o mapa em PNG e os pontos ``(t, x, y)`` em CSV; devolve os caminhos."""
    pasta.mkdir(parents=True, exist_ok=True)
    caminho_png = pasta / f"{prefixo}.png"
    caminho_csv = pasta / f"{prefixo}.csv"
    ok, codificada = cv2.imencode(".png", imagem)
    if not ok:
        raise OSError("Falha ao codificar a imagem PNG.")
    codificada.tofile(str(caminho_png))  # suporta caminhos com acentos no Windows
    with caminho_csv.open("w", newline="", encoding="utf-8") as ficheiro:
        escritor = csv.writer(ficheiro)
        escritor.writerow(["tempo_s", "x_px", "y_px"])
        escritor.writerows((f"{t:.3f}", f"{x:.1f}", f"{y:.1f}") for t, x, y in pontos)
    return caminho_png, caminho_csv
