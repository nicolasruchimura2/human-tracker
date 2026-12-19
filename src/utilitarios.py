"""Utilitários partilhados: resolução do ecrã, câmara, janelas OpenCV e texto Unicode.

O OpenCV só desenha texto ASCII com ``cv2.putText`` (as fontes Hershey não têm
acentos), pelo que todo o texto da interface é desenhado com o Pillow, numa
pequena região de interesse (ROI) da imagem, para manter o custo por fotograma baixo.
"""

from __future__ import annotations

import ctypes
import logging
import os
import platform
import time
from functools import lru_cache
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

registo = logging.getLogger(__name__)

TECLA_ESC = 27
TECLA_ENTER = 13
TECLA_ESPACO = 32

COR_TEXTO = (235, 235, 235)
COR_TEXTO_SECUNDARIO = (170, 170, 170)
COR_SUCESSO = (90, 210, 90)
COR_ERRO = (80, 80, 235)
COR_AVISO = (60, 190, 240)

E_WINDOWS = platform.system() == "Windows"

Alinhamento = Literal["esquerda", "centro", "direita"]


class ErroCamara(RuntimeError):
    """Erro levantado quando a câmara não pode ser aberta ou deixa de responder."""


# --------------------------------------------------------------------------- #
# Ecrã
# --------------------------------------------------------------------------- #
def ativar_consciencia_dpi() -> None:
    """Torna o processo consciente do DPI no Windows.

    Sem isto, com o dimensionamento do Windows a 125 % ou 150 %, o sistema
    devolve uma resolução "virtual" (ex.: 1536x864 em vez de 1920x1080) e as
    coordenadas do rato e das janelas ficam desalinhadas. Noutros sistemas
    operativos a função não faz nada.
    """
    if not E_WINDOWS:
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # Per-monitor DPI aware
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            registo.debug("Não foi possível ativar a consciência de DPI.")


def obter_resolucao_ecra() -> tuple[int, int]:
    """Devolve a resolução ``(largura, altura)`` do ecrã principal, em píxeis físicos.

    Ordem de tentativa: ``ctypes`` (Windows) → ``tkinter`` (qualquer sistema)
    → valor por omissão 1920x1080, com aviso no registo.
    """
    if E_WINDOWS:
        try:
            ativar_consciencia_dpi()
            user32 = ctypes.windll.user32
            largura, altura = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
            if largura > 0 and altura > 0:
                return int(largura), int(altura)
        except (AttributeError, OSError) as erro:
            registo.debug("ctypes falhou ao ler a resolução: %s", erro)

    try:
        import tkinter

        raiz = tkinter.Tk()
        raiz.withdraw()
        largura, altura = raiz.winfo_screenwidth(), raiz.winfo_screenheight()
        raiz.destroy()
        if largura > 0 and altura > 0:
            return int(largura), int(altura)
    except Exception as erro:  # noqa: BLE001 - tkinter pode faltar ou não haver ambiente gráfico
        registo.debug("tkinter falhou ao ler a resolução: %s", erro)

    registo.warning("Não foi possível detetar a resolução do ecrã; a usar 1920x1080.")
    return 1920, 1080


# --------------------------------------------------------------------------- #
# Câmara
# --------------------------------------------------------------------------- #
class Camara:
    """Envolve ``cv2.VideoCapture`` com abertura robusta e mensagens amigáveis.

    Se ``indice`` for ``None``, experimenta as câmaras 0 a 3. No Windows tenta
    primeiro o *backend* DirectShow (arranque mais rápido) e depois o Media Foundation.
    """

    def __init__(
        self,
        indice: int | None = None,
        largura: int = 1280,
        altura: int = 720,
        max_falhas_seguidas: int = 30,
    ) -> None:
        self._captura = self._abrir(indice, largura, altura)
        self._max_falhas = max_falhas_seguidas
        self._falhas = 0

    @staticmethod
    def _abrir(indice: int | None, largura: int, altura: int) -> cv2.VideoCapture:
        indices = [indice] if indice is not None else [0, 1, 2, 3]
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if E_WINDOWS else [cv2.CAP_ANY]

        for i in indices:
            for backend in backends:
                captura = cv2.VideoCapture(i, backend)
                if not captura.isOpened():
                    captura.release()
                    continue
                captura.set(cv2.CAP_PROP_FRAME_WIDTH, largura)
                captura.set(cv2.CAP_PROP_FRAME_HEIGHT, altura)
                captura.set(cv2.CAP_PROP_FPS, 30)
                # Algumas câmaras devolvem fotogramas vazios nos primeiros instantes.
                for _ in range(15):
                    ok, fotograma = captura.read()
                    if ok and fotograma is not None and fotograma.size > 0:
                        alt, larg = fotograma.shape[:2]
                        registo.info("Câmara %d aberta (%dx%d).", i, larg, alt)
                        return captura
                    time.sleep(0.05)
                captura.release()

        if indice is not None:
            raise ErroCamara(
                f"Não foi possível abrir a câmara n.º {indice}. Experimente outro índice "
                "(ex.: --camara 0) ou verifique se a câmara está ligada."
            )
        raise ErroCamara(
            "Nenhuma câmara encontrada. Verifique se a webcam está ligada, se não está a ser "
            "usada por outra aplicação (Teams, Zoom, navegador) e, no Windows, se o acesso está "
            "autorizado em Definições > Privacidade e segurança > Câmara."
        )

    def ler(self) -> np.ndarray:
        """Lê um fotograma BGR. Levanta ``ErroCamara`` se a câmara deixar de responder."""
        while True:
            ok, fotograma = self._captura.read()
            if ok and fotograma is not None and fotograma.size > 0:
                self._falhas = 0
                return fotograma
            self._falhas += 1
            if self._falhas >= self._max_falhas:
                raise ErroCamara(
                    "A câmara deixou de enviar imagens. Verifique se foi desligada ou se outra "
                    "aplicação passou a usá-la."
                )
            time.sleep(0.01)

    def libertar(self) -> None:
        """Liberta o dispositivo de captura."""
        if self._captura is not None:
            self._captura.release()

    def __enter__(self) -> "Camara":
        return self

    def __exit__(self, *_: object) -> None:
        self.libertar()


# --------------------------------------------------------------------------- #
# Texto Unicode
# --------------------------------------------------------------------------- #
def _fontes_candidatas() -> list[Path]:
    pasta_windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    return [
        pasta_windows / "segoeui.ttf",
        pasta_windows / "arial.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/TTF/DejaVuSans.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/Library/Fonts/Arial.ttf"),
    ]


@lru_cache(maxsize=32)
def _obter_fonte(tamanho: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Carrega (e guarda em cache) uma fonte TrueType com suporte a acentos."""
    for caminho in _fontes_candidatas():
        if caminho.exists():
            try:
                return ImageFont.truetype(str(caminho), tamanho)
            except OSError:
                continue
    try:
        return ImageFont.truetype("DejaVuSans.ttf", tamanho)
    except OSError:
        return ImageFont.load_default(size=tamanho)


def medir_texto(texto: str, tamanho: int) -> tuple[int, int]:
    """Devolve ``(largura, altura)`` em píxeis do texto desenhado com ``tamanho``."""
    esquerda, topo, direita, base = _obter_fonte(tamanho).getbbox(texto)
    return int(direita - esquerda), int(base - topo)


def escrever_texto(
    imagem: np.ndarray,
    texto: str,
    posicao: tuple[int, int],
    tamanho: int = 28,
    cor: tuple[int, int, int] = COR_TEXTO,
    alinhamento: Alinhamento = "esquerda",
    sombra: bool = True,
) -> None:
    """Desenha texto Unicode (com acentos) sobre ``imagem`` BGR, no próprio *array*.

    Args:
        imagem: imagem BGR ``uint8`` alterada no próprio sítio.
        texto: uma única linha de texto.
        posicao: ``(x, y)`` do topo do texto; ``x`` é o início, o centro ou o fim
            da linha conforme ``alinhamento``.
        tamanho: tamanho da fonte em píxeis.
        cor: cor BGR.
        alinhamento: ``"esquerda"``, ``"centro"`` ou ``"direita"``.
        sombra: desenha uma sombra preta para melhorar a legibilidade.
    """
    if not texto:
        return
    fonte = _obter_fonte(tamanho)
    _, _, direita, base = fonte.getbbox(texto)
    x, y = int(posicao[0]), int(posicao[1])
    if alinhamento == "centro":
        x -= direita // 2
    elif alinhamento == "direita":
        x -= direita

    margem = 4
    altura_img, largura_img = imagem.shape[:2]
    x0, y0 = max(0, x - margem), max(0, y - margem)
    x1, y1 = min(largura_img, x + direita + margem), min(altura_img, y + base + margem)
    if x1 <= x0 or y1 <= y0:
        return

    roi = imagem[y0:y1, x0:x1]
    pil = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    desenho = ImageDraw.Draw(pil)
    if sombra:
        desenho.text((x - x0 + 2, y - y0 + 2), texto, font=fonte, fill=(0, 0, 0))
    desenho.text((x - x0, y - y0), texto, font=fonte, fill=(cor[2], cor[1], cor[0]))
    imagem[y0:y1, x0:x1] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def escrever_linhas(
    imagem: np.ndarray,
    linhas: list[str],
    posicao: tuple[int, int],
    tamanho: int = 28,
    cor: tuple[int, int, int] = COR_TEXTO,
    alinhamento: Alinhamento = "esquerda",
    espacamento: float = 1.5,
) -> int:
    """Desenha várias linhas e devolve a coordenada ``y`` a seguir à última."""
    x, y = posicao
    passo = int(tamanho * espacamento)
    for linha in linhas:
        escrever_texto(imagem, linha, (x, y), tamanho, cor, alinhamento)
        y += passo
    return y


# --------------------------------------------------------------------------- #
# Janelas e imagens
# --------------------------------------------------------------------------- #
def criar_janela_ecra_inteiro(nome: str) -> None:
    """Cria uma janela OpenCV em ecrã inteiro e tenta mantê-la à frente das outras."""
    cv2.namedWindow(nome, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(nome, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    try:
        cv2.setWindowProperty(nome, cv2.WND_PROP_TOPMOST, 1)
    except cv2.error:
        pass


def trazer_para_frente(nome: str) -> None:
    """Tenta dar o foco à janela ``nome`` (Windows). Sem efeito se o sistema o recusar."""
    if not E_WINDOWS:
        return
    try:
        user32 = ctypes.windll.user32
        janela = user32.FindWindowW(None, nome)
        if janela:
            user32.SetForegroundWindow(janela)
    except (AttributeError, OSError):
        pass


def janela_fechada(nome: str) -> bool:
    """Indica se o utilizador fechou a janela (ex.: no botão ✕)."""
    try:
        return cv2.getWindowProperty(nome, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def destruir_janela(nome: str) -> None:
    """Fecha a janela sem levantar erro se já não existir."""
    try:
        cv2.destroyWindow(nome)
        cv2.waitKey(1)
    except cv2.error:
        pass


def ler_tecla(espera_ms: int = 1) -> int:
    """Lê uma tecla da janela OpenCV ativa; devolve -1 se nenhuma foi premida."""
    tecla = cv2.waitKey(espera_ms)
    return -1 if tecla == -1 else tecla & 0xFF


def e_tecla_saida(tecla: int) -> bool:
    """``True`` para ``ESC``, ``q`` ou ``Q`` (saída rápida)."""
    return tecla in (TECLA_ESC, ord("q"), ord("Q"))


def criar_tela(largura: int, altura: int, cor: tuple[int, int, int] = (28, 28, 30)) -> np.ndarray:
    """Cria uma imagem BGR sólida do tamanho do ecrã."""
    tela = np.empty((altura, largura, 3), dtype=np.uint8)
    tela[:] = cor
    return tela


def miniatura(fotograma: np.ndarray, largura_alvo: int, espelhar: bool = True) -> np.ndarray:
    """Reduz o fotograma da câmara para ``largura_alvo`` (efeito espelho por omissão)."""
    altura, largura = fotograma.shape[:2]
    escala = largura_alvo / float(largura)
    reduzida = cv2.resize(fotograma, (largura_alvo, max(1, int(altura * escala))))
    return cv2.flip(reduzida, 1) if espelhar else reduzida


def colar_imagem(destino: np.ndarray, origem: np.ndarray, x: int, y: int, contorno: bool = True) -> None:
    """Cola ``origem`` em ``destino`` com o canto superior esquerdo em ``(x, y)``."""
    alt_d, larg_d = destino.shape[:2]
    alt_o, larg_o = origem.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(larg_d, x + larg_o), min(alt_d, y + alt_o)
    if x1 <= x0 or y1 <= y0:
        return
    destino[y0:y1, x0:x1] = origem[y0 - y : y1 - y, x0 - x : x1 - x]
    if contorno:
        cv2.rectangle(destino, (x0, y0), (x1 - 1, y1 - 1), (90, 90, 90), 2)
