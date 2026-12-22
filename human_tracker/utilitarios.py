"""Utilitários de interface: resolução do ecrã, janelas OpenCV e teclado."""

from __future__ import annotations

import ctypes
import logging

import cv2

from .camara import E_WINDOWS

registo = logging.getLogger(__name__)

TECLA_ESC = 27
TECLA_ESPACO = 32


def ativar_consciencia_dpi() -> None:
    """Torna o processo consciente do DPI no Windows.

    Sem isto, com o dimensionamento do Windows a 125 % ou 150 %, o sistema
    devolve uma resolução "virtual" (ex.: 1536x864 em vez de 1920x1080) e a janela
    fica mal dimensionada. Noutros sistemas operativos a função não faz nada.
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
