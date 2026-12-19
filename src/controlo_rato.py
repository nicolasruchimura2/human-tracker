"""Controlo do rato pelo olhar, com várias camadas de segurança ("Modo Seguro").

Mecanismos de paragem de emergência:

1. **Tecla global** ``F12`` ou ``ESC`` (Windows): lida com ``GetAsyncKeyState``,
   funciona mesmo que a janela do programa não esteja em foco.
2. **Canto do ecrã** (``pyautogui.FAILSAFE``): levar o rato físico a um canto
   interrompe tudo. O cursor comandado pelo olhar nunca chega aos cantos,
   porque é limitado a uma margem interior, pelo que só o utilizador a ativa.
3. ``Ctrl+C`` no terminal.

Outras proteções: arranque com contagem decrescente, cliques por piscadela
**desativados por omissão**, pausa global (``F9``) e zona morta para evitar
micro-movimentos.
"""

from __future__ import annotations

import ctypes
import logging

from .utilitarios import E_WINDOWS

registo = logging.getLogger(__name__)

VK_ESC = 0x1B
VK_F8 = 0x77
VK_F9 = 0x78
VK_F12 = 0x7B


class LeitorTeclasGlobais:
    """Deteta teclas premidas em qualquer janela (só no Windows; noutros sistemas devolve ``False``)."""

    def __init__(self) -> None:
        self._estado_anterior: dict[int, bool] = {}
        self._disponivel = E_WINDOWS
        if self._disponivel:
            try:
                self._user32 = ctypes.windll.user32
                for vk in (VK_ESC, VK_F8, VK_F9, VK_F12):  # descarta pressões antigas
                    self._user32.GetAsyncKeyState(vk)
            except (AttributeError, OSError):
                self._disponivel = False

    @property
    def disponivel(self) -> bool:
        """Indica se as teclas globais funcionam neste sistema."""
        return self._disponivel

    def premida(self, codigo_virtual: int) -> bool:
        """``True`` apenas no momento em que a tecla passa de solta a premida."""
        if not self._disponivel:
            return False
        em_baixo = bool(self._user32.GetAsyncKeyState(codigo_virtual) & 0x8000)
        anterior = self._estado_anterior.get(codigo_virtual, False)
        self._estado_anterior[codigo_virtual] = em_baixo
        return em_baixo and not anterior


class ControladorRato:
    """Move o cursor do sistema e faz cliques, com zona morta e limites de segurança."""

    def __init__(self, largura_ecra: int, altura_ecra: int, margem: int = 12, zona_morta: float = 10.0) -> None:
        try:
            import pyautogui
        except ImportError as erro:  # pragma: no cover
            raise RuntimeError("O módulo 'pyautogui' não está instalado. Execute: pip install -r requirements.txt") from erro
        self._pyautogui = pyautogui
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.0
        self.largura = largura_ecra
        self.altura = altura_ecra
        self.margem = margem
        self.zona_morta = zona_morta
        self._ultima_posicao: tuple[int, int] | None = None

    @property
    def excecao_failsafe(self) -> type[Exception]:
        """Classe da exceção levantada quando o rato é levado a um canto."""
        return self._pyautogui.FailSafeException

    def mover(self, x: float, y: float) -> None:
        """Move o cursor para ``(x, y)``, respeitando a margem e a zona morta."""
        xi = int(min(max(x, self.margem), self.largura - 1 - self.margem))
        yi = int(min(max(y, self.margem), self.altura - 1 - self.margem))
        if self._ultima_posicao is not None:
            dx, dy = xi - self._ultima_posicao[0], yi - self._ultima_posicao[1]
            if dx * dx + dy * dy < self.zona_morta**2:
                return
        self._pyautogui.moveTo(xi, yi)
        self._ultima_posicao = (xi, yi)

    def clicar(self) -> None:
        """Clique esquerdo na posição atual do cursor."""
        self._pyautogui.click()
        registo.info("Clique efetuado por piscadela intencional.")
