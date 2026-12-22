"""Aplicação de ecrã: janela, teclado e linha de comandos.

Exemplos::

    python main.py                                  # webcam, perfil equilibrado
    python main.py --qualidade precisa              # RTMPose-m
    python main.py --fonte video.mp4                # ficheiro de vídeo
    python main.py --pose rtmpose-m --dispositivo directml
    python main.py --descarregar-modelos todos      # prepara a utilização sem Internet
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections import deque

import cv2
import numpy as np

from . import __version__
from .camara import ErroCamara
from .detetor_movimento import desenhar_movimento
from .detetor_pessoas import desenhar_pessoas
from .fontes import FimDoVideo, Fonte, Fotograma, abrir_fonte
from .inferencia_onnx import DISPOSITIVOS
from .modelos import MODELOS, ErroModelo, garantir_recurso
from .pipeline import DETETORES, PERFIL_OMISSAO, PERFIS, Pipeline, ResultadoFotograma
from .pose import MOTORES_POSE, desenhar_poses
from .utilitarios import TECLA_ESPACO, destruir_janela, e_tecla_saida, janela_fechada, ler_tecla, obter_resolucao_ecra

registo = logging.getLogger("human_tracker")
NOME_JANELA = "Human Movement Tracker"


def desenhar_estado(imagem: np.ndarray, humano: bool, movimento: bool) -> None:
    """Desenha etiquetas fixas sem contagens, confiança ou IDs."""
    altura, largura = imagem.shape[:2]
    escala = max(0.7, min(largura, altura) / 720.0)
    tamanho = max(1, int(1.0 * escala))
    espessura = max(2, int(2 * escala))
    x = int(20 * escala)
    if humano:
        cv2.putText(imagem, "human", (x, int(42 * escala)), cv2.FONT_HERSHEY_SIMPLEX, tamanho, (70, 220, 100), espessura, cv2.LINE_AA)
    if movimento:
        cv2.putText(imagem, "movement", (x, int(82 * escala)), cv2.FONT_HERSHEY_SIMPLEX, tamanho, (0, 0, 255), espessura, cv2.LINE_AA)
    cv2.putText(
        imagem,
        "ESC/Q: sair  E: espelhar  B: caixas  F: desempenho  ESPACO: pausa",
        (x, altura - int(18 * escala)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.5, 0.6 * escala),
        (235, 235, 235),
        max(1, espessura - 1),
        cv2.LINE_AA,
    )


def desenhar_desempenho(imagem: np.ndarray, fps: float, tempos_ms: dict[str, float], descricao: str) -> None:
    """Painel opcional (tecla F) com fps, tempos por etapa e modelos em uso."""
    linhas = [f"{fps:4.1f} fps   {descricao}"] + [f"{nome}: {valor:5.1f} ms" for nome, valor in tempos_ms.items()]
    altura = imagem.shape[0]
    escala = max(0.5, altura / 1440.0)
    x0 = imagem.shape[1] - int(430 * escala * 1.6)
    y = int(30 * escala * 1.6)
    for linha in linhas:
        cv2.putText(imagem, linha, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(imagem, linha, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, escala, (255, 255, 255), 1, cv2.LINE_AA)
        y += int(26 * escala * 1.6)


class Aplicacao:
    """Mostra em tempo real as pessoas, as articulações e o movimento encontrados pelo :class:`Pipeline`."""

    def __init__(self, fonte: Fonte, pipeline: Pipeline, espelhar: bool = True) -> None:
        self.fonte = fonte
        self.pipeline = pipeline
        self.espelhar = espelhar
        self.mostrar_caixas = True
        self.mostrar_desempenho = False
        self.pausado = False
        self._descricao = f"{pipeline.detetor.nome} + {pipeline.motor_pose.nome}"

    def _preparar_janela(self, imagem: np.ndarray) -> None:
        cv2.namedWindow(NOME_JANELA, cv2.WINDOW_NORMAL)
        altura, largura = imagem.shape[:2]
        largura_ecra, altura_ecra = obter_resolucao_ecra()
        escala = min(0.85 * largura_ecra / largura, 0.85 * altura_ecra / altura)
        cv2.resizeWindow(NOME_JANELA, int(largura * escala), int(altura * escala))

    def _tratar_tecla(self, tecla: int) -> bool:
        """Aplica a tecla; devolve ``False`` para sair."""
        if e_tecla_saida(tecla) or janela_fechada(NOME_JANELA):
            return False
        if tecla in (ord("e"), ord("E")):
            self.espelhar = not self.espelhar
            self.pipeline.reiniciar()
        elif tecla in (ord("b"), ord("B")):
            self.mostrar_caixas = not self.mostrar_caixas
        elif tecla in (ord("f"), ord("F")):
            self.mostrar_desempenho = not self.mostrar_desempenho
        elif tecla == TECLA_ESPACO:
            self.pausado = not self.pausado
        return True

    def desenhar(self, imagem: np.ndarray, resultado: ResultadoFotograma, fps: float) -> None:
        desenhar_pessoas(imagem, resultado.pessoas, self.mostrar_caixas)
        desenhar_poses(imagem, resultado.poses)
        desenhar_movimento(imagem, resultado.regioes_movimento)
        desenhar_estado(imagem, bool(resultado.pessoas or resultado.poses), bool(resultado.regioes_movimento))
        if self.mostrar_desempenho:
            desenhar_desempenho(imagem, fps, resultado.tempos_ms, self._descricao)

    def executar(self) -> None:
        """Ciclo principal; termina com ESC/Q, ao fechar a janela ou no fim do vídeo."""
        janela_pronta = False
        duracoes: deque[float] = deque(maxlen=30)
        indice, ultimo_registo, anterior = 0, time.monotonic(), time.perf_counter()
        try:
            while True:
                if self.pausado:
                    if not self._tratar_tecla(ler_tecla(30)):
                        break
                    continue
                try:
                    imagem, instante = self.fonte.ler()
                except FimDoVideo:
                    registo.info("Fim do vídeo.")
                    break
                if self.espelhar:
                    imagem = cv2.flip(imagem, 1)
                resultado = self.pipeline.processar(Fotograma(imagem, instante, indice))
                indice += 1

                agora = time.perf_counter()
                duracoes.append(agora - anterior)
                anterior = agora
                fps = len(duracoes) / max(1e-6, sum(duracoes))

                self.desenhar(imagem, resultado, fps)
                if not janela_pronta:
                    self._preparar_janela(imagem)
                    janela_pronta = True
                cv2.imshow(NOME_JANELA, imagem)
                if not self._tratar_tecla(ler_tecla(1)):
                    break
                if time.monotonic() - ultimo_registo >= 5.0:
                    registo.debug("%.1f fps · %s", fps, " · ".join(f"{k} {v:.0f} ms" for k, v in resultado.tempos_ms.items()))
                    ultimo_registo = time.monotonic()
        finally:
            destruir_janela(NOME_JANELA)


def criar_argumentos() -> argparse.ArgumentParser:
    analisador = argparse.ArgumentParser(
        prog="human-tracker",
        description="Deteta pessoas, articulações e movimento pela webcam ou num ficheiro de vídeo.",
    )
    analisador.add_argument("--fonte", default=None, help="índice da webcam (0, 1, …) ou caminho de um vídeo; por omissão, a primeira webcam")
    analisador.add_argument("--camara", type=int, default=None, help=argparse.SUPPRESS)  # compatibilidade com a v1
    analisador.add_argument(
        "--qualidade",
        choices=list(PERFIS),
        default=PERFIL_OMISSAO,
        help=" · ".join(f"{nome}: {perfil.descricao}" for nome, perfil in PERFIS.items()),
    )
    analisador.add_argument("--detetor", choices=DETETORES, help="substitui o detetor de pessoas do perfil")
    analisador.add_argument("--pose", choices=MOTORES_POSE, help="substitui o motor de pose do perfil")
    analisador.add_argument("--dispositivo", choices=DISPOSITIVOS, default="auto", help="acelerador dos modelos ONNX (omissão: auto)")
    analisador.add_argument("--sem-espelho", action="store_true", help="não espelhar a imagem da webcam")
    analisador.add_argument("--sem-movimento", action="store_true", help="desligar a deteção de movimento")
    analisador.add_argument(
        "--descarregar-modelos",
        nargs="?",
        const="perfil",
        choices=["perfil", "todos"],
        help="só transferir e verificar os modelos (do perfil escolhido ou todos) e sair",
    )
    analisador.add_argument("--detalhe", action="store_true", help="mostrar mensagens de depuração (inclui fps)")
    analisador.add_argument("--versao", action="version", version=f"%(prog)s {__version__}")
    return analisador


def main(argv: list[str] | None = None) -> int:
    for fluxo in (sys.stdout, sys.stderr):
        if hasattr(fluxo, "reconfigure"):
            fluxo.reconfigure(encoding="utf-8", errors="replace")
    argumentos = criar_argumentos().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if argumentos.detalhe else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    perfil = PERFIS[argumentos.qualidade]
    detetor = argumentos.detetor or perfil.detetor
    pose = argumentos.pose or perfil.pose

    try:
        if argumentos.descarregar_modelos:
            nomes = list(MODELOS) if argumentos.descarregar_modelos == "todos" else [detetor, pose]
            for nome in nomes:
                registo.info("✓ %s", garantir_recurso(nome))
            return 0

        fonte_pedida = argumentos.fonte if argumentos.fonte is not None else argumentos.camara
        with Pipeline.criar(detetor, pose, argumentos.dispositivo, movimento=not argumentos.sem_movimento) as pipeline:
            fonte = abrir_fonte(fonte_pedida)
            try:
                registo.info("Fonte: %s", fonte.descricao)
                espelhar = fonte.e_camara and not argumentos.sem_espelho
                Aplicacao(fonte, pipeline, espelhar=espelhar).executar()
            finally:
                fonte.fechar()
    except KeyboardInterrupt:
        print("\nRastreamento interrompido.")
    except (ErroCamara, ErroModelo, RuntimeError, ValueError) as erro:
        registo.error("%s", erro)
        return 1
    finally:
        cv2.destroyAllWindows()
    return 0
