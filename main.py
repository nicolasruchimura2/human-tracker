"""Rastreador corporal e de movimento por webcam."""

from __future__ import annotations

import os

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import argparse
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor

for fluxo in (sys.stdout, sys.stderr):
    if hasattr(fluxo, "reconfigure"):
        fluxo.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np

from src.camara_assincrona import CamaraAssincrona
from src.detetor_movimento import DetetorMovimento, desenhar_movimento
from src.detetor_pessoas import DetetorPessoas, RastreadorPessoas, desenhar_pessoas, fundir_deteccoes
from src.rastreador_corporal import DetetorPose, caixa_pose, desenhar_poses
from src.utilitarios import (
    Camara,
    ErroCamara,
    destruir_janela,
    e_tecla_saida,
    janela_fechada,
    ler_tecla,
    obter_resolucao_ecra,
)

registo = logging.getLogger("human_tracker")
NOME_JANELA = "Human Movement Tracker"

# Perfil de qualidade → (detetor de pessoas, modelo de pose). Tempos medidos num
# portátil de 8 núcleos, por fotograma, com os dois modelos a correr em paralelo.
PERFIS_QUALIDADE: dict[str, tuple[str, str]] = {
    "rapida": ("lite0", "lite"),  # ~50 ms; pose com mais tremor
    "equilibrada": ("lite0", "full"),  # ~55 ms; pose ~25 % mais estável que a lite
    "precisa": ("lite2", "heavy"),  # ~140 ms; mais pessoas distantes e pose mais exata
}


def desenhar_estado(imagem: np.ndarray, humano: bool, movimento: bool) -> None:
    """Desenha etiquetas fixas sem contagens, confiança ou IDs."""
    altura, largura = imagem.shape[:2]
    escala = max(0.7, min(largura, altura) / 720.0)
    tamanho = max(1, int(1.0 * escala))
    espessura = max(2, int(2 * escala))
    x = int(20 * escala)
    if humano:
        cv2.putText(
            imagem,
            "human",
            (x, int(42 * escala)),
            cv2.FONT_HERSHEY_SIMPLEX,
            tamanho,
            (70, 220, 100),
            espessura,
            cv2.LINE_AA,
        )
    if movimento:
        cv2.putText(
            imagem,
            "movement",
            (x, int(82 * escala)),
            cv2.FONT_HERSHEY_SIMPLEX,
            tamanho,
            (0, 0, 255),
            espessura,
            cv2.LINE_AA,
        )
    cv2.putText(
        imagem,
        "ESC/Q: sair   E: espelhar   B: caixas",
        (x, altura - int(18 * escala)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.5, 0.65 * escala),
        (235, 235, 235),
        max(1, espessura - 1),
        cv2.LINE_AA,
    )


class Aplicacao:
    """Executa deteção de pessoas, pose corporal e movimento em tempo real.

    Em cada fotograma, o detetor de pessoas e o modelo de pose correm em paralelo
    (duas threads; o MediaPipe liberta o GIL durante a inferência) enquanto a
    thread principal calcula o movimento. A câmara é lida noutra thread, para que
    se processe sempre o fotograma mais recente.
    """

    def __init__(self, indice_camara: int | None, espelhar: bool = True, qualidade: str = "equilibrada") -> None:
        self.indice_camara = indice_camara
        self.espelhar = espelhar
        self.modelo_pessoas, self.modelo_pose = PERFIS_QUALIDADE[qualidade]
        self.qualidade = qualidade

    def executar(self) -> None:
        registo.info(
            "Qualidade '%s': detetor %s + pose %s.", self.qualidade, self.modelo_pessoas, self.modelo_pose
        )
        detetor_pessoas = DetetorPessoas(modelo=self.modelo_pessoas)
        detetor_pose: DetetorPose | None = None
        executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="inferencia")
        try:
            detetor_pose = DetetorPose(modelo=self.modelo_pose)
            with CamaraAssincrona(Camara(self.indice_camara)) as camara:
                self._ciclo(camara, detetor_pessoas, detetor_pose, executor)
        finally:
            executor.shutdown(wait=True)
            if detetor_pose is not None:
                detetor_pose.fechar()
            detetor_pessoas.fechar()
            destruir_janela(NOME_JANELA)

    def _ciclo(
        self,
        camara: CamaraAssincrona,
        detetor_pessoas: DetetorPessoas,
        detetor_pose: DetetorPose,
        executor: ThreadPoolExecutor,
    ) -> None:
        rastreador_pessoas = RastreadorPessoas()
        detetor_movimento = DetetorMovimento()
        mostrar_caixas = True
        nome = NOME_JANELA
        cv2.namedWindow(nome, cv2.WINDOW_NORMAL)
        primeiro = camara.ler()
        altura, largura = primeiro.shape[:2]
        largura_ecra, altura_ecra = obter_resolucao_ecra()
        escala = min(0.85 * largura_ecra / largura, 0.85 * altura_ecra / altura)
        cv2.resizeWindow(nome, int(largura * escala), int(altura * escala))

        fotogramas, inicio_medida = 0, time.monotonic()
        while True:
            fotograma = camara.ler()
            instante = time.monotonic()
            if self.espelhar:
                fotograma = cv2.flip(fotograma, 1)

            futuro_pessoas = executor.submit(detetor_pessoas.detetar, fotograma)
            futuro_poses = executor.submit(detetor_pose.detetar, fotograma, instante)
            regioes_movimento = detetor_movimento.atualizar(fotograma)
            deteccoes = futuro_pessoas.result()
            poses = futuro_poses.result()

            # Quem só foi encontrado pela pose também conta como pessoa.
            caixas = [c for c in (caixa_pose(p, largura, altura) for p in poses) if c is not None]
            pessoas = rastreador_pessoas.atualizar(fundir_deteccoes(deteccoes, caixas))

            desenhar_pessoas(fotograma, pessoas, mostrar_caixas)
            desenhar_poses(fotograma, poses)
            desenhar_movimento(fotograma, regioes_movimento)
            desenhar_estado(fotograma, bool(pessoas or poses), bool(regioes_movimento))

            cv2.imshow(nome, fotograma)
            tecla = ler_tecla(1)
            if e_tecla_saida(tecla) or janela_fechada(nome):
                break
            if tecla in (ord("e"), ord("E")):
                self.espelhar = not self.espelhar
                rastreador_pessoas.reiniciar()
                detetor_movimento.reiniciar()
                detetor_pose.reiniciar_suavizacao()
            elif tecla in (ord("b"), ord("B")):
                mostrar_caixas = not mostrar_caixas

            fotogramas += 1
            decorrido = time.monotonic() - inicio_medida
            if decorrido >= 5.0:
                registo.debug(
                    "%.1f fps · %d fotogramas antigos descartados pela câmara",
                    fotogramas / decorrido,
                    camara.fotogramas_descartados,
                )
                fotogramas, inicio_medida = 0, time.monotonic()


def criar_argumentos() -> argparse.ArgumentParser:
    analisador = argparse.ArgumentParser(description="Deteta pessoas, articulações e movimento pela webcam.")
    analisador.add_argument("--camara", type=int, default=None, help="índice da webcam; por omissão, deteção automática")
    analisador.add_argument("--sem-espelho", action="store_true", help="não espelhar a imagem da webcam")
    analisador.add_argument(
        "--qualidade",
        choices=list(PERFIS_QUALIDADE),
        default="equilibrada",
        help="rapida: mais fps · equilibrada (omissão): pose mais estável · precisa: modelos maiores, menos fps",
    )
    analisador.add_argument("--detalhe", action="store_true", help="mostrar mensagens de depuração (inclui fps)")
    return analisador


def main() -> int:
    argumentos = criar_argumentos().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if argumentos.detalhe else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        Aplicacao(argumentos.camara, espelhar=not argumentos.sem_espelho, qualidade=argumentos.qualidade).executar()
    except KeyboardInterrupt:
        print("\nRastreamento interrompido.")
    except (ErroCamara, RuntimeError) as erro:
        registo.error("%s", erro)
        return 1
    finally:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
