"""Pipeline de processamento por fotograma — sem interface gráfica, reutilizável e testável.

Organização das threads
-----------------------
Por fotograma correm **em paralelo** (duas threads; o MediaPipe e o ONNX Runtime
libertam o GIL durante a inferência):

* o detetor de pessoas;
* o motor de pose;
* (na thread principal) o detetor de movimento.

Com um motor *top-down* (RTMPose), a pose precisa das caixas das pessoas. Em vez de
esperar pela deteção do fotograma atual (o que somaria os dois tempos), a pose é
estimada nas **caixas previstas pelo filtro de Kalman** do rastreador. As pessoas
novas só são mostradas após 2 deteções, por isso já têm uma previsão quando a pose é
necessária; o tempo por fotograma fica ≈ max(deteção, pose) em vez da soma.

Com o MediaPipe, a pose encontra as pessoas sozinha; as caixas das poses que o
detetor não encontrou são acrescentadas às deteções (:func:`fundir_deteccoes`).
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .detetor_movimento import DetetorMovimento, RegiaoMovimento
from .detetor_pessoas import DetetorEfficientDet, DetetorPessoas, fundir_deteccoes
from .fontes import Fotograma
from .inferencia_onnx import threads_por_modelo
from .pose import MOTORES_POSE, MotorPose, PoseCorporal, caixa_pose
from .rastreador_pessoas import Pessoa, RastreadorPessoas

registo = logging.getLogger(__name__)

DETETORES = ("efficientdet-lite0", "efficientdet-lite2", "yolox-tiny", "yolox-m")


@dataclass(frozen=True)
class Perfil:
    """Combinação detetor + motor de pose."""

    detetor: str
    pose: str
    descricao: str


PERFIS: dict[str, Perfil] = {
    "rapida": Perfil("efficientdet-lite0", "mediapipe-lite", "só MediaPipe; menos exigente"),
    "equilibrada": Perfil("yolox-tiny", "rtmpose-s", "YOLOX-tiny + RTMPose-s; mais pessoas e pose mais exata"),
    "precisa": Perfil("yolox-tiny", "rtmpose-m", "YOLOX-tiny + RTMPose-m; pose mais exata, mais lento"),
}
PERFIL_OMISSAO = "equilibrada"


def criar_detetor(nome: str, dispositivo: str = "auto", threads: int | None = None) -> DetetorPessoas:
    """Cria o detetor de pessoas ``nome`` (ver :data:`DETETORES`)."""
    if nome.startswith("efficientdet-"):
        return DetetorEfficientDet(nome)
    if nome.startswith("yolox-"):
        from .detetor_yolox import DetetorYOLOX

        return DetetorYOLOX(nome, dispositivo=dispositivo, threads=threads)
    raise ValueError(f"Detetor desconhecido: {nome!r} (opções: {', '.join(DETETORES)})")


def criar_motor_pose(nome: str, dispositivo: str = "auto", threads: int | None = None, suavizar: bool = True) -> MotorPose:
    """Cria o motor de pose ``nome`` (ver :data:`MOTORES_POSE`)."""
    if nome.startswith("mediapipe-"):
        from .pose_mediapipe import DetetorPoseMediaPipe

        return DetetorPoseMediaPipe(nome, suavizar=suavizar)
    if nome.startswith("rtmpose-"):
        from .pose_rtmpose import EstimadorRTMPose

        return EstimadorRTMPose(nome, dispositivo=dispositivo, threads=threads, suavizar=suavizar)
    raise ValueError(f"Motor de pose desconhecido: {nome!r} (opções: {', '.join(MOTORES_POSE)})")


@dataclass
class ResultadoFotograma:
    """O que foi encontrado num fotograma e quanto tempo demorou cada etapa (ms)."""

    pessoas: list[Pessoa]
    poses: list[PoseCorporal]
    regioes_movimento: list[RegiaoMovimento]
    deteccoes_brutas: int = 0
    tempos_ms: dict[str, float] = field(default_factory=dict)


def _cronometrar(funcao, *argumentos):
    inicio = time.perf_counter()
    resultado = funcao(*argumentos)
    return resultado, (time.perf_counter() - inicio) * 1000.0


class Pipeline:
    """Deteção de pessoas + rastreamento + pose + movimento para cada fotograma.

    Args:
        detetor: detetor de pessoas.
        motor_pose: motor de pose.
        rastreador: rastreador de pessoas (por omissão, :class:`RastreadorPessoas`).
        detetor_movimento: detetor de movimento (``None`` para o desligar).
    """

    def __init__(
        self,
        detetor: DetetorPessoas,
        motor_pose: MotorPose,
        rastreador: RastreadorPessoas | None = None,
        detetor_movimento: DetetorMovimento | None = None,
    ) -> None:
        self.detetor = detetor
        self.motor_pose = motor_pose
        self.rastreador = rastreador or RastreadorPessoas()
        self.detetor_movimento = detetor_movimento
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="inferencia")

    @classmethod
    def criar(
        cls,
        detetor: str,
        pose: str,
        dispositivo: str = "auto",
        movimento: bool = True,
        suavizar: bool = True,
    ) -> Pipeline:
        """Constrói o pipeline a partir dos nomes dos modelos (transfere-os se necessário)."""
        threads = threads_por_modelo(2)  # os dois modelos correm em simultâneo
        registo.info("Detetor: %s · Pose: %s · Dispositivo: %s", detetor, pose, dispositivo)
        motor = criar_motor_pose(pose, dispositivo, threads, suavizar)
        try:
            det = criar_detetor(detetor, dispositivo, threads)
        except BaseException:
            motor.fechar()
            raise
        return cls(det, motor, detetor_movimento=DetetorMovimento() if movimento else None)

    def processar(self, fotograma: Fotograma) -> ResultadoFotograma:
        """Processa um fotograma (as imagens não são alteradas)."""
        inicio = time.perf_counter()
        if self.motor_pose.requer_caixas:
            alvos = self.rastreador.prever()
            futuro_pose = self._executor.submit(_cronometrar, self.motor_pose.estimar, fotograma, alvos)
        else:
            futuro_pose = self._executor.submit(_cronometrar, self.motor_pose.estimar, fotograma, None)
        futuro_pessoas = self._executor.submit(_cronometrar, self.detetor.detetar, fotograma)

        regioes, t_movimento = [], 0.0
        if self.detetor_movimento is not None:
            regioes, t_movimento = _cronometrar(self.detetor_movimento.atualizar, fotograma.bgr)
        deteccoes, t_detetor = futuro_pessoas.result()
        poses, t_pose = futuro_pose.result()
        n_brutas = len(deteccoes)

        if not self.motor_pose.requer_caixas:
            # Quem só foi encontrado pela pose também conta como pessoa.
            caixas = [c for c in (caixa_pose(p, fotograma.largura, fotograma.altura) for p in poses) if c is not None]
            deteccoes = fundir_deteccoes(deteccoes, caixas)
        pessoas = self.rastreador.atualizar(deteccoes)
        if self.motor_pose.requer_caixas:
            visiveis = {p.numero for p in pessoas}
            poses = [p for p in poses if p.numero in visiveis]

        return ResultadoFotograma(
            pessoas=pessoas,
            poses=poses,
            regioes_movimento=regioes,
            deteccoes_brutas=n_brutas,
            tempos_ms={
                "detetor": t_detetor,
                "pose": t_pose,
                "movimento": t_movimento,
                "total": (time.perf_counter() - inicio) * 1000.0,
            },
        )

    def reiniciar(self) -> None:
        """Esquece pessoas, fundo e histórico das poses (ex.: ao espelhar a imagem)."""
        self.rastreador.reiniciar()
        self.motor_pose.reiniciar_suavizacao()
        if self.detetor_movimento is not None:
            self.detetor_movimento.reiniciar()

    def fechar(self) -> None:
        """Termina as threads e liberta os modelos."""
        self._executor.shutdown(wait=True)
        self.motor_pose.fechar()
        self.detetor.fechar()

    def __enter__(self) -> Pipeline:
        return self

    def __exit__(self, *_: object) -> None:
        self.fechar()
