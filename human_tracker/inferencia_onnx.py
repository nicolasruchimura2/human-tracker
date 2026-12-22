"""Criação de sessões ONNX Runtime com escolha automática do acelerador.

Por omissão (``dispositivo="auto"``) usa o melhor *execution provider* instalado:

* ``CUDAExecutionProvider`` — GPU NVIDIA (pacote ``onnxruntime-gpu``);
* ``DmlExecutionProvider`` — DirectML: qualquer GPU DirectX 12 no Windows, incluindo
  gráficas integradas AMD/Intel (pacote ``onnxruntime-directml``);
* ``CoreMLExecutionProvider`` — macOS;
* ``CPUExecutionProvider`` — sempre disponível.

O modelo é passado em memória (``bytes``) porque o caminho do projeto pode ter
caracteres não ASCII (ex.: "Área de Trabalho"), que alguns *runtimes* não aceitam.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import onnxruntime

registo = logging.getLogger(__name__)

FORNECEDORES: dict[str, str] = {
    "cuda": "CUDAExecutionProvider",
    "directml": "DmlExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "cpu": "CPUExecutionProvider",
}
DISPOSITIVOS = ("auto", *FORNECEDORES)


def _ort():
    try:
        import onnxruntime as ort
    except ImportError as erro:  # pragma: no cover - depende do ambiente
        raise RuntimeError(
            "Os modelos YOLOX/RTMPose precisam do ONNX Runtime: pip install onnxruntime "
            "(ou use --qualidade rapida, que só usa o MediaPipe)."
        ) from erro
    return ort


def escolher_fornecedores(dispositivo: str = "auto", disponiveis: list[str] | None = None) -> list[str]:
    """Lista de *execution providers* por ordem de preferência para ``dispositivo``.

    Com ``"auto"`` escolhe o primeiro acelerador disponível e acrescenta sempre o CPU
    como reserva. Com um dispositivo explícito que não esteja instalado, levanta erro.
    """
    if disponiveis is None:
        disponiveis = list(_ort().get_available_providers())
    if dispositivo == "auto":
        for nome in ("cuda", "directml", "coreml"):
            if FORNECEDORES[nome] in disponiveis:
                return [FORNECEDORES[nome], FORNECEDORES["cpu"]]
        return [FORNECEDORES["cpu"]]
    if dispositivo not in FORNECEDORES:
        raise ValueError(f"Dispositivo desconhecido: {dispositivo!r} (opções: {', '.join(DISPOSITIVOS)})")
    fornecedor = FORNECEDORES[dispositivo]
    if fornecedor not in disponiveis:
        raise RuntimeError(
            f"O acelerador '{dispositivo}' não está disponível neste ONNX Runtime "
            f"(disponíveis: {', '.join(disponiveis)})."
        )
    return [fornecedor] if dispositivo == "cpu" else [fornecedor, FORNECEDORES["cpu"]]


def threads_por_modelo(modelos_em_paralelo: int = 2) -> int:
    """Threads de CPU por sessão quando ``modelos_em_paralelo`` sessões correm ao mesmo tempo.

    Evita a sobrecarga de ter várias sessões a usar todos os núcleos em simultâneo.
    """
    return max(1, (os.cpu_count() or 2) // max(1, modelos_em_paralelo))


def criar_sessao(caminho: Path, dispositivo: str = "auto", threads: int | None = None) -> onnxruntime.InferenceSession:
    """Abre o modelo ONNX ``caminho`` no melhor dispositivo disponível."""
    ort = _ort()
    fornecedores = escolher_fornecedores(dispositivo)
    opcoes = ort.SessionOptions()
    opcoes.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opcoes.log_severity_level = 3
    if threads:
        opcoes.intra_op_num_threads = threads
    if FORNECEDORES["directml"] in fornecedores:
        # Requisitos do DirectML: sem padrões de memória e execução sequencial.
        opcoes.enable_mem_pattern = False
        opcoes.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sessao = ort.InferenceSession(caminho.read_bytes(), sess_options=opcoes, providers=fornecedores)
    registo.info("%s → %s", caminho.name, sessao.get_providers()[0].replace("ExecutionProvider", ""))
    return sessao
