"""Catálogo e transferência verificada dos modelos (e dos dados de avaliação).

Cada recurso tem um URL com **versão fixa** e o **SHA-256** do ficheiro final. Assim:

* o programa usa sempre exatamente os modelos com que foi testado e medido;
* um ficheiro corrompido ou truncado é detetado e transferido de novo;
* a transferência é atómica (ficheiro temporário + ``os.replace``) e tenta os
  espelhos por ordem se o servidor principal falhar.

Os modelos ONNX do OpenMMLab vêm num ``.zip`` (formato do mmdeploy); só o
``end2end.onnx`` é extraído.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tempfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

registo = logging.getLogger(__name__)

RAIZ_PROJETO = Path(__file__).resolve().parent.parent
PASTA_MODELOS = Path(os.environ.get("HUMAN_TRACKER_MODELOS", RAIZ_PROJETO / "modelos"))
PASTA_DADOS = Path(os.environ.get("HUMAN_TRACKER_DADOS", RAIZ_PROJETO / "dados"))


class ErroModelo(RuntimeError):
    """O recurso não pôde ser obtido ou não passou na verificação de integridade."""


@dataclass(frozen=True)
class RecursoRemoto:
    """Um ficheiro transferível com integridade verificável.

    Attributes:
        nome: identificador usado na linha de comandos (ex.: ``"rtmpose-s"``).
        descricao: texto para as mensagens.
        ficheiro: nome do ficheiro final na pasta de destino.
        url: endereço principal (com versão fixa).
        sha256: SHA-256 do ficheiro **final** (depois de extraído, se vier num zip).
        membro_zip: se definido, o URL é um zip e extrai-se o membro que termina com este nome.
        espelhos: URLs alternativos, tentados por ordem.
        licenca: licença do recurso, para a documentação.
    """

    nome: str
    descricao: str
    ficheiro: str
    url: str
    sha256: str
    membro_zip: str | None = None
    espelhos: tuple[str, ...] = ()
    licenca: str = ""


_MP = "https://storage.googleapis.com/mediapipe-models"
_OPENMMLAB = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk"
_HF = "https://huggingface.co/Tau-J/RTMPose/resolve/main/rtmposev1/onnx_sdk"
_OPENCV = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data"


def _openmmlab(nome: str, descricao: str, ficheiro: str, pacote: str, sha256: str) -> RecursoRemoto:
    return RecursoRemoto(
        nome=nome,
        descricao=descricao,
        ficheiro=ficheiro,
        url=f"{_OPENMMLAB}/{pacote}.zip",
        espelhos=(f"{_HF}/{pacote}.zip",),
        membro_zip="end2end.onnx",
        sha256=sha256,
        licenca="Apache-2.0 (OpenMMLab)",
    )


MODELOS: dict[str, RecursoRemoto] = {
    m.nome: m
    for m in (
        RecursoRemoto(
            "efficientdet-lite0",
            "EfficientDet-Lite0 int8 (~4,6 MB)",
            "efficientdet_lite0.tflite",
            f"{_MP}/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite",
            "0720bf247bd76e6594ea28fa9c6f7c5242be774818997dbbeffc4da460c723bb",
            licenca="Apache-2.0 (Google)",
        ),
        RecursoRemoto(
            "efficientdet-lite2",
            "EfficientDet-Lite2 int8 (~7,5 MB)",
            "efficientdet_lite2.tflite",
            f"{_MP}/object_detector/efficientdet_lite2/int8/1/efficientdet_lite2.tflite",
            "b3f50554cb0ea559e90328845f7d9ba4d13c8bff372914d24e06bc8bb72fa896",
            licenca="Apache-2.0 (Google)",
        ),
        RecursoRemoto(
            "mediapipe-lite",
            "MediaPipe PoseLandmarker Lite (~5,8 MB)",
            "pose_landmarker_lite.task",
            f"{_MP}/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
            "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
            licenca="Apache-2.0 (Google)",
        ),
        RecursoRemoto(
            "mediapipe-full",
            "MediaPipe PoseLandmarker Full (~9,4 MB)",
            "pose_landmarker_full.task",
            f"{_MP}/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
            "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1",
            licenca="Apache-2.0 (Google)",
        ),
        RecursoRemoto(
            "mediapipe-heavy",
            "MediaPipe PoseLandmarker Heavy (~31 MB)",
            "pose_landmarker_heavy.task",
            f"{_MP}/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
            "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b",
            licenca="Apache-2.0 (Google)",
        ),
        _openmmlab(
            "yolox-tiny",
            "YOLOX-tiny Human-Art, 416x416 (~19 MB)",
            "yolox_tiny_humanart_416.onnx",
            "yolox_tiny_8xb8-300e_humanart-6f3252f9",
            "ceb11c07298f95c50d7c5abeb906d03340c85f23aa79e3e66966e7fb6c307250",
        ),
        _openmmlab(
            "yolox-m",
            "YOLOX-m Human-Art, 640x640 (~94 MB)",
            "yolox_m_humanart_640.onnx",
            "yolox_m_8xb8-300e_humanart-c2c7a14a",
            "3dea6513388889f0fff4b77bf7a26013600321b9eb9ceb0e9a400a82572f5f23",
        ),
        _openmmlab(
            "rtmpose-s",
            "RTMPose-s Body7, 256x192 (~20 MB)",
            "rtmpose_s_body7_256x192.onnx",
            "rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504",
            "9aeb635b83f86aea45cf45d85798f7eba1a162de8e0d721c44e54fe5eebaf47d",
        ),
        _openmmlab(
            "rtmpose-m",
            "RTMPose-m Body7, 256x192 (~51 MB)",
            "rtmpose_m_body7_256x192.onnx",
            "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504",
            "5c0a4bf67953e6d2ac43ce15e77dc9d5d354ae18430a47d2c5963a7bc5683e3c",
        ),
    )
}

# Material de avaliação (amostras públicas do OpenCV), usado por human_tracker.avaliacao.
DADOS_AVALIACAO: dict[str, RecursoRemoto] = {
    r.nome: r
    for r in (
        RecursoRemoto(
            "video-peoes",
            "vídeo de peões vtest.avi (amostra do OpenCV, ~8 MB)",
            "vtest.avi",
            f"{_OPENCV}/vtest.avi",
            "45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf",
            licenca="amostra do OpenCV (Apache-2.0)",
        ),
        RecursoRemoto(
            "imagem-pessoa",
            "imagem messi5.jpg (amostra do OpenCV)",
            "messi5.jpg",
            f"{_OPENCV}/messi5.jpg",
            "1d570e49654e84c7a943918537bd9e5e1ef82920152e147c834006e235be97c9",
            licenca="amostra do OpenCV (Apache-2.0)",
        ),
    )
}


def sha256_ficheiro(caminho: Path) -> str:
    """SHA-256 em hexadecimal, lido por blocos (não carrega o ficheiro todo em memória)."""
    resumo = hashlib.sha256()
    with caminho.open("rb") as ficheiro:
        for bloco in iter(lambda: ficheiro.read(1 << 20), b""):
            resumo.update(bloco)
    return resumo.hexdigest()


def obter_recurso(nome: str) -> RecursoRemoto:
    """Procura ``nome`` no catálogo de modelos e de dados de avaliação."""
    recurso = MODELOS.get(nome) or DADOS_AVALIACAO.get(nome)
    if recurso is None:
        raise ValueError(f"Recurso desconhecido: {nome!r} (opções: {', '.join([*MODELOS, *DADOS_AVALIACAO])})")
    return recurso


def _transferir(url: str, destino: Path, descricao: str) -> None:
    """Transfere ``url`` para ``destino`` (já aberto como temporário), com progresso no registo."""
    pedido = urllib.request.Request(url, headers={"User-Agent": "human-tracker"})
    with urllib.request.urlopen(pedido, timeout=60) as resposta, destino.open("wb") as saida:
        total = int(resposta.headers.get("Content-Length") or 0)
        recebido, proximo_aviso = 0, 0.25
        for bloco in iter(lambda: resposta.read(1 << 20), b""):
            saida.write(bloco)
            recebido += len(bloco)
            if total and recebido / total >= proximo_aviso:
                registo.info("  %s: %d %%", descricao, int(100 * recebido / total))
                proximo_aviso += 0.25


def _extrair_membro(zip_caminho: Path, sufixo: str, destino: Path) -> None:
    with zipfile.ZipFile(zip_caminho) as arquivo:
        candidatos = [n for n in arquivo.namelist() if n.endswith(sufixo)]
        if len(candidatos) != 1:
            raise ErroModelo(f"O arquivo transferido não contém exatamente um '{sufixo}' ({candidatos}).")
        with arquivo.open(candidatos[0]) as origem, destino.open("wb") as saida:
            shutil.copyfileobj(origem, saida)


def garantir_recurso(recurso: RecursoRemoto | str, pasta: Path | None = None) -> Path:
    """Devolve o caminho local do recurso, transferindo-o e verificando-o se necessário.

    Um ficheiro já existente só é aceite se o SHA-256 coincidir; caso contrário é
    substituído. Se nenhum URL funcionar, levanta :class:`ErroModelo` com instruções
    para a transferência manual.
    """
    if isinstance(recurso, str):
        recurso = obter_recurso(recurso)
    pasta = pasta or (PASTA_DADOS if recurso.nome in DADOS_AVALIACAO else PASTA_MODELOS)
    caminho = pasta / recurso.ficheiro

    if caminho.exists():
        if not recurso.sha256 or sha256_ficheiro(caminho) == recurso.sha256:
            return caminho
        registo.warning("O ficheiro %s está corrompido ou desatualizado; a transferir de novo.", caminho.name)

    pasta.mkdir(parents=True, exist_ok=True)
    erros: list[str] = []
    for url in (recurso.url, *recurso.espelhos):
        registo.info("A transferir %s...", recurso.descricao)
        with tempfile.TemporaryDirectory(dir=pasta, prefix=".transferencia-") as temporaria:
            bruto = Path(temporaria) / "transferido"
            final = Path(temporaria) / "final"
            try:
                _transferir(url, bruto, recurso.descricao)
                if recurso.membro_zip:
                    _extrair_membro(bruto, recurso.membro_zip, final)
                else:
                    final = bruto
                obtido = sha256_ficheiro(final)
                if recurso.sha256 and obtido != recurso.sha256:
                    raise ErroModelo(f"SHA-256 inesperado ({obtido[:12]}… em vez de {recurso.sha256[:12]}…)")
                os.replace(final, caminho)
            except (urllib.error.URLError, OSError, TimeoutError, zipfile.BadZipFile, ErroModelo) as erro:
                registo.warning("Falhou %s: %s", url, erro)
                erros.append(f"{url}: {erro}")
                continue
        registo.info("Guardado em %s", caminho)
        return caminho

    raise ErroModelo(
        f"Não foi possível obter {recurso.descricao}. Verifique a ligação à Internet ou "
        f"transfira manualmente:\n  {recurso.url}\n"
        + (f"(extraia o '{recurso.membro_zip}' do zip) " if recurso.membro_zip else "")
        + f"para:\n  {caminho}\nDetalhes:\n  "
        + "\n  ".join(erros)
    )
