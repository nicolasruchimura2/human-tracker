"""Avaliação reproduzível dos perfis: ``python -m human_tracker.avaliacao``.

Mede, para cada combinação detetor + pose, com material público e fixo (amostras do
OpenCV, transferidas e verificadas por SHA-256 para ``dados/``):

* **Velocidade** — tempo por fotograma (mediana e percentil 95) no vídeo de peões
  ``vtest.avi`` (768×576), com o pipeline completo (pessoas + pose + movimento).
* **Pessoas por fotograma** — pessoas mostradas depois do rastreamento, e poses.
* **Identidades mostradas** — quantas pessoas diferentes chegaram a ser mostradas no
  vídeo. Sem anotações de referência, não é uma medida de precisão por si só: sobe
  quando o detetor encontra mais pessoas reais e também quando uma identidade se parte.
* **Tempo com poucas pessoas** — tempo por fotograma na imagem ``messi5.jpg`` (548×342:
  um jogador em primeiro plano e 1–2 espectadores detetados), mais próxima do uso
  típico de webcam do que o vídeo de peões, que tem ~6 pessoas por fotograma.
* **Tremor das articulações** — a imagem ``messi5.jpg`` (uma pessoa parada) é
  repetida 60 vezes com ruído de sensor gaussiano (σ = 4); mede-se a deslocação média,
  em píxeis, das 12 articulações do corpo comuns aos dois esqueletos (ombros,
  cotovelos, pulsos, ancas, joelhos, tornozelos) entre fotogramas seguidos, com e sem
  o filtro One Euro. Numa pessoa parada, o valor ideal é 0.

As medições de precisão absoluta (AP no COCO) não são refeitas aqui: exigiriam o
conjunto de validação COCO; ver ``docs/AVALIACAO.md`` para os valores publicados.
"""

from __future__ import annotations

import argparse
import logging
import os
import platform
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import __version__
from .fontes import FimDoVideo, FonteFicheiro, Fotograma, ler_imagem
from .modelos import garantir_recurso
from .pipeline import PERFIS, Pipeline

registo = logging.getLogger(__name__)


@dataclass
class ResultadoAvaliacao:
    nome: str
    detetor: str
    pose: str
    ms_mediana: float
    ms_p95: float
    pessoas_por_fotograma: float
    poses_por_fotograma: float
    identidades: int
    ms_uma_pessoa: float
    tremor_bruto_px: float
    tremor_filtrado_px: float
    articulacoes_visiveis: float


def _percentil(valores: list[float], p: float) -> float:
    return float(np.percentile(np.asarray(valores), p)) if valores else float("nan")


def medir_video(detetor: str, pose: str, video: Path, max_fotogramas: int, dispositivo: str) -> dict[str, float]:
    """Velocidade, pessoas/poses por fotograma e identidades mostradas no vídeo."""
    fonte = FonteFicheiro(video, max_fotogramas=max_fotogramas)
    tempos, pessoas, poses = [], [], []
    with Pipeline.criar(detetor, pose, dispositivo) as pipeline:
        indice = 0
        while True:
            try:
                imagem, instante = fonte.ler()
            except FimDoVideo:
                break
            resultado = pipeline.processar(Fotograma(imagem, instante, indice))
            indice += 1
            tempos.append(resultado.tempos_ms["total"])
            pessoas.append(len(resultado.pessoas))
            poses.append(len(resultado.poses))
        identidades = pipeline.rastreador.identidades_confirmadas
    fonte.fechar()
    aquecidos = tempos[5:] or tempos  # os primeiros fotogramas incluem a inicialização
    return {
        "ms_mediana": statistics.median(aquecidos),
        "ms_p95": _percentil(aquecidos, 95),
        "pessoas": float(np.mean(pessoas)),
        "poses": float(np.mean(poses)),
        "identidades": identidades,
    }


def medir_tremor(
    detetor: str, pose: str, imagem: np.ndarray, suavizar: bool, dispositivo: str, n: int = 60, sigma: float = 4.0
) -> tuple[float, float, float]:
    """Tremor médio (px/fotograma) das 12 articulações, nº médio de articulações visíveis e ms/fotograma."""
    gerador = np.random.default_rng(0)
    altura, largura = imagem.shape[:2]
    anteriores: dict[int, np.ndarray] = {}
    deslocacoes: list[float] = []
    visiveis: list[int] = []
    tempos: list[float] = []
    with Pipeline.criar(detetor, pose, dispositivo, movimento=False, suavizar=suavizar) as pipeline:
        for i in range(n):
            ruido = gerador.normal(0.0, sigma, imagem.shape)
            com_ruido = np.clip(imagem.astype(np.float32) + ruido, 0, 255).astype(np.uint8)
            resultado = pipeline.processar(Fotograma(com_ruido, i / 30.0, i))
            if i >= 10:
                tempos.append(resultado.tempos_ms["total"])
            if not resultado.poses:
                continue
            # A pessoa principal é a pose com o maior tronco.
            principal = max(
                resultado.poses,
                key=lambda p: float(np.ptp([p.pontos[k].y for k in p.esqueleto.indices_corpo])),
            )
            indices = principal.esqueleto.indices_corpo
            pontos = np.array([[principal.pontos[k].x * largura, principal.pontos[k].y * altura] for k in indices])
            vis = np.array([principal.pontos[k].visibilidade >= 0.5 for k in indices])
            if i >= 10:
                visiveis.append(int(vis.sum()))
                for j in np.flatnonzero(vis):
                    if j in anteriores:
                        deslocacoes.append(float(np.linalg.norm(pontos[j] - anteriores[j])))
            anteriores = {int(j): pontos[j] for j in np.flatnonzero(vis)}
    return (
        float(np.mean(deslocacoes)) if deslocacoes else float("nan"),
        float(np.mean(visiveis)) if visiveis else 0.0,
        statistics.median(tempos),
    )


def avaliar(nome: str, detetor: str, pose: str, max_fotogramas: int = 200, dispositivo: str = "auto") -> ResultadoAvaliacao:
    """Avalia uma combinação detetor + pose."""
    video = garantir_recurso("video-peoes")
    imagem = ler_imagem(garantir_recurso("imagem-pessoa"))
    registo.info("A avaliar %s (%s + %s)...", nome, detetor, pose)
    v = medir_video(detetor, pose, video, max_fotogramas, dispositivo)
    bruto, _, _ = medir_tremor(detetor, pose, imagem, suavizar=False, dispositivo=dispositivo)
    filtrado, articulacoes, ms_uma = medir_tremor(detetor, pose, imagem, suavizar=True, dispositivo=dispositivo)
    return ResultadoAvaliacao(
        nome, detetor, pose, v["ms_mediana"], v["ms_p95"], v["pessoas"], v["poses"], int(v["identidades"]), ms_uma, bruto, filtrado, articulacoes
    )


def descrever_maquina() -> str:
    try:
        import onnxruntime as ort

        ort_txt = f"ONNX Runtime {ort.__version__} ({', '.join(p.replace('ExecutionProvider', '') for p in ort.get_available_providers())})"
    except ImportError:
        ort_txt = "ONNX Runtime não instalado"
    return (
        f"{platform.processor() or platform.machine()} · {os.cpu_count()} núcleos lógicos · "
        f"{platform.system()} {platform.release()} · Python {platform.python_version()} · {ort_txt}"
    )


def tabela_markdown(resultados: list[ResultadoAvaliacao]) -> str:
    cabecalho = (
        "| Perfil | Detetor | Pose | Vídeo: ms/fotograma (mediana · p95) | Pessoas/fotograma | Poses/fotograma "
        "| Identidades mostradas | Imagem (poucas pessoas): ms/fotograma (fps) | Tremor bruto (px) | Tremor filtrado (px) "
        "| Articulações visíveis (de 12) |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    linhas = [
        f"| `{r.nome}` | {r.detetor} | {r.pose} | {r.ms_mediana:.0f} · {r.ms_p95:.0f} "
        f"| {r.pessoas_por_fotograma:.2f} | {r.poses_por_fotograma:.2f} | {r.identidades} "
        f"| {r.ms_uma_pessoa:.0f} ({1000 / r.ms_uma_pessoa:.0f}) "
        f"| {r.tremor_bruto_px:.2f} | {r.tremor_filtrado_px:.2f} | {r.articulacoes_visiveis:.1f} |"
        for r in resultados
    ]
    return cabecalho + "\n".join(linhas)


def main(argv: list[str] | None = None) -> int:
    for fluxo in (sys.stdout, sys.stderr):
        if hasattr(fluxo, "reconfigure"):
            fluxo.reconfigure(encoding="utf-8", errors="replace")
    analisador = argparse.ArgumentParser(prog="python -m human_tracker.avaliacao", description=__doc__.splitlines()[0])
    analisador.add_argument("--perfis", nargs="+", choices=list(PERFIS), default=list(PERFIS))
    analisador.add_argument(
        "--combinacao", nargs=2, action="append", metavar=("DETETOR", "POSE"), default=[], help="avaliar também uma combinação livre"
    )
    analisador.add_argument("--fotogramas", type=int, default=200, help="fotogramas do vídeo a processar (omissão: 200)")
    analisador.add_argument("--dispositivo", default="auto")
    analisador.add_argument("--saida", type=Path, help="gravar a tabela Markdown neste ficheiro")
    argumentos = analisador.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")

    alvos = [(nome, PERFIS[nome].detetor, PERFIS[nome].pose) for nome in argumentos.perfis]
    alvos += [(f"{d}+{p}", d, p) for d, p in argumentos.combinacao]
    resultados = [avaliar(nome, d, p, argumentos.fotogramas, argumentos.dispositivo) for nome, d, p in alvos]

    texto = (
        f"Human Tracker {__version__} · {descrever_maquina()}\n\n"
        f"Vídeo: vtest.avi ({argumentos.fotogramas} fotogramas) · tremor: messi5.jpg ×60, ruído σ=4\n\n"
        + tabela_markdown(resultados)
        + "\n"
    )
    print(texto)
    if argumentos.saida:
        argumentos.saida.write_text(texto, encoding="utf-8")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    sys.exit(main())
