"""Testes do pipeline completo com componentes simulados, das fontes e dos esqueletos."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from human_tracker.detetor_pessoas import Deteccao
from human_tracker.esqueletos import COCO_17, MEDIAPIPE_33
from human_tracker.fontes import FimDoVideo, FonteFicheiro, Fotograma, abrir_fonte, ler_imagem
from human_tracker.pipeline import Pipeline
from human_tracker.pose import PontoCorporal, PoseCorporal, SuavizadorPoses, desenhar_poses


class DetetorFalso:
    nome = "falso"

    def __init__(self, caixas):
        self.caixas = caixas
        self.fechado = False

    def detetar(self, fotograma):
        return [Deteccao(c, 0.9) for c in self.caixas]

    def fechar(self):
        self.fechado = True


class PoseTopDownFalsa:
    """Devolve uma pose no centro de cada caixa recebida, ligada ao número da pessoa."""

    nome = "topdown-falsa"
    esqueleto = COCO_17
    requer_caixas = True

    def __init__(self):
        self.alvos_recebidos = []

    def estimar(self, fotograma, alvos=None):
        self.alvos_recebidos.append(list(alvos or []))
        poses = []
        for numero, (x0, y0, x1, y1) in alvos or []:
            ponto = PontoCorporal((x0 + x1) / 2 / fotograma.largura, (y0 + y1) / 2 / fotograma.altura, 0.9)
            poses.append(PoseCorporal((ponto,) * 17, COCO_17, numero))
        return poses

    def reiniciar_suavizacao(self):
        pass

    def fechar(self):
        pass


class PoseSozinhaFalsa:
    """Motor que encontra uma pessoa que o detetor não vê (como o MediaPipe)."""

    nome = "sozinha-falsa"
    esqueleto = MEDIAPIPE_33
    requer_caixas = False

    def estimar(self, fotograma, alvos=None):
        pontos = tuple(PontoCorporal(0.8 + 0.001 * i, 0.3 + 0.01 * i, 0.9) for i in range(33))
        return [PoseCorporal(pontos)]

    def reiniciar_suavizacao(self):
        pass

    def fechar(self):
        pass


def fotogramas(n: int):
    for i in range(n):
        yield Fotograma(np.zeros((480, 640, 3), np.uint8), i / 30, i)


class PipelineTest(unittest.TestCase):
    def test_top_down_pose_uses_predicted_boxes_and_person_numbers(self) -> None:
        motor = PoseTopDownFalsa()
        with Pipeline(DetetorFalso([(100, 100, 200, 400)]), motor) as pipeline:
            resultados = [pipeline.processar(f) for f in fotogramas(4)]
        self.assertEqual(motor.alvos_recebidos[0], [])  # 1.º fotograma: ninguém confirmado ainda
        self.assertEqual(resultados[1].poses, [])  # confirmada neste fotograma; a pose chega no seguinte
        self.assertEqual([p.numero for p in resultados[3].poses], [1])
        self.assertEqual([p.numero for p in resultados[3].pessoas], [1])
        self.assertIn("total", resultados[3].tempos_ms)

    def test_bottom_up_pose_adds_people_missed_by_detector(self) -> None:
        with Pipeline(DetetorFalso([(50, 50, 150, 300)]), PoseSozinhaFalsa()) as pipeline:
            for f in fotogramas(3):
                resultado = pipeline.processar(f)
        self.assertEqual(len(resultado.pessoas), 2)
        self.assertEqual(resultado.deteccoes_brutas, 1)

    def test_close_releases_models(self) -> None:
        detetor = DetetorFalso([])
        Pipeline(detetor, PoseTopDownFalsa()).fechar()
        self.assertTrue(detetor.fechado)


class SuavizadorPorNumeroTest(unittest.TestCase):
    def test_poses_with_numbers_never_mix_even_when_they_swap_places(self) -> None:
        suavizador = SuavizadorPoses()

        def pose(x, numero):
            return PoseCorporal((PontoCorporal(x, 0.5, 1.0),) * 17, COCO_17, numero)

        for i in range(10):
            suavizador.atualizar([pose(0.2, 1), pose(0.8, 2)], i / 30)
        # As poses chegam por ordem trocada: cada uma continua com o seu filtro.
        suaves = suavizador.atualizar([pose(0.8, 2), pose(0.2, 1)], 10 / 30)
        self.assertAlmostEqual(suaves[0].pontos[0].x, 0.8, places=3)
        self.assertEqual(suaves[1].numero, 1)


class FontesTest(unittest.TestCase):
    def test_video_file_gives_every_frame_with_video_time(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vídeo-") as pasta:  # caminho não ASCII de propósito
            caminho = Path(pasta) / "teste.avi"
            escritor = cv2.VideoWriter(str(caminho), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (64, 48))
            for i in range(5):
                escritor.write(np.full((48, 64, 3), i * 40, np.uint8))
            escritor.release()
            fonte = abrir_fonte(str(caminho))
            self.assertIsInstance(fonte, FonteFicheiro)
            instantes = []
            with self.assertRaises(FimDoVideo):
                while True:
                    instantes.append(fonte.ler()[1])
            fonte.fechar()
        self.assertEqual(len(instantes), 5)
        np.testing.assert_allclose(instantes, [i / 25.0 for i in range(5)])

    def test_read_image_with_non_ascii_path(self) -> None:
        with tempfile.TemporaryDirectory(prefix="Área-") as pasta:
            caminho = Path(pasta) / "imagem ç.png"
            ok, dados = cv2.imencode(".png", np.full((10, 12, 3), 200, np.uint8))
            caminho.write_bytes(dados.tobytes())
            self.assertEqual(ler_imagem(caminho).shape, (10, 12, 3))

    def test_rgb_is_computed_once(self) -> None:
        f = Fotograma(np.zeros((4, 4, 3), np.uint8), 0.0)
        self.assertIs(f.rgb, f.rgb)


class EsqueletosTest(unittest.TestCase):
    def test_mediapipe_connections_match_installed_library(self) -> None:
        try:
            from mediapipe.tasks.python import vision
        except ImportError:  # pragma: no cover
            self.skipTest("MediaPipe não instalado")
        oficial = tuple((c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS)
        self.assertEqual(MEDIAPIPE_33.ligacoes, oficial)

    def test_skeleton_indices_are_valid(self) -> None:
        for esqueleto in (MEDIAPIPE_33, COCO_17):
            indices = [i for par in esqueleto.ligacoes for i in par] + list(esqueleto.indices_corpo)
            self.assertTrue(all(0 <= i < esqueleto.n_pontos for i in indices))
            self.assertEqual(len(esqueleto.indices_corpo), 12)

    def test_draws_coco_skeleton(self) -> None:
        pontos = tuple(PontoCorporal(0.3 + 0.02 * i, 0.2 + 0.03 * i, 0.9) for i in range(17))
        imagem = np.zeros((240, 320, 3), np.uint8)
        desenhar_poses(imagem, [PoseCorporal(pontos, COCO_17)])
        self.assertGreater(int(imagem.sum()), 0)


if __name__ == "__main__":
    unittest.main()
