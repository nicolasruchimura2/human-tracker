"""Testes das melhorias de precisão: One Euro, suavização de poses, fusão e movimento."""

from __future__ import annotations

import threading
import time
import unittest

import cv2
import numpy as np

from human_tracker.camara import ErroCamara
from human_tracker.camara_assincrona import CamaraAssincrona
from human_tracker.detetor_movimento import DetetorMovimento, fundir_regioes
from human_tracker.detetor_pessoas import Deteccao, fundir_deteccoes
from human_tracker.modelos import MODELOS
from human_tracker.pipeline import DETETORES, PERFIS
from human_tracker.pose import MOTORES_POSE, PontoCorporal, PoseCorporal, SuavizadorPoses, caixa_pose
from human_tracker.suavizacao import FiltroUmEuro


def pose_em(cx: float, cy: float, visibilidade: float = 1.0, ruido: np.ndarray | None = None) -> PoseCorporal:
    """Pose sintética de 33 pontos à volta de ``(cx, cy)`` (coordenadas normalizadas)."""
    base = np.stack([np.linspace(-0.05, 0.05, 33), np.linspace(-0.15, 0.15, 33)], axis=1) + (cx, cy)
    if ruido is not None:
        base = base + ruido
    return PoseCorporal(tuple(PontoCorporal(float(x), float(y), visibilidade) for x, y in base))


class FiltroUmEuroTest(unittest.TestCase):
    def test_reduces_jitter_when_still(self) -> None:
        rng = np.random.default_rng(1)
        filtro = FiltroUmEuro(frequencia_corte_min=1.0, beta=0.03)
        brutos, filtrados = [], []
        for i in range(120):
            medicao = np.array([500.0, 300.0]) + rng.normal(0, 2.0, 2)
            brutos.append(medicao)
            filtrados.append(filtro.atualizar(medicao, i / 30))
        tremor = lambda v: np.linalg.norm(np.diff(np.array(v[30:]), axis=0), axis=1).mean()  # noqa: E731
        self.assertLess(tremor(filtrados), 0.35 * tremor(brutos))

    def test_follows_fast_motion_with_little_lag(self) -> None:
        filtro = FiltroUmEuro(frequencia_corte_min=1.0, beta=0.03)
        for i in range(30):  # 900 px/s
            valor = filtro.atualizar(np.array([30.0 * i]), i / 30)
        self.assertLess(abs(float(valor[0]) - 30.0 * 29), 30.0)  # menos de 1 fotograma de atraso

    def test_first_value_is_returned_unchanged(self) -> None:
        np.testing.assert_array_equal(FiltroUmEuro().atualizar(np.array([[1.0, 2.0]]), 0.0), [[1.0, 2.0]])


class SuavizadorPosesTest(unittest.TestCase):
    def test_smooths_each_person_independently(self) -> None:
        rng = np.random.default_rng(2)
        suavizador = SuavizadorPoses()
        movimento_bruto, movimento_suave = [], []
        anterior_bruto = anterior_suave = None
        for i in range(60):
            poses = [pose_em(0.25, 0.5, ruido=rng.normal(0, 0.003, (33, 2))), pose_em(0.75, 0.5, ruido=rng.normal(0, 0.003, (33, 2)))]
            suaves = suavizador.atualizar(poses, i / 30)
            bruto = np.array([[p.x, p.y] for p in poses[0].pontos])
            suave = np.array([[p.x, p.y] for p in suaves[0].pontos])
            if anterior_bruto is not None and i > 10:
                movimento_bruto.append(np.abs(bruto - anterior_bruto).mean())
                movimento_suave.append(np.abs(suave - anterior_suave).mean())
            anterior_bruto, anterior_suave = bruto, suave
            # as duas pessoas não se misturam
            self.assertLess(suaves[0].pontos[16].x, 0.5)
            self.assertGreater(suaves[1].pontos[16].x, 0.5)
        self.assertLess(np.mean(movimento_suave), 0.5 * np.mean(movimento_bruto))

    def test_new_person_far_away_is_not_blended_with_old_one(self) -> None:
        suavizador = SuavizadorPoses()
        for i in range(10):
            suavizador.atualizar([pose_em(0.2, 0.5)], i / 30)
        saltou = suavizador.atualizar([pose_em(0.8, 0.5)], 10 / 30)
        self.assertAlmostEqual(saltou[0].pontos[16].x, 0.8, places=6)


class FusaoTest(unittest.TestCase):
    def test_pose_box_covers_visible_joints(self) -> None:
        caixa = caixa_pose(pose_em(0.5, 0.5), 640, 480)
        assert caixa is not None
        self.assertLess(caixa[0], 0.45 * 640)
        self.assertGreater(caixa[2], 0.55 * 640)
        self.assertLess(caixa[1], 0.35 * 480)
        self.assertIsNone(caixa_pose(pose_em(0.5, 0.5, visibilidade=0.1), 640, 480))

    def test_pose_only_person_is_added_and_duplicates_are_not(self) -> None:
        deteccoes = [Deteccao((100, 100, 200, 400), 0.9)]
        caixas_pose = [(110, 90, 210, 300), (400, 50, 600, 470)]  # meio corpo da mesma pessoa + pessoa nova
        fundidas = fundir_deteccoes(deteccoes, caixas_pose)
        self.assertEqual(len(fundidas), 2)
        self.assertEqual(fundidas[1].caixa, (400, 50, 600, 470))


class RastreadorPessoasMovimentoTest(unittest.TestCase):
    def test_small_fast_person_does_not_leave_ghost_trail(self) -> None:
        from human_tracker.rastreador_pessoas import RastreadorPessoas

        rastreador = RastreadorPessoas()
        for i in range(30):  # pessoa de 30x80 px a andar 25 px/fotograma (IoU entre fotogramas ≈ 0,1)
            x = 25.0 * i
            visiveis = rastreador.atualizar([Deteccao((x, 100, x + 30, 180), 0.9)])
            if i >= 2:
                self.assertEqual(len(visiveis), 1, f"fotograma {i}: {[p.caixa for p in visiveis]}")
                self.assertAlmostEqual(visiveis[0].caixa[0], x, delta=15)

    def test_lost_person_disappears_quickly_but_keeps_association(self) -> None:
        from human_tracker.rastreador_pessoas import RastreadorPessoas

        rastreador = RastreadorPessoas()
        det_caixa = Deteccao((100, 100, 200, 400), 0.9)
        for _ in range(3):
            visiveis = rastreador.atualizar([det_caixa])
        numero = visiveis[0].numero
        for _ in range(5):  # oculta durante 5 fotogramas
            visiveis = rastreador.atualizar([])
        self.assertEqual(visiveis, [])
        self.assertEqual(rastreador.atualizar([det_caixa])[0].numero, numero)


class MovimentoTest(unittest.TestCase):
    def test_merges_nearby_fragments(self) -> None:
        self.assertEqual(fundir_regioes([(0, 0, 10, 10), (12, 0, 10, 10), (100, 100, 5, 5)], distancia=3), [(0, 0, 22, 10), (100, 100, 5, 5)])

    def test_global_lighting_change_is_not_movement(self) -> None:
        detetor = DetetorMovimento(fotogramas_aquecimento=3)
        escuro = np.full((240, 320, 3), 40, dtype=np.uint8)
        for _ in range(20):
            detetor.atualizar(escuro)
        claro = np.full((240, 320, 3), 200, dtype=np.uint8)
        self.assertEqual(detetor.atualizar(claro), [])
        self.assertTrue(detetor.mudanca_global)
        for _ in range(12):  # o fundo é reaprendido depressa
            regioes = detetor.atualizar(claro)
        self.assertEqual(regioes, [])
        com_objeto = claro.copy()
        cv2.rectangle(com_objeto, (100, 80), (160, 160), (0, 0, 0), -1)
        self.assertTrue(detetor.atualizar(com_objeto))

    def test_boxes_are_returned_in_original_resolution(self) -> None:
        detetor = DetetorMovimento(fotogramas_aquecimento=2, largura_processamento=320)
        fundo = np.zeros((720, 1280, 3), dtype=np.uint8)
        for _ in range(10):
            detetor.atualizar(fundo)
        com_objeto = fundo.copy()
        cv2.rectangle(com_objeto, (600, 300), (800, 500), (255, 255, 255), -1)
        regioes = detetor.atualizar(com_objeto)
        self.assertEqual(len(regioes), 1)
        x, y, w, h = regioes[0]
        self.assertTrue(570 <= x <= 610 and 270 <= y <= 310 and 190 <= w <= 260 and 190 <= h <= 260, regioes)


class CamaraFalsa:
    def __init__(self, falhar_apos: int | None = None) -> None:
        self.n = 0
        self.falhar_apos = falhar_apos
        self.libertada = threading.Event()

    def ler(self) -> np.ndarray:
        time.sleep(0.005)
        self.n += 1
        if self.falhar_apos is not None and self.n > self.falhar_apos:
            raise ErroCamara("desligada")
        return np.full((4, 4, 3), self.n % 256, dtype=np.uint8)

    def libertar(self) -> None:
        self.libertada.set()


class CamaraAssincronaTest(unittest.TestCase):
    def test_always_returns_newest_frame_and_never_repeats(self) -> None:
        falsa = CamaraFalsa()
        with CamaraAssincrona(falsa) as camara:  # type: ignore[arg-type]
            primeiro = int(camara.ler()[0, 0, 0])
            time.sleep(0.1)  # processamento lento: vários fotogramas chegam entretanto
            segundo = int(camara.ler()[0, 0, 0])
            self.assertGreater(segundo, primeiro + 3)  # saltou os antigos
            self.assertNotEqual(int(camara.ler()[0, 0, 0]), segundo)
            self.assertGreater(camara.fotogramas_descartados, 0)
        self.assertTrue(falsa.libertada.is_set())

    def test_camera_error_reaches_main_thread(self) -> None:
        with CamaraAssincrona(CamaraFalsa(falhar_apos=2)) as camara:  # type: ignore[arg-type]
            with self.assertRaises(ErroCamara):
                for _ in range(10):
                    camara.ler()


class PerfisTest(unittest.TestCase):
    def test_profiles_use_known_models(self) -> None:
        for perfil in PERFIS.values():
            self.assertIn(perfil.detetor, DETETORES)
            self.assertIn(perfil.pose, MOTORES_POSE)
            # todos os modelos usados existem no catálogo (com URL e SHA-256)
            self.assertIn(perfil.detetor, MODELOS)
            self.assertIn(perfil.pose, MODELOS)


if __name__ == "__main__":
    unittest.main()
