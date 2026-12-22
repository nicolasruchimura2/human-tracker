"""Testes do pré/pós-processamento do YOLOX e do RTMPose com sessões simuladas (sem modelos)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from human_tracker.detetor_yolox import DetetorYOLOX, preparar_yolox
from human_tracker.esqueletos import COCO_17
from human_tracker.fontes import Fotograma
from human_tracker.inferencia_onnx import escolher_fornecedores
from human_tracker.pose_rtmpose import (
    TAMANHO_ENTRADA,
    EstimadorRTMPose,
    descodificar_simcc,
    preparar_lote,
    transformacao_recorte,
)


class SessaoFalsa:
    """Imita ``onnxruntime.InferenceSession`` devolvendo saídas fixas."""

    def __init__(self, forma_entrada: list, saidas) -> None:
        self._entrada = SimpleNamespace(name="input", shape=forma_entrada)
        self._saidas = saidas
        self.recebido: np.ndarray | None = None

    def get_inputs(self):
        return [self._entrada]

    def run(self, _nomes, entradas):
        self.recebido = entradas["input"]
        return self._saidas(self.recebido) if callable(self._saidas) else self._saidas


class FornecedoresTest(unittest.TestCase):
    def test_auto_prefers_accelerator_and_keeps_cpu_fallback(self) -> None:
        disponiveis = ["DmlExecutionProvider", "CPUExecutionProvider"]
        self.assertEqual(escolher_fornecedores("auto", disponiveis), ["DmlExecutionProvider", "CPUExecutionProvider"])
        self.assertEqual(escolher_fornecedores("auto", ["CPUExecutionProvider"]), ["CPUExecutionProvider"])
        self.assertEqual(escolher_fornecedores("cpu", disponiveis), ["CPUExecutionProvider"])

    def test_missing_explicit_device_is_an_error(self) -> None:
        with self.assertRaises(RuntimeError):
            escolher_fornecedores("cuda", ["CPUExecutionProvider"])
        with self.assertRaises(ValueError):
            escolher_fornecedores("tpu", ["CPUExecutionProvider"])


class YOLOXTest(unittest.TestCase):
    def test_letterbox_keeps_aspect_and_pads_with_114(self) -> None:
        imagem = np.zeros((720, 1280, 3), dtype=np.uint8)
        tensor, razao = preparar_yolox(imagem, 416)
        self.assertEqual(tensor.shape, (1, 3, 416, 416))
        self.assertAlmostEqual(razao, 416 / 1280)
        self.assertEqual(float(tensor[0, 0, 300, 10]), 114.0)  # abaixo da imagem redimensionada
        self.assertEqual(float(tensor[0, 0, 10, 10]), 0.0)

    def test_boxes_are_mapped_back_to_image_and_filtered(self) -> None:
        razao = 416 / 1280
        caixas = np.array([[[100 * razao, 50 * razao, 300 * razao, 600 * razao, 0.9], [0, 0, 10, 10, 0.1]]], dtype=np.float32)
        sessao = SessaoFalsa([1, 3, 416, 416], [caixas, np.zeros((1, 2))])
        detetor = DetetorYOLOX(sessao=sessao)
        deteccoes = detetor.detetar(Fotograma(np.zeros((720, 1280, 3), np.uint8), 0.0))
        self.assertEqual(len(deteccoes), 1)
        np.testing.assert_allclose(deteccoes[0].caixa, (100, 50, 300, 600), atol=1e-3)
        self.assertEqual(sessao.recebido.dtype, np.float32)


class RTMPoseTest(unittest.TestCase):
    def test_crop_keeps_aspect_ratio_with_margin(self) -> None:
        matriz, centro, escala = transformacao_recorte((100, 100, 200, 400))
        np.testing.assert_allclose(centro, (150, 250))
        self.assertAlmostEqual(escala[1], 300 * 1.25)
        self.assertAlmostEqual(escala[0] / escala[1], 192 / 256)
        # o centro da caixa vai para o centro do recorte
        np.testing.assert_allclose(matriz @ np.array([150, 250, 1.0]), (96, 128), atol=1e-4)

    def test_decode_inverts_the_crop_transform(self) -> None:
        caixas = [(100.0, 100.0, 200.0, 400.0), (500.0, 50.0, 620.0, 300.0)]
        alvo = np.array([[[130.0, 160.0]] * 17, [[560.0, 280.0]] * 17])
        centros, escalas, simcc_x, simcc_y = [], [], np.zeros((2, 17, 384)), np.zeros((2, 17, 512))
        for n, caixa in enumerate(caixas):
            matriz, centro, escala = transformacao_recorte(caixa)
            centros.append(centro)
            escalas.append(escala)
            x_in, y_in = matriz @ np.array([*alvo[n, 0], 1.0])
            simcc_x[n, :, int(round(x_in * 2))] = 0.9
            simcc_y[n, :, int(round(y_in * 2))] = 0.7
        pontos, confianca = descodificar_simcc(simcc_x, simcc_y, np.array(centros), np.array(escalas))
        np.testing.assert_allclose(pontos, alvo, atol=1.5)  # resolução SimCC: ½ píxel do recorte
        np.testing.assert_allclose(confianca, 0.8)

    def test_batch_is_rgb_normalised(self) -> None:
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        rgb[..., 0] = 255  # vermelho puro em RGB
        tensor, _, _ = preparar_lote(rgb, [(200, 100, 300, 400), (10, 10, 60, 120)])
        self.assertEqual(tensor.shape, (2, 3, TAMANHO_ENTRADA[1], TAMANHO_ENTRADA[0]))
        self.assertAlmostEqual(float(tensor[0, 0, 128, 96]), (255 - 123.675) / 58.395, places=4)

    def test_estimator_links_pose_to_person_and_drops_ghosts(self) -> None:
        def saidas(entrada):
            n = entrada.shape[0]
            sx, sy = np.zeros((n, 17, 384)), np.zeros((n, 17, 512))
            sx[0, :, 192], sy[0, :, 256] = 0.9, 0.9  # pessoa real
            if n > 1:
                sx[1, :, 10], sy[1, :, 10] = 0.1, 0.1  # caixa sem ninguém (confiança baixa)
            return [sx, sy]

        estimador = EstimadorRTMPose(sessao=SessaoFalsa(["batch", 3, 256, 192], saidas), suavizar=False)
        fotograma = Fotograma(np.zeros((480, 640, 3), np.uint8), 0.0)
        poses = estimador.estimar(fotograma, [(7, (100, 100, 200, 400)), (9, (400, 100, 500, 400))])
        self.assertEqual([p.numero for p in poses], [7])
        self.assertIs(poses[0].esqueleto, COCO_17)
        self.assertAlmostEqual(poses[0].pontos[0].x, 150 / 640, places=2)
        self.assertEqual(estimador.estimar(fotograma, []), [])


if __name__ == "__main__":
    unittest.main()
