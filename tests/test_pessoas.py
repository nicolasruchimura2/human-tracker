from __future__ import annotations

import unittest

import numpy as np

from human_tracker.detetor_pessoas import Deteccao, calcular_iou, desenhar_pessoas
from human_tracker.rastreador_pessoas import RastreadorPessoas


def det(x0: float, y0: float, x1: float, y1: float) -> Deteccao:
    return Deteccao((x0, y0, x1, y1), 0.9)


class RastreadorPessoasTest(unittest.TestCase):
    def test_iou(self) -> None:
        self.assertAlmostEqual(calcular_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertAlmostEqual(calcular_iou((0, 0, 10, 10), (5, 0, 15, 10)), 50 / 150)
        self.assertEqual(calcular_iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)

    def test_person_appears_after_two_detections_and_keeps_number(self) -> None:
        rastreador = RastreadorPessoas()
        self.assertEqual(rastreador.atualizar([det(100, 100, 200, 400)]), [])
        pessoas = rastreador.atualizar([det(105, 100, 205, 400)])
        self.assertEqual([p.numero for p in pessoas], [1])
        pessoas = rastreador.atualizar([det(110, 100, 210, 400), det(500, 100, 600, 400)])
        self.assertEqual([p.numero for p in pessoas], [1])  # a pessoa nova ainda não foi confirmada
        pessoas = rastreador.atualizar([det(505, 100, 605, 400), det(115, 100, 215, 400)])
        self.assertEqual([p.numero for p in pessoas], [1, 2])
        primeira = next(p for p in pessoas if p.numero == 1)
        self.assertLess(primeira.caixa[0], 300)  # a ordem das deteções não troca os números

    def test_short_gap_keeps_person_and_long_gap_frees_number(self) -> None:
        rastreador = RastreadorPessoas(max_fotogramas_perdidos=3)
        for _ in range(2):
            rastreador.atualizar([det(0, 0, 100, 100), det(300, 0, 400, 100)])
        pessoas = rastreador.atualizar([det(300, 0, 400, 100)])
        self.assertEqual([p.numero for p in pessoas], [1, 2])  # pessoa 1 perdida por 1 fotograma
        for _ in range(4):
            pessoas = rastreador.atualizar([det(300, 0, 400, 100)])
        self.assertEqual([p.numero for p in pessoas], [2])
        for _ in range(2):
            pessoas = rastreador.atualizar([det(300, 0, 400, 100), det(600, 0, 700, 100)])
        self.assertEqual([p.numero for p in pessoas], [1, 2])  # o número 1 ficou livre e é reutilizado

    def test_drawing_handles_person_touching_image_edges(self) -> None:
        rastreador = RastreadorPessoas(deteccoes_para_mostrar=1)
        pessoas = rastreador.atualizar([det(0, 0, 50, 479), det(600, 200, 639, 479)])
        imagem = np.zeros((480, 640, 3), dtype=np.uint8)
        desenhar_pessoas(imagem, pessoas)
        self.assertGreater(int(imagem.sum()), 0)


if __name__ == "__main__":
    unittest.main()
