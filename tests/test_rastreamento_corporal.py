from __future__ import annotations

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from human_tracker.aplicacao import desenhar_estado
from human_tracker.detetor_movimento import DetetorMovimento
from human_tracker.detetor_pessoas import Deteccao, desenhar_pessoas
from human_tracker.pose import PontoCorporal, PoseCorporal, desenhar_poses
from human_tracker.rastreador_pessoas import RastreadorPessoas


class DetetorMovimentoTest(unittest.TestCase):
    def test_detects_moving_region_after_background_warmup(self) -> None:
        detetor = DetetorMovimento(fotogramas_aquecimento=4)
        fundo = np.zeros((120, 160, 3), dtype=np.uint8)
        for _ in range(20):
            regioes = detetor.atualizar(fundo)
        self.assertEqual(regioes, [])

        com_objeto = fundo.copy()
        cv2.rectangle(com_objeto, (30, 30), (70, 70), (255, 255, 255), -1)
        regioes = detetor.atualizar(com_objeto)

        self.assertTrue(regioes)
        self.assertTrue(any(x <= 30 and y <= 30 and w >= 30 and h >= 30 for x, y, w, h in regioes))

    def test_restart_relearns_background(self) -> None:
        detetor = DetetorMovimento(fotogramas_aquecimento=2)
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        for _ in range(5):
            detetor.atualizar(frame)

        detetor.reiniciar()

        self.assertEqual(detetor.atualizar(frame), [])


class PoseDrawingTest(unittest.TestCase):
    def test_draws_visible_body_landmarks(self) -> None:
        points = tuple(PontoCorporal(0.5, 0.5, 1.0) for _ in range(33))
        frame = np.zeros((240, 320, 3), dtype=np.uint8)

        desenhar_poses(frame, [PoseCorporal(points)])

        self.assertGreater(int(frame.sum()), 0)


class StatusOverlayTest(unittest.TestCase):
    def test_person_box_uses_human_label_instead_of_id(self) -> None:
        rastreador = RastreadorPessoas(deteccoes_para_mostrar=1)
        pessoas = rastreador.atualizar([Deteccao((20, 20, 100, 160), 0.9)])
        frame = np.zeros((200, 160, 3), dtype=np.uint8)
        with patch("human_tracker.detetor_pessoas.cv2.putText", wraps=cv2.putText) as put_text:
            desenhar_pessoas(frame, pessoas)

        self.assertEqual([call.args[1] for call in put_text.call_args_list], ["human"])

    def test_status_words_have_no_numeric_values_and_movement_is_fixed_red(self) -> None:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        with patch("human_tracker.aplicacao.cv2.putText", wraps=cv2.putText) as put_text:
            desenhar_estado(frame, humano=False, movimento=True)
            desenhar_estado(frame, humano=True, movimento=True)

        calls = put_text.call_args_list
        texts = [call.args[1] for call in calls]
        movement_calls = [call for call in calls if call.args[1] == "movement"]
        self.assertIn("human", texts)
        self.assertEqual(movement_calls[0].args[2], movement_calls[1].args[2])
        self.assertEqual(movement_calls[0].args[5], (0, 0, 255))
        self.assertTrue(all(not text.isdigit() for text in texts))


if __name__ == "__main__":
    unittest.main()
