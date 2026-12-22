"""Testes do filtro de Kalman e do rastreador (associação ótima e em duas fases)."""

from __future__ import annotations

import unittest

import numpy as np

from human_tracker.detetor_pessoas import Deteccao
from human_tracker.rastreador_pessoas import RastreadorPessoas
from human_tracker.suavizacao import FiltroKalmanCaixa


def det(x0: float, y0: float, x1: float, y1: float, confianca: float = 0.9) -> Deteccao:
    return Deteccao((x0, y0, x1, y1), confianca)


class FiltroKalmanCaixaTest(unittest.TestCase):
    def test_learns_constant_velocity_and_predicts_ahead(self) -> None:
        filtro = FiltroKalmanCaixa((0, 0, 50, 100))
        for i in range(1, 30):
            filtro.prever()
            filtro.atualizar((8.0 * i, 0, 8.0 * i + 50, 100))
        self.assertAlmostEqual(filtro.velocidade[0], 8.0, delta=0.5)
        prevista = filtro.prever()
        self.assertAlmostEqual(prevista[0], 8.0 * 30, delta=3.0)

    def test_reduces_measurement_noise_of_static_box(self) -> None:
        rng = np.random.default_rng(3)
        erros_brutos, erros_filtrados = [], []
        for _ in range(10):
            filtro = FiltroKalmanCaixa((100, 100, 200, 300))
            for t in range(100):
                ruido = rng.normal(0, 4.0, 4)
                medida = (100 + ruido[0], 100 + ruido[1], 200 + ruido[2], 300 + ruido[3])
                filtro.prever()
                caixa = filtro.atualizar(medida)
                if t >= 20:
                    erros_brutos.append(abs(medida[0] - 100))
                    erros_filtrados.append(abs(caixa[0] - 100))
        self.assertLess(np.mean(erros_filtrados), 0.75 * np.mean(erros_brutos))

    def test_size_never_collapses(self) -> None:
        filtro = FiltroKalmanCaixa((0, 0, 10, 10))
        for i in range(5):
            filtro.prever()
            filtro.atualizar((0, 0, 10 - 2 * i, 10 - 2 * i))
        for _ in range(50):
            caixa = filtro.prever(congelar_tamanho=True)
        self.assertGreaterEqual(caixa[2] - caixa[0], 1.0)
        self.assertGreaterEqual(caixa[3] - caixa[1], 1.0)


class AssociacaoOtimaTest(unittest.TestCase):
    def test_hungarian_beats_greedy_when_people_are_close(self) -> None:
        """A associação gulosa daria B→d1 (melhor par isolado) e deixaria A sem par."""
        rastreador = RastreadorPessoas()
        a, b = (0, 0, 100, 100), (60, 0, 160, 100)
        for _ in range(3):
            rastreador.atualizar([det(*a), det(*b)])
        pessoas = rastreador.atualizar([det(40, 0, 140, 100), det(100, 0, 200, 100)])
        self.assertEqual(rastreador.pistas_criadas, 2)  # nenhuma identidade nova
        por_numero = {p.numero: p.caixa for p in pessoas}
        self.assertLess(por_numero[1][0], por_numero[2][0])
        self.assertEqual(sorted(por_numero), [1, 2])

    def test_people_crossing_keep_their_numbers(self) -> None:
        rastreador = RastreadorPessoas()
        numeros_direita: list[int] = []
        for i in range(40):
            x1, x2 = 10.0 * i, 400.0 - 10.0 * i  # 1 anda para a direita, 2 para a esquerda
            pessoas = rastreador.atualizar([det(x1, 100, x1 + 60, 250), det(x2, 130, x2 + 60, 280)])
            if i == 2:
                inicial = {p.numero: p.caixa[0] for p in pessoas}
                a_ir_para_direita = min(inicial, key=inicial.get)
            if i > 2:
                mais_a_direita = max(pessoas, key=lambda p: p.caixa[0])
                numeros_direita.append(mais_a_direita.numero)
        # No fim, quem está mais à direita é quem começou à esquerda.
        self.assertEqual(numeros_direita[-1], a_ir_para_direita)
        self.assertEqual(rastreador.pistas_criadas, 2)


class DuasFasesTest(unittest.TestCase):
    def test_low_confidence_detection_keeps_known_person(self) -> None:
        rastreador = RastreadorPessoas()
        for _ in range(3):
            rastreador.atualizar([det(100, 100, 200, 400)])
        for _ in range(10):  # pessoa parcialmente tapada: o detetor só dá 0,3
            pessoas = rastreador.atualizar([det(102, 100, 202, 400, confianca=0.3)])
        self.assertEqual(len(pessoas), 1)
        self.assertEqual(pessoas[0].fotogramas_perdidos, 0)

    def test_low_confidence_detection_never_creates_person(self) -> None:
        rastreador = RastreadorPessoas()
        for _ in range(5):
            pessoas = rastreador.atualizar([det(100, 100, 200, 400, confianca=0.3)])
        self.assertEqual(pessoas, [])
        self.assertEqual(rastreador.pistas_criadas, 0)

    def test_single_false_positive_is_discarded_immediately(self) -> None:
        rastreador = RastreadorPessoas()
        rastreador.atualizar([det(100, 100, 200, 400)])
        rastreador.atualizar([])
        self.assertEqual(rastreador._pessoas, [])

    def test_predict_returns_visible_people_for_pose(self) -> None:
        rastreador = RastreadorPessoas()
        self.assertEqual(rastreador.prever(), [])
        rastreador.atualizar([det(0, 0, 50, 100)])
        rastreador.atualizar([det(5, 0, 55, 100)])
        alvos = rastreador.prever()
        self.assertEqual([n for n, _ in alvos], [1])
        # prever() duas vezes no mesmo fotograma não avança o filtro duas vezes
        self.assertEqual(rastreador.prever(), alvos)


if __name__ == "__main__":
    unittest.main()
