"""Testes de integração com os modelos reais (ignorados se os modelos não estiverem em ``modelos/``).

Prepare-os com ``python main.py --descarregar-modelos todos``. Não usam a rede.
"""

from __future__ import annotations

import unittest

import numpy as np

from human_tracker.modelos import DADOS_AVALIACAO, MODELOS, PASTA_DADOS, PASTA_MODELOS, sha256_ficheiro


def _disponivel(nome: str) -> bool:
    recurso = MODELOS.get(nome) or DADOS_AVALIACAO[nome]
    pasta = PASTA_DADOS if nome in DADOS_AVALIACAO else PASTA_MODELOS
    caminho = pasta / recurso.ficheiro
    return caminho.exists() and sha256_ficheiro(caminho) == recurso.sha256


def _requer(*nomes: str):
    em_falta = [n for n in nomes if not _disponivel(n)]
    return unittest.skipIf(em_falta, f"modelos/dados em falta: {', '.join(em_falta)}")


@_requer("yolox-tiny", "rtmpose-s", "imagem-pessoa")
class ModelosOnnxReaisTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from human_tracker.detetor_yolox import DetetorYOLOX
        from human_tracker.fontes import Fotograma, ler_imagem
        from human_tracker.modelos import garantir_recurso
        from human_tracker.pose_rtmpose import EstimadorRTMPose

        cls.fotograma = Fotograma(ler_imagem(garantir_recurso("imagem-pessoa")), 0.0)
        cls.deteccoes = DetetorYOLOX("yolox-tiny", dispositivo="cpu").detetar(cls.fotograma)
        principal = max(cls.deteccoes, key=lambda d: d.confianca)
        cls.poses = EstimadorRTMPose("rtmpose-s", dispositivo="cpu", suavizar=False).estimar(cls.fotograma, [(1, principal.caixa)])

    def test_yolox_finds_the_player(self) -> None:
        principal = max(self.deteccoes, key=lambda d: d.confianca)
        x0, y0, x1, y1 = principal.caixa
        self.assertGreater(principal.confianca, 0.8)
        self.assertGreater((x1 - x0) * (y1 - y0), 0.4 * self.fotograma.largura * self.fotograma.altura)

    def test_rtmpose_skeleton_is_anatomically_plausible(self) -> None:
        self.assertEqual(len(self.poses), 1)
        p = self.poses[0].pontos
        y = lambda i: p[i].y  # noqa: E731
        self.assertLess(y(0), min(y(11), y(12)))  # nariz acima das ancas
        self.assertLess(np.mean([y(5), y(6)]), np.mean([y(11), y(12)]))  # ombros acima das ancas
        self.assertLess(np.mean([y(11), y(12)]), max(y(15), y(16)))  # ancas acima do tornozelo mais baixo
        self.assertGreater(np.mean([q.visibilidade for q in p]), 0.4)


if __name__ == "__main__":
    unittest.main()
