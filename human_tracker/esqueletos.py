"""Definições dos esqueletos (pontos e ligações) produzidos por cada motor de pose.

O MediaPipe Pose devolve 33 pontos (inclui mãos e pés); o RTMPose usa os 17 pontos
do COCO. O resto do programa (suavização, caixas, desenho) só depende desta
descrição, por isso funciona com qualquer um dos dois.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Esqueleto:
    """Topologia de um esqueleto.

    Attributes:
        nome: nome legível.
        n_pontos: número de articulações por pose.
        ligacoes: pares ``(início, fim)`` de índices ligados por um segmento.
        indices_tronco: ombros e ancas; o seu centro é a referência mais estável da pessoa.
        indices_corpo: ombros, cotovelos, pulsos, ancas, joelhos e tornozelos, por esta
            ordem; permite comparar esqueletos diferentes nas mesmas 12 articulações.
    """

    nome: str
    n_pontos: int
    ligacoes: tuple[tuple[int, int], ...]
    indices_tronco: tuple[int, ...]
    indices_corpo: tuple[int, ...]


# Ligações iguais a mediapipe.tasks.python.vision.PoseLandmarksConnections.POSE_LANDMARKS
# (verificado em tests/test_esqueletos.py); copiadas para não importar o MediaPipe aqui.
MEDIAPIPE_33 = Esqueleto(
    nome="MediaPipe Pose (33 pontos)",
    n_pontos=33,
    ligacoes=(
        (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
        (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
        (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
        (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
        (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
    ),
    indices_tronco=(11, 12, 23, 24),
    indices_corpo=(11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28),
)

# Ordem COCO: 0 nariz, 1-2 olhos, 3-4 orelhas, 5-6 ombros, 7-8 cotovelos, 9-10 pulsos,
# 11-12 ancas, 13-14 joelhos, 15-16 tornozelos (esquerdo, direito).
COCO_17 = Esqueleto(
    nome="COCO (17 pontos)",
    n_pontos=17,
    ligacoes=(
        (15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6),
        (5, 7), (6, 8), (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
    ),
    indices_tronco=(5, 6, 11, 12),
    indices_corpo=(5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16),
)
