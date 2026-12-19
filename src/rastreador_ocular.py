"""Extração das características do olhar a partir da webcam, com o MediaPipe.

Fluxo de dados
--------------
1. O fotograma BGR é convertido para RGB e passado ao ``FaceLandmarker`` do
   MediaPipe (modo ``VIDEO``), que devolve 478 pontos faciais normalizados;
   os pontos 468–477 são as íris (o equivalente a ``refine_landmarks=True`` da
   antiga API ``FaceMesh``).
2. Os pontos são convertidos para píxeis da imagem.
3. Para cada olho calcula-se a posição **relativa** da íris dentro do olho:

   * Seja ``A`` o canto do olho mais à esquerda na imagem e ``B`` o mais à direita.
     O eixo do olho é ``u = (B − A) / ‖B − A‖`` e a normal é ``n = (−u_y, u_x)``.
   * Razão horizontal: ``h = ((c − A) · u) / ‖B − A‖`` (≈ 0,5 com o olhar ao centro).
   * Razão vertical: ``v = ((c − A) · n) / ‖B − A‖`` (deslocamento perpendicular,
     normalizado pela largura do olho).
   * Razão entre pálpebras: ``v_p = ((c − S) · n) / ((I − S) · n)``, em que ``S`` e
     ``I`` são as pálpebras superior e inferior.

   Como tudo é medido no referencial do próprio olho e dividido pela sua
   largura/altura, as razões são invariantes à translação, à escala (distância
   ao ecrã) e ao rolamento da cabeça.
4. O *Eye Aspect Ratio* (EAR, Soukupová & Čech, 2016) mede a abertura do olho::

       EAR = (‖p2 − p6‖ + ‖p3 − p5‖) / (2 · ‖p1 − p4‖)

   Ronda os 0,25–0,35 com o olho aberto e desce para ~0,1 numa piscadela.
5. A pose da cabeça (guinada, inclinação, rolamento) é estimada com
   ``cv2.solvePnP`` a partir de 6 pontos faciais e de um modelo 3D genérico.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

registo = logging.getLogger(__name__)

URL_MODELO = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
CAMINHO_MODELO_PADRAO = Path(__file__).resolve().parent.parent / "modelos" / "face_landmarker.task"

NUM_PONTOS_COM_IRIS = 478


@dataclass(frozen=True)
class IndicesOlho:
    """Índices dos pontos do MediaPipe que descrevem um olho."""

    nome: str
    canto_esquerdo_imagem: int
    canto_direito_imagem: int
    palpebra_superior: int
    palpebra_inferior: int
    ear: tuple[int, int, int, int, int, int]  # p1..p6 (p1 e p4 são os cantos)
    contorno: tuple[int, ...]
    iris: tuple[int, ...]  # centro + 4 pontos do anel


# "Direito" e "esquerdo" referem-se aos olhos do utilizador. O olho direito do
# utilizador aparece do lado esquerdo da imagem (não espelhada) da câmara.
OLHO_DIREITO = IndicesOlho(
    nome="direito",
    canto_esquerdo_imagem=33,
    canto_direito_imagem=133,
    palpebra_superior=159,
    palpebra_inferior=145,
    ear=(33, 160, 158, 133, 153, 144),
    contorno=(33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
    iris=(468, 469, 470, 471, 472),
)
OLHO_ESQUERDO = IndicesOlho(
    nome="esquerdo",
    canto_esquerdo_imagem=362,
    canto_direito_imagem=263,
    palpebra_superior=386,
    palpebra_inferior=374,
    ear=(362, 385, 387, 263, 373, 380),
    contorno=(362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398),
    iris=(473, 474, 475, 476, 477),
)

# Pontos para a pose da cabeça: ponta do nariz, queixo, canto externo do olho
# do lado esquerdo da imagem, canto externo do olho do lado direito, cantos da boca.
_INDICES_POSE = (1, 152, 33, 263, 61, 291)
# Modelo 3D genérico (unidades arbitrárias ≈ 0,2 mm), no referencial da câmara
# do OpenCV (x para a direita, y para baixo, z para dentro da cena), para que um
# rosto de frente corresponda a uma rotação próxima da identidade.
_MODELO_3D = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, 330.0, 65.0],
        [-225.0, -170.0, 135.0],
        [225.0, -170.0, 135.0],
        [-150.0, 150.0, 125.0],
        [150.0, 150.0, 125.0],
    ],
    dtype=np.float64,
)
_DISTANCIA_OLHOS_MODELO = 450.0

NOMES_CARACTERISTICAS: tuple[str, ...] = (
    "iris_horizontal",
    "iris_vertical",
    "iris_entre_palpebras",
    "guinada_cabeca",
    "inclinacao_cabeca",
    "nariz_x",
    "nariz_y",
    "escala_rosto",
)


@dataclass(frozen=True)
class MedidasOlho:
    """Medidas de um olho num fotograma."""

    centro_iris: np.ndarray  # (x, y) em píxeis da imagem
    raio_iris: float
    razao_horizontal: float
    razao_vertical: float
    razao_entre_palpebras: float
    ear: float
    largura: float


@dataclass(frozen=True)
class PoseCabeca:
    """Ângulos da cabeça em graus (0 ≈ de frente para a câmara)."""

    guinada: float  # rotação esquerda/direita (yaw)
    inclinacao: float  # rotação cima/baixo (pitch)
    rolamento: float  # inclinação lateral (roll)


@dataclass(frozen=True)
class ResultadoRastreio:
    """Tudo o que o rastreador extrai de um fotograma com rosto."""

    olho_direito: MedidasOlho
    olho_esquerdo: MedidasOlho
    pose: PoseCabeca
    nariz_normalizado: tuple[float, float]  # posição do nariz em [0, 1] na imagem
    escala_rosto: float  # distância entre olhos / largura da imagem
    pontos: np.ndarray  # (478, 2) em píxeis
    largura_imagem: int
    altura_imagem: int

    @property
    def ear_medio(self) -> float:
        """EAR médio dos dois olhos."""
        return 0.5 * (self.olho_direito.ear + self.olho_esquerdo.ear)

    @property
    def ear_minimo(self) -> float:
        """EAR do olho menos aberto; útil para rejeitar leituras com um olho fechado."""
        return min(self.olho_direito.ear, self.olho_esquerdo.ear)

    @property
    def ear_maximo(self) -> float:
        """EAR do olho mais aberto; útil para confirmar que ambos os olhos fecharam."""
        return max(self.olho_direito.ear, self.olho_esquerdo.ear)

    def vetor_caracteristicas(self) -> np.ndarray:
        """Vetor de entrada do modelo de regressão (ordem em ``NOMES_CARACTERISTICAS``).

        As características são postas, de propósito, em "unidades naturais" com
        amplitude útil próxima de 1 (e **não** normalizadas pela variância da
        calibração). Assim, características que quase não variam durante a
        calibração (ex.: a cabeça, que deve estar imóvel) precisariam de pesos
        enormes para influenciar a previsão, e a penalização da regressão *Ridge*
        trava-as, evitando que o ruído delas seja amplificado mais tarde.

        * razões da íris: ``(r − 0,5) × 10`` (0,1 de razão → 1 unidade);
        * ângulos da cabeça: graus / 10;
        * posição do nariz: ``(p − 0,5) × 10``;
        * escala do rosto: ``× 20``.
        """
        od, oe = self.olho_direito, self.olho_esquerdo
        h = 0.5 * (od.razao_horizontal + oe.razao_horizontal)
        v = 0.5 * (od.razao_vertical + oe.razao_vertical)
        vp = 0.5 * (od.razao_entre_palpebras + oe.razao_entre_palpebras)
        return np.array(
            [
                (h - 0.5) * 10.0,
                v * 10.0,
                (vp - 0.5) * 10.0,
                self.pose.guinada / 10.0,
                self.pose.inclinacao / 10.0,
                (self.nariz_normalizado[0] - 0.5) * 10.0,
                (self.nariz_normalizado[1] - 0.5) * 10.0,
                self.escala_rosto * 20.0,
            ],
            dtype=np.float64,
        )


def garantir_modelo(caminho: Path = CAMINHO_MODELO_PADRAO) -> Path:
    """Garante que o ficheiro ``face_landmarker.task`` existe, transferindo-o se preciso."""
    if caminho.exists() and caminho.stat().st_size > 1_000_000:
        return caminho
    caminho.parent.mkdir(parents=True, exist_ok=True)
    registo.info("A transferir o modelo FaceLandmarker do MediaPipe (~3,7 MB)...")
    try:
        with urllib.request.urlopen(URL_MODELO, timeout=60) as resposta, tempfile.NamedTemporaryFile(
            delete=False, dir=caminho.parent, suffix=".tmp"
        ) as temporario:
            shutil.copyfileobj(resposta, temporario)
            caminho_temporario = Path(temporario.name)
        os.replace(caminho_temporario, caminho)
    except (urllib.error.URLError, OSError, TimeoutError) as erro:
        raise RuntimeError(
            "Não foi possível transferir o modelo do MediaPipe. Verifique a ligação à Internet "
            f"ou transfira manualmente:\n  {URL_MODELO}\npara o ficheiro:\n  {caminho}\n(Detalhe: {erro})"
        ) from erro
    registo.info("Modelo guardado em %s", caminho)
    return caminho


def calcular_ear(pontos: np.ndarray, indices: tuple[int, int, int, int, int, int]) -> float:
    """Calcula o *Eye Aspect Ratio* a partir dos 6 pontos ``p1..p6`` de um olho."""
    p1, p2, p3, p4, p5, p6 = (pontos[i] for i in indices)
    horizontal = float(np.linalg.norm(p1 - p4))
    if horizontal < 1e-6:
        return 0.0
    vertical = float(np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5))
    return vertical / (2.0 * horizontal)


def medir_olho(pontos: np.ndarray, indices: IndicesOlho, centro_iris: np.ndarray, raio_iris: float) -> MedidasOlho:
    """Calcula a posição relativa da íris no referencial do olho (ver docstring do módulo)."""
    canto_a = pontos[indices.canto_esquerdo_imagem]
    canto_b = pontos[indices.canto_direito_imagem]
    eixo = canto_b - canto_a
    largura = float(np.linalg.norm(eixo))
    if largura < 1e-6:
        largura = 1e-6
    u = eixo / largura
    n = np.array([-u[1], u[0]])

    relativo = centro_iris - canto_a
    razao_h = float(np.dot(relativo, u) / largura)
    razao_v = float(np.dot(relativo, n) / largura)

    superior = pontos[indices.palpebra_superior]
    inferior = pontos[indices.palpebra_inferior]
    abertura = float(np.dot(inferior - superior, n))
    if abertura > 1e-6:
        razao_vp = float(np.clip(np.dot(centro_iris - superior, n) / abertura, -1.0, 2.0))
    else:
        razao_vp = 0.5

    return MedidasOlho(
        centro_iris=centro_iris,
        raio_iris=raio_iris,
        razao_horizontal=razao_h,
        razao_vertical=razao_v,
        razao_entre_palpebras=razao_vp,
        ear=calcular_ear(pontos, indices.ear),
        largura=largura,
    )


class DetetorPiscadela:
    """Deteta piscadelas **intencionais** (olhos fechados durante um intervalo controlado).

    Uma piscadela natural dura ~0,1–0,3 s. Considera-se intencional quando ambos os
    olhos ficam fechados (EAR < limiar) entre ``duracao_minima`` e ``duracao_maxima``.
    """

    def __init__(self, limiar_ear: float = 0.20, duracao_minima: float = 0.4, duracao_maxima: float = 1.5) -> None:
        self.limiar_ear = limiar_ear
        self.duracao_minima = duracao_minima
        self.duracao_maxima = duracao_maxima
        self._inicio_fecho: float | None = None

    @property
    def olhos_fechados(self) -> bool:
        """``True`` enquanto os olhos estiverem fechados."""
        return self._inicio_fecho is not None

    def atualizar(self, ear: float | None, instante: float | None = None) -> bool:
        """Atualiza o estado; devolve ``True`` só no fotograma em que termina uma piscadela intencional."""
        agora = time.monotonic() if instante is None else instante
        if ear is None:  # rosto perdido: anula a contagem
            self._inicio_fecho = None
            return False
        fechado = ear < self.limiar_ear
        if fechado and self._inicio_fecho is None:
            self._inicio_fecho = agora
        elif not fechado and self._inicio_fecho is not None:
            duracao = agora - self._inicio_fecho
            self._inicio_fecho = None
            return self.duracao_minima <= duracao <= self.duracao_maxima
        return False


class RastreadorOcular:
    """Inicializa o MediaPipe e extrai íris, razões relativas, EAR e pose da cabeça."""

    def __init__(
        self,
        caminho_modelo: Path | None = None,
        confianca_detecao: float = 0.5,
        confianca_rastreio: float = 0.5,
    ) -> None:
        modelo = garantir_modelo(caminho_modelo or CAMINHO_MODELO_PADRAO)
        # O modelo é passado em memória: a biblioteca nativa do MediaPipe não abre
        # caminhos com acentos no Windows (ex.: "Área de Trabalho").
        opcoes = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=modelo.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=confianca_detecao,
            min_face_presence_confidence=confianca_detecao,
            min_tracking_confidence=confianca_rastreio,
        )
        self._detetor = vision.FaceLandmarker.create_from_options(opcoes)
        self._ultimo_ts_ms = -1
        self._rvec: np.ndarray | None = None
        self._tvec: np.ndarray | None = None
        self.ultimo_motivo: str = ""

    # ------------------------------------------------------------------ #
    def processar(self, fotograma_bgr: np.ndarray) -> ResultadoRastreio | None:
        """Processa um fotograma; devolve ``None`` se não houver um rosto utilizável.

        Nesse caso, ``self.ultimo_motivo`` contém uma explicação em linguagem simples.
        """
        altura, largura = fotograma_bgr.shape[:2]
        rgb = cv2.cvtColor(fotograma_bgr, cv2.COLOR_BGR2RGB)
        imagem = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # O modo VIDEO exige marcas temporais estritamente crescentes.
        ts_ms = max(int(time.monotonic() * 1000), self._ultimo_ts_ms + 1)
        self._ultimo_ts_ms = ts_ms
        resultado = self._detetor.detect_for_video(imagem, ts_ms)

        if not resultado.face_landmarks:
            self.ultimo_motivo = "Rosto não detetado — posicione-se em frente à câmara."
            self._rvec = self._tvec = None
            return None

        marcos = resultado.face_landmarks[0]
        if len(marcos) < NUM_PONTOS_COM_IRIS:
            self.ultimo_motivo = "O modelo carregado não fornece os pontos da íris."
            return None

        pontos = np.array([(m.x * largura, m.y * altura) for m in marcos], dtype=np.float64)

        pontos_chave = pontos[[33, 133, 362, 263, 159, 145, 386, 374]]
        margem = 2.0
        if (
            pontos_chave[:, 0].min() < margem
            or pontos_chave[:, 1].min() < margem
            or pontos_chave[:, 0].max() > largura - margem
            or pontos_chave[:, 1].max() > altura - margem
        ):
            self.ultimo_motivo = "Rosto parcialmente fora do enquadramento — centre-se na câmara."
            return None

        centro_a, raio_a = self._iris(pontos, OLHO_DIREITO.iris)
        centro_b, raio_b = self._iris(pontos, OLHO_ESQUERDO.iris)
        # Atribui cada íris ao olho mais próximo (robustez a convenções de índices).
        meio_direito = 0.5 * (pontos[OLHO_DIREITO.canto_esquerdo_imagem] + pontos[OLHO_DIREITO.canto_direito_imagem])
        if np.linalg.norm(centro_a - meio_direito) > np.linalg.norm(centro_b - meio_direito):
            centro_a, raio_a, centro_b, raio_b = centro_b, raio_b, centro_a, raio_a

        olho_direito = medir_olho(pontos, OLHO_DIREITO, centro_a, raio_a)
        olho_esquerdo = medir_olho(pontos, OLHO_ESQUERDO, centro_b, raio_b)
        pose = self._estimar_pose(pontos, largura, altura)

        nariz = pontos[1]
        distancia_olhos = float(np.linalg.norm(pontos[33] - pontos[263]))
        self.ultimo_motivo = ""
        return ResultadoRastreio(
            olho_direito=olho_direito,
            olho_esquerdo=olho_esquerdo,
            pose=pose,
            nariz_normalizado=(float(nariz[0] / largura), float(nariz[1] / altura)),
            escala_rosto=distancia_olhos / float(largura),
            pontos=pontos,
            largura_imagem=largura,
            altura_imagem=altura,
        )

    @staticmethod
    def _iris(pontos: np.ndarray, indices: tuple[int, ...]) -> tuple[np.ndarray, float]:
        """Centro (média dos 5 pontos) e raio (distância média do anel ao centro) da íris."""
        pts = pontos[list(indices)]
        centro = pts.mean(axis=0)
        raio = float(np.linalg.norm(pts[1:] - centro, axis=1).mean())
        return centro, raio

    def _estimar_pose(self, pontos: np.ndarray, largura: int, altura: int) -> PoseCabeca:
        """Estima a pose da cabeça com ``solvePnP`` (câmara pinhole aproximada, f ≈ largura)."""
        pontos_imagem = pontos[list(_INDICES_POSE)].astype(np.float64)
        focal = float(largura)
        matriz_camara = np.array(
            [[focal, 0.0, largura / 2.0], [0.0, focal, altura / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        distorcao = np.zeros((4, 1), dtype=np.float64)

        if self._rvec is None or self._tvec is None:
            # Estimativa inicial: rosto de frente, à distância dada pela separação dos olhos.
            distancia_olhos_px = max(1.0, float(np.linalg.norm(pontos[33] - pontos[263])))
            z = focal * _DISTANCIA_OLHOS_MODELO / distancia_olhos_px
            nariz = pontos[1]
            self._rvec = np.zeros((3, 1), dtype=np.float64)
            self._tvec = np.array(
                [[(nariz[0] - largura / 2.0) * z / focal], [(nariz[1] - altura / 2.0) * z / focal], [z]],
                dtype=np.float64,
            )

        try:
            ok, rvec, tvec = cv2.solvePnP(
                _MODELO_3D,
                pontos_imagem,
                matriz_camara,
                distorcao,
                rvec=self._rvec.copy(),
                tvec=self._tvec.copy(),
                useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
        except cv2.error:
            ok = False
        if not ok:
            self._rvec = self._tvec = None
            return PoseCabeca(0.0, 0.0, 0.0)

        self._rvec, self._tvec = rvec, tvec
        rotacao, _ = cv2.Rodrigues(rvec)
        angulos = cv2.RQDecomp3x3(rotacao)[0]  # (inclinação, guinada, rolamento) em graus
        return PoseCabeca(guinada=float(angulos[1]), inclinacao=float(angulos[0]), rolamento=float(angulos[2]))

    # ------------------------------------------------------------------ #
    @staticmethod
    def desenhar(fotograma: np.ndarray, resultado: ResultadoRastreio) -> np.ndarray:
        """Desenha os contornos dos olhos e as íris sobre uma cópia do fotograma."""
        saida = fotograma.copy()
        for indices, medidas in ((OLHO_DIREITO, resultado.olho_direito), (OLHO_ESQUERDO, resultado.olho_esquerdo)):
            contorno = resultado.pontos[list(indices.contorno)].astype(np.int32)
            cv2.polylines(saida, [contorno], isClosed=True, color=(90, 220, 90), thickness=1, lineType=cv2.LINE_AA)
            centro = tuple(int(c) for c in medidas.centro_iris)
            cv2.circle(saida, centro, max(1, int(medidas.raio_iris)), (240, 200, 40), 1, cv2.LINE_AA)
            cv2.circle(saida, centro, 2, (40, 40, 240), -1, cv2.LINE_AA)
        return saida

    def fechar(self) -> None:
        """Liberta os recursos do MediaPipe."""
        self._detetor.close()

    def __enter__(self) -> "RastreadorOcular":
        return self

    def __exit__(self, *_: object) -> None:
        self.fechar()
