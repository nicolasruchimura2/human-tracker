"""Calibração de 9 pontos e modelo de regressão olhar → ecrã.

Fluxo
-----
1. Abre-se uma janela em ecrã inteiro com instruções e uma pré-visualização da câmara.
2. São apresentados 9 pontos (centro, 4 cantos e 4 bordas). Cada ponto:

   a. **desloca-se** suavemente da posição anterior (perseguição ocular, capta o foco);
   b. **encolhe** durante uma breve fixação (o olho estabiliza após a sacada);
   c. **recolhe amostras** enquanto um anel de progresso se completa.

   Só se aceitam amostras com rosto detetado e olhos abertos (EAR acima do limiar).
3. Os *outliers* de cada ponto são removidos com um *z-score* robusto baseado na
   mediana e no MAD (desvio absoluto mediano)::

       z_i = 0,6745 · (x_i − mediana(x)) / MAD(x)      → rejeita |z_i| > 3,0

   (0,6745 torna o MAD comparável ao desvio-padrão para dados normais.)
4. Treina-se uma regressão *Ridge* (com termos polinomiais opcionais)::

       ŷ = W · φ(x − x̄) + b,   min ‖Y − ŷ‖² + α ‖W‖²

   O grau do polinómio (1 ou 2) e o ``α`` são escolhidos por validação cruzada
   "deixa-um-ponto-de-fora" (``LeaveOneGroupOut``): cada um dos 9 pontos é previsto
   por um modelo treinado só com os outros 8, o que mede a capacidade de
   **generalizar** para zonas do ecrã não vistas, em vez de decorar os 9 alvos.
5. Mostra-se o erro por ponto e um ponto de teste em tempo real; o utilizador
   aceita (e guarda), repete ou cancela.

Persistência
------------
* ``<nome>.pkl`` — modelo treinado (carregamento instantâneo);
* ``<nome>.json`` — amostras, alvos, métricas e parâmetros, legível e portátil.
  Se o ``.pkl`` não puder ser lido (ex.: outra versão do scikit-learn), o modelo
  é retreinado automaticamente a partir do ``.json``.
"""

from __future__ import annotations

import json
import logging
import math
import pickle
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import sklearn
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, KFold, LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .rastreador_ocular import NOMES_CARACTERISTICAS, RastreadorOcular, ResultadoRastreio
from .suavizacao import FiltroEMA
from .utilitarios import (
    COR_ERRO,
    COR_SUCESSO,
    COR_TEXTO,
    COR_TEXTO_SECUNDARIO,
    TECLA_ENTER,
    TECLA_ESC,
    TECLA_ESPACO,
    Camara,
    colar_imagem,
    criar_janela_ecra_inteiro,
    criar_tela,
    destruir_janela,
    escrever_linhas,
    escrever_texto,
    janela_fechada,
    ler_tecla,
    miniatura,
)

registo = logging.getLogger(__name__)

VERSAO_FORMATO = 1
NOME_JANELA = "Rastreio Ocular | Calibrar"
PONTOS_MINIMOS_PARA_TREINO = 6

# Posições relativas (x, y): centro, depois os cantos e as bordas em sentido horário.
ORDEM_PONTOS: tuple[tuple[float, float], ...] = (
    (0.5, 0.5),
    (0.0, 0.0),
    (0.5, 0.0),
    (1.0, 0.0),
    (1.0, 0.5),
    (1.0, 1.0),
    (0.5, 1.0),
    (0.0, 1.0),
    (0.0, 0.5),
)


class CalibracaoCancelada(Exception):
    """Levantada quando o utilizador cancela a calibração (ESC ou fecho da janela)."""


@dataclass
class ConfiguracaoCalibracao:
    """Parâmetros da sessão de calibração."""

    margem: float = 0.07  # distância dos pontos às margens do ecrã (fração)
    duracao_deslocacao: float = 0.8  # s
    duracao_fixacao: float = 0.6  # s
    amostras_por_ponto: int = 30
    amostras_minimas: int = 12
    tempo_maximo_recolha: float = 6.0  # s
    tentativas_por_ponto: int = 2
    limiar_outliers: float = 3.0
    limiar_ear_recolha: float = 0.17


# --------------------------------------------------------------------------- #
# Modelo
# --------------------------------------------------------------------------- #
def _erro_euclidiano_medio(y_real: np.ndarray, y_previsto: np.ndarray) -> float:
    """Distância euclidiana média (píxeis) entre alvos e previsões."""
    return float(np.mean(np.linalg.norm(np.asarray(y_real) - np.asarray(y_previsto), axis=1)))


def _limitar_previsoes(
    previsoes: np.ndarray, limites_ecra: tuple[int, int] | None
) -> np.ndarray:
    """Aplica aos resultados de validação os mesmos limites usados pelo cursor."""
    resultado = np.asarray(previsoes, dtype=np.float64).copy()
    if limites_ecra is not None:
        largura, altura = limites_ecra
        resultado[:, 0] = np.clip(resultado[:, 0], 0, largura - 1)
        resultado[:, 1] = np.clip(resultado[:, 1], 0, altura - 1)
    return resultado


def _resumir_validacao_por_ponto(
    alvos: np.ndarray, previsoes: np.ndarray, grupos: np.ndarray
) -> tuple[dict[str, float], dict[str, list[float]]]:
    """Resume erros e previsões fora da amostra para cada alvo de calibração."""
    erros: dict[str, float] = {}
    previsoes_por_ponto: dict[str, list[float]] = {}
    for grupo in np.unique(grupos):
        mascara = grupos == grupo
        chave = str(int(grupo))
        erros[chave] = round(_erro_euclidiano_medio(alvos[mascara], previsoes[mascara]), 1)
        previsoes_por_ponto[chave] = np.mean(previsoes[mascara], axis=0).round(1).tolist()
    return erros, previsoes_por_ponto


def treinar_regressor(
    caracteristicas: np.ndarray,
    alvos: np.ndarray,
    grupos: np.ndarray,
    limites_ecra: tuple[int, int] | None = None,
) -> tuple[Pipeline, dict[str, object]]:
    """Treina o regressor olhar → ecrã e devolve ``(modelo, métricas)``.

    O *pipeline* é: centrar (sem dividir pela variância, ver
    ``ResultadoRastreio.vetor_caracteristicas``) → termos polinomiais → *Ridge*.
    """
    base = Pipeline(
        [
            ("centrar", StandardScaler(with_std=False)),
            ("polinomio", PolynomialFeatures(include_bias=False)),
            ("ridge", Ridge()),
        ]
    )
    grelha = {"polinomio__degree": [1, 2], "ridge__alpha": np.logspace(-3, 4, 15)}
    n_grupos = len(np.unique(grupos))
    validacao = LeaveOneGroupOut() if n_grupos >= 3 else KFold(n_splits=3, shuffle=True, random_state=0)
    avaliador = make_scorer(_erro_euclidiano_medio, greater_is_better=False)

    pesquisa = GridSearchCV(base, grelha, cv=validacao, scoring=avaliador, refit=True)
    pesquisa.fit(caracteristicas, alvos, groups=grupos)
    modelo: Pipeline = pesquisa.best_estimator_

    previsto_cv = _limitar_previsoes(
        cross_val_predict(Pipeline(modelo.steps), caracteristicas, alvos, groups=grupos, cv=validacao),
        limites_ecra,
    )
    previsto_treino = modelo.predict(caracteristicas)
    erros_por_ponto, previsoes_cv_por_ponto = _resumir_validacao_por_ponto(alvos, previsto_cv, grupos)

    metricas: dict[str, object] = {
        "grau_polinomio": int(pesquisa.best_params_["polinomio__degree"]),
        "alpha_ridge": float(pesquisa.best_params_["ridge__alpha"]),
        "erro_treino_px": round(_erro_euclidiano_medio(alvos, previsto_treino), 1),
        "erro_validacao_px": round(_erro_euclidiano_medio(alvos, previsto_cv), 1),
        "erro_por_ponto_px": erros_por_ponto,
        "previsao_validacao_por_ponto": previsoes_cv_por_ponto,
        "num_amostras": int(len(alvos)),
        "num_pontos": int(n_grupos),
    }
    return modelo, metricas


@dataclass
class ModeloOlhar:
    """Modelo de calibração: prevê ``(x, y)`` no ecrã a partir das características do olhar."""

    regressor: Pipeline
    largura_ecra: int
    altura_ecra: int
    limiar_ear: float
    caracteristicas: np.ndarray
    alvos: np.ndarray
    grupos: np.ndarray
    metricas: dict[str, object] = field(default_factory=dict)
    criado_em: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    @classmethod
    def treinar(
        cls,
        caracteristicas: np.ndarray,
        alvos: np.ndarray,
        grupos: np.ndarray,
        largura_ecra: int,
        altura_ecra: int,
        limiar_ear: float,
        criado_em: str | None = None,
    ) -> "ModeloOlhar":
        """Treina um modelo novo a partir das amostras de calibração."""
        regressor, metricas = treinar_regressor(
            caracteristicas, alvos, grupos, limites_ecra=(largura_ecra, altura_ecra)
        )
        modelo = cls(
            regressor=regressor,
            largura_ecra=largura_ecra,
            altura_ecra=altura_ecra,
            limiar_ear=limiar_ear,
            caracteristicas=caracteristicas,
            alvos=alvos,
            grupos=grupos,
            metricas=metricas,
        )
        if criado_em:
            modelo.criado_em = criado_em
        return modelo

    def prever(self, vetor: np.ndarray) -> tuple[float, float]:
        """Prevê a posição do olhar no ecrã, limitada aos limites do ecrã."""
        x, y = self.regressor.predict(np.asarray(vetor, dtype=np.float64).reshape(1, -1))[0]
        x = float(np.clip(x, 0, self.largura_ecra - 1))
        y = float(np.clip(y, 0, self.altura_ecra - 1))
        return x, y

    def descricao(self) -> str:
        """Resumo de uma linha para o menu."""
        erro = self.metricas.get("erro_validacao_px", "?")
        return f"calibrado em {self.criado_em.replace('T', ' ')} · erro estimado ≈ {erro} px"

    # ------------------------------------------------------------------ #
    def guardar(self, caminho_base: Path) -> tuple[Path, Path]:
        """Guarda o modelo em ``<base>.pkl`` e os dados em ``<base>.json``."""
        caminho_base = Path(caminho_base).with_suffix("")
        caminho_base.parent.mkdir(parents=True, exist_ok=True)
        caminho_pkl = caminho_base.with_suffix(".pkl")
        caminho_json = caminho_base.with_suffix(".json")

        dados = {
            "versao_formato": VERSAO_FORMATO,
            "criado_em": self.criado_em,
            "resolucao_ecra": [self.largura_ecra, self.altura_ecra],
            "limiar_ear": self.limiar_ear,
            "nomes_caracteristicas": list(NOMES_CARACTERISTICAS),
            "metricas": self.metricas,
            "amostras": [
                {"ponto": int(g), "alvo": [round(float(a[0]), 1), round(float(a[1]), 1)], "caracteristicas": [round(float(v), 6) for v in c]}
                for c, a, g in zip(self.caracteristicas, self.alvos, self.grupos)
            ],
        }
        caminho_json.write_text(json.dumps(dados, ensure_ascii=False, indent=1), encoding="utf-8")

        with caminho_pkl.open("wb") as ficheiro:
            pickle.dump(
                {"versao_formato": VERSAO_FORMATO, "versao_sklearn": sklearn.__version__, "regressor": self.regressor},
                ficheiro,
            )
        return caminho_pkl, caminho_json

    @classmethod
    def carregar(cls, caminho_base: Path) -> "ModeloOlhar":
        """Carrega a calibração. Retreina a partir do ``.json`` se o ``.pkl`` for incompatível.

        Atenção: só carregue ficheiros ``.pkl`` criados por si — o formato *pickle*
        pode executar código ao ser lido.
        """
        caminho_base = Path(caminho_base).with_suffix("")
        caminho_json = caminho_base.with_suffix(".json")
        caminho_pkl = caminho_base.with_suffix(".pkl")
        if not caminho_json.exists():
            raise FileNotFoundError(f"Ficheiro de calibração não encontrado: {caminho_json}")

        dados = json.loads(caminho_json.read_text(encoding="utf-8"))
        if list(dados.get("nomes_caracteristicas", [])) != list(NOMES_CARACTERISTICAS):
            raise ValueError("A calibração foi criada com outra versão do programa. Volte a calibrar.")

        amostras = dados["amostras"]
        caracteristicas = np.array([a["caracteristicas"] for a in amostras], dtype=np.float64)
        alvos = np.array([a["alvo"] for a in amostras], dtype=np.float64)
        grupos = np.array([a["ponto"] for a in amostras], dtype=np.int64)
        largura, altura = (int(v) for v in dados["resolucao_ecra"])

        regressor: Pipeline | None = None
        if caminho_pkl.exists():
            try:
                with caminho_pkl.open("rb") as ficheiro:
                    conteudo = pickle.load(ficheiro)  # noqa: S301 - ficheiro criado pelo próprio programa
                if conteudo.get("versao_sklearn") == sklearn.__version__:
                    regressor = conteudo["regressor"]
            except Exception as erro:  # noqa: BLE001
                registo.warning("Não foi possível ler %s (%s); a retreinar a partir do JSON.", caminho_pkl.name, erro)

        if regressor is None:
            registo.info("A retreinar o modelo a partir de %s...", caminho_json.name)
            return cls.treinar(caracteristicas, alvos, grupos, largura, altura, float(dados["limiar_ear"]), dados.get("criado_em"))

        metricas = dados.get("metricas", {})
        if "previsao_validacao_por_ponto" not in metricas:
            validacao = LeaveOneGroupOut() if len(np.unique(grupos)) >= 3 else KFold(
                n_splits=3, shuffle=True, random_state=0
            )
            previsto_cv = _limitar_previsoes(
                cross_val_predict(Pipeline(regressor.steps), caracteristicas, alvos, groups=grupos, cv=validacao),
                (largura, altura),
            )
            erros_por_ponto, previsoes_cv_por_ponto = _resumir_validacao_por_ponto(alvos, previsto_cv, grupos)
            metricas["erro_validacao_px"] = round(_erro_euclidiano_medio(alvos, previsto_cv), 1)
            metricas["erro_por_ponto_px"] = erros_por_ponto
            metricas["previsao_validacao_por_ponto"] = previsoes_cv_por_ponto

        return cls(
            regressor=regressor,
            largura_ecra=largura,
            altura_ecra=altura,
            limiar_ear=float(dados["limiar_ear"]),
            caracteristicas=caracteristicas,
            alvos=alvos,
            grupos=grupos,
            metricas=metricas,
            criado_em=dados.get("criado_em", ""),
        )


# --------------------------------------------------------------------------- #
# Filtragem de outliers
# --------------------------------------------------------------------------- #
def filtrar_outliers(amostras: np.ndarray, colunas: tuple[int, ...] = (0, 1, 2), limiar: float = 3.0) -> np.ndarray:
    """Devolve a máscara booleana das amostras **mantidas** (z-score robusto MAD)."""
    if len(amostras) < 4:
        return np.ones(len(amostras), dtype=bool)
    manter = np.ones(len(amostras), dtype=bool)
    for coluna in colunas:
        valores = amostras[:, coluna]
        mediana = np.median(valores)
        mad = np.median(np.abs(valores - mediana))
        if mad < 1e-9:
            continue
        z = 0.6745 * (valores - mediana) / mad
        manter &= np.abs(z) <= limiar
    return manter


# --------------------------------------------------------------------------- #
# Sessão interativa
# --------------------------------------------------------------------------- #
def _suavizar(t: float) -> float:
    """Curva de aceleração/desaceleração (*ease-in-out*) para t ∈ [0, 1]."""
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


class SessaoCalibracao:
    """Conduz a calibração interativa em ecrã inteiro."""

    def __init__(
        self,
        rastreador: RastreadorOcular,
        camara: Camara,
        largura_ecra: int,
        altura_ecra: int,
        configuracao: ConfiguracaoCalibracao | None = None,
    ) -> None:
        self.rastreador = rastreador
        self.camara = camara
        self.largura = largura_ecra
        self.altura = altura_ecra
        self.config = configuracao or ConfiguracaoCalibracao()
        margem_x = int(self.config.margem * largura_ecra)
        margem_y = int(self.config.margem * altura_ecra)
        self.alvos = [
            (margem_x + fx * (largura_ecra - 2 * margem_x), margem_y + fy * (altura_ecra - 2 * margem_y))
            for fx, fy in ORDEM_PONTOS
        ]

    # ------------------------------------------------------------------ #
    def executar(self) -> ModeloOlhar | None:
        """Executa a calibração completa. Devolve o modelo aceite, ou ``None`` se cancelada."""
        criar_janela_ecra_inteiro(NOME_JANELA)
        try:
            self._ecra_introducao()
            while True:
                caracteristicas, alvos, grupos, ears = self._recolher_todos_os_pontos()
                n_pontos = len(np.unique(grupos)) if len(grupos) else 0
                if n_pontos < PONTOS_MINIMOS_PARA_TREINO:
                    if self._ecra_mensagem(
                        [
                            "Não foi possível recolher amostras suficientes.",
                            f"Pontos válidos: {n_pontos} de {len(self.alvos)} (mínimo {PONTOS_MINIMOS_PARA_TREINO}).",
                            "Melhore a iluminação do rosto e evite reflexos nos óculos.",
                            "",
                            "R: repetir   ·   ESC: cancelar",
                        ],
                        COR_ERRO,
                    ):
                        continue
                    return None

                self._ecra_mensagem(["A treinar o modelo de regressão..."], COR_TEXTO, esperar_tecla=False)
                limiar_ear = float(np.clip(0.7 * np.median(ears), 0.12, 0.26))
                modelo = ModeloOlhar.treinar(caracteristicas, alvos, grupos, self.largura, self.altura, limiar_ear)
                registo.info(
                    "Calibração: grau=%s, α=%.3g, erro de treino=%.0f px, erro de validação=%.0f px",
                    modelo.metricas["grau_polinomio"],
                    modelo.metricas["alpha_ridge"],
                    modelo.metricas["erro_treino_px"],
                    modelo.metricas["erro_validacao_px"],
                )
                decisao = self._ecra_resultados(modelo)
                if decisao == "aceitar":
                    return modelo
                if decisao == "cancelar":
                    return None
        except CalibracaoCancelada:
            registo.info("Calibração cancelada pelo utilizador.")
            return None
        finally:
            destruir_janela(NOME_JANELA)

    # ------------------------------------------------------------------ #
    def _mostrar(self, tela: np.ndarray) -> int:
        """Mostra a tela, lê a tecla e trata o cancelamento."""
        cv2.imshow(NOME_JANELA, tela)
        tecla = ler_tecla(1)
        if tecla == TECLA_ESC or janela_fechada(NOME_JANELA):
            raise CalibracaoCancelada
        return tecla

    def _ecra_introducao(self) -> None:
        """Instruções + pré-visualização da câmara; espera ESPAÇO com o rosto detetado."""
        while True:
            fotograma = self.camara.ler()
            resultado = self.rastreador.processar(fotograma)
            tela = criar_tela(self.largura, self.altura)
            cx = self.largura // 2
            y = int(self.altura * 0.08)
            escrever_texto(tela, "Calibração do olhar — 9 pontos", (cx, y), 44, COR_TEXTO, "centro")
            escrever_linhas(
                tela,
                [
                    "Sente-se a 50–70 cm do ecrã, de frente, com o rosto bem iluminado.",
                    "Mantenha a cabeça o mais imóvel possível durante toda a calibração.",
                    "Siga cada ponto apenas com os olhos e fixe o centro até o anel ficar completo.",
                ],
                (cx, y + 80),
                26,
                COR_TEXTO_SECUNDARIO,
                "centro",
            )

            largura_mini = min(640, self.largura // 3)
            imagem = self.rastreador.desenhar(fotograma, resultado) if resultado else fotograma
            mini = miniatura(imagem, largura_mini)
            x_mini = cx - mini.shape[1] // 2
            y_mini = y + 220
            colar_imagem(tela, mini, x_mini, y_mini)

            y_estado = y_mini + mini.shape[0] + 30
            if resultado:
                escrever_texto(tela, "Rosto detetado", (cx, y_estado), 30, COR_SUCESSO, "centro")
                escrever_texto(tela, "Prima ESPAÇO para começar  ·  ESC para cancelar", (cx, y_estado + 60), 28, COR_TEXTO, "centro")
            else:
                escrever_texto(tela, self.rastreador.ultimo_motivo, (cx, y_estado), 30, COR_ERRO, "centro")
                escrever_texto(tela, "ESC para cancelar", (cx, y_estado + 60), 28, COR_TEXTO_SECUNDARIO, "centro")

            tecla = self._mostrar(tela)
            if tecla in (TECLA_ESPACO, TECLA_ENTER) and resultado:
                return

    def _recolher_todos_os_pontos(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
        """Percorre os 9 pontos e devolve ``(características, alvos, grupos, EARs)``."""
        lista_x: list[np.ndarray] = []
        lista_y: list[tuple[float, float]] = []
        lista_g: list[int] = []
        ears: list[float] = []
        origem = (self.largura / 2.0, self.altura / 2.0)

        for indice, alvo in enumerate(self.alvos):
            for tentativa in range(self.config.tentativas_por_ponto + 1):
                vetores, ears_ponto = self._recolher_ponto(indice, alvo, origem, tentativa)
                origem = alvo
                if len(vetores) >= self.config.amostras_minimas:
                    amostras = np.array(vetores)
                    manter = filtrar_outliers(amostras, limiar=self.config.limiar_outliers)
                    if manter.sum() >= self.config.amostras_minimas:
                        lista_x.extend(amostras[manter])
                        lista_y.extend([alvo] * int(manter.sum()))
                        lista_g.extend([indice] * int(manter.sum()))
                        ears.extend(np.array(ears_ponto)[manter].tolist())
                        registo.info(
                            "Ponto %d/%d: %d amostras (%d outliers removidos).",
                            indice + 1, len(self.alvos), int(manter.sum()), int((~manter).sum()),
                        )
                        break
                registo.warning("Ponto %d/%d: amostras insuficientes (tentativa %d).", indice + 1, len(self.alvos), tentativa + 1)
                if tentativa < self.config.tentativas_por_ponto:
                    self._aviso_temporario("Amostras insuficientes — vamos repetir este ponto.", 1.2)
            else:
                registo.warning("Ponto %d ignorado.", indice + 1)

        if not lista_x:
            return np.empty((0, len(NOMES_CARACTERISTICAS))), np.empty((0, 2)), np.empty(0, dtype=np.int64), []
        return np.array(lista_x), np.array(lista_y, dtype=np.float64), np.array(lista_g, dtype=np.int64), ears

    def _desenhar_alvo(self, tela: np.ndarray, posicao: tuple[float, float], raio_externo: float, progresso: float | None) -> None:
        centro = (int(posicao[0]), int(posicao[1]))
        cv2.circle(tela, centro, int(raio_externo), (70, 70, 230), 3, cv2.LINE_AA)
        cv2.circle(tela, centro, 10, (60, 60, 240), -1, cv2.LINE_AA)
        cv2.circle(tela, centro, 3, (255, 255, 255), -1, cv2.LINE_AA)
        if progresso is not None:
            cv2.ellipse(tela, centro, (30, 30), -90, 0, 360 * progresso, (90, 220, 90), 5, cv2.LINE_AA)

    def _recolher_ponto(
        self, indice: int, alvo: tuple[float, float], origem: tuple[float, float], tentativa: int
    ) -> tuple[list[np.ndarray], list[float]]:
        """Anima e recolhe as amostras de um ponto."""
        cfg = self.config
        vetores: list[np.ndarray] = []
        ears: list[float] = []
        inicio = time.monotonic()
        inicio_recolha: float | None = None
        texto_ponto = f"Ponto {indice + 1} de {len(self.alvos)}" + ("  (nova tentativa)" if tentativa else "")
        # Numa nova tentativa o ponto já está no sítio: salta-se a deslocação.
        duracao_deslocacao = cfg.duracao_deslocacao if tentativa == 0 else 0.0

        while True:
            fotograma = self.camara.ler()
            resultado: ResultadoRastreio | None = self.rastreador.processar(fotograma)
            decorrido = time.monotonic() - inicio
            tela = criar_tela(self.largura, self.altura)

            if decorrido < duracao_deslocacao:
                t = _suavizar(decorrido / duracao_deslocacao)
                posicao = (origem[0] + (alvo[0] - origem[0]) * t, origem[1] + (alvo[1] - origem[1]) * t)
                self._desenhar_alvo(tela, posicao, 34, None)
            elif decorrido < duracao_deslocacao + cfg.duracao_fixacao:
                fase = (decorrido - duracao_deslocacao) / cfg.duracao_fixacao
                self._desenhar_alvo(tela, alvo, 34 - 20 * _suavizar(fase), None)
            else:
                if inicio_recolha is None:
                    inicio_recolha = time.monotonic()
                valido = resultado is not None and resultado.ear_minimo >= cfg.limiar_ear_recolha
                if valido:
                    vetores.append(resultado.vetor_caracteristicas())
                    ears.append(resultado.ear_minimo)
                progresso = min(1.0, len(vetores) / cfg.amostras_por_ponto)
                pulso = 14 + 2 * math.sin(time.monotonic() * 10)
                self._desenhar_alvo(tela, alvo, pulso, progresso)
                if len(vetores) >= cfg.amostras_por_ponto or time.monotonic() - inicio_recolha > cfg.tempo_maximo_recolha:
                    return vetores, ears

            y_texto = int(self.altura * 0.28)
            escrever_texto(tela, texto_ponto, (self.largura // 2, y_texto), 24, COR_TEXTO_SECUNDARIO, "centro")
            if resultado is None:
                escrever_texto(tela, self.rastreador.ultimo_motivo, (self.largura // 2, y_texto + 40), 26, COR_ERRO, "centro")
            self._mostrar(tela)

    def _aviso_temporario(self, texto: str, duracao: float) -> None:
        fim = time.monotonic() + duracao
        while time.monotonic() < fim:
            self.camara.ler()  # mantém o *buffer* da câmara atualizado
            tela = criar_tela(self.largura, self.altura)
            escrever_texto(tela, texto, (self.largura // 2, int(self.altura * 0.3)), 30, COR_ERRO, "centro")
            self._mostrar(tela)

    def _ecra_mensagem(self, linhas: list[str], cor: tuple[int, int, int], esperar_tecla: bool = True) -> bool:
        """Mostra uma mensagem. Com ``esperar_tecla``, devolve ``True`` para R (repetir)."""
        tela = criar_tela(self.largura, self.altura)
        escrever_linhas(tela, linhas, (self.largura // 2, int(self.altura * 0.35)), 30, cor, "centro")
        if not esperar_tecla:
            cv2.imshow(NOME_JANELA, tela)
            ler_tecla(1)
            return False
        while True:
            tecla = self._mostrar(tela)
            if tecla in (ord("r"), ord("R")):
                return True

    def _ecra_resultados(self, modelo: ModeloOlhar) -> str:
        """Mostra o erro por ponto e um ponto de teste em tempo real.

        Devolve ``"aceitar"``, ``"repetir"`` ou ``"cancelar"``.
        """
        filtro = FiltroEMA()
        metricas = modelo.metricas
        erro_validacao = float(metricas["erro_validacao_px"])
        referencia_qualidade = min(self.largura, self.altura)
        qualidade, cor_qualidade = (
            ("boa", COR_SUCESSO) if erro_validacao < 0.08 * referencia_qualidade
            else ("razoável", (60, 190, 240)) if erro_validacao < 0.15 * referencia_qualidade
            else ("fraca — recomenda-se repetir", COR_ERRO)
        )
        previsoes_cv = metricas["previsao_validacao_por_ponto"]

        try:
            while True:
                fotograma = self.camara.ler()
                resultado = self.rastreador.processar(fotograma)
                tela = criar_tela(self.largura, self.altura)

                for indice, alvo in enumerate(self.alvos):
                    centro = (int(alvo[0]), int(alvo[1]))
                    mascara = modelo.grupos == indice
                    if not mascara.any():
                        cv2.drawMarker(tela, centro, (80, 80, 200), cv2.MARKER_TILTED_CROSS, 30, 2)
                        continue
                    previsao_cv = previsoes_cv.get(str(indice))
                    if previsao_cv is None:
                        cv2.drawMarker(tela, centro, (80, 80, 200), cv2.MARKER_TILTED_CROSS, 30, 2)
                        continue
                    medio = np.asarray(previsao_cv, dtype=np.float64)
                    ponto_medio = (int(medio[0]), int(medio[1]))
                    cv2.line(tela, centro, ponto_medio, (120, 120, 120), 1, cv2.LINE_AA)
                    cv2.circle(tela, centro, 12, (70, 70, 230), 2, cv2.LINE_AA)
                    cv2.drawMarker(tela, ponto_medio, (90, 220, 90), cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
                    erro = metricas["erro_por_ponto_px"].get(indice, metricas["erro_por_ponto_px"].get(str(indice)))
                    escrever_texto(tela, f"{erro} px", (centro[0], centro[1] + 22), 18, COR_TEXTO_SECUNDARIO, "centro")

                cx, y = self.largura // 2, int(self.altura * 0.2)
                escrever_texto(tela, "Calibração concluída", (cx, y), 40, COR_TEXTO, "centro")
                escrever_linhas(
                    tela,
                    [
                        f"Erro no treino: {metricas['erro_treino_px']} px   ·   "
                        f"validação cruzada (ponto excluído do treino): {erro_validacao:.0f} px",
                        f"Modelo: polinómio de grau {metricas['grau_polinomio']}, α = {metricas['alpha_ridge']:.3g}",
                    ],
                    (cx, y + 60),
                    24,
                    COR_TEXTO_SECUNDARIO,
                    "centro",
                )
                escrever_texto(tela, f"Qualidade: {qualidade}", (cx, y + 140), 28, cor_qualidade, "centro")
                escrever_linhas(
                    tela,
                    [
                        "Círculos vermelhos: alvos · cruzes verdes: previsão validada sem treinar nesse alvo.",
                        "Olhe à volta para testar: o ponto azul segue o seu olhar.",
                        "ENTER: aceitar e guardar   ·   R: repetir   ·   ESC: cancelar",
                    ],
                    (cx, int(self.altura * 0.68)),
                    26,
                    COR_TEXTO,
                    "centro",
                )

                if resultado is not None and resultado.ear_minimo >= modelo.limiar_ear:
                    x, y_olhar = filtro.atualizar(*modelo.prever(resultado.vetor_caracteristicas()))
                    cv2.circle(tela, (int(x), int(y_olhar)), 16, (240, 170, 40), -1, cv2.LINE_AA)
                    cv2.circle(tela, (int(x), int(y_olhar)), 16, (255, 255, 255), 2, cv2.LINE_AA)

                tecla = self._mostrar(tela)
                if tecla in (TECLA_ENTER, TECLA_ESPACO):
                    return "aceitar"
                if tecla in (ord("r"), ord("R")):
                    return "repetir"
        except CalibracaoCancelada:
            return "cancelar"
