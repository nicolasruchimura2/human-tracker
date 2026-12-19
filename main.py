"""Aplicação principal de rastreio ocular via webcam.

Menu:
    [1] Calibrar
    [2] Modo Rastreio em Tempo Real (com ponto no ecrã)
    [3] Gerar Mapa de Calor (Heatmap)
    [4] Controlo de Rato (Opcional / Modo Seguro)
    [0] Sair

Execução:
    python main.py                # menu interativo
    python main.py --modo 2       # entra diretamente num modo
    python main.py --camara 1     # escolhe a câmara n.º 1
"""

from __future__ import annotations

import os

# Reduz o ruído de registo das bibliotecas nativas (tem de ser antes dos imports).
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import argparse
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

for _fluxo in (sys.stdout, sys.stderr):  # garante acentos corretos na consola do Windows
    if hasattr(_fluxo, "reconfigure"):
        _fluxo.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np

from src.calibracao import ConfiguracaoCalibracao, ModeloOlhar, SessaoCalibracao
from src.controlo_rato import VK_ESC, VK_F8, VK_F9, VK_F12, ControladorRato, LeitorTeclasGlobais
from src.mapa_calor import capturar_ecra, carregar_imagem_fundo, gerar_mapa_calor, guardar_resultados
from src.motor_olhar import LeituraOlhar, MotorOlhar
from src.rastreador_ocular import RastreadorOcular
from src.suavizacao import FiltroEMA
from src.utilitarios import (
    COR_AVISO,
    COR_ERRO,
    COR_SUCESSO,
    COR_TEXTO,
    COR_TEXTO_SECUNDARIO,
    E_WINDOWS,
    Camara,
    ErroCamara,
    ativar_consciencia_dpi,
    colar_imagem,
    criar_janela_ecra_inteiro,
    criar_tela,
    destruir_janela,
    e_tecla_saida,
    escrever_linhas,
    escrever_texto,
    janela_fechada,
    ler_tecla,
    miniatura,
    obter_resolucao_ecra,
)

PASTA_PROJETO = Path(__file__).resolve().parent
CAMINHO_CALIBRACAO = PASTA_PROJETO / "dados" / "calibracao"
PASTA_RESULTADOS = PASTA_PROJETO / "resultados"

registo = logging.getLogger("rastreio_ocular")


class Aplicacao:
    """Coordena o menu e os quatro modos de funcionamento."""

    def __init__(self, argumentos: argparse.Namespace) -> None:
        ativar_consciencia_dpi()
        self.largura, self.altura = obter_resolucao_ecra()
        self.indice_camara: int | None = argumentos.camara
        self.caminho_calibracao = Path(argumentos.calibracao)
        self._rastreador: RastreadorOcular | None = None
        self.modelo: ModeloOlhar | None = self._carregar_calibracao()
        registo.info("Resolução do ecrã detetada: %dx%d", self.largura, self.altura)

    # ------------------------------------------------------------------ #
    # Recursos partilhados
    # ------------------------------------------------------------------ #
    def _carregar_calibracao(self) -> ModeloOlhar | None:
        if not self.caminho_calibracao.with_suffix(".json").exists():
            return None
        try:
            modelo = ModeloOlhar.carregar(self.caminho_calibracao)
        except (ValueError, KeyError, OSError) as erro:
            registo.warning("Calibração existente ignorada: %s", erro)
            return None
        if (modelo.largura_ecra, modelo.altura_ecra) != (self.largura, self.altura):
            registo.warning(
                "A calibração foi feita com o ecrã a %dx%d, mas o atual é %dx%d. Volte a calibrar.",
                modelo.largura_ecra, modelo.altura_ecra, self.largura, self.altura,
            )
            return None
        registo.info("Calibração carregada (%s).", modelo.descricao())
        return modelo

    @property
    def rastreador(self) -> RastreadorOcular:
        """Cria o rastreador apenas quando é necessário (o arranque do modelo demora ~1 s)."""
        if self._rastreador is None:
            print("A iniciar o MediaPipe...")
            self._rastreador = RastreadorOcular()
        return self._rastreador

    def _abrir_camara(self) -> Camara:
        print("A abrir a câmara...")
        return Camara(self.indice_camara)

    def _exigir_modelo(self) -> ModeloOlhar | None:
        if self.modelo is None:
            print("\n⚠  Ainda não existe calibração. Escolha primeiro a opção [1] Calibrar.\n")
        return self.modelo

    def fechar(self) -> None:
        """Liberta os recursos."""
        if self._rastreador is not None:
            self._rastreador.fechar()
        cv2.destroyAllWindows()

    # ------------------------------------------------------------------ #
    # Menu
    # ------------------------------------------------------------------ #
    def executar_menu(self) -> None:
        """Ciclo do menu no terminal."""
        acoes = {
            "1": self.modo_calibrar,
            "2": self.modo_rastreio,
            "3": self.modo_mapa_calor,
            "4": self.modo_controlo_rato,
        }
        while True:
            estado = self.modelo.descricao() if self.modelo else "sem calibração"
            print(
                "\n══════════════════════════════════════════════\n"
                "   RASTREIO OCULAR VIA WEBCAM\n"
                "══════════════════════════════════════════════\n"
                f"   Ecrã: {self.largura}x{self.altura}   ·   Estado: {estado}\n\n"
                "   [1] Calibrar\n"
                "   [2] Modo Rastreio em Tempo Real (com ponto no ecrã)\n"
                "   [3] Gerar Mapa de Calor (Heatmap)\n"
                "   [4] Controlo de Rato (Opcional / Modo Seguro)\n"
                "   [0] Sair\n"
            )
            try:
                escolha = input("Escolha uma opção: ").strip()
            except EOFError:
                return
            if escolha in ("0", "q", "Q", "sair"):
                return
            acao = acoes.get(escolha)
            if acao is None:
                print("Opção inválida. Escreva um número de 0 a 4.")
                continue
            self.executar_modo(acao)

    def executar_modo(self, acao: object) -> None:
        """Executa um modo tratando os erros comuns com mensagens amigáveis."""
        try:
            acao()  # type: ignore[operator]
        except ErroCamara as erro:
            print(f"\n✖  Problema com a câmara: {erro}\n")
        except RuntimeError as erro:
            print(f"\n✖  {erro}\n")
        finally:
            cv2.destroyAllWindows()
            cv2.waitKey(1)

    # ------------------------------------------------------------------ #
    # [1] Calibrar
    # ------------------------------------------------------------------ #
    def modo_calibrar(self) -> None:
        """Executa a calibração de 9 pontos e guarda o resultado."""
        rastreador = self.rastreador
        with self._abrir_camara() as camara:
            sessao = SessaoCalibracao(rastreador, camara, self.largura, self.altura, ConfiguracaoCalibracao())
            modelo = sessao.executar()
        if modelo is None:
            print("Calibração cancelada. A calibração anterior (se existir) mantém-se.")
            return
        caminho_pkl, caminho_json = modelo.guardar(self.caminho_calibracao)
        self.modelo = modelo
        print(
            f"\n✔  Calibração guardada em:\n   {caminho_pkl}\n   {caminho_json}\n"
            f"   Erro estimado: ≈ {modelo.metricas['erro_validacao_px']} px "
            f"(erro no treino: {modelo.metricas['erro_treino_px']} px)"
        )

    # ------------------------------------------------------------------ #
    # [2] Rastreio em tempo real
    # ------------------------------------------------------------------ #
    def _desenhar_referencias(self, tela: np.ndarray) -> None:
        """Desenha a grelha 3x3 discreta para ajudar a avaliar a precisão."""
        for fx in (0.07, 0.5, 0.93):
            for fy in (0.07, 0.5, 0.93):
                centro = (int(fx * self.largura), int(fy * self.altura))
                cv2.circle(tela, centro, 8, (70, 70, 70), 1, cv2.LINE_AA)
                cv2.circle(tela, centro, 2, (90, 90, 90), -1, cv2.LINE_AA)

    def _desenhar_olhar(self, tela: np.ndarray, leitura: LeituraOlhar, mostrar_bruto: bool) -> None:
        if leitura.ponto is None:
            return
        centro = (int(leitura.ponto[0]), int(leitura.ponto[1]))
        ativo = leitura.valido and not leitura.olhos_fechados
        cor = (240, 180, 40) if ativo else (120, 120, 120)
        cv2.circle(tela, centro, 40, cor, 2, cv2.LINE_AA)
        cv2.circle(tela, centro, 14, cor, -1, cv2.LINE_AA)
        if mostrar_bruto and leitura.ponto_bruto is not None:
            bruto = (int(leitura.ponto_bruto[0]), int(leitura.ponto_bruto[1]))
            cv2.circle(tela, bruto, 5, (60, 60, 220), -1, cv2.LINE_AA)

    def modo_rastreio(self) -> None:
        """Mostra em ecrã inteiro um ponto que segue o olhar."""
        modelo = self._exigir_modelo()
        if modelo is None:
            return
        nome = "Rastreio Ocular | Tempo real"
        rastreador = self.rastreador
        with self._abrir_camara() as camara:
            motor = MotorOlhar(rastreador, camara, modelo, FiltroEMA())
            criar_janela_ecra_inteiro(nome)
            mostrar_camara, mostrar_bruto = True, False
            fps, ultimo = 0.0, time.monotonic()
            try:
                while True:
                    leitura = motor.ler()
                    agora = time.monotonic()
                    fps = 0.9 * fps + 0.1 * (1.0 / max(1e-3, agora - ultimo))
                    ultimo = agora

                    tela = criar_tela(self.largura, self.altura, (24, 24, 26))
                    self._desenhar_referencias(tela)
                    self._desenhar_olhar(tela, leitura, mostrar_bruto)

                    escrever_linhas(
                        tela,
                        [
                            f"{fps:4.1f} fps   ·   suavização α = {motor.filtro.alpha_min:.2f}–{motor.filtro.alpha_max:.2f}",
                            "ESC/Q: sair   ·   C: câmara   ·   B: ponto bruto   ·   R: reiniciar filtro   ·   +/-: menos/mais suavização",
                        ],
                        (20, 16),
                        18,
                        COR_TEXTO_SECUNDARIO,
                    )
                    if leitura.resultado is None:
                        escrever_texto(tela, leitura.motivo, (self.largura // 2, int(self.altura * 0.3)), 30, COR_ERRO, "centro")
                    elif leitura.olhos_fechados:
                        escrever_texto(tela, "Olhos fechados", (self.largura // 2, int(self.altura * 0.3)), 26, COR_AVISO, "centro")

                    if mostrar_camara:
                        imagem = rastreador.desenhar(leitura.fotograma, leitura.resultado) if leitura.resultado else leitura.fotograma
                        mini = miniatura(imagem, min(320, self.largura // 6))
                        colar_imagem(tela, mini, self.largura - mini.shape[1] - 20, self.altura - mini.shape[0] - 20)

                    cv2.imshow(nome, tela)
                    tecla = ler_tecla(1)
                    if e_tecla_saida(tecla) or janela_fechada(nome):
                        break
                    if tecla in (ord("c"), ord("C")):
                        mostrar_camara = not mostrar_camara
                    elif tecla in (ord("b"), ord("B")):
                        mostrar_bruto = not mostrar_bruto
                    elif tecla in (ord("r"), ord("R")):
                        motor.filtro.reiniciar()
                    elif tecla in (ord("+"), ord("=")):
                        motor.filtro.ajustar_suavizacao(1.25)
                    elif tecla in (ord("-"), ord("_")):
                        motor.filtro.ajustar_suavizacao(0.8)
            finally:
                destruir_janela(nome)

    # ------------------------------------------------------------------ #
    # [3] Mapa de calor
    # ------------------------------------------------------------------ #
    @staticmethod
    def _perguntar_numero(pergunta: str, omissao: int, minimo: int, maximo: int) -> int:
        resposta = input(f"{pergunta} [{omissao}]: ").strip()
        if not resposta:
            return omissao
        try:
            return int(min(maximo, max(minimo, int(resposta))))
        except ValueError:
            print(f"Valor inválido; a usar {omissao}.")
            return omissao

    def _obter_fundo(self) -> np.ndarray | None:
        resposta = input(
            "Caminho de uma imagem de fundo (Enter = captura do ecrã atual, 'n' = fundo neutro): "
        ).strip().strip('"')
        if resposta.lower() == "n":
            return None
        if resposta:
            try:
                return carregar_imagem_fundo(Path(resposta), self.largura, self.altura)
            except (ValueError, OSError) as erro:
                print(f"✖  {erro}. A usar fundo neutro.")
                return None

        print("A captura do ecrã será feita dentro de 5 segundos.")
        print("Mude agora (Alt+Tab) para a janela ou página que pretende analisar...")
        for restante in range(5, 0, -1):
            print(f"  {restante}...", flush=True)
            time.sleep(1)
        fundo = capturar_ecra(self.largura, self.altura)
        if fundo is None:
            print("Não foi possível capturar o ecrã; a usar fundo neutro.")
        return fundo

    def modo_mapa_calor(self) -> None:
        """Grava o olhar sobre uma imagem e gera o mapa de calor."""
        modelo = self._exigir_modelo()
        if modelo is None:
            return
        duracao = self._perguntar_numero("Duração da gravação em segundos", 30, 5, 600)
        fundo = self._obter_fundo()
        rastreador = self.rastreador

        nome = "Rastreio Ocular | Mapa de calor"
        pontos: list[tuple[float, float, float]] = []
        with self._abrir_camara() as camara:
            motor = MotorOlhar(rastreador, camara, modelo, FiltroEMA(alpha_min=0.15, alpha_max=0.7))
            criar_janela_ecra_inteiro(nome)
            base = fundo if fundo is not None else criar_tela(self.largura, self.altura, (40, 40, 40))
            inicio = time.monotonic()
            mostrar_olhar = False
            try:
                while True:
                    leitura = motor.ler()
                    decorrido = leitura.instante - inicio
                    if decorrido >= duracao:
                        break
                    if leitura.valido and leitura.ponto is not None:
                        pontos.append((decorrido, leitura.ponto[0], leitura.ponto[1]))

                    tela = base.copy()
                    cv2.circle(tela, (self.largura - 150, 30), 8, (40, 40, 230), -1, cv2.LINE_AA)
                    escrever_texto(tela, f"A gravar · {duracao - decorrido:4.0f} s", (self.largura - 20, 16), 20, COR_TEXTO, "direita")
                    if leitura.resultado is None:
                        escrever_texto(tela, leitura.motivo, (self.largura // 2, 16), 22, COR_ERRO, "centro")
                    if mostrar_olhar and leitura.ponto is not None:
                        cv2.circle(tela, (int(leitura.ponto[0]), int(leitura.ponto[1])), 12, (240, 180, 40), 2, cv2.LINE_AA)

                    cv2.imshow(nome, tela)
                    tecla = ler_tecla(1)
                    if e_tecla_saida(tecla) or janela_fechada(nome):
                        print("Gravação terminada antes do tempo.")
                        break
                    if tecla in (ord("v"), ord("V")):
                        mostrar_olhar = not mostrar_olhar
            finally:
                destruir_janela(nome)

        if len(pontos) < 10:
            print("✖  Foram recolhidas poucas amostras do olhar; não é possível gerar o mapa de calor.")
            return

        duracao_real = pontos[-1][0]
        titulo = f"{len(pontos)} amostras · {duracao_real:.0f} s"
        imagem = gerar_mapa_calor(np.array([(x, y) for _, x, y in pontos]), self.largura, self.altura, fundo, titulo=titulo)
        prefixo = "mapa_calor_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        caminho_png, caminho_csv = guardar_resultados(imagem, pontos, PASTA_RESULTADOS, prefixo)
        print(f"✔  Mapa de calor guardado em:\n   {caminho_png}\n   {caminho_csv} (pontos do olhar)")

        nome_resultado = "Rastreio Ocular | Resultado"
        criar_janela_ecra_inteiro(nome_resultado)
        escrever_texto(imagem, "Prima qualquer tecla para fechar", (self.largura // 2, 16), 22, COR_TEXTO, "centro")
        cv2.imshow(nome_resultado, imagem)
        while ler_tecla(50) == -1 and not janela_fechada(nome_resultado):
            pass
        destruir_janela(nome_resultado)

    # ------------------------------------------------------------------ #
    # [4] Controlo de rato
    # ------------------------------------------------------------------ #
    def modo_controlo_rato(self) -> None:
        """Move o cursor do sistema com o olhar, com paragens de emergência."""
        modelo = self._exigir_modelo()
        if modelo is None:
            return
        teclas = LeitorTeclasGlobais()
        print(
            "\n⚠  MODO SEGURO — CONTROLO DE RATO PELO OLHAR\n"
            "   O cursor do sistema passará a seguir o seu olhar.\n"
            "   Paragem de emergência:\n"
            + ("     • F12 ou ESC, em qualquer janela\n" if teclas.disponivel else "     • ESC ou Q na janela de pré-visualização\n")
            + "     • Levar o rato físico a um canto do ecrã\n"
            "     • Ctrl+C neste terminal\n"
            + ("   F9: pausar/retomar   ·   F8: ativar/desativar cliques por piscadela\n" if teclas.disponivel else "   P: pausar/retomar   ·   K: ativar/desativar cliques (na janela de pré-visualização)\n")
            + "   Os cliques por piscadela começam DESATIVADOS. Uma piscadela intencional\n"
            "   dura entre 0,4 e 1,5 segundos (feche ambos os olhos de propósito).\n"
        )
        if input("Escreva S para continuar: ").strip().lower() != "s":
            print("Controlo de rato cancelado.")
            return

        controlador = ControladorRato(self.largura, self.altura)
        rastreador = self.rastreador
        nome = "Controlo de Rato"
        with self._abrir_camara() as camara:
            motor = MotorOlhar(rastreador, camara, modelo, FiltroEMA(alpha_min=0.06, alpha_max=0.5))
            for restante in range(3, 0, -1):
                print(f"  O controlo começa em {restante}...", flush=True)
                time.sleep(1)
            for codigo in (VK_ESC, VK_F8, VK_F9, VK_F12):  # ignora teclas premidas antes do arranque
                teclas.premida(codigo)

            cv2.namedWindow(nome, cv2.WINDOW_AUTOSIZE)
            try:
                cv2.setWindowProperty(nome, cv2.WND_PROP_TOPMOST, 1)
            except cv2.error:
                pass
            pausado, cliques = False, False
            print("✔  Controlo de rato ativo.")
            try:
                while True:
                    if teclas.premida(VK_F12) or teclas.premida(VK_ESC):
                        print("■  Paragem de emergência (tecla).")
                        break
                    if teclas.premida(VK_F9):
                        pausado = not pausado
                        print("Pausado." if pausado else "Retomado.")
                    if teclas.premida(VK_F8):
                        cliques = not cliques
                        print("Cliques por piscadela ATIVADOS." if cliques else "Cliques por piscadela desativados.")

                    leitura = motor.ler()
                    if not pausado and leitura.valido and leitura.ponto is not None:
                        controlador.mover(*leitura.ponto)
                    if cliques and not pausado and leitura.piscadela_intencional:
                        controlador.clicar()

                    imagem = rastreador.desenhar(leitura.fotograma, leitura.resultado) if leitura.resultado else leitura.fotograma
                    painel = miniatura(imagem, 360)
                    estado, cor = (("PAUSADO", COR_AVISO) if pausado else ("ATIVO", COR_SUCESSO))
                    escrever_texto(painel, f"Rato: {estado}", (10, 8), 18, cor)
                    escrever_texto(painel, f"Cliques: {'ligados' if cliques else 'desligados'}", (10, 32), 16, COR_TEXTO)
                    if leitura.resultado is None:
                        escrever_texto(painel, "Rosto não detetado", (10, 56), 16, COR_ERRO)
                    escrever_texto(
                        painel,
                        "F12/ESC: parar · F9: pausa · F8: cliques" if teclas.disponivel else "ESC/Q: parar · P: pausa · K: cliques",
                        (10, painel.shape[0] - 26),
                        14,
                        COR_TEXTO_SECUNDARIO,
                    )
                    cv2.imshow(nome, painel)
                    tecla = ler_tecla(1)
                    if e_tecla_saida(tecla) or janela_fechada(nome):
                        print("■  Controlo de rato terminado.")
                        break
                    if tecla in (ord("p"), ord("P")):
                        pausado = not pausado
                    elif tecla in (ord("k"), ord("K")):
                        cliques = not cliques
            except controlador.excecao_failsafe:
                print("■  Paragem de emergência: o rato foi levado a um canto do ecrã.")
            finally:
                destruir_janela(nome)


def criar_argumentos() -> argparse.ArgumentParser:
    """Define os argumentos de linha de comandos."""
    analisador = argparse.ArgumentParser(description="Rastreio ocular (estimativa do olhar) via webcam.")
    analisador.add_argument("--camara", type=int, default=None, help="índice da câmara (por omissão: deteção automática)")
    analisador.add_argument(
        "--calibracao", default=str(CAMINHO_CALIBRACAO), help="caminho base do ficheiro de calibração (sem extensão)"
    )
    analisador.add_argument("--modo", choices=["1", "2", "3", "4"], help="entra diretamente num modo, sem o menu")
    analisador.add_argument("--detalhe", action="store_true", help="mostra mensagens de depuração")
    return analisador


def main() -> int:
    """Ponto de entrada."""
    argumentos = criar_argumentos().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if argumentos.detalhe else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    if not E_WINDOWS:
        registo.info("Sistema não-Windows: as teclas globais de emergência não estão disponíveis.")

    aplicacao: Aplicacao | None = None
    try:
        aplicacao = Aplicacao(argumentos)
        if argumentos.modo:
            acoes = {"1": aplicacao.modo_calibrar, "2": aplicacao.modo_rastreio, "3": aplicacao.modo_mapa_calor, "4": aplicacao.modo_controlo_rato}
            aplicacao.executar_modo(acoes[argumentos.modo])
        else:
            aplicacao.executar_menu()
    except KeyboardInterrupt:
        print("\nInterrompido pelo utilizador (Ctrl+C).")
    except RuntimeError as erro:
        print(f"\n✖  {erro}")
        return 1
    finally:
        if aplicacao is not None:
            aplicacao.fechar()
    print("Até breve!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
