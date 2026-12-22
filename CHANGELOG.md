# Registo de alterações

Formato baseado em [Keep a Changelog](https://keepachangelog.com/pt-PT/1.1.0/); versões
segundo [SemVer](https://semver.org/lang/pt-BR/).

## [2.0.0] — 2026-12-22

Modelos mais precisos, rastreamento mais robusto, avaliação reproduzível e estrutura
profissional. Medições em [docs/AVALIACAO.md](docs/AVALIACAO.md); razões em
[docs/DECISOES.md](docs/DECISOES.md).

### Adicionado
- **Motor de pose RTMPose** (OpenMMLab, ONNX Runtime): RTMPose-s (69,7 AP COCO) e
  RTMPose-m (74,9 AP COCO), *top-down*, com todas as pessoas num só *batch*.
- **Detetor de pessoas YOLOX** treinado no Human-Art (`yolox-tiny`, `yolox-m`).
- **Rastreador com filtro de Kalman**, associação ótima (algoritmo húngaro) e associação
  em duas fases ao estilo ByteTrack (deteções fracas mantêm pessoas conhecidas).
- **Ficheiros de vídeo como fonte** (`--fonte video.mp4`), com tempo do próprio vídeo.
- Escolha livre de componentes: `--detetor`, `--pose`, `--dispositivo`
  (`auto`/`cpu`/`cuda`/`directml`/`coreml`).
- `--descarregar-modelos [perfil|todos]` para preparar a utilização sem Internet.
- Teclas **F** (painel de fps e tempos por etapa) e **ESPAÇO** (pausa).
- **Avaliação reproduzível**: `python -m human_tracker.avaliacao` (velocidade, pessoas,
  identidades, tremor das articulações), com amostras públicas verificadas.
- `pyproject.toml` (instalável, com os comandos `human-tracker` e `human-tracker-avaliar`),
  `requirements-dev.txt`, configuração do Ruff e do pytest, CI no GitHub Actions
  (Linux e Windows).
- Documentação: `docs/ARQUITETURA.md`, `docs/DECISOES.md`, `docs/AVALIACAO.md`.
- Testes: 24 → 60 (rastreador, transferência verificada, pré/pós-processamento ONNX,
  pipeline com componentes simulados, fontes de vídeo, integração com os modelos reais).

### Alterado
- Perfil por omissão `equilibrada`: YOLOX-tiny + RTMPose-s (antes EfficientDet-Lite0 +
  MediaPipe Full). O perfil `rapida` mantém só o MediaPipe; `precisa` usa RTMPose-m.
- Pacote `src/` renomeado para `human_tracker/` (instalável); `main.py` mantém-se.
- `Pipeline` separado da interface gráfica; a aplicação e a avaliação partilham-no.
- Pose independente do motor (`Esqueleto` MediaPipe 33 ou COCO 17); a suavização One
  Euro usa o número da pessoa quando o motor o fornece.
- Modelos transferidos de URLs com **versão fixa** e verificados por **SHA-256**, com
  espelho alternativo e escrita atómica (antes: URLs `latest` e verificação por tamanho).
- Cada sessão ONNX usa metade dos núcleos (2,5× mais rápido do que deixar ambas usar
  todos).
- A conversão BGR→RGB é feita uma vez por fotograma e partilhada pelos modelos.

### Removido
- Código da versão de rastreio ocular que já não era usado: texto Unicode com Pillow,
  ecrãs de calibração, miniaturas e o filtro EMA. A dependência `pillow` deixou de ser
  necessária.
- Constantes e métodos sem uso (`URL_MODELO_*`, `ajustar_confianca`).

### Corrigido
- Leitura de imagens em caminhos com caracteres não ASCII no Windows (`cv2.imread`
  falhava em `…\Área de Trabalho\…`).

## [1.0.0]

Primeira versão: EfficientDet-Lite + MediaPipe Pose, filtro One Euro, câmara assíncrona,
deteção de movimento robusta a mudanças de luz.
