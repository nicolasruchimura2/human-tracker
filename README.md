# Human Movement Tracker

Rastreador corporal em tempo real, pela webcam ou num ficheiro de vídeo. Combina
deteção de pessoas, pose corporal e movimento geral da imagem:

- mostra a etiqueta fixa **`human`** sobre as pessoas detetadas, sem IDs, contagens ou valores de confiança;
- desenha as articulações e ligações visíveis de braços, tronco e pernas;
- mostra **`movement`** a vermelho, sempre na mesma posição do ecrã, quando deteta movimento;
- continua a detetar movimento mesmo com a pessoa parcialmente fora do enquadramento ou sem pose estimável.

Todo o processamento é local. Vídeo e fotogramas não são gravados nem enviados.

**Tecnologias:** [RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose)
e YOLOX Human-Art (OpenMMLab) via [ONNX Runtime](https://onnxruntime.ai/), MediaPipe,
OpenCV, rastreamento Kalman + algoritmo húngaro ao estilo ByteTrack, filtro One Euro.

## Requisitos

- Python 3.10 ou superior;
- webcam (ou um ficheiro de vídeo);
- ligação à Internet no primeiro arranque, para transferir os modelos do perfil escolhido
  (uma única vez, para `modelos/`: ~40 MB no perfil `equilibrada`). Cada modelo é
  verificado por SHA-256.

## Instalação

Na pasta do projeto:

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Opcional: `python main.py --descarregar-modelos todos` transfere e verifica já todos os
modelos, para usar o programa sem Internet.

**GPU (opcional):** substitua `onnxruntime` por `onnxruntime-directml` (Windows, qualquer
GPU DirectX 12, incluindo integradas) ou `onnxruntime-gpu` (NVIDIA). O programa usa-a
sozinho (`--dispositivo auto`).

## Utilização

```bash
python main.py                            # webcam, perfil equilibrado
python main.py --qualidade precisa        # pose mais exata
python main.py --qualidade rapida         # máquinas mais modestas
python main.py --fonte 1                  # outra webcam
python main.py --fonte caminho/video.mp4  # ficheiro de vídeo
```

Depois de `pip install -e .`, o mesmo está disponível como `human-tracker`.

| Opção | Descrição |
|---|---|
| `--fonte F` | Índice da webcam (`0`, `1`, …) ou caminho de um vídeo; por omissão, a primeira webcam disponível |
| `--qualidade P` | `rapida`, `equilibrada` (omissão) ou `precisa` — ver abaixo |
| `--detetor D` | Substitui o detetor do perfil: `yolox-tiny`, `yolox-m`, `efficientdet-lite0`, `efficientdet-lite2` |
| `--pose M` | Substitui a pose do perfil: `rtmpose-s`, `rtmpose-m`, `mediapipe-lite`, `mediapipe-full`, `mediapipe-heavy` |
| `--dispositivo X` | `auto` (omissão), `cpu`, `cuda`, `directml` ou `coreml` (modelos ONNX) |
| `--sem-espelho` | Mostra a imagem da webcam sem espelhamento |
| `--sem-movimento` | Desliga a deteção de movimento |
| `--descarregar-modelos [perfil\|todos]` | Só transfere e verifica os modelos, e sai |
| `--detalhe` | Mensagens de depuração, incluindo fps e tempos a cada 5 s |
| `--versao` | Mostra a versão |

Teclas durante o rastreamento:

- `ESC` ou `Q`: sair;
- `E`: alternar o espelhamento;
- `B`: mostrar/ocultar as caixas à volta das pessoas;
- `F`: mostrar/ocultar o painel de desempenho (fps, tempo de cada etapa, modelos);
- `ESPAÇO`: pausar/continuar.

## O que aparece no ecrã

- **human**: pessoa identificada pelo detetor (ou, no perfil `rapida`, também pela pose). As articulações visíveis são desenhadas a verde.
- **movement**: alerta vermelho fixo quando há regiões móveis; as regiões detetadas são contornadas a vermelho.

O detetor de movimento é independente do detetor de pessoas: pode assinalar uma mão, um
braço ou outra parte em movimento mesmo sem uma pessoa inteira visível. Por isso,
movimento de objetos ou sombras e reflexos locais também podem ativar o alerta.
Mudanças de luz em toda a imagem (acender uma lâmpada, exposição automática da webcam)
são ignoradas.

## Perfis, precisão e desempenho

| Perfil | Detetor de pessoas | Pose | Pose: AP COCO¹ | Tempo por fotograma² | Tremor das articulações³ |
|---|---|---|---|---|---|
| `rapida` | EfficientDet-Lite0 | MediaPipe Lite (33 pontos) | — | 56 ms (18 fps) | 2,80 px |
| `equilibrada` (omissão) | YOLOX-tiny Human-Art | RTMPose-s (17 pontos) | 69,7 | 76 ms (13 fps) | 0,83 px |
| `precisa` | YOLOX-tiny Human-Art | RTMPose-m (17 pontos) | 74,9 | 147 ms (7 fps) | 0,67 px |

¹ Tabela oficial do RTMPose (COCO val2017). ² Portátil AMD Ryzen 5 7520U, só CPU, imagem
com poucas pessoas; o RTMPose demora mais com muitas pessoas. ³ Deslocação média sem
filtro numa pessoa parada com ruído de sensor (ideal: 0); com o filtro One Euro, 0,62 /
0,15 / 0,12 px.

Em relação à v1.0 (EfficientDet-Lite0 + MediaPipe Full), o perfil por omissão encontra
**+37 % de pessoas**, estima a pose de **praticamente todas** (antes, quase nenhuma pessoa
pequena tinha pose) e tem articulações **3× mais estáveis**. O custo é passar de 17 para
13 fps nesta máquina. Resultados completos e metodologia em
[docs/AVALIACAO.md](docs/AVALIACAO.md).

## Como o programa ganha precisão

- **RTMPose** (*top-down*): a pose é estimada dentro da caixa de cada pessoa, com um modelo
  treinado em 7 conjuntos públicos. Cada pose fica ligada a uma pessoa, e o filtro One
  Euro de cada pessoa nunca se mistura com o de outra.
- **YOLOX treinado só para pessoas**: encontra pessoas pequenas e separa pessoas lado a
  lado que um detetor genérico junta numa só caixa.
- **Rastreamento Kalman + húngaro + duas fases**: cada pessoa tem um filtro de Kalman que
  prevê onde estará; a associação é ótima (não troca identidades quando duas pessoas se
  cruzam); deteções fracas (pessoa meio tapada) mantêm a pessoa, mas nunca criam
  pessoas novas.
- **Pose e deteção em paralelo**: a pose usa as caixas previstas pelo Kalman, por isso não
  espera pelo detetor.
- **Câmara lida noutra thread**: processa-se sempre o fotograma mais recente, sem atraso
  acumulado.
- **Movimento robusto**: mudanças de luz em toda a imagem são ignoradas e o fundo é
  reaprendido depressa; pedaços do mesmo corpo em movimento são unidos numa só região.

Os detalhes e as razões de cada escolha estão em [docs/DECISOES.md](docs/DECISOES.md).

## Avaliar no seu computador

```bash
python -m human_tracker.avaliacao                     # os três perfis
python -m human_tracker.avaliacao --perfis equilibrada --combinacao yolox-m rtmpose-m
```

Transfere duas amostras públicas do OpenCV (verificadas por SHA-256) para `dados/` e
mede o tempo por fotograma, as pessoas encontradas, as identidades e o tremor das
articulações. A metodologia está em [docs/AVALIACAO.md](docs/AVALIACAO.md).

## Desenvolvimento

```bash
pip install -r requirements-dev.txt
ruff check .
python -m pytest
```

Os testes não precisam de webcam nem de rede. Os testes de integração com os modelos
reais (`tests/test_modelos_reais.py`) só correm se os modelos estiverem em `modelos/`.
A CI (GitHub Actions) corre o Ruff e os testes em Linux e Windows.

## Estrutura

```text
main.py                      # ponto de entrada (igual a python -m human_tracker)
human_tracker/
├── aplicacao.py             # linha de comandos, janela, teclado
├── pipeline.py              # perfis e processamento paralelo por fotograma (sem interface)
├── fontes.py                # webcam / ficheiro de vídeo, Fotograma
├── detetor_yolox.py         # detetor YOLOX Human-Art (ONNX)
├── detetor_pessoas.py       # deteções, EfficientDet (MediaPipe), fusão, desenho
├── rastreador_pessoas.py    # Kalman + húngaro + duas fases
├── pose_rtmpose.py          # RTMPose (ONNX, top-down, batch)
├── pose_mediapipe.py        # MediaPipe PoseLandmarker
├── pose.py                  # tipos da pose, suavização One Euro por pessoa, desenho
├── esqueletos.py            # MediaPipe 33 e COCO 17
├── suavizacao.py            # filtros One Euro e Kalman
├── detetor_movimento.py     # regiões em movimento (MOG2)
├── modelos.py               # catálogo de modelos: versão fixa, SHA-256, espelhos
├── inferencia_onnx.py       # ONNX Runtime: acelerador e threads
├── avaliacao.py             # avaliação reproduzível
├── camara.py, camara_assincrona.py, utilitarios.py
docs/                        # arquitetura, decisões técnicas, avaliação
tests/                       # 60 testes (unittest/pytest)
modelos/                     # modelos transferidos automaticamente (não versionados)
```

Mais detalhes em [docs/ARQUITETURA.md](docs/ARQUITETURA.md). Histórico em
[CHANGELOG.md](CHANGELOG.md).

## Limitações e próximos passos

- O RTMPose estima 17 articulações (sem dedos nem detalhe dos pés). Para mãos e pés, o
  MediaPipe (`--pose mediapipe-full`) dá 33 pontos, com menos estabilidade.
- Não se preveem partes do corpo ocultas ou fora do enquadramento.
- O detetor de movimento não distingue, por si só, se o movimento é de uma pessoa.
- Em CPU, o custo do RTMPose cresce com o número de pessoas. Com muitas pessoas, use
  `--qualidade equilibrada` ou uma GPU (`onnxruntime-directml`/`onnxruntime-gpu`).
- Possíveis passos: modelos com pés (Halpe-26), aceleração por GPU medida, exportação
  das articulações (CSV/JSON) e avaliação de precisão com anotações de referência.

## Licenças dos modelos

Os modelos não estão no repositório; são transferidos dos fornecedores originais:
MediaPipe (Google, Apache-2.0) e RTMPose/YOLOX (OpenMMLab, Apache-2.0). As amostras
de avaliação vêm do repositório do OpenCV.
