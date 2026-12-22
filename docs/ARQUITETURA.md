# Arquitetura

Este documento descreve como o Human Tracker está organizado, como os dados circulam
por fotograma e como acrescentar novos modelos. As razões das escolhas técnicas estão
em [DECISOES.md](DECISOES.md); as medições, em [AVALIACAO.md](AVALIACAO.md).

## Visão geral

```mermaid
flowchart LR
    F[Fonte<br/>webcam ou vídeo] --> FG[Fotograma<br/>BGR + instante<br/>RGB calculado 1×]
    FG --> D[Detetor de pessoas<br/>YOLOX ou EfficientDet]
    FG --> P[Motor de pose<br/>RTMPose ou MediaPipe]
    FG --> M[Detetor de movimento<br/>MOG2]
    R -. caixas previstas<br/>Kalman .-> P
    D --> R[Rastreador<br/>Kalman + húngaro<br/>duas fases]
    P -. só MediaPipe:<br/>caixas das poses .-> R
    R --> S[ResultadoFotograma<br/>pessoas · poses · movimento · tempos]
    P --> S
    M --> S
    S --> UI[Aplicação<br/>desenho + teclado]
    S --> AV[Avaliação<br/>métricas]
```

O **pipeline** ([`human_tracker/pipeline.py`](../human_tracker/pipeline.py)) não tem
interface gráfica: recebe um `Fotograma` e devolve um `ResultadoFotograma`. A
aplicação de ecrã e a ferramenta de avaliação são dois clientes do mesmo pipeline,
o que permite testar e medir exatamente o código que corre ao vivo.

## Módulos

| Módulo | Responsabilidade |
|---|---|
| `aplicacao.py` | Linha de comandos, janela, teclado e desenho do estado/desempenho |
| `pipeline.py` | Perfis de qualidade, fábricas de componentes, orquestração paralela por fotograma |
| `fontes.py` | `Fotograma`, webcam (`FonteWebcam`) e ficheiro de vídeo (`FonteFicheiro`), `ler_imagem` |
| `camara.py`, `camara_assincrona.py` | Abertura robusta da webcam e leitura numa thread (sempre o fotograma mais recente) |
| `detetor_pessoas.py` | Tipos `Deteccao`/`Caixa`, IoU, fusão de deteções, detetor EfficientDet (MediaPipe), desenho |
| `detetor_yolox.py` | Detetor YOLOX Human-Art (ONNX): *letterbox* e mapeamento das caixas |
| `rastreador_pessoas.py` | Identidades estáveis: Kalman, associação húngara, duas fases (ByteTrack) |
| `pose.py` | `PoseCorporal` independente do motor, suavização One Euro por pessoa, desenho |
| `pose_mediapipe.py` | Motor MediaPipe PoseLandmarker (33 pontos, encontra as pessoas sozinho) |
| `pose_rtmpose.py` | Motor RTMPose (17 pontos COCO, *top-down*): recorte afim, *batch*, descodificação SimCC |
| `esqueletos.py` | Topologias MediaPipe 33 e COCO 17 (ligações, tronco, 12 articulações comparáveis) |
| `suavizacao.py` | Filtros One Euro (articulações) e Kalman de caixas |
| `detetor_movimento.py` | Regiões em movimento por subtração de fundo, robusta a mudanças de luz |
| `modelos.py` | Catálogo de modelos com versão fixa e SHA-256, transferência atómica com espelhos |
| `inferencia_onnx.py` | Sessões ONNX Runtime: escolha do acelerador (CUDA, DirectML, CoreML, CPU) e threads |
| `avaliacao.py` | Avaliação reproduzível dos perfis (`python -m human_tracker.avaliacao`) |
| `utilitarios.py` | Resolução do ecrã (DPI), janelas OpenCV e teclas |

## Um fotograma, passo a passo

1. **Fonte** — a webcam é lida noutra thread (`CamaraAssincrona`); o ciclo principal
   recebe sempre o fotograma mais recente e o instante do relógio monotónico. Num
   ficheiro de vídeo, todos os fotogramas são lidos por ordem e o instante é
   `índice / fps`, o que torna os resultados reproduzíveis.
2. **Fotograma** — a imagem é espelhada (só na webcam) e embrulhada num `Fotograma`. A
   versão RGB é calculada uma única vez e partilhada pelos modelos que a pedem.
3. **Inferência em paralelo** — duas threads correm o detetor de pessoas e o motor de
   pose; a thread principal corre o detetor de movimento. O MediaPipe e o ONNX Runtime
   libertam o GIL durante a inferência. Cada sessão ONNX usa metade dos núcleos, para
   os dois modelos não disputarem o CPU.
4. **Pose *top-down* sem esperar pela deteção** — com o RTMPose, as caixas usadas são as
   *previstas* pelo Kalman do rastreador para este instante (`RastreadorPessoas.prever`).
   O tempo por fotograma fica ≈ máx(deteção, pose) em vez da soma.
5. **Rastreamento** — as deteções entram no rastreador: primeiro as de confiança alta
   (associação ótima com o algoritmo húngaro), depois as de confiança baixa, que só
   continuam pessoas já confirmadas. Uma pessoa é mostrada após 2 deteções seguidas.
6. **Resultado** — com o RTMPose ficam só as poses de pessoas visíveis (cada pose tem o
   número da pessoa); com o MediaPipe, as caixas das poses que o detetor falhou são
   acrescentadas às deteções antes do rastreamento.

## Interfaces para estender

Um **detetor de pessoas** só precisa de:

```python
class MeuDetetor:
    nome: str
    def detetar(self, fotograma: Fotograma) -> list[Deteccao]: ...
    def fechar(self) -> None: ...
```

Um **motor de pose** só precisa de:

```python
class MeuMotor:
    nome: str
    esqueleto: Esqueleto          # ex.: COCO_17
    requer_caixas: bool           # True = top-down (recebe [(número, caixa)])
    def estimar(self, fotograma, alvos=None) -> list[PoseCorporal]: ...
    def reiniciar_suavizacao(self) -> None: ...
    def fechar(self) -> None: ...
```

Para o disponibilizar na linha de comandos:

1. acrescente o modelo a `MODELOS` em `modelos.py` (URL com versão fixa + SHA-256);
2. ligue o nome em `criar_detetor` / `criar_motor_pose` (`pipeline.py`) e nas tuplas
   `DETETORES` / `MOTORES_POSE`;
3. corra `python -m human_tracker.avaliacao --combinacao <detetor> <pose>` e registe o
   resultado em `docs/AVALIACAO.md`.

Os testes em `tests/test_pipeline.py` mostram componentes simulados que cumprem estas
interfaces sem precisar de modelos.

## Privacidade

Todo o processamento é local. Os fotogramas existem só em memória e são descartados;
nada é gravado nem enviado. A única ligação à rede é a transferência (única e
verificada) dos modelos e, na avaliação, das duas amostras públicas do OpenCV.
