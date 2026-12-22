# Avaliação

Medições da versão 2.0 em comparação com a 1.0, com material público e fixo, para que
qualquer pessoa as possa repetir:

```bash
python -m human_tracker.avaliacao --combinacao efficientdet-lite0 mediapipe-full
```

## Máquina

AMD Ryzen 5 7520U (4 núcleos / 8 threads, sem GPU dedicada) · Windows 11 · Python 3.14.7 ·
ONNX Runtime 1.32.0 (CPU) · MediaPipe 1.5.0 · OpenCV 5.1. Portátil ligado à corrente,
sem outros processos pesados. Medido a 2026-12-22.

## Metodologia

| Métrica | Como é medida | Melhor |
|---|---|---|
| ms/fotograma (vídeo) | Pipeline completo (pessoas + pose + movimento) nos primeiros 200 fotogramas do vídeo de peões `vtest.avi` (768×576, ~6 pessoas pequenas por fotograma); mediana e percentil 95, sem os 5 primeiros | menor |
| Pessoas/fotograma | Média das pessoas mostradas após o rastreamento, no mesmo vídeo | maior* |
| Poses/fotograma | Média das poses desenhadas, no mesmo vídeo | maior* |
| Identidades mostradas | Pessoas diferentes que chegaram a ser mostradas no vídeo | ver nota |
| ms/fotograma (imagem) | Pipeline sem movimento na imagem `messi5.jpg` (548×342: um jogador em primeiro plano e 1–2 espectadores detetados), mais próxima do uso típico de webcam | menor |
| Tremor bruto / filtrado | A mesma imagem repetida 60× com ruído de sensor gaussiano (σ = 4). Deslocação média, em píxeis, das 12 articulações comuns aos dois esqueletos (ombros, cotovelos, pulsos, ancas, joelhos, tornozelos) entre fotogramas seguidos, sem e com o filtro One Euro. A pessoa não se mexe, por isso o ideal é 0 | menor |
| Articulações visíveis | Quantas dessas 12 articulações têm confiança ≥ 0,5 | maior |

\* Sem anotações de referência, "mais pessoas" não garante "mais pessoas reais". As
deteções extra do YOLOX foram inspecionadas visualmente: são pessoas reais (por
exemplo, duas pessoas lado a lado que o EfficientDet junta numa caixa).

**Identidades mostradas:** sobe quando o detetor encontra mais pessoas reais e também
quando a identidade de uma pessoa se parte. Só é comparável entre configurações com o
mesmo detetor.

A **v1.0** foi medida com o código do commit `ea91353` (o último antes desta versão,
extraído com `git archive`), com as mesmas métricas e os mesmos ficheiros.

## Resultados

| Configuração | Detetor | Pose | Vídeo: ms (mediana · p95) | Pessoas/fot. | Poses/fot. | Identidades | Imagem: ms (fps) | Tremor bruto (px) | Tremor filtrado (px) | Articulações (de 12) |
|---|---|---|---|---|---|---|---|---|---|---|
| **v1.0** `equilibrada` | EfficientDet-Lite0 | MediaPipe Full | 54 · 68 | 4,62 | 0,15 | 14 | 58 (17) | 2,48 | 0,49 | 12,0 |
| v2.0, mesmos modelos da v1 | EfficientDet-Lite0 | MediaPipe Full | 56 · 69 | 5,10 | 0,15 | 9 | 57 (18) | 2,48 | 0,49 | 12,0 |
| v2.0 `rapida` | EfficientDet-Lite0 | MediaPipe Lite | 53 · 65 | 5,10 | 0,19 | 9 | 56 (18) | 2,80 | 0,62 | 12,0 |
| **v2.0 `equilibrada`** (omissão) | YOLOX-tiny | RTMPose-s | 104 · 158 | 6,33 | 6,04 | 14 | 76 (13) | 0,83 | 0,15 | 12,0 |
| v2.0 `precisa` | YOLOX-tiny | RTMPose-m | 228 · 340 | 6,33 | 6,08 | 14 | 147 (7) | 0,67 | 0,12 | 12,0 |

## Leitura dos resultados

**Rastreador (mesmos modelos da v1).** Com o mesmo detetor e a mesma pose, o novo
rastreador (Kalman, algoritmo húngaro, duas fases) mostra **+10 % de pessoas por
fotograma** (5,10 contra 4,62), porque as deteções de confiança baixa já não fazem as
pessoas "piscar". Também tem **36 % menos identidades** (9 contra 14) para as mesmas
pessoas, ou seja, menos quebras de identidade. O tempo é o mesmo.

**Perfil por omissão (`equilibrada`) contra a v1:**

- **+37 % de pessoas encontradas** (6,33 contra 4,62 por fotograma), graças ao YOLOX
  Human-Art e ao rastreador.
- **Pose para praticamente todas as pessoas** do vídeo (6,04 poses por fotograma contra
  0,15). O MediaPipe quase não estima pose em pessoas pequenas/afastadas; o RTMPose
  trabalha dentro da caixa de cada pessoa, seja qual for o tamanho.
- **Articulações 3× mais estáveis antes de qualquer filtro** (0,83 contra 2,48 px) e
  3,3× depois do One Euro (0,15 contra 0,49 px).
- **Custo:** 13 fps em vez de 17 com poucas pessoas. No vídeo com ~6 pessoas por
  fotograma, 104 ms em vez de 54 ms, porque o RTMPose processa uma pose por pessoa.
  Quem precisar da velocidade da v1 tem o perfil `rapida`, que já beneficia do novo
  rastreador.

**`precisa`.** O RTMPose-m reduz o tremor bruto mais 19 % (0,67 contra 0,83 px) e tem
+5,2 AP no COCO (74,9 contra 69,7), mas custa ~2× o tempo em CPU. Recomenda-se com GPU
(`onnxruntime-directml` / `onnxruntime-gpu`) ou com poucas pessoas.

## Medições complementares

Detetores isolados, primeiros 120 fotogramas de `vtest.avi`, deteções com confiança ≥ 0,45:

| Detetor | ms/fotograma | Pessoas/fotograma |
|---|---|---|
| EfficientDet-Lite0 | 48 | 3,73 |
| EfficientDet-Lite2 | 138 | 4,41 |
| **YOLOX-tiny Human-Art** | 57 | **5,12** |
| YOLOX-m Human-Art (640×640) | 579 | — (impraticável em CPU) |

Modelos de pose isolados (ONNX Runtime, CPU, 8 threads): RTMPose-s 12 ms para 1 pessoa,
35 ms para 3; RTMPose-m 33 ms para 1 pessoa, 95 ms para 3.

Threads por sessão ONNX e afinação do Kalman: ver [DECISOES.md](DECISOES.md) (D4.1, D6).

## Precisão publicada (COCO val2017)

A precisão absoluta da pose não é refeita aqui, porque exigiria o conjunto de validação
COCO com anotações. Valores da tabela oficial do RTMPose (`open-mmlab/mmpose`,
`projects/rtmpose`, modelos Body7, 256×192):

| Modelo | AP |
|---|---|
| RTMPose-s | 69,7 |
| RTMPose-m | 74,9 |

## Limitações desta avaliação

- Duas amostras públicas só; não substituem uma avaliação com anotações (AP, MOTA/HOTA).
- Tempos medidos num único portátil, só com CPU; a GPU não foi medida.
- O tremor mede estabilidade com ruído de sensor numa pessoa parada, não exatidão.
