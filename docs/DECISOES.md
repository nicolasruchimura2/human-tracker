# Registo de decisões técnicas

Cada decisão segue o formato *contexto → decisão → consequências*. Os números vêm de
[AVALIACAO.md](AVALIACAO.md) ou das fontes indicadas.

---

## D1. RTMPose como motor de pose por omissão

**Contexto.** A v1 usava o MediaPipe PoseLandmarker (BlazePose). É leve, mas foi
pensado para uma pessoa perto da câmara: em pessoas pequenas ou afastadas raramente
devolve pose, e as articulações tremem bastante entre fotogramas.

**Decisão.** Usar o **RTMPose** (OpenMMLab; Jiang et al., 2023, arXiv:2303.07399),
modelos treinados em 7 conjuntos públicos (Body7), exportados em ONNX:

| Modelo | AP COCO val2017 (tabela oficial) | Parâmetros |
|---|---|---|
| RTMPose-s, 256×192 | 69,7 | 5,5 M |
| RTMPose-m, 256×192 | 74,9 | 13,6 M |

Fonte: README do projeto RTMPose em `open-mmlab/mmpose` (`projects/rtmpose`), tabela
*Body 2d (17 keypoints) — Body8*.

O perfil `equilibrada` usa o RTMPose-s e o `precisa` usa o RTMPose-m. O MediaPipe
continua disponível (`--qualidade rapida` ou `--pose mediapipe-*`).

**Consequências.**
- Medido aqui: com a mesma imagem e ruído de sensor, o tremor **bruto** das
  articulações é ~3× menor que o do MediaPipe Full, e há pose para quase todas as
  pessoas do vídeo de peões (o MediaPipe quase não encontra nenhuma).
- O esqueleto passa a ter 17 pontos (sem mãos e pés detalhados). Para isso foi criada a
  abstração `Esqueleto`; suavização, caixas e desenho funcionam com os dois.
- Por ser *top-down*, o custo cresce com o número de pessoas (um *batch* por fotograma).
- Nova dependência: `onnxruntime` (~17 MB) e modelos de 20–51 MB.

## D2. YOLOX Human-Art como detetor de pessoas por omissão

**Contexto.** O EfficientDet-Lite0 é um detetor genérico de 80 classes; falha pessoas
pequenas e junta numa só caixa pessoas lado a lado. O Lite2 encontra mais, mas é ~3×
mais lento.

**Decisão.** Usar o **YOLOX-tiny** treinado só para pessoas (conjunto Human-Art), o
detetor do pipeline oficial do RTMPose. O YOLOX-m fica disponível (`--detetor yolox-m`)
para quem tem GPU: em CPU custou 579 ms por fotograma nesta máquina.

**Consequências.** No vídeo de peões, o YOLOX-tiny encontrou ~37 % mais pessoas por
fotograma que o EfficientDet-Lite0 (5,1 contra 3,7), com tempo semelhante (57 ms contra
48 ms), e mais que o Lite2 (4,4 por fotograma, 138 ms). A inspeção visual confirmou que
as pessoas a mais são reais (por exemplo, duas pessoas lado a lado que o EfficientDet
junta).

## D3. Implementação própria do pré/pós-processamento ONNX (sem `rtmlib`)

**Contexto.** A biblioteca `rtmlib` oferece o RTMPose e o YOLOX prontos, mas declara
como dependências `opencv-python` **e** `opencv-contrib-python`, dois pacotes que
instalam o mesmo módulo `cv2` e entram em conflito com o MediaPipe. Além disso, passa a
imagem em BGR ao RTMPose, quando o `pipeline.json` oficial do modelo pede RGB
(`"to_rgb": true`).

**Decisão.** Implementar o recorte afim, a normalização, a descodificação SimCC e o
*letterbox* do YOLOX (~150 linhas), seguindo o `pipeline.json` incluído em cada modelo.

**Consequências.** Sem conflito de dependências. Com RGB, a confiança média das
articulações sobe de 0,548 para 0,571 na imagem de teste. Os testes
(`tests/test_onnx.py`) verificam que a descodificação inverte exatamente o recorte e que
o *letterbox* devolve as caixas na escala original. Todas as pessoas são processadas num
só *batch*, porque o eixo 0 do modelo é dinâmico.

## D4. Rastreador: Kalman + associação ótima + duas fases (estilo ByteTrack)

**Contexto.** A v1 associava pessoas de forma gulosa (o melhor par primeiro), com uma
velocidade estimada à mão e uma média exponencial nas caixas. Quando duas pessoas se
aproximam, a escolha gulosa pode trocar identidades. As deteções de confiança baixa
(pessoa meio tapada) eram descartadas, e a pessoa "piscava".

**Decisão.**
1. **Filtro de Kalman** de velocidade constante por pessoa (estado `cx, cy, w, h` e as
   velocidades), com ruído proporcional ao tamanho da caixa, como no SORT/BoT-SORT.
2. **Atribuição ótima** com o algoritmo húngaro (`scipy.optimize.linear_sum_assignment`).
3. **Duas fases** (Zhang et al., *ByteTrack*, ECCV 2022): as deteções ≥ 0,45 associam
   primeiro e podem criar pessoas; as deteções entre 0,25 e 0,45 só continuam pessoas já
   confirmadas.
4. Tentativas não confirmadas são descartadas logo no fotograma seguinte.

**Consequências.** Há testes para cada caso: o húngaro resolve o caso em que o guloso
deixaria uma pessoa sem par; duas pessoas que se cruzam mantêm os números; uma deteção
fraca mantém a pessoa; deteções fracas nunca criam pessoas. Os 24 testes da v1 (incluindo
a ausência de caixas fantasma) continuam a passar sem alterações. Nova dependência:
`scipy`.

### D4.1 Afinação do ruído do Kalman

Os valores do BoT-SORT (ruído de processo da posição 1/20 do tamanho, da velocidade
1/160) servem para associar. Aqui a caixa filtrada também é **mostrada**. Numa simulação
com ruído de medição σ = 4 px, com a pessoa parada e a arrancar e parar, comparou-se o
erro da caixa filtrada com o da caixa medida:

| Ruído de processo (posição · velocidade) | Erro parado | Erro ao arrancar/parar |
|---|---|---|
| 1/20 · 1/160 (BoT-SORT) | −30 % | −22 % |
| 1/40 · 1/160 | −40 % | −24 % |
| **1/80 · 1/80 (escolhido)** | **−36 %** | **−28 %** |
| 1/160 · 1/40 | −27 % | −24 % |

O valor 1/80 · 1/80 é o melhor compromisso entre os dois cenários.

## D5. Pose nas caixas previstas, em paralelo com a deteção

**Contexto.** Um estimador *top-down* precisa das caixas. Esperar pela deteção do
fotograma atual somaria os tempos (≈ 57 + 35 ms com várias pessoas).

**Decisão.** Estimar a pose nas caixas **previstas pelo Kalman** para o instante atual,
ao mesmo tempo que o detetor corre. As pessoas novas só são mostradas após 2 deteções,
por isso já têm previsão quando a pose é necessária.

**Consequências.** O tempo por fotograma fica ≈ máx(deteção, pose). Quando a caixa
prevista já não contém ninguém (pessoa saiu), a confiança média da pose cai e a pose é
descartada (`confianca_minima_pose = 0,35`), sem esqueletos fantasma.

## D6. Threads do ONNX Runtime: metade dos núcleos por sessão

**Contexto.** Por omissão, cada sessão ONNX usa todos os núcleos. Com duas sessões em
simultâneo (detetor e pose), disputam o CPU.

**Decisão.** `intra_op_num_threads = núcleos / 2` por sessão.

**Consequências.** Medido no perfil `equilibrada` (vídeo de peões, Ryzen 5 7520U, 8
núcleos lógicos):

| Threads por sessão | ms/fotograma (mediana) |
|---|---|
| 2 | 111 |
| **4** | **85** |
| 6 | 142 |
| 8 (omissão do ONNX Runtime) | 209 |

## D7. Modelos com versão fixa e SHA-256

**Contexto.** A v1 transferia os modelos de URLs `latest` e só verificava se o ficheiro
tinha mais de 1 MB. Uma atualização do fornecedor mudaria o comportamento sem aviso; um
ficheiro truncado com mais de 1 MB seria aceite.

**Decisão.** Catálogo único (`modelos.py`) com URL de versão fixa, SHA-256 do ficheiro
final, espelho alternativo (Hugging Face para os modelos OpenMMLab), transferência para
um ficheiro temporário e `os.replace` atómico. `--descarregar-modelos todos` prepara a
utilização sem Internet.

**Consequências.** Resultados reproduzíveis. Um ficheiro corrompido é detetado e
transferido de novo. Os ficheiros da v1 continuam válidos, porque têm o mesmo SHA-256
que as versões fixadas.

## D8. Aceleração por GPU opcional e automática

**Decisão.** `--dispositivo auto` escolhe CUDA, DirectML ou CoreML se o pacote
correspondente do ONNX Runtime estiver instalado, com o CPU como reserva.
`onnxruntime-directml` funciona com qualquer GPU DirectX 12 no Windows, incluindo
gráficas integradas.

**Consequências.** Sem alterações de código para tirar partido de uma GPU. Nesta máquina
não foi medido (só o CPU estava disponível no ONNX Runtime instalado).

## D9. Leitura de ficheiros com caminhos não ASCII

**Contexto.** No Windows, `cv2.imread` falha com caminhos como `…\Área de Trabalho\…`.

**Decisão.** `ler_imagem()` lê os bytes com `numpy.fromfile` e descodifica com
`cv2.imdecode`. Os modelos são passados em memória ao MediaPipe e ao ONNX Runtime pelo
mesmo motivo. O `cv2.VideoCapture` foi verificado e aceita estes caminhos.

## D10. Pipeline separado da interface

**Decisão.** `Pipeline.processar(Fotograma) → ResultadoFotograma`, sem janela. A
aplicação e a avaliação usam-no da mesma forma; as fontes (webcam e vídeo) partilham uma
interface.

**Consequências.** Testes de integração sem webcam nem janela (`tests/test_pipeline.py`).
Avaliação reproduzível sobre ficheiros de vídeo. É também a base para usos futuros
(servidor, gravação de métricas, outra interface).
