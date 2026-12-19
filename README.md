# Human Movement Tracker

Rastreador corporal em tempo real pela webcam. Combina deteção de pessoas, pose corporal e movimento geral da imagem:

- mostra a etiqueta fixa **`human`** sobre pessoas detetadas, sem IDs, contagens ou valores de confiança;
- desenha articulações e ligações visíveis de braços, tronco e pernas;
- mostra **`movement`** em vermelho, sempre na mesma posição do ecrã, quando deteta movimento;
- continua a detetar movimento mesmo se a pessoa estiver parcialmente fora do enquadramento ou a pose não puder ser estimada.

Todo o processamento é local. Vídeo e fotogramas não são gravados nem enviados.

## Requisitos

- Python 3.10 ou superior;
- webcam;
- ligação à Internet no primeiro arranque para transferir os modelos (uma única vez, para `modelos/`: ~14 MB no perfil `equilibrada`, ~38 MB no `precisa`).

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

Os modelos do perfil escolhido (por omissão `equilibrada`: `efficientdet_lite0.tflite` e `pose_landmarker_full.task`) são transferidos automaticamente uma vez para `modelos/`.

## Utilização

```bash
python main.py
```

O rastreamento começa diretamente. Para selecionar a webcam:

```bash
python main.py --camara 1
```

Opções:

| Opção | Descrição |
|---|---|
| `--camara N` | Seleciona o índice da webcam; por omissão, tenta as primeiras câmaras disponíveis |
| `--sem-espelho` | Mostra a imagem sem espelhamento |
| `--qualidade P` | `rapida`, `equilibrada` (por omissão) ou `precisa` — ver abaixo |
| `--detalhe` | Ativa mensagens de depuração, incluindo os fps a cada 5 s |

Teclas durante o rastreamento:

- `ESC` ou `Q`: sair;
- `E`: alternar o espelhamento;
- `B`: mostrar/ocultar as caixas à volta das pessoas.

## O que aparece no ecrã

- **human**: pessoa identificada pelo detetor ou pela pose. As articulações visíveis são desenhadas a verde.
- **movement**: alerta vermelho fixo quando há regiões móveis; as regiões detetadas são contornadas a vermelho.

O detector de movimento é independente do detector de pessoas: pode assinalar uma mão, braço ou outra parte em movimento mesmo sem uma pessoa inteira visível. Por isso, movimento de objetos ou sombras e reflexos locais também podem ativar o alerta. Mudanças de luz em toda a imagem (acender uma lâmpada, exposição automática da webcam) são ignoradas.

## Precisão e desempenho

| Perfil | Detetor de pessoas | Pose | Tempo por fotograma* |
|---|---|---|---|
| `rapida` | EfficientDet-Lite0 | Lite | ~50 ms |
| `equilibrada` | EfficientDet-Lite0 | Full | ~55 ms |
| `precisa` | EfficientDet-Lite2 (encontra ≈ 18 % mais pessoas pequenas/distantes) | Heavy | ~140 ms |

\* medido num portátil de 8 núcleos, sem GPU.

Como o programa ganha precisão:

- **Câmara lida noutra thread**: processa-se sempre o fotograma mais recente; os que ficariam em fila são descartados, por isso as caixas e as articulações não ficam atrasadas em relação à imagem.
- **Detetor e pose em paralelo**: os dois modelos correm ao mesmo tempo, enquanto a thread principal calcula o movimento.
- **Filtro One Euro nas articulações**: cada pessoa tem o seu filtro. Com a pessoa parada o tremor quase desaparece; em movimento o atraso fica abaixo de meio fotograma.
- **Fusão pose + detetor**: quem só for encontrado pelo modelo de pose também é marcado como `human`.
- **Associação com previsão de velocidade**: cada pessoa é procurada onde deverá estar no fotograma seguinte. Uma pessoa que deixa de ser detetada sai do ecrã ao fim de 3 fotogramas, sem deixar caixas "fantasma".
- **Movimento robusto**: mudanças de luz ou exposição em toda a imagem são ignoradas e o fundo é reaprendido depressa; pedaços do mesmo corpo em movimento são juntados numa só região.

Medições num vídeo de peões (`vtest.avi`, amostras do OpenCV) e em imagens com ruído de sensor simulado, antes → depois:

| Medida | Antes | Depois |
|---|---|---|
| Tremor das articulações com a pessoa parada | 1,79 px/fotograma | 0,23 px/fotograma |
| Ciclo completo (pessoas + pose + movimento) | 77 ms (13 fps) | 55 ms (18 fps), já com a pose Full |
| Caixas fantasma por fotograma (com fotogramas saltados) | 7,0 | 0,7 |
| Área marcada como movimento após uma mudança súbita de luz | 100 % | 1,7 % |

## Limitações e próximos passos

O PoseLandmarker estima articulações que consegue ver; não prevê atualmente partes ocultas ou fora do enquadramento. A deteção de movimento também não identifica por si só se o movimento pertence a uma pessoa. A previsão da postura completa a partir de um braço visível é um possível passo futuro, mas não faz parte desta versão.

## Estrutura relevante

```text
main.py
src/
├── camara_assincrona.py     # leitura da câmara numa thread (fotograma mais recente)
├── detetor_pessoas.py       # deteção, fusão com a pose e associação com previsão
├── detetor_movimento.py     # regiões em movimento, independente da pose
├── rastreador_corporal.py   # PoseLandmarker, filtro One Euro por pessoa e desenho
├── suavizacao.py            # filtros EMA e One Euro
├── modelos.py               # transferência dos modelos para modelos/
└── utilitarios.py           # câmara, janelas e utilitários partilhados
modelos/                     # modelos transferidos automaticamente
```

Para executar os testes:

```bash
python -m unittest discover -s tests -v
```
