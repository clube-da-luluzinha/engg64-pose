# Segmentação do marcador (v1)

Registro da Etapa 2 (segmentação): qual regra separa o marcador vermelho do resto do quadro e por que o limiar é 85. Código em `src/segmentacao.py` (`segmentar`); medição em `src/comparar_segmentacao.py`.

## Resumo

- O pipeline usa r − max(g, b) > 85 no quadro reduzido (`ESCALA = 0,5`). A alternativa em HSV fica no código só para a comparação.
- Com 85, o marcador mantém 99,4% do interior (mínimo de 97,4% num quadro) e a cruz do piso fica com 0,01% dos pixels.
- O concorrente do marcador é a cruz vermelha do piso, mais rosada. O matiz não separa os dois (H ≈ 0 nos dois); r − max(g, b) separa.
- O método de Otsu não serve: o marcador ocupa ~0,1% do quadro, o histograma não tem dois picos e o limiar sai em ~40, o que traz a cruz inteira.
- O HSV só tira a cruz com S ≥ 160, e aí perde metade do marcador em alguns quadros. Como S depende do brilho, o marcador se parte, e a pose a 0,5 chega a se afastar 33 mm da pose em 4K (`docs/escala.md`).
- Nos 1035 quadros dos dois vídeos, o marcador é sempre o maior componente da máscara, e da cruz sobram no máximo 5 px por quadro.

## Regras

| Método | Regra | Por quê |
|---|---|---|
| `diferenca` (padrão) | r − max(g, b) > `LIMIAR_VERMELHO` = 85 | R − G e R − B não dependem do brilho Y (`docs/escala.md`), então reflexo e sombra mexem pouco nela |
| `hsv` (alternativa) | (H ≤ 5 ou H ≥ 175) e S ≥ 160 e V ≥ 80 | o vermelho fica dos dois lados do 0 do matiz (0–179 no OpenCV); S é o único canal que separa a cruz |

A diferença é calculada com `cv2.subtract`, que satura em 0: onde g ou b passa de r, o resultado é 0, sem dar a volta no uint8.

## Regiões de referência

Não há gabarito manual. O `comparar_segmentacao.py` define as regiões de forma automática, em 104 quadros (1 a cada 10 dos dois vídeos), já reduzidos a 0,5:

- **marcador:** componente de r − max(g, b) > 40 que contém o núcleo (maior componente acima de 100), sem a borda de 2 px, onde o pixel mistura marcador e piso;
- **cruz:** pixels com r − max(g, b) > 40 numa janela fixa em torno da cruz (a câmera é fixa e a cruz fica no mesmo lugar nos dois vídeos), longe do marcador;
- **fundo:** o resto, longe do marcador e da janela da cruz.

A referência vem da própria diferença com um limiar baixo, então favorece um pouco o método `diferenca`. Os quadros de exemplo servem para conferir a olho.

## Histogramas

`results/segmentacao/histogramas.png`: r − max(g, b), H e S no marcador, na cruz e no fundo (densidade em escala log; linhas tracejadas nos limiares).

| Região | r − max(g, b): p1 / p5 / mediana / p99 / máx | H: mediana | S: mediana |
|---|---|---|---|
| marcador (interior) | 88 / 99 / 116 / 138 / 148 | 0 | 180 |
| cruz | 41 / 46 / 68 / 81 / 91 | −1 | 141 |
| fundo | −27 / −21 / −2 / 14 / 93 | 38 | 17 |

A cruz começa em 40 por construção (a região é definida por r − max(g, b) > 40). O máximo do fundo (93) vem do botão vermelho de parada do robô (video1, k = 250, componente de 28 px a 264 px do marcador): na amostra, todo pixel de fundo acima de 70 fica a 183–285 px do marcador, na região do robô.

- Em r − max(g, b), o marcador e a cruz quase não se sobrepõem: o p5 do marcador (99) fica acima do máximo da cruz (91).
- Em H, os dois ficam em torno de 0: o matiz não separa a cruz.
- Em S, as distribuições se sobrepõem entre ~100 e ~200.

## Escolha do limiar

`results/segmentacao/limiar.png` e `limiar.csv`, com todos os quadros juntos:

| Limiar | Interior do marcador retido (%) | Cruz incluída (%) | Fundo (px/quadro) |
|---|---|---|---|
| 60 | 100.00 | 72.32 | 240 |
| 70 | 99.97 | 38.25 | 26 |
| 75 | 99.91 | 15.81 | 14 |
| 80 | 99.75 | 3.06 | 10 |
| **85** | **99.37** | **0.01** | **4** |
| 90 | 98.58 | 0.00 | 3 |
| 95 | 97.07 | 0.00 | 0 |
| 100 | 94.06 | 0.00 | 0 |
| 110 | 77.16 | 0.00 | 0 |
| 120 | 27.44 | 0.00 | 0 |

85 é o menor limiar em que a cruz praticamente some; o marcador perde 0,6% do interior. Com 80 a cruz ainda põe 3% dos pixels, em componentes de até ~280 px; acima de 90 o marcador começa a perder o interior, que chega a se desfazer em 110–120.

A margem é pequena: o p1 do interior do marcador (88) e o máximo da cruz (91) ficam a poucos níveis do 85. Se a iluminação mudar, parte da cruz pode voltar e parte do marcador pode cair. Por isso a `limpar()` e a `selecionar_marcador()` têm de tratar o resto da cruz, em vez de contar só com o limiar.

## Conferência em todos os quadros

A amostra acima é de 1 quadro a cada 10. Com a `segmentar()` em todos os 1035 quadros dos dois vídeos, a 0,5 (`python src/comparar_segmentacao.py --conferir`, saída em `results/segmentacao/conferencia.csv`):

| Vídeo | Quadros | Marcador é o maior componente | Área do marcador (px) | ρ mínimo | Pixels da cruz por quadro: máx | Espúrios ≥ 20 px |
|---|---|---|---|---|---|---|
| video1 | 675 | em todos | 2177 a 2496 | 1,82 | 5 | 62 quadros (botão de parada) |
| video2 | 360 | em todos | 2266 a 2410 | 1,91 | 0 | nenhum |

ρ é a razão entre os eixos da elipse equivalente; os pixels da cruz são os da máscara na janela da cruz, longe do marcador. Nenhum quadro falhou: um quadro sem marcador de referência ou com a máscara vazia entraria no `conferencia.csv` como falha, com o motivo na coluna `falha`. O limiar 85 vale no vídeo inteiro, não só na amostra.

O único espúrio de 20 px ou mais é o botão vermelho de parada de emergência, no suporte amarelo do robô: aparece em 62 quadros do video1 (k = 195 a 494), com 20 a 33 px (~6 × 6 px), sempre a 221–286 px do marcador, andando junto com o robô. No video2 não há espúrio de 20 px ou mais.

## Comparação dos métodos

Saída de `python src/comparar_segmentacao.py`. "Espúrios" são componentes de pelo menos 20 px que não tocam o marcador.

| Vídeo | Método | Quadros | Interior do marcador retido (%): mediana / mín | Cruz incluída (%): mediana / máx | Fundo (px/quadro): mediana / máx | Espúrios por quadro: máx | Maior espúrio (px) | Segmentar (ms) |
|---|---|---|---|---|---|---|---|---|
| video1 | diferenca | 68 | 99.3 / 97.4 | 0.00 / 0.22 | 0 / 28 | 1 | 28 | 8.6 |
| video1 | hsv | 68 | 91.1 / 50.5 | 0.31 / 10.42 | 24 / 39 | 1 | 100 | 10.6 |
| video2 | diferenca | 36 | 99.9 / 99.3 | 0.00 / 0.00 | 0 / 14 | 0 | 0 | 7.9 |
| video2 | hsv | 36 | 91.5 / 47.9 | 1.45 / 42.42 | 20 / 37 | 2 | 595 | 10.5 |

- O `diferenca` ganha em todos os critérios.
- O HSV perde até metade do interior do marcador: no pior quadro (video2, k = 100), os pixels perdidos são os mais claros, de reflexo (V mediano 217 e S 140, contra V 164 e S 179 nos retidos). Com S ≥ 160 o marcador se parte em pedaços.
- O HSV ainda traz até 42% da cruz no fim do video2 (k = 290 a 350), quando o robô volta para perto dela.
- Os tempos são desta máquina, a 1920 × 1080.

Exemplos em `results/segmentacao/exemplos/` (contorno verde: `diferenca`; azul: `hsv`):

- `video1_k0000.png`: robô cortado na borda inferior; o marcador sai inteiro;
- `video1_k0337.png`: meio do percurso;
- `video1_k0560.png` e `video2_k0180.png`: cruz visível; o `diferenca` não pega nada dela;
- `video2_k0000.png` e `video2_k0359.png`: robô perto da cruz no início e no fim do video2; o `hsv` pega parte da cruz.

## Pendências para as próximas etapas

- **`limpar()` (morfologia):** restos da cruz (até 5 px por quadro) e o botão de parada do robô. O botão é uma mancha de ~6 × 6 px e pode sobreviver a uma abertura com elemento estruturante pequeno.
- **`selecionar_marcador()`:** a proximidade ao quadro anterior não rejeita o botão de parada, porque ele anda junto com o marcador; o que separa os dois é a área (≤ 33 px contra ≥ 2177 px) e a forma. Quando o robô passa em cima da cruz, os dois podem se tocar na máscara.
- **Relatório:** usar `histogramas.png` e `limiar.png` como figuras da segmentação. Explicar por que o Otsu falha e por que o matiz não basta.

## Como reproduzir

```bash
python src/comparar_segmentacao.py                     # todos os vídeos de data/, 1 quadro a cada 10
python src/comparar_segmentacao.py data/video2.MP4 --passo 5
python src/comparar_segmentacao.py --conferir          # conferência em todos os quadros
```

Os percentis da tabela dos histogramas vêm dos valores que o script junta para a figura (o fundo é amostrado em 2% dos pixels de cada quadro).
