# Limpeza morfológica e componentes conexos

Registro da Etapa 2 (morfologia): como a máscara da `segmentar()` é limpa e que componentes sobram para a seleção do marcador. Código em `src/segmentacao.py` (`limpar`, `componentes`); medição em `src/avaliar_morfologia.py`.

## Resumo

- A `limpar()` faz abertura e fechamento com elemento 3×3 em cruz (o `MORPH_ELLIPSE` 3×3 do OpenCV é o "+" de 5 px) e depois remove os componentes menores que 2000 px em 3840 × 2160 (500 px a 0,5).
- Nos 1035 quadros, não sobra nada além do marcador nem buraco nele, e a pose do marcador muda no máximo 0,29 mm e 0,21°.
- O botão vermelho de parada do robô sai pelo filtro de área, e não por uma abertura grande. A abertura 7×7, que também tiraria o botão, move o centroide até 0,9 mm e o θI até 0,6°.
- A `componentes()` devolve, para cada componente, área, centroide, caixa, ρ e θ da elipse equivalente (`pose.elipse_equivalente`), solidez, retangularidade e se ele toca a borda. É a entrada da `selecionar_marcador()`.

## O que há para limpar

Depois da `segmentar()` (r − max(g, b) > 85, a 0,5):

- **buracos no marcador:** quase nenhum. Até 5 px, em 66 dos 1035 quadros (pixels dentro do contorno externo do marcador que não estão na máscara). Um fechamento 3×3 basta;
- **Botão vermelho de parada de emergência, no suporte amarelo do robô:** até 33 px no video1 e 15 px no video2, sempre a 201–287 px do marcador e andando junto com ele;
- **restos da cruz do piso:** até 5 px por quadro (`docs/segmentacao.md`);
- **pontos isolados:** 1 a 2 px.

O marcador tem no mínimo 2177 px. Entre o maior resto (33 px) e o menor marcador há um fator de 66.

## Escolha

Saída de `python src/avaliar_morfologia.py` (todos os 1035 quadros dos dois vídeos). Os desvios são em relação ao marcador sem limpeza; "sobra" é qualquer componente além do marcador; "buraco" são pixels dentro do contorno externo do marcador que não estão na máscara.

| Limpeza | Quadros | Desvio do centroide (mm): mediana / p95 / máx | Desvio de θI (°): mediana / p95 / máx | Quadros com sobra | Maior sobra (px) | Quadros com buraco | Maior buraco (px) | Tempo (ms) |
|---|---|---|---|---|---|---|---|---|
| nada | 1035 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 477 | 33 | 66 | 5 | 0.00 |
| abertura 3×3 | 1035 | 0.03 / 0.07 / 0.21 | 0.04 / 0.10 / 0.25 | 242 | 32 | 58 | 5 | 0.91 |
| abertura 5×5 | 1035 | 0.06 / 0.17 / 0.50 | 0.07 / 0.22 / 0.58 | 20 | 27 | 37 | 2 | 0.98 |
| abertura 7×7 | 1035 | 0.08 / 0.24 / 0.92 | 0.11 / 0.32 / 0.57 | 0 | 0 | 31 | 2 | 1.19 |
| abertura 9×9 | 1035 | 0.11 / 0.35 / 1.27 | 0.14 / 0.45 / 1.80 | 0 | 0 | 25 | 2 | 1.59 |
| **limpar()** | 1035 | **0.03 / 0.09 / 0.29** | **0.05 / 0.10 / 0.21** | **0** | **0** | **0** | **0** | 4.88 |

- Para tirar o botão só com abertura, é preciso 7×7, e aí o centroide anda até 0,9 mm e o θI até 0,6°. O marcador tem ρ ≈ 1,9, então arredondar os cantos já gira a elipse.
- A `limpar()` usa abertura e fechamento pequenos (3×3 em cruz) só para pontos isolados, pontes finas e buracos, e tira o resto pela área. O efeito na pose fica no nível da abertura 3×3.
- Área mínima de 500 px a 0,5: fica 15 vezes acima do botão de parada e 4 vezes abaixo do menor marcador. Ela é definida em 3840 × 2160 (`AREA_MIN_COMPONENTE_ORIGINAL` = 2000) e escala com o quadrado da escala, que a `limpar()` tira da largura da máscara: numa máscara 4K o mínimo volta a ser 2000 px sem precisar passar a escala.
- Figura: `results/morfologia/limpezas.png` (desvio do centroide e do θI por limpeza).
- O tempo da `limpar()` vem quase todo dos componentes conexos. Os pequenos são apagados só dentro da própria caixa. Os tempos são desta máquina e mudam com a carga dela (numa rodada anterior, 2,9 ms para a `limpar()` e 0,56 ms para a abertura 3×3); a proporção, ~5 vezes a abertura 3×3, se mantém.

## Componentes para a seleção

Forma dos componentes da máscara sem limpeza, com pelo menos 10 px (`results/morfologia/componentes.csv`):

| Componente | Vídeo | Ocorrências | Área (px): mín / máx | ρ: mín / máx | Solidez: mín / máx | Retangularidade: mín / máx | Distância ao marcador (px): mín / máx |
|---|---|---|---|---|---|---|---|
| marcador | video1 | 675 | 2177 / 2496 | 1.82 / 2.04 | 0.93 / 0.99 | 0.88 / 0.98 | 0 / 0 |
| outros | video1 | 187 | 10 / 33 | 1.02 / 3.50 | 0.62 / 1.00 | 0.49 / 0.94 | 214 / 287 |
| marcador | video2 | 360 | 2266 / 2410 | 1.91 / 2.02 | 0.95 / 0.99 | 0.90 / 0.97 | 0 / 0 |
| outros | video2 | 26 | 10 / 15 | 1.02 / 1.99 | 0.92 / 1.00 | 0.63 / 0.94 | 201 / 205 |

- Solidez = área ÷ área do fecho convexo; retangularidade = área ÷ área do menor retângulo girado. As duas contam pixels.
- Os "outros" de 10 px ou mais são o botão de parada: ficam todos a 200–290 px do marcador.
- Depois da `limpar()`, a lista tem um componente só em todos os quadros: o marcador.

## Pendências para a seleção do marcador

Feitas na seleção do marcador (#13, `docs/selecao.md`):

- **Limites de forma**, com folga em relação ao marcador medido acima (área de 2177 a 2496 px, ρ ≥ 1,82, solidez ≥ 0,93, retangularidade ≥ 0,88): feito. A cruz cai pelo ρ (limite 1,6, entre a cruz pela metade, ≈ 1,38, e o marcador) e pela área.
- **Botão de parada:** feito. Ele cai pela área. A proximidade ao quadro anterior não o separaria, porque ele anda junto com o marcador, e na seleção ela só desempata.
- **Borda:** feito. Um componente que toca a borda do quadro é rejeitado (`toca_borda`), porque o marcador pode estar cortado e o centroide sai deslocado.
- **Buracos:** feito. O marcador escolhido é preenchido pelo contorno externo (`drawContours` com espessura −1).
- **Componentes conexos uma vez só:** feito, com a `limpar_e_listar()`, que o `main.py` usa (5,3 ms contra 7,9 ms).

Continua pendente:

- Pôr aqui a comparação da `limpar()` com o ground truth manual (`data/ground_truth/`), como validação contra uma referência independente.

## Como reproduzir

```bash
python src/avaliar_morfologia.py                      # todos os quadros dos vídeos de data/
python src/avaliar_morfologia.py data/video1.MP4 --passo 5
```
