# Seleção do marcador e rejeição da cruz do piso

Registro da Etapa 3 (seleção do marcador): como a `selecionar_marcador()` escolhe o marcador entre os componentes da máscara limpa, por que os limites são esses e quando o quadro fica inválido. Código em `src/segmentacao.py` (`selecionar_marcador`, `motivo_rejeicao`, `limpar_e_listar`); medição em `src/avaliar_selecao.py`.

## Resumo

- Cada componente da máscara limpa passa por cinco limites de forma: não tocar a borda, área, ρ, solidez e retangularidade. Se sobrar mais de um, fica o mais perto do marcador do quadro anterior.
- Nos 1035 quadros dos dois vídeos, com o limiar do pipeline (85), todos os quadros são válidos, sempre com um candidato só.
- Contra o ground truth manual (37 quadros), 0 seleções incorretas: o centroide fica a 1,8 px em mediana e no máximo 5,5 px do rótulo.
- Com 85, a cruz nem chega à seleção (a `limpar()` tira o que sobra dela). No teste de estresse com limiares 70 e 60, em que a cruz entra na máscara em 798 e 927 quadros, ela é rejeitada em todos, e o escolhido é sempre o marcador.
- Quadro sem marcador aceito é inválido (`valido` = 0 no CSV), com o motivo no `estado`.
- A `limpar_e_listar()` faz a limpeza e a lista de componentes com um cálculo de componentes conexos só: 5,3 ms contra 7,9 ms calculando duas vezes.

## Regra

| Critério | Marcador medido (1035 quadros, a 0,5) | Limite | O que rejeita |
|---|---|---|---|
| Toca a borda | nunca | inválido | marcador cortado, com o centroide deslocado |
| Área | 2177 a 2496 px | 1500 a 3500 px | restos pequenos, manchas grandes |
| ρ | 1,82 a 2,04 | ≥ 1,6 | cruz (1,07 inteira, ≈ 1,38 pela metade) |
| Solidez | 0,93 a 0,99 | ≥ 0,85 | cruz, marcador colado em outra coisa |
| Retangularidade | 0,88 a 0,98 | ≥ 0,75 | cruz (< 0,6) |

- Os limites são testados nessa ordem, e o primeiro que falha é o motivo da rejeição (`segmentacao.MOTIVOS_REJEICAO`: `sem_componente`, `borda`, `area`, `rho`, `solidez`, `retangularidade`). Num quadro inválido, o `estado` guarda o motivo do maior componente.
- As áreas são definidas em 3840 × 2160 (6000 e 14000 px) e escalam com o quadrado da escala da máscara, como a área mínima da `limpar()`.
- Os limites ficam com folga em relação ao marcador medido: uma mudança pequena de iluminação ou de tamanho não derruba o marcador.
- **Desempate pela proximidade:** se mais de um componente passa, fica o mais perto do centroide do último marcador aceito; sem anterior, o maior. A proximidade só desempata, não rejeita: uma detecção errada não prende as seguintes, e o marcador é reencontrado depois de uma perda. Ela não separa o botão de parada do robô, que anda junto com o marcador, mas o botão já cai pela área.
- **Buracos:** o marcador escolhido é preenchido pelo contorno externo (`drawContours` com espessura −1), o que cobre buracos maiores que o fechamento 3×3 da `limpar()` não fecha. Nos dois vídeos não há nenhum depois da `limpar()`.
- **Borda:** o marcador não toca a borda em nenhum dos 1035 quadros. A regra cobre um vídeo em que o robô saia parcialmente do quadro.

## Resultados

Saída de `python src/avaliar_selecao.py` (todos os 1035 quadros dos dois vídeos).

### Pipeline (limiar 85)

| Vídeo | Quadros | Válidos | Motivos de rejeição | Candidatos por quadro: máx |
|---|---|---|---|---|
| video1 | 675 | 675 (100%) | nenhum | 1 |
| video2 | 360 | 360 (100%) | nenhum | 1 |

Com o `main.py` de ponta a ponta, os dois vídeos saem com 100% de quadros válidos.

### Contra o ground truth manual

Rótulos de `data/ground_truth/` (`docs/ground_truth.md`), centroide em 3840 × 2160. Seleção incorreta: centroide a mais de 20 px do rótulo, a tolerância do `avaliacao.selecoes_incorretas`.

| Vídeo | Quadros rotulados (visíveis) | Válidos | Erro do centroide (px): mediana / máx | Seleções incorretas |
|---|---|---|---|---|
| video1 | 23 | 23 | 1,81 / 5,45 | 0 |
| video2 | 14 | 14 | 1,18 / 3,73 | 0 |

Com 34 quadros sistemáticos e 0 erros, a taxa de seleções incorretas fica abaixo de 8,4% com 95% de confiança (`docs/ground_truth.md`).

### Teste de estresse: a cruz na máscara

Com o limiar 85, a cruz não chega à seleção, então a rejeição dela não é posta à prova nos vídeos. Para isso, o script repete a segmentação com limiares mais baixos, em que a cruz entra na máscara (com 60, 72% dos pixels dela; `docs/segmentacao.md`). "Escolheu outra coisa" é um escolhido a mais de 20 px do escolhido com 85 no mesmo quadro. A forma da cruz conta os componentes que tocam a janela da cruz, fora o marcador.

| Limiar | Quadros | Com a cruz na máscara | Válidos | Escolheu outra coisa | Cruz: área (px) / ρ máx / retangularidade máx | Cruz rejeitada por |
|---|---|---|---|---|---|---|
| 85 | 1035 | 0 | 1035 (100%) | 0 | — | — |
| 80 | 1035 | 0 | 1035 (100%) | 0 | — | — |
| 70 | 1035 | 798 | 1035 (100%) | 0 | 501–1274 / 2,09 / 0,59 | área: 798 |
| 60 | 1035 | 927 | 1035 (100%) | 0 | 520–1875 / 1,87 / 0,56 | ρ: 791; área: 136 |

- Com 70, a cruz entra em pedaços menores que 1500 px e cai pela área. Alguns pedaços (um braço só) têm ρ de até 2,09, então o ρ sozinho não bastaria: a área e a retangularidade (no máximo 0,59) os separam.
- Com 60, a cruz chega inteira (até 1875 px, dentro da faixa de área) e cai pelo ρ: entre os pedaços com área de 1500 px ou mais, o ρ máximo é 1,43, a solidez máxima 0,52 e a retangularidade máxima 0,47. Os três critérios a rejeitariam sozinhos.
- Nenhum pedaço de cruz passa em mais de um dos quatro limites (área, ρ, solidez, retangularidade), em nenhum limiar: os que têm área na faixa têm ρ ≤ 1,43, e os que têm ρ ≥ 1,6 têm área ≤ 1032 px. A rejeição não depende de um critério só (contagem feita no `cruz.csv`, revisão da Amanda no #13).

### Tempo

Limpeza, lista de componentes e seleção num quadro a 0,5 (mediana de 27 quadros do video1, 5 repetições, nesta máquina):

| Caminho | Tempo (ms) |
|---|---|
| `limpar_e_listar()` + `selecionar_marcador(..., listados)` | 5,3 |
| `limpar()` + `selecionar_marcador()` (componentes calculados de novo) | 7,9 |

A diferença, ~2,6 ms, é um cálculo de componentes conexos (~2,9 ms a 1920 × 1080). As duas formas dão a mesma máscara do marcador. O `main.py` usa a primeira.

## Pendências

- **Análise de falhas (11/12):** nos dois vídeos não há quadro inválido com o limiar 85. O motivo no `estado` e as colunas `motivo` e `n_candidatos` do `results/selecao/selecao.csv` servem para analisar falhas em outros vídeos ou com outro limiar.
- **Relatório:** a tabela do teste de estresse mostra que a seleção não depende só do limiar da segmentação, que tinha margem pequena (`docs/segmentacao.md`).

## Como reproduzir

```bash
python src/avaliar_selecao.py                       # todos os quadros dos vídeos de data/
python src/avaliar_selecao.py data/video1.MP4 --passo 5
```

O tempo da tabela é de uma medição à parte, com os quadros já decodificados: durante o `avaliar_selecao.py`, a decodificação do vídeo 4K disputa a CPU e infla os tempos.
