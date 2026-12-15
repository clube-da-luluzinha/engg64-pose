# Análise de falhas: oclusão, borda e reflexo

Registro da tarefa "Analisar falhas (reflexos, oclusão, cruz, bordas) e ajustar parâmetros". Código em `src/analisar_falhas.py`; a contagem dos motivos de rejeição por vídeo foi para o `main.py`.

## Resumo

- Nos dois vídeos nenhum quadro falha (`docs/selecao.md`). Para ver como o pipeline falharia, as falhas foram provocadas em 207 quadros reais (1 a cada 5) e passadas pela `limpar_e_listar()` e pela `selecionar_marcador()`.
- **Borda:** o marcador que encosta na borda é sempre rejeitado, e a 10% da largura antes dela é sempre aceito com a pose intacta.
- **Oclusão:** a oclusão parcial nem sempre invalida o quadro. Até 30% do marcador coberto por um lado, ou 10% numa ponta, o quadro continua válido, com o centroide deslocado até 12 mm e 8 mm (θI até 1,5°). Daí em diante, o quadro cai por ρ ou por área. Um objeto que parte o marcador em dois invalida sempre o quadro.
- **Reflexo:** a margem do limiar 85 é pequena. Clarear o marcador 20% em direção ao branco ainda deixa 96% dos quadros válidos, mas com erro de até 12 mm e 8,4°; a 30%, o marcador some da máscara. Uma mancha central de reflexo é corrigida pelo preenchimento do contorno, mas a partir de 25% da área a solidez rejeita o quadro.
- **Parâmetros:** mantidos no pipeline. Dois ajustes foram medidos sem mudar o pipeline (as variantes só existem no script). O limiar 70 deixa a pose igual contra o ground truth (centroide 1,55 px em mediana, contra 1,69) e aguenta um reflexo bem mais forte; a cruz continua rejeitada. Medir a forma no componente preenchido resolve a mancha central de reflexo, mas aceita mais quadros com erro. A decisão é do grupo (fim do doc).
- `main.py` agora imprime, por vídeo, os motivos de rejeição dos quadros inválidos (`inválidos: nenhum` nos dois vídeos).

## Como as falhas foram provocadas

Em cada quadro, o marcador é selecionado como no pipeline. A pose dele é a referência, e cada caso é comparado com ela: "erro do centroide" é a distância no piso (mm, pela H_L) e "erro de θI" é a diferença do eixo, módulo 180°. Para comparar, o erro típico entre o pipeline e o ground truth é de 1,7 px, ~1,9 mm (`docs/ground_truth.md`).

| Falha | Como | Níveis |
|---|---|---|
| Oclusão, ponta | apaga da máscara o que fica além de uma reta perpendicular ao eixo maior, numa ponta | 10% a 60% do marcador |
| Oclusão, lado | o mesmo com uma reta paralela ao eixo, num lado | 10% a 60% |
| Oclusão, faixa | apaga uma faixa perpendicular ao eixo no meio, que parte o marcador em dois | 10% a 60% |
| Borda | desloca a máscara até o marcador encostar na borda esquerda e passar dela | −10% (controle) a 50% da largura fora |
| Reflexo, soma | soma Δ aos três canais do marcador no quadro colorido, antes da segmentação | Δ = 30 a 120 |
| Reflexo, clareia | q + a·(255 − q) no marcador todo | a = 0,1 a 0,4 |
| Reflexo, mancha | o mesmo com a = 0,8 num disco no centro do marcador | 10% a 50% da área |

## Resultados

Saída de `python src/analisar_falhas.py` (207 quadros: 135 do video1 e 72 do video2). "Válidos" é a fração de quadros em que a seleção ainda aceita um marcador; os erros são só desses.

### Oclusão

| Oclusão | Coberto | Válidos | Rejeitados por | Erro do centroide (mm): mediana / máx | Erro de θI (°): mediana / máx |
|---|---|---|---|---|---|
| ponta | 10% | 100% | — | 7,4 / 7,8 | 0,4 / 1,5 |
| ponta | 20% | 5% | ρ (196) | 15,1 / 15,4 | 0,9 / 1,3 |
| ponta | 30% | 0% | ρ | — | — |
| ponta | ≥ 40% | 0% | área | — | — |
| lado | 10% | 100% | — | 3,8 / 4,0 | 0,4 / 0,9 |
| lado | 20% | 100% | — | 7,6 / 7,9 | 0,3 / 1,1 |
| lado | 30% | 100% | — | 11,3 / 11,9 | 0,3 / 1,1 |
| lado | ≥ 40% | 0% | área | — | — |
| faixa | ≥ 10% | 0% | área (os dois pedaços ficam abaixo de 1500 px) | — | — |

- Cobrir uma ponta encurta o marcador, e o ρ cai abaixo de 1,6 com 20% a 30% coberto. Cobrir um lado deixa o ρ alto, e só a área rejeita, a partir de 40%.
- Antes da rejeição, o quadro é aceito com o centroide deslocado. O deslocamento é o esperado para um centroide de área: metade do que foi coberto, ao longo do eixo. Chega a 12 mm (lado, 30%) e 8 mm (ponta, 10%), 4 a 6 vezes o erro típico. Com 20% numa ponta, os poucos quadros ainda aceitos (5%) chegam a 15 mm. O θI quase não muda (≤ 1,5°).
- Logo, "marcador encoberto deixa o quadro inválido" só vale a partir de ~20% numa ponta ou ~40% num lado. Abaixo disso, a falha é uma pose aceita com erro de até ~15 mm.

### Borda

| Fora do quadro | Válidos | Rejeitados por | Erro do centroide (mm) |
|---|---|---|---|
| −10% (a ~7 px da borda) | 100% | — | 0,0 |
| 0% (encostado) | 0% | borda | — |
| 10%, 25%, 50% | 0% | borda | — |

- A regra da borda funciona como pensada: o marcador cortado nunca é aceito, e o marcador inteiro perto da borda não é rejeitado à toa.
- Ela é estrita: basta 1 px na borda. Com o marcador a 1 px dela, o fechamento 3×3 da `limpar()` já o estende até a borda, e o quadro cai; a 2 px, não. Nos vídeos, o mais perto que o marcador chega é 17 px (34 px em 3840 × 2160), no quadro 0 do video1, em que o robô está cortado na borda inferior.

### Reflexo

| Reflexo | Nível | Marcador retido: mediana / mín | Válidos | Rejeitados por | Erro do centroide (mm): mediana / máx | Erro de θI (°): mediana / máx |
|---|---|---|---|---|---|---|
| soma | Δ = 30 | 100% / 95% | 100% | — | 0,0 / 2,0 | 0,0 / 0,7 |
| soma | Δ = 60 | 99% / 75% | 94% | solidez (12) | 0,0 / 6,1 | 0,0 / 3,7 |
| soma | Δ = 90 | 95% / 52% | 69% | solidez (32), área (29), outros (3) | 0,4 / 7,5 | 0,2 / 6,3 |
| soma | Δ = 120 | 33% / 10% | 15% | marcador some (126), área (28), solidez (22) | 2,9 / 9,4 | 1,5 / 4,1 |
| clareia | a = 0,1 | 95% / 92% | 100% | — | 0,4 / 1,6 | 0,4 / 1,4 |
| clareia | a = 0,2 | 86% / 53% | 96% | área (8), retangularidade (1) | 1,1 / 12,1 | 0,8 / 8,4 |
| clareia | a = 0,3 | 5% / 0% | 13% | marcador some (149), área (32) | 3,1 / 6,4 | 2,7 / 7,5 |
| clareia | a = 0,4 | 0% | 0% | marcador some | — | — |
| mancha | 10% da área | 89% | 86% | solidez (28) | 0,0 / 0,0 | 0,0 / 0,0 |
| mancha | 25% | 74% | 0% | solidez | — | — |
| mancha | 50% | 52% | 0% | área | — | — |

- Somar brilho aos três canais não mexe em r − max(g, b) até o r saturar em 255. Por isso Δ = 30 não muda nada, e a falha só começa com Δ = 60, nos pixels mais claros do marcador.
- Clarear em direção ao branco multiplica r − max(g, b) por (1 − a). Com a mediana do marcador em 116 e o limiar em 85, o marcador começa a se desfazer com a ≈ 0,2 e some com a ≈ 0,3. É a margem pequena já registrada no `docs/segmentacao.md`. O pior caso aceito de toda a análise está aqui: com a = 0,2, um quadro passa com 12 mm e 8,4° de erro, porque o marcador perde a parte mais clara e o que sobra ainda tem a forma de retângulo.
- A mancha central abre um buraco no meio do marcador. Quando o quadro é aceito, o preenchimento pelo contorno externo fecha o buraco e a pose sai exata (erro 0,0). Mas a solidez e a área são medidas antes do preenchimento, então uma mancha de 25% já é rejeitada, embora a pose fosse sair certa.

## Exemplos

`results/falhas/exemplos_segmentacao.pdf` (figura de duas colunas, para o relatório): quadro RGB, máscara da `segmentar()` e marcador selecionado em três quadros de cada vídeo.

| Vídeo | k | O que mostra |
|---|---|---|
| video1 | 0 | robô cortado na borda inferior, marcador inteiro |
| video1 | 265 | o botão de parada no maior tamanho dos dois vídeos (33 px): está na máscara e não no selecionado |
| video1 | 674 | marcador no ponto mais perto da cruz do piso; a cruz não entra na máscara |
| video2 | 0 | início, robô perto da cruz |
| video2 | 100 | reflexo da lâmpada sobre o marcador (o quadro em que o HSV perde metade dele) |
| video2 | 307 | marcador no ponto mais perto da cruz no video2 |

## Ajustes de parâmetros

Os parâmetros do pipeline ficam como estão: com eles, os 1035 quadros dos dois vídeos são válidos e não há seleção incorreta na amostra rotulada. A análise acima aponta dois ajustes possíveis. Eles foram medidos com `python src/analisar_falhas.py --ajustes`, sem mudar o pipeline (as variantes só existem no script):

- **preenchido:** área, ρ, solidez e retangularidade medidas no componente depois de preencher os buracos (hoje são medidas antes);
- **limiar 70:** r − max(g, b) > 70 em vez de 85.

Mesmos 207 quadros, mais o k = 359 do video2, rotulado no ground truth (208 no total; 37 com ground truth).

### Nos quadros sem falha

| Ajuste | Válidos | Mudança na pose (mm / °): máx | Contra o GT: centroide (px) mediana / máx | Contra o GT: eixo de ψ (°) mediana / máx |
|---|---|---|---|---|
| atual | 100% | 0 / 0 | 1,69 / 5,45 | 1,54 / 4,81 |
| preenchido | 100% | 0 / 0 | 1,69 / 5,45 | 1,54 / 4,81 |
| limiar 70 | 100% | 1,31 / 1,77 | 1,55 / 4,97 | 1,52 / 5,10 |
| limiar 70 + preenchido | 100% | 1,31 / 1,77 | 1,55 / 4,97 | 1,52 / 5,10 |

- O preenchido não muda nada nos vídeos, porque depois da `limpar()` o marcador não tem buraco.
- O limiar 70 põe na máscara a borda do marcador que o 85 deixava de fora, e a pose muda até 1,3 mm e 1,8°. Contra o ground truth, os dois limiares empatam: o centroide fica um pouco mais perto (1,55 contra 1,69 px em mediana), e o eixo de ψ fica igual em mediana, com o máximo 0,3° maior.

### Nos reflexos

| Reflexo | Nível | atual: válidos / erro máx (mm, °) | preenchido | limiar 70 | limiar 70 + preenchido |
|---|---|---|---|---|---|
| clareia | a = 0,2 | 96% / 12,1, 8,4 | 96% / 12,1, 8,4 | 100% / 0,4, 0,7 | 100% / 0,4, 0,7 |
| clareia | a = 0,3 | 12% / 6,4, 7,5 | 12% / 6,4, 7,5 | 100% / 6,4, 4,0 | 100% / 6,4, 4,0 |
| clareia | a = 0,4 | 0% | 0% | 28% / 9,7, 5,6 | 29% / 10,8, 5,6 |
| mancha | 10% | 87% / 0,0, 0,0 | 100% / 0,0, 0,0 | 97% / 1,3, 1,8 | 100% / 1,3, 1,8 |
| mancha | 25% | 0% | 100% / 0,0, 0,0 | 0% | 100% / 1,3, 1,8 |
| mancha | 50% | 0% | 0% | 0% | 0% |
| soma | Δ = 90 | 69% / 7,5, 6,3 | 77% / 8,1, 10,0 | 82% / 5,8, 4,5 | 93% / 5,8, 5,8 |

- **Limiar 70:** é o ajuste que mais ajuda. O reflexo de 20% deixa de errar (12,1 mm e 8,4° caem para 0,4 mm e 0,7°), e o de 30%, que hoje derruba 88% dos quadros, passa a ser aceito em todos, com erro de até 6,4 mm e 4,0°.
- **Preenchido:** resolve a mancha central (25% da área passa de 0% a 100% de válidos, com a pose exata), mas também aceita mais quadros com reflexo forte: com Δ = 90, o erro máximo de θI sobe de 6,3° para 10,0°. Uma mancha de 50% já encosta na borda do marcador e vira uma reentrância, não um buraco, e nenhum ajuste a recupera.

### Com a cruz na máscara

Com os limiares 70 e 60, em que a cruz entra na máscara, a seleção com a forma medida no componente preenchido continua escolhendo o marcador nos 208 quadros (nenhum escolhido a mais de 20 px dele), como a seleção atual.

### Recomendação

O limiar 70 traz um ganho claro contra reflexos, sem perder nada contra o ground truth nem contra a cruz. Mas mudar o limiar muda todos os números do relatório (pose, métricas, figuras), que teriam de ser refeitos com a rodada oficial. A sugestão é manter 85 nos resultados e citar o limiar 70 na análise de falhas como a melhoria medida. O preenchido tem efeito só em manchas centrais, que não aparecem nos vídeos, e piora o erro com reflexo forte, então não vale aplicar.

## Como reproduzir

```bash
python src/analisar_falhas.py                       # vídeos de data/, 1 quadro a cada 5 (~10 min)
python src/analisar_falhas.py data/video1.MP4 --passo 15
python src/analisar_falhas.py --so-figura           # só a figura de exemplos
python src/analisar_falhas.py --ajustes             # só os dois ajustes possíveis (~10 min)
```

Saídas em `results/falhas/`: `falhas.csv` (uma linha por quadro, falha e nível), `ajustes.csv` (uma linha por quadro, ajuste e caso) e `exemplos_segmentacao.png`/`.pdf`.
