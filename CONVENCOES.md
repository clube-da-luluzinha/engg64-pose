# Convenções do projeto

Este arquivo e o `src/convencoes.py` são o contrato entre os módulos. O `.py` é a fonte da verdade; este texto só explica. Mudou alguma coisa aqui? Abra um PR e marque as outras duas.

## Coordenadas e ângulos

| Item | Convenção |
|---|---|
| Eixos da imagem | Origem no canto superior esquerdo, u → direita, v → baixo (padrão OpenCV) |
| Centro de pixel | Inteiro, contando a partir de 0: o pixel (0, 0) cobre [−0,5; 0,5]. Se a H_L tiver sido estimada contando a partir de 1 (MATLAB), o deslocamento é de 1 px, menos de 1,1 mm |
| θI | A partir de +u, girando de +u para +v. Com v para baixo, θI positivo aparece **horário** na tela. Intervalo (−π/2, π/2] |
| Escala | Processamos quadros reduzidos por `ESCALA` = 0,5 (1920 × 1080; a cor dos vídeos já vem nessa resolução, ver `src/escolher_escala.py`), mas uc, vc no CSV estão **sempre em 3840 × 2160**. Converter só com `para_original()` / `para_reduzida()` |
| Homografia | `s[u, v, 1]ᵀ = H_L · [XW, YW, 1]ᵀ` (Eq. 2), de mundo (mm, ZW = 0) para imagem **original** (px). A pose usa H_L⁻¹ (Eqs. 4–6). H_L (Eq. 3) está em `data/H.txt`. A H_L é afim (última linha [0 0 1]), então s = 1 sempre; o código normaliza mesmo assim, como manda a Eq. 4 |
| Pré-condição da H_L | Só vale para o quadro em paisagem, 3840 × 2160, como o enunciado define. Se o quadro lido tiver outro tamanho ou vier girado (o OpenCV pode aplicar o metadado de rotação do vídeo), a H_L não se aplica |
| Eixos do mundo | Origem sob a câmera, perto do centro da imagem (px 1952,6; 1081,8). +XW aponta para **cima** na imagem (−v) e +YW para a **esquerda** (−u). Escalas diferentes nos dois eixos: **1,099 mm/px em u** (ao longo de YW) e **1,083 mm/px em v** (ao longo de XW), 1,5% de diferença. Distância em pixels não se converte com um fator único: use sempre a H_L. Os sinais de θI e ψ são opostos: um giro horário na tela aumenta θI e diminui ψ (ψ ≈ −90° − θI, mód. 180°: a relação não resolve a ambiguidade). Por causa das duas escalas, a diferença chega a 0,42° |
| ψ | Frente do robô a partir de +XW, em (−π, π], com a ambiguidade de 180° já resolvida. Frente = lado da barra preta do sensor, o sentido em que o robô anda. A frente é decidida por trecho (quadros válidos separados por mais de `LACUNA_MAX_QUADROS` = 15 inválidos): pelo movimento (`pose.orientar_pelo_movimento`), menos no 1º trecho quando há `--psi-inicial`; dentro do trecho, pela continuidade (`pose.resolver_ambiguidade`). Para plotar, `graficos.psi_continuo_graus` (unwrap por trecho, NaN nas lacunas) |
| Unidades | mm e rad nos arquivos; graus só nos rótulos dos gráficos |

## CSV de saída (um por vídeo, `results/<video>_pose.csv`)

```
video,k,t_s,valido,uc_px,vc_px,thetaI_rad,XW_mm,YW_mm,psi_rad
```

- `video`: nome do arquivo de vídeo sem extensão
- `k`: índice do quadro, começando em 0; `t_s = k / fps`, com o fps **medido pelos timestamps** (`convencoes.fps_medido`), não o `CAP_PROP_FPS`: no video1 o cabeçalho dá 29,992 e a taxa real é 30000/1001
- `k` é o índice do quadro como o OpenCV/FFmpeg entrega, **respeitando a lista de edição (`elst`) do MP4**: k = 0 é o primeiro quadro visível, com timestamp 0. Os vídeos escondem quadros no começo (30 no video1, 6 no video2); uma ferramenta que ignore a lista de edição numera os quadros deslocados
- `valido`: 1 ou 0. Quadro inválido tem as colunas de pose **vazias** (NaN), nunca 0. É 0 quando a `selecionar_marcador()` não aceita nenhum componente; o motivo fica no `estado` (`segmentacao.MOTIVOS_REJEICAO`)
- Separador vírgula, ponto decimal, 6 casas, UTF-8, com cabeçalho
- Sempre gravar com `io_csv.salvar()` e ler com `io_csv.carregar()`: os dois checam o contrato e falham cedo

Tempo de processamento por quadro (s, sem a decodificação do vídeo) fica num arquivo à parte, `results/<video>_tempos.csv`, com as colunas `k,tempo_s`. O `main.py` grava esse arquivo ao lado do CSV de pose (`avaliacao.salvar_tempos()` / `carregar_tempos()`), para o formato do CSV de pose não mudar.

## Ground truth manual (`data/ground_truth/<video>_gt.csv`)

```
video,n_quadros_video,k,origem,visivel,u_frente_px,v_frente_px,u_tras_px,v_tras_px,uc_px,vc_px,thetaI_rad,XW_mm,YW_mm,psi_rad
```

- Mesmas regras do CSV de saída: k do OpenCV com a lista de edição, px de 3840 × 2160, mm e rad, 6 casas, vazio (NaN) quando `visivel` = 0.
- `n_quadros_video`: quadros do vídeo rotulado (confere que é o mesmo arquivo; os k dependem disso).
- As pontas são o meio dos lados curtos do marcador, na borda de fora do vermelho; a frente é o lado da barra preta do sensor. Marcador cortado ou encoberto: `visivel` = 0. O centroide é o ponto médio e o ψ vai de trás para a frente, sem ambiguidade.
- Amostra: k = 15 + 30n, mais os casos difíceis (coluna `origem`). Ler com `rotular_gt.carregar_gt()`. Protocolo em `docs/ground_truth.md`.

## Interfaces entre módulos

```
segmentacao.reduzir(quadro_bgr, escala)          -> quadro reduzido
segmentacao.segmentar(quadro, metodo="diferenca") -> máscara uint8 0/255
segmentacao.limpar(mascara)                      -> máscara limpa
segmentacao.componentes(mascara)                 -> (rótulos, lista de Componente: área, centroide, ρ, solidez…)
segmentacao.limpar_e_listar(mascara)             -> (máscara limpa, rótulos, lista de Componente)  um cálculo de componentes só
segmentacao.selecionar_marcador(mascara, estado, listados=None) -> (máscara do marcador | None, estado: centroide, motivo, n_candidatos)
pose.elipse_equivalente(mascara_marcador)        -> ElipseEquivalente  m00, u, v, μ20, μ02, μ11, a, b, θ, ρ (coords. da máscara)
pose.pose_imagem(mascara_marcador)               -> (uc, vc, thetaI)   uc, vc já em 3840×2160
pose.pose_mundo(uc, vc, thetaI, H)               -> (XW, YW, psi)      psi ainda ambíguo
pose.resolver_ambiguidade(psi, psi_anterior)     -> psi
pose.orientar_pelo_movimento(k, XW, YW, psi)     -> (psi, trechos)    frente pelo sentido do movimento, depois do laço
pose.dividir_trechos(k, valido)                  -> [índices]          trechos separados por lacunas longas
pose.frente_por_trecho(k, XW, YW, psi, psi_inicial_dado) -> (psi, trechos) frente por trecho (fonte: psi_inicial/movimento/continuidade)
avaliacao.saltos_psi(df)                         -> DataFrame          saltos |Δψ| > 90° dentro de um trecho (esperado: nenhum)
avaliacao.erro_psi(df, gt)                       -> dict               erro de ψ vs ground truth: n, mediana, máx, frente trocada
graficos.psi_continuo_graus(df)                  -> array (graus)      ψ desenrolado por trecho, NaN nos inválidos
avaliacao.comparar_com_gt(df, gt)                -> DataFrame          por k rotulado: erro_px, erro_psi_graus e situação (correta, incorreta, perdida, falso_positivo, ausente)
avaliacao.selecoes_incorretas(df, gt)            -> int                centroide a mais de TOL_SELECAO_PX = 20 px do GT
avaliacao.limite_superior_taxa(n_eventos, n)     -> float              limite superior (95%, Clopper–Pearson) de uma taxa vista na amostra
avaliacao.tempo_por_quadro(tempos_s)             -> dict               média, mediana, p95, máx (ms) e quadros/s
avaliacao.resumo(df, gt=None, tempos_s=None)     -> dict               todas as métricas de um vídeo (uma linha da tabela)
avaliacao.resumo_geral([(df, gt, tempos_s), …])   -> dict               os vídeos juntos (linha "todos"): amostra sistemática somada
graficos.salvar_figuras(df, pasta, gt=None)      -> [caminhos]         temporais (imagem e mundo), trajetória com setas, validade
overlay.desenhar_overlay(quadro, mascara, elipse, pose, k) -> cópia do quadro com a sobreposição
overlay.gravar_video(video, df, recortes, H, destino) -> nº de quadros  vídeo com sobreposição (2ª leitura, ψ final)
io_csv.salvar_mat(df, caminho, **extras)          -> None               o CSV de pose em .mat (vetores N×1), com H e fps
rotular_gt.carregar_gt(caminho)                  -> DataFrame do ground truth (COLUNAS_GT)
```

## Git

- Ninguém commita direto na `main`. Cada tarefa vai numa branch e entra por PR, revisado por outra integrante.
- Branches: `<nome>/<tarefa>`, ex.: `julia/segmentacao-hsv`, `clara/homografia`, `amanda/graficos`.
- Commits curtos, em português, no imperativo: `adiciona rejeição da cruz por solidez`.
- Antes do PR: `pytest` passando.
- Vídeos e resultados não vão para o git (estão no `.gitignore`). Os vídeos ficam no Drive do grupo.

## Código

- Python 3.10+; nomes em português sem acento (`mascara`, `quadro`); docstring dizendo entrada, saída e unidade.
- Parâmetros (limiares, tamanho do elemento estruturante…) como constantes no topo do módulo, com um comentário do porquê: isso vira texto do relatório.
