# ENGG64 — Estimação da pose de um robô móvel

Projeto final de ENGG64 - Visão Computacional. A partir de vídeos 4K de uma câmera fixa, o pipeline segmenta o marcador vermelho do robô, estima centroide e orientação na imagem e, pela homografia do plano do chão, obtém a pose (XW, YW, ψ) do robô no mundo.

## Integrantes

- Amanda Bastos de Melo Correia
- Júlia Teixeira Gonçalves
- Maria Clara Andrade Magalhães Paternostro D'Oliveira

## Dependências

- Python 3 (testado com 3.13 e 3.14), sem GPU.
- Bibliotecas em `requirements.txt`: `numpy`, `opencv-python`, `pandas`, `matplotlib`, `scipy` (limite superior da taxa e o `.mat`) e `pytest`.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                           # testes, devem passar todos
```

Os tempos do relatório foram medidos com Python 3.14.4 no Linux (i7-13650HX, 30 GiB).

## Execução

Todos os comandos partem da raiz do projeto, com o `.venv` ativado.

1. Coloque os 2 vídeos da disciplina em `data/`. A homografia H_L do enunciado (Eq. 3) já está em `data/H.txt`.
2. Rode o pipeline em cada vídeo:

```bash
python src/main.py data/video1.MP4 --H data/H.txt --sobreposicao
python src/main.py data/video2.MP4 --H data/H.txt --sobreposicao
```

  Use o nome do arquivo exatamente como está em `data/` (extensão `.MP4` maiúscula). Opções: `--max-quadros N` processa só os N primeiros quadros (teste rápido); `--psi-inicial` (rad) fixa a frente do robô no 1º quadro, que, sem ele, sai do sentido do movimento. `--sobreposicao` grava também o vídeo com sobreposição (lê o vídeo uma 2ª vez), e `--saida-sobreposicao ARQUIVO` muda o caminho dele; sem nenhum dos dois, saem só o CSV, o `.mat` e os tempos.

3. Métricas e figuras dos dois vídeos:

```bash
python src/metricas_graficos.py video1 video2
```

  Imprime a tabela de métricas e a grava em `results/metricas.csv`; as figuras vão para `results/figuras/`. Com `--sem-figuras`, só a tabela.

## Resultados

Em `results/`, para cada vídeo:

- `<video>_pose.csv`: pose por quadro, com as colunas
  `video,k,t_s,valido,uc_px,vc_px,thetaI_rad,XW_mm,YW_mm,psi_rad`.
  `k` é o índice do quadro (a partir de 0) e `t_s` o tempo em segundos. `uc_px, vc_px` estão na resolução original (3840 × 2160), com origem no canto superior esquerdo. `XW_mm, YW_mm` em mm e ângulos em rad. Quadro sem marcador tem `valido = 0` e as colunas de pose vazias.
- `<video>_pose.mat`: o mesmo CSV para o MATLAB (`r = load('results/video1_pose.mat')`), uma variável por coluna (vetores N×1, NaN nos quadros inválidos), mais `H` e `fps`.
- `<video>_tempos.csv`: tempo de processamento por quadro (`k,tempo_s`).
- `<video>_sobreposicao.mp4` (com `--sobreposicao`): o vídeo em 1920 × 1080 com o contorno, a elipse, os eixos e o centroide do marcador, uma seta verde na frente do robô (ψ) e o caminho já percorrido; embaixo, t, (X_W, Y_W) e ψ. Sai em H.264 se o `ffmpeg` estiver instalado (toca no navegador; ~11 MB no video1) e, sem ele, em MPEG-4 pelo próprio OpenCV (~27 MB; abre no VLC e nos players do Windows, mas não no navegador). Para um arquivo menor, `--largura-video 1280`.
- `metricas.csv` e `figuras/`: tabela e gráficos do relatório.

## Estrutura

```
src/
  main.py              pipeline: vídeo -> CSV de pose por quadro
  convencoes.py        eixos, escala, unidades e colunas do CSV
  io_csv.py            grava e lê o CSV checando as convenções
  segmentacao.py       etapas 1–3: segmentação, morfologia e seleção do marcador
  pose.py              etapas 4–5: momentos, orientação e pose no mundo (homografia)
  overlay.py           desenho das sobreposições nos quadros
  avaliacao.py         métricas
  graficos.py          figuras
  metricas_graficos.py tabela de métricas e figuras de cada vídeo
  rotular_gt.py        ground truth manual (precisa de tela)
  conferir_homografia.py, testar_momentos.py, csv_ficticio.py
                       testes visuais e dados de teste
  escolher_escala.py, comparar_segmentacao.py, avaliar_*.py, inspecionar_videos.py
                       medições que justificam os parâmetros
  analisar_falhas.py   falhas provocadas (oclusão, borda, reflexo) e figura
                       de exemplos de segmentação
tests/                 testes (pytest)
data/                  H.txt e ground_truth/ (os vídeos não vão junto)
results/               saídas geradas
```
