"""
Convenções do projeto ENGG64 — estimação da pose do robô móvel.

Este arquivo é o CONTRATO entre os módulos. Ninguém muda colunas, unidades
ou sinais aqui sem avisar o grupo (e sem PR revisado pelas outras duas).

Resumo
------
Imagem
    - Origem no canto superior esquerdo; u -> direita, v -> baixo (padrão OpenCV).
    - Centro de pixel em coordenada inteira, contando a partir de 0: o pixel
      (0, 0) cobre [-0.5, 0.5]. Se a H_L tiver sido estimada contando a partir
      de 1 (MATLAB), o deslocamento é de 1 px, menos de 1,1 mm.
    - θI medido a partir de +u, no sentido de +u para +v. Como v aponta para
      baixo, θI positivo aparece HORÁRIO na tela.
    - θI vem de ½·atan2(2μ11, μ20 − μ02), portanto θI ∈ (−π/2, π/2].
Escala
    - Os quadros são processados reduzidos pelo fator ESCALA = 0.5
      (1920×1080; justificativa no comentário da constante). uc, vc no
      CSV são SEMPRE na resolução original 3840×2160, porque é nela que a
      homografia H vale.
    - Converter com `para_original()` / `para_reduzida()` — nunca à mão.
    - θI não muda com escala uniforme (mesmo fator em u e v).
Mundo
    - H_L (Eq. 3 do enunciado, em data/H.txt) leva o plano do piso
      (XW, YW em mm, ZW = 0) para a imagem original (u, v em px):
      s·[u, v, 1]ᵀ = H_L · [XW, YW, 1]ᵀ (Eq. 2). A pose usa H_L⁻¹ com
      normalização pela 3ª componente (Eqs. 4–6). A H_L é afim (última linha
      [0 0 1]), então s = 1 sempre; normalizamos mesmo assim (Eq. 4).
    - Pré-condição: a H_L só vale para o quadro em paisagem, 3840×2160. Se o
      quadro lido tiver outro tamanho ou vier girado (metadado de rotação
      aplicado pelo OpenCV), a H_L não se aplica.
    - Origem do mundo sob a câmera, no pixel (1952,6; 1081,8), perto do
      centro da imagem. +XW aponta para CIMA na imagem (−v) e +YW para a
      ESQUERDA (−u).
    - Escalas diferentes nos dois eixos: 1,099 mm/px em u (ao longo de YW) e
      1,083 mm/px em v (ao longo de XW), 1,5% de diferença. Distância em
      pixels não se converte com um fator único: usar sempre a H_L.
    - XW, YW em mm; ψ em rad, ângulo da frente do robô a partir de +XW.
    - Os sinais de θI e ψ são opostos: ψ ≈ −90° − θI (mód. 180°). A relação
      não resolve a ambiguidade de 180°; ψ sai das Eqs. 4–6, não dela. Por
      causa das duas escalas, a diferença chega a 0,42°.
    - ψ no CSV fica em (−π, π], já com a ambiguidade de 180° resolvida.
      Para gráficos contínuos, usar graficos.psi_continuo_graus(), que
      desenrola o ψ por trecho e deixa NaN nas lacunas.
Unidades
    - Ângulos em rad nos arquivos; graus só nos rótulos dos gráficos.
Quadros inválidos
    - valido = 0 e as colunas numéricas de pose ficam vazias (NaN).
    - k e t_s são sempre preenchidos.
Índice do quadro
    - k é o índice como o OpenCV/FFmpeg entrega, respeitando a lista de
      edição (elst) do MP4: k = 0 é o primeiro quadro visível, com
      timestamp 0. Os vídeos escondem quadros no começo (30 no video1, 6 no
      video2); ferramentas que ignoram a lista numeram os quadros deslocados.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Resolução e escala
# ---------------------------------------------------------------------------
LARGURA_ORIGINAL = 3840
ALTURA_ORIGINAL = 2160

# Fator de redução usado no processamento: 0.5 -> 1920×1080.
# Os vídeos são yuvj420p: o brilho Y vem em 3840×2160, mas a cor (Cb, Cr) só
# em 1920×1080. Na conversão para RGB, R − G e R − B não dependem de Y, então
# r − max(g, b) e o matiz H do HSV são constantes em blocos de 2×2, e a máscara
# de vermelho em 3840×2160 sai nesses blocos. Para um limiar só de cor, reduzir
# pela metade não perde nada: com a segmentar() (método "diferenca"), o
# centroide e o θI ficam a no máximo 0,07 mm e 0,03° dos da resolução
# original; com 0,25 o desvio chega a 1 mm e 1,4°. Medição:
# src/escolher_escala.py; tabelas em docs/escala.md.
# O argumento NÃO vale para S e V do HSV, que dependem do brilho: no video1,
# k = 337, variam dentro de 89% dos blocos 2×2 do marcador. Com a alternativa
# em HSV o marcador se parte, e a pose a 0,5 chega a se afastar 33 mm da pose
# em 4K.
# Custo: reduzir + segmentar leva ~10,5 ms/quadro a 0,5 contra ~6,5 ms a 0,25,
# pouco perto da decodificação do quadro 4K (5–28 ms). Os tempos dependem da
# máquina; a diferença entre as escalas é o que conta.
ESCALA = 0.5


def para_original(u_s, v_s, escala: float = ESCALA):
    """Coordenadas no quadro reduzido -> coordenadas em 3840×2160.

    Usa a convenção de centro de pixel do cv2.resize, que é a exata:
    u_orig = (u_s + 0.5) / escala − 0.5.
    """
    u_s = np.asarray(u_s, dtype=float)
    v_s = np.asarray(v_s, dtype=float)
    return (u_s + 0.5) / escala - 0.5, (v_s + 0.5) / escala - 0.5


def para_reduzida(u, v, escala: float = ESCALA):
    """Coordenadas em 3840×2160 -> coordenadas no quadro reduzido."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    return (u + 0.5) * escala - 0.5, (v + 0.5) * escala - 0.5


# ---------------------------------------------------------------------------
# Formato do CSV de saída (uma linha por quadro)
# ---------------------------------------------------------------------------
COLUNAS_CSV = [
    "video",       # str   identificador do vídeo (nome do arquivo sem extensão)
    "k",           # int   índice do quadro, começando em 0 (respeitando a lista de edição do MP4)
    "t_s",         # float tempo do quadro em s: k / fps, fps medido pelos timestamps (fps_medido), não CAP_PROP_FPS
    "valido",      # int   1 = detecção válida, 0 = inválida
    "uc_px",       # float centroide u na imagem ORIGINAL (px)
    "vc_px",       # float centroide v na imagem ORIGINAL (px)
    "thetaI_rad",  # float orientação na imagem, (−π/2, π/2]
    "XW_mm",       # float posição no mundo (mm)
    "YW_mm",       # float posição no mundo (mm)
    "psi_rad",     # float orientação no mundo, (−π, π], ambiguidade resolvida
]

COLUNAS_POSE = COLUNAS_CSV[4:]  # ficam NaN quando valido = 0

CSV_SEPARADOR = ","        # vírgula separa colunas
CSV_DECIMAIS = "%.6f"      # ponto decimal, 6 casas
CSV_ENCODING = "utf-8"


def fps_medido(n_quadros: int, t_primeiro_ms: float, t_ultimo_ms: float,
               fps_reserva: float) -> float:
    """Taxa de quadros pelos timestamps: (n_quadros − 1) / (t_último − t_primeiro).

    Entrada: nº de quadros lidos, CAP_PROP_POS_MSEC do primeiro e do último
    (ms) e o fps a usar quando não há intervalo para medir (1 quadro só).
    Saída: quadros/s. É o fps de t_s = k / fps. Não usar CAP_PROP_FPS no
    lugar: no video1 ele dá 29,992 em vez de 30000/1001 (ver
    inspecionar_videos.py), e o t_s do último quadro sairia 17 ms menor que o
    timestamp real.
    """
    duracao_ms = t_ultimo_ms - t_primeiro_ms
    if n_quadros > 1 and duracao_ms > 0:
        return (n_quadros - 1) / (duracao_ms / 1000)
    return fps_reserva


def caminho_csv(video: str) -> str:
    """Onde cada vídeo grava o seu CSV."""
    return f"results/{video}_pose.csv"


def wrap_pi(angulo):
    """Leva um ângulo (rad) para (−π, π]."""
    a = np.asarray(angulo, dtype=float)
    return np.pi - np.mod(np.pi - a, 2 * np.pi)
