"""Etapa 1 — medição que justifica o fator ESCALA de convencoes.py.

Responsável: Júlia.

Para cada quadro amostrado, estima o centroide e o θI do marcador na
resolução original (referência) e de novo depois de reduzir o quadro com
segmentacao.reduzir() em cada escala candidata. Compara:
    - tempo de reduzir e de segmentar + achar o componente (ms/quadro);
    - tamanho do marcador no quadro reduzido (área e eixo menor, px);
    - deslocamento do centroide em relação à referência (mm, via H_L);
    - diferença de θI em relação à referência (graus).

Uso:
    python src/escolher_escala.py                       # todos os vídeos de data/
    python src/escolher_escala.py data/video1.MP4 --passo 5
    python src/escolher_escala.py --metodo hsv          # mede com a alternativa em HSV

O marcador é o maior componente conexo da máscara de segmentacao.segmentar()
(o método escolhido em --metodo), sem a limpar() e a selecionar_marcador()
do pipeline: a medição foi feita antes delas existirem, e o maior componente
basta aqui porque o marcador é o maior componente vermelho em todos os
quadros conferidos.

A referência também vem dessa segmentação, então os desvios medem só o efeito
da redução, não o erro absoluto da pose.
"""

from __future__ import annotations

import argparse
import os
import time

import cv2
import numpy as np
import pandas as pd

import pose
import segmentacao
from inspecionar_videos import PASTA_SAIDA, listar_videos, nome_video

# Escalas candidatas: todas dão tamanho inteiro em 3840×2160 (exigência de
# segmentacao.reduzir); 1 é a referência.
ESCALAS_CANDIDATAS = (0.5, 0.25, 0.2, 0.125, 0.1)

# Um quadro a cada PASSO_QUADROS: 10 dá ~70 quadros no video1 e ~36 no video2,
# cobrindo o percurso inteiro.
PASSO_QUADROS = 10

COLUNAS_MEDICAO = [
    "video",           # str
    "k",               # int   índice do quadro
    "escala",          # float fator de redução
    "ms_reduzir",      # float tempo de segmentacao.reduzir (ms); 0 na escala 1
    "ms_segmentar",    # float tempo da segmentar() + componentes conexos (ms)
    "area_px",         # int   área do marcador no quadro reduzido (px)
    "eixo_menor_px",   # float eixo menor da elipse equivalente no quadro reduzido (px)
    "uc_px",           # float centroide u na resolução original (px)
    "vc_px",           # float centroide v na resolução original (px)
    "thetaI_rad",      # float orientação na imagem, (−π/2, π/2]
    "desvio_c_mm",     # float distância no chão até o centroide da referência (mm)
    "desvio_theta_graus",  # float |θI − θI da referência|, módulo 180° (graus)
]


def mascara_marcador(quadro_bgr: np.ndarray, metodo: str = segmentacao.METODO_SEGMENTACAO) -> np.ndarray | None:
    """Maior componente da máscara de segmentacao.segmentar() (uint8 0/255), ou None se não houver."""
    vermelho = segmentacao.segmentar(quadro_bgr, metodo)
    n, rotulos, stats, _ = cv2.connectedComponentsWithStats(vermelho, connectivity=8)
    if n < 2:
        return None
    maior = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (rotulos == maior).astype(np.uint8) * 255


def eixo_menor(mascara: np.ndarray) -> float:
    """Eixo menor (comprimento total, px) da elipse equivalente: 4·√(λ2 / m00)."""
    return 2 * pose.elipse_equivalente(mascara).b    # b é o semi-eixo


def medir_quadro(quadro: np.ndarray, escala: float,
                 metodo: str = segmentacao.METODO_SEGMENTACAO) -> dict | None:
    """Reduz, segmenta e estima a pose na imagem numa escala. None se não achar o marcador."""
    t0 = time.perf_counter()
    reduzido = segmentacao.reduzir(quadro, escala)
    t1 = time.perf_counter()
    mascara = mascara_marcador(reduzido, metodo)
    t2 = time.perf_counter()
    if mascara is None:
        return None
    uc, vc, theta = pose.pose_imagem(mascara, escala)
    return {
        "escala": escala,
        "ms_reduzir": 1000 * (t1 - t0),
        "ms_segmentar": 1000 * (t2 - t1),
        "area_px": int(np.count_nonzero(mascara)),
        "eixo_menor_px": eixo_menor(mascara),
        "uc_px": uc,
        "vc_px": vc,
        "thetaI_rad": theta,
    }


def medir_video(caminho: str, H: np.ndarray, escalas=ESCALAS_CANDIDATAS,
                passo: int = PASSO_QUADROS,
                metodo: str = segmentacao.METODO_SEGMENTACAO) -> pd.DataFrame:
    """Mede um quadro a cada `passo` em todas as escalas. Saída: colunas de COLUNAS_MEDICAO."""
    cap = cv2.VideoCapture(caminho)
    if not cap.isOpened():
        raise FileNotFoundError(caminho)
    linhas, k = [], 0
    while True:
        ok, quadro = cap.read()
        if not ok:
            break
        if k % passo == 0:
            ref = medir_quadro(quadro, 1.0, metodo)
            if ref is None:
                # sem referência não há desvio a medir; a linha vazia entra no sem_marcador
                linhas.append({"video": nome_video(caminho), "k": k, "escala": 1.0})
            else:
                Xr, Yr = pose.imagem_para_mundo(ref["uc_px"], ref["vc_px"], H)
                for escala in (1.0, *escalas):
                    m = ref if escala == 1.0 else medir_quadro(quadro, escala, metodo)
                    if m is None:
                        linhas.append({"video": nome_video(caminho), "k": k, "escala": escala})
                        continue
                    X, Y = pose.imagem_para_mundo(m["uc_px"], m["vc_px"], H)
                    dtheta = np.degrees(abs(m["thetaI_rad"] - ref["thetaI_rad"])) % 180
                    linhas.append({
                        "video": nome_video(caminho), "k": k, **m,
                        "desvio_c_mm": float(np.hypot(X - Xr, Y - Yr)[0]),
                        "desvio_theta_graus": min(dtheta, 180 - dtheta),
                    })
        k += 1
    cap.release()
    return pd.DataFrame(linhas, columns=COLUNAS_MEDICAO)


def resumo(df: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por vídeo e escala: medianas, p95 e máximos dos desvios."""
    g = df.groupby(["video", "escala"], sort=False)
    r = pd.DataFrame({
        "quadros": g["k"].size(),
        "sem_marcador": g["area_px"].apply(lambda s: int(s.isna().sum())),
        "ms_reduzir": g["ms_reduzir"].median(),
        "ms_segmentar": g["ms_segmentar"].median(),
        "area_px": g["area_px"].median(),
        "eixo_menor_px": g["eixo_menor_px"].median(),
        "desvio_c_mm_mediana": g["desvio_c_mm"].median(),
        "desvio_c_mm_p95": g["desvio_c_mm"].quantile(0.95),
        "desvio_c_mm_max": g["desvio_c_mm"].max(),
        "desvio_theta_mediana": g["desvio_theta_graus"].median(),
        "desvio_theta_p95": g["desvio_theta_graus"].quantile(0.95),
        "desvio_theta_max": g["desvio_theta_graus"].max(),
    })
    return r.sort_index(level=["video", "escala"], ascending=[True, False])


def tabela_markdown(r: pd.DataFrame) -> str:
    """Resumo para colar no relatório ou no PR, uma tabela por vídeo."""
    partes = []
    for video, rv in r.groupby(level="video", sort=False):
        partes.append(f"**{video}** ({int(rv['quadros'].iloc[0])} quadros)\n\n"
                      + _tabela_escalas(rv.droplevel("video")))
    return "\n\n".join(partes)


def _tabela_escalas(r: pd.DataFrame) -> str:
    linhas = [
        "| Escala | Quadro (px) | Reduzir (ms) | Segmentar (ms) | Área do marcador (px) | Eixo menor (px) "
        "| Desvio do centroide (mm): mediana / p95 / máx | Desvio de θI (°): mediana / p95 / máx |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for escala, x in r.iterrows():
        linhas.append(
            f"| {escala:g} | {round(3840 * escala)} × {round(2160 * escala)} | {x.ms_reduzir:.1f} "
            f"| {x.ms_segmentar:.1f} | {x.area_px:.0f} | {x.eixo_menor_px:.1f} "
            f"| {x.desvio_c_mm_mediana:.2f} / {x.desvio_c_mm_p95:.2f} / {x.desvio_c_mm_max:.2f} "
            f"| {x.desvio_theta_mediana:.2f} / {x.desvio_theta_p95:.2f} / {x.desvio_theta_max:.2f} |"
        )
    return "\n".join(linhas)


def main(videos: list[str], H: np.ndarray, passo: int = PASSO_QUADROS, saida: str = PASTA_SAIDA,
         metodo: str = segmentacao.METODO_SEGMENTACAO):
    df = pd.concat([medir_video(v, H, passo=passo, metodo=metodo) for v in videos], ignore_index=True)
    os.makedirs(saida, exist_ok=True)
    destino = os.path.join(saida, f"escolha_escala_{metodo}.csv")
    df.to_csv(destino, index=False, float_format="%.6f", encoding="utf-8")
    r = resumo(df)
    print(f"Medições em {destino}\n")
    print(tabela_markdown(r))
    sem = int(r["sem_marcador"].sum())
    if sem:
        print(f"\nAtenção: {sem} medições sem marcador (ver coluna sem_marcador).")
    return df, r


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("videos", nargs="*", help="vídeos a medir (padrão: todos de data/)")
    ap.add_argument("--H", default="data/H.txt", help="matriz 3×3 mundo(mm) -> imagem(px)")
    ap.add_argument("--passo", type=int, default=PASSO_QUADROS, help="medir um quadro a cada N")
    ap.add_argument("--saida", default=PASTA_SAIDA, help="pasta de saída")
    ap.add_argument("--metodo", default=segmentacao.METODO_SEGMENTACAO, choices=("diferenca", "hsv"),
                    help="método da segmentacao.segmentar()")
    a = ap.parse_args()
    videos = a.videos or listar_videos()
    if not videos:
        raise SystemExit("Nenhum vídeo encontrado em data/")
    main(videos, np.loadtxt(a.H), a.passo, a.saida, a.metodo)
