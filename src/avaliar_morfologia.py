"""Etapa 2 — avaliação da limpeza morfológica e dos componentes conexos.

Responsável: Júlia.

Para cada quadro, aplica à máscara da segmentar() algumas limpezas (nada,
aberturas de vários tamanhos e a limpar() do pipeline) e mede:
    - quanto o centroide (mm, via H_L) e o θI (graus) do marcador mudam em
      relação à máscara sem limpeza;
    - o que sobra além do marcador (componentes e área);
    - os buracos do marcador (pixels dentro do contorno externo que não estão
      na máscara).
Também registra a forma de todos os componentes da máscara sem limpeza
(área, ρ, solidez, retangularidade, distância ao marcador), que é o que a
selecionar_marcador() usa.

Uso:
    python src/avaliar_morfologia.py                      # todos os vídeos de data/, todos os quadros
    python src/avaliar_morfologia.py data/video1.MP4 --passo 5

Saídas em results/morfologia/: limpezas.csv, componentes.csv e
limpezas.png. O marcador é o maior componente da máscara sem limpeza (é o
maior em todos os 1035 quadros; ver docs/segmentacao.md).
"""

from __future__ import annotations

import argparse
import os
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import pose  # noqa: E402
import segmentacao  # noqa: E402
from comparar_segmentacao import amostrar  # noqa: E402
from convencoes import ESCALA  # noqa: E402
from inspecionar_videos import PASTA_SAIDA, listar_videos, nome_video  # noqa: E402

PASSO_QUADROS = 1  # todos os quadros

# Aberturas comparadas com a limpar(): MORPH_ELLIPSE de N × N px (com 3, a cruz "+" de 5 px).
TAMANHOS_ABERTURA = (3, 5, 7, 9)

# Componentes menores que isto não entram no componentes.csv (pontos de 1–2 px).
AREA_MIN_REGISTRO = 10

COLUNAS_LIMPEZAS = [
    "video", "k",
    "limpeza",             # str   "nada", "abertura_N" ou "limpar"
    "desvio_c_mm",         # float distância no chão até o centroide sem limpeza (mm)
    "desvio_theta_graus",  # float |θI − θI sem limpeza|, módulo 180° (graus)
    "area_marcador_px",    # int   área do marcador depois da limpeza
    "n_outros",            # int   componentes além do marcador
    "maior_outro_px",      # int   área do maior deles (0 se não houver)
    "buracos_px",          # int   pixels dentro do contorno externo do marcador que não estão na máscara
    "ms",                  # float tempo da limpeza (ms)
]

COLUNAS_COMPONENTES = [
    "video", "k",
    "marcador",            # bool  é o maior componente
    "area_px", "rho", "solidez", "retangularidade", "toca_borda",
    "dist_marcador_px",    # float distância do centroide ao do marcador (px no quadro reduzido)
]


def limpezas() -> dict:
    """Nome -> função máscara -> máscara."""
    def abertura(n):
        e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
        return lambda m: cv2.morphologyEx(m, cv2.MORPH_OPEN, e)
    return {"nada": lambda m: m,
            **{f"abertura_{n}": abertura(n) for n in TAMANHOS_ABERTURA},
            "limpar": segmentacao.limpar}


def buracos(componente: np.ndarray) -> int:
    """Pixels dentro do contorno externo do componente (uint8 0/1 ou 0/255) que não estão nele."""
    contornos, _ = cv2.findContours(componente, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cheio = np.zeros_like(componente)
    cv2.drawContours(cheio, contornos, -1, 1, thickness=-1)
    return int(np.count_nonzero(cheio & (componente == 0)))


def centroide_mundo(mascara: np.ndarray, H: np.ndarray) -> tuple[float, float, float]:
    """(XW, YW) do centroide em mm, pela H_L, e θI em rad de uma máscara do quadro reduzido.

    Atalho de pose.pose_imagem() + pose.imagem_para_mundo() para comparar
    máscaras (aqui e no analisar_falhas.py); o ψ não interessa nessas medições.
    """
    uc, vc, theta = pose.pose_imagem(mascara, ESCALA)
    X, Y = pose.imagem_para_mundo(uc, vc, H)
    return float(np.ravel(X)[0]), float(np.ravel(Y)[0]), theta


def avaliar_quadro(video: str, k: int, quadro: np.ndarray, H: np.ndarray):
    mascara = segmentacao.segmentar(quadro)
    rotulos, comps = segmentacao.componentes(mascara)
    if not comps:
        return [], []
    marcador = comps[0]
    ref = (rotulos == marcador.rotulo).astype(np.uint8) * 255
    Xr, Yr, thr = centroide_mundo(ref, H)

    linhas_c = [{
        "video": video, "k": k, "marcador": c is marcador, "area_px": c.area_px,
        "rho": c.rho, "solidez": c.solidez, "retangularidade": c.retangularidade,
        "toca_borda": c.toca_borda,
        "dist_marcador_px": float(np.hypot(c.u - marcador.u, c.v - marcador.v)),
    } for c in comps if c.area_px >= AREA_MIN_REGISTRO]

    linhas_l = []
    for nome, f in limpezas().items():
        t0 = time.perf_counter()
        limpa = f(mascara)
        ms = 1000 * (time.perf_counter() - t0)
        n, rot, stats, _ = cv2.connectedComponentsWithStats(limpa, connectivity=8)
        if n < 2:
            linhas_l.append({"video": video, "k": k, "limpeza": nome, "ms": ms,
                             "area_marcador_px": 0, "n_outros": 0, "maior_outro_px": 0,
                             "buracos_px": 0})
            continue
        # o marcador limpo é o componente que mais cobre o marcador original
        sobre = np.bincount(rot[ref > 0], minlength=n)
        sobre[0] = 0
        j = int(np.argmax(sobre))
        marcador_limpo = (rot == j).astype(np.uint8) * 255
        X, Y, th = centroide_mundo(marcador_limpo, H)
        dth = np.degrees(abs(th - thr)) % 180
        outros = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n) if i != j]
        linhas_l.append({
            "video": video, "k": k, "limpeza": nome,
            "desvio_c_mm": float(np.hypot(X - Xr, Y - Yr)),
            "desvio_theta_graus": min(dth, 180 - dth),
            "area_marcador_px": int(stats[j, cv2.CC_STAT_AREA]),
            "n_outros": len(outros), "maior_outro_px": max(outros, default=0),
            "buracos_px": buracos(marcador_limpo), "ms": ms,
        })
    return linhas_l, linhas_c


def tabela_limpezas(df: pd.DataFrame) -> str:
    linhas = [
        "| Limpeza | Quadros | Desvio do centroide (mm): mediana / p95 / máx | Desvio de θI (°): mediana / p95 / máx "
        "| Quadros com sobra | Maior sobra (px) | Quadros com buraco | Maior buraco (px) | Tempo (ms) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for nome, x in df.groupby("limpeza", sort=False):
        c, t = x.desvio_c_mm, x.desvio_theta_graus
        linhas.append(
            f"| {nome} | {len(x)} | {c.median():.2f} / {c.quantile(.95):.2f} / {c.max():.2f} "
            f"| {t.median():.2f} / {t.quantile(.95):.2f} / {t.max():.2f} "
            f"| {int((x.n_outros > 0).sum())} | {x.maior_outro_px.max()} "
            f"| {int((x.buracos_px > 0).sum())} | {x.buracos_px.max()} | {x.ms.median():.2f} |")
    return "\n".join(linhas)


def tabela_componentes(dc: pd.DataFrame) -> str:
    linhas = [
        "| Componente | Vídeo | Ocorrências | Área (px): mín / máx | ρ: mín / máx | Solidez: mín / máx "
        "| Retangularidade: mín / máx | Distância ao marcador (px): mín / máx |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for (marc, video), x in dc.groupby(["marcador", "video"], sort=False):
        linhas.append(
            f"| {'marcador' if marc else 'outros'} | {video} | {len(x)} "
            f"| {x.area_px.min()} / {x.area_px.max()} | {x.rho.min():.2f} / {x.rho.max():.2f} "
            f"| {x.solidez.min():.2f} / {x.solidez.max():.2f} "
            f"| {x.retangularidade.min():.2f} / {x.retangularidade.max():.2f} "
            f"| {x.dist_marcador_px.min():.0f} / {x.dist_marcador_px.max():.0f} |")
    return "\n".join(linhas)


def figura_limpezas(df: pd.DataFrame, destino: str) -> None:
    nomes = [n for n in limpezas() if n != "nada"]
    fig, eixos = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, col, titulo in ((eixos[0], "desvio_c_mm", "desvio do centroide (mm)"),
                            (eixos[1], "desvio_theta_graus", "desvio de θI (graus)")):
        ax.boxplot([df.loc[df.limpeza == n, col].dropna() for n in nomes], whis=(0, 100))
        ax.set_xticks(range(1, len(nomes) + 1), [n.replace("abertura_", "abertura ") for n in nomes],
                      rotation=20)
        ax.set_title(titulo)
    fig.tight_layout()
    fig.savefig(destino, dpi=150)
    plt.close(fig)


def main(videos: list[str], H: np.ndarray, passo: int = PASSO_QUADROS, saida: str = PASTA_SAIDA):
    pasta = os.path.join(saida, "morfologia")
    os.makedirs(pasta, exist_ok=True)
    ll, lc = [], []
    for caminho in videos:
        for k, quadro in amostrar(caminho, passo):
            a, b = avaliar_quadro(nome_video(caminho), k, quadro, H)
            ll += a
            lc += b
    df = pd.DataFrame(ll, columns=COLUNAS_LIMPEZAS)
    dc = pd.DataFrame(lc, columns=COLUNAS_COMPONENTES)
    df.to_csv(os.path.join(pasta, "limpezas.csv"), index=False, float_format="%.4f", encoding="utf-8")
    dc.to_csv(os.path.join(pasta, "componentes.csv"), index=False, float_format="%.4f", encoding="utf-8")
    figura_limpezas(df, os.path.join(pasta, "limpezas.png"))
    print(f"Saídas em {pasta}/ ({df.drop_duplicates(['video', 'k']).shape[0]} quadros)\n")
    print(tabela_limpezas(df))
    print()
    print(tabela_componentes(dc))
    return df, dc


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("videos", nargs="*", help="vídeos a avaliar (padrão: todos de data/)")
    ap.add_argument("--H", default="data/H.txt", help="matriz 3×3 mundo(mm) -> imagem(px)")
    ap.add_argument("--passo", type=int, default=PASSO_QUADROS, help="um quadro a cada N")
    ap.add_argument("--saida", default=PASTA_SAIDA, help="pasta de saída")
    a = ap.parse_args()
    videos = a.videos or listar_videos()
    if not videos:
        raise SystemExit("Nenhum vídeo encontrado em data/")
    main(videos, np.loadtxt(a.H), a.passo, a.saida)
