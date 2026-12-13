"""Etapa 3 — avaliação da seleção do marcador e da rejeição da cruz do piso.

Responsável: Júlia.

Em cada quadro, segmenta com r − max(g, b) > limiar, limpa e lista os
componentes (limpar_e_listar) e escolhe o marcador (selecionar_marcador),
com o limiar do pipeline (LIMIAR_VERMELHO = 85) e com limiares mais baixos.
Com 85 a cruz do piso não chega a entrar na máscara depois da limpar(), então
a rejeição dela só é posta à prova com os limiares baixos (teste de estresse).

Mede:
    - taxa de quadros válidos e motivos de rejeição;
    - seleções incorretas contra o ground truth manual (centroide a mais de
      20 px em 3840×2160, como no avaliacao.selecoes_incorretas);
    - no teste de estresse, se o escolhido é o marcador (centroide a até 20 px
      do escolhido com 85) e por que a cruz foi rejeitada;
    - tempo de limpar + componentes + seleção, com e sem o cálculo único dos
      componentes conexos.

Uso:
    python src/avaliar_selecao.py                       # todos os vídeos de data/, todos os quadros
    python src/avaliar_selecao.py data/video1.MP4 --passo 5

Saídas em results/selecao/: selecao.csv (uma linha por quadro e limiar) e
cruz.csv (componentes que tocam a janela da cruz, fora o escolhido: quando o
robô passa por cima da cruz, o próprio marcador cai na janela).
"""

from __future__ import annotations

import argparse
import os
import time

import cv2
import numpy as np
import pandas as pd

import avaliacao
import pose
import rotular_gt
import segmentacao
from comparar_segmentacao import JANELA_CRUZ, amostrar
from convencoes import ESCALA
from inspecionar_videos import PASTA_SAIDA, listar_videos, nome_video

PASSO_QUADROS = 1  # todos os quadros

# Limiares do teste de estresse. Com 80 a cruz já põe 3% dos pixels na máscara
# (docs/segmentacao.md); com 60, 72%.
LIMIARES = (segmentacao.LIMIAR_VERMELHO, 80, 70, 60)

# Tolerância para "seleção incorreta" e pasta do ground truth: as mesmas das métricas.
TOL_PX = avaliacao.TOL_SELECAO_PX
PASTA_GT = rotular_gt.PASTA_GT

COLUNAS_SELECAO = [
    "video", "k", "limiar",
    "valido",              # int   1 se a seleção devolveu um marcador
    "motivo",              # str   "" ou um de segmentacao.MOTIVOS_REJEICAO
    "n_componentes",       # int   componentes depois da limpeza
    "n_candidatos",        # int   componentes que passaram nos limites de forma
    "uc_px", "vc_px",      # float centroide do escolhido em 3840×2160 (NaN se inválido)
    "ms",                  # float limpar_e_listar + selecionar_marcador (ms)
    "ms_sem_listados",     # float limpar + selecionar_marcador calculando os componentes de novo (só no limiar 85)
]

COLUNAS_CRUZ = [
    "video", "k", "limiar",
    "area_px", "rho", "solidez", "retangularidade",
    "motivo",              # str   por que não foi aceito ("" se passou nos limites e perdeu no desempate)
]


def mascara_limiar(quadro: np.ndarray, limiar: int) -> np.ndarray:
    """r − max(g, b) > limiar, como a segmentar() (que usa LIMIAR_VERMELHO)."""
    if limiar == segmentacao.LIMIAR_VERMELHO:
        return segmentacao.segmentar(quadro)
    b, g, r = quadro[..., 0], quadro[..., 1], quadro[..., 2]
    return cv2.compare(cv2.subtract(r, cv2.max(g, b)), limiar, cv2.CMP_GT)


def _toca_janela(c: segmentacao.Componente, janela) -> bool:
    x, y, w, h = c.caixa
    u0, v0, u1, v1 = janela
    return x < u1 and x + w > u0 and y < v1 and y + h > v0


def avaliar_video(caminho: str, passo: int = PASSO_QUADROS):
    video = nome_video(caminho)
    janela = tuple(round(c * ESCALA) for c in JANELA_CRUZ)
    estados = {t: None for t in LIMIARES}
    linhas, cruz = [], []
    for k, quadro in amostrar(caminho, passo):
        for limiar in LIMIARES:
            mascara = mascara_limiar(quadro, limiar)
            t0 = time.perf_counter()
            limpa, rotulos, lista = segmentacao.limpar_e_listar(mascara)
            marcador, estados[limiar] = segmentacao.selecionar_marcador(limpa, estados[limiar], (rotulos, lista))
            ms = 1000 * (time.perf_counter() - t0)
            ms_sem = np.nan
            if limiar == segmentacao.LIMIAR_VERMELHO:
                t0 = time.perf_counter()
                segmentacao.selecionar_marcador(segmentacao.limpar(mascara), None)
                ms_sem = 1000 * (time.perf_counter() - t0)
            uc = vc = np.nan
            if marcador is not None:
                uc, vc, _ = pose.pose_imagem(marcador, ESCALA)
            linhas.append({
                "video": video, "k": k, "limiar": limiar, "valido": int(marcador is not None),
                "motivo": estados[limiar]["motivo"], "n_componentes": len(lista),
                "n_candidatos": estados[limiar]["n_candidatos"], "uc_px": uc, "vc_px": vc,
                "ms": ms, "ms_sem_listados": ms_sem,
            })
            escolhido = estados[limiar]["centroide"] if marcador is not None else None
            for c in lista:
                if _toca_janela(c, janela) and (c.u, c.v) != escolhido:
                    cruz.append({
                        "video": video, "k": k, "limiar": limiar, "area_px": c.area_px, "rho": c.rho,
                        "solidez": c.solidez, "retangularidade": c.retangularidade,
                        "motivo": segmentacao.motivo_rejeicao(c, ESCALA),
                    })
    return pd.DataFrame(linhas, columns=COLUNAS_SELECAO), pd.DataFrame(cruz, columns=COLUNAS_CRUZ)


def erro_contra_referencia(df: pd.DataFrame) -> pd.Series:
    """Distância (px, 3840×2160) do escolhido ao escolhido com o limiar do pipeline, no mesmo quadro."""
    ref = df[df.limiar == segmentacao.LIMIAR_VERMELHO].set_index(["video", "k"])[["uc_px", "vc_px"]]
    j = df.merge(ref.add_suffix("_ref"), left_on=["video", "k"], right_index=True, how="left")
    return np.hypot(j.uc_px - j.uc_px_ref, j.vc_px - j.vc_px_ref)


def tabela_pipeline(df: pd.DataFrame) -> str:
    x = df[df.limiar == segmentacao.LIMIAR_VERMELHO]
    linhas = ["| Vídeo | Quadros | Válidos | Motivos de rejeição | Candidatos por quadro: máx "
              "| Tempo (ms): cálculo único / em dobro |",
              "|---|---|---|---|---|---|"]
    for video, v in x.groupby("video", sort=False):
        motivos = v.motivo[v.motivo != ""].value_counts()
        texto = ", ".join(f"{m}: {n}" for m, n in motivos.items()) or "nenhum"
        linhas.append(f"| {video} | {len(v)} | {v.valido.sum()} ({100 * v.valido.mean():.1f}%) | {texto} "
                      f"| {v.n_candidatos.max()} | {v.ms.median():.2f} / {v.ms_sem_listados.median():.2f} |")
    return "\n".join(linhas)


def tabela_gt(df: pd.DataFrame, pasta_gt: str = PASTA_GT) -> str:
    """Contra o ground truth, com a mesma conta do avaliacao.comparar_com_gt()."""
    linhas = ["| Vídeo | Quadros rotulados (visíveis) | Válidos | Erro do centroide (px): mediana / máx "
              "| Seleções incorretas (> 20 px) |",
              "|---|---|---|---|---|"]
    x = df[df.limiar == segmentacao.LIMIAR_VERMELHO]
    for video, v in x.groupby("video", sort=False):
        caminho = rotular_gt.caminho_gt(video, pasta_gt)
        if not os.path.exists(caminho):
            continue
        c = avaliacao.comparar_com_gt(v, rotular_gt.carregar_gt(caminho), TOL_PX)
        c = c[c.visivel == 1]
        if c.empty:
            continue
        erro = c.erro_px[c.situacao.isin(["correta", "incorreta"])]
        linhas.append(f"| {video} | {len(c)} | {int(c.valido.sum())} "
                      f"| {erro.median():.2f} / {erro.max():.2f} | {int((c.situacao == 'incorreta').sum())} |")
    return "\n".join(linhas)


def tabela_estresse(df: pd.DataFrame, dc: pd.DataFrame) -> str:
    df = df.assign(erro=erro_contra_referencia(df))
    linhas = ["| Limiar | Quadros | Com a cruz na máscara | Válidos | Escolheu outra coisa (> 20 px) "
              "| Cruz: área (px) / ρ máx / retangularidade máx | Cruz rejeitada por |",
              "|---|---|---|---|---|---|---|"]
    for limiar in LIMIARES:
        x = df[df.limiar == limiar]
        c = dc[dc.limiar == limiar]
        com_cruz = c.drop_duplicates(["video", "k"]).shape[0]
        errados = int(((x.erro > TOL_PX) & (x.valido == 1)).sum())
        if len(c):
            forma = (f"{c.area_px.min()}–{c.area_px.max()} / {c.rho.max():.2f} "
                     f"/ {c.retangularidade.max():.2f}")
            motivos = c.motivo[c.motivo != ""].value_counts()
            texto = ", ".join(f"{m}: {n}" for m, n in motivos.items())
            aceitos = int((c.motivo == "").sum())
            if aceitos:
                texto += f"; passou nos limites e perdeu no desempate: {aceitos}"
        else:
            forma, texto = "—", "—"
        linhas.append(f"| {limiar} | {len(x)} | {com_cruz} | {x.valido.sum()} ({100 * x.valido.mean():.1f}%) "
                      f"| {errados} | {forma} | {texto} |")
    return "\n".join(linhas)


def main(videos: list[str], passo: int = PASSO_QUADROS, saida: str = PASTA_SAIDA):
    pasta = os.path.join(saida, "selecao")
    os.makedirs(pasta, exist_ok=True)
    partes = [avaliar_video(c, passo) for c in videos]
    df = pd.concat([p[0] for p in partes], ignore_index=True)
    dc = pd.concat([p[1] for p in partes], ignore_index=True)
    df.to_csv(os.path.join(pasta, "selecao.csv"), index=False, float_format="%.4f", encoding="utf-8")
    dc.to_csv(os.path.join(pasta, "cruz.csv"), index=False, float_format="%.4f", encoding="utf-8")
    n = df.drop_duplicates(["video", "k"]).shape[0]
    print(f"Saídas em {pasta}/ ({n} quadros)\n")
    print(tabela_pipeline(df))
    print()
    print(tabela_gt(df))
    print()
    print(tabela_estresse(df, dc))
    return df, dc


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("videos", nargs="*", help="vídeos a avaliar (padrão: todos de data/)")
    ap.add_argument("--passo", type=int, default=PASSO_QUADROS, help="um quadro a cada N")
    ap.add_argument("--saida", default=PASTA_SAIDA, help="pasta de saída")
    a = ap.parse_args()
    videos = a.videos or listar_videos()
    if not videos:
        raise SystemExit("Nenhum vídeo encontrado em data/")
    main(videos, a.passo, a.saida)
