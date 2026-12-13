"""Etapa 2 — comparação das segmentações e justificativa do limiar.

Responsável: Júlia.

Compara as duas regras de segmentacao.segmentar() ("diferenca", r − max(g, b),
e "hsv") em quadros amostrados dos vídeos, já reduzidos por ESCALA, e mostra
de onde sai o LIMIAR_VERMELHO.

Uso:
    python src/comparar_segmentacao.py                    # todos os vídeos de data/
    python src/comparar_segmentacao.py data/video2.MP4 --passo 5
    python src/comparar_segmentacao.py --conferir         # só a conferência, em todos os quadros

Saídas em results/segmentacao/:
    histogramas.png   r − max(g, b), H e S no marcador, na cruz do piso e no fundo
    limiar.png        marcador retido e cruz incluída em função do limiar
    limiar.csv        os mesmos números da figura
    comparacao.csv    uma linha por quadro e método
    exemplos/         quadros com o contorno de cada método
    conferencia.csv   com --conferir: a máscara da segmentar() quadro a quadro

Não há gabarito manual. As regiões de referência são automáticas:
    - marcador: componente de r − max(g, b) > LIMIAR_REF_BAIXO que contém o
      núcleo (maior componente de r − max(g, b) > LIMIAR_REF_NUCLEO), sem a
      borda (erosão de RAIO_BORDA px), onde o pixel mistura marcador e piso;
    - cruz: pixels com r − max(g, b) > LIMIAR_REF_BAIXO dentro de JANELA_CRUZ
      e longe do marcador;
    - fundo: o resto, longe do marcador e da janela da cruz.
A referência vem da própria diferença com um limiar baixo, então favorece um
pouco o método "diferenca"; os exemplos servem para conferir a olho.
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
from convencoes import ESCALA  # noqa: E402
from inspecionar_videos import PASTA_SAIDA, listar_videos, nome_video  # noqa: E402

METODOS = ("diferenca", "hsv")

# Um quadro a cada PASSO_QUADROS: 10 dá 68 quadros no video1 e 36 no video2.
PASSO_QUADROS = 10

# Referências (r − max(g, b), 0–255). O núcleo acima de 100 só existe no
# marcador; com 40 o marcador sai inteiro, com a borda.
LIMIAR_REF_NUCLEO = 100
LIMIAR_REF_BAIXO = 40
RAIO_BORDA = 2           # erosão 5 × 5 px no quadro reduzido
RAIO_LONGE = 7           # "longe do marcador": fora da dilatação 15 × 15 px

# Janela da cruz vermelha do piso em 3840 × 2160 (u0, v0, u1, v1). A câmera é
# fixa e a cruz fica no mesmo lugar nos dois vídeos, perto do centro da imagem.
JANELA_CRUZ = (1800, 910, 2040, 1150)

# Componentes menores que isto são pontos isolados (a limpar() tira); acima,
# contam como espúrios que a seleção do marcador tem de rejeitar.
AREA_MIN_ESPURIO = 20

LIMIARES_VARRIDOS = tuple(range(40, 125, 5))

# (vídeo, k) dos exemplos: robô cortado na borda, meio do percurso, robô
# perto da cruz e robô em cima da cruz (início e fim do video2).
EXEMPLOS = (("video1", 0), ("video1", 337), ("video1", 560),
            ("video2", 0), ("video2", 180), ("video2", 359))

COLUNAS_COMPARACAO = [
    "video",                # str
    "k",                    # int   índice do quadro
    "metodo",               # str   "diferenca" ou "hsv"
    "ms_segmentar",         # float tempo da segmentar() (ms)
    "marcador_retido_pct",  # float % do interior do marcador na máscara
    "cruz_incluida_pct",    # float % dos pixels da cruz na máscara (NaN se a cruz estiver coberta)
    "fundo_px",             # int   pixels do fundo na máscara
    "n_espurios",           # int   componentes ≥ AREA_MIN_ESPURIO px que não tocam o marcador
    "maior_espurio_px",     # int   área do maior deles (0 se não houver)
]


def diferenca_vermelho(quadro_bgr: np.ndarray) -> np.ndarray:
    """r − max(g, b) em int16 (pode ser negativo)."""
    q = quadro_bgr.astype(np.int16)
    return q[..., 2] - np.maximum(q[..., 0], q[..., 1])


def _quadrado(raio: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_RECT, (2 * raio + 1, 2 * raio + 1))


def regioes_referencia(quadro_bgr: np.ndarray, escala: float = ESCALA) -> dict | None:
    """Máscaras booleanas "marcador" (interior), "cruz" e "fundo"; None se não houver núcleo."""
    d = diferenca_vermelho(quadro_bgr)
    n, rotulos, stats, _ = cv2.connectedComponentsWithStats((d > LIMIAR_REF_NUCLEO).astype(np.uint8))
    if n < 2:
        return None
    nucleo = rotulos == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    _, rotulos_baixo = cv2.connectedComponents((d > LIMIAR_REF_BAIXO).astype(np.uint8))
    ids = np.unique(rotulos_baixo[nucleo])
    marcador = np.isin(rotulos_baixo, ids[ids > 0]).astype(np.uint8)
    perto = cv2.dilate(marcador, _quadrado(RAIO_LONGE)) > 0

    janela = np.zeros(d.shape, bool)
    u0, v0, u1, v1 = (round(c * escala) for c in JANELA_CRUZ)
    janela[v0:v1, u0:u1] = True
    return {
        "marcador": cv2.erode(marcador, _quadrado(RAIO_BORDA)) > 0,
        "marcador_inteiro": marcador > 0,
        "cruz": janela & (d > LIMIAR_REF_BAIXO) & ~perto,
        "fundo": ~perto & ~janela,
    }


def medir_mascara(mascara: np.ndarray, ref: dict) -> dict:
    """Números de uma máscara (uint8 0/255) contra as regiões de referência."""
    m = mascara > 0
    n, rotulos, stats, _ = cv2.connectedComponentsWithStats(mascara)
    toca = np.unique(rotulos[ref["marcador_inteiro"] & m])
    areas = [stats[i, cv2.CC_STAT_AREA] for i in range(1, n)
             if i not in toca and stats[i, cv2.CC_STAT_AREA] >= AREA_MIN_ESPURIO]
    n_cruz = int(ref["cruz"].sum())
    return {
        "marcador_retido_pct": 100 * float(m[ref["marcador"]].mean()),
        "cruz_incluida_pct": 100 * float(m[ref["cruz"]].mean()) if n_cruz else np.nan,
        "fundo_px": int(m[ref["fundo"]].sum()),
        "n_espurios": len(areas),
        "maior_espurio_px": int(max(areas, default=0)),
    }


def amostrar(caminho: str, passo: int, escala: float = ESCALA, extras=()):
    """Gera (k, quadro reduzido) a cada `passo` quadros e nos k de `extras`, lendo em sequência."""
    cap = cv2.VideoCapture(caminho)
    if not cap.isOpened():
        raise FileNotFoundError(caminho)
    k = 0
    while True:
        ok, quadro = cap.read()
        if not ok:
            break
        if k % passo == 0 or k in extras:
            yield k, segmentacao.reduzir(quadro, escala)
        k += 1
    cap.release()


def comparar_video(caminho: str, passo: int, pasta_exemplos: str | None = None):
    """Mede os dois métodos e junta os valores das regiões para histograma e varredura."""
    video = nome_video(caminho)
    extras = {k for v, k in EXEMPLOS if v == video}
    linhas, valores = [], {"marcador": [], "cruz": [], "fundo": []}
    for k, quadro in amostrar(caminho, passo, extras=extras):
        ref = regioes_referencia(quadro)
        if ref is None:
            continue
        mascaras = {}
        for metodo in METODOS:
            t0 = time.perf_counter()
            mascaras[metodo] = segmentacao.segmentar(quadro, metodo)
            ms = 1000 * (time.perf_counter() - t0)
            if k % passo == 0:
                linhas.append({"video": video, "k": k, "metodo": metodo, "ms_segmentar": ms,
                               **medir_mascara(mascaras[metodo], ref)})
        if k % passo == 0:
            d = diferenca_vermelho(quadro)
            h, s, _ = cv2.split(cv2.cvtColor(quadro, cv2.COLOR_BGR2HSV))
            h = np.where(h > 90, h.astype(np.int16) - 180, h)  # vermelho em torno de 0
            sub = np.random.default_rng(k).random(d.shape) < 0.02  # o fundo é enorme: amostra
            for regiao in valores:
                sel = ref[regiao] & (sub if regiao == "fundo" else True)
                valores[regiao].append(np.stack([d[sel], h[sel], s[sel]], 1))
        if pasta_exemplos and k in extras:
            salvar_exemplo(quadro, mascaras, os.path.join(pasta_exemplos, f"{video}_k{k:04d}.png"))
    return pd.DataFrame(linhas, columns=COLUNAS_COMPARACAO), {
        r: np.concatenate(v) if v else np.empty((0, 3)) for r, v in valores.items()}


def varrer_limiar(valores: dict, n_quadros: int) -> pd.DataFrame:
    """Marcador retido e cruz incluída (%) e pixels de fundo por quadro para cada limiar."""
    d = {r: v[:, 0] for r, v in valores.items()}
    return pd.DataFrame([{
        "limiar": t,
        "marcador_retido_pct": 100 * np.mean(d["marcador"] > t),
        "cruz_incluida_pct": 100 * np.mean(d["cruz"] > t),
        # o fundo foi amostrado em 2% dos pixels
        "fundo_px_por_quadro": np.sum(d["fundo"] > t) / 0.02 / n_quadros,
    } for t in LIMIARES_VARRIDOS])


def salvar_exemplo(quadro: np.ndarray, mascaras: dict, destino: str) -> None:
    """Quadro com o contorno de cada método: diferenca em verde, hsv em azul."""
    os.makedirs(os.path.dirname(destino), exist_ok=True)
    img = quadro.copy()
    for metodo, cor in (("hsv", (255, 128, 0)), ("diferenca", (0, 255, 0))):
        contornos, _ = cv2.findContours(mascaras[metodo], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, contornos, -1, cor, 2)
    cv2.imwrite(destino, img)


def figura_histogramas(valores: dict, destino: str) -> None:
    fig, eixos = plt.subplots(1, 3, figsize=(13, 3.6))
    cores = {"marcador": "tab:red", "cruz": "tab:orange", "fundo": "tab:gray"}
    for j, (titulo, bins, linhas) in enumerate([
        ("r − max(g, b)", np.arange(-60, 200, 2), [segmentacao.LIMIAR_VERMELHO]),
        ("H (vermelho em torno de 0)", np.arange(-90, 91, 1),
         [segmentacao.HSV_H_MAX, segmentacao.HSV_H_MIN - 180]),
        ("S", np.arange(0, 257, 4), [segmentacao.HSV_S_MIN]),
    ]):
        ax = eixos[j]
        for regiao, v in valores.items():
            ax.hist(v[:, j], bins=bins, density=True, histtype="step", lw=1.5,
                    color=cores[regiao], label=regiao)
        for x in linhas:
            ax.axvline(x, color="k", ls="--", lw=1)
        ax.set_yscale("log")
        ax.set_title(titulo)
    eixos[0].legend()
    eixos[0].set_ylabel("densidade (log)")
    fig.tight_layout()
    fig.savefig(destino, dpi=150)
    plt.close(fig)


def figura_limiar(v: pd.DataFrame, destino: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(v["limiar"], v["marcador_retido_pct"], "o-", color="tab:red", label="interior do marcador retido")
    ax.plot(v["limiar"], v["cruz_incluida_pct"], "s-", color="tab:orange", label="cruz incluída")
    ax.axvline(segmentacao.LIMIAR_VERMELHO, color="k", ls="--", lw=1)
    ax.set_xlabel("limiar em r − max(g, b)")
    ax.set_ylabel("% dos pixels")
    ax.legend()
    fig.tight_layout()
    fig.savefig(destino, dpi=150)
    plt.close(fig)


def tabela_markdown(df: pd.DataFrame) -> str:
    """Uma linha por vídeo e método."""
    g = df.groupby(["video", "metodo"], sort=False)
    linhas = [
        "| Vídeo | Método | Quadros | Interior do marcador retido (%): mediana / mín | "
        "Cruz incluída (%): mediana / máx | Fundo (px/quadro): mediana / máx | "
        "Espúrios por quadro: máx | Maior espúrio (px) | Segmentar (ms) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for (video, metodo), x in g:
        linhas.append(
            f"| {video} | {metodo} | {len(x)} "
            f"| {x.marcador_retido_pct.median():.1f} / {x.marcador_retido_pct.min():.1f} "
            f"| {x.cruz_incluida_pct.median():.2f} / {x.cruz_incluida_pct.max():.2f} "
            f"| {x.fundo_px.median():.0f} / {x.fundo_px.max():.0f} "
            f"| {x.n_espurios.max()} | {x.maior_espurio_px.max()} | {x.ms_segmentar.median():.1f} |")
    return "\n".join(linhas)


def tabela_limiar(v: pd.DataFrame) -> str:
    linhas = ["| Limiar | Interior do marcador retido (%) | Cruz incluída (%) | Fundo (px/quadro) |",
              "|---|---|---|---|"]
    for _, x in v.iterrows():
        linhas.append(f"| {x.limiar:.0f} | {x.marcador_retido_pct:.2f} | {x.cruz_incluida_pct:.2f} "
                      f"| {x.fundo_px_por_quadro:.0f} |")
    return "\n".join(linhas)


COLUNAS_CONFERENCIA = [
    "video", "k",
    "falha",                # str   "" se mediu; "sem_referencia" (sem núcleo vermelho) ou "mascara_vazia"
    "maior_e_marcador",     # bool  o maior componente da máscara toca o marcador de referência
    "area_marcador_px",     # int   área do maior componente
    "rho",                  # float razão entre os eixos da elipse equivalente do maior componente
    "cruz_px",              # int   pixels da máscara na janela da cruz, longe do marcador
    "n_espurios",           # int   como em medir_mascara()
    "maior_espurio_px",     # int
]


def _rho(componente: np.ndarray) -> float:
    """Razão a/b entre os eixos da elipse equivalente (pose.elipse_equivalente)."""
    return pose.elipse_equivalente(componente).rho


def _falha(motivo: str) -> dict:
    return {"falha": motivo, "maior_e_marcador": False, "area_marcador_px": 0, "rho": np.nan,
            "cruz_px": 0, "n_espurios": 0, "maior_espurio_px": 0}


def conferir_quadro(quadro: np.ndarray) -> dict:
    """Máscara da segmentar() (método padrão) num quadro reduzido: se o maior
    componente é o marcador, quanto sobra da cruz e quantos espúrios aparecem.
    Sem marcador de referência ou com a máscara vazia, o quadro conta como
    falha (`falha` diz o motivo), em vez de sumir da tabela."""
    ref = regioes_referencia(quadro)
    if ref is None:
        return _falha("sem_referencia")
    mascara = segmentacao.segmentar(quadro)
    n, rotulos, stats, _ = cv2.connectedComponentsWithStats(mascara)
    if n < 2:
        return _falha("mascara_vazia")
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    maior = rotulos == i
    perto = cv2.dilate(ref["marcador_inteiro"].astype(np.uint8), _quadrado(RAIO_LONGE)) > 0
    janela = np.zeros(mascara.shape, bool)
    u0, v0, u1, v1 = (round(c * ESCALA) for c in JANELA_CRUZ)
    janela[v0:v1, u0:u1] = True
    medida = medir_mascara(mascara, ref)
    return {
        "falha": "",
        "maior_e_marcador": bool((maior & ref["marcador_inteiro"]).any()),
        "area_marcador_px": int(stats[i, cv2.CC_STAT_AREA]),
        "rho": _rho(maior.astype(np.uint8)),
        "cruz_px": int(((mascara > 0) & janela & ~perto).sum()),
        "n_espurios": medida["n_espurios"],
        "maior_espurio_px": medida["maior_espurio_px"],
    }


def conferir_video(caminho: str, passo: int = 1) -> pd.DataFrame:
    """conferir_quadro() a cada `passo` quadros (padrão: todos)."""
    video = nome_video(caminho)
    linhas = []
    for k, quadro in amostrar(caminho, passo):
        linhas.append({"video": video, "k": k, **conferir_quadro(quadro)})
    return pd.DataFrame(linhas, columns=COLUNAS_CONFERENCIA)


def tabela_conferencia(df: pd.DataFrame) -> str:
    linhas = [
        "| Vídeo | Quadros | Falhas | Marcador é o maior componente | Área do marcador (px) | ρ mínimo "
        "| Pixels da cruz por quadro: máx | Quadros com espúrio ≥ 20 px | Maior espúrio (px) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for video, x in df.groupby("video", sort=False):
        ok = x[x.falha.fillna("") == ""]
        linhas.append(
            f"| {video} | {len(x)} | {len(x) - len(ok)} | {int(x.maior_e_marcador.sum())} "
            f"| {ok.area_marcador_px.min()} a {ok.area_marcador_px.max()} | {ok.rho.min():.2f} "
            f"| {x.cruz_px.max()} | {int((x.n_espurios > 0).sum())} | {x.maior_espurio_px.max()} |")
    return "\n".join(linhas)


def conferir(videos: list[str], passo: int = 1, saida: str = PASTA_SAIDA) -> pd.DataFrame:
    pasta = os.path.join(saida, "segmentacao")
    os.makedirs(pasta, exist_ok=True)
    df = pd.concat([conferir_video(c, passo) for c in videos], ignore_index=True)
    df.to_csv(os.path.join(pasta, "conferencia.csv"), index=False, float_format="%.4f", encoding="utf-8")
    print(f"Saída em {pasta}/conferencia.csv ({len(df)} quadros)\n")
    print(tabela_conferencia(df))
    return df


def main(videos: list[str], passo: int = PASSO_QUADROS, saida: str = PASTA_SAIDA):
    pasta = os.path.join(saida, "segmentacao")
    os.makedirs(pasta, exist_ok=True)
    tabelas, valores = [], {"marcador": [], "cruz": [], "fundo": []}
    for caminho in videos:
        df, v = comparar_video(caminho, passo, os.path.join(pasta, "exemplos"))
        tabelas.append(df)
        for r in valores:
            valores[r].append(v[r])
    df = pd.concat(tabelas, ignore_index=True)
    valores = {r: np.concatenate(v) for r, v in valores.items()}
    n_quadros = df.drop_duplicates(["video", "k"]).shape[0]
    varredura = varrer_limiar(valores, n_quadros)

    df.to_csv(os.path.join(pasta, "comparacao.csv"), index=False, float_format="%.4f", encoding="utf-8")
    varredura.to_csv(os.path.join(pasta, "limiar.csv"), index=False, float_format="%.4f", encoding="utf-8")
    figura_histogramas(valores, os.path.join(pasta, "histogramas.png"))
    figura_limiar(varredura, os.path.join(pasta, "limiar.png"))

    print(f"Saídas em {pasta}/ ({n_quadros} quadros)\n")
    print(tabela_markdown(df))
    print()
    print(tabela_limiar(varredura))
    return df, varredura


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("videos", nargs="*", help="vídeos a comparar (padrão: todos de data/)")
    ap.add_argument("--passo", type=int,
                    help=f"um quadro a cada N (padrão: {PASSO_QUADROS}; com --conferir, 1)")
    ap.add_argument("--saida", default=PASTA_SAIDA, help="pasta de saída")
    ap.add_argument("--conferir", action="store_true",
                    help="só confere a máscara da segmentar(), em todos os quadros (ou a cada --passo)")
    a = ap.parse_args()
    videos = a.videos or listar_videos()
    if not videos:
        raise SystemExit("Nenhum vídeo encontrado em data/")
    if a.conferir:
        conferir(videos, a.passo or 1, a.saida)
    else:
        main(videos, a.passo or PASSO_QUADROS, a.saida)
