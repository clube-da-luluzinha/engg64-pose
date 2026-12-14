"""Pipeline completo: vídeo -> CSV de pose por quadro.

Uso:
    python src/main.py data/video1.MP4 --H data/H.txt [--max-quadros 300] [--psi-inicial RAD]
    python src/main.py data/video1.MP4 --sobreposicao          # também o vídeo com sobreposição

Para cada quadro do vídeo (3840×2160), na ordem do enunciado:
    1. reduz o quadro por ESCALA = 0,5         segmentacao.reduzir()
    2. segmenta o vermelho, r − max(g, b) > 85  segmentacao.segmentar()
       e limpa a máscara (abertura, fechamento  segmentacao.limpar_e_listar()
       e componentes pequenos)
    3. escolhe o marcador e rejeita a cruz      segmentacao.selecionar_marcador()
       do piso; sem marcador, o quadro fica
       inválido e o motivo é contado
    4. centroide e θI pelos momentos            pose.pose_imagem()
    5. (XW, YW) e ψ pela H_L⁻¹                  pose.pose_mundo()
       e ψ coerente com o quadro anterior       pose.resolver_ambiguidade()
Depois do laço, decide a frente do robô em cada trecho de quadros válidos
pelo sentido do movimento (pose.frente_por_trecho()) e calcula t_s com o fps
medido pelos timestamps (convencoes.fps_medido()).

Saídas, em results/:
    <video>_pose.csv     uma linha por quadro, formato de convencoes.COLUNAS_CSV
    <video>_pose.mat     o mesmo, para MATLAB (io_csv.salvar_mat), com H e fps
    <video>_tempos.csv   tempo de processamento por quadro (s), sem a decodificação
    <video>_sobreposicao.mp4  com --sobreposicao: contorno, centroide, eixos,
                         frente (ψ) e caminho percorrido (overlay.gravar_video)
No terminal: a fonte da frente de cada trecho, os motivos dos quadros
inválidos e o resumo (quadros, % válidos, ms/quadro).
"""

from __future__ import annotations

import argparse
import os
import time
from collections import Counter

import cv2
import numpy as np

import avaliacao
import io_csv
import overlay
import pose
import segmentacao
from convencoes import ESCALA, caminho_csv, fps_medido


def processar(caminho_video: str, H: np.ndarray, max_quadros: int | None = None,
              psi_inicial: float | None = None, sobreposicao: str | None = None,
              largura_video: int | None = None):
    """Roda o pipeline em um vídeo e grava o CSV de pose e o de tempos.

    Entrada: caminho do vídeo (3840×2160); H = H_L (mundo em mm -> imagem
    original em px, Eq. 2); max_quadros, para processar só os primeiros N
    (None = todos); psi_inicial, a frente do robô no 1º quadro em rad (None =
    decidida pelo movimento); sobreposicao, caminho do vídeo com sobreposição
    (None = não grava; gravá-lo lê o vídeo uma 2ª vez) e largura_video, a
    largura dele em px (None = a do quadro reduzido, 1920).
    Saída: DataFrame com o CSV gravado em results/<video>_pose.csv, onde
    <video> é o nome do arquivo sem extensão.
    Levanta FileNotFoundError se o vídeo não abrir e ValueError (da
    reduzir()) se um quadro não for 3840×2160.
    """
    video = os.path.splitext(os.path.basename(caminho_video))[0]
    cap = cv2.VideoCapture(caminho_video)
    if not cap.isOpened():
        raise FileNotFoundError(caminho_video)
    fps_cabecalho = cap.get(cv2.CAP_PROP_FPS)

    linhas, estado, psi_ant, tempos = [], None, None, []
    recortes, motivos_k = [], []   # por quadro, só para o vídeo com sobreposição
    motivos = Counter()   # por que cada quadro inválido foi rejeitado (segmentacao.MOTIVOS_REJEICAO)
    t_primeiro_ms = t_ultimo_ms = 0.0
    k = 0
    while max_quadros is None or k < max_quadros:
        ok, quadro = cap.read()
        if not ok:
            break
        t_ultimo_ms = cap.get(cv2.CAP_PROP_POS_MSEC)  # timestamp do quadro recém-lido
        if k == 0:
            t_primeiro_ms = t_ultimo_ms
        t0 = time.perf_counter()
        # t_s fica NaN até o fps medido ser calculado, depois do loop: não usar
        # linha["t_s"] aqui dentro (o fps do cabeçalho erraria até 17 ms)
        linha = io_csv.nova_linha(video, k, np.nan)

        reduzido = segmentacao.reduzir(quadro, ESCALA)
        # limpar_e_listar: a limpeza e a lista de componentes com um único
        # cálculo de componentes conexos, que a seleção reaproveita
        limpa, rotulos, lista = segmentacao.limpar_e_listar(segmentacao.segmentar(reduzido))
        marcador, estado = segmentacao.selecionar_marcador(limpa, estado, (rotulos, lista))

        if marcador is not None:
            uc, vc, thI = pose.pose_imagem(marcador)
            X, Y, psi = pose.pose_mundo(uc, vc, thI, H)
            psi = pose.resolver_ambiguidade(psi, psi_ant, psi_inicial)
            psi_ant = psi
            linha.update(valido=1, uc_px=uc, vc_px=vc, thetaI_rad=thI,
                         XW_mm=X, YW_mm=Y, psi_rad=psi)
        else:
            motivos[(estado or {}).get("motivo") or "sem_componente"] += 1

        tempos.append(time.perf_counter() - t0)
        if sobreposicao:   # fora do tempo medido: não é parte do método
            recortes.append(overlay.recortar(marcador))
            motivos_k.append(None if marcador is not None else (estado or {}).get("motivo"))
        linhas.append(linha)
        k += 1
    cap.release()

    # t_s = k / fps com o fps medido pelos timestamps, não o CAP_PROP_FPS
    # (no video1 o cabeçalho dá 29,992; a taxa real é 30000/1001).
    fps = fps_medido(len(linhas), t_primeiro_ms, t_ultimo_ms, fps_cabecalho)
    for linha in linhas:
        linha["t_s"] = linha["k"] / fps

    # Frente (etapa 5: "identificação inicial da frente + continuidade
    # temporal"). No laço acima, a continuidade já escolheu entre ψ e ψ + π
    # quadro a quadro. Aqui, a frente de cada trecho (quadros válidos separados
    # por lacunas de mais de pose.LACUNA_MAX_QUADROS) é decidida pelo sentido
    # do movimento: o robô nunca anda de ré nos vídeos. Com --psi-inicial, o
    # 1º trecho fica com a frente dada à mão e os seguintes vão pelo movimento,
    # porque na lacuna o robô pode ter girado e a continuidade não vale mais.
    col = {c: np.array([linha[c] for linha in linhas], dtype=float) for c in ("k", "XW_mm", "YW_mm", "psi_rad")}
    psi_novo, trechos = pose.frente_por_trecho(col["k"], col["XW_mm"], col["YW_mm"], col["psi_rad"],
                                               psi_inicial_dado=psi_inicial is not None)
    for linha, p in zip(linhas, psi_novo):
        if linha["valido"]:
            linha["psi_rad"] = float(p)
    for i, t in enumerate(trechos):
        if t["fonte"] == "continuidade":
            if i == 0:
                print(f"  aviso: k={t['k_inicio']}–{t['k_fim']}: robô quase parado, frente não decidida "
                      "(use --psi-inicial)")
            else:
                print(f"  aviso: k={t['k_inicio']}–{t['k_fim']}: robô quase parado depois de uma lacuna; "
                      "frente mantida pela continuidade com o trecho anterior")
    print(f"  frente: {resumo_trechos(trechos)}")
    print(f"  inválidos: {resumo_motivos(motivos)}")

    df = io_csv.salvar(linhas, caminho_csv(video))
    # tempo de processamento por quadro (sem a decodificação do vídeo), ao lado
    # do CSV: o formato do CSV de pose é o do enunciado e não ganha coluna.
    # O caminho sai do caminho_csv(), e não de avaliacao.caminho_tempos(), para
    # o arquivo de tempos acompanhar o CSV de pose quando alguém troca a pasta
    # (os testes trocam main.caminho_csv por uma pasta temporária).
    caminho_tempos = os.path.join(os.path.dirname(caminho_csv(video)), f"{video}_tempos.csv")
    avaliacao.salvar_tempos(tempos, caminho_tempos, k=[linha["k"] for linha in linhas])
    print(f"{video}: {len(df)} quadros, {df['valido'].mean():.1%} válidos, "
          f"{1000 * np.mean(tempos):.1f} ms/quadro -> {caminho_csv(video)}")

    # .mat para a entrega ("arquivos de resultados em MAT, CSV ou equivalente")
    io_csv.salvar_mat(df, io_csv.caminho_mat(caminho_csv(video)), H=H, fps=fps)
    if sobreposicao:
        n, codificacao = overlay.gravar_video(caminho_video, df, recortes, H, sobreposicao, motivos_k,
                                              largura_video, fps=fps)
        print(f"  sobreposição: {n} quadros, {codificacao} -> {sobreposicao}")
        if n != len(df):
            print(f"  aviso: a 2ª leitura do vídeo parou em {n} de {len(df)} quadros")
    return df


def resumo_motivos(motivos: Counter) -> str:
    """Uma linha com os motivos de rejeição dos quadros inválidos, ex.: "area: 3, borda: 1"."""
    if not motivos:
        return "nenhum"
    return ", ".join(f"{m}: {n}" for m, n in motivos.most_common())


def resumo_trechos(trechos: list[dict]) -> str:
    """Uma linha para o log e o relatório, ex.: "1 trecho (movimento: 1)"."""
    if not trechos:
        return "nenhum trecho válido"
    fontes = Counter(t["fonte"] for t in trechos)   # na ordem em que aparecem
    partes = ", ".join(f"{f}: {n}" for f, n in fontes.items())
    return f"{len(trechos)} trecho{'s' if len(trechos) > 1 else ''} ({partes})"


def ler_argumentos(argv: list[str] | None = None) -> argparse.Namespace:
    """Argumentos da linha de comando; a.sobreposicao já vem como caminho (ou None)."""
    ap = argparse.ArgumentParser(description="Pipeline completo: vídeo -> results/<video>_pose.csv")
    ap.add_argument("video", help="vídeo 3840×2160, ex.: data/video1.MP4")
    ap.add_argument("--H", default="data/H.txt", help="matriz 3×3 mundo(mm) -> imagem(px)")
    ap.add_argument("--max-quadros", type=int, default=None, help="processa só os N primeiros quadros")
    ap.add_argument("--sobreposicao", action="store_true",
                    help="grava também o vídeo com sobreposição em results/<video>_sobreposicao.mp4")
    ap.add_argument("--saida-sobreposicao", default=None, metavar="ARQUIVO",
                    help="outro caminho para o vídeo com sobreposição (implica --sobreposicao)")
    ap.add_argument("--largura-video", type=int, default=None,
                    help="largura do vídeo com sobreposição em px (padrão: 1920, a do quadro reduzido)")
    ap.add_argument("--psi-inicial", type=float, default=None,
                    help="frente do robô no 1º quadro (rad), vale para o 1º trecho; sem ele, e nos "
                         "trechos depois de lacunas longas, a frente sai do sentido do movimento")
    a = ap.parse_args(argv)
    # --sobreposicao é só uma chave (sem valor), para não engolir o nome do
    # vídeo quando vem antes dele; o caminho fica no --saida-sobreposicao
    if a.saida_sobreposicao:
        a.sobreposicao = a.saida_sobreposicao
    elif a.sobreposicao:   # padrão: ao lado do CSV
        nome = os.path.splitext(os.path.basename(a.video))[0]
        a.sobreposicao = os.path.join(os.path.dirname(caminho_csv(nome)), f"{nome}_sobreposicao.mp4")
    else:
        a.sobreposicao = None
    return a


if __name__ == "__main__":
    a = ler_argumentos()
    processar(a.video, np.loadtxt(a.H), a.max_quadros, a.psi_inicial, a.sobreposicao, a.largura_video)
