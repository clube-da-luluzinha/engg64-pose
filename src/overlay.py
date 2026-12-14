"""Sobreposição da etapa 4: contorno, elipse equivalente, eixos e centroide.

Responsável: Clara.

Serve para conferir a etapa 4 quadro a quadro e para os dois vídeos com
sobreposição da entrega. Desenha com OpenCV (BGR), sem matplotlib, para poder
ir direto para um cv2.VideoWriter.

O quadro pode ter o tamanho da máscara (quadro reduzido) ou outro tamanho
(ex.: o original 3840×2160): as coordenadas são levadas para o quadro com a
mesma convenção de centro de pixel de convencoes.para_original().
"""

from __future__ import annotations

import os
import shutil
import subprocess

import cv2
import numpy as np

import segmentacao
from convencoes import ESCALA, para_reduzida
from pose import ElipseEquivalente, elipse_equivalente, mundo_para_imagem

# Cores em BGR (as mesmas do ED9: contorno amarelo, elipse magenta,
# eixo principal vermelho, secundário ciano)
COR_CONTORNO = (0, 255, 255)
COR_ELIPSE = (255, 0, 255)
COR_EIXO_PRINCIPAL = (0, 0, 255)
COR_EIXO_SECUNDARIO = (255, 255, 0)
COR_CENTROIDE = (0, 0, 255)
COR_TEXTO = (255, 255, 255)
COR_AVISO = (0, 165, 255)

# Espessura e tamanho do texto proporcionais à largura do quadro:
# 2 px e fonte 0,6 num quadro de 960 px de largura (4 px e 1,2 a 1920 px, o
# quadro reduzido com ESCALA = 0,5; 8 px e 2,4 no original 3840 px).
# É só a referência do desenho: não depende do valor de ESCALA.
LARGURA_REF = 960

# O marcador é pequeno no quadro: no video1 a elipse dá a ≈ 38 e b ≈ 21 px a
# 1920 px, um marcador de ~66×36 px (~33×18 px a 960 px). Por isso
# os eixos vão além da elipse para não sumirem sob o contorno e o centroide,
# e o disco do centroide é pequeno (raio = espessura da linha) para não
# cobrir o marcador. Como a espessura acompanha a largura, a proporção entre
# desenho e marcador é a mesma em qualquer escala.
FATOR_EIXOS = 1.5          # meio-comprimento dos eixos desenhados = 1,5·a e 1,5·b
RAIO_CENTROIDE_ESP = 1.0   # raio do disco do centroide, em espessuras de linha
_SHIFT = 4                # desenho com precisão de 1/16 px
_F = 1 << _SHIFT


def _pt(u: float, v: float) -> tuple[int, int]:
    return int(round(u * _F)), int(round(v * _F))


def desenhar_overlay(quadro_bgr: np.ndarray, mascara: np.ndarray | None,
                     elipse: ElipseEquivalente | None = None,
                     pose: tuple[float, float, float] | None = None,
                     k: int | None = None) -> np.ndarray:
    """Desenha a etapa 4 sobre uma CÓPIA do quadro.

    Entradas
        quadro_bgr  quadro BGR (reduzido ou original).
        mascara     máscara do marcador no quadro reduzido, ou None se o
                    quadro foi inválido (aí só escreve "sem detecção").
        elipse      resultado de pose.elipse_equivalente(mascara); se None,
                    é calculado aqui.
        pose        (uc, vc, thetaI) para o texto, com uc, vc em 3840×2160.
                    Se None, o texto mostra só θI.
        k           índice do quadro, opcional, para o texto.
    Saída: novo quadro BGR, mesmo tamanho do de entrada.
    """
    saida = quadro_bgr.copy()
    if saida.ndim == 2:
        saida = cv2.cvtColor(saida, cv2.COLOR_GRAY2BGR)
    larg = saida.shape[1]
    esp = max(1, round(2 * larg / LARGURA_REF))
    fonte = 0.6 * larg / LARGURA_REF

    linhas_texto = [] if k is None else [f"k = {k}"]

    if mascara is None or not np.any(mascara):
        linhas_texto.append("sem deteccao")
        _escrever(saida, linhas_texto, fonte, esp, aviso=True)
        return saida

    if elipse is None:
        elipse = elipse_equivalente(mascara)

    # Fator entre a máscara e o quadro em que desenhamos
    s = larg / mascara.shape[1]
    _checar_proporcao(saida.shape[:2], mascara.shape[:2])

    def para_quadro(u, v):
        return (np.asarray(u) + 0.5) * s - 0.5, (np.asarray(v) + 0.5) * s - 0.5

    # Contorno externo do marcador
    contornos, _ = cv2.findContours((mascara != 0).astype(np.uint8),
                                    cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in contornos:
        cu, cv_ = para_quadro(c[:, 0, 0], c[:, 0, 1])
        pts = np.round(np.stack([cu, cv_], axis=1) * _F).astype(np.int32)
        cv2.polylines(saida, [pts], True, COR_CONTORNO, esp, cv2.LINE_AA, _SHIFT)

    uc, vc = para_quadro(elipse.u, elipse.v)
    a, b, th = elipse.a * s, elipse.b * s, elipse.theta
    eu = np.array([np.cos(th), np.sin(th)])      # eixo principal
    es = np.array([-np.sin(th), np.cos(th)])     # eixo secundário

    # Elipse equivalente (cv2.ellipse: ângulo em graus, mesmo sentido +u→+v)
    cv2.ellipse(saida, _pt(uc, vc), _pt(a, b), np.degrees(th), 0, 360,
                COR_ELIPSE, esp, cv2.LINE_AA, _SHIFT)
    # Eixos principal e secundário passando pelo centroide, além da elipse
    for e, r, cor in ((eu, FATOR_EIXOS * a, COR_EIXO_PRINCIPAL),
                      (es, FATOR_EIXOS * b, COR_EIXO_SECUNDARIO)):
        cv2.line(saida, _pt(uc - r * e[0], vc - r * e[1]),
                 _pt(uc + r * e[0], vc + r * e[1]), cor, esp, cv2.LINE_AA, _SHIFT)
    # Centroide: disco pequeno com borda branca fina, por cima dos eixos
    r_c = int(round(RAIO_CENTROIDE_ESP * esp * _F))
    cv2.circle(saida, _pt(uc, vc), r_c + _F, (255, 255, 255), -1, cv2.LINE_AA, _SHIFT)
    cv2.circle(saida, _pt(uc, vc), r_c, COR_CENTROIDE, -1, cv2.LINE_AA, _SHIFT)

    if pose is not None:
        linhas_texto.append(f"uc, vc = ({pose[0]:.1f}, {pose[1]:.1f}) px")
    linhas_texto.append(f"thetaI = {np.degrees(elipse.theta):+.1f} graus")
    linhas_texto.append(f"rho = {elipse.rho:.2f}")
    aviso = not elipse.orientacao_confiavel
    if aviso:
        linhas_texto.append("thetaI pouco confiavel (rho baixo)")
    _escrever(saida, linhas_texto, fonte, esp, aviso)
    return saida


def _checar_proporcao(forma_quadro, forma_mascara):
    """Levanta ValueError se quadro e máscara não tiverem a mesma proporção.

    A escala entre os dois sai da largura; se a altura não bater com ela (até
    1 px da máscara de arredondamento), o centroide vertical sairia errado.
    """
    (hq, wq), (hm, wm) = forma_quadro, forma_mascara
    s = wq / wm
    if abs(hm * s - hq) > s:
        raise ValueError(f"máscara {wm}×{hm} e quadro {wq}×{hq} com proporções "
                         "diferentes: a escala sai da largura e o v ficaria errado")


def _escrever(img, linhas, fonte, esp, aviso=False):
    """Texto no canto superior esquerdo, com contorno preto para ler em qualquer fundo."""
    y = int(28 * fonte / 0.6)
    passo = int(26 * fonte / 0.6)
    for i, txt in enumerate(linhas):
        cor = COR_AVISO if aviso and i == len(linhas) - 1 else COR_TEXTO
        org = (int(10 * fonte / 0.6), y + i * passo)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, fonte, (0, 0, 0), esp + 2, cv2.LINE_AA)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, fonte, cor, esp, cv2.LINE_AA)


# --- Vídeos com sobreposição da entrega -----------------------------------------
#
# O main.py grava o vídeo numa 2ª leitura do vídeo de entrada, depois do CSV:
# a frente do robô (ψ) só fica decidida depois do laço (pose.frente_por_trecho),
# e a seta tem de mostrar o ψ final. Da 1ª leitura vem só o recorte do
# marcador de cada quadro (recortar()), para não refazer a segmentação.

COR_FRENTE = (0, 220, 0)        # seta da frente do robô (ψ), verde
COR_TRILHA = (255, 255, 255)    # caminho já percorrido pelo centroide
COMPRIMENTO_SETA_MM = 250.0     # comprimento da seta da frente, medido no piso
# Codificação do vídeo: H.264 pelo ffmpeg, se ele estiver instalado (toca em
# qualquer player e no navegador, e o arquivo sai ~2,5× menor: 11 MB contra
# 27 MB no video1); senão, MPEG-4 Parte 2 pelo próprio OpenCV, que não precisa
# de nada além do opencv-python, mas não toca no navegador.
FOURCC_VIDEO = "mp4v"
FFMPEG_H264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart"]


class _EscritorFFmpeg:
    """Manda os quadros BGR para o ffmpeg pela entrada padrão (H.264)."""

    def __init__(self, ffmpeg: str, destino: str, fps: float, tamanho: tuple[int, int]):
        cmd = [ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{tamanho[0]}x{tamanho[1]}", "-r", f"{fps:.6f}", "-i", "-", *FFMPEG_H264, destino]
        self._p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, img: np.ndarray) -> None:
        self._p.stdin.write(np.ascontiguousarray(img).tobytes())

    def release(self) -> None:
        self._p.stdin.close()
        erro = self._p.stderr.read().decode(errors="replace")
        if self._p.wait() != 0:
            raise RuntimeError(f"ffmpeg falhou: {erro.strip()}")


def _abrir_escritor(destino: str, fps: float, tamanho: tuple[int, int], usar_ffmpeg: bool):
    ffmpeg = shutil.which("ffmpeg") if usar_ffmpeg else None
    if ffmpeg:
        return _EscritorFFmpeg(ffmpeg, destino, fps, tamanho), "H.264 (ffmpeg)"
    escritor = cv2.VideoWriter(destino, cv2.VideoWriter_fourcc(*FOURCC_VIDEO), fps, tamanho)
    if not escritor.isOpened():
        raise RuntimeError(f"não consegui abrir {destino} para escrita ({FOURCC_VIDEO})")
    return escritor, f"MPEG-4 ({FOURCC_VIDEO}, OpenCV)"


def recortar(marcador: np.ndarray | None):
    """Guarda só a caixa do marcador (máscara do quadro reduzido): (u0, v0, recorte) ou None."""
    if marcador is None or not np.any(marcador):
        return None
    vs, us = np.nonzero(marcador)
    u0, v0 = int(us.min()), int(vs.min())
    return u0, v0, np.ascontiguousarray(marcador[v0:vs.max() + 1, u0:us.max() + 1] != 0)


def mascara_do_recorte(recorte, forma: tuple[int, int]) -> np.ndarray | None:
    """Máscara uint8 do tamanho `forma` (alt., larg.) com o recorte de recortar() no lugar."""
    if recorte is None:
        return None
    u0, v0, r = recorte
    mascara = np.zeros(forma, np.uint8)
    mascara[v0:v0 + r.shape[0], u0:u0 + r.shape[1]][r] = 255
    return mascara


def desenhar_quadro_video(reduzido: np.ndarray, recorte, linha: dict, H: np.ndarray,
                          trilha: list[list[tuple[float, float]]], motivo: str | None = None) -> np.ndarray:
    """Um quadro do vídeo da entrega, no tamanho do quadro reduzido.

    Por cima do desenhar_overlay() (contorno, elipse, eixos, centroide e o
    texto da pose na imagem): o caminho já percorrido pelo centroide
    (`trilha`, trechos de pontos no quadro reduzido), uma seta verde com a
    frente do robô (ψ final, levado para a imagem pela H_L) e, embaixo, t,
    (XW, YW) e ψ, ou o motivo de o quadro ser inválido.
    linha: uma linha do CSV de pose (dict ou pandas.Series).
    """
    mascara = mascara_do_recorte(recorte, reduzido.shape[:2])
    valido = bool(linha["valido"]) and mascara is not None
    pose_txt = (linha["uc_px"], linha["vc_px"], linha["thetaI_rad"]) if valido else None
    saida = desenhar_overlay(reduzido, mascara if valido else None, pose=pose_txt, k=int(linha["k"]))
    larg = saida.shape[1]
    esp = max(1, round(2 * larg / LARGURA_REF))
    fonte = 0.6 * larg / LARGURA_REF

    pts = [np.round(np.array(t) * _F).astype(np.int32) for t in trilha if len(t) > 1]
    if pts:
        cv2.polylines(saida, pts, False, COR_TRILHA, max(1, esp // 2), cv2.LINE_AA, _SHIFT)

    if valido:
        X, Y, psi = linha["XW_mm"], linha["YW_mm"], linha["psi_rad"]
        uf, vf = mundo_para_imagem(X + COMPRIMENTO_SETA_MM * np.cos(psi), Y + COMPRIMENTO_SETA_MM * np.sin(psi), H)
        u0, v0 = para_reduzida(linha["uc_px"], linha["vc_px"])
        u1, v1 = para_reduzida(uf[0], vf[0])
        cv2.arrowedLine(saida, _pt(float(u0), float(v0)), _pt(float(u1), float(v1)), COR_FRENTE,
                        esp, cv2.LINE_AA, _SHIFT, 0.25)
        texto = [f"t = {linha['t_s']:.2f} s",
                 f"XW, YW = ({X:.0f}, {Y:.0f}) mm",
                 f"psi = {np.degrees(psi):+.1f} graus (seta verde = frente)"]
    else:
        texto = [f"t = {linha['t_s']:.2f} s", f"quadro invalido: {motivo or 'sem marcador'}"]
    _escrever_embaixo(saida, texto, fonte, esp, aviso=not valido)
    return saida


def gravar_video(caminho_video: str, df, recortes: list, H: np.ndarray, destino: str,
                 motivos: list | None = None, largura: int | None = None,
                 usar_ffmpeg: bool = True, fps: float | None = None) -> tuple[int, str]:
    """Lê o vídeo de novo e grava o vídeo com sobreposição (desenhar_quadro_video).

    df: o CSV de pose já final; recortes[k]: recortar() do marcador do quadro k
    (None se inválido); motivos[k]: motivo da rejeição, para o texto. O vídeo
    sai no fps medido (t_s) e na resolução do quadro reduzido, ou com
    `largura` px de largura (a altura acompanha), em H.264 se houver ffmpeg
    (FFMPEG_H264) e em MPEG-4 pelo OpenCV se não. Devolve (quadros gravados,
    codificação usada).
    """
    linhas = df.to_dict("records")
    n = len(linhas)
    if fps is None:   # sem o fps do main.py: o mesmo, tirado de t_s = k / fps
        fps = (n - 1) / linhas[-1]["t_s"] if n > 1 and linhas[-1]["t_s"] > 0 else 30.0
    cap = cv2.VideoCapture(caminho_video)
    if not cap.isOpened():
        raise FileNotFoundError(caminho_video)
    os.makedirs(os.path.dirname(destino) or ".", exist_ok=True)
    escritor, codificacao, trilha, gravados = None, "", [[]], 0
    try:
        for k, linha in enumerate(linhas):
            ok, quadro = cap.read()
            if not ok:
                break
            reduzido = segmentacao.reduzir(quadro, ESCALA)
            if linha["valido"]:
                trilha[-1].append(tuple(float(x) for x in para_reduzida(linha["uc_px"], linha["vc_px"])))
            elif trilha[-1]:
                trilha.append([])
            img = desenhar_quadro_video(reduzido, recortes[k], linha, H, trilha,
                                        motivos[k] if motivos else None)
            if largura and largura != img.shape[1]:
                # lados pares: o H.264 em yuv420p não aceita ímpar
                w = max(2, largura // 2 * 2)
                h = max(2, round(img.shape[0] * w / img.shape[1] / 2) * 2)
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            if escritor is None:
                escritor, codificacao = _abrir_escritor(destino, fps, (img.shape[1], img.shape[0]), usar_ffmpeg)
            escritor.write(img)
            gravados += 1
    finally:
        cap.release()
        if escritor is not None:
            escritor.release()
    return gravados, codificacao


def _escrever_embaixo(img, linhas, fonte, esp, aviso=False):
    """Como _escrever(), mas no canto inferior esquerdo."""
    passo = int(26 * fonte / 0.6)
    y0 = img.shape[0] - int(12 * fonte / 0.6) - passo * (len(linhas) - 1)
    for i, txt in enumerate(linhas):
        cor = COR_AVISO if aviso and i == len(linhas) - 1 else COR_TEXTO
        org = (int(10 * fonte / 0.6), y0 + i * passo)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, fonte, (0, 0, 0), esp + 2, cv2.LINE_AA)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, fonte, cor, esp, cv2.LINE_AA)
