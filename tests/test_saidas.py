"""Saídas da entrega: .mat do CSV de pose e vídeo com sobreposição (main.py --sobreposicao)."""

import os
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import cv2  # noqa: E402
from scipy.io import loadmat  # noqa: E402

import io_csv  # noqa: E402
import main  # noqa: E402
import overlay  # noqa: E402

N_QUADROS, FPS, LARG, ALT = 10, 10.0, 64, 48
INVALIDOS = (4, 5)   # quadros sem marcador no vídeo sintético


def _quadro(k):
    q = np.zeros((ALT, LARG, 3), np.uint8)
    if k not in INVALIDOS:
        q[20:26, 10 + 3 * k:24 + 3 * k] = 255   # retângulo branco andando para a direita
    return q


@pytest.fixture
def video_sintetico(tmp_path):
    caminho = str(tmp_path / "sintetico.avi")
    w = cv2.VideoWriter(caminho, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (LARG, ALT))
    if not w.isOpened():
        pytest.skip("OpenCV sem codec MJPG para escrever o vídeo de teste")
    for k in range(N_QUADROS):
        w.write(_quadro(k))
    w.release()
    teste = cv2.VideoWriter(str(tmp_path / "t.mp4"), cv2.VideoWriter_fourcc(*overlay.FOURCC_VIDEO), FPS, (LARG, ALT))
    if not teste.isOpened():
        pytest.skip(f"OpenCV sem o codec {overlay.FOURCC_VIDEO}")
    teste.release()
    return caminho


def _pipeline_falso(monkeypatch):
    """Sem redução nem limpeza: o marcador é o que for branco no quadro."""
    monkeypatch.setattr(main.segmentacao, "reduzir", lambda q, e: q)
    monkeypatch.setattr(main.segmentacao, "segmentar", lambda q: (q[..., 0] > 127).astype(np.uint8) * 255)
    monkeypatch.setattr(main.segmentacao, "limpar_e_listar", lambda m: (m, None, None))
    monkeypatch.setattr(main.segmentacao, "selecionar_marcador",
                        lambda m, e, listados=None: (m if m.any() else None, e))


def test_mat_tem_as_colunas_do_csv(tmp_path):
    linhas = []
    for k in range(3):
        linha = io_csv.nova_linha("v", k, 30.0)
        if k != 1:
            linha.update(valido=1, uc_px=100.0 + k, vc_px=50.0, thetaI_rad=0.1, XW_mm=1.0, YW_mm=2.0, psi_rad=0.5)
        linhas.append(linha)
    df = io_csv.salvar(linhas, str(tmp_path / "v_pose.csv"))
    caminho = io_csv.caminho_mat(str(tmp_path / "v_pose.csv"))
    assert caminho.endswith("v_pose.mat")
    io_csv.salvar_mat(df, caminho, H=np.eye(3), fps=30.0)
    m = loadmat(caminho)
    assert m["uc_px"].shape == (3, 1)                    # vetor coluna, como no MATLAB
    assert np.array_equal(m["k"].ravel(), [0, 1, 2])
    assert np.isnan(m["XW_mm"][1, 0]) and m["valido"][1, 0] == 0
    assert m["psi_rad"][0, 0] == pytest.approx(0.5)
    assert str(m["video"][0]) == "v"
    assert np.array_equal(m["H"], np.eye(3)) and m["fps"][0, 0] == 30.0


def test_recorte_ida_e_volta():
    m = np.zeros((40, 60), np.uint8)
    m[10:15, 20:35] = 255
    m[12, 20] = 0
    rec = overlay.recortar(m)
    assert rec[:2] == (20, 10) and rec[2].shape == (5, 15)
    assert np.array_equal(overlay.mascara_do_recorte(rec, m.shape), m)
    assert overlay.recortar(None) is None and overlay.recortar(np.zeros((4, 4), np.uint8)) is None
    assert overlay.mascara_do_recorte(None, (4, 4)) is None


@pytest.mark.parametrize("com_ffmpeg", [True, False])
def test_processar_grava_mat_e_video(video_sintetico, tmp_path, monkeypatch, com_ffmpeg):
    if com_ffmpeg and shutil.which("ffmpeg") is None:
        pytest.skip("sem ffmpeg nesta máquina")
    if not com_ffmpeg:   # o caminho sem ffmpeg: MPEG-4 pelo próprio OpenCV
        monkeypatch.setattr(overlay.shutil, "which", lambda nome: None)
    _pipeline_falso(monkeypatch)
    monkeypatch.chdir(tmp_path)
    destino = str(tmp_path / "saida" / "sintetico_sobreposicao.mp4")

    df = main.processar(video_sintetico, np.eye(3), sobreposicao=destino, largura_video=2 * LARG + 1)

    assert list(df["valido"]) == [0 if k in INVALIDOS else 1 for k in range(N_QUADROS)]
    m = loadmat(os.path.join("results", "sintetico_pose.mat"))
    assert np.array_equal(m["valido"].ravel(), df["valido"].to_numpy())
    cap = cv2.VideoCapture(destino)
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == N_QUADROS
    # largura ímpar pedida: sai a par mais próxima abaixo, com a proporção mantida
    assert (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (2 * LARG, 2 * ALT)
    assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(FPS, rel=0.01)
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="replace").lower()
    assert fourcc in (("avc1", "h264") if com_ffmpeg else ("mp4v", "fmp4"))
    cap.release()


def test_sem_sobreposicao_nao_grava_video(video_sintetico, tmp_path, monkeypatch):
    _pipeline_falso(monkeypatch)
    monkeypatch.chdir(tmp_path)
    main.processar(video_sintetico, np.eye(3))
    assert os.path.exists(os.path.join("results", "sintetico_pose.mat"))
    assert not [f for f in os.listdir("results") if f.endswith(".mp4")]


def test_quadro_invalido_desenha_sem_seta(tmp_path):
    reduzido = np.zeros((ALT, LARG, 3), np.uint8)
    linha = pd.Series(io_csv.nova_linha("v", 3, 10.0))
    img = overlay.desenhar_quadro_video(reduzido, None, linha, np.eye(3), [[]], motivo="area")
    assert img.shape == reduzido.shape and img.any()     # só o texto
    verde = (img[..., 1] > 200) & (img[..., 0] < 80) & (img[..., 2] < 80)
    assert not verde.any()                               # sem a seta da frente


def test_argumentos_da_sobreposicao():
    # chave sem valor: antes do vídeo, não engole o nome dele
    a = main.ler_argumentos(["--sobreposicao", "data/video1.MP4"])
    assert a.video == "data/video1.MP4"
    assert os.path.basename(a.sobreposicao) == "video1_sobreposicao.mp4"
    assert main.ler_argumentos(["data/video1.MP4"]).sobreposicao is None
    a = main.ler_argumentos(["data/video2.MP4", "--saida-sobreposicao", "x/v2.mp4"])
    assert a.sobreposicao == "x/v2.mp4"


def test_seta_usa_a_frente_do_psi():
    """A seta vai do centroide para o lado de ψ; com ψ + π, para o lado oposto."""
    H = np.array([[0, -0.9102, 1952.5904], [-0.9236, 0, 1081.7977], [0, 0, 1]])
    fundo = np.zeros((1080, 1920, 3), np.uint8)
    pontas = []
    for psi in (0.0, np.pi):    # ψ = 0: frente em +XW, que é para cima na imagem
        linha = pd.Series(io_csv.nova_linha("v", 0, 30.0))
        linha.update(pd.Series(dict(valido=1, uc_px=1952.6, vc_px=1081.8, thetaI_rad=np.pi / 2,
                                    XW_mm=0.0, YW_mm=0.0, psi_rad=psi)))
        m = np.zeros((1080, 1920), np.uint8)
        m[520:562, 960:992] = 255
        img = overlay.desenhar_quadro_video(fundo, overlay.recortar(m), linha, H, [[]])
        verde = (img[..., 1] > 200) & (img[..., 0] < 80) & (img[..., 2] < 80)
        pontas.append(np.nonzero(verde)[0].mean())          # linha média da seta
    assert pontas[0] < 540 < pontas[1]                      # para cima com ψ = 0, para baixo com ψ = π
