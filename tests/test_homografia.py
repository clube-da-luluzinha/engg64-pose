"""Etapa 5: H_L⁻¹, normalização, (XW, YW) e ψ por dois pontos (Eqs. 4–6)."""

import os
import sys

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import conferir_homografia  # noqa: E402
import pose  # noqa: E402
from convencoes import ALTURA_ORIGINAL, LARGURA_ORIGINAL, wrap_pi  # noqa: E402

RAIZ = os.path.join(os.path.dirname(__file__), "..")


def _H():
    return np.loadtxt(os.path.join(RAIZ, "data", "H.txt"))


def _dif_mod_pi(a, b):
    """|a − b| módulo 180°, em rad (ψ do pipeline ainda tem a ambiguidade)."""
    return np.abs(wrap_pi(2 * (np.asarray(a) - np.asarray(b)))) / 2


def test_ida_e_volta_pela_H_L():
    # mundo -> imagem pela Eq. 2 e de volta pelas Eqs. 4–5
    H = _H()
    X = np.array([0.0, 800.0, -1100.0, 350.0, -600.0])
    Y = np.array([0.0, -1500.0, 900.0, 1700.0, -250.0])
    u, v = pose.mundo_para_imagem(X, Y, H)
    X2, Y2 = pose.imagem_para_mundo(u, v, H)
    assert np.allclose(X, X2) and np.allclose(Y, Y2)


def test_pontos_conhecidos():
    # origem do mundo no pixel (h13, h23) da H_L; 1 px em −v anda 1/0,9236 mm em +XW
    # e 1 px em −u anda 1/0,9102 mm em +YW (CONVENCOES.md, eixos do mundo)
    X, Y = pose.imagem_para_mundo([1952.5904, 1952.5904, 1952.5904 - 910.2],
                                  [1081.7977, 1081.7977 - 923.6, 1081.7977], _H())
    assert np.allclose(X, [0, 1000, 0]) and np.allclose(Y, [0, 0, 1000])


def test_normaliza_pela_terceira_componente():
    # a H_L é afim (s = 1); multiplicar H por uma constante não pode mudar nada
    u, v = [100.0, 3000.0], [2000.0, 400.0]
    X1, Y1 = pose.imagem_para_mundo(u, v, _H())
    X2, Y2 = pose.imagem_para_mundo(u, v, 7.5 * _H())
    assert np.allclose(X1, X2) and np.allclose(Y1, Y2)


def test_pose_mundo_centroide_e_o_ponto_1():
    X, Y, _ = pose.pose_mundo(2500.0, 700.0, 0.3, _H())
    X1, Y1 = pose.imagem_para_mundo(2500.0, 700.0, _H())
    assert np.isclose(X, X1[0]) and np.isclose(Y, Y1[0])


@pytest.mark.parametrize("graus", [0, 90])
def test_psi_nos_eixos(graus):
    # θI = 0 (+u na imagem) é −YW no mundo: ψ = −90°; θI = 90° (+v) é −XW: ψ = 180°
    _, _, psi = pose.pose_mundo(2000.0, 1000.0, np.radians(graus), _H())
    assert np.isclose(np.degrees(psi), {0: -90, 90: 180}[graus])


@pytest.mark.parametrize("l_px", [1.0, 50.0, 1000.0])
def test_psi_nao_depende_de_l(l_px):
    # H_L afim: a direção do vetor no mundo não depende do comprimento ℓ
    _, _, psi_ref = pose.pose_mundo(2300.0, 1500.0, -0.7, _H())
    _, _, psi = pose.pose_mundo(2300.0, 1500.0, -0.7, _H(), l_px=l_px)
    assert np.isclose(psi, psi_ref, atol=1e-12)


@pytest.mark.parametrize("l_px", [0.0, -10.0, np.nan])
def test_l_precisa_ser_positivo(l_px):
    with pytest.raises(ValueError):
        pose.pose_mundo(2000.0, 1000.0, 0.2, _H(), l_px=l_px)


@pytest.mark.parametrize("video", ["video1", "video2"])
def test_confere_com_ground_truth(video):
    # GT da Amanda (PR #9): centroide e ψ vêm dos cliques nas pontas do marcador.
    # É teste de REGRESSÃO: o GT usa a mesma H_L e a mesma imagem_para_mundo(),
    # e o θI dele sai das mesmas pontas, então XW, YW e ψ batem por construção.
    # A comparação independente (θI da segmentação × pontas clicadas) está em
    # "Viés no θI", docs/ground_truth.md.
    caminho = os.path.join(RAIZ, "data", "ground_truth", f"{video}_gt.csv")
    gt = pd.read_csv(caminho)
    gt = gt[gt["visivel"] == 1]
    r = np.array([pose.pose_mundo(u, v, th, _H())
                  for u, v, th in zip(gt["uc_px"], gt["vc_px"], gt["thetaI_rad"])])
    assert np.allclose(r[:, 0], gt["XW_mm"], atol=1e-3)
    assert np.allclose(r[:, 1], gt["YW_mm"], atol=1e-3)
    assert np.degrees(_dif_mod_pi(r[:, 2], gt["psi_rad"])).max() < 0.01


def test_grade_so_aceita_3840x2160():
    with pytest.raises(ValueError):
        conferir_homografia.desenhar_grade(np.zeros((1080, 1920, 3), np.uint8), _H())


def test_grade_desenha_origem_no_pixel_certo():
    quadro = np.zeros((ALTURA_ORIGINAL, LARGURA_ORIGINAL, 3), np.uint8)
    saida = conferir_homografia.desenhar_grade(quadro, _H())
    assert saida.any() and not quadro.any()          # desenha numa cópia
    assert (saida[1082, 1953] == 255).all()          # disco branco na origem


def test_posicao_mundo_e_theta_e_pose_imagem_mais_imagem_para_mundo():
    """Atalho dos scripts de medição: mesmo (XW, YW) e θI de pose_imagem() + imagem_para_mundo()."""
    m = np.zeros((1080, 1920), np.uint8)
    cv2.fillPoly(m, [cv2.boxPoints(((1200.0, 400.0), (70.0, 36.0), 25.0)).astype(np.int32)], 255)
    uc, vc, th = pose.pose_imagem(m)
    X, Y = pose.imagem_para_mundo(uc, vc, _H())
    assert pose.posicao_mundo_e_theta(m, _H()) == pytest.approx((X[0], Y[0], th))
