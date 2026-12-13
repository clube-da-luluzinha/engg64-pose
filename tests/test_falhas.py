"""Testes da análise de falhas (src/analisar_falhas.py) e do resumo dos motivos no main.py."""

from collections import Counter

import cv2
import numpy as np
import pytest

import analisar_falhas as af
import main
import pose
import segmentacao

H_20MM = np.array([[0, -0.9102, 1952.5904], [-0.9236, 0, 1081.7977], [0, 0, 1]])


@pytest.fixture
def quadro():
    """Quadro reduzido (1920 × 1080) cinza com um marcador vermelho de 80 × 40 px, girado 30°."""
    q = np.full((1080, 1920, 3), 120, np.uint8)
    caixa = cv2.boxPoints(((900, 500), (80, 40), 30)).astype(np.int32)
    cv2.fillPoly(q, [caixa], (40, 40, 200))
    return q


@pytest.fixture
def mascara_e_marcador(quadro):
    mascara = segmentacao.segmentar(quadro)
    marcador, _ = af._selecionar(mascara)
    assert marcador is not None
    return mascara, marcador


@pytest.mark.parametrize("modo", ["ponta", "lado", "faixa"])
@pytest.mark.parametrize("fracao", [0.1, 0.3, 0.5])
def test_ocluir_apaga_a_fracao_pedida(mascara_e_marcador, modo, fracao):
    mascara, marcador = mascara_e_marcador
    n = np.count_nonzero(marcador)
    resto = np.count_nonzero(af.ocluir(mascara, marcador, modo, fracao) & marcador)
    assert resto / n == pytest.approx(1 - fracao, abs=0.03)


def test_faixa_parte_o_marcador_em_dois(mascara_e_marcador):
    mascara, marcador = mascara_e_marcador
    n, _ = cv2.connectedComponents(af.ocluir(mascara, marcador, "faixa", 0.2))
    assert n - 1 == 2


def test_ocluir_nao_mexe_longe_do_marcador(mascara_e_marcador):
    mascara, marcador = mascara_e_marcador
    mascara = mascara.copy()
    mascara[50:60, 50:60] = 255          # outra coisa vermelha, longe
    saida = af.ocluir(mascara, marcador, "ponta", 0.5)
    assert np.all(saida[50:60, 50:60] == 255)


def test_ocluir_modo_invalido(mascara_e_marcador):
    with pytest.raises(ValueError):
        af.ocluir(*mascara_e_marcador, "diagonal", 0.2)


def test_borda_rejeita_quando_encosta(mascara_e_marcador):
    mascara, marcador = mascara_e_marcador
    encostado, _ = af.levar_a_borda(mascara, marcador, 0.0)
    sel, estado = af._selecionar(encostado)
    assert sel is None and estado["motivo"] == "borda"


def test_borda_aceita_antes_de_encostar_e_desconta_o_deslocamento(mascara_e_marcador):
    mascara, marcador = mascara_e_marcador
    perto, dx = af.levar_a_borda(mascara, marcador, -0.05)
    sel, _ = af._selecionar(perto)
    assert sel is not None and dx < 0
    erro_c, erro_t = af._erros(sel, pose.posicao_mundo_e_theta(marcador, H_20MM), H_20MM, desloc_px=(dx, 0.0))
    assert erro_c < 0.5 and erro_t < 0.1


def test_refletir_clareia_reduz_a_diferenca(quadro, mascara_e_marcador):
    _, marcador = mascara_e_marcador
    d0 = af.segmentacao.segmentar(quadro, "diferenca")
    claro = af.refletir(quadro, marcador, "clareia", 0.5)
    b, g, r = (claro[marcador > 0][:, i].astype(int) for i in range(3))
    assert np.median(r - np.maximum(g, b)) == pytest.approx(0.5 * 160, abs=2)
    assert np.count_nonzero(d0) > np.count_nonzero(segmentacao.segmentar(claro))


def test_refletir_soma_satura_o_vermelho(quadro, mascara_e_marcador):
    _, marcador = mascara_e_marcador
    claro = af.refletir(quadro, marcador, "soma", 120)
    b, g, r = (claro[marcador > 0][:, i].astype(int) for i in range(3))
    assert np.all(r == 255) and np.median(g) == 160


def test_mancha_so_no_disco(quadro, mascara_e_marcador):
    _, marcador = mascara_e_marcador
    claro = af.refletir(quadro, marcador, "mancha", 0.25)
    mudou = np.any(claro != quadro, axis=2)
    assert 0.15 < np.count_nonzero(mudou & (marcador > 0)) / np.count_nonzero(marcador) < 0.35


def test_avaliar_quadro_tem_todos_os_casos(quadro):
    linhas = af.avaliar_quadro("sintetico", 0, quadro, H_20MM)
    esperado = (len(af.MODOS_OCLUSAO) * len(af.FRACOES_OCLUSAO) + len(af.FRACOES_BORDA)
                + sum(len(n) for n in af.NIVEIS_REFLEXO.values()))
    assert len(linhas) == esperado
    borda = {l["nivel"]: l for l in linhas if l["falha"] == "borda"}
    assert borda[-0.1]["valido"] == 1 and borda[0.0]["motivo"] == "borda"
    # um quadro aceito tem erro; um rejeitado não
    for l in linhas:
        assert np.isfinite(l["erro_c_mm"]) == bool(l["valido"])


def test_recorte_exemplo_tem_proporcao_3_2_e_contem_o_marcador(mascara_e_marcador):
    mascara, marcador = mascara_e_marcador
    fv, fu = af.recorte_exemplo(mascara, marcador, com_cruz=True)
    h, w = fv.stop - fv.start, fu.stop - fu.start
    assert w / h == pytest.approx(1.5, abs=0.01)
    vs, us = np.nonzero(marcador)
    assert fu.start <= us.min() and us.max() < fu.stop and fv.start <= vs.min() and vs.max() < fv.stop


def test_resumo_motivos():
    assert main.resumo_motivos(Counter()) == "nenhum"
    assert main.resumo_motivos(Counter({"borda": 1, "area": 3})) == "area: 3, borda: 1"


def test_preenchido_aceita_marcador_com_buraco_no_meio(quadro, mascara_e_marcador):
    # mancha de reflexo de 25% no centro: com a forma medida antes do
    # preenchimento a solidez rejeita; medida depois, o marcador passa inteiro
    _, marcador = mascara_e_marcador
    m = segmentacao.segmentar(af.refletir(quadro, marcador, "mancha", 0.25))
    sel_atual, est = af.selecionar_variante(m, preenchido=False)
    sel_cheio, _ = af.selecionar_variante(m, preenchido=True)
    assert sel_atual is None and est["motivo"] == "solidez"
    assert sel_cheio is not None
    assert np.count_nonzero(sel_cheio ^ marcador) <= 0.02 * np.count_nonzero(marcador)


def test_preenchido_nao_muda_componente_sem_buraco(mascara_e_marcador):
    mascara, _ = mascara_e_marcador
    _, rotulos, lista = segmentacao.limpar_e_listar(mascara)
    c = lista[0]
    d = af._preencher(rotulos, c)
    assert (d.area_px, d.solidez, d.retangularidade, d.rho) == (c.area_px, c.solidez, c.retangularidade, c.rho)


def test_avaliar_ajustes_quadro_tem_todos_os_casos(quadro):
    linhas = af.avaliar_ajustes_quadro("sintetico", 0, quadro, H_20MM)
    esperado = len(af.AJUSTES) * (1 + len(af.REFLEXOS_AJUSTE)) + 2 * len(af.LIMIARES_CRUZ)
    assert len(linhas) == esperado
    quadro_atual = [l for l in linhas if l["ajuste"] == "atual" and l["caso"] == "quadro"][0]
    assert quadro_atual["valido"] == 1 and quadro_atual["erro_c_mm"] == pytest.approx(0, abs=1e-9)
