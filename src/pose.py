"""Etapas 4–5 — pose na imagem, homografia e continuidade angular.

Responsável: Clara.

Entrada: máscara do marcador no quadro reduzido (saída de segmentacao.py).
Saída: valores das colunas uc_px, vc_px, thetaI_rad, XW_mm, YW_mm, psi_rad.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from convencoes import ESCALA, para_original, wrap_pi

# Abaixo deste alongamento ρ = a/b a região é quase circular e θI não é
# confiável (μ20 ≈ μ02 e μ11 ≈ 0: o eixo principal fica indefinido).
# ρ medido pela Amanda em 1 de cada 3 quadros, com ESCALA = 0,5:
#     marcador, video1 (225 quadros)          1,81 – 2,02
#     marcador, video2 (120 quadros)          1,90 – 1,99
#     cruz do piso inteira                    1,07 – 1,10
#     cruz pela metade, sob o robô (video2)   ≈ 1,38
# O limiar 1,2 serve só para dizer se o θI é confiável. NÃO o use para
# separar o marcador da cruz na seleção (etapa 3): a cruz pela metade passa
# de 1,2. Para isso a seleção usa segmentacao.RHO_MIN_MARCADOR = 1,6.
# Não descarta nada e a pose_imagem() NÃO avisa: o limiar só é usado em
# ElipseEquivalente.orientacao_confiavel, que o overlay e o testar_momentos
# mostram. Quem chama só a pose_imagem() e quer checar o θI deve chamar
# elipse_equivalente() e olhar orientacao_confiavel. Quem decide rejeitar o
# quadro é a etapa 3 / main.py.
RHO_MIN_ORIENTACAO = 1.2


@dataclass(frozen=True)
class ElipseEquivalente:
    """Momentos da máscara e a elipse equivalente (Corke, Seção 12.1.3.3).

    Tudo nas coordenadas da MÁSCARA (quadro reduzido), em px.
    θ em rad, a partir de +u no sentido de +v, em (−π/2, π/2].
    """

    m00: float      # área (px²)
    u: float        # centroide u = m10/m00
    v: float        # centroide v = m01/m00
    mu20: float
    mu02: float
    mu11: float
    a: float        # semi-eixo maior = √(4λ1/m00)
    b: float        # semi-eixo menor = √(4λ2/m00)
    theta: float    # ½·atan2(2μ11, μ20 − μ02)

    @property
    def rho(self) -> float:
        """Alongamento ρ = √(λ1/λ2) = a/b.

        inf para uma linha de 1 px de largura (b = 0, a > 0); nan para um
        único pixel (a = b = 0), que não tem orientação. Com nan,
        orientacao_confiavel dá False.
        """
        if self.a == 0:
            return float("nan")
        return self.a / self.b if self.b > 0 else float("inf")

    @property
    def orientacao_confiavel(self) -> bool:
        return self.rho >= RHO_MIN_ORIENTACAO


def elipse_equivalente(mascara: np.ndarray) -> ElipseEquivalente:
    """Etapa 4: momentos até 2ª ordem e elipse equivalente de uma máscara.

    Entrada: máscara 2D (qualquer pixel ≠ 0 conta como 1; uint8, bool…).
    Saída: ElipseEquivalente nas coordenadas da própria máscara.
    """
    mascara = np.asarray(mascara)
    if mascara.ndim != 2:
        raise ValueError(f"Máscara deve ser 2D, veio {mascara.shape}")
    m = cv2.moments((mascara != 0).astype(np.uint8), binaryImage=True)
    m00 = m["m00"]
    if m00 == 0:
        raise ValueError("Máscara vazia")
    mu20, mu02, mu11 = m["mu20"], m["mu02"], m["mu11"]

    # Autovalores de J = [[μ20, μ11], [μ11, μ02]] em forma fechada (λ1 ≥ λ2)
    media = (mu20 + mu02) / 2
    raio = np.hypot((mu20 - mu02) / 2, mu11)
    lam1, lam2 = media + raio, max(media - raio, 0.0)

    theta = 0.5 * np.arctan2(2 * mu11, mu20 - mu02)
    if theta <= -np.pi / 2:  # garante (−π/2, π/2]
        theta += np.pi

    return ElipseEquivalente(
        m00=float(m00), u=m["m10"] / m00, v=m["m01"] / m00,
        mu20=float(mu20), mu02=float(mu02), mu11=float(mu11),
        a=float(np.sqrt(4 * lam1 / m00)), b=float(np.sqrt(4 * lam2 / m00)),
        theta=float(theta),
    )


def pose_imagem(mascara: np.ndarray, escala: float = ESCALA) -> tuple[float, float, float]:
    """Etapa 4: centroide e orientação da elipse equivalente.

    Entrada: máscara do marcador no quadro reduzido por `escala`.
    Retorna (uc, vc, thetaI): uc, vc em px na resolução ORIGINAL 3840×2160;
    thetaI em rad, (−π/2, π/2] (θI não muda com escala uniforme).
    Não checa o alongamento: com ρ < RHO_MIN_ORIENTACAO o thetaI sai mesmo
    assim, sem aviso. Para saber se ele é confiável, use
    elipse_equivalente(mascara).orientacao_confiavel.
    """
    e = elipse_equivalente(mascara)
    uc, vc = para_original(e.u, e.v, escala)
    return float(uc), float(vc), e.theta


def posicao_mundo_e_theta(mascara: np.ndarray, H: np.ndarray,
                          escala: float = ESCALA) -> tuple[float, float, float]:
    """(XW, YW) do centroide em mm, pela H_L, e θI em rad, de uma máscara do quadro reduzido.

    É a pose_imagem() seguida da imagem_para_mundo(), sem o ψ. Serve aos
    scripts de medição (avaliar_morfologia.py, analisar_falhas.py), que
    comparam a pose de duas máscaras; o pipeline usa pose_imagem() e
    pose_mundo().
    """
    uc, vc, theta = pose_imagem(mascara, escala)
    X, Y = imagem_para_mundo(uc, vc, H)
    return float(X[0]), float(Y[0]), theta


# Distância ℓ (px da imagem original) do 2º ponto ao centroide, na direção θI
# (Eq. 5). O enunciado só exige ℓ > 0. Como a H_L é afim (última linha
# [0 0 1]), ela leva o vetor ℓ·(cos θI, sin θI) para um vetor de mesma direção
# no mundo para qualquer ℓ, então ψ não depende de ℓ (testado com 1, 50 e
# 1000 px: diferença < 1e-12 rad). 50 px deixa o 2º ponto dentro do marcador
# (134–148 px de comprimento em 3840×2160 no ground truth), o que só faria
# diferença com uma H projetiva.
L_PX = 50.0


def imagem_para_mundo(u, v, H: np.ndarray):
    """Ponto(s) da imagem original -> plano do chão, pela H_L⁻¹ (Eqs. 4 e 5).

    Entrada: u, v em px na resolução ORIGINAL 3840×2160 (escalares ou arrays
    do mesmo tamanho); H = H_L (mundo -> imagem, Eq. 2).
    Saída: (XW, YW) em mm, arrays.
    """
    Hinv = np.linalg.inv(H)
    p = np.vstack([np.atleast_1d(u), np.atleast_1d(v), np.ones(np.size(u))])  # p̃ = [u v 1]ᵀ
    P = Hinv @ p                                                              # P̃W = H_L⁻¹ p̃
    return P[0] / P[2], P[1] / P[2]                                           # normalização


def mundo_para_imagem(XW, YW, H: np.ndarray):
    """Ponto(s) do piso -> imagem original, pela H_L (Eq. 2). Inversa de imagem_para_mundo().

    Entrada: XW, YW em mm (escalares ou arrays do mesmo tamanho); H = H_L.
    Saída: (u, v) em px na resolução ORIGINAL 3840×2160, arrays.
    """
    P = np.vstack([np.atleast_1d(XW), np.atleast_1d(YW), np.ones(np.size(XW))])  # [XW YW 1]ᵀ
    p = H @ P                                                                    # s[u v 1]ᵀ = H_L [XW YW 1]ᵀ
    return p[0] / p[2], p[1] / p[2]                                              # divide por s


def pose_mundo(uc: float, vc: float, thetaI: float, H: np.ndarray, l_px: float = L_PX):
    """Etapa 5: (XW, YW) do centroide e ψ por dois pontos (Eqs. 4–6).

    Entrada: uc, vc em px na resolução ORIGINAL; thetaI em rad; H = H_L;
    l_px = ℓ > 0, distância do 2º ponto ao centroide, em px.
    Saída: (XW, YW) em mm e ψ em rad, (−π, π]. O ψ ainda tem a ambiguidade de
    180° (o retângulo define um eixo, não uma direção): ver
    resolver_ambiguidade().
    Hipótese do plano: (XW, YW) é a posição do MARCADOR levado ao plano do piso
    (Z = 0) pela H_L, não a do robô no piso. O marcador está a z ≥ 390 mm do
    piso, então as posições saem ampliadas por h/(h − z) ≥ ~1,19 em torno do
    ponto sob a câmera; o ψ não muda. Decisão da equipe (#11), ver "Precisão e
    limitações" em docs/ground_truth.md.
    """
    if not l_px > 0:
        raise ValueError(f"ℓ deve ser > 0 (Eq. 5), veio {l_px}")
    # p̃1 = centroide, p̃2 = centroide + ℓ·(cos θI, sin θI)  (Eq. 5)
    u2 = uc + l_px * np.cos(thetaI)
    v2 = vc + l_px * np.sin(thetaI)
    X, Y = imagem_para_mundo([uc, u2], [vc, v2], H)
    psi = np.arctan2(Y[1] - Y[0], X[1] - X[0])  # Eq. 6
    return float(X[0]), float(Y[0]), float(wrap_pi(psi))  # (XW, YW) = ponto 1 (Eq. 4)


# Frente pelo movimento (orientar_pelo_movimento). Medido nos dois vídeos, em
# todos os quadros: o robô anda sempre (330–365 mm por segundo) e nunca de ré
# (a direção do deslocamento fica a menos de 60° do eixo em 97–100% do tempo e
# nunca a mais de 120°). Então o sentido do deslocamento diz qual é a frente.
DK_MOVIMENTO = 15            # quadros entre as posições comparadas (~0,5 s, ~170 mm)
DESLOC_MIN_MOVIMENTO_MM = 100.0  # abaixo disso a direção do deslocamento não conta
LACUNA_MAX_QUADROS = 15      # mais quadros inválidos que isso separa trechos


def orientar_pelo_movimento(k, XW, YW, psi, dk: int = DK_MOVIMENTO,
                            desloc_min_mm: float = DESLOC_MIN_MOVIMENTO_MM,
                            lacuna_max: int = LACUNA_MAX_QUADROS):
    """Escolhe a frente do robô pelo sentido em que ele anda.

    É a "identificação inicial da frente" da etapa 5 do enunciado; a
    "continuidade temporal" continua com a resolver_ambiguidade(), que deixa o
    ψ coerente de um quadro para o outro. Sem `psi_inicial`, porém, a frente
    pode sair invertida no trecho inteiro. Aqui, em cada trecho de quadros
    válidos (separados por lacunas de mais de `lacuna_max` quadros, depois das
    quais a continuidade não vale mais), compara o ψ com a direção do
    deslocamento entre k e k + dk. A decisão é uma votação ponderada pelo
    ângulo: soma os cossenos de (direção do deslocamento − ψ) e, se a soma der
    negativa, soma π ao trecho todo. Pares com ψ quase perpendicular ao
    deslocamento pesam pouco; os alinhados ou opostos pesam mais.

    Nos dois vídeos do projeto o ψ do primeiro quadro já sai com a frente
    certa, então nenhum trecho é invertido (concordância de 100%): a
    inversão é exercitada só nos testes sintéticos (tests/test_frente.py).

    Entrada: arrays do mesmo tamanho; quadros inválidos com NaN em XW/YW/psi.
    Saída: (psi corrigido, lista com um dict por trecho: k_inicio, k_fim,
    invertido (True/False, ou None se o robô não andou o bastante para decidir)
    e concordancia = fração dos pares que concordam com a frente escolhida).
    """
    k = np.asarray(k, dtype=int)
    X, Y, P = (np.asarray(a, dtype=float) for a in (XW, YW, psi))
    saida = P.copy()
    validos = np.flatnonzero(np.isfinite(X) & np.isfinite(Y) & np.isfinite(P))
    trechos = []
    if len(validos) == 0:
        return saida, trechos
    cortes = np.flatnonzero(np.diff(k[validos]) > lacuna_max + 1) + 1
    for idx in np.split(validos, cortes):
        pos = {int(k[i]): i for i in idx}
        votos = []
        for i in idx:
            j = pos.get(int(k[i]) + dk)
            if j is None:
                continue
            dX, dY = X[j] - X[i], Y[j] - Y[i]
            if np.hypot(dX, dY) < desloc_min_mm:
                continue
            votos.append(np.cos(np.arctan2(dY, dX) - P[i]))
        info = {"k_inicio": int(k[idx[0]]), "k_fim": int(k[idx[-1]]), "invertido": None, "concordancia": None}
        if votos:
            votos = np.array(votos)
            invertido = bool(votos.sum() < 0)
            if invertido:
                saida[idx] = wrap_pi(P[idx] + np.pi)
            info.update(invertido=invertido,
                        concordancia=float(np.mean(votos < 0) if invertido else np.mean(votos > 0)))
        trechos.append(info)
    return saida, trechos


def dividir_trechos(k, valido, lacuna_max: int = LACUNA_MAX_QUADROS) -> list[np.ndarray]:
    """Índices dos quadros válidos, agrupados em trechos.

    Mesma regra da orientar_pelo_movimento(): mais de `lacuna_max` quadros
    inválidos seguidos separam dois trechos. Dentro de um trecho a continuidade
    temporal vale; entre trechos, não (o robô pode ter girado na lacuna).
    Entrada: k e valido (bool ou 0/1) do mesmo tamanho, em ordem de k.
    Saída: lista de arrays de índices (posições em k), um por trecho.
    """
    k = np.asarray(k, dtype=int)
    validos = np.flatnonzero(np.asarray(valido, dtype=bool))
    if len(validos) == 0:
        return []
    cortes = np.flatnonzero(np.diff(k[validos]) > lacuna_max + 1) + 1
    return np.split(validos, cortes)


def resolver_ambiguidade(psi: float, psi_anterior: float | None, psi_inicial: float | None = None) -> float:
    """Escolhe entre ψ e ψ + π o mais próximo da referência.

    Referência = ψ do último quadro válido; no 1º quadro válido, `psi_inicial`
    (frente do robô definida à mão). Depois de uma lacuna longa (mais de
    LACUNA_MAX_QUADROS inválidos), o ψ de antes da lacuna é só um palpite: o
    main.py refaz a frente desse trecho pelo movimento (orientar_pelo_movimento)
    e só fica com o palpite se o robô não andou o bastante para decidir.
    """
    ref = psi_anterior if psi_anterior is not None else psi_inicial
    if ref is None:
        return float(wrap_pi(psi))
    candidatos = np.array([psi, psi + np.pi])
    dist = np.abs(wrap_pi(candidatos - ref))
    return float(wrap_pi(candidatos[np.argmin(dist)]))


def frente_por_trecho(k, XW, YW, psi, psi_inicial_dado: bool = False):
    """Frente de cada trecho (etapa 5: "identificação inicial da frente").

    Recebe o ψ que a continuidade (resolver_ambiguidade(), no laço do main.py)
    já deixou coerente quadro a quadro e decide a frente de cada trecho
    (dividir_trechos()): pela votação da orientar_pelo_movimento(); no 1º
    trecho, pelo --psi-inicial se ele foi dado (`psi_inicial_dado`); e, num
    trecho com o robô quase parado (invertido = None), pela continuidade
    através da lacuna, já com a correção do trecho anterior (se a votação
    virou o anterior, este vira junto, porque o laço calculou a continuidade
    contra o ψ antes da virada). No 1º trecho parado sem --psi-inicial, fica o
    ψ como veio.

    Entrada: arrays do mesmo tamanho, NaN nos inválidos (como na
    orientar_pelo_movimento()). Saída: (psi corrigido, trechos), em que cada
    trecho é o dict da orientar_pelo_movimento() mais "fonte" =
    "psi_inicial", "movimento" ou "continuidade".
    """
    P = np.asarray(psi, dtype=float)
    k = np.asarray(k, dtype=int)
    saida = P.copy()
    _, trechos = orientar_pelo_movimento(k, XW, YW, P)
    virou_anterior = False
    for i, t in enumerate(trechos):
        if i == 0 and psi_inicial_dado:
            t["fonte"], virou = "psi_inicial", False
        elif t["invertido"] is not None:
            t["fonte"], virou = "movimento", t["invertido"]
        else:
            t["fonte"], virou = "continuidade", (virou_anterior if i > 0 else False)
        if virou:
            no_trecho = (k >= t["k_inicio"]) & (k <= t["k_fim"]) & np.isfinite(P)
            saida[no_trecho] = wrap_pi(P[no_trecho] + np.pi)
        virou_anterior = virou
    return saida, trechos
