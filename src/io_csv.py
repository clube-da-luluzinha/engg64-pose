"""Leitura e escrita do CSV de resultados, sempre no formato de convencoes.py."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from convencoes import (
    COLUNAS_CSV,
    COLUNAS_POSE,
    CSV_DECIMAIS,
    CSV_ENCODING,
    CSV_SEPARADOR,
)


def nova_linha(video: str, k: int, fps: float) -> dict:
    """Linha de um quadro ainda sem detecção (inválida por padrão).

    O t_s sai de k / fps. O valor final no CSV usa o fps medido
    (convencoes.fps_medido); o main.py, que só o conhece depois de ler o
    vídeo inteiro, passa fps = NaN (t_s fica NaN) e preenche o t_s no fim.
    """
    linha = {c: np.nan for c in COLUNAS_CSV}
    linha.update(video=video, k=int(k), t_s=k / fps, valido=0)
    return linha


def validar(df: pd.DataFrame) -> None:
    """Falha cedo se o DataFrame não respeitar o contrato."""
    if list(df.columns) != COLUNAS_CSV:
        raise ValueError(f"Colunas erradas: {list(df.columns)}; esperado {COLUNAS_CSV}")
    if not df["valido"].isin([0, 1]).all():
        raise ValueError("'valido' deve ser 0 ou 1")
    invalidos = df["valido"] == 0
    if df.loc[invalidos, COLUNAS_POSE].notna().any().any():
        raise ValueError("Quadros inválidos devem ter as colunas de pose vazias (NaN)")
    validos = ~invalidos
    if df.loc[validos, COLUNAS_POSE].isna().any().any():
        raise ValueError("Quadros válidos precisam de todas as colunas de pose")
    th = df.loc[validos, "thetaI_rad"]
    if ((th <= -np.pi / 2 - 1e-9) | (th > np.pi / 2 + 1e-9)).any():
        raise ValueError("thetaI_rad fora de (−π/2, π/2]")
    psi = df.loc[validos, "psi_rad"]
    if ((psi <= -np.pi - 1e-9) | (psi > np.pi + 1e-9)).any():
        raise ValueError("psi_rad fora de (−π, π]")


def salvar(linhas: list[dict] | pd.DataFrame, caminho: str) -> pd.DataFrame:
    """Grava o CSV de pose no formato do contrato (colunas, 6 casas, UTF-8).

    Entrada: lista de linhas (dicts de nova_linha()) ou DataFrame; caminho do
    arquivo (a pasta é criada se faltar). Saída: o DataFrame gravado, com as
    colunas na ordem de COLUNAS_CSV. Valida antes de gravar (validar()), então
    um CSV fora do contrato nunca chega ao disco.
    """
    df = linhas if isinstance(linhas, pd.DataFrame) else pd.DataFrame(linhas)
    df = df[COLUNAS_CSV].astype({"k": int, "valido": int})
    validar(df)
    os.makedirs(os.path.dirname(caminho) or ".", exist_ok=True)
    df.to_csv(caminho, sep=CSV_SEPARADOR, index=False,
              float_format=CSV_DECIMAIS, encoding=CSV_ENCODING)
    return df


def carregar(caminho: str) -> pd.DataFrame:
    """Lê um CSV de pose e confere o contrato (validar()); ValueError se não bater."""
    df = pd.read_csv(caminho, sep=CSV_SEPARADOR, encoding=CSV_ENCODING)
    validar(df)
    return df


def caminho_mat(caminho_csv_pose: str) -> str:
    """O .mat fica ao lado do CSV de pose, com o mesmo nome: video1_pose.csv -> video1_pose.mat."""
    return os.path.splitext(caminho_csv_pose)[0] + ".mat"


def salvar_mat(df: pd.DataFrame, caminho: str, **extras) -> None:
    """Grava o CSV de pose também em .mat (MATLAB), para a entrega.

    Cada coluna numérica do contrato vira um vetor coluna N×1 com o mesmo nome
    (k, t_s, valido, uc_px, vc_px, thetaI_rad, XW_mm, YW_mm, psi_rad), com NaN
    nos quadros inválidos, como no CSV; `video` vira um texto só. `extras`
    entram como estão (ex.: H = H_L, fps = fps medido). Mesmas unidades do CSV:
    px em 3840×2160, mm e rad.
    No MATLAB: r = load('video1_pose.mat'); plot(r.YW_mm, r.XW_mm).
    """
    from scipy.io import savemat   # só aqui: o resto do módulo não precisa do scipy
    validar(df)
    dados = {c: df[c].to_numpy(dtype=float) for c in COLUNAS_CSV if c != "video"}
    dados["video"] = str(df["video"].iloc[0]) if len(df) else ""
    dados.update(extras)
    os.makedirs(os.path.dirname(caminho) or ".", exist_ok=True)
    savemat(caminho, dados, oned_as="column", do_compression=True)
