"""Cálculo de métricas RFM (Recency, Frequency, Monetary), puntajes quintiles y CLV."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FECHA_CORTE, MARGEN_BANCARIO


def _asignar_quintiles(serie: pd.Series, ascendente: bool = True) -> pd.Series:
    """Asigna puntajes de 1 a 5 usando quintiles sobre el rango (equivalente a NTILE(5)).

    Si `ascendente=True`, valores mayores reciben puntajes mayores (F y M).
    Si `ascendente=False`, valores menores reciben puntajes mayores (R).
    """
    orden = serie.rank(method="first", ascending=ascendente)
    return pd.qcut(orden, q=5, labels=[1, 2, 3, 4, 5]).astype(int)


def _clasificar_segmento_rfm(row: pd.Series) -> str:
    """Reglas de negocio estándar para asignar un segmento RFM interpretable."""
    r, f, m = int(row["r_score"]), int(row["f_score"]), int(row["m_score"])
    if r >= 4 and f >= 4 and m >= 4:
        return "Campeones"
    if r >= 3 and f >= 4:
        return "Leales"
    if r >= 4 and 2 <= f <= 3:
        return "Potenciales"
    if r <= 2 and (f >= 3 or m >= 3):
        return "En Riesgo"
    if r <= 2 and f <= 2:
        return "Hibernando"
    return "Regulares"


def calcular_rfm(
    df_clientes: pd.DataFrame,
    df_transacciones: pd.DataFrame,
    fecha_corte: str = FECHA_CORTE,
    margen_bancario: float = MARGEN_BANCARIO,
) -> pd.DataFrame:
    """Calcula la tabla RFM por cliente, puntajes 1–5, segmento de negocio y CLV a 12 meses.

    Fórmula simplificada de CLV a 12 meses:
        CLV_12m = Monetario_Anual * Margen_Bancario * Prob_Retencion
    donde:
        Prob_Retencion = clip(exp(-Recency_Dias / 180), 0.15, 0.95)
    """
    tx = df_transacciones.copy()
    tx["tx_date"] = pd.to_datetime(tx["tx_date"])
    corte = pd.Timestamp(fecha_corte)

    rfm = (
        tx.groupby("customer_id", as_index=False)
        .agg(
            ultima_tx=("tx_date", "max"),
            frecuencia=("tx_id", "count"),
            monetario_cop=("amount_cop", "sum"),
            ticket_promedio_cop=("amount_cop", "mean"),
        )
    )

    rfm["recency_dias"] = (corte - rfm["ultima_tx"]).dt.days.astype(int)
    rfm["monetario_cop"] = rfm["monetario_cop"].round(2)
    rfm["ticket_promedio_cop"] = rfm["ticket_promedio_cop"].round(2)
    rfm = rfm.drop(columns=["ultima_tx"])

    # Unir con atributos del cliente
    df_rfm = df_clientes.merge(rfm, on="customer_id", how="inner")

    # Puntajes quintiles 1–5
    df_rfm["r_score"] = _asignar_quintiles(df_rfm["recency_dias"], ascendente=False)
    df_rfm["f_score"] = _asignar_quintiles(df_rfm["frecuencia"], ascendente=True)
    df_rfm["m_score"] = _asignar_quintiles(df_rfm["monetario_cop"], ascendente=True)
    df_rfm["rfm_score"] = df_rfm["r_score"] + df_rfm["f_score"] + df_rfm["m_score"]
    df_rfm["rfm_codigo"] = (
        df_rfm["r_score"].astype(str)
        + df_rfm["f_score"].astype(str)
        + df_rfm["m_score"].astype(str)
    )

    # Segmento basado en reglas RFM
    df_rfm["segmento_rfm"] = df_rfm.apply(_clasificar_segmento_rfm, axis=1)

    # CLV simplificado a 12 meses (en COP)
    prob_retencion = np.clip(np.exp(-df_rfm["recency_dias"] / 180.0), 0.15, 0.95)
    df_rfm["prob_retencion"] = np.round(prob_retencion, 4)
    df_rfm["clv_12m_cop"] = np.round(
        df_rfm["monetario_cop"] * margen_bancario * df_rfm["prob_retencion"], 2
    )

    return df_rfm
