"""Pruebas unitarias para el pipeline de segmentación bancaria (RFM + K-Means + CLV)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import openpyxl
import pytest

from src.clustering import ejecutar_clustering
from src.config import SQL_DIR
from src.generate_data import generar_datos_sinteticos
from src.report import generar_reporte_excel
from src.rfm import calcular_rfm
from app.dashboard import (
    build_segment_summary,
    filter_rfm_data,
    simulate_campaign_roi,
)


@pytest.fixture(scope="module")
def datos_muestra():
    """Genera una muestra sintética rápida y determinista para pruebas."""
    df_cli, df_tx = generar_datos_sinteticos(n_clientes=400, seed=42, guardar_csv=False)
    df_rfm = calcular_rfm(df_cli, df_tx)
    df_clusters, df_eval, resumen = ejecutar_clustering(
        df_rfm, optimal_k=4, k_values=range(2, 6), seed=42, guardar_salidas=False
    )
    return df_cli, df_tx, df_rfm, df_clusters, df_eval, resumen


def test_esquema_datos_sinteticos(datos_muestra):
    """Verifica columnas esperadas, cardinalidad y ausencia de valores nulos."""
    df_cli, df_tx, *_ = datos_muestra
    assert len(df_cli) == 400
    assert len(df_tx) > 2_000
    assert set(df_cli.columns) == {
        "customer_id",
        "city",
        "age",
        "tenure_months",
        "products_count",
        "digital_channel",
    }
    assert set(df_tx.columns) == {
        "tx_id",
        "customer_id",
        "tx_date",
        "amount_cop",
        "category",
        "channel",
    }
    assert df_cli.isna().sum().sum() == 0
    assert df_tx.isna().sum().sum() == 0
    assert (df_tx["amount_cop"] > 0).all()


def test_metricas_rfm_y_clv(datos_muestra):
    """Verifica rangos válidos de Recency, Frequency, Monetary, quintiles 1-5 y CLV."""
    _, _, df_rfm, *_ = datos_muestra
    assert (df_rfm["recency_dias"] >= 1).all()
    assert (df_rfm["frecuencia"] >= 1).all()
    assert (df_rfm["monetario_cop"] > 0).all()
    assert (df_rfm["clv_12m_cop"] > 0).all()

    for col in ("r_score", "f_score", "m_score"):
        assert df_rfm[col].between(1, 5).all()
    assert df_rfm["rfm_score"].between(3, 15).all()


def test_clustering_etiquetas_y_silueta(datos_muestra):
    """Verifica que K-Means genera los 4 segmentos esperados y Silhouette > 0."""
    _, _, _, df_clusters, df_eval, resumen = datos_muestra
    assert df_clusters["cluster_id"].nunique() == 4
    assert set(df_clusters["segmento_kmeans"].unique()) == {
        "Clientes VIP",
        "Activos Digitales",
        "Potenciales",
        "En Riesgo / Inactivos",
    }
    assert resumen["silhouette_final"] > 0.30
    assert len(df_eval) == 4


def test_consulta_sql_rfm_en_sqlite(datos_muestra):
    """Valida que sql/rfm_query.sql se ejecute correctamente en SQLite."""
    df_cli, df_tx, *_ = datos_muestra
    sql_path = SQL_DIR / "rfm_query.sql"
    query = sql_path.read_text(encoding="utf-8")

    with sqlite3.connect(":memory:") as conn:
        df_cli.to_sql("clientes", conn, index=False)
        df_tx.to_sql("transacciones", conn, index=False)
        rows = conn.execute(query).fetchall()

    assert len(rows) == len(df_cli)


def test_generacion_reporte_excel(datos_muestra, tmp_path: Path):
    """Verifica la creación del libro Excel con sus 3 hojas requeridas."""
    _, _, _, df_clusters, _, resumen = datos_muestra
    ruta_excel = tmp_path / "reporte_test.xlsx"
    generar_reporte_excel(df_clusters, resumen, ruta_salida=ruta_excel)

    assert ruta_excel.exists()
    wb = openpyxl.load_workbook(ruta_excel)
    assert wb.sheetnames == [
        "Resumen por Segmento",
        "Detalle de Clientes Top",
        "Estrategias Comerciales",
    ]
    assert wb["Resumen por Segmento"].max_row >= 8
    assert wb["Detalle de Clientes Top"].max_row >= 100


def test_dashboard_filtro_y_resumen_pareto(datos_muestra):
    """Verifica el filtrado por segmento/ciudad y el acumulado Pareto del dashboard."""
    _, _, _, df_clusters, _, _ = datos_muestra
    ciudades = ["Bogotá", "Medellín"]
    segmentos = ["Clientes VIP", "Activos Digitales"]

    filtrado = filter_rfm_data(df_clusters, segmentos=segmentos, ciudades=ciudades)
    assert not filtrado.empty
    assert set(filtrado["segmento_kmeans"].unique()).issubset(set(segmentos))
    assert set(filtrado["city"].unique()).issubset(set(ciudades))

    resumen = build_segment_summary(filtrado)
    assert list(resumen["Segmento"]) == segmentos
    assert resumen["% Clientes"].sum() == pytest.approx(100.0, abs=0.1)
    assert resumen["% Valor Acumulado"].iloc[-1] == pytest.approx(100.0, abs=0.1)


def test_dashboard_simulador_roi_campana(datos_muestra):
    """Verifica los cálculos del simulador de ROI de campaña para un segmento y el total."""
    _, _, _, df_clusters, _, _ = datos_muestra

    sim_vip = simulate_campaign_roi(
        df_clusters,
        target_segment="Clientes VIP",
        cost_per_customer_cop=20_000,
        expected_lift_pct=10.0,
    )
    n_vip = int((df_clusters["segmento_kmeans"] == "Clientes VIP").sum())
    assert sim_vip["clientes_objetivo"] == n_vip
    assert sim_vip["costo_total_cop"] == pytest.approx(n_vip * 20_000.0)
    assert sim_vip["ingreso_incremental_cop"] == pytest.approx(
        sim_vip["clv_base_cop"] * 0.10, abs=0.05
    )
    assert sim_vip["beneficio_neto_cop"] == pytest.approx(
        sim_vip["ingreso_incremental_cop"] - sim_vip["costo_total_cop"], abs=0.05
    )
    assert sim_vip["roi_pct"] > 0

    sim_todos = simulate_campaign_roi(
        df_clusters,
        target_segment="Todos los seleccionados",
        cost_per_customer_cop=10_000,
        expected_lift_pct=5.0,
    )
    assert sim_todos["clientes_objetivo"] == len(df_clusters)
