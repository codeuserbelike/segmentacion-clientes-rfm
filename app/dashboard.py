"""Dashboard interactivo de Segmentación RFM + K-Means y Simulador de Campañas.

Ejecución local:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Asegurar que la raíz del repositorio esté en sys.path al ejecutar con `streamlit run`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import streamlit as st

from src.clustering import ejecutar_clustering
from src.config import (
    ESTRATEGIAS_SEGMENTO,
    OPTIMAL_K,
    PALETA_SEGMENTOS,
    SEED,
)
from src.generate_data import generar_datos_sinteticos
from src.rfm import calcular_rfm

ORDEN_SEGMENTOS = [
    "Clientes VIP",
    "Activos Digitales",
    "Potenciales",
    "En Riesgo / Inactivos",
]


def format_cop_short(value: float) -> str:
    """Formatea montos en COP de forma compacta para tarjetas KPI y gráficos."""
    signo = "-" if value < 0 else ""
    abs_val = abs(value)
    if abs_val >= 1e9:
        return f"{signo}${abs_val / 1e9:,.2f}B"
    if abs_val >= 1e6:
        return f"{signo}${abs_val / 1e6:,.1f}M"
    if abs_val >= 1e3:
        return f"{signo}${abs_val / 1e3:,.0f}k"
    return f"{signo}${abs_val:,.0f}"


def filter_rfm_data(
    df: pd.DataFrame,
    segmentos: list[str] | None = None,
    ciudades: list[str] | None = None,
) -> pd.DataFrame:
    """Filtra el DataFrame RFM por segmento K-Means y ciudad."""
    mask = pd.Series(True, index=df.index)
    if segmentos is not None:
        mask &= df["segmento_kmeans"].isin(segmentos)
    if ciudades is not None:
        mask &= df["city"].isin(ciudades)
    return df.loc[mask].copy()


def build_segment_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Construye la tabla resumen por segmento con porcentajes y acumulado Pareto."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                "Segmento",
                "Clientes",
                "% Clientes",
                "Recency Prom. (días)",
                "Frecuencia Prom.",
                "Monetario Total (COP)",
                "% Valor Total",
                "% Valor Acumulado",
                "CLV 12m Prom. (COP)",
                "CLV 12m Total (COP)",
                "% CLV Total",
            ]
        )

    total_clientes = len(df)
    total_monetario = float(df["monetario_cop"].sum())
    total_clv = float(df["clv_12m_cop"].sum())

    segmentos_presentes = [
        s for s in ORDEN_SEGMENTOS if s in df["segmento_kmeans"].unique()
    ]
    filas: list[dict[str, Any]] = []
    for seg in segmentos_presentes:
        sub = df[df["segmento_kmeans"] == seg]
        n_seg = int(len(sub))
        mon_seg = float(sub["monetario_cop"].sum())
        clv_seg = float(sub["clv_12m_cop"].sum())
        filas.append(
            {
                "Segmento": seg,
                "Clientes": n_seg,
                "% Clientes": round(n_seg / total_clientes * 100.0, 2),
                "Recency Prom. (días)": round(float(sub["recency_dias"].mean()), 1),
                "Frecuencia Prom.": round(float(sub["frecuencia"].mean()), 1),
                "Monetario Total (COP)": round(mon_seg, 0),
                "% Valor Total": round(
                    (mon_seg / total_monetario * 100.0) if total_monetario > 0 else 0.0,
                    2,
                ),
                "CLV 12m Prom. (COP)": round(float(sub["clv_12m_cop"].mean()), 0),
                "CLV 12m Total (COP)": round(clv_seg, 0),
                "% CLV Total": round(
                    (clv_seg / total_clv * 100.0) if total_clv > 0 else 0.0,
                    2,
                ),
            }
        )

    resumen = pd.DataFrame(filas)
    resumen["% Valor Acumulado"] = resumen["% Valor Total"].cumsum().round(2)
    cols = [
        "Segmento",
        "Clientes",
        "% Clientes",
        "Recency Prom. (días)",
        "Frecuencia Prom.",
        "Monetario Total (COP)",
        "% Valor Total",
        "% Valor Acumulado",
        "CLV 12m Prom. (COP)",
        "CLV 12m Total (COP)",
        "% CLV Total",
    ]
    return resumen[cols]


def simulate_campaign_roi(
    df: pd.DataFrame,
    target_segment: str,
    cost_per_customer_cop: float,
    expected_lift_pct: float,
) -> dict[str, Any]:
    """Simula el ROI estimado de una campaña dirigida sobre el CLV a 12 meses.

    Supuestos del simulador:
      - `clientes_objetivo`: clientes del segmento objetivo en la selección actual.
      - `costo_total_cop = clientes_objetivo * cost_per_customer_cop`.
      - `ingreso_incremental_cop = sum(clv_12m_cop) * (expected_lift_pct / 100)`.
      - `beneficio_neto_cop = ingreso_incremental_cop - costo_total_cop`.
      - `roi_pct = (beneficio_neto_cop / costo_total_cop) * 100` si `costo_total_cop > 0`.
    """
    if target_segment == "Todos los seleccionados":
        sub = df
    else:
        sub = df[df["segmento_kmeans"] == target_segment]

    n_contactados = int(len(sub))
    costo_total = float(n_contactados * cost_per_customer_cop)
    clv_base = float(sub["clv_12m_cop"].sum()) if n_contactados > 0 else 0.0
    clv_promedio = float(sub["clv_12m_cop"].mean()) if n_contactados > 0 else 0.0
    ingreso_incremental = clv_base * (float(expected_lift_pct) / 100.0)
    beneficio_neto = ingreso_incremental - costo_total
    roi_pct = (beneficio_neto / costo_total * 100.0) if costo_total > 0 else 0.0

    return {
        "segmento_objetivo": target_segment,
        "clientes_objetivo": n_contactados,
        "costo_por_cliente_cop": float(cost_per_customer_cop),
        "lift_esperado_pct": float(expected_lift_pct),
        "clv_base_cop": round(clv_base, 2),
        "clv_promedio_cop": round(clv_promedio, 2),
        "costo_total_cop": round(costo_total, 2),
        "ingreso_incremental_cop": round(ingreso_incremental, 2),
        "beneficio_neto_cop": round(beneficio_neto, 2),
        "roi_pct": round(roi_pct, 2),
    }


@st.cache_data(show_spinner="Generando cartera sintética y ejecutando K-Means (K=4)...")
def load_rfm_data() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Ejecuta en memoria el pipeline determinista (SEED=42): datos -> RFM -> K-Means."""
    df_clientes, df_transacciones = generar_datos_sinteticos(
        seed=SEED, guardar_csv=False
    )
    df_rfm = calcular_rfm(df_clientes, df_transacciones)
    df_clusters, _, resumen = ejecutar_clustering(
        df_rfm,
        optimal_k=OPTIMAL_K,
        k_values=[OPTIMAL_K],
        seed=SEED,
        guardar_salidas=False,
    )
    return df_clusters, resumen


def _plot_pareto_segmentos(df_summary: pd.DataFrame) -> plt.Figure:
    """Gráfico combinado: participación de clientes vs. volumen monetario/CLV y curva Pareto."""
    fig, ax1 = plt.subplots(figsize=(10.5, 4.6))
    x = np.arange(len(df_summary))
    width = 0.26

    bars_cli = ax1.bar(
        x - width,
        df_summary["% Clientes"],
        width=width,
        label="% Clientes",
        color="#6C757D",
        alpha=0.85,
    )
    bars_mon = ax1.bar(
        x,
        df_summary["% Valor Total"],
        width=width,
        label="% Volumen Monetario",
        color="#0F4C81",
    )
    bars_clv = ax1.bar(
        x + width,
        df_summary["% CLV Total"],
        width=width,
        label="% CLV 12m",
        color="#2A9D8F",
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(df_summary["Segmento"], fontsize=9.5)
    ax1.set_ylabel("Participación (%)")
    ax1.set_ylim(0, max(100.0, float(df_summary[["% Clientes", "% Valor Total", "% CLV Total"]].max().max()) * 1.18))
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_title("Principio de Pareto: Participación de Clientes vs. Valor y CLV por Segmento", fontweight="bold")

    for bars in (bars_cli, bars_mon, bars_clv):
        for bar in bars:
            h = bar.get_height()
            if h >= 1.0:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 1.2,
                    f"{h:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    ax2 = ax1.twinx()
    ax2.plot(
        x,
        df_summary["% Valor Acumulado"],
        color="#E76F51",
        marker="o",
        linewidth=2.2,
        label="% Valor Acumulado (Pareto)",
    )
    ax2.set_ylabel("% Valor Acumulado", color="#E76F51")
    ax2.set_ylim(0, 112)
    ax2.tick_params(axis="y", labelcolor="#E76F51")
    for xi, yi in zip(x, df_summary["% Valor Acumulado"]):
        ax2.annotate(
            f"{yi:.1f}%",
            xy=(xi, yi),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#C84B31",
        )

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    return fig


def _plot_mapa_rfm(df: pd.DataFrame, eje_y: str) -> plt.Figure:
    """Scatter Recency vs. Monetary o Frequency coloreado por cluster K-Means."""
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    segmentos_presentes = [
        s for s in ORDEN_SEGMENTOS if s in df["segmento_kmeans"].unique()
    ]

    for seg in segmentos_presentes:
        sub = df[df["segmento_kmeans"] == seg]
        y_vals = sub["monetario_cop"] / 1e6 if eje_y == "Monto Anual (Millones COP)" else sub["frecuencia"]
        sizes = np.clip(sub["frecuencia"] * 1.8, 14, 90)
        ax.scatter(
            sub["recency_dias"],
            y_vals,
            s=sizes,
            alpha=0.58,
            color=PALETA_SEGMENTOS.get(seg, "#666666"),
            edgecolors="white",
            linewidth=0.35,
            label=f"{seg} (n={len(sub):,})",
        )

    ax.set_xlabel("Recency (días desde última transacción)")
    ax.set_ylabel(eje_y)
    if eje_y == "Monto Anual (Millones COP)":
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda y, _: f"${y:g}M"))
        ax.set_title("Mapa RFM: Recency vs. Monto Anual (escala log, tamaño = Frecuencia)", fontweight="bold")
    else:
        ax.set_title("Mapa RFM: Recency vs. Frecuencia Transaccional", fontweight="bold")

    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(title="Segmento K-Means", frameon=True, loc="upper right", fontsize=8.5)
    fig.tight_layout()
    return fig


def _plot_histogramas_rfm(df: pd.DataFrame) -> plt.Figure:
    """Histogramas de distribución de Recency, Frequency y Monetary para la selección."""
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6))

    axes[0].hist(df["recency_dias"], bins=28, color="#0F4C81", alpha=0.82, edgecolor="white")
    med_r = float(df["recency_dias"].median())
    axes[0].axvline(med_r, color="#E76F51", linestyle="--", lw=1.8, label=f"Mediana: {med_r:.0f} d")
    axes[0].set_title("Recency (días)", fontweight="bold")
    axes[0].set_xlabel("Días")
    axes[0].set_ylabel("Clientes")
    axes[0].legend(fontsize=8.5)

    axes[1].hist(df["frecuencia"], bins=24, color="#2A9D8F", alpha=0.82, edgecolor="white")
    med_f = float(df["frecuencia"].median())
    axes[1].axvline(med_f, color="#E76F51", linestyle="--", lw=1.8, label=f"Mediana: {med_f:.0f} tx")
    axes[1].set_title("Frequency (tx / 12m)", fontweight="bold")
    axes[1].set_xlabel("Transacciones")
    axes[1].legend(fontsize=8.5)

    mon_m = df["monetario_cop"] / 1e6
    axes[2].hist(mon_m, bins=28, color="#E9C46A", alpha=0.9, edgecolor="white")
    med_m = float(mon_m.median())
    axes[2].axvline(med_m, color="#0F4C81", linestyle="--", lw=1.8, label=f"Mediana: ${med_m:.2f}M")
    axes[2].set_title("Monetary (Millones COP)", fontweight="bold")
    axes[2].set_xlabel("Millones COP")
    axes[2].legend(fontsize=8.5)

    for ax in axes:
        ax.grid(axis="y", linestyle="--", alpha=0.3)

    fig.tight_layout()
    return fig


def _plot_simulador_roi(sim: dict[str, Any]) -> plt.Figure:
    """Gráfico de barras con Costo de Campaña, Ingreso Incremental y Beneficio Neto."""
    etiquetas = ["Costo Campaña", "Ingreso Incremental", "Beneficio Neto"]
    valores_m = [
        sim["costo_total_cop"] / 1e6,
        sim["ingreso_incremental_cop"] / 1e6,
        sim["beneficio_neto_cop"] / 1e6,
    ]
    colores = [
        "#6C757D",
        "#0F4C81",
        "#2A9D8F" if sim["beneficio_neto_cop"] >= 0 else "#E76F51",
    ]

    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    bars = ax.bar(etiquetas, valores_m, color=colores, edgecolor="white", width=0.52)
    ax.axhline(0, color="#333333", linewidth=0.9)
    ax.set_ylabel("Millones de COP ($M)")
    ax.set_title(
        f"Impacto Financiero Estimado — {sim['segmento_objetivo']} (ROI: {sim['roi_pct']:+.1f}%)",
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bar, val in zip(bars, valores_m):
        offset = 0.04 * (max(abs(v) for v in valores_m) or 1.0)
        y_pos = val + offset if val >= 0 else val - offset
        va = "bottom" if val >= 0 else "top"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y_pos,
            f"${val:,.1f}M",
            ha="center",
            va=va,
            fontsize=9.5,
            fontweight="bold",
        )

    fig.tight_layout()
    return fig


def main() -> None:
    """Renderiza el dashboard interactivo de Banco Caribe Digital."""
    st.set_page_config(
        page_title="Explorador RFM y Simulador de Campañas | Banco Caribe Digital",
        page_icon="📊",
        layout="wide",
    )

    st.title("Explorador de Clusters RFM y Simulador de Campañas")
    st.caption(
        "Banco Caribe Digital (datos 100% sintéticos, SEED = 42) · "
        "Segmentación con K-Means (K = 4) y proyección de CLV a 12 meses."
    )

    df_all, resumen_modelo = load_rfm_data()

    # ------------------------------------------------------------------
    # Barra lateral: filtros y simulador de campaña
    # ------------------------------------------------------------------
    st.sidebar.header("Filtros de Cartera")
    segmentos_disponibles = [
        s for s in ORDEN_SEGMENTOS if s in df_all["segmento_kmeans"].unique()
    ]
    segmentos_sel = st.sidebar.multiselect(
        "Segmentos K-Means",
        options=segmentos_disponibles,
        default=segmentos_disponibles,
    )

    ciudades_disponibles = sorted(df_all["city"].unique().tolist())
    ciudades_sel = st.sidebar.multiselect(
        "Ciudades",
        options=ciudades_disponibles,
        default=ciudades_disponibles,
    )

    st.sidebar.divider()
    st.sidebar.header("Simulador de ROI de Campaña")
    opciones_objetivo = segmentos_sel if segmentos_sel else segmentos_disponibles
    target_segment = st.sidebar.selectbox(
        "Segmento objetivo",
        options=[*opciones_objetivo, "Todos los seleccionados"],
        index=0,
    )
    cost_per_customer = st.sidebar.slider(
        "Costo por cliente contactado (COP)",
        min_value=2_000,
        max_value=100_000,
        value=15_000,
        step=1_000,
    )
    expected_lift_pct = st.sidebar.slider(
        "Lift esperado en conversión / retención (%)",
        min_value=1.0,
        max_value=40.0,
        value=10.0,
        step=0.5,
    )

    st.sidebar.divider()
    st.sidebar.info(
        f"Modelo K-Means (K={resumen_modelo['optimal_k']}) · "
        f"Silhouette Score: {resumen_modelo['silhouette_final']:.4f}"
    )

    df_filtered = filter_rfm_data(
        df_all, segmentos=segmentos_sel, ciudades=ciudades_sel
    )

    if df_filtered.empty:
        st.warning(
            "No hay clientes que coincidan con los filtros actuales. "
            "Selecciona al menos un segmento y una ciudad en la barra lateral."
        )
        return

    sim_roi = simulate_campaign_roi(
        df_filtered,
        target_segment=target_segment,
        cost_per_customer_cop=cost_per_customer,
        expected_lift_pct=expected_lift_pct,
    )

    # ------------------------------------------------------------------
    # 5 KPIs principales
    # ------------------------------------------------------------------
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Clientes seleccionados", f"{len(df_filtered):,}")
    col2.metric("Volumen total (COP)", format_cop_short(float(df_filtered["monetario_cop"].sum())))
    col3.metric("CLV promedio 12m (COP)", format_cop_short(float(df_filtered["clv_12m_cop"].mean())))
    col4.metric("Recency promedio (días)", f"{float(df_filtered['recency_dias'].mean()):.1f} días")
    col5.metric(
        "ROI estimado de campaña (%)",
        f"{sim_roi['roi_pct']:+.1f}%",
        delta=f"Neto: {format_cop_short(sim_roi['beneficio_neto_cop'])}",
    )

    # ------------------------------------------------------------------
    # 3 pestañas interactivas
    # ------------------------------------------------------------------
    tab1, tab2, tab3 = st.tabs(
        [
            "Perfil de Segmentos y Pareto",
            "Mapa RFM Interactivo",
            "Simulador de Campaña y Top Clientes",
        ]
    )

    # Tab 1: Perfil de Segmentos y Pareto
    with tab1:
        st.subheader("Concentración de Valor (Pareto) y Perfil de Clusters")
        df_summary = build_segment_summary(df_filtered)

        fig_pareto = _plot_pareto_segmentos(df_summary)
        st.pyplot(fig_pareto)
        plt.close(fig_pareto)

        st.markdown("#### Resumen Estadístico por Segmento")
        st.dataframe(df_summary, width="stretch", hide_index=True)

    # Tab 2: Mapa RFM Interactivo
    with tab2:
        st.subheader("Exploración Visual de Recency, Frequency y Monetary")
        eje_y = st.radio(
            "Variable del eje vertical (Y)",
            options=["Monto Anual (Millones COP)", "Frecuencia (Transacciones 12m)"],
            horizontal=True,
        )

        fig_mapa = _plot_mapa_rfm(df_filtered, eje_y=eje_y)
        st.pyplot(fig_mapa)
        plt.close(fig_mapa)

        st.markdown("#### Distribuciones de Métricas RFM (Selección Actual)")
        fig_hist = _plot_histogramas_rfm(df_filtered)
        st.pyplot(fig_hist)
        plt.close(fig_hist)

    # Tab 3: Simulador de Campaña y Top Clientes
    with tab3:
        st.subheader(f"Simulación de Campaña CRM — {sim_roi['segmento_objetivo']}")

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Clientes a contactar", f"{sim_roi['clientes_objetivo']:,}")
        s2.metric("Costo total campaña", format_cop_short(sim_roi["costo_total_cop"]))
        s3.metric(
            "Ingreso incremental esperado",
            format_cop_short(sim_roi["ingreso_incremental_cop"]),
        )
        s4.metric("Beneficio neto estimado", format_cop_short(sim_roi["beneficio_neto_cop"]))

        col_chart, col_strat = st.columns([1.45, 1.0])
        with col_chart:
            fig_roi = _plot_simulador_roi(sim_roi)
            st.pyplot(fig_roi)
            plt.close(fig_roi)

        with col_strat:
            st.markdown("#### Estrategia Recomendada")
            estrategia = ESTRATEGIAS_SEGMENTO.get(sim_roi["segmento_objetivo"])
            if estrategia:
                st.markdown(f"**Objetivo:** {estrategia['objetivo']}")
                st.markdown(f"**Acción comercial:** {estrategia['accion']}")
                st.markdown(f"**Canal sugerido:** {estrategia['canal_sugerido']}")
            else:
                st.markdown(
                    "Campaña multisegmento sobre todos los clientes filtrados. "
                    "Para maximizar el ROI, prioriza mensajes diferenciados por cluster."
                )
            st.caption(
                f"Base CLV 12m del objetivo: {format_cop_short(sim_roi['clv_base_cop'])} · "
                f"Lift aplicado: {sim_roi['lift_esperado_pct']:.1f}% · "
                f"Costo unitario: ${sim_roi['costo_por_cliente_cop']:,.0f} COP"
            )

        st.divider()
        st.markdown("#### Top 50 Clientes por CLV a 12 Meses")
        filtro_top = st.selectbox(
            "Filtrar tabla Top 50 por segmento",
            options=["Todos los seleccionados", *segmentos_sel],
            index=0,
        )
        df_top_base = (
            df_filtered
            if filtro_top == "Todos los seleccionados"
            else df_filtered[df_filtered["segmento_kmeans"] == filtro_top]
        )
        cols_top = [
            "customer_id",
            "segmento_kmeans",
            "city",
            "recency_dias",
            "frecuencia",
            "monetario_cop",
            "clv_12m_cop",
            "rfm_codigo",
            "digital_channel",
        ]
        df_top_50 = (
            df_top_base.sort_values("clv_12m_cop", ascending=False)
            .head(50)[cols_top]
            .rename(
                columns={
                    "customer_id": "Cliente",
                    "segmento_kmeans": "Segmento",
                    "city": "Ciudad",
                    "recency_dias": "Recency (días)",
                    "frecuencia": "Frecuencia",
                    "monetario_cop": "Monetario (COP)",
                    "clv_12m_cop": "CLV 12m (COP)",
                    "rfm_codigo": "RFM",
                    "digital_channel": "Canal Preferido",
                }
            )
        )
        st.dataframe(df_top_50, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
