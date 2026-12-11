"""Generación de visualizaciones de alta resolución (PNG) para docs/img/."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Backend no interactivo para ejecución headless/CI

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import DOCS_IMG_DIR, OPTIMAL_K, PALETA_SEGMENTOS, asegurar_directorios

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 180
plt.rcParams["savefig.dpi"] = 180
plt.rcParams["axes.titleweight"] = "bold"


def _formato_millones_cop(x: float, _pos: int) -> str:
    """Formatea valores en millones de COP para ejes legibles."""
    if x >= 1e9:
        return f"${x / 1e9:.1f}B"
    if x >= 1e6:
        return f"${x / 1e6:.1f}M"
    if x >= 1e3:
        return f"${x / 1e3:.0f}k"
    return f"${x:.0f}"


def generar_graficos(
    df_clusters: pd.DataFrame,
    df_eval: pd.DataFrame,
    carpeta_salida: Path = DOCS_IMG_DIR,
    optimal_k: int = OPTIMAL_K,
) -> list[Path]:
    """Genera los 4 gráficos principales del proyecto y devuelve sus rutas."""
    asegurar_directorios()
    carpeta_salida.mkdir(parents=True, exist_ok=True)
    rutas: list[Path] = []

    orden_seg = [
        s
        for s in ["Clientes VIP", "Activos Digitales", "Potenciales", "En Riesgo / Inactivos"]
        if s in df_clusters["segmento_kmeans"].unique()
    ]

    # ------------------------------------------------------------------
    # 1. Distribuciones RFM (Recency, Frequency, Monetary)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    fig.suptitle(
        "Distribución de Métricas RFM — Banco Caribe Digital (n = 5,000 clientes)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )

    sns.histplot(df_clusters["recency_dias"], bins=35, kde=True, color="#0F4C81", ax=axes[0])
    axes[0].axvline(df_clusters["recency_dias"].median(), color="#E76F51", linestyle="--", lw=1.8,
                    label=f"Mediana: {df_clusters['recency_dias'].median():.0f} días")
    axes[0].set_title("Recency (Días desde última tx)")
    axes[0].set_xlabel("Días")
    axes[0].set_ylabel("Clientes")
    axes[0].legend(frameon=True)

    sns.histplot(df_clusters["frecuencia"], bins=30, kde=True, color="#2A9D8F", ax=axes[1])
    axes[1].axvline(df_clusters["frecuencia"].median(), color="#E76F51", linestyle="--", lw=1.8,
                    label=f"Mediana: {df_clusters['frecuencia'].median():.0f} tx")
    axes[1].set_title("Frequency (Transacciones en 12 meses)")
    axes[1].set_xlabel("Número de transacciones")
    axes[1].set_ylabel("")
    axes[1].legend(frameon=True)

    monetario_m = df_clusters["monetario_cop"] / 1e6
    sns.histplot(monetario_m, bins=35, kde=True, color="#E9C46A", ax=axes[2])
    axes[2].axvline(monetario_m.median(), color="#0F4C81", linestyle="--", lw=1.8,
                    label=f"Mediana: ${monetario_m.median():.2f}M COP")
    axes[2].set_title("Monetary (Monto anual en millones COP)")
    axes[2].set_xlabel("Millones de COP")
    axes[2].set_ylabel("")
    axes[2].legend(frameon=True)

    plt.tight_layout()
    p1 = carpeta_salida / "01_distribucion_rfm.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    rutas.append(p1)

    # ------------------------------------------------------------------
    # 2. Método del Codo (Inercia) + Coeficiente de Silueta
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    fig.suptitle(
        "Selección del Número Óptimo de Clusters (K = 2 a 8)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )

    axes[0].plot(df_eval["k"], df_eval["inercia"], marker="o", linewidth=2.2, color="#0F4C81")
    axes[0].axvline(optimal_k, color="#E76F51", linestyle="--", lw=1.8, label=f"K seleccionado = {optimal_k}")
    axes[0].set_title("Método del Codo (Inercia / WCSS)")
    axes[0].set_xlabel("Número de clusters (K)")
    axes[0].set_ylabel("Inercia")
    axes[0].set_xticks(df_eval["k"])
    axes[0].legend(frameon=True)

    axes[1].plot(df_eval["k"], df_eval["silhouette_score"], marker="s", linewidth=2.2, color="#2A9D8F")
    axes[1].axvline(optimal_k, color="#E76F51", linestyle="--", lw=1.8, label=f"K seleccionado = {optimal_k}")
    sil_opt = df_eval.loc[df_eval["k"] == optimal_k, "silhouette_score"].values
    if len(sil_opt) > 0:
        axes[1].annotate(
            f"Silhouette = {sil_opt[0]:.3f}",
            xy=(optimal_k, sil_opt[0]),
            xytext=(optimal_k + 0.35, sil_opt[0] + 0.015),
            arrowprops={"arrowstyle": "->", "color": "#333333"},
            fontsize=9.5,
            fontweight="bold",
        )
    axes[1].set_title("Coeficiente de Silueta por K")
    axes[1].set_xlabel("Número de clusters (K)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(df_eval["k"])
    axes[1].legend(frameon=True)

    plt.tight_layout()
    p2 = carpeta_salida / "02_codo_y_silueta.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    rutas.append(p2)

    # ------------------------------------------------------------------
    # 3. Mapa de Clusters RFM (Recency vs Monetary/Frequency) + Participación
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.55, 1]})
    fig.suptitle(
        "Segmentación de Clientes con K-Means (K = 4)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )

    for seg in orden_seg:
        sub = df_clusters[df_clusters["segmento_kmeans"] == seg]
        axes[0].scatter(
            sub["recency_dias"],
            sub["monetario_cop"] / 1e6,
            s=np.clip(sub["frecuencia"] * 1.8, 12, 95),
            alpha=0.58,
            color=PALETA_SEGMENTOS.get(seg, "#666666"),
            edgecolors="white",
            linewidth=0.35,
            label=seg,
        )

    axes[0].set_title("Recency vs. Monto Anual (tamaño = Frecuencia)")
    axes[0].set_xlabel("Recency (días desde última transacción)")
    axes[0].set_ylabel("Monto anual (Millones COP)")
    axes[0].set_yscale("log")
    axes[0].yaxis.set_major_formatter(mtick.FuncFormatter(lambda y, _: f"${y:g}M"))
    axes[0].legend(title="Segmento", frameon=True, loc="upper right")

    conteos = df_clusters["segmento_kmeans"].value_counts().reindex(orden_seg)
    pcts = conteos / len(df_clusters) * 100
    colores = [PALETA_SEGMENTOS.get(s, "#666666") for s in orden_seg]

    bars = axes[1].barh(orden_seg[::-1], pcts.values[::-1], color=colores[::-1], edgecolor="white")
    axes[1].set_title("Participación de Clientes por Segmento")
    axes[1].set_xlabel("% del total de clientes")
    axes[1].set_xlim(0, max(pcts.values) * 1.25)
    for bar, seg_name in zip(bars, orden_seg[::-1]):
        w = bar.get_width()
        n_cli = int(conteos[seg_name])
        axes[1].text(
            w + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.1f}% ({n_cli:,})",
            va="center",
            fontsize=9.5,
            fontweight="bold",
        )

    plt.tight_layout()
    p3 = carpeta_salida / "03_clusters_rfm.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    rutas.append(p3)

    # ------------------------------------------------------------------
    # 4. Valor Total (Pareto) y CLV Promedio por Segmento
    # ------------------------------------------------------------------
    resumen_seg = (
        df_clusters.groupby("segmento_kmeans")
        .agg(
            monetario_total=("monetario_cop", "sum"),
            clv_promedio=("clv_12m_cop", "mean"),
        )
        .reindex(orden_seg)
    )
    pct_monetario = resumen_seg["monetario_total"] / resumen_seg["monetario_total"].sum() * 100

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    fig.suptitle(
        "Concentración de Valor Transaccional y CLV a 12 Meses por Segmento",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )

    colores_bar = [PALETA_SEGMENTOS.get(s, "#666666") for s in orden_seg]
    b1 = axes[0].bar(
        orden_seg,
        resumen_seg["monetario_total"] / 1e9,
        color=colores_bar,
        edgecolor="white",
    )
    axes[0].set_title("Volumen Transaccional Total (Miles de Millones COP)")
    axes[0].set_ylabel("Miles de millones COP ($B)")
    axes[0].tick_params(axis="x", rotation=18)
    axes[0].set_ylim(0, (resumen_seg["monetario_total"].max() / 1e9) * 1.22)
    for bar, pct in zip(b1, pct_monetario.values):
        h = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            h + (resumen_seg["monetario_total"].max() / 1e9) * 0.03,
            f"${h:.1f}B\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    b2 = axes[1].bar(
        orden_seg,
        resumen_seg["clv_promedio"] / 1e6,
        color=colores_bar,
        edgecolor="white",
    )
    axes[1].set_title("CLV Promedio a 12 Meses por Cliente (Millones COP)")
    axes[1].set_ylabel("Millones COP ($M)")
    axes[1].tick_params(axis="x", rotation=18)
    axes[1].set_ylim(0, (resumen_seg["clv_promedio"].max() / 1e6) * 1.22)
    for bar in b2:
        h = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            h + (resumen_seg["clv_promedio"].max() / 1e6) * 0.03,
            f"${h:.2f}M",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    plt.tight_layout()
    p4 = carpeta_salida / "04_valor_por_segmento.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    rutas.append(p4)

    return rutas
