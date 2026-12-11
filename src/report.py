"""Generación del reporte ejecutivo automatizado en Excel con openpyxl."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from src.config import REPORTE_EXCEL, asegurar_directorios

HEADER_FILL = PatternFill(start_color="0F4C81", end_color="0F4C81", fill_type="solid")
HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
TITLE_FONT = Font(name="Calibri", size=14, bold=True, color="0F4C81")
SUBTITLE_FONT = Font(name="Calibri", size=10, italic=True, color="555555")
BODY_FONT = Font(name="Calibri", size=10)
BOLD_FONT = Font(name="Calibri", size=10, bold=True)
ZEBRA_FILL = PatternFill(start_color="F4F7FA", end_color="F4F7FA", fill_type="solid")
THIN_BORDER = Border(
    left=Side(style="thin", color="D9E2EC"),
    right=Side(style="thin", color="D9E2EC"),
    top=Side(style="thin", color="D9E2EC"),
    bottom=Side(style="thin", color="D9E2EC"),
)


def _ajustar_ancho_columnas(ws, max_ancho: int = 44) -> None:
    """Ajusta el ancho de cada columna según el contenido más largo."""
    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = 0
        for cell in col:
            if cell.row <= 2:
                continue
            val = "" if cell.value is None else str(cell.value)
            max_len = max(max_len, len(val))
        ws.column_dimensions[col_letter].width = min(max(max_len + 4, 14), max_ancho)


def generar_reporte_excel(
    df_clusters: pd.DataFrame,
    resumen: dict[str, Any],
    ruta_salida: Path = REPORTE_EXCEL,
) -> Path:
    """Crea el libro Excel con 3 hojas formateadas y formato condicional."""
    asegurar_directorios()
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)

    wb = Workbook()

    # ==================================================================
    # Hoja 1: Resumen por Segmento
    # ==================================================================
    ws1 = wb.active
    ws1.title = "Resumen por Segmento"
    ws1.views.sheetView[0].showGridLines = True

    ws1["A1"] = "Banco Caribe Digital — Resumen Ejecutivo de Segmentación RFM + K-Means"
    ws1["A1"].font = TITLE_FONT
    ws1["A2"] = (
        f"Total clientes: {resumen['total_clientes']:,} | "
        f"K óptimo: {resumen['optimal_k']} | "
        f"Silhouette Score: {resumen['silhouette_final']:.4f} | Datos 100% sintéticos"
    )
    ws1["A2"].font = SUBTITLE_FONT

    headers_1 = [
        "Segmento",
        "Clientes",
        "% Clientes",
        "Recency Prom. (días)",
        "Frecuencia Prom.",
        "Monetario Prom. (COP)",
        "Monetario Total (COP)",
        "% Valor Total",
        "CLV 12m Prom. (COP)",
        "CLV 12m Total (COP)",
        "Productos Prom.",
    ]
    start_row = 4
    for col_idx, h in enumerate(headers_1, start=1):
        cell = ws1.cell(row=start_row, column=col_idx, value=h)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = THIN_BORDER
    ws1.row_dimensions[start_row].height = 28

    for idx, seg in enumerate(resumen["segmentos"], start=start_row + 1):
        valores = [
            seg["segmento"],
            seg["clientes"],
            seg["pct_clientes"] / 100.0,
            seg["recency_promedio_dias"],
            seg["frecuencia_promedio"],
            seg["monetario_promedio_cop"],
            seg["monetario_total_cop"],
            seg["pct_monetario"] / 100.0,
            seg["clv_promedio_cop"],
            seg["clv_total_cop"],
            seg["productos_promedio"],
        ]
        for col_idx, val in enumerate(valores, start=1):
            c = ws1.cell(row=idx, column=col_idx, value=val)
            c.font = BOLD_FONT if col_idx == 1 else BODY_FONT
            c.border = THIN_BORDER
            if idx % 2 == 1:
                c.fill = ZEBRA_FILL
            if col_idx in (2,):
                c.number_format = "#,##0"
            elif col_idx in (3, 8):
                c.number_format = "0.0%"
            elif col_idx in (4, 5, 11):
                c.number_format = "0.0"
            elif col_idx in (6, 7, 9, 10):
                c.number_format = "$#,##0"

    end_row_1 = start_row + len(resumen["segmentos"])
    # Formato condicional tipo escala de color en CLV Promedio (columna I)
    if end_row_1 > start_row:
        ws1.conditional_formatting.add(
            f"I{start_row + 1}:I{end_row_1}",
            ColorScaleRule(
                start_type="min", start_color="FDE2DD",
                mid_type="percentile", mid_value=50, mid_color="FFF3CD",
                end_type="max", end_color="D1E7DD",
            ),
        )
    _ajustar_ancho_columnas(ws1)

    # ==================================================================
    # Hoja 2: Detalle de Clientes Top (Top 100 por CLV 12m)
    # ==================================================================
    ws2 = wb.create_sheet(title="Detalle de Clientes Top")
    ws2["A1"] = "Top 100 Clientes por Valor de Vida Estimado (CLV 12 Meses)"
    ws2["A1"].font = TITLE_FONT
    ws2["A2"] = "Ordenado de mayor a menor CLV proyectado en pesos colombianos (COP)."
    ws2["A2"].font = SUBTITLE_FONT

    top_cols = [
        ("customer_id", "ID Cliente"),
        ("city", "Ciudad"),
        ("age", "Edad"),
        ("tenure_months", "Antigüedad (meses)"),
        ("products_count", "Productos"),
        ("digital_channel", "Canal Preferido"),
        ("recency_dias", "Recency (días)"),
        ("frecuencia", "Frecuencia"),
        ("monetario_cop", "Monetario 12m (COP)"),
        ("rfm_codigo", "Código RFM"),
        ("segmento_kmeans", "Segmento K-Means"),
        ("clv_12m_cop", "CLV 12m (COP)"),
    ]
    top_df = df_clusters.sort_values("clv_12m_cop", ascending=False).head(100)

    for col_idx, (_, titulo) in enumerate(top_cols, start=1):
        cell = ws2.cell(row=4, column=col_idx, value=titulo)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = THIN_BORDER
    ws2.row_dimensions[4].height = 26

    for r_idx, (_, row) in enumerate(top_df.iterrows(), start=5):
        for col_idx, (col_key, _) in enumerate(top_cols, start=1):
            c = ws2.cell(row=r_idx, column=col_idx, value=row[col_key])
            c.font = BODY_FONT
            c.border = THIN_BORDER
            if r_idx % 2 == 1:
                c.fill = ZEBRA_FILL
            if col_key in ("monetario_cop", "clv_12m_cop"):
                c.number_format = "$#,##0"
            elif col_key in ("age", "tenure_months", "products_count", "recency_dias", "frecuencia"):
                c.number_format = "#,##0"

    ws2.conditional_formatting.add(
        f"L5:L{4 + len(top_df)}",
        ColorScaleRule(
            start_type="min", start_color="FFF3CD",
            end_type="max", end_color="B7E4C7",
        ),
    )
    ws2.auto_filter.ref = f"A4:L{4 + len(top_df)}"
    _ajustar_ancho_columnas(ws2)

    # ==================================================================
    # Hoja 3: Estrategias Comerciales
    # ==================================================================
    ws3 = wb.create_sheet(title="Estrategias Comerciales")
    ws3["A1"] = "Plan de Acción Comercial y Retención por Segmento"
    ws3["A1"].font = TITLE_FONT
    ws3["A2"] = "Recomendaciones accionables para equipos de CRM, Marketing Digital y Banca Preferencial."
    ws3["A2"].font = SUBTITLE_FONT

    headers_3 = [
        "Segmento",
        "Clientes",
        "% Valor Total",
        "Objetivo Estratégico",
        "Acción Recomendada",
        "Canal Sugerido",
    ]
    for col_idx, h in enumerate(headers_3, start=1):
        cell = ws3.cell(row=4, column=col_idx, value=h)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = THIN_BORDER
    ws3.row_dimensions[4].height = 26

    for idx, seg in enumerate(resumen["segmentos"], start=5):
        valores = [
            seg["segmento"],
            seg["clientes"],
            seg["pct_monetario"] / 100.0,
            seg["objetivo"],
            seg["accion"],
            seg["canal_sugerido"],
        ]
        for col_idx, val in enumerate(valores, start=1):
            c = ws3.cell(row=idx, column=col_idx, value=val)
            c.font = BOLD_FONT if col_idx == 1 else BODY_FONT
            c.border = THIN_BORDER
            c.alignment = Alignment(vertical="center", wrap_text=True)
            if idx % 2 == 1:
                c.fill = ZEBRA_FILL
            if col_idx == 2:
                c.number_format = "#,##0"
            elif col_idx == 3:
                c.number_format = "0.0%"
        ws3.row_dimensions[idx].height = 36

    _ajustar_ancho_columnas(ws3, max_ancho=55)

    wb.save(ruta_salida)
    return ruta_salida
