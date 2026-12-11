"""Punto de entrada único del pipeline de segmentación RFM + K-Means + CLV."""

from __future__ import annotations

from src.charts import generar_graficos
from src.clustering import ejecutar_clustering
from src.generate_data import generar_datos_sinteticos
from src.report import generar_reporte_excel
from src.rfm import calcular_rfm


def ejecutar_pipeline() -> dict:
    """Ejecuta el flujo completo: generación -> RFM -> K-Means -> gráficos -> Excel."""
    print("1/5 Generando dataset sintético de Banco Caribe Digital...")
    df_clientes, df_transacciones = generar_datos_sinteticos(guardar_csv=True)
    print(f"    -> {len(df_clientes):,} clientes | {len(df_transacciones):,} transacciones")

    print("2/5 Calculando métricas RFM, puntajes quintiles (1-5) y CLV a 12 meses...")
    df_rfm = calcular_rfm(df_clientes, df_transacciones)

    print("3/5 Evaluando K=2..8 y ajustando K-Means óptimo...")
    df_clusters, df_eval, resumen = ejecutar_clustering(df_rfm, guardar_salidas=True)
    print(
        f"    -> K óptimo = {resumen['optimal_k']} | "
        f"Silhouette Score = {resumen['silhouette_final']:.4f}"
    )

    print("4/5 Generando gráficos de alta resolución en docs/img/...")
    rutas_graficos = generar_graficos(df_clusters, df_eval)
    for ruta in rutas_graficos:
        print(f"    -> {ruta.name}")

    print("5/5 Generando reporte ejecutivo Excel en output/...")
    ruta_excel = generar_reporte_excel(df_clusters, resumen)
    print(f"    -> {ruta_excel.name}")

    print("\nResumen por segmento:")
    for seg in resumen["segmentos"]:
        print(
            f"  - {seg['segmento']:22s} | {seg['clientes']:4d} clientes ({seg['pct_clientes']:5.1f}%) "
            f"| Valor: {seg['pct_monetario']:5.1f}% | CLV prom: ${seg['clv_promedio_cop']:,.0f} COP"
        )

    return resumen


if __name__ == "__main__":
    ejecutar_pipeline()
