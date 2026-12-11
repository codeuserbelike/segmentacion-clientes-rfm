"""Configuración centralizada del proyecto de segmentación bancaria (Banco Caribe Digital)."""

from pathlib import Path

# Directorios principales
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DOCS_IMG_DIR = ROOT_DIR / "docs" / "img"
REPORTS_DIR = ROOT_DIR / "reports"
OUTPUT_DIR = ROOT_DIR / "output"
SQL_DIR = ROOT_DIR / "sql"

# Archivos principales
CLIENTES_CSV = DATA_RAW_DIR / "clientes.csv"
TRANSACCIONES_CSV = DATA_RAW_DIR / "transacciones.csv"
RFM_CLUSTERS_CSV = DATA_PROCESSED_DIR / "clientes_rfm_clusters.csv"
RESUMEN_JSON = REPORTS_DIR / "resumen_segmentacion.json"
REPORTE_EXCEL = OUTPUT_DIR / "reporte_segmentacion_rfm.xlsx"

# Semilla global para reproducibilidad
SEED = 42

# Parámetros de generación sintética (100% ficticio: Banco Caribe Digital)
N_CLIENTES = 5_000
FECHA_INICIO = "2025-01-01"
FECHA_FIN = "2025-12-31"
FECHA_CORTE = "2026-01-01"  # Día siguiente al cierre del periodo de 12 meses

# Ciudades colombianas con pesos aproximados de cartera
CIUDADES_COLOMBIA = [
    "Bogotá",
    "Medellín",
    "Cali",
    "Barranquilla",
    "Cartagena",
    "Bucaramanga",
    "Pereira",
    "Santa Marta",
]
PESOS_CIUDADES = [0.28, 0.20, 0.14, 0.11, 0.10, 0.07, 0.05, 0.05]

# Canales digitales y categorías de transacción
CANALES_DIGITALES = ["App Móvil", "Web", "PSE", "Corresponsal", "Sucursal"]
CATEGORIAS_TX = [
    "Transferencias",
    "Pagos PSE",
    "Compras Tarjeta",
    "Retiros",
    "Pago Servicios",
    "Inversiones / CDT",
]

# Parámetros de CLV y Clustering
MARGEN_BANCARIO = 0.18  # Margen neto estimado sobre volumen transaccional (comisiones + spread)
K_RANGE = range(2, 9)   # Rango de evaluación para Elbow y Silhouette (K = 2..8)
OPTIMAL_K = 4           # Número de clusters seleccionado para el modelo final

# Estrategias comerciales por segmento K-Means
ESTRATEGIAS_SEGMENTO = {
    "Clientes VIP": {
        "objetivo": "Retención y crecimiento de saldo",
        "accion": "Banca preferencial, asesor dedicado, tasas preferenciales en CDT y cashback premium.",
        "canal_sugerido": "Asesor dedicado + App Móvil",
    },
    "Activos Digitales": {
        "objetivo": "Cross-selling y profundización de productos",
        "accion": "Ofertas preaprobadas en App (tarjeta de crédito, fondos de inversión, seguros digitales).",
        "canal_sugerido": "Notificaciones Push App + Email",
    },
    "Potenciales": {
        "objetivo": "Incrementar frecuencia y hábito transaccional",
        "accion": "Campañas de activación de pagos recurrentes (servicios, PSE) y bonos por uso mensual.",
        "canal_sugerido": "Email + WhatsApp Banking",
    },
    "En Riesgo / Inactivos": {
        "objetivo": "Reactivación y prevención de fuga (churn)",
        "accion": "Campaña de win-back sin cuota de manejo por 3 meses y encuesta rápida de satisfacción.",
        "canal_sugerido": "SMS + WhatsApp + Llamada automatizada",
    },
}

# Paleta de colores consistente para gráficos y Excel
PALETA_SEGMENTOS = {
    "Clientes VIP": "#0F4C81",           # Azul profundo
    "Activos Digitales": "#2A9D8F",      # Verde azulado
    "Potenciales": "#E9C46A",            # Amarillo cálido
    "En Riesgo / Inactivos": "#E76F51",  # Coral / alerta
}


def asegurar_directorios() -> None:
    """Crea las carpetas de salida necesarias si no existen."""
    for carpeta in (DATA_RAW_DIR, DATA_PROCESSED_DIR, DOCS_IMG_DIR, REPORTS_DIR, OUTPUT_DIR):
        carpeta.mkdir(parents=True, exist_ok=True)
