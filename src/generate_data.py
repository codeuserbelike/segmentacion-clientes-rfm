"""Generador reproducible de datos sintéticos para Banco Caribe Digital.

IMPORTANTE: Todos los datos son 100% sintéticos y generados con fines educativos
y de portafolio. No contienen datos reales ni branding de ninguna entidad bancaria.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    CANALES_DIGITALES,
    CATEGORIAS_TX,
    CIUDADES_COLOMBIA,
    CLIENTES_CSV,
    FECHA_FIN,
    FECHA_INICIO,
    N_CLIENTES,
    PESOS_CIUDADES,
    SEED,
    TRANSACCIONES_CSV,
    asegurar_directorios,
)


def generar_datos_sinteticos(
    n_clientes: int = N_CLIENTES,
    seed: int = SEED,
    guardar_csv: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Genera las tablas sintéticas `clientes` y `transacciones`.

    Simula 4 arquetipos de comportamiento bancario realistas (sin exponer la etiqueta
    oculta al modelo) para que RFM y K-Means descubran segmentos interpretables:
      - Arquetipo 0: VIP / Alto Valor (~14%)
      - Arquetipo 1: Activos Digitales (~32%)
      - Arquetipo 2: Potenciales / Ocasionales (~30%)
      - Arquetipo 3: En Riesgo / Inactivos (~24%)
    """
    rng = np.random.default_rng(seed)

    # Definición de los 4 arquetipos conductuales
    proporciones = [0.14, 0.32, 0.30, 0.24]
    arquetipos = rng.choice([0, 1, 2, 3], size=n_clientes, p=proporciones)

    # Atributos demográficos y de vinculación por cliente
    customer_ids = [f"CLI-{i:05d}" for i in range(1, n_clientes + 1)]
    ciudades = rng.choice(CIUDADES_COLOMBIA, size=n_clientes, p=PESOS_CIUDADES)

    edades = np.empty(n_clientes, dtype=int)
    antiguedad_meses = np.empty(n_clientes, dtype=int)
    productos_count = np.empty(n_clientes, dtype=int)
    canal_preferido = np.empty(n_clientes, dtype=object)

    fecha_inicio_dt = pd.Timestamp(FECHA_INICIO)
    fecha_fin_dt = pd.Timestamp(FECHA_FIN)
    dias_totales = (fecha_fin_dt - fecha_inicio_dt).days  # 364 días

    # Parámetros por arquetipo: (edad_mu, antig_mu, prod_min, prod_max, canales_p,
    #                            tx_lam, recency_min, recency_max, log_monto_mu, log_monto_sd)
    config_arquetipos = {
        0: {  # VIP / Alto Valor
            "edad": (44, 10),
            "antig": (60, 20),
            "prods": (3, 6),
            "canales_p": [0.45, 0.25, 0.15, 0.05, 0.10],
            "tx_range": (34, 52),
            "rec_range": (1, 16),
            "log_monto": (13.35, 0.28),  # ~630k COP promedio por tx
            "cat_p": [0.25, 0.15, 0.25, 0.05, 0.10, 0.20],
        },
        1: {  # Activos Digitales
            "edad": (31, 8),
            "antig": (28, 14),
            "prods": (2, 4),
            "canales_p": [0.58, 0.18, 0.18, 0.04, 0.02],
            "tx_range": (17, 29),
            "rec_range": (2, 26),
            "log_monto": (12.05, 0.30),  # ~175k COP promedio por tx
            "cat_p": [0.28, 0.26, 0.24, 0.06, 0.13, 0.03],
        },
        2: {  # Potenciales / Ocasionales
            "edad": (38, 12),
            "antig": (22, 14),
            "prods": (1, 3),
            "canales_p": [0.35, 0.20, 0.15, 0.20, 0.10],
            "tx_range": (6, 12),
            "rec_range": (38, 105),
            "log_monto": (12.15, 0.32),  # ~195k COP promedio por tx
            "cat_p": [0.22, 0.18, 0.20, 0.18, 0.18, 0.04],
        },
        3: {  # En Riesgo / Inactivos
            "edad": (42, 14),
            "antig": (18, 12),
            "prods": (1, 2),
            "canales_p": [0.22, 0.15, 0.10, 0.33, 0.20],
            "tx_range": (1, 5),
            "rec_range": (150, 335),
            "log_monto": (11.30, 0.32),  # ~85k COP promedio por tx
            "cat_p": [0.15, 0.10, 0.15, 0.35, 0.23, 0.02],
        },
    }

    tx_customer_ids: list[str] = []
    tx_day_offsets: list[int] = []
    tx_amounts: list[float] = []
    tx_categories: list[str] = []
    tx_channels: list[str] = []

    for idx in range(n_clientes):
        arq = int(arquetipos[idx])
        cfg = config_arquetipos[arq]

        edades[idx] = int(np.clip(rng.normal(*cfg["edad"]), 18, 78))
        antiguedad_meses[idx] = int(np.clip(rng.normal(*cfg["antig"]), 3, 144))
        productos_count[idx] = int(rng.integers(cfg["prods"][0], cfg["prods"][1] + 1))
        canal_preferido[idx] = rng.choice(CANALES_DIGITALES, p=cfg["canales_p"])

        # Número de transacciones y recencia (última transacción)
        n_tx = int(rng.integers(cfg["tx_range"][0], cfg["tx_range"][1] + 1))
        recency_dias = int(rng.integers(cfg["rec_range"][0], cfg["rec_range"][1] + 1))
        ultimo_dia = max(0, dias_totales - recency_dias + 1)

        if n_tx == 1:
            offsets = np.array([ultimo_dia], dtype=int)
        else:
            previos = rng.integers(0, max(1, ultimo_dia + 1), size=n_tx - 1)
            offsets = np.append(previos, ultimo_dia)

        montos = np.round(
            rng.lognormal(mean=cfg["log_monto"][0], sigma=cfg["log_monto"][1], size=n_tx),
            -2,  # Redondear a centenas de COP
        )
        montos = np.clip(montos, 10_000.0, 25_000_000.0)

        cats = rng.choice(CATEGORIAS_TX, size=n_tx, p=cfg["cat_p"])
        chans = rng.choice(CANALES_DIGITALES, size=n_tx, p=cfg["canales_p"])

        cid = customer_ids[idx]
        tx_customer_ids.extend([cid] * n_tx)
        tx_day_offsets.extend(offsets.tolist())
        tx_amounts.extend(montos.tolist())
        tx_categories.extend(cats.tolist())
        tx_channels.extend(chans.tolist())

    df_clientes = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "city": ciudades,
            "age": edades,
            "tenure_months": antiguedad_meses,
            "products_count": productos_count,
            "digital_channel": canal_preferido,
        }
    )

    fechas_tx = fecha_inicio_dt + pd.to_timedelta(tx_day_offsets, unit="D")
    n_tx_total = len(tx_customer_ids)
    df_transacciones = pd.DataFrame(
        {
            "tx_id": [f"TX-{i:06d}" for i in range(1, n_tx_total + 1)],
            "customer_id": tx_customer_ids,
            "tx_date": fechas_tx.strftime("%Y-%m-%d"),
            "amount_cop": tx_amounts,
            "category": tx_categories,
            "channel": tx_channels,
        }
    )

    # Ordenar cronológicamente para simular un extracto transaccional real
    df_transacciones = df_transacciones.sort_values(
        ["tx_date", "customer_id"], ignore_index=True
    )
    df_transacciones["tx_id"] = [f"TX-{i:06d}" for i in range(1, n_tx_total + 1)]

    if guardar_csv:
        asegurar_directorios()
        df_clientes.to_csv(CLIENTES_CSV, index=False, encoding="utf-8")
        df_transacciones.to_csv(TRANSACCIONES_CSV, index=False, encoding="utf-8")

    return df_clientes, df_transacciones


if __name__ == "__main__":
    clientes, transacciones = generar_datos_sinteticos()
    print(f"Clientes generados: {len(clientes):,}")
    print(f"Transacciones generadas: {len(transacciones):,}")
