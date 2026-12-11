"""Modelado no supervisado con K-Means sobre métricas RFM transformadas."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import (
    ESTRATEGIAS_SEGMENTO,
    K_RANGE,
    OPTIMAL_K,
    RESUMEN_JSON,
    RFM_CLUSTERS_CSV,
    SEED,
    asegurar_directorios,
)

RFM_FEATURES = ["recency_dias", "frecuencia", "monetario_cop"]


def preparar_matriz_rfm(df_rfm: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    """Aplica transformación log1p (reduce asimetría) y estandarización Z-score."""
    X_log = np.log1p(df_rfm[RFM_FEATURES].to_numpy(dtype=float))
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_log)
    return X_scaled, scaler


def evaluar_rango_k(
    X_scaled: np.ndarray,
    k_values: range | list[int] = K_RANGE,
    seed: int = SEED,
) -> pd.DataFrame:
    """Evalúa K-Means para múltiples valores de K usando Inercia (Codo) y Silueta."""
    resultados = []
    for k in k_values:
        modelo = KMeans(n_clusters=k, random_state=seed, n_init=10)
        etiquetas = modelo.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, etiquetas))
        resultados.append(
            {
                "k": int(k),
                "inercia": round(float(modelo.inertia_), 2),
                "silhouette_score": round(sil, 4),
            }
        )
    return pd.DataFrame(resultados)


def _nombrar_clusters(df_rfm: pd.DataFrame, k: int) -> dict[int, str]:
    """Asigna nombres de negocio interpretables en español a cada cluster de forma determinista."""
    perfiles = (
        df_rfm.groupby("cluster_id")[["recency_dias", "frecuencia", "monetario_cop"]]
        .mean()
    )

    if k != 4:
        orden = perfiles.sort_values("monetario_cop", ascending=False).index.tolist()
        return {cid: f"Segmento {i + 1}" for i, cid in enumerate(orden)}

    # 1) Mayor volumen monetario => Clientes VIP
    vip_id = int(perfiles["monetario_cop"].idxmax())
    restantes = perfiles.drop(index=vip_id)

    # 2) Mayor recencia (más días inactivos) => En Riesgo / Inactivos
    riesgo_id = int(restantes["recency_dias"].idxmax())
    restantes = restantes.drop(index=riesgo_id)

    # 3) Entre los 2 restantes, mayor frecuencia => Activos Digitales; el otro => Potenciales
    activos_id = int(restantes["frecuencia"].idxmax())
    potenciales_id = int(restantes.drop(index=activos_id).index[0])

    return {
        vip_id: "Clientes VIP",
        activos_id: "Activos Digitales",
        potenciales_id: "Potenciales",
        riesgo_id: "En Riesgo / Inactivos",
    }


def ejecutar_clustering(
    df_rfm: pd.DataFrame,
    optimal_k: int = OPTIMAL_K,
    k_values: range | list[int] = K_RANGE,
    seed: int = SEED,
    guardar_salidas: bool = True,
    ruta_json: Path = RESUMEN_JSON,
    ruta_csv: Path = RFM_CLUSTERS_CSV,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Entrena K-Means, evalúa K=2..8, perfila segmentos y guarda el resumen JSON."""
    X_scaled, _ = preparar_matriz_rfm(df_rfm)
    df_eval = evaluar_rango_k(X_scaled, k_values=k_values, seed=seed)

    modelo_final = KMeans(n_clusters=optimal_k, random_state=seed, n_init=10)
    df_out = df_rfm.copy()
    df_out["cluster_id"] = modelo_final.fit_predict(X_scaled).astype(int)

    silhouette_final = float(silhouette_score(X_scaled, df_out["cluster_id"]))
    mapa_nombres = _nombrar_clusters(df_out, optimal_k)
    df_out["segmento_kmeans"] = df_out["cluster_id"].map(mapa_nombres)

    # Perfilado por segmento
    total_clientes = len(df_out)
    total_monetario = float(df_out["monetario_cop"].sum())
    total_clv = float(df_out["clv_12m_cop"].sum())

    orden_segmentos = [
        "Clientes VIP",
        "Activos Digitales",
        "Potenciales",
        "En Riesgo / Inactivos",
    ]
    segmentos_presentes = [
        s for s in orden_segmentos if s in df_out["segmento_kmeans"].unique()
    ]
    if len(segmentos_presentes) < df_out["segmento_kmeans"].nunique():
        segmentos_presentes = sorted(df_out["segmento_kmeans"].unique().tolist())

    perfiles_lista = []
    for seg in segmentos_presentes:
        sub = df_out[df_out["segmento_kmeans"] == seg]
        n_seg = int(len(sub))
        mon_total_seg = float(sub["monetario_cop"].sum())
        clv_total_seg = float(sub["clv_12m_cop"].sum())
        estrategia = ESTRATEGIAS_SEGMENTO.get(seg, {})

        perfiles_lista.append(
            {
                "segmento": seg,
                "clientes": n_seg,
                "pct_clientes": round(n_seg / total_clientes * 100, 2),
                "recency_promedio_dias": round(float(sub["recency_dias"].mean()), 1),
                "frecuencia_promedio": round(float(sub["frecuencia"].mean()), 1),
                "monetario_promedio_cop": round(float(sub["monetario_cop"].mean()), 0),
                "monetario_total_cop": round(mon_total_seg, 0),
                "pct_monetario": round(mon_total_seg / total_monetario * 100, 2),
                "clv_promedio_cop": round(float(sub["clv_12m_cop"].mean()), 0),
                "clv_total_cop": round(clv_total_seg, 0),
                "pct_clv": round(clv_total_seg / total_clv * 100, 2),
                "productos_promedio": round(float(sub["products_count"].mean()), 2),
                "antiguedad_promedio_meses": round(float(sub["tenure_months"].mean()), 1),
                "objetivo": estrategia.get("objetivo", ""),
                "accion": estrategia.get("accion", ""),
                "canal_sugerido": estrategia.get("canal_sugerido", ""),
            }
        )

    resumen: dict[str, Any] = {
        "entidad": "Banco Caribe Digital (100% sintético)",
        "total_clientes": total_clientes,
        "total_monetario_cop": round(total_monetario, 0),
        "total_clv_12m_cop": round(total_clv, 0),
        "optimal_k": int(optimal_k),
        "inercia_final": round(float(modelo_final.inertia_), 2),
        "silhouette_final": round(silhouette_final, 4),
        "evaluacion_k": df_eval.to_dict(orient="records"),
        "segmentos": perfiles_lista,
    }

    if guardar_salidas:
        asegurar_directorios()
        df_out.to_csv(ruta_csv, index=False, encoding="utf-8")
        with open(ruta_json, "w", encoding="utf-8") as f:
            json.dump(resumen, f, ensure_ascii=False, indent=2)

    return df_out, df_eval, resumen
