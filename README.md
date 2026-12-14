# Segmentación de Clientes Bancarios: RFM + K-Means + CLV

[![CI](https://github.com/codeuserbelike/segmentacion-clientes-rfm/actions/workflows/ci.yml/badge.svg)](https://github.com/codeuserbelike/segmentacion-clientes-rfm/actions/workflows/ci.yml)

Proyecto de **Analítica de Datos y Machine Learning No Supervisado** enfocado en banca digital (*Banco Caribe Digital* — entidad ficticia con datos 100% sintéticos). Combina análisis **RFM (Recency, Frequency, Monetary)** en Python y SQL, **clustering con K-Means** y estimación de **Customer Lifetime Value (CLV) a 12 meses** para diseñar estrategias accionables de retención, cross-selling y reactivación.

> **Nota sobre los datos:** Todo el conjunto de datos (`5,000` clientes y `84,454` transacciones en un horizonte de 12 meses) es **100% sintético** y reproducible (`SEED = 42`). No utiliza información real ni marca de ninguna entidad financiera.

---

## Problema de Negocio

Los equipos comerciales y de CRM en banca suelen enviar campañas genéricas a toda la base de clientes, lo que desperdicia presupuesto de marketing y genera fatiga en los usuarios. El objetivo de este proyecto es responder cuatro preguntas clave:

1. **¿Qué perfiles de comportamiento existen** en la cartera transaccional de los últimos 12 meses?
2. **¿Cómo se concentra el valor** (principio de Pareto) y el **CLV proyectado** entre los distintos grupos?
3. **¿Qué clientes presentan señales tempranas de fuga (churn)** o inactividad prolongada?
4. **¿Qué acción comercial y canal** conviene priorizar para cada segmento?

---

## Enfoque Metodológico

1. **RFM (Recency, Frequency, Monetary):**
   - **Recency (`recency_dias`):** días transcurridos desde la última transacción hasta la fecha de corte (`2026-01-01`).
   - **Frequency (`frecuencia`):** total de transacciones en los últimos 12 meses.
   - **Monetary (`monetario_cop`):** monto acumulado en pesos colombianos (COP).
   - Se asignan puntajes quintiles `1–5` tanto en Python (`src/rfm.py`) como en SQL mediante CTEs y funciones de ventana `NTILE(5)` (`sql/rfm_query.sql`).
2. **CLV Simplificado a 12 Meses (`clv_12m_cop`):**
   - $\text{CLV}_{12m} = \text{Monetario Anual} \times \text{Margen Bancario (18\%)} \times \text{Prob. Retención}$
   - donde $\text{Prob. Retención} = \text{clip}\left(e^{-\text{Recency}/180},\ 0.15,\ 0.95\right)$ penaliza la inactividad prolongada.
3. **Clustering K-Means (`src/clustering.py`):**
   - Transformación `log1p` para corregir la fuerte asimetría positiva de variables monetarias y de frecuencia, seguida de estandarización Z-score (`StandardScaler`).
   - Evaluación de `K = 2..8` con **Método del Codo (Inercia)** y **Coeficiente de Silueta**, seleccionando **`K = 4`** (`Silhouette = 0.6419`, máximo global del rango evaluado).

---

## Arquitectura del Pipeline

```mermaid
flowchart LR
    A["generate_data.py<br/>5,000 clientes<br/>84,454 transacciones"] --> B["rfm.py & rfm_query.sql<br/>Métricas RFM, NTILE(5)<br/>y CLV 12m"]
    B --> C["clustering.py<br/>log1p + StandardScaler<br/>K-Means (K = 4)"]
    C --> D["charts.py<br/>4 gráficos PNG<br/>en docs/img/"]
    C --> E["report.py<br/>Excel ejecutivo<br/>openpyxl (3 hojas)"]
    C --> F["reports/<br/>resumen_segmentacion.json"]
```

---

## Stack Tecnológico

- **Lenguaje:** Python 3.14
- **Datos y SQL:** `pandas`, `numpy`, `sqlite3` / PostgreSQL (`CTEs`, `NTILE(5)`)
- **Machine Learning:** `scikit-learn` (`StandardScaler`, `KMeans`, `silhouette_score`)
- **Visualización y Dashboard:** `matplotlib`, `seaborn`, `streamlit`
- **Reportería Automatizada:** `openpyxl` (formato condicional, autofiltros y 3 hojas ejecutivas)
- **Calidad y CI:** `pytest` + GitHub Actions (`.github/workflows/ci.yml`)

---

## Cómo Ejecutarlo

```bash
# 1. Crear y activar entorno virtual
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Ejecutar el pipeline completo (genera datos, RFM, clusters, gráficos y Excel)
python main.py

# 4. Ejecutar pruebas unitarias
python -m pytest -v
```

---

## Dashboard interactivo (Streamlit)

El repositorio incluye una aplicación interactiva en **`app/dashboard.py`** que ejecuta el pipeline determinista (`SEED = 42`) en memoria con caché (`@st.cache_data`), por lo que puede lanzarse inmediatamente tras clonar el proyecto:

```bash
streamlit run app/dashboard.py
```

Características principales del explorador:
- **Filtros dinámicos** por segmento K-Means y ciudad en la barra lateral.
- **5 KPIs ejecutivos** (clientes seleccionados, volumen total, CLV promedio 12m, Recency promedio y ROI estimado).
- **3 pestañas interactivas:** Perfil de Segmentos y Pareto, Mapa RFM Interactivo (Recency vs. Monetary/Frequency e histogramas) y **Simulador de ROI de Campaña** junto con la tabla del Top 50 clientes filtrable por segmento.

---

## Resultados Principales

El volumen transaccional total analizado asciende a **\$29,395 millones COP** (`$29.4B COP`), con un CLV proyectado a 12 meses de **\$4,789 millones COP** (`$4.79B COP`) y un **Silhouette Score de `0.6419`** para `K = 4`.

| Segmento | Clientes | % Clientes | Recency Prom. | Frecuencia Prom. | Monetario Prom. (COP) | % Valor Total | CLV 12m Prom. (COP) | % CLV Total |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Clientes VIP** | 705 | 14.1% | 8.6 días | 42.9 tx | \$28,022,465 | **67.2%** | \$4,748,012 | **69.9%** |
| **Activos Digitales** | 1,625 | 32.5% | 14.2 días | 23.0 tx | \$4,108,640 | 22.7% | \$679,541 | 23.1% |
| **Potenciales** | 1,485 | 29.7% | 72.1 días | 9.0 tx | \$1,793,056 | 9.1% | \$217,639 | 6.8% |
| **En Riesgo / Inactivos** | 1,185 | 23.7% | 242.5 días | 3.0 tx | \$253,387 | 1.0% | \$12,402 | 0.3% |

**Hallazgo clave (Efecto Pareto):** El **14.1%** de los clientes (*Clientes VIP*) concentra el **67.2%** del volumen transaccional y el **69.9%** del CLV proyectado. Sumados a *Activos Digitales*, el **46.6%** de la base genera el **89.9%** del valor total.

### 1. Distribución de Métricas RFM
![Distribución de Métricas RFM](docs/img/01_distribucion_rfm.png)

### 2. Selección de K Óptimo (Codo y Silueta)
![Método del Codo y Silueta](docs/img/02_codo_y_silueta.png)

### 3. Mapa de Clusters RFM y Participación
![Clusters RFM](docs/img/03_clusters_rfm.png)

### 4. Concentración de Valor y CLV por Segmento
![Valor y CLV por Segmento](docs/img/04_valor_por_segmento.png)

---

## Estrategias Comerciales Recomendadas

| Segmento | Objetivo Estratégico | Acción Recomendada | Canal Sugerido |
| :--- | :--- | :--- | :--- |
| **Clientes VIP** | Retención y crecimiento de saldo | Banca preferencial, asesor dedicado, tasas preferenciales en CDT y cashback premium. | Asesor dedicado + App Móvil |
| **Activos Digitales** | Cross-selling y profundización | Ofertas preaprobadas en App (tarjeta de crédito, fondos de inversión, seguros digitales). | Push App + Email |
| **Potenciales** | Crear hábito transaccional | Campañas de activación de pagos recurrentes (servicios, PSE) y bonos por uso mensual. | Email + WhatsApp Banking |
| **En Riesgo / Inactivos** | Reactivación y prevención de churn | Campaña *win-back* sin cuota de manejo por 3 meses y encuesta rápida de satisfacción. | SMS + WhatsApp + Llamada |

---

## Estructura del Proyecto

```text
segmentacion-clientes-rfm/
├── .github/workflows/ci.yml          # Pipeline CI con pytest en Python 3.14
├── app/
│   └── dashboard.py                  # Dashboard interactivo Streamlit (RFM + Simulador ROI)
├── docs/img/                         # 4 gráficos PNG de alta resolución
├── notebooks/
│   └── 01_segmentacion_rfm_kmeans.ipynb  # Notebook ejecutado paso a paso (EDA -> K-Means)
├── reports/
│   └── resumen_segmentacion.json     # Métricas y perfiles exportados en JSON
├── sql/
│   └── rfm_query.sql                 # Consulta SQL (CTEs + NTILE(5))
├── src/
│   ├── config.py                     # Rutas, SEED=42, parámetros y estrategias
│   ├── generate_data.py              # Generador sintético (Banco Caribe Digital)
│   ├── rfm.py                        # Cálculo de RFM, quintiles y CLV 12m
│   ├── clustering.py                 # log1p, StandardScaler, K-Means y perfilado
│   ├── charts.py                     # Generación de los 4 gráficos PNG
│   └── report.py                     # Reporte Excel automatizado (openpyxl)
├── tests/
│   └── test_segmentacion.py          # 7 pruebas unitarias con pytest
├── main.py                           # Orquestador único del pipeline
├── requirements.txt                  # Dependencias fijadas multiplataforma
├── GUIA_APRENDIZAJE.md               # Guía de estudio y preparación para entrevistas
└── README.md
```

---

## Autor

**Orlando Mo Chen** — Estudiante de Ingeniería de Sistemas, Universidad de Cartagena.
Proyecto desarrollado como parte del portafolio de Analítica de Datos y Machine Learning aplicado al sector financiero.
