# Guía de Aprendizaje y Preparación para Entrevistas

Esta guía está diseñada para que **Orlando Mo Chen** domine de principio a fin el proyecto **`segmentacion-clientes-rfm`** y pueda explicarlo con seguridad en entrevistas técnicas de analítica de datos, ciencia de datos o ingeniería de software en el sector bancario.

---

## 1. Recorrido Archivo por Archivo

| Archivo | Qué hace y por qué existe |
| :--- | :--- |
| `src/config.py` | Centraliza rutas, la semilla `SEED = 42`, parámetros de negocio (`MARGEN_BANCARIO = 0.18`, `OPTIMAL_K = 4`), ciudades colombianas y estrategias comerciales. Evita "números mágicos" dispersos por el código. |
| `src/generate_data.py` | Genera el dataset 100% sintético de *Banco Caribe Digital* (`5,000` clientes y `84,454` transacciones en 12 meses). Usa `np.random.default_rng(SEED)` y simula 4 comportamientos realistas sin revelar la etiqueta al modelo. |
| `sql/rfm_query.sql` | Demuestra cómo calcular RFM directamente en base de datos usando **CTEs (`WITH`)** y funciones de ventana **`NTILE(5) OVER (ORDER BY ...)`**. Está validado automáticamente con SQLite en las pruebas unitarias. |
| `src/rfm.py` | Implementa en `pandas` el cálculo de `recency_dias`, `frecuencia`, `monetario_cop`, puntajes quintiles `1–5`, segmento de negocio basado en reglas y el **CLV a 12 meses**. |
| `src/clustering.py` | Aplica `log1p` + `StandardScaler`, evalúa `K = 2..8` (Inercia y Silueta), ajusta `KMeans(n_clusters=4)`, etiqueta los clusters de forma determinista según su perfil económico y exporta `reports/resumen_segmentacion.json`. |
| `src/charts.py` | Genera 4 gráficos PNG de alta resolución (180 DPI) en `docs/img/` usando el backend `Agg` (permite ejecutar sin entorno gráfico en servidores/CI). |
| `src/report.py` | Construye el libro Excel `output/reporte_segmentacion_rfm.xlsx` con `openpyxl` (3 hojas: Resumen por Segmento, Top 100 Clientes por CLV y Estrategias Comerciales, con escalas de color y autofiltro). |
| `main.py` | Punto de entrada único que ejecuta todo el flujo de extremo a extremo (`generate -> rfm -> clustering -> charts -> report`). |
| `notebooks/01_segmentacion_rfm_kmeans.ipynb` | Versión narrativa e interactiva del análisis (EDA, RFM, Codo/Silueta, perfiles y acciones) con todas las celdas ejecutadas. |
| `tests/test_segmentacion.py` | 5 pruebas con `pytest` que verifican esquema de datos, rangos RFM/CLV, calidad de clustering (`Silhouette > 0.30`), ejecución real de `sql/rfm_query.sql` en SQLite y creación del Excel. |

---

## 2. Conceptos Clave Explicados en Sencillo

### ¿Qué es el análisis RFM?
Es un marco clásico de analítica de clientes que resume el comportamiento histórico en 3 dimensiones:
- **Recency (R):** ¿Hace cuántos días hizo su última transacción? *Menor es mejor* (cliente más "caliente").
- **Frequency (F):** ¿Cuántas transacciones hizo en el periodo? *Mayor es mejor* (mayor hábito).
- **Monetary (M):** ¿Cuánto dinero movió en total? *Mayor es mejor* (mayor valor).

### ¿Cómo funciona `NTILE(5)` en SQL?
`NTILE(5)` es una **función de ventana** que divide todos los registros ordenados en **5 grupos de igual tamaño (quintiles)** numerados del `1` al `5`:
- Para **Recency**, ordenamos `DESC` (`NTILE(5) OVER (ORDER BY recency_dias DESC)`), así los clientes con *más* días inactivos reciben `1` y los más recientes reciben `5`.
- Para **Frequency** y **Monetary**, ordenamos `ASC`, así los mayores valores reciben `5`.

### ¿Por qué aplicamos `log1p` y `StandardScaler` antes de K-Means?
1. **`log1p(x) = ln(1 + x)`:** Las variables financieras (como `monetario_cop`) tienen **asimetría positiva extrema** (pocos clientes mueven \$30M+ y muchos mueven \$200k). El logaritmo comprime la cola derecha para que los valores extremos no dominen los centroides.
2. **`StandardScaler` (Z-score):** K-Means usa **distancia euclidiana**. Sin escalar, `monetario_cop` (en millones de COP) aplastaría por completo a `frecuencia` (entre 1 y 52) y `recency_dias` (entre 1 y 335). Estandarizar pone las 3 variables con media `0` y desviación estándar `1`.

### Método del Codo (Inercia) vs. Coeficiente de Silueta
- **Inercia (WCSS):** Suma de distancias al cuadrado de cada punto a su centroide. Siempre baja al aumentar `K`. Buscamos el "codo" donde agregar otro cluster deja de reducir mucho la inercia. En este proyecto: `4,743 (K=2) -> 2,217 (K=3) -> 1,175 (K=4) -> 874 (K=5)`.
- **Silhouette Score (entre -1 y 1):** Mide qué tan cerca está cada cliente de su propio cluster comparado con el cluster vecino más cercano. Valores `> 0.50` indican clusters bien separados. En este proyecto, **`K = 4` alcanza el máximo global: `0.6419`**.

### K-Means (No Supervisado) vs. Machine Learning Supervisado
- **Supervisado** (ej. predicción de fraude o default): Tenemos una variable objetivo conocida `y` (0 o 1) y entrenamos para predecirla.
- **No Supervisado** (K-Means): **No existe etiqueta previa `y`**. El algoritmo descubre estructura oculta agrupando clientes similares. Luego, el analista interpreta cada cluster y le da un nombre de negocio.

### ¿Cómo calculamos el CLV (Customer Lifetime Value)?
El CLV estima cuánto valor neto aportará un cliente en el futuro. Aquí usamos una fórmula transparente a 12 meses:
$$\text{CLV}_{12m} = \text{Monetario Anual} \times 0.18 \times \text{clip}\left(e^{-\text{Recency}/180},\ 0.15,\ 0.95\right)$$
- `0.18` representa un margen bancario neto estimado sobre el volumen transaccional (comisiones, intercambio y spread).
- El factor exponencial refleja que un cliente que transaccionó ayer tiene alta probabilidad de seguir activo (~95%), mientras que uno inactivo hace 240 días tiene mucha menor probabilidad (~26%).

---

## 3. Preguntas Típicas de Entrevista (con Respuestas Basadas en Tus Números)

1. **¿Por qué combinar RFM con K-Means si ya tienes segmentos por reglas RFM?**
   *Respuesta:* Las reglas RFM (`r_score >= 4`, etc.) dependen de cortes rígidos y generan muchas combinaciones posibles (`5×5×5 = 125` códigos). K-Means agrupa de forma continua y basada en datos en 4 perfiles claros (`Silhouette = 0.6419`), mucho más fáciles de operar para los equipos de marketing y CRM.

2. **¿Qué pasaría si ejecutas K-Means sin `StandardScaler` ni `log1p`?**
   *Respuesta:* `monetario_cop` (rango de \$100k a \$40M+) dominaría la distancia euclidiana y el algoritmo ignoraría `recency_dias` y `frecuencia`. Además, los clientes con montos muy altos formarían micro-clusters aislados por la asimetría.

3. **¿Cómo elegiste `K = 4` y no `K = 3` o `K = 5`?**
   *Respuesta:* Evalué `K = 2..8`. La inercia muestra un quiebre claro en `K = 4` (cae de `2,216.7` en `K = 3` a `1,175.2` en `K = 4`, y luego la mejora se aplana en `874.2`), y simultáneamente el **Silhouette Score alcanza su pico máximo en `K = 4` (`0.6419` vs `0.6013` en `K=3` y `0.6190` en `K=5`)**. Además, 4 segmentos coinciden con una estructura accionable para campañas.

4. **¿Cuál fue el insight de negocio más importante del proyecto?**
   *Respuesta:* Un marcado efecto Pareto: los **705 Clientes VIP (14.1%)** generan el **67.2% del volumen transaccional** (\$19.76B COP de \$29.40B COP) y el **69.9% del CLV proyectado** (\$4.75M COP promedio por cliente). Por otro lado, hay **1,185 clientes En Riesgo / Inactivos (23.7%)** con 242.5 días promedio sin transaccionar.

5. **¿Por qué los nombres de tus clusters no cambian aunque K-Means asigne IDs arbitrarios (0, 1, 2, 3)?**
   *Respuesta:* En `src/clustering.py` implementé `_nombrar_clusters()`, que mapea los `cluster_id` dinámicamente según sus medias: el de mayor `monetario_cop` es *Clientes VIP*, el de mayor `recency_dias` es *En Riesgo / Inactivos*, y entre los dos restantes el de mayor `frecuencia` es *Activos Digitales*. Así la salida es determinista y segura para producción.

6. **¿Qué limitaciones tiene K-Means en un banco real?**
   *Respuesta:* Asume clusters aproximadamente esféricos y de varianza similar, es sensible a outliers extremos y requiere definir `K` de antemano. Si los datos tuvieran formas irregulares o mucho ruido, evaluaría **GMM (Gaussian Mixture Models)**, **DBSCAN/HDBSCAN** o clustering jerárquico.

7. **¿Cómo escalarías este pipeline para 10 millones de clientes en producción?**
   *Respuesta:* El cálculo RFM se movería a SQL/Spark sobre el Data Warehouse (como muestra `sql/rfm_query.sql`), reemplazaría `KMeans` estándar por `MiniBatchKMeans` o Spark MLlib, versionaría los modelos y automatizaría la ejecución mensual con Airflow/Databricks conectando las etiquetas directamente al CRM.

8. **¿Qué diferencia hay entre `NTILE(5)` en SQL y `pd.qcut()` en pandas cuando hay empates?**
   *Respuesta:* En `pandas`, `pd.qcut()` puede fallar si muchos clientes tienen exactamente la misma frecuencia (ej. 1 transacción). Por eso primero aplico `.rank(method="first")` antes de `pd.qcut(..., q=5)`, replicando el comportamiento exacto y sin errores de `NTILE(5)` en SQL.

9. **¿Cómo medirías el éxito de las campañas basadas en esta segmentación?**
   *Respuesta:* Con un **experimento A/B (grupo de tratamiento vs. grupo de control)** por segmento: por ejemplo, en *En Riesgo / Inactivos* mediría la tasa de reactivación a 60 días y el ROI neto de la campaña *win-back* frente al grupo control; en *Activos Digitales*, la tasa de conversión de cross-selling en la App.

10. **¿Qué pruebas automatizadas incluiste y por qué?**
    *Respuesta:* Incluí 5 pruebas con `pytest` (ejecutadas en GitHub Actions) que validan integridad del esquema, rangos válidos de RFM/CLV, calidad del clustering (`Silhouette > 0.30`), ejecución real de la consulta SQL en SQLite y generación del reporte Excel con sus 3 hojas. Esto garantiza que cambios futuros no rompan el pipeline.
