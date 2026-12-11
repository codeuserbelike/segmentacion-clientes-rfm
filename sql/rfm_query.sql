-- ============================================================================
-- Cálculo de Segmentación RFM y CLV en SQL (Compatible con PostgreSQL / SQLite)
-- Banco Caribe Digital (Dataset 100% sintético)
-- ============================================================================
-- Notas de portabilidad:
--   * En SQLite, la diferencia de días se calcula con julianday().
--   * En PostgreSQL, reemplazar `CAST(julianday(...) - julianday(...) AS INTEGER)`
--     por `(DATE '2026-01-01' - MAX(CAST(t.tx_date AS DATE)))`.
-- ============================================================================

WITH rfm_base AS (
    SELECT
        c.customer_id,
        c.city,
        c.age,
        c.tenure_months,
        c.products_count,
        c.digital_channel,
        CAST(julianday('2026-01-01') - julianday(MAX(t.tx_date)) AS INTEGER) AS recency_dias,
        COUNT(t.tx_id) AS frecuencia,
        ROUND(SUM(t.amount_cop), 2) AS monetario_cop,
        ROUND(AVG(t.amount_cop), 2) AS ticket_promedio_cop
    FROM clientes c
    INNER JOIN transacciones t
        ON c.customer_id = t.customer_id
    GROUP BY
        c.customer_id,
        c.city,
        c.age,
        c.tenure_months,
        c.products_count,
        c.digital_channel
),
rfm_scores AS (
    SELECT
        *,
        -- Recency: menor cantidad de días desde la última compra => mejor puntaje (5)
        NTILE(5) OVER (ORDER BY recency_dias DESC) AS r_score,
        -- Frequency: mayor cantidad de transacciones => mejor puntaje (5)
        NTILE(5) OVER (ORDER BY frecuencia ASC) AS f_score,
        -- Monetary: mayor monto acumulado => mejor puntaje (5)
        NTILE(5) OVER (ORDER BY monetario_cop ASC) AS m_score
    FROM rfm_base
),
rfm_segmentado AS (
    SELECT
        *,
        (r_score + f_score + m_score) AS rfm_score,
        CAST(r_score AS TEXT) || CAST(f_score AS TEXT) || CAST(m_score AS TEXT) AS rfm_codigo,
        CASE
            WHEN r_score >= 4 AND f_score >= 4 AND m_score >= 4 THEN 'Campeones'
            WHEN r_score >= 3 AND f_score >= 4 THEN 'Leales'
            WHEN r_score >= 4 AND f_score BETWEEN 2 AND 3 THEN 'Potenciales'
            WHEN r_score <= 2 AND (f_score >= 3 OR m_score >= 3) THEN 'En Riesgo'
            WHEN r_score <= 2 AND f_score <= 2 THEN 'Hibernando'
            ELSE 'Regulares'
        END AS segmento_rfm
    FROM rfm_scores
)
SELECT
    customer_id,
    city,
    age,
    tenure_months,
    products_count,
    digital_channel,
    recency_dias,
    frecuencia,
    monetario_cop,
    ticket_promedio_cop,
    r_score,
    f_score,
    m_score,
    rfm_score,
    rfm_codigo,
    segmento_rfm
FROM rfm_segmentado
ORDER BY monetario_cop DESC;
