-- Risk by customer segment and age band (CASE WHEN bucketing + JOIN to dimension table).
SELECT c.segment,
       CASE WHEN c.age < 25 THEN '18-24' WHEN c.age < 35 THEN '25-34' WHEN c.age < 50 THEN '35-49'
            WHEN c.age < 60 THEN '50-59' ELSE '60+' END AS age_band,
       COUNT(*) AS txns, SUM(t.is_fraud) AS fraud_txns,
       ROUND(100.0 * AVG(t.is_fraud), 3) AS fraud_rate_pct,
       ROUND(AVG(CASE WHEN t.is_fraud = 1 THEN t.amount_inr END), 0) AS avg_fraud_amount
FROM txn_clean t JOIN customers c USING (customer_id)
GROUP BY 1, 2 ORDER BY 1, 2;
