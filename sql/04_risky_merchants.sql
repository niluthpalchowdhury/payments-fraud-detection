-- Merchants ranked by fraud count, with a minimum-volume filter so we don't chase 1-of-3 flukes.
SELECT t.merchant_id, m.category, m.city, m.risk_tier,
       COUNT(*) AS txns, SUM(t.is_fraud) AS fraud_txns,
       ROUND(100.0 * AVG(t.is_fraud), 2) AS fraud_rate_pct,
       ROUND(SUM(CASE WHEN t.is_fraud = 1 THEN t.amount_inr END), 0) AS fraud_amount
FROM txn_clean t JOIN merchants m USING (merchant_id)
GROUP BY t.merchant_id
HAVING txns >= 100 AND fraud_txns >= 5
ORDER BY fraud_rate_pct DESC
LIMIT 15;
