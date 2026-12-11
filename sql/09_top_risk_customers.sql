-- RANK() window over aggregated per-customer fraud exposure: who are the most-targeted customers?
WITH per_cust AS (
  SELECT customer_id, COUNT(*) AS txns, SUM(is_fraud) AS fraud_txns,
         SUM(CASE WHEN is_fraud = 1 THEN amount_inr ELSE 0 END) AS fraud_amount
  FROM txn_clean GROUP BY customer_id HAVING fraud_txns > 0
)
SELECT p.*, c.segment, c.age, c.city,
       RANK() OVER (ORDER BY fraud_amount DESC) AS loss_rank
FROM per_cust p JOIN customers c USING (customer_id)
ORDER BY loss_rank LIMIT 10;
