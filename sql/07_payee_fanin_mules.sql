-- Mule-account hunting: P2P payees who received money from MANY different customers who had never paid them before.
-- Fan-in of first-time payers is a classic graph-style signal, computed here with plain SQL.
WITH first_pay AS (
  SELECT customer_id, merchant_id, MIN(txn_ts) AS first_ts, MAX(is_fraud) AS any_fraud
  FROM txn_clean WHERE category = 'p2p_transfer' GROUP BY customer_id, merchant_id
)
SELECT merchant_id, COUNT(*) AS distinct_first_time_payers,
       SUM(any_fraud) AS payers_flagged_fraud,
       ROUND(100.0 * SUM(any_fraud) / COUNT(*), 1) AS pct_payers_fraud
FROM first_pay GROUP BY merchant_id
HAVING distinct_first_time_payers >= 8
ORDER BY pct_payers_fraud DESC, distinct_first_time_payers DESC LIMIT 15;
