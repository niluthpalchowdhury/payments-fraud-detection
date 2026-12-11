-- WINDOW FUNCTION: for each transaction, how many txns did the same customer make in the preceding hour?
-- RANGE frame over epoch seconds = a true rolling time window (what real-time fraud engines compute).
-- Then: how much more likely is fraud when velocity is high?
WITH ev AS (
  SELECT txn_id, customer_id, is_fraud, amount_inr,
         CAST(strftime('%s', txn_ts) AS INTEGER) AS ts
  FROM txn_clean WHERE customer_id < 'C000800'
), v AS (
  SELECT *, COUNT(*) OVER (PARTITION BY customer_id ORDER BY ts
                           RANGE BETWEEN 3600 PRECEDING AND 1 PRECEDING) AS txns_prev_1h
  FROM ev
)
SELECT CASE WHEN txns_prev_1h = 0 THEN '0' WHEN txns_prev_1h = 1 THEN '1' WHEN txns_prev_1h <= 3 THEN '2-3' ELSE '4+' END AS prior_txns_1h,
       COUNT(*) AS txns, SUM(is_fraud) AS fraud_txns, ROUND(100.0 * AVG(is_fraud), 2) AS fraud_rate_pct
FROM v GROUP BY 1 ORDER BY MIN(txns_prev_1h);
