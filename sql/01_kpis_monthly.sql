-- KPI trend: volume, fraud rate in basis points (1 bp = 0.01%), and money lost. Fraud teams report in bps.
SELECT substr(txn_ts, 1, 7)                                   AS month,
       COUNT(*)                                               AS txns,
       SUM(is_fraud)                                          AS fraud_txns,
       ROUND(10000.0 * SUM(is_fraud) / COUNT(*), 1)           AS fraud_bps,
       ROUND(SUM(amount_inr) / 1e6, 1)                        AS gmv_mn_inr,
       ROUND(SUM(CASE WHEN is_fraud = 1 THEN amount_inr END) / 1e6, 2) AS fraud_loss_mn_inr,
       ROUND(10000.0 * SUM(CASE WHEN is_fraud = 1 THEN amount_inr END) / SUM(amount_inr), 1) AS fraud_value_bps
FROM txn_clean
GROUP BY 1
ORDER BY 1;
