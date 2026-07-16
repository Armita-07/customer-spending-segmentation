-- ============================================================
-- Customer Spending Segmentation — SQL Aggregation Layer
-- Run against the SQLite DB built in src/preprocessing.py
-- (table: transactions)
-- ============================================================

-- 1. Total spend, credit, and transaction count per customer
SELECT
    customer_id,
    SUM(CASE WHEN transaction_type = 'debit' THEN amount ELSE 0 END)  AS total_spend,
    SUM(CASE WHEN transaction_type = 'credit' THEN amount ELSE 0 END) AS total_credit,
    COUNT(*)                                                          AS txn_count,
    AVG(CASE WHEN transaction_type = 'debit' THEN amount END)         AS avg_debit_amount
FROM transactions
GROUP BY customer_id;

-- 2. EMI / loan burden per customer
SELECT
    customer_id,
    SUM(CASE WHEN category = 'emi' THEN amount ELSE 0 END) AS emi_spend,
    SUM(CASE WHEN transaction_type = 'debit' THEN amount ELSE 0 END) AS total_spend,
    ROUND(
        SUM(CASE WHEN category = 'emi' THEN amount ELSE 0 END) * 1.0 /
        NULLIF(SUM(CASE WHEN transaction_type = 'debit' THEN amount ELSE 0 END), 0), 3
    ) AS emi_ratio
FROM transactions
GROUP BY customer_id;

-- 3. Discretionary spend ratio (shopping / entertainment / travel / dining)
SELECT
    customer_id,
    SUM(CASE WHEN category IN ('shopping','entertainment','travel','dining') THEN amount ELSE 0 END) AS discretionary_spend,
    SUM(CASE WHEN transaction_type = 'debit' THEN amount ELSE 0 END) AS total_spend
FROM transactions
GROUP BY customer_id;

-- 4. Most recent transaction date per customer (recency)
SELECT
    customer_id,
    MAX(transaction_date) AS last_txn_date
FROM transactions
GROUP BY customer_id;

-- 5. Top 10 highest-spending customers
SELECT
    customer_id,
    SUM(CASE WHEN transaction_type = 'debit' THEN amount ELSE 0 END) AS total_spend
FROM transactions
GROUP BY customer_id
ORDER BY total_spend DESC
LIMIT 10;

-- 6. Category-wise average spend across all customers
SELECT
    category,
    ROUND(AVG(amount), 2) AS avg_amount,
    COUNT(*) AS n_transactions
FROM transactions
WHERE transaction_type = 'debit'
GROUP BY category
ORDER BY avg_amount DESC;
