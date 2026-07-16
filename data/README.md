# Data Directory

Place your transactions CSV here as `transactions.csv`.

Expected columns (rename in `src/preprocessing.py` if yours differ):

| column | type | description |
|---|---|---|
| customer_id | str/int | unique customer identifier |
| transaction_date | date | date of transaction |
| amount | float | transaction amount (positive) |
| transaction_type | str | 'debit' or 'credit' |
| category | str | e.g. 'shopping', 'emi', 'rent', 'groceries', 'salary' |

Recommended sources:
- https://www.kaggle.com/datasets/shivamb/bank-customer-segmentation
- https://www.kaggle.com/datasets/arjunbhasin2013/ccdata

No dataset? Run `python src/generate_synthetic_data.py` from the project root to create one automatically.
