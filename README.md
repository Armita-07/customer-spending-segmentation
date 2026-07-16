# Customer Spending Pattern Segmentation

Segment bank customers into behavioral groups (High Spenders, Savers, EMI-Heavy, etc.) using **K-Means clustering**, with dimensionality reduction via **PCA** for visualization. Built to demonstrate SQL, pandas, and scikit-learn skills end-to-end.

## Problem Statement
Banks and fintechs want to understand customer behavior for targeted offers, credit risk, and retention. This project clusters customers based on transaction-derived features (spend, savings rate, EMI/loan burden, transaction frequency, etc.) into distinct, interpretable segments.

## Tech Stack
- **Python 3.10+**
- **pandas / numpy** — data wrangling
- **SQLite3** — SQL aggregation layer (simulates a bank transactions DB)
- **scikit-learn** — StandardScaler, KMeans, PCA, silhouette score
- **matplotlib / seaborn** — visualization
- **jupyter** (optional) — exploratory analysis

## Dataset
This project is designed to work with any bank/customer transactions dataset containing columns like `customer_id, transaction_date, amount, category, transaction_type`. Recommended public datasets:
- [Bank Customer Segmentation (Kaggle)](https://www.kaggle.com/datasets/shivamb/bank-customer-segmentation)
- [Credit Card Dataset for Clustering (Kaggle)](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata)

Download your chosen CSV, place it at `data/transactions.csv`, and update the column-mapping section in `src/preprocessing.py` to match its schema.

**No dataset yet?** Run `python src/generate_synthetic_data.py` to generate a realistic synthetic transactions dataset (5,000 customers) so the whole pipeline runs out of the box — useful for demoing the project immediately.

## Project Structure
```
customer-spending-segmentation/
├── data/
│   ├── transactions.csv          # raw data (gitignored — you add this)
│   └── README.md
├── sql/
│   └── customer_queries.sql      # SQL aggregation queries (via sqlite3)
├── src/
│   ├── generate_synthetic_data.py
│   ├── preprocessing.py          # cleaning + SQL aggregation
│   ├── feature_engineering.py    # RFM-style + EMI/savings features
│   ├── clustering.py             # KMeans + elbow + silhouette
│   └── visualize.py              # PCA 2D scatter, cluster profiles
├── notebooks/
│   └── EDA.ipynb                 # exploratory analysis (optional)
├── main.py                       # runs the full pipeline
├── requirements.txt
└── README.md
```

## Features Engineered (per customer)
| Feature | Description |
|---|---|
| `total_spend` | Sum of debit transactions |
| `total_credit` | Sum of income/credit transactions |
| `avg_txn_amount` | Average transaction size |
| `txn_frequency` | Number of transactions |
| `savings_rate` | (credit - spend) / credit |
| `emi_ratio` | EMI/loan-tagged spend as a fraction of total spend |
| `discretionary_ratio` | Shopping/entertainment spend as a fraction of total spend |
| `recency_days` | Days since last transaction |

## How to Run
```bash
# 1. Create environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Generate synthetic data if you don't have a dataset yet
python src/generate_synthetic_data.py

# 4. Run the full pipeline
python main.py
```

This will:
1. Load transactions into SQLite and run SQL aggregation queries
2. Engineer per-customer features
3. Scale features and find optimal `k` via the elbow method + silhouette score
4. Fit K-Means and assign cluster labels
5. Reduce to 2D with PCA and save a cluster scatter plot to `outputs/`
6. Print a human-readable profile of each cluster (e.g. "Cluster 0: High Spenders — high avg_txn_amount, low savings_rate")

## Sample Output

```
Optimal k (silhouette score): 4

Cluster 0 (n=1204): HIGH SPENDERS   — high total_spend, low savings_rate, high discretionary_ratio
Cluster 1 (n=1532): SAVERS          — high savings_rate, low txn_frequency
Cluster 2 (n=987):  EMI-HEAVY       — high emi_ratio, moderate total_spend
Cluster 3 (n=1277): BALANCED        — moderate across all metrics
```

A PCA scatter plot (`outputs/pca_clusters.png`) visualizes the four segments in 2D.

## Possible Extensions
- Swap K-Means for GMM or DBSCAN and compare
- Add a Streamlit dashboard for interactive cluster exploration
- Feed cluster labels into a downstream churn/credit-risk model

## License
MIT
