# Market Basket Analysis & Customer Behavior

A Python data analytics portfolio project exploring online shopping survey responses through data cleaning, exploratory analysis, customer segmentation, recommendation and review analysis, and category association rules.

Originally developed as an Internshala coursework project using a Snapdeal-themed survey brief. This repository is an independent educational project and is not affiliated with Snapdeal.

> **Data provenance:** The original survey CSV was not included in the available coursework files. This version uses a reproducible, entirely synthetic adult survey with 800 rows. All displayed results are demonstrations, not measurements of actual Snapdeal customers. The survey records category selections, not individual transactions or verified purchase baskets.

![Synthetic survey analysis summary](assets/demo_market_basket_summary.png)

## Project objectives

- Clean and standardize shopping survey data, identifying missing values, repeated responses and duplicate headers.
- Explore browsing patterns, shopping frequency, product category selections, and satisfaction.
- Profile customers using transparent behavioral rules and standardized K-Means clustering.
- Examine ordinal ratings and their relationships using Spearman correlation.
- Identify frequently co-selected product categories with support, confidence and lift.

## Notebook workflow

| Notebook | Analysis |
|---|---|
| [01 — Data cleaning](notebooks/01_data_cleaning.ipynb) | Schema validation, cleaning audit, rating and frequency mappings |
| [02 — Descriptive behavior](notebooks/02_descriptive_behavior.ipynb) | Demographics, category popularity, shopping behavior and satisfaction |
| [03 — Customer segmentation](notebooks/03_customer_segmentation.ipynb) | Rule-based profiles, K-Means clustering and silhouette score |
| [04 — Recommendation and review insights](notebooks/04_recommendation_review_insights.ipynb) | Ordinal association and grouped satisfaction |
| [05 — Visualization and reporting](notebooks/05_visualization_reporting.ipynb) | Behavioral charts, correlation heatmap and reporting |
| [06 — Category association rules](notebooks/06_category_association_rules.ipynb) | Binary category matrix and pairwise directional rules |

The first five notebooks revise the original coursework workflow; notebook 06 adds explicit association analysis. Shared analysis functions live in [src/market_basket.py](src/market_basket.py).

## Demo results

| Metric | Synthetic demonstration |
|---|---:|
| Raw survey rows | 800 |
| Cleaned responses | 799 |
| Nonempty category selections | 798 |
| Product categories | 5 |
| Mean shopping satisfaction (1–5) | 3.02 |
| Frequent buyers (rule-based) | 126 |
| Occasional shoppers (rule-based) | 409 |
| Low-satisfaction / at-risk profile (rule-based) | 264 |
| K-Means silhouette score (3 clusters) | 0.409 |
| Directional rules meeting thresholds | 16 |

The strongest positive-lift pair in the simulated data is Beauty and Personal Care → Clothing and Fashion, with 28.32% support, 57.95% confidence and 1.15 lift. These values reflect the synthetic generator's design and do not establish actual customer purchasing patterns.

### Methods

- **Frequency encoding:** purchase frequency is ordered from less than once a month (0) to multiple times a week (4).
- **Segmentation:** descriptive rules distinguish frequent, occasional and low-satisfaction shoppers, and K-Means clusters standardized frequency and satisfaction features (seed 42). The term “at-risk” denotes a low-satisfaction profile, not observed or predicted churn.
- **Ordinal association:** Spearman correlation uses complete valid rating pairs and reports their sample sizes. Correlation does not establish causation.
- **Pairwise association rules:** each nonempty survey response contributes one binary category-selection row. For categories A and B, support = P(A and B), confidence = P(B | A), and lift = confidence / P(B). The notebook uses minimum support 0.03 and minimum confidence 0.25. This is exact pairwise co-selection analysis, not full Apriori mining or transaction-level market basket analysis.

## Getting started

Python 3.12 is recommended. In Windows PowerShell, from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter lab
```

Open the notebooks in numerical order and select **Run All Cells**. They locate the repository from either the root or the notebooks directory and do not depend on a personal drive path.

Regenerate the reproducible demonstration CSV:

```powershell
python scripts/generate_demo_data.py
```

Run the unit tests:

```powershell
python -m unittest discover -s tests -v
```

### Using your own authorized survey

See [data/README.md](data/README.md) for the expected schema. If you have permission to use a compatible survey, keep it in `data/private/SnapDeal.csv` (ignored by Git) and override the input path locally:

```powershell
$env:MARKET_BASKET_DATA_PATH = (Resolve-Path "data/private/SnapDeal.csv").Path
jupyter lab
```

Clear outputs that contain private data before committing notebooks. To switch back to the demo, close your notebook server, run `Remove-Item Env:MARKET_BASKET_DATA_PATH`, and restart it. The original survey is unavailable, so its exact response vocabulary and schema compatibility have not been verified.

## Repository structure

```text
Market-Basket-Analysis/
├── assets/       # Synthetic summary chart
├── data/         # Demo dataset and schema
├── notebooks/    # Six analysis notebooks
├── reports/      # Archived coursework report
├── scripts/      # Synthetic data generator
├── src/          # Shared analysis functions
├── tests/        # Unit tests
├── .gitignore
├── README.md
└── requirements.txt
```

## Tools

Python · pandas · NumPy · scikit-learn · SciPy · Matplotlib · Seaborn · Jupyter

## Original coursework and improvements

The [archived original submission report](reports/original_submission_report.docx) preserves the historical coursework narrative, with an archival disclaimer and an external video link removed. Historical report claims are not independently verified and should not be interpreted as results of this repository.

The revised implementation replaces absolute paths, handles a duplicate recommendation-frequency header, preserves missing and unrecognized ratings rather than assigning zero, orders purchase frequency meaningfully, and splits multi-select categories before analysis. The assignment PDF and original survey are not distributed.

**Validation:** All 34 code cells across the six notebooks were executed sequentially and three unit tests passed against the synthetic CSV. The notebook files were format-validated; a full interactive Jupyter session was not tested. 
