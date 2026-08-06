# AdSpend AI — Google Ads Budget Optimizer for SMEs

A full-stack Streamlit application that ingests Google Ads campaign export
data, analyzes performance, trains a machine-learning model to understand
what drives ROAS, and recommends an **optimized budget allocation** to
maximize predicted revenue and ROAS.

## Architecture

| Layer     | Technology                                              |
|-----------|-----------------------------------------------------------|
| Frontend  | Streamlit (multi-page UI, Plotly charts)                 |
| Backend   | Python (`ml_engine.py`, `utils.py`)                       |
| ML Model  | scikit-learn `RandomForestRegressor` (ROAS prediction) + `scipy.optimize` (constrained budget allocation) |
| Database  | SQLite (`db.py`) — stores uploads, campaigns, and every optimization run |

## Files

- `app.py` — Streamlit UI: 4 pages (Upload, Dashboard, Optimizer, History)
- `db.py` — SQLite schema + CRUD functions
- `utils.py` — CSV/XLSX ingestion, column mapping, cleaning, KPI engineering, sample-data generator
- `ml_engine.py` — RandomForest training + SLSQP constrained budget optimizer with diminishing-returns simulation
- `sample_google_ads_data.csv` — ready-to-use sample dataset
- `requirements.txt` — Python dependencies

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`. A SQLite file
(`ads_optimizer.db`) is created automatically in the project folder on first run.

## How the ML / optimization works

1. **Input:** any Google Ads-style export with (at minimum) Campaign name,
   Spend/Cost, Impressions, Clicks, Conversions, Revenue/Conversion value.
   Column names are matched flexibly (aliases handled in `utils.py`).
2. **Feature engineering:** CTR, CPC, CPA, conversion rate, and ROAS are
   computed per campaign.
3. **Model training:** a `RandomForestRegressor` learns the relationship
   between a campaign's characteristics (spend, impressions, clicks, CTR,
   CPC, conversion rate) and its ROAS.
4. **Diminishing-returns simulation:** for any hypothetical spend level,
   clicks/impressions/conversions are re-simulated using an elasticity
   exponent (<1), reflecting how ad auctions yield sub-linear returns to
   scale.
5. **Optimization:** `scipy.optimize.minimize` (SLSQP) reallocates a total
   budget across all campaigns to maximize total predicted revenue, subject
   to per-campaign floor/ceiling constraints (30%–300% of current spend by
   default) so recommendations stay realistic rather than "winner take all."
6. **Output:** a per-campaign recommended spend, predicted ROAS/revenue, and
   an Increase/Decrease/Maintain action label — downloadable as CSV and
   persisted to the database.

## Data columns accepted (aliases)

| Canonical field | Accepted header examples |
|---|---|
| campaign_name | Campaign, Campaign Name |
| spend | Cost, Spend, Amount Spent, Cost (INR/USD), Budget Spent |
| impressions | Impressions, Impr. |
| clicks | Clicks |
| conversions | Conversions, Conv., Conversions (All) |
| revenue | Revenue, Conv. Value, Sales, Value |

## Notes

- This is a self-contained demo/portfolio project. The model is retrained
  fresh from whatever data is uploaded (no external data dependency), so
  predictions improve as more, cleaner campaign rows are provided.
- Every upload and every optimization run is stored in SQLite, so past
  results can be reviewed in the **History** page.
