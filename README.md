# EPL Match Predictor

Machine learning pipeline for Premier League match outcome prediction, combining football-data.co.uk stats with Understat xG data. Includes feature engineering, supervised/RL models, and a walk-forward value-betting backtest.

**Full write-up:** [Can a Machine Learning Model Beat the Bookmaker?](<MEDIUM_URL>) — end-to-end experiment from scraping to +107% ROI backtest.

---

## Results (2024/25 holdout, 380 matches)

| Model | Accuracy | Log Loss |
|---|---|---|
| Logistic Regression | 54.2% | 0.997 |
| XGBoost | 53.7% | 0.991 |
| LSTM supervised | 53.7% | 1.016 |
| Elo | 52.4% | 1.035 |
| LightGBM | 51.8% | **0.987** |
| Understat Forecast | 50.8% | 1.112 |

Walk-forward edge strategy (5 out-of-sample seasons): **+107% ROI, +$25,012** on $100 flat bets.

---

## Data Sources

- **[football-data.co.uk](https://www.football-data.co.uk/)** — match results, shots, corners, closing odds from ~20 bookmakers
- **[Understat](https://understat.com/)** — Expected Goals (xG) per match, scraped via Playwright XHR interception

6 complete seasons (2019/20–2024/25), 2,280 matches, 100% xG join rate.

---

## Project Structure

```
src/
  pipeline/
    merge.py               # Normalise team names, join xG, deduplicate
    features_v2.py         # Engineer 73 scalar features + (N,10,15) sequences
  env/
    match_prediction_env.py  # Gymnasium-compatible RL environment
  evaluation/
    metrics.py             # Accuracy, log loss, Brier score, ROC-AUC
    ablation.py            # Remove-one-group ablation study
    feature_importance.py  # Permutation importance
config/
  team_name_map.json       # Canonical team name mapping across sources
train_supervised.py        # LSTM supervised cross-entropy training
predict.py                 # CLI prediction tool
```

---

## Setup

```bash
pip install -r requirements.txt
playwright install chromium
```

## Usage

### Train models

```bash
python3 train_supervised.py                 # LSTM supervised
python3 -m src.evaluation.metrics           # Evaluate all models
```

### Predict a match

```bash
python3 predict.py --home "Arsenal" --away "Chelsea"
python3 predict.py --home "Man City" --away "Liverpool" --model rl
python3 predict.py --list-teams
```

---

## Key Findings

- **Odds dominate**: `avg_away_prob` and `avg_home_prob` are the top features by permutation importance — the market has already aggregated vast information
- **PPO collapses**: RL adds noise without benefit for static prediction; match outcomes have no sequential dependency to exploit
- **xG helps**: Rolling xG averages improved LR accuracy from 53.4% → 54.2%
- **LightGBM best calibration**: 0.987 log loss — best choice for probability outputs and bet sizing
- **Value over accuracy**: Edge strategy (bet only when model probability > bookmaker implied probability) + Kelly sizing outperforms chasing accuracy

---

## Stack

Python · PyTorch · scikit-learn · XGBoost · LightGBM · Playwright · pandas · Gymnasium
