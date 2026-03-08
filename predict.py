"""
US-012: CLI prediction tool for EPL match outcome probabilities.

Usage:
    python3 predict.py --home "Arsenal" --away "Chelsea"
    python3 predict.py --home "Arsenal" --away "Chelsea" --date "2025-03-15"
    python3 predict.py --home "Man City" --away "Liverpool" --model rl
    python3 predict.py --list-teams
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

FEATURES_PATH = Path("data/processed/features.csv")
LABELS_PATH = Path("data/processed/labels.csv")
SCALER_PATH = Path("data/processed/scaler.pkl")
LR_MODEL_PATH = Path("results/baselines/logistic_regression.pkl")
RL_MODEL_PATH = Path("models/final_model.pt")
TEAM_MAP_PATH = Path("config/team_name_map.json")

META_COLS = ["match_id", "date", "season", "home", "away"]
OUTCOME_LABELS = ["Home Win", "Draw", "Away Win"]


def load_team_map() -> dict:
    raw = json.loads(TEAM_MAP_PATH.read_text())
    return {k: v for k, v in raw.items() if not k.startswith("_")}


def normalize_team(name: str, team_map: dict) -> str:
    return team_map.get(name, name)


def closest_team(name: str, known_teams: list[str]) -> str:
    """Return the closest team name by character overlap."""
    name_lower = name.lower()
    scores = [(t, sum(c in name_lower for c in t.lower()) / max(len(t), 1)) for t in known_teams]
    return max(scores, key=lambda x: x[1])[0]


def get_latest_features(home: str, away: str, features_df: pd.DataFrame) -> np.ndarray | None:
    """
    Look up the most recent match between home and away in the feature dataset
    to use as a feature template. If no direct match exists, use the most
    recent home and away features separately and combine.
    """
    feat_cols = [c for c in features_df.columns if c not in META_COLS]

    # Try to find a direct H2H match (most recent)
    direct = features_df[
        (features_df["home"] == home) & (features_df["away"] == away)
    ]
    if len(direct) > 0:
        return direct.iloc[-1][feat_cols].values.astype(np.float32)

    # Build from the most recent home features + most recent away features
    home_rows = features_df[features_df["home"] == home]
    away_rows = features_df[features_df["away"] == away]

    if len(home_rows) == 0 or len(away_rows) == 0:
        return None

    # Take latest home features for home team, latest away features for away team
    home_feat = home_rows.iloc[-1][feat_cols].values.astype(np.float32)
    away_feat = away_rows.iloc[-1][feat_cols].values.astype(np.float32)

    # Merge: use home_form_* from home's latest home match,
    #        away_form_* from away's latest away match,
    #        h2h features set to neutral (0 = mean after scaling)
    combined = home_feat.copy()
    away_form_cols = [i for i, c in enumerate(feat_cols) if c.startswith("away_form")]
    for idx in away_form_cols:
        combined[idx] = away_feat[idx]

    # H2H set to zero (neutral after scaling)
    h2h_cols = [i for i, c in enumerate(feat_cols) if c.startswith("h2h")]
    for idx in h2h_cols:
        combined[idx] = 0.0

    return combined


def predict_lr(features: np.ndarray) -> np.ndarray:
    model = joblib.load(LR_MODEL_PATH)
    x = np.nan_to_num(features, nan=0.0).reshape(1, -1)
    return model.predict_proba(x)[0]


def predict_rl(features: np.ndarray) -> np.ndarray:
    import torch
    from src.models.rl_agent import PPOTrainer

    features_df = pd.read_csv(FEATURES_PATH, parse_dates=["date"])
    feat_cols = [c for c in features_df.columns if c not in META_COLS]
    n_features = len(feat_cols)

    trainer = PPOTrainer(n_features=n_features, hidden_sizes=(256, 128, 64))
    trainer.load(RL_MODEL_PATH)
    return trainer.predict_proba(np.nan_to_num(features, nan=0.0))


def print_prediction(home: str, away: str, probs: np.ndarray, model_name: str):
    print()
    print("=" * 50)
    print(f"  {home:20s}  vs  {away}")
    print(f"  Model: {model_name}")
    print("=" * 50)
    print(f"  {'Home Win':12s}  {probs[0]*100:5.1f}%  {'█' * int(probs[0]*30)}")
    print(f"  {'Draw':12s}  {probs[1]*100:5.1f}%  {'█' * int(probs[1]*30)}")
    print(f"  {'Away Win':12s}  {probs[2]*100:5.1f}%  {'█' * int(probs[2]*30)}")
    print("=" * 50)
    prediction = OUTCOME_LABELS[int(np.argmax(probs))]
    confidence = float(np.max(probs))
    print(f"  Prediction: {prediction}  ({confidence*100:.1f}% confidence)")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="EPL match outcome predictor",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 predict.py --home "Arsenal" --away "Chelsea"
  python3 predict.py --home "Man City" --away "Liverpool" --model rl
  python3 predict.py --list-teams
        """,
    )
    parser.add_argument("--home", type=str, help="Home team name")
    parser.add_argument("--away", type=str, help="Away team name")
    parser.add_argument("--date", type=str, default=None,
                        help="Match date (YYYY-MM-DD) — not used for prediction, for reference only")
    parser.add_argument("--model", choices=["lr", "rl"], default="lr",
                        help="Model to use: lr=logistic regression (default), rl=PPO agent")
    parser.add_argument("--list-teams", action="store_true", help="List all known team names")
    args = parser.parse_args()

    # Load data
    features_df = pd.read_csv(FEATURES_PATH, parse_dates=["date"])
    team_map = load_team_map()
    known_teams = sorted(set(features_df["home"]) | set(features_df["away"]))

    if args.list_teams:
        print("\nKnown team names:")
        for t in known_teams:
            print(f"  {t}")
        return

    if not args.home or not args.away:
        parser.error("--home and --away are required (or use --list-teams)")

    # Normalize team names
    home = normalize_team(args.home.strip(), team_map)
    away = normalize_team(args.away.strip(), team_map)

    # Check team names
    for team, role in [(home, "home"), (away, "away")]:
        if team not in known_teams:
            suggestion = closest_team(team, known_teams)
            print(f"Warning: '{team}' not found in dataset. Did you mean '{suggestion}'?")
            print(f"  Use --list-teams to see all available team names.")
            sys.exit(1)

    # Get features
    features = get_latest_features(home, away, features_df)
    if features is None:
        print(f"Error: Could not build features for {home} vs {away}")
        sys.exit(1)

    # Predict
    if args.model == "rl":
        if not RL_MODEL_PATH.exists():
            print("Error: RL model not found. Run train.py first.")
            sys.exit(1)
        probs = predict_rl(features)
        model_name = "Deep RL (PPO)"
    else:
        if not LR_MODEL_PATH.exists():
            print("Error: Logistic regression model not found. Run src/models/baselines.py first.")
            sys.exit(1)
        probs = predict_lr(features)
        model_name = "Logistic Regression"

    print_prediction(home, away, probs, model_name)

    if args.date:
        print(f"  Reference date: {args.date}")
        print()


if __name__ == "__main__":
    main()
