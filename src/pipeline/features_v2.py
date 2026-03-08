"""
Enhanced feature engineering pipeline (v2).

New scalar features:
  5. Season standing   — current position, points, GD, games played (within season)
  6. Win/loss streak   — consecutive wins (+) or losses (-) before this match
  7. Momentum slope    — points/game trend: last10 minus last5 (positive = improving)
  8. Historical rank   — avg final league position over prior 3 seasons
  9. Venue-split form  — home-only rolling stats for home team; away-only for away team

New sequence data (for LSTM):
  Each match stores the last K=10 per-match vectors for home and away team.
  Sequence features (13-dim per step):
    [goals_for, goals_against, shots_for, shots_against,
     shots_ot_for, shots_ot_against, corners_for, corners_against,
     win, draw, loss, was_home_game, points_earned]

Outputs:
  data/processed/features_v2.csv       — flat scalar features (scaled)
  data/processed/labels_v2.csv         — labels
  data/processed/home_sequences.npy    — (N, K, 15) float32
  data/processed/away_sequences.npy    — (N, K, 15) float32
  data/processed/scaler_v2.pkl
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

INPUT_PATH = Path("data/processed/matches_unified.csv")
OUTPUT_FEATURES = Path("data/processed/features_v2.csv")
OUTPUT_LABELS = Path("data/processed/labels_v2.csv")
OUTPUT_HOME_SEQ = Path("data/processed/home_sequences.npy")
OUTPUT_AWAY_SEQ = Path("data/processed/away_sequences.npy")
OUTPUT_SCALER = Path("data/processed/scaler_v2.pkl")

FORM_WINDOW = 5
H2H_WINDOW = 5
SEQ_LEN = 10          # last K matches for LSTM
HIST_RANK_SEASONS = 3  # how many prior seasons to average for historical rank

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

META_COLS = ["match_id", "date", "season", "home", "away"]
SEQ_DIM = 15   # per-step feature dimension for sequences (13 base + xg_for + xg_against)


# ---------------------------------------------------------------------------
# Label encoding
# ---------------------------------------------------------------------------

def encode_label(winner: str) -> int:
    if winner == "HOME_TEAM":
        return 0
    elif winner == "DRAW":
        return 1
    elif winner == "AWAY_TEAM":
        return 2
    return -1


# ---------------------------------------------------------------------------
# Build enriched team history
# ---------------------------------------------------------------------------

def build_team_history(df: pd.DataFrame) -> dict[str, list[dict]]:
    history: dict[str, list[dict]] = {}
    for _, row in df.iterrows():
        home, away = row["home"], row["away"]
        hg, ag = int(row["home_goals"]), int(row["away_goals"])
        h_win = int(hg > ag); a_win = int(ag > hg); draw = int(hg == ag)

        h_xg = row.get("home_xg", np.nan)
        a_xg = row.get("away_xg", np.nan)

        for team, gf, ga, sf, sa, sof, soa, cf, ca, xgf, xga, win, loss, was_home in [
            (home, hg, ag,
             row.get("home_shots", np.nan), row.get("away_shots", np.nan),
             row.get("home_shots_ot", np.nan), row.get("away_shots_ot", np.nan),
             row.get("home_corners", np.nan), row.get("away_corners", np.nan),
             h_xg, a_xg, h_win, a_win, 1),
            (away, ag, hg,
             row.get("away_shots", np.nan), row.get("home_shots", np.nan),
             row.get("away_shots_ot", np.nan), row.get("home_shots_ot", np.nan),
             row.get("away_corners", np.nan), row.get("home_corners", np.nan),
             a_xg, h_xg, a_win, h_win, 0),
        ]:
            if team not in history:
                history[team] = []
            pts = 3 * win + draw
            history[team].append({
                "date": row["date"],
                "match_id": row["match_id"],
                "season": row["season"],
                "goals_for": gf, "goals_against": ga,
                "shots_for": sf, "shots_against": sa,
                "shots_ot_for": sof, "shots_ot_against": soa,
                "corners_for": cf, "corners_against": ca,
                "xg_for": xgf, "xg_against": xga,
                "win": win, "draw": draw, "loss": loss,
                "was_home": was_home,
                "points_earned": pts,
            })
    return history


# ---------------------------------------------------------------------------
# Compute season final standings (for historical rank feature)
# ---------------------------------------------------------------------------

def compute_final_standings(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """
    Returns {season -> {team -> final_position}}.
    Position 1 = champion, 20 = relegated.
    """
    standings = {}
    for season in df["season"].unique():
        s_df = df[df["season"] == season]
        points: dict[str, int] = {}
        gd: dict[str, int] = {}
        for _, row in s_df.iterrows():
            home, away = row["home"], row["away"]
            hg, ag = int(row["home_goals"]), int(row["away_goals"])
            for team in [home, away]:
                if team not in points:
                    points[team] = 0; gd[team] = 0
            if hg > ag:
                points[home] += 3
            elif ag > hg:
                points[away] += 3
            else:
                points[home] += 1; points[away] += 1
            gd[home] += hg - ag
            gd[away] += ag - hg
        # Sort by points then GD
        sorted_teams = sorted(points, key=lambda t: (points[t], gd[t]), reverse=True)
        standings[season] = {t: i + 1 for i, t in enumerate(sorted_teams)}
    return standings


def historical_avg_rank(team: str, before_season: str,
                         final_standings: dict, n: int = HIST_RANK_SEASONS) -> float:
    """Average final position over the last n completed seasons before this one."""
    seasons = sorted(final_standings.keys())
    prior = [s for s in seasons if s < before_season][-n:]
    ranks = [final_standings[s][team] for s in prior if team in final_standings.get(s, {})]
    return float(np.mean(ranks)) if ranks else np.nan


# ---------------------------------------------------------------------------
# Season-to-date standing (before this match)
# ---------------------------------------------------------------------------

def season_standing(team: str, season: str, before_date, history: dict) -> dict:
    matches = [m for m in history.get(team, [])
               if m["season"] == season and m["date"] < before_date]
    n = len(matches)
    if n == 0:
        return {"season_games": 0, "season_points": np.nan,
                "season_gd": np.nan, "season_pts_per_game": np.nan}
    pts = sum(m["points_earned"] for m in matches)
    gd = sum(m["goals_for"] - m["goals_against"] for m in matches)
    return {
        "season_games": n,
        "season_points": float(pts),
        "season_gd": float(gd),
        "season_pts_per_game": pts / n,
    }


# ---------------------------------------------------------------------------
# Streak feature
# ---------------------------------------------------------------------------

def current_streak(team: str, before_date, history: dict) -> float:
    """
    Positive = consecutive wins, negative = consecutive losses, 0 = draw/mixed.
    """
    matches = [m for m in history.get(team, []) if m["date"] < before_date]
    if not matches:
        return 0.0
    streak = 0
    for m in reversed(matches):
        if m["win"]:
            if streak < 0:
                break
            streak += 1
        elif m["loss"]:
            if streak > 0:
                break
            streak -= 1
        else:  # draw
            break
    return float(streak)


# ---------------------------------------------------------------------------
# Momentum: level + trend (Option C)
# ---------------------------------------------------------------------------

MOMENTUM_DECAY = 0.85   # weight multiplier per match back in time

def momentum_features(team: str, before_date, history: dict, window: int = 10) -> dict:
    """
    Two-feature momentum representation:

    form_level : exponentially weighted points/game over last `window` matches.
                 Recent wins count more than old wins. A 10-game winning streak
                 scores near 3.0; a mediocre team that just got hot scores lower.
                 Decay factor 0.85 means match N-1 ago weighs 85% of match N.

    form_trend : slope of a linear regression fit through the raw points sequence
                 [p_{t-N}, ..., p_{t-1}] (oldest → newest).
                 Positive = improving, negative = declining, ~0 = consistent.
                 Unlike the old ppg diff, this captures direction independently
                 of absolute level, so a 10-game winner can still have slope ≈ 0
                 (consistent) while a 5-win streak after 5 losses shows +ve slope.
    """
    matches = [m for m in history.get(team, []) if m["date"] < before_date]
    recent = matches[-window:]
    n = len(recent)
    if n == 0:
        return {"form_level": np.nan, "form_trend": np.nan}

    pts = np.array([m["points_earned"] for m in recent], dtype=float)

    # Exponentially weighted level (most-recent match has weight 1.0)
    weights = np.array([MOMENTUM_DECAY ** (n - 1 - i) for i in range(n)])
    form_level = float(np.average(pts, weights=weights))

    # Linear trend — needs at least 2 points
    if n < 2:
        form_trend = np.nan
    else:
        x = np.arange(n, dtype=float)
        # slope via least squares
        x_c = x - x.mean()
        form_trend = float(np.dot(x_c, pts) / np.dot(x_c, x_c))

    return {"form_level": form_level, "form_trend": form_trend}


# ---------------------------------------------------------------------------
# Venue-split form
# ---------------------------------------------------------------------------

def venue_form(team: str, before_date, history: dict,
               is_home_game: bool, window: int = FORM_WINDOW) -> dict:
    """Rolling form restricted to home games only (for home team) or away only."""
    matches = [m for m in history.get(team, [])
               if m["date"] < before_date and m["was_home"] == int(is_home_game)]
    recent = matches[-window:]
    prefix = "venue_"
    if not recent:
        return {f"{prefix}form_n": 0, f"{prefix}form_wins": np.nan,
                f"{prefix}form_pts": np.nan, f"{prefix}form_gf": np.nan,
                f"{prefix}form_ga": np.nan}
    n = len(recent)
    wins = sum(m["win"] for m in recent)
    draws = sum(m["draw"] for m in recent)
    pts = (wins * 3 + draws) / n
    gf = np.nanmean([m["goals_for"] for m in recent])
    ga = np.nanmean([m["goals_against"] for m in recent])
    return {
        f"{prefix}form_n": n,
        f"{prefix}form_wins": wins / n,
        f"{prefix}form_pts": pts,
        f"{prefix}form_gf": gf,
        f"{prefix}form_ga": ga,
    }


# ---------------------------------------------------------------------------
# Rolling form (re-used from v1)
# ---------------------------------------------------------------------------

def rolling_form(team: str, before_date, history: dict, window: int = FORM_WINDOW) -> dict:
    matches = [m for m in history.get(team, []) if m["date"] < before_date]
    recent = matches[-window:]
    if not recent:
        return {"form_n": 0, "form_wins": np.nan, "form_draws": np.nan,
                "form_losses": np.nan, "form_gf": np.nan, "form_ga": np.nan,
                "form_gd": np.nan, "form_shots_for": np.nan, "form_shots_against": np.nan,
                "form_shots_ot_for": np.nan, "form_shots_ot_against": np.nan,
                "form_corners_for": np.nan, "form_corners_against": np.nan,
                "form_xg_for": np.nan, "form_xg_against": np.nan, "form_xg_diff": np.nan,
                "form_points": np.nan}
    n = len(recent)
    wins = sum(m["win"] for m in recent)
    draws = sum(m["draw"] for m in recent)
    losses = sum(m["loss"] for m in recent)
    gf = np.nanmean([m["goals_for"] for m in recent])
    ga = np.nanmean([m["goals_against"] for m in recent])
    xgf = np.nanmean([m.get("xg_for", np.nan) for m in recent])
    xga = np.nanmean([m.get("xg_against", np.nan) for m in recent])
    return {
        "form_n": n,
        "form_wins": wins / n, "form_draws": draws / n, "form_losses": losses / n,
        "form_gf": gf, "form_ga": ga, "form_gd": gf - ga,
        "form_shots_for": np.nanmean([m["shots_for"] for m in recent]),
        "form_shots_against": np.nanmean([m["shots_against"] for m in recent]),
        "form_shots_ot_for": np.nanmean([m["shots_ot_for"] for m in recent]),
        "form_shots_ot_against": np.nanmean([m["shots_ot_against"] for m in recent]),
        "form_corners_for": np.nanmean([m["corners_for"] for m in recent]),
        "form_corners_against": np.nanmean([m["corners_against"] for m in recent]),
        "form_xg_for": xgf,
        "form_xg_against": xga,
        "form_xg_diff": xgf - xga if not (np.isnan(xgf) or np.isnan(xga)) else np.nan,
        "form_points": (wins * 3 + draws) / n,
    }


# ---------------------------------------------------------------------------
# H2H features
# ---------------------------------------------------------------------------

def h2h_features(home: str, away: str, before_date, df: pd.DataFrame,
                 window: int = H2H_WINDOW) -> dict:
    meetings = df[
        (df["date"] < before_date) &
        (((df["home"] == home) & (df["away"] == away)) |
         ((df["home"] == away) & (df["away"] == home)))
    ].tail(window)
    n = len(meetings)
    if n == 0:
        return {"h2h_n": 0, "h2h_home_wins": np.nan, "h2h_draws": np.nan,
                "h2h_away_wins": np.nan, "h2h_home_gf": np.nan, "h2h_away_gf": np.nan}
    hw, draws, aw = 0, 0, 0
    hgf, agf = [], []
    for _, m in meetings.iterrows():
        hg, ag = (m["home_goals"], m["away_goals"]) if m["home"] == home else (m["away_goals"], m["home_goals"])
        if hg > ag: hw += 1
        elif ag > hg: aw += 1
        else: draws += 1
        hgf.append(hg); agf.append(ag)
    return {"h2h_n": n, "h2h_home_wins": hw/n, "h2h_draws": draws/n,
            "h2h_away_wins": aw/n, "h2h_home_gf": np.mean(hgf), "h2h_away_gf": np.mean(agf)}


# ---------------------------------------------------------------------------
# Odds
# ---------------------------------------------------------------------------

def odds_to_prob(odds) -> float:
    try:
        o = float(odds)
        return round(1.0 / o, 4) if o > 1.0 else np.nan
    except (TypeError, ValueError):
        return np.nan


def odds_features(row: pd.Series) -> dict:
    probs = [odds_to_prob(row.get(k)) for k in
             ["b365_home", "b365_draw", "b365_away", "avg_home", "avg_draw", "avg_away"]]
    def norm3(h, d, a):
        vals = [h, d, a]
        t = sum(v for v in vals if not np.isnan(v))
        return [v/t if not np.isnan(v) else np.nan for v in vals] if t > 0 else vals
    b = norm3(*probs[:3]); av = norm3(*probs[3:])
    return {
        "odds_b365_home_prob": b[0], "odds_b365_draw_prob": b[1], "odds_b365_away_prob": b[2],
        "odds_avg_home_prob": av[0], "odds_avg_draw_prob": av[1], "odds_avg_away_prob": av[2],
    }


# ---------------------------------------------------------------------------
# Sequence builder (for LSTM)
# ---------------------------------------------------------------------------

def team_sequence(team: str, before_date, history: dict, seq_len: int = SEQ_LEN) -> np.ndarray:
    """
    Returns float32 array (seq_len, SEQ_DIM) of the team's last seq_len matches.
    Zero-padded at the start if fewer matches available.
    SEQ_DIM=15: gf, ga, shots_for, shots_against, shots_ot_for, shots_ot_against,
                corners_for, corners_against, win, draw, loss, was_home, points_earned,
                xg_for, xg_against
    """
    matches = [m for m in history.get(team, []) if m["date"] < before_date]
    recent = matches[-seq_len:]
    seq = np.zeros((seq_len, SEQ_DIM), dtype=np.float32)
    for i, m in enumerate(recent):
        offset = seq_len - len(recent)
        seq[offset + i] = [
            m.get("goals_for", 0) or 0,
            m.get("goals_against", 0) or 0,
            m.get("shots_for", 0) or 0,
            m.get("shots_against", 0) or 0,
            m.get("shots_ot_for", 0) or 0,
            m.get("shots_ot_against", 0) or 0,
            m.get("corners_for", 0) or 0,
            m.get("corners_against", 0) or 0,
            m.get("win", 0),
            m.get("draw", 0),
            m.get("loss", 0),
            m.get("was_home", 0),
            m.get("points_earned", 0),
            m.get("xg_for") or 0,
            m.get("xg_against") or 0,
        ]
    return seq


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def build_features(
    input_path: Path = INPUT_PATH,
    output_features: Path = OUTPUT_FEATURES,
    output_labels: Path = OUTPUT_LABELS,
    output_home_seq: Path = OUTPUT_HOME_SEQ,
    output_away_seq: Path = OUTPUT_AWAY_SEQ,
    output_scaler: Path = OUTPUT_SCALER,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    Path("data/processed").mkdir(parents=True, exist_ok=True)

    log.info(f"Loading unified matches from {input_path}")
    df = pd.read_csv(input_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    log.info("Computing final season standings...")
    final_standings = compute_final_standings(df)

    log.info("Building team history...")
    history = build_team_history(df)

    feature_rows, label_rows = [], []
    home_seqs, away_seqs = [], []

    log.info(f"Engineering features for {len(df)} matches...")
    for _, row in df.iterrows():
        date, season = row["date"], row["season"]
        home, away = row["home"], row["away"]

        # --- Rolling form ---
        hf = {f"home_{k}": v for k, v in rolling_form(home, date, history).items()}
        af = {f"away_{k}": v for k, v in rolling_form(away, date, history).items()}

        # --- H2H ---
        h2h = h2h_features(home, away, date, df)

        # --- Odds ---
        odds = odds_features(row)

        # --- Season standing ---
        hss = {f"home_{k}": v for k, v in season_standing(home, season, date, history).items()}
        ass = {f"away_{k}": v for k, v in season_standing(away, season, date, history).items()}

        # --- Streak ---
        streak = {
            "home_streak": current_streak(home, date, history),
            "away_streak": current_streak(away, date, history),
        }

        # --- Momentum (level + trend) ---
        hm = momentum_features(home, date, history)
        am = momentum_features(away, date, history)
        momentum = {
            "home_form_level": hm["form_level"],
            "home_form_trend": hm["form_trend"],
            "away_form_level": am["form_level"],
            "away_form_trend": am["form_trend"],
        }

        # --- Historical rank ---
        hist_rank = {
            "home_hist_rank": historical_avg_rank(home, season, final_standings),
            "away_hist_rank": historical_avg_rank(away, season, final_standings),
        }

        # --- Venue-specific form ---
        hvf = {f"home_{k}": v for k, v in venue_form(home, date, history, is_home_game=True).items()}
        avf = {f"away_{k}": v for k, v in venue_form(away, date, history, is_home_game=False).items()}

        # --- Context ---
        def days_rest(team):
            m = [x for x in history.get(team, []) if x["date"] < date]
            return float((date - m[-1]["date"]).days) if m else np.nan
        context = {
            "is_home_advantage": 1,
            "days_rest_home": days_rest(home),
            "days_rest_away": days_rest(away),
        }

        feature_row = {
            "match_id": row["match_id"], "date": date, "season": season,
            "home": home, "away": away,
            **hf, **af, **h2h, **odds,
            **hss, **ass, **streak, **momentum, **hist_rank, **hvf, **avf,
            **context,
        }
        feature_rows.append(feature_row)
        label_rows.append({
            "match_id": row["match_id"], "date": date, "season": season,
            "home": home, "away": away,
            "winner": row["winner"],
            "label": encode_label(row["winner"]),
        })

        # --- Sequences for LSTM ---
        home_seqs.append(team_sequence(home, date, history))
        away_seqs.append(team_sequence(away, date, history))

    features_df = pd.DataFrame(feature_rows)
    labels_df = pd.DataFrame(label_rows)

    valid = labels_df["label"] >= 0
    features_df = features_df[valid].reset_index(drop=True)
    labels_df = labels_df[valid].reset_index(drop=True)
    home_seqs_arr = np.array([s for s, v in zip(home_seqs, valid) if v], dtype=np.float32)
    away_seqs_arr = np.array([s for s, v in zip(away_seqs, valid) if v], dtype=np.float32)

    log.info(f"Valid matches: {len(labels_df)}")
    log.info(f"Sequence arrays: {home_seqs_arr.shape}")

    # Scale scalar features
    numeric_cols = [c for c in features_df.columns if c not in META_COLS]
    scaler = StandardScaler()
    features_df[numeric_cols] = scaler.fit_transform(features_df[numeric_cols])
    joblib.dump(scaler, output_scaler)

    features_df.to_csv(output_features, index=False)
    labels_df.to_csv(output_labels, index=False)
    np.save(output_home_seq, home_seqs_arr)
    np.save(output_away_seq, away_seqs_arr)

    log.info(f"Scalar features ({len(numeric_cols)} cols) → {output_features}")
    log.info(f"Home sequences → {output_home_seq}")
    log.info(f"Away sequences → {output_away_seq}")
    log.info(f"Labels → {output_labels}")

    dist = labels_df["label"].value_counts().sort_index()
    for lbl, cnt in dist.items():
        log.info(f"  {['Home Win','Draw','Away Win'][lbl]}: {cnt} ({cnt/len(labels_df)*100:.1f}%)")

    return features_df, labels_df, home_seqs_arr, away_seqs_arr


if __name__ == "__main__":
    build_features()
