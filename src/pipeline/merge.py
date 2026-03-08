"""
US-004: Merge and normalize raw match data into a single clean dataset.

- Loads all_seasons.json from football_data_org
- Joins per-match xG from Understat (data/raw/understat/all_seasons.json)
- Normalizes team names using config/team_name_map.json
- Sorts by date, assigns a global match index
- Outputs data/processed/matches_unified.csv
"""

import json
import logging
from pathlib import Path

import pandas as pd

RAW_PATH = Path("data/raw/football_data_org/all_seasons.json")
XG_PATH = Path("data/raw/understat/all_seasons.json")
TEAM_MAP_PATH = Path("config/team_name_map.json")
OUTPUT_DIR = Path("data/processed")
OUTPUT_PATH = OUTPUT_DIR / "matches_unified.csv"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def load_team_map(path: Path) -> dict:
    raw = json.loads(path.read_text())
    return {k: v for k, v in raw.items() if not k.startswith("_")}


def normalize_team(name: str, team_map: dict) -> str:
    return team_map.get(name, name)


def load_xg(xg_path: Path, team_map: dict) -> pd.DataFrame:
    """Load Understat xG data and normalize team names for joining."""
    if not xg_path.exists():
        log.warning(f"xG file not found: {xg_path}")
        return pd.DataFrame()
    records = json.loads(xg_path.read_text())
    xg = pd.DataFrame(records)
    xg["date"] = pd.to_datetime(xg["date"], errors="coerce")
    xg = xg.dropna(subset=["date"])
    xg["home_team"] = xg["home_team"].str.strip().map(lambda x: team_map.get(x, x))
    xg["away_team"] = xg["away_team"].str.strip().map(lambda x: team_map.get(x, x))
    # Keep only xG columns for joining
    xg = xg[["date", "home_team", "away_team", "home_xg", "away_xg",
              "forecast_win", "forecast_draw", "forecast_loss"]].copy()
    log.info(f"Loaded {len(xg)} xG records from {xg_path}")
    return xg


def load_and_merge(
    raw_path: Path = RAW_PATH,
    xg_path: Path = XG_PATH,
    team_map_path: Path = TEAM_MAP_PATH,
    output_path: Path = OUTPUT_PATH,
) -> pd.DataFrame:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    log.info(f"Loading raw data from {raw_path}")
    records = json.loads(raw_path.read_text())
    df = pd.DataFrame(records)

    log.info(f"Loaded {len(df)} matches")

    # Parse dates
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    invalid_dates = df["date"].isna().sum()
    if invalid_dates:
        log.warning(f"{invalid_dates} rows with invalid dates — dropping")
    df = df.dropna(subset=["date"])

    # Normalize team names
    team_map = load_team_map(team_map_path)
    df["home"] = df["home"].str.strip().map(lambda x: normalize_team(x, team_map))
    df["away"] = df["away"].str.strip().map(lambda x: normalize_team(x, team_map))

    # Check for unmapped teams
    all_teams = set(df["home"]) | set(df["away"])
    known_teams = set(team_map.values())
    unmapped = all_teams - known_teams
    if unmapped:
        log.warning(f"Unmapped team names (will use as-is): {sorted(unmapped)}")

    # Join xG data from Understat
    xg_df = load_xg(xg_path, team_map)
    if len(xg_df) > 0:
        df = df.merge(
            xg_df,
            left_on=["date", "home", "away"],
            right_on=["date", "home_team", "away_team"],
            how="left",
        ).drop(columns=["home_team", "away_team"], errors="ignore")
        matched = df["home_xg"].notna().sum()
        log.info(f"xG joined: {matched}/{len(df)} matches ({matched/len(df)*100:.1f}%)")
    else:
        log.warning("No xG data to join — columns will be absent")

    # Sort chronologically
    df = df.sort_values("date").reset_index(drop=True)
    df.insert(0, "match_id", range(len(df)))

    # Check for duplicates
    dupes = df.duplicated(subset=["date", "home", "away"]).sum()
    if dupes:
        log.warning(f"{dupes} duplicate matches found — dropping")
        df = df.drop_duplicates(subset=["date", "home", "away"]).reset_index(drop=True)

    # Missing value report
    log.info("Missing value counts per column:")
    missing = df.isna().sum()
    for col, n in missing[missing > 0].items():
        log.info(f"  {col}: {n} ({n/len(df)*100:.1f}%)")

    df.to_csv(output_path, index=False)
    log.info(f"Saved {len(df)} matches → {output_path}")
    log.info(f"Seasons: {sorted(df['season'].unique())}")
    log.info(f"Teams: {len(all_teams)}")

    return df


if __name__ == "__main__":
    load_and_merge()
