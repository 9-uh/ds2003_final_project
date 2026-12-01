from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
RAW_CSV_PATH = Path("raw_data/Crimes_-_2001_to_Present_20261130.csv")
OUTPUT_DIR = Path("data")
CHUNK_SIZE = 250_000

FIRST_YEAR, LAST_YEAR = 2001, 2025
YEARS = list(range(FIRST_YEAR, LAST_YEAR + 1))

# Calendar heatmap: keep the file small enough to embed in a static page by only
# offering the N most common crime types (plus "ALL").
HEATMAP_TOP_N_TYPES = 12

# Community-area spikes: compare each year to the mean of the previous N years.
BASELINE_YEARS = 5
# Ignore area/type combos whose baseline is tiny (going from 2 to 4 is "+100%"
# but meaningless). Rows below this baseline are dropped from the spike table.
MIN_BASELINE = 10
SPIKE_THRESHOLD_PCT = 50.0

# "Public disturbance" definition (edit here if the group wants to change it).
DISTURBANCE_TYPES = {"PUBLIC PEACE VIOLATION", "LIQUOR LAW VIOLATION"}
# Late night = 10pm up to (not including) 4am.
LATE_NIGHT_START_HOUR = 22
LATE_NIGHT_END_HOUR = 4

# Arrest-by-location chart: keep the N most common locations, lump the rest.
ARREST_TOP_N_LOCATIONS = 20

# Chicago's raw timestamp format, e.g. "07/14/2005 11:45:00 PM"
DATE_FORMAT = "%m/%d/%Y %I:%M:%S %p"

# Primary types get standardized because the City renamed some over time.
PRIMARY_TYPE_FIXES = {
    "CRIM SEXUAL ASSAULT": "CRIMINAL SEXUAL ASSAULT",
    "NON - CRIMINAL": "NON-CRIMINAL",
    "NON-CRIMINAL (SUBJECT SPECIFIED)": "NON-CRIMINAL",
}

# Violent vs. property grouping (loosely follows FBI UCR categories).
# This is a judgment call; edit as the group sees fit. Everything else = "Other".
VIOLENT_TYPES = {
    "HOMICIDE",
    "CRIMINAL SEXUAL ASSAULT",
    "ROBBERY",
    "ASSAULT",
    "BATTERY",
    "KIDNAPPING",
    "HUMAN TRAFFICKING",
}
PROPERTY_TYPES = {
    "THEFT",
    "BURGLARY",
    "MOTOR VEHICLE THEFT",
    "ARSON",
    "CRIMINAL DAMAGE",
    "CRIMINAL TRESPASS",
    "DECEPTIVE PRACTICE",
}

# Super Bowl Sundays (it is NOT always the first Sunday in February).
SUPER_BOWL_DATES = [
    "2001-01-28", "2002-02-03", "2003-01-26", "2004-02-01", "2005-02-06",
    "2006-02-05", "2007-02-04", "2008-02-03", "2009-02-01", "2010-02-07",
    "2011-02-06", "2012-02-05", "2013-02-03", "2014-02-02", "2015-02-01",
    "2016-02-07", "2017-02-05", "2018-02-04", "2019-02-03", "2020-02-02",
    "2021-02-07", "2022-02-13", "2023-02-12", "2024-02-11", "2025-02-09",
]

SEASON_BY_MONTH = {  # meteorological seasons; December counts with its own calendar year
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Fall", 10: "Fall", 11: "Fall",
}
DOW_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def normalize_col_name(col: str) -> str:
    return col.strip().lower().replace(" ", "_").replace("/", "_")


def parse_bool_series(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y", "t"})


def clean_text(s: pd.Series, fill: str) -> pd.Series:
    return s.fillna(fill).astype(str).str.strip().str.upper()


def parse_dates(s: pd.Series) -> pd.Series:
    """Fast explicit-format parse, with a slower generic fallback if it mostly fails."""
    out = pd.to_datetime(s, format=DATE_FORMAT, errors="coerce")
    if out.isna().mean() > 0.01:
        print("  Warning: explicit date format failed for >1% of rows; using generic parser.")
        out = pd.to_datetime(s, errors="coerce")
    return out


def crime_group(primary_type: pd.Series) -> pd.Series:
    return np.where(
        primary_type.isin(VIOLENT_TYPES), "Violent",
        np.where(primary_type.isin(PROPERTY_TYPES), "Property", "Other"),
    )


def holiday_label(ts: pd.Timestamp) -> str | None:
    """Label one calendar date with a holiday/event name (or None)."""
    m, d, wd = ts.month, ts.day, ts.weekday()  # Monday=0 ... Sunday=6
    if m == 1 and d == 1:
        return "New Year's Day"
    if m == 3 and d == 17:
        return "St. Patrick's Day"
    if m == 5 and wd == 0 and d >= 25:       # last Monday of May
        return "Memorial Day"
    if m == 7 and d == 4:
        return "July 4th"
    if m == 9 and wd == 0 and d <= 7:        # first Monday of September
        return "Labor Day"
    if m == 10 and d == 31:
        return "Halloween"
    if m == 11 and wd == 3 and 22 <= d <= 28:  # 4th Thursday of November
        return "Thanksgiving"
    if m == 11 and wd == 4 and 23 <= d <= 29:  # day after Thanksgiving
        return "Black Friday"
    if m == 12 and d == 24:
        return "Christmas Eve"
    if m == 12 and d == 25:
        return "Christmas Day"
    if m == 12 and d == 31:
        return "New Year's Eve"
    return None


def build_event_calendar() -> pd.Series:
    """Series indexed by date (Timestamp) -> event label, for every event day."""
    days = pd.date_range(f"{FIRST_YEAR}-01-01", f"{LAST_YEAR}-12-31", freq="D")
    labels = {d: holiday_label(d) for d in days}
    for sb in SUPER_BOWL_DATES:
        labels[pd.Timestamp(sb)] = "Super Bowl Sunday"
    s = pd.Series(labels).dropna()
    s.index.name = "day"
    return s


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(raw_path: Path, out_dir: Path, chunk_size: int) -> None:
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Could not find raw CSV at: {raw_path.resolve()}\n"
            "Download it from the Chicago Data Portal into raw_data/ "
            "or pass --input path/to/file.csv"
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    header_cols = pd.read_csv(raw_path, nrows=0).columns.tolist()
    col_map = {c: normalize_col_name(c) for c in header_cols}
    wanted = {"date", "primary_type", "location_description", "arrest",
              "domestic", "ward", "community_area"}
    usecols = [orig for orig, norm in col_map.items() if norm in wanted]
    missing = wanted - {col_map[c] for c in usecols}
    if missing:
        raise ValueError(f"Raw CSV is missing expected columns: {sorted(missing)}")

    events = build_event_calendar()

    monthly_parts, daily_parts, holiday_parts = [], [], []
    disturbance_parts, community_parts = [], []
    arrest_parts, arrest_loc_parts = [], []
    n_read = n_bad_date = n_out_of_range = 0

    reader = pd.read_csv(raw_path, usecols=usecols, chunksize=chunk_size, low_memory=False)

    for idx, chunk in enumerate(reader, start=1):
        chunk = chunk.rename(columns=col_map)
        n_read += len(chunk)

        # ---- timestamps (drop unparseable and out-of-range years) ----------
        dt = parse_dates(chunk["date"])
        ok = dt.notna()
        n_bad_date += int((~ok).sum())
        in_range = ok & dt.dt.year.between(FIRST_YEAR, LAST_YEAR)
        n_out_of_range += int((ok & ~in_range).sum())
        chunk, dt = chunk.loc[in_range].copy(), dt.loc[in_range]
        if chunk.empty:
            continue

        chunk["day"] = dt.dt.normalize()
        chunk["year"] = dt.dt.year.astype("int16")
        chunk["month"] = dt.dt.month.astype("int8")
        chunk["hour"] = dt.dt.hour.astype("int8")

        # ---- standardize columns -------------------------------------------
        chunk["primary_type"] = (
            clean_text(chunk["primary_type"], "UNKNOWN").replace(PRIMARY_TYPE_FIXES)
        )
        chunk["location"] = clean_text(chunk["location_description"], "UNKNOWN")
        chunk["arrest"] = parse_bool_series(chunk["arrest"])
        chunk["domestic"] = parse_bool_series(chunk["domestic"])
        chunk["ward"] = pd.to_numeric(chunk["ward"], errors="coerce").astype("Int64")
        chunk["community_area"] = pd.to_numeric(
            chunk["community_area"], errors="coerce"
        ).astype("Int64")

        # ---- 1/2. annual + monthly counts by crime type --------------------
        monthly_parts.append(
            chunk.groupby(["year", "month", "primary_type"], as_index=False)
            .size().rename(columns={"size": "crime_count"})
        )

        # ---- 3. daily counts by crime type (for calendar heatmap) ----------
        daily_parts.append(
            chunk.groupby(["day", "primary_type"], as_index=False)
            .size().rename(columns={"size": "crime_count"})
        )

        # ---- 4. holiday counts by year / event / type / domestic -----------
        chunk["event_label"] = chunk["day"].map(events)
        ev = chunk[chunk["event_label"].notna()]
        if not ev.empty:
            holiday_parts.append(
                ev.groupby(["year", "event_label", "primary_type", "domestic"], as_index=False)
                .size().rename(columns={"size": "incident_count"})
            )

        # ---- 5. public disturbances by ward (+ late-night flag) ------------
        dist = chunk[chunk["primary_type"].isin(DISTURBANCE_TYPES) & chunk["ward"].notna()]
        if not dist.empty:
            late = (dist["hour"] >= LATE_NIGHT_START_HOUR) | (dist["hour"] < LATE_NIGHT_END_HOUR)
            disturbance_parts.append(
                dist.assign(late_night=late)
                .groupby(["year", "ward", "primary_type", "late_night"], as_index=False)
                .size().rename(columns={"size": "incident_count"})
            )

        # ---- 6. community area counts (for spike baseline) -----------------
        comm = chunk[chunk["community_area"].between(1, 77)]
        if not comm.empty:
            community_parts.append(
                comm.groupby(["year", "community_area", "primary_type"], as_index=False)
                .size().rename(columns={"size": "incident_count"})
            )

        # ---- 7. arrests by type & domestic flag, and by location -----------
        arrest_parts.append(
            chunk.groupby(["year", "primary_type", "domestic"], as_index=False)
            .agg(incident_count=("arrest", "size"), arrest_count=("arrest", "sum"))
        )
        arrest_loc_parts.append(
            chunk.groupby(["year", "primary_type", "location"], as_index=False)
            .agg(incident_count=("arrest", "size"), arrest_count=("arrest", "sum"))
        )

        if idx % 10 == 0:
            print(f"  ...read {n_read:,} rows")

    print(f"Read {n_read:,} rows | unparseable dates dropped: {n_bad_date:,} | "
          f"outside {FIRST_YEAR}-{LAST_YEAR} dropped: {n_out_of_range:,}")

    # =======================================================================
    # Combine chunks -> final tables
    # =======================================================================
    # ---- monthly (also gives us annual) ------------------------------------
    monthly = (
        pd.concat(monthly_parts, ignore_index=True)
        .groupby(["year", "month", "primary_type"], as_index=False)["crime_count"].sum()
    )
    monthly["crime_group"] = crime_group(monthly["primary_type"])
    monthly["season"] = monthly["month"].map(SEASON_BY_MONTH)
    monthly["month_name"] = pd.to_datetime(monthly["month"], format="%m").dt.strftime("%b")
    monthly = monthly[["year", "month", "month_name", "season", "primary_type",
                       "crime_group", "crime_count"]].sort_values(
        ["year", "month", "crime_count"], ascending=[True, True, False])
    monthly.to_csv(out_dir / "about_monthly_seasonality.csv", index=False)

    annual = (
        monthly.groupby(["year", "primary_type", "crime_group"], as_index=False)["crime_count"].sum()
        .sort_values(["year", "crime_count"], ascending=[True, False])
    )
    annual.to_csv(out_dir / "about_annual_trends.csv", index=False)

    # ---- calendar heatmap: top N types + ALL, full date grid with zeros ----
    daily = (
        pd.concat(daily_parts, ignore_index=True)
        .groupby(["day", "primary_type"], as_index=False)["crime_count"].sum()
    )
    top_types = (
        annual.groupby("primary_type")["crime_count"].sum()
        .nlargest(HEATMAP_TOP_N_TYPES).index.tolist()
    )
    daily_all = daily.groupby("day", as_index=False)["crime_count"].sum().assign(primary_type="ALL")
    daily_sel = pd.concat([daily[daily["primary_type"].isin(top_types)], daily_all], ignore_index=True)

    all_days = pd.date_range(f"{FIRST_YEAR}-01-01", f"{LAST_YEAR}-12-31", freq="D")
    grid = pd.MultiIndex.from_product([all_days, ["ALL"] + top_types], names=["day", "primary_type"])
    heat = (
        daily_sel.set_index(["day", "primary_type"])["crime_count"]
        .reindex(grid, fill_value=0).reset_index()
    )
    heat["date"] = heat["day"].dt.strftime("%Y-%m-%d")
    heat["year"] = heat["day"].dt.year
    # %W = week of year with Monday as first day; days before the first Monday are week 0.
    # Unlike ISO weeks this never spills into a neighboring year.
    heat["week_of_year"] = heat["day"].dt.strftime("%W").astype(int)
    heat["day_of_week_num"] = heat["day"].dt.weekday
    heat["day_of_week"] = heat["day_of_week_num"].map(dict(enumerate(DOW_NAMES)))
    heat = heat[["date", "year", "week_of_year", "day_of_week_num", "day_of_week",
                 "primary_type", "crime_count"]].sort_values(["primary_type", "date"])
    heat.to_csv(out_dir / "interactive_calendar_heatmap.csv", index=False)

    # ---- arrests -----------------------------------------------------------
    arrest = (
        pd.concat(arrest_parts, ignore_index=True)
        .groupby(["year", "primary_type", "domestic"], as_index=False)[["incident_count", "arrest_count"]]
        .sum()
    )
    arrest["crime_group"] = crime_group(arrest["primary_type"])
    arrest["arrest_rate_pct"] = (arrest["arrest_count"] / arrest["incident_count"] * 100).round(2)
    arrest = arrest[["year", "primary_type", "crime_group", "domestic",
                     "incident_count", "arrest_count", "arrest_rate_pct"]].sort_values(
        ["year", "incident_count"], ascending=[True, False])
    arrest.to_csv(out_dir / "interactive_arrest_by_crime_domestic.csv", index=False)

    arrest_loc = (
        pd.concat(arrest_loc_parts, ignore_index=True)
        .groupby(["year", "primary_type", "location"], as_index=False)[["incident_count", "arrest_count"]]
        .sum()
    )
    top_locs = (
        arrest_loc.groupby("location")["incident_count"].sum()
        .nlargest(ARREST_TOP_N_LOCATIONS).index
    )
    arrest_loc["location"] = np.where(arrest_loc["location"].isin(top_locs), arrest_loc["location"], "OTHER")
    arrest_loc = arrest_loc.groupby(["year", "primary_type", "location"], as_index=False)[
        ["incident_count", "arrest_count"]].sum()
    arrest_loc["arrest_rate_pct"] = (arrest_loc["arrest_count"] / arrest_loc["incident_count"] * 100).round(2)
    arrest_loc.to_csv(out_dir / "interactive_arrest_by_location.csv", index=False)

    # ---- holidays (with a "normal day" baseline for context) ---------------
    if holiday_parts:
        hol = (
            pd.concat(holiday_parts, ignore_index=True)
            .groupby(["year", "event_label", "primary_type", "domestic"], as_index=False)["incident_count"].sum()
        )
        base = arrest[["year", "primary_type", "domestic", "incident_count"]].copy()
        base["days_in_year"] = base["year"].map(lambda y: 366 if pd.Timestamp(y, 12, 31).dayofyear == 366 else 365)
        base["avg_daily_count_that_year"] = (base["incident_count"] / base["days_in_year"]).round(2)
        hol = hol.merge(
            base[["year", "primary_type", "domestic", "avg_daily_count_that_year"]],
            on=["year", "primary_type", "domestic"], how="left",
        )
        hol["ratio_vs_avg_day"] = (hol["incident_count"] / hol["avg_daily_count_that_year"]).round(2)
        hol = hol.sort_values(["year", "event_label", "incident_count"], ascending=[True, True, False])
    else:
        hol = pd.DataFrame(columns=["year", "event_label", "primary_type", "domestic",
                                    "incident_count", "avg_daily_count_that_year", "ratio_vs_avg_day"])
    hol.to_csv(out_dir / "interactive_holidays.csv", index=False)

    # ---- ward disturbances -------------------------------------------------
    # NOTE: ward boundaries were redrawn several times (e.g. 2015 and 2023), so a ward
    # number is not the same area across all years. Use recent years if joining to
    # ward-level liquor license data.
    if disturbance_parts:
        ward = (
            pd.concat(disturbance_parts, ignore_index=True)
            .groupby(["year", "ward", "primary_type", "late_night"], as_index=False)["incident_count"].sum()
            .sort_values(["year", "ward"])
        )
    else:
        ward = pd.DataFrame(columns=["year", "ward", "primary_type", "late_night", "incident_count"])
    ward.to_csv(out_dir / "interactive_ward_disturbances.csv", index=False)

    # ---- community area spikes vs rolling baseline -------------------------
    if community_parts:
        comm = (
            pd.concat(community_parts, ignore_index=True)
            .groupby(["year", "community_area", "primary_type"], as_index=False)["incident_count"].sum()
        )
        comm_all = (
            comm.groupby(["year", "community_area"], as_index=False)["incident_count"].sum()
            .assign(primary_type="ALL")
        )
        comm = pd.concat([comm, comm_all], ignore_index=True)

        wide = comm.pivot_table(
            index=["community_area", "primary_type"], columns="year",
            values="incident_count", aggfunc="sum", fill_value=0,
        ).reindex(columns=YEARS, fill_value=0)
        # mean of the previous BASELINE_YEARS years (excludes the current year)
        baseline = (
            wide.T.rolling(BASELINE_YEARS, min_periods=BASELINE_YEARS).mean().shift(1).T
        )
        long_counts = wide.reset_index().melt(
            id_vars=["community_area", "primary_type"], var_name="year", value_name="incident_count")
        long_base = baseline.reset_index().melt(
            id_vars=["community_area", "primary_type"], var_name="year", value_name="baseline_avg")
        spikes = long_counts.merge(long_base, on=["community_area", "primary_type", "year"])
        spikes = spikes[spikes["baseline_avg"] >= MIN_BASELINE].copy()
        spikes["pct_change_vs_baseline"] = (
            (spikes["incident_count"] - spikes["baseline_avg"]) / spikes["baseline_avg"] * 100
        ).round(2)
        spikes["baseline_avg"] = spikes["baseline_avg"].round(2)
        spikes["spike_over_threshold"] = spikes["pct_change_vs_baseline"] > SPIKE_THRESHOLD_PCT
        spikes = spikes.sort_values(["year", "pct_change_vs_baseline"], ascending=[True, False])
        spikes.to_csv(out_dir / "interactive_community_spikes.csv", index=False)
    else:
        spikes = pd.DataFrame()

    # =======================================================================
    # Sanity checks + summary
    # =======================================================================
    total_annual = int(annual["crime_count"].sum())
    total_arrest = int(arrest["incident_count"].sum())
    total_heat_all = int(heat.loc[heat["primary_type"] == "ALL", "crime_count"].sum())
    assert total_annual == total_arrest == total_heat_all, (
        f"Row-count mismatch across tables: annual={total_annual}, "
        f"arrest={total_arrest}, heatmap ALL={total_heat_all}"
    )
    print(f"Check passed: {total_annual:,} rows kept ({FIRST_YEAR}-{LAST_YEAR}), identical across tables.")
    print(f"Heatmap types: {top_types}")
    print("\nOutput files:")
    for f in sorted(out_dir.glob("*.csv")):
        print(f"  {f.name:45s} {f.stat().st_size / 1e6:6.2f} MB")
    print(f"\nDone. Wrote files to: {out_dir.resolve()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=RAW_CSV_PATH)
    ap.add_argument("--out", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    args = ap.parse_args()
    main(args.input, args.out, args.chunk_size)