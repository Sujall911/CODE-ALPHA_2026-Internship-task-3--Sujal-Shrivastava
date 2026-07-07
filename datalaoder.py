"""
data_loader.py
--------------
Handles getting the COVID-19 dataset onto disk as data/covid_data.csv.

Primary source : Our World in Data (OWID) COVID-19 dataset
                 https://covid.ourworldindata.org/data/owid-covid-data.csv
Fallback       : If there is no internet connection (or the download fails
                 for any reason), a realistic SYNTHETIC dataset with the
                 same column structure is generated instead, so the rest of
                 the pipeline (eda_analysis.py) always has something to run
                 against. A clear warning is printed when this happens.
"""

import os
import sys
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
DATA_PATH = os.path.join(DATA_DIR, "covid_data.csv")
OWID_URL = "https://covid.ourworldindata.org/data/owid-covid-data.csv"

KEEP_COLUMNS = [
    "iso_code", "continent", "location", "date",
    "total_cases", "new_cases", "total_deaths", "new_deaths",
    "total_cases_per_million", "new_cases_per_million",
    "total_deaths_per_million", "new_deaths_per_million",
    "icu_patients", "hosp_patients",
    "total_tests", "new_tests", "positive_rate",
    "people_vaccinated", "people_fully_vaccinated",
    "population", "population_density", "median_age",
    "gdp_per_capita", "life_expectancy", "human_development_index",
]


def _download_owid_data() -> pd.DataFrame:
    """Attempt to download the real OWID dataset. Raises on any failure."""
    print(f"Attempting to download live dataset from:\n  {OWID_URL}")
    df = pd.read_csv(OWID_URL)
    cols = [c for c in KEEP_COLUMNS if c in df.columns]
    df = df[cols]
    print(f"Download successful: {df.shape[0]:,} rows, {df.shape[1]} columns.")
    return df


def _generate_synthetic_data(n_countries: int = 40, n_days: int = 365,
                              seed: int = 42) -> pd.DataFrame:
    """
    Build a synthetic but realistic stand-in dataset that mimics the
    structure and statistical texture of the OWID COVID-19 dataset.
    """
    rng = np.random.default_rng(seed)

    continents = ["Asia", "Europe", "Africa", "North America",
                  "South America", "Oceania"]
    countries = []
    for i in range(n_countries):
        continents_pick = continents[i % len(continents)]
        countries.append((f"Country_{i+1:02d}", continents_pick))

    dates = pd.date_range("2021-01-01", periods=n_days, freq="D")

    rows = []
    for country, continent in countries:
        population = rng.integers(500_000, 200_000_000)
        gdp_per_capita = rng.uniform(1_000, 90_000)
        median_age = rng.uniform(18, 45)
        life_expectancy = rng.uniform(55, 85)
        hdi = np.clip(rng.normal(0.7, 0.15), 0.3, 0.99)
        population_density = rng.uniform(2, 800)

        n_waves = rng.integers(1, 4)
        wave_centers = rng.uniform(0, n_days, n_waves)
        wave_widths = rng.uniform(15, 45, n_waves)
        wave_heights = rng.uniform(0.0005, 0.01, n_waves) * population

        t = np.arange(n_days)
        new_cases = np.zeros(n_days)
        for c, w, h in zip(wave_centers, wave_widths, wave_heights):
            new_cases += h * np.exp(-((t - c) ** 2) / (2 * w ** 2))
        new_cases += rng.normal(0, new_cases.std() * 0.1 + 1, n_days)
        new_cases = np.clip(new_cases, 0, None)

        cfr = rng.uniform(0.005, 0.03)
        lag = 10
        new_deaths = np.zeros(n_days)
        new_deaths[lag:] = new_cases[:-lag] * cfr
        new_deaths += rng.normal(0, new_deaths.std() * 0.2 + 0.2, n_days)
        new_deaths = np.clip(new_deaths, 0, None)

        total_cases = np.cumsum(new_cases)
        total_deaths = np.cumsum(new_deaths)

        new_tests = new_cases * rng.uniform(3, 15) + rng.normal(0, 5, n_days)
        new_tests = np.clip(new_tests, 0, None)
        total_tests = np.cumsum(new_tests)
        positive_rate = np.where(new_tests > 0,
                                  np.clip(new_cases / (new_tests + 1), 0, 1),
                                  np.nan)

        vacc_start = rng.integers(30, 120)
        people_vaccinated = np.zeros(n_days)
        people_fully_vaccinated = np.zeros(n_days)
        if vacc_start < n_days:
            ramp = np.clip((t - vacc_start) / (n_days - vacc_start), 0, 1)
            people_vaccinated = ramp * population * rng.uniform(0.3, 0.85)
            people_fully_vaccinated = people_vaccinated * rng.uniform(0.6, 0.95)

        icu_patients = np.clip(new_cases * rng.uniform(0.01, 0.05), 0, None)
        hosp_patients = icu_patients * rng.uniform(2, 5)

        df_country = pd.DataFrame({
            "iso_code": country[:3].upper() + "X",
            "continent": continent,
            "location": country,
            "date": dates,
            "total_cases": total_cases,
            "new_cases": new_cases,
            "total_deaths": total_deaths,
            "new_deaths": new_deaths,
            "total_cases_per_million": total_cases / population * 1e6,
            "new_cases_per_million": new_cases / population * 1e6,
            "total_deaths_per_million": total_deaths / population * 1e6,
            "new_deaths_per_million": new_deaths / population * 1e6,
            "icu_patients": icu_patients,
            "hosp_patients": hosp_patients,
            "total_tests": total_tests,
            "new_tests": new_tests,
            "positive_rate": positive_rate,
            "people_vaccinated": people_vaccinated,
            "people_fully_vaccinated": people_fully_vaccinated,
            "population": population,
            "population_density": population_density,
            "median_age": median_age,
            "gdp_per_capita": gdp_per_capita,
            "life_expectancy": life_expectancy,
            "human_development_index": hdi,
        })
        rows.append(df_country)

    df = pd.concat(rows, ignore_index=True)

    # ---- Deliberately inject realistic data-quality issues ----------------
    for col in ["new_tests", "positive_rate", "icu_patients",
                "hosp_patients", "gdp_per_capita", "human_development_index"]:
        mask = rng.random(len(df)) < 0.03
        df.loc[mask, col] = np.nan

    glitch_idx = rng.choice(df.index, size=15, replace=False)
    df.loc[glitch_idx, "new_cases"] = -rng.integers(1, 50, size=15)

    spike_idx = rng.choice(df.index, size=3, replace=False)
    df.loc[spike_idx, "new_cases"] = df["new_cases"].max() * rng.uniform(8, 15)

    dup_rows = df.sample(n=10, random_state=seed)
    df = pd.concat([df, dup_rows], ignore_index=True)

    print(f"Synthetic dataset generated: {df.shape[0]:,} rows, "
          f"{df.shape[1]} columns, {n_countries} countries, {n_days} days.")
    return df


def load_covid_data(force_refresh: bool = False) -> pd.DataFrame:
    """
    Main entry point used by eda_analysis.py.
    Returns a DataFrame, writing/reading a local cache at data/covid_data.csv.
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(DATA_PATH) and not force_refresh:
        print(f"Loading cached dataset from {DATA_PATH}")
        return pd.read_csv(DATA_PATH, parse_dates=["date"])

    try:
        df = _download_owid_data()
    except Exception as e:
        print(f"\n[WARNING] Could not download the live OWID dataset "
              f"({e.__class__.__name__}: {e}).", file=sys.stderr)
        print("[WARNING] Falling back to a SYNTHETIC demo dataset with the "
              "same structure so the pipeline can still run end-to-end.\n"
              "          Replace data/covid_data.csv with the real file "
              "(or fix your internet connection) and re-run for real "
              "results.\n", file=sys.stderr)
        df = _generate_synthetic_data()

    df.to_csv(DATA_PATH, index=False)
    print(f"Dataset cached at {DATA_PATH}")
    return df


if __name__ == "__main__":
    data = load_covid_data(force_refresh=True)
    print(data.head())
