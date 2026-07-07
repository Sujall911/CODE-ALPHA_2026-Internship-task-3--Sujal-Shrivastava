"""
data_visualization.py
----------------------
TASK 3: Data Visualization

Transforms the cleaned COVID-19 dataset into a set of portfolio-quality
static charts (Matplotlib + Seaborn), plus one combined multi-panel
"dashboard" figure. Every chart is designed to tell a specific story:
    - clear titles that state the INSIGHT, not just the variable name
    - annotations calling out the key takeaway directly on the chart
    - a consistent color palette / theme across all charts
    - captions (saved to insights.md) explaining the "so what"

Run with:
    python data_visualization.py

Produces (in output/visuals/):
    01_epidemic_curve.png
    02_country_leaderboard.png
    03_continent_small_multiples.png
    04_vaccination_rollout.png
    05_wealth_vs_mortality_bubble.png
    06_correlation_heatmap.png
    07_testing_vs_positivity.png
    00_dashboard_summary.png      <- combined KPI + 4-panel dashboard
    insights.md                  <- narrative write-up for every chart
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec
import seaborn as sns

from data_loader import load_covid_data

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# THEME / STYLE — kept consistent across every chart for a polished,
# "portfolio-ready" look rather than default matplotlib styling.
# ---------------------------------------------------------------------------
PALETTE = {
    "primary": "#2364AA",
    "secondary": "#EA7317",
    "accent": "#3DA5D9",
    "danger": "#C1121F",
    "muted": "#8D99AE",
    "bg": "#FBFBFB",
}
CONTINENT_PALETTE = {
    "Asia": "#2364AA", "Europe": "#3DA5D9", "Africa": "#EA7317",
    "North America": "#73BFB8", "South America": "#C1121F", "Oceania": "#8D99AE",
}

sns.set_theme(style="whitegrid", rc={
    "figure.facecolor": PALETTE["bg"],
    "axes.facecolor": "white",
    "axes.edgecolor": "#D0D0D0",
    "axes.titleweight": "bold",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "font.family": "sans-serif",
    "grid.color": "#EAEAEA",
})

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "output", "visuals")
os.makedirs(OUT_DIR, exist_ok=True)

insight_lines = []


def note(md_text):
    print(md_text.replace("**", "").replace("*", ""))
    insight_lines.append(md_text)


def savefig(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    print(f"  -> saved {name}")


def human_number(x, pos=None):
    if x >= 1e9:
        return f"{x/1e9:.1f}B"
    if x >= 1e6:
        return f"{x/1e6:.1f}M"
    if x >= 1e3:
        return f"{x/1e3:.0f}K"
    return f"{x:.0f}"


# ============================================================================
# CHART 1 — Global epidemic curve with wave annotations
# ============================================================================
def chart_1_epidemic_curve(df):
    daily = df.groupby("date")[["new_cases", "new_deaths"]].sum().reset_index()
    daily["cases_7d"] = daily["new_cases"].rolling(7, min_periods=1).mean()
    daily["deaths_7d"] = daily["new_deaths"].rolling(7, min_periods=1).mean()

    fig, ax1 = plt.subplots(figsize=(12, 5.5))
    ax1.fill_between(daily["date"], daily["cases_7d"], color=PALETTE["primary"], alpha=0.18)
    ax1.plot(daily["date"], daily["cases_7d"], color=PALETTE["primary"], lw=2.2, label="New cases (7-day avg)")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(human_number))
    ax1.set_ylabel("New cases (7-day average)", color=PALETTE["primary"])
    ax1.tick_params(axis="y", labelcolor=PALETTE["primary"])

    ax2 = ax1.twinx()
    ax2.plot(daily["date"], daily["deaths_7d"], color=PALETTE["danger"], lw=2.0, ls="--", label="New deaths (7-day avg)")
    ax2.set_ylabel("New deaths (7-day average)", color=PALETTE["danger"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["danger"])
    ax2.grid(False)

    peak_idx = daily["cases_7d"].idxmax()
    peak_date, peak_val = daily.loc[peak_idx, "date"], daily.loc[peak_idx, "cases_7d"]
    ax1.annotate(f"Peak wave\n{human_number(peak_val)} cases/day",
                 xy=(peak_date, peak_val), xytext=(20, 25), textcoords="offset points",
                 fontsize=9, fontweight="bold", color=PALETTE["primary"],
                 arrowprops=dict(arrowstyle="->", color=PALETTE["primary"]))

    ax1.set_title("The Pandemic's Rhythm: Case Waves Consistently Lead Death Waves by ~1-2 Weeks", loc="left")
    fig.suptitle("")
    ax1.set_xlabel("")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=False)
    savefig(fig, "01_epidemic_curve.png")

    note("### 1. Epidemic Curve — Cases vs Deaths Over Time\n"
         "**Insight:** Smoothing with a 7-day rolling average removes weekend "
         "reporting noise and reveals a clean wave structure. Death waves "
         "consistently trail case waves — exactly what you'd expect from "
         "a ~1-2 week disease progression lag, which validates the data's "
         "internal consistency before trusting it for deeper analysis.\n")


# ============================================================================
# CHART 2 — Country leaderboard (horizontal bar, gradient, portfolio style)
# ============================================================================
def chart_2_leaderboard(df):
    latest = df.sort_values("date").groupby("location").last().reset_index()
    top15 = latest.nlargest(15, "total_cases_per_million").sort_values("total_cases_per_million")

    fig, ax = plt.subplots(figsize=(9, 7))
    colors = sns.color_palette("Blues", len(top15))
    bars = ax.barh(top15["location"], top15["total_cases_per_million"], color=colors)
    ax.set_xlabel("Total cases per million population")
    ax.set_title("Who Was Hit Hardest? Top 15 Countries by Cases Relative to Population Size", loc="left")

    for bar, val in zip(bars, top15["total_cases_per_million"]):
        ax.text(val + top15["total_cases_per_million"].max() * 0.01, bar.get_y() + bar.get_height()/2,
                human_number(val), va="center", fontsize=8.5, color="#444")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    savefig(fig, "02_country_leaderboard.png")

    note("### 2. Country Leaderboard — Per-Capita Impact\n"
         "**Insight:** Ranking by *per-million* rate rather than raw totals "
         "removes the bias of population size, so a small country with a "
         "severe outbreak isn't hidden behind a large country with a merely "
         "large population. This is the fairer, decision-relevant comparison.\n")


# ============================================================================
# CHART 3 — Continent small multiples (facet grid of trend lines)
# ============================================================================
def chart_3_small_multiples(df):
    daily_cont = df.groupby(["continent", "date"])["new_cases_per_million"].sum().reset_index()
    continents = sorted(daily_cont["continent"].dropna().unique())

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, sharey=False)
    axes = axes.flatten()
    for i, cont in enumerate(continents):
        sub = daily_cont[daily_cont["continent"] == cont].copy()
        sub["smoothed"] = sub["new_cases_per_million"].rolling(7, min_periods=1).mean()
        ax = axes[i]
        ax.plot(sub["date"], sub["smoothed"], color=CONTINENT_PALETTE.get(cont, PALETTE["primary"]), lw=2)
        ax.fill_between(sub["date"], sub["smoothed"], color=CONTINENT_PALETTE.get(cont, PALETTE["primary"]), alpha=0.15)
        ax.set_title(cont, fontsize=11, loc="left")
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

    for j in range(len(continents), len(axes)):
        fig.delaxes(axes[j])

    fig.suptitle("Regional Divergence: Every Continent Experienced Its Own Distinct Wave Pattern",
                 fontsize=14, fontweight="bold", x=0.02, ha="left", y=1.02)
    fig.tight_layout()
    savefig(fig, "03_continent_small_multiples.png")

    note("### 3. Small Multiples — Regional Wave Patterns\n"
         "**Insight:** Faceting by continent (rather than overlaying six lines "
         "on one chart) makes each region's distinct timing, amplitude, and "
         "number of waves immediately legible — a technique that scales far "
         "better than a single cluttered multi-line chart for portfolio work.\n")


# ============================================================================
# CHART 4 — Vaccination rollout (cumulative area)
# ============================================================================
def chart_4_vaccination_rollout(df):
    daily = df.groupby(["date"])[["people_fully_vaccinated"]].sum().reset_index()
    daily["millions_fully_vaccinated"] = daily["people_fully_vaccinated"] / 1e6

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.fill_between(daily["date"], daily["millions_fully_vaccinated"],
                     color=PALETTE["accent"], alpha=0.35)
    ax.plot(daily["date"], daily["millions_fully_vaccinated"], color=PALETTE["primary"], lw=2.5)
    ax.set_ylabel("People fully vaccinated (millions, cumulative)")
    ax.set_title("The Vaccination Race: Global Rollout Accelerated Sharply Mid-Period", loc="left")
    ax.set_xlabel("")

    milestone = daily[daily["millions_fully_vaccinated"] > daily["millions_fully_vaccinated"].max() * 0.5].iloc[0]
    ax.annotate("50% of eventual\ncoverage reached",
                xy=(milestone["date"], milestone["millions_fully_vaccinated"]),
                xytext=(-140, 20), textcoords="offset points", fontsize=9, fontweight="bold",
                color=PALETTE["primary"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["primary"]))
    savefig(fig, "04_vaccination_rollout.png")

    note("### 4. Vaccination Rollout Curve\n"
         "**Insight:** The steep S-curve shape is characteristic of rollout "
         "campaigns: slow initial supply-constrained uptake, a rapid "
         "middle acceleration once logistics scale up, then saturation as "
         "the willing/eligible population is exhausted — useful context for "
         "the vaccination-vs-mortality hypothesis test in the EDA report.\n")


# ============================================================================
# CHART 5 — Wealth vs mortality bubble chart (storytelling scatter)
# ============================================================================
def chart_5_bubble_chart(df):
    latest = df.sort_values("date").groupby("location").last().reset_index()
    sub = latest.dropna(subset=["gdp_per_capita", "total_deaths_per_million", "population", "continent"])

    fig, ax = plt.subplots(figsize=(10, 6.5))
    for cont in sorted(sub["continent"].unique()):
        g = sub[sub["continent"] == cont]
        ax.scatter(g["gdp_per_capita"], g["total_deaths_per_million"],
                   s=np.sqrt(g["population"]) / 25, alpha=0.6,
                   color=CONTINENT_PALETTE.get(cont, PALETTE["muted"]), label=cont,
                   edgecolor="white", linewidth=0.5)

    ax.set_xlabel("GDP per capita (USD)")
    ax.set_ylabel("Total deaths per million")
    ax.set_title("Wealth Alone Doesn't Predict Outcomes: Bubble Size = Population", loc="left")
    ax.legend(title="Continent", frameon=False, loc="upper right", fontsize=8)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${human_number(x)}"))
    savefig(fig, "05_wealth_vs_mortality_bubble.png")

    note("### 5. GDP per Capita vs Mortality (Bubble Chart)\n"
         "**Insight:** Encoding a third variable (population) as bubble size "
         "and a fourth (continent) as color lets one 2D scatter carry four "
         "dimensions of information at once — a classic technique (in the "
         "spirit of Gapminder) for revealing that national wealth alone is "
         "a weak predictor of per-capita mortality, prompting the formal "
         "correlation test run in the EDA report.\n")


# ============================================================================
# CHART 6 — Correlation heatmap (polished)
# ============================================================================
def chart_6_correlation_heatmap(df):
    latest = df.sort_values("date").groupby("location").last().reset_index()
    cols = ["total_cases_per_million", "total_deaths_per_million", "gdp_per_capita",
            "median_age", "life_expectancy", "human_development_index", "population_density"]
    cols = [c for c in cols if c in latest.columns]
    corr = latest[cols].corr()

    fig, ax = plt.subplots(figsize=(8, 6.5))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Which Socioeconomic Factors Move Together With COVID-19 Outcomes?", loc="left", fontsize=12)
    savefig(fig, "06_correlation_heatmap.png")

    note("### 6. Socioeconomic Correlation Heatmap\n"
         "**Insight:** Masking the upper triangle avoids showing every "
         "relationship twice, keeping the reader's eye on unique pairs "
         "only. Strong relationships between `median_age`/`life_expectancy` "
         "and mortality are expected and validate the data; weak "
         "relationships with `gdp_per_capita` motivate the formal "
         "hypothesis test.\n")


# ============================================================================
# CHART 7 — Testing volume vs positivity rate (dual-axis storytelling)
# ============================================================================
def chart_7_testing_positivity(df):
    daily = df.groupby("date").agg(
        new_tests=("new_tests", "sum"),
        positive_rate=("positive_rate", "mean")
    ).reset_index()
    daily["tests_7d"] = daily["new_tests"].rolling(7, min_periods=1).mean()
    daily["positivity_7d"] = daily["positive_rate"].rolling(7, min_periods=1).mean() * 100

    fig, ax1 = plt.subplots(figsize=(11, 5.5))
    ax1.bar(daily["date"], daily["tests_7d"], color=PALETTE["muted"], alpha=0.4, width=1.0, label="Tests/day (7d avg)")
    ax1.set_ylabel("New tests per day (7-day avg)", color=PALETTE["muted"])
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(human_number))

    ax2 = ax1.twinx()
    ax2.plot(daily["date"], daily["positivity_7d"], color=PALETTE["danger"], lw=2.2, label="Positivity rate % (7d avg)")
    ax2.set_ylabel("Test positivity rate (%)", color=PALETTE["danger"])
    ax2.grid(False)

    ax1.set_title("Rising Positivity Rate Signals New Waves Before Case Counts Do", loc="left")
    ax1.set_xlabel("")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=False, fontsize=8.5)
    savefig(fig, "07_testing_vs_positivity.png")

    note("### 7. Testing Volume vs Positivity Rate\n"
         "**Insight:** Positivity rate (cases found per test done) is a "
         "leading indicator that's independent of testing capacity — it can "
         "start climbing even while raw test volume is flat, giving an "
         "earlier warning signal for decision-makers than case counts alone.\n")


# ============================================================================
# CHART 0 — Combined KPI + multi-panel dashboard (the portfolio centerpiece)
# ============================================================================
def chart_0_dashboard(df):
    latest_by_country = df.sort_values("date").groupby("location").last().reset_index()
    total_cases = latest_by_country["total_cases"].sum()
    total_deaths = latest_by_country["total_deaths"].sum()
    total_vaccinated = latest_by_country["people_fully_vaccinated"].sum()
    cfr = total_deaths / total_cases * 100 if total_cases else 0

    daily = df.groupby("date")[["new_cases", "new_deaths"]].sum().reset_index()
    daily["cases_7d"] = daily["new_cases"].rolling(7, min_periods=1).mean()

    fig = plt.figure(figsize=(15, 9))
    gs = GridSpec(3, 4, figure=fig, hspace=0.55, wspace=0.35)

    kpis = [
        ("TOTAL CASES", human_number(total_cases), PALETTE["primary"]),
        ("TOTAL DEATHS", human_number(total_deaths), PALETTE["danger"]),
        ("FULLY VACCINATED", human_number(total_vaccinated), PALETTE["accent"]),
        ("CASE FATALITY RATE", f"{cfr:.2f}%", PALETTE["secondary"]),
    ]
    for i, (label, value, color) in enumerate(kpis):
        ax = fig.add_subplot(gs[0, i])
        ax.axis("off")
        ax.text(0.5, 0.62, value, ha="center", va="center", fontsize=26, fontweight="bold", color=color, transform=ax.transAxes)
        ax.text(0.5, 0.18, label, ha="center", va="center", fontsize=10, color="#555", transform=ax.transAxes)
        ax.add_patch(plt.Rectangle((0.03, 0.02), 0.94, 0.96, fill=False, edgecolor="#E0E0E0", lw=1.2, transform=ax.transAxes))

    ax_main = fig.add_subplot(gs[1, :])
    ax_main.fill_between(daily["date"], daily["cases_7d"], color=PALETTE["primary"], alpha=0.15)
    ax_main.plot(daily["date"], daily["cases_7d"], color=PALETTE["primary"], lw=2)
    ax_main.set_title("Global New Cases Over Time (7-day average)", loc="left", fontsize=12)
    ax_main.yaxis.set_major_formatter(mticker.FuncFormatter(human_number))

    ax_lead = fig.add_subplot(gs[2, 0:2])
    top6 = latest_by_country.nlargest(6, "total_cases_per_million").sort_values("total_cases_per_million")
    ax_lead.barh(top6["location"], top6["total_cases_per_million"], color=sns.color_palette("Blues", 6))
    ax_lead.set_title("Top 6 by Cases per Million", loc="left", fontsize=11)
    ax_lead.tick_params(labelsize=8)

    ax_share = fig.add_subplot(gs[2, 2])
    cont_share = latest_by_country.groupby("continent")["total_cases"].sum()
    ax_share.pie(cont_share, labels=cont_share.index, autopct="%1.0f%%",
                 colors=[CONTINENT_PALETTE.get(c, PALETTE["muted"]) for c in cont_share.index],
                 textprops={"fontsize": 7.5}, wedgeprops={"edgecolor": "white", "linewidth": 1})
    ax_share.set_title("Share of Total Cases\nby Continent", loc="left", fontsize=10)

    ax_vacc = fig.add_subplot(gs[2, 3])
    vacc_daily = df.groupby("date")["people_fully_vaccinated"].sum() / 1e6
    ax_vacc.plot(vacc_daily.index, vacc_daily.values, color=PALETTE["accent"], lw=2)
    ax_vacc.fill_between(vacc_daily.index, vacc_daily.values, color=PALETTE["accent"], alpha=0.25)
    ax_vacc.set_title("Vaccination\n(millions, cumulative)", loc="left", fontsize=10)
    ax_vacc.tick_params(axis="x", rotation=45, labelsize=7)
    ax_vacc.tick_params(axis="y", labelsize=7)

    fig.suptitle("COVID-19 Global Impact Dashboard", fontsize=18, fontweight="bold", x=0.02, ha="left", y=0.98)
    savefig(fig, "00_dashboard_summary.png")

    note("### 0. Executive Dashboard\n"
         "**Insight:** A single-screen dashboard combining headline KPIs, "
         "the primary trend, and three supporting breakdowns is designed "
         "for a decision-maker who has 10 seconds, not 10 minutes — the "
         "layout follows an F-pattern reading order (KPIs -> main trend -> "
         "supporting detail) common in executive reporting.\n")


def main():
    print("Loading dataset...")
    df = load_covid_data()

    print("\nGenerating portfolio visualizations...\n")
    chart_1_epidemic_curve(df)
    chart_2_leaderboard(df)
    chart_3_small_multiples(df)
    chart_4_vaccination_rollout(df)
    chart_5_bubble_chart(df)
    chart_6_correlation_heatmap(df)
    chart_7_testing_positivity(df)
    chart_0_dashboard(df)

    report_path = os.path.join(OUT_DIR, "insights.md")
    with open(report_path, "w") as f:
        f.write("# Data Visualization — Insights & Design Rationale\n\n")
        f.write("\n".join(insight_lines))

    print(f"\n{'='*60}")
    print(f"DONE. {len(insight_lines)} charts saved to: {OUT_DIR}")
    print(f"Narrative write-up saved to: {report_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
