"""Worked example: download two ensembles from the practice API, analyse them
and draw a fan chart.

Start the server first (python src/ensemble_api_server.py), then run
    python src/ensemble_pipeline.py

The API address and token are read from the environment variables
API_BASE_URL and API_TOKEN; the defaults match the server's defaults.
"""
import os

import matplotlib

matplotlib.use("Agg")  # draw into files only; delete this line in Jupyter

import matplotlib.pyplot as plt
import pandas as pd
import requests

BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000/api/v1")
TOKEN = os.environ.get("API_TOKEN", "practice-token")


def make_session(token: str) -> requests.Session:
    """Return a session that sends the access token with every request."""
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {token}",
                            "Accept": "application/json"})
    return session


def get_json(session: requests.Session, path: str,
             params: dict | None = None) -> dict:
    """Send GET to BASE_URL + path and return the decoded JSON body.

    Raises requests.HTTPError if the server answers with a 4xx or 5xx code.
    """
    response = session.get(f"{BASE_URL}{path}", params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def fetch_observations(session: requests.Session, vector: str) -> pd.DataFrame:
    """Return the observations of one vector, indexed by date.

    Columns: value (the observed value d_i) and std (its standard deviation).
    """
    payload = get_json(session, f"/observations/{vector}")
    return pd.DataFrame({"value": payload["values"], "std": payload["std"]},
                        index=pd.to_datetime(payload["dates"]))


def fetch_vector(session: requests.Session, ensemble: str, vector: str,
                 page_size: int = 20) -> pd.DataFrame:
    """Download every page of one vector and return it in long format.

    Columns: realization, date, value. There is one row per realisation
    and date. A missing value (JSON null) becomes NaN.
    """
    rows = []
    page = 1
    while page is not None:
        payload = get_json(session, f"/ensembles/{ensemble}/vectors/{vector}",
                           params={"page": page, "page_size": page_size})
        for real in payload["realizations"]:
            for d, v in zip(payload["dates"], real["values"]):
                rows.append({"realization": real["realization"], "date": d, "value": v})
        page = payload["next_page"]
    long_df = pd.DataFrame(rows)
    long_df["date"] = pd.to_datetime(long_df["date"])
    long_df["value"] = long_df["value"].astype(float)
    return long_df


def drop_failed(long_df: pd.DataFrame) -> tuple[pd.DataFrame, list[int]]:
    """Remove every realisation that has at least one missing value.

    Returns the cleaned table and the sorted list of removed realisations.
    """
    is_missing = long_df["value"].isna()
    failed = sorted(long_df.loc[is_missing, "realization"].unique().tolist())
    keep = ~long_df["realization"].isin(failed)
    return long_df[keep], failed


def to_wide(long_df: pd.DataFrame) -> pd.DataFrame:
    """Reshape to one row per date and one column per realisation."""
    return long_df.pivot(index="date", columns="realization", values="value")


def industry_percentiles(wide: pd.DataFrame) -> pd.DataFrame:
    """Return P90, P50, P10 and the mean for every date.

    Industry convention: P90 is the value that is exceeded with
    probability 0.9, so P90 is the 10th percentile and P10 the 90th.
    """
    stats = wide.quantile([0.10, 0.50, 0.90], axis=1).T
    stats.columns = ["P90", "P50", "P10"]
    stats["mean"] = wide.mean(axis=1)
    return stats


def data_misfit(wide: pd.DataFrame, obs: pd.DataFrame) -> pd.Series:
    """Return J_j = sum_i ((d_i - y_ij) / sigma_i)^2 for every realisation j."""
    simulated = wide.loc[obs.index]            # only the observation dates
    residuals = simulated.sub(obs["value"], axis=0).div(obs["std"], axis=0)
    return (residuals ** 2).sum(axis=0)


def plot_fan_chart(stats: dict[str, pd.DataFrame], obs: pd.DataFrame,
                   path: str) -> None:
    """Draw the P90-P10 band and P50 of each ensemble, and the observations."""
    colours = {"prior": "tab:gray", "posterior": "tab:blue"}
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for name, table in stats.items():
        ax.fill_between(table.index, table["P90"], table["P10"],
                        color=colours[name], alpha=0.3, label=f"{name} P90 to P10")
        ax.plot(table.index, table["P50"], color=colours[name], lw=2,
                label=f"{name} P50")
    ax.errorbar(obs.index, obs["value"], yerr=obs["std"], fmt="o", color="k",
                ms=4, capsize=3, label="observed")
    ax.set_xlabel("date")
    ax.set_ylabel("field oil rate [Sm$^3$/day]")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    session = make_session(TOKEN)
    obs = fetch_observations(session, "FOPR")
    m = len(obs)

    stats = {}
    for name in ["prior", "posterior"]:
        long_df, failed = drop_failed(fetch_vector(session, name, "FOPR"))
        wide = to_wide(long_df)
        stats[name] = industry_percentiles(wide)
        misfit = data_misfit(wide, obs)
        print(f"{name}: {wide.shape[1]} realisations used, removed {failed}")
        print(stats[name].iloc[[0, 12, 24, 35]].round(1).to_string())
        print(f"normalised misfit J/m: median {misfit.median() / m:.2f}, "
              f"min {misfit.min() / m:.2f}, max {misfit.max() / m:.2f}\n")

    plot_fan_chart(stats, obs, "fan_chart.pdf")
    print("Saved the figure as fan_chart.pdf")


if __name__ == "__main__":
    main()
