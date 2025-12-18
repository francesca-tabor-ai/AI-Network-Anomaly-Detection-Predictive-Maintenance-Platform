import pandas as pd


def load_with_anomalies(csv_path: str) -> pd.DataFrame:
    """
    Load telemetry CSV and (optionally) use an existing 'cpu_anomaly' column
    if it exists; otherwise, assume no anomalies (all normal).
    """
    df = pd.read_csv(csv_path)
    if "cpu_anomaly" not in df.columns:
        # If anomalies were not precomputed, treat all points as normal (1).
        df["cpu_anomaly"] = 1
    return df


def compute_health_scores(
    df: pd.DataFrame,
    cpu_good: float = 40.0,
    cpu_bad: float = 90.0,
    lat_good: float = 10.0,
    lat_bad: float = 100.0,
    w_cpu: float = 0.4,
    w_latency: float = 0.4,
    w_anomaly: float = 0.2,
) -> pd.DataFrame:
    """
    Compute a simple 0–100 health score per device based on:
    - Average CPU usage
    - Average network latency
    - Fraction of points flagged as anomalies

    Logic (kept deliberately simple and explainable):
    - First, compute per-device averages:
        * avg_cpu
        * avg_latency
        * anomaly_fraction = (# of anomaly points) / (total points)
    - Then map each metric to a 0–1 "penalty":
        * CPU penalty:
            - 0 when avg_cpu <= cpu_good (healthy CPU)
            - 1 when avg_cpu >= cpu_bad (very high CPU)
            - Linearly scaled between these two points.
        * Latency penalty:
            - 0 when avg_latency <= lat_good (low latency)
            - 1 when avg_latency >= lat_bad (very high latency)
            - Linearly scaled between these two points.
        * Anomaly penalty:
            - Directly use anomaly_fraction (e.g. 0.1 = 10% anomalies).
    - Overall penalty:
        overall_penalty = (
            w_cpu * cpu_penalty + w_latency * latency_penalty + w_anomaly * anomaly_fraction
        )
    - Health score:
        health_score = 100 * (1 - overall_penalty)
      and clipped to [0, 100].
    """
    df = df.copy()

    # Convert anomaly labels (-1, 1) to a 0/1 indicator.
    df["is_anomaly"] = (df["cpu_anomaly"] == -1).astype(int)

    grouped = df.groupby("device_id")

    summary = grouped.agg(
        avg_cpu=("cpu_usage_percent", "mean"),
        avg_latency=("network_latency_ms", "mean"),
        anomaly_fraction=("is_anomaly", "mean"),
        num_points=("cpu_usage_percent", "size"),
    ).reset_index()

    # Helper to linearly scale a value to [0, 1] between 'good' and 'bad' thresholds.
    def _linear_penalty(x: pd.Series, good: float, bad: float) -> pd.Series:
        # Values at or below 'good' have 0 penalty.
        # Values at or above 'bad' have 1 penalty.
        # Values in between are linearly scaled.
        penalty = (x - good) / (bad - good)
        penalty = penalty.clip(lower=0.0, upper=1.0)
        return penalty

    summary["cpu_penalty"] = _linear_penalty(summary["avg_cpu"], cpu_good, cpu_bad)
    summary["latency_penalty"] = _linear_penalty(
        summary["avg_latency"], lat_good, lat_bad
    )

    summary["overall_penalty"] = (
        w_cpu * summary["cpu_penalty"]
        + w_latency * summary["latency_penalty"]
        + w_anomaly * summary["anomaly_fraction"]
    )

    summary["health_score"] = (100 * (1 - summary["overall_penalty"])).clip(
        lower=0.0, upper=100.0
    )

    return summary[
        [
            "device_id",
            "avg_cpu",
            "avg_latency",
            "anomaly_fraction",
            "health_score",
            "num_points",
        ]
    ]


if __name__ == "__main__":
    INPUT_CSV = "fake_telemetry.csv"

    # In a simple flow, we assume anomalies are precomputed and saved into the CSV.
    # If they are not, all points will be treated as normal.
    df = load_with_anomalies(INPUT_CSV)
    scores = compute_health_scores(df)

    print("Device health scores (0–100):")
    print(scores.to_string(index=False, float_format=lambda x: f"{x:6.2f}"))



