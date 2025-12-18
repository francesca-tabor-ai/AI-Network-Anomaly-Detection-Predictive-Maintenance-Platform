import pandas as pd


def load_telemetry(csv_path: str) -> pd.DataFrame:
    """Load telemetry CSV into a DataFrame and parse timestamps."""
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["device_id", "timestamp"])
    return df


def compute_trend_flags(
    df: pd.DataFrame,
    window: int = 5,
    cpu_high_threshold: float = 80.0,
    latency_high_threshold: float = 40.0,
) -> pd.DataFrame:
    """
    Add simple trend-based risk flags for each device.

    Rules (no complex math, just averages and direction):
    - Compute rolling average of CPU and latency over the last `window` points.
    - If the latest rolling average CPU and latency are both above thresholds,
      and both have been increasing compared to earlier points in the window,
      mark the device as "at_risk".
    """
    df = df.copy()

    # Group by device to compute trends per device.
    grouped = df.groupby("device_id", group_keys=False)

    def _per_device_trend(device_df: pd.DataFrame) -> pd.DataFrame:
        # Rolling average of CPU and latency.
        device_df["cpu_roll_mean"] = (
            device_df["cpu_usage_percent"].rolling(window=window, min_periods=1).mean()
        )
        device_df["latency_roll_mean"] = (
            device_df["network_latency_ms"].rolling(window=window, min_periods=1).mean()
        )

        # Simple "direction" over time using difference between successive rolling means.
        device_df["cpu_trend"] = device_df["cpu_roll_mean"].diff()
        device_df["latency_trend"] = device_df["latency_roll_mean"].diff()

        # A point is "at risk" if:
        # - rolling averages are above high thresholds
        # - and recent trend is positive (increasing) for both CPU and latency
        device_df["at_risk"] = (
            (device_df["cpu_roll_mean"] >= cpu_high_threshold)
            & (device_df["latency_roll_mean"] >= latency_high_threshold)
            & (device_df["cpu_trend"] > 0)
            & (device_df["latency_trend"] > 0)
        )

        return device_df

    df_with_trend = grouped.apply(_per_device_trend)
    return df_with_trend


def summarize_risk(df_with_trend: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize latest risk status per device.
    """
    # Take the last row per device (most recent timestamp).
    latest = (
        df_with_trend.sort_values(["device_id", "timestamp"])
        .groupby("device_id")
        .tail(1)
    )
    return latest[["device_id", "timestamp", "cpu_usage_percent", "network_latency_ms", "at_risk"]]


if __name__ == "__main__":
    INPUT_CSV = "fake_telemetry.csv"

    telemetry_df = load_telemetry(INPUT_CSV)
    df_with_trend = compute_trend_flags(telemetry_df)
    summary = summarize_risk(df_with_trend)

    print("Latest risk assessment per device:")
    print(summary.to_string(index=False))



