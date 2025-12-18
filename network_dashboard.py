import pandas as pd
import streamlit as st
from sklearn.ensemble import IsolationForest


def load_data(csv_path: str) -> pd.DataFrame:
    """Load telemetry CSV and parse timestamps."""
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["device_id", "timestamp"])
    return df


def add_cpu_anomalies(
    df: pd.DataFrame,
    contamination: float = 0.05,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Use IsolationForest to flag unusual CPU usage values.
    Adds a 'cpu_anomaly' column where:
    - 1  = normal
    - -1 = anomaly
    """
    df = df.copy()
    model = IsolationForest(
        contamination=contamination,
        random_state=random_state,
    )
    X = df[["cpu_usage_percent"]]
    df["cpu_anomaly"] = model.fit_predict(X)
    return df


def add_health_status(
    df: pd.DataFrame,
    window: int = 5,
    cpu_high_threshold: float = 80.0,
    latency_high_threshold: float = 40.0,
) -> pd.DataFrame:
    """
    Simple trend-based "health" flag per row.

    A row is 'at_risk' if:
    - rolling average CPU over the last `window` points is high
    - rolling average latency over the last `window` points is high
    - and both averages are increasing compared to the previous step.
    """
    df = df.copy()

    grouped = df.groupby("device_id", group_keys=False)

    def _per_device_trend(device_df: pd.DataFrame) -> pd.DataFrame:
        device_df["cpu_roll_mean"] = (
            device_df["cpu_usage_percent"].rolling(window=window, min_periods=1).mean()
        )
        device_df["latency_roll_mean"] = (
            device_df["network_latency_ms"].rolling(window=window, min_periods=1).mean()
        )

        device_df["cpu_trend"] = device_df["cpu_roll_mean"].diff()
        device_df["latency_trend"] = device_df["latency_roll_mean"].diff()

        device_df["at_risk"] = (
            (device_df["cpu_roll_mean"] >= cpu_high_threshold)
            & (device_df["latency_roll_mean"] >= latency_high_threshold)
            & (device_df["cpu_trend"] > 0)
            & (device_df["latency_trend"] > 0)
        )

        return device_df

    return grouped.apply(_per_device_trend)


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
    Compute a simple 0–100 health score per device.

    Higher scores = healthier devices.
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

    def _linear_penalty(x: pd.Series, good: float, bad: float) -> pd.Series:
        penalty = (x - good) / (bad - good)
        return penalty.clip(lower=0.0, upper=1.0)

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

    return summary


def build_plain_english_reason(row: pd.Series, device_mean_cpu: float) -> str:
    """
    Plain-English explanation for why a CPU point looks unusual
    compared to this device's typical CPU level.
    """
    cpu = row["cpu_usage_percent"]
    timestamp = row["timestamp"]
    device_id = row["device_id"]

    diff = cpu - device_mean_cpu

    if diff > 25:
        base = (
            f"At {timestamp}, device {device_id} had CPU usage of {cpu:.1f}%, "
            f"which was much higher than its usual level of about {device_mean_cpu:.1f}%."
        )
    elif diff > 10:
        base = (
            f"At {timestamp}, device {device_id} had CPU usage of {cpu:.1f}%, "
            f"which was higher than its normal average of around {device_mean_cpu:.1f}%."
        )
    elif diff < -25:
        base = (
            f"At {timestamp}, device {device_id} had CPU usage of {cpu:.1f}%, "
            f"which was much lower than its usual level of about {device_mean_cpu:.1f}%."
        )
    elif diff < -10:
        base = (
            f"At {timestamp}, device {device_id} had CPU usage of {cpu:.1f}%, "
            f"which was lower than its normal average of around {device_mean_cpu:.1f}%."
        )
    else:
        base = (
            f"At {timestamp}, device {device_id} had CPU usage of {cpu:.1f}%, "
            f"which the model considered unusual compared to the overall pattern for this device."
        )

    extra_parts: list[str] = []

    if cpu >= 90:
        extra_parts.append(
            "CPU was close to maximum, which can indicate overload or a spike in workload."
        )
    elif cpu <= 10:
        extra_parts.append(
            "CPU was very low, which can indicate the device was almost idle compared to normal."
        )

    if extra_parts:
        base = base + " " + " ".join(extra_parts)

    return base


def explain_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a 'reason' column with plain-English explanations for each anomaly.
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    mean_cpu_by_device = (
        df.groupby("device_id")["cpu_usage_percent"].mean().to_dict()
    )

    anomalies = df[df["cpu_anomaly"] == -1].copy()
    if anomalies.empty:
        return anomalies

    reasons = []
    for _, row in anomalies.iterrows():
        device_mean_cpu = mean_cpu_by_device.get(
            row["device_id"], row["cpu_usage_percent"]
        )
        reasons.append(build_plain_english_reason(row, device_mean_cpu))

    anomalies["reason"] = reasons
    return anomalies


def main():
    st.title("Network Telemetry Dashboard (Beginner-Friendly)")
    st.write(
        "This dashboard visualizes network metrics, highlights unusual CPU usage, "
        "and shows a simple health status per device."
    )

    st.sidebar.header("Settings")
    csv_path = st.sidebar.text_input(
        "Telemetry CSV file",
        value="fake_telemetry.csv",
        help="Path to the CSV file generated by the telemetry script.",
    )

    contamination = st.sidebar.slider(
        "Expected fraction of CPU anomalies",
        min_value=0.01,
        max_value=0.20,
        value=0.05,
        step=0.01,
        help="Roughly how many points you expect to be 'weird' in CPU usage.",
    )

    cpu_threshold = st.sidebar.slider(
        "High CPU threshold (%)",
        min_value=50,
        max_value=100,
        value=80,
        step=5,
    )

    latency_threshold = st.sidebar.slider(
        "High latency threshold (ms)",
        min_value=10,
        max_value=100,
        value=40,
        step=5,
    )

    window = st.sidebar.slider(
        "Trend window (number of points)",
        min_value=3,
        max_value=20,
        value=5,
        step=1,
        help="How many recent points to look at when judging health trends.",
    )

    # Load and enrich the data.
    try:
        df = load_data(csv_path)
    except FileNotFoundError:
        st.error(f"Could not find CSV file at: {csv_path}")
        st.stop()

    df = add_cpu_anomalies(df, contamination=contamination)
    df = add_health_status(
        df,
        window=window,
        cpu_high_threshold=cpu_threshold,
        latency_high_threshold=latency_threshold,
    )

    # Per-device health scores (0–100) and anomaly explanations.
    health_scores = compute_health_scores(df)
    anomalies_with_reasons = explain_anomalies(df)

    if df.empty:
        st.warning("The CSV file appears to be empty.")
        st.stop()

    devices = df["device_id"].unique()
    selected_device = st.selectbox(
        "Select a device to explore",
        options=devices,
    )

    device_df = df[df["device_id"] == selected_device]

    tab_metrics, tab_anomalies, tab_health = st.tabs(
        ["Network metrics", "CPU anomalies", "Device health"]
    )

    with tab_metrics:
        st.subheader(f"Network metrics over time for {selected_device}")
        st.write(
            "Line chart of CPU, memory usage, latency, and packet loss. "
            "Use this to get an overall feel for how the device is behaving."
        )

        metrics_df = device_df.set_index("timestamp")[
            [
                "cpu_usage_percent",
                "memory_usage_percent",
                "network_latency_ms",
                "packet_loss_percent",
            ]
        ]
        st.line_chart(metrics_df)

    with tab_anomalies:
        st.subheader(f"CPU anomalies for {selected_device}")
        st.write(
            "Points in red are CPU readings that the IsolationForest model "
            "considers unusual compared to the rest."
        )

        # Map anomaly flag to a simple label for display.
        device_df = device_df.copy()
        device_df["anomaly_label"] = device_df["cpu_anomaly"].map(
            {1: "normal", -1: "anomaly"}
        )

        import altair as alt

        chart = (
            alt.Chart(device_df)
            .mark_circle(size=60)
            .encode(
                x="timestamp:T",
                y="cpu_usage_percent:Q",
                color=alt.condition(
                    "datum.anomaly_label == 'anomaly'",
                    alt.value("red"),
                    alt.value("steelblue"),
                ),
                tooltip=[
                    "timestamp:T",
                    "cpu_usage_percent:Q",
                    "anomaly_label:N",
                ],
            )
            .properties(height=350)
        )
        st.altair_chart(chart, width="stretch")

        # Plain-English explanations for anomalies on this device.
        device_anoms = anomalies_with_reasons[
            anomalies_with_reasons["device_id"] == selected_device
        ]
        if device_anoms.empty:
            st.info("No CPU anomalies detected for this device.")
        else:
            st.markdown("**Anomaly explanations (latest 20):**")
            st.write(
                "Each explanation compares the anomalous CPU reading to what is normal "
                "for this device."
            )
            show_cols = [
                "timestamp",
                "device_id",
                "cpu_usage_percent",
                "reason",
            ]
            st.dataframe(
                device_anoms.sort_values("timestamp", ascending=False)[show_cols].head(
                    20
                )
            )

        # Show all anomalies across all devices (like the terminal output, but in the dashboard).
        st.markdown("**All anomalies across all devices (table view):**")
        if anomalies_with_reasons.empty:
            st.info("No CPU anomalies detected in the dataset.")
        else:
            st.dataframe(
                anomalies_with_reasons.sort_values(
                    ["device_id", "timestamp"], ascending=[True, True]
                )[
                    [
                        "timestamp",
                        "device_id",
                        "cpu_usage_percent",
                        "reason",
                    ]
                ]
            )

    with tab_health:
        st.subheader("Device health status (simple trend-based view)")
        st.write(
            "A device is marked 'at_risk' when recent average CPU and latency are both "
            "high and still trending upward."
        )

        latest = (
            df.sort_values(["device_id", "timestamp"])
            .groupby("device_id")
            .tail(1)
        )

        st.write("Latest status per device (with health score 0–100):")

        latest_minimal = latest[
            [
                "device_id",
                "timestamp",
                "cpu_usage_percent",
                "network_latency_ms",
                "at_risk",
            ]
        ]

        # Join latest status with overall health scores.
        latest_with_scores = latest_minimal.merge(
            health_scores[["device_id", "health_score"]],
            on="device_id",
            how="left",
        )

        st.dataframe(latest_with_scores)

        st.write(
            "Higher health scores mean the device has lower average CPU and latency "
            "and fewer anomalies."
        )


if __name__ == "__main__":
    main()


