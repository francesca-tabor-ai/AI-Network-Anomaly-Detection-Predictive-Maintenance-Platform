import pandas as pd
from sklearn.ensemble import IsolationForest


def detect_cpu_anomalies(
    csv_path: str,
    contamination: float = 0.05,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Load telemetry, run IsolationForest on CPU usage, and return a DataFrame
    with a 'cpu_anomaly' column (-1 = anomaly, 1 = normal).
    """
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    model = IsolationForest(
        contamination=contamination,
        random_state=random_state,
    )

    X = df[["cpu_usage_percent"]]
    df["cpu_anomaly"] = model.fit_predict(X)
    return df


def build_plain_english_reason(row: pd.Series, device_mean_cpu: float) -> str:
    """
    Create a simple English sentence explaining why this point looks unusual.
    The IsolationForest model uses the overall CPU distribution, but here we
    explain it in terms of this device's normal CPU level.
    """
    cpu = row["cpu_usage_percent"]
    timestamp = row["timestamp"]
    device_id = row["device_id"]

    diff = cpu - device_mean_cpu

    # Start with a base description of what happened.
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
        # If it's not far from the mean but still flagged, keep the wording generic.
        base = (
            f"At {timestamp}, device {device_id} had CPU usage of {cpu:.1f}%, "
            f"which the model considered unusual compared to the overall pattern for this device."
        )

    # Optionally add an extra hint if CPU is extremely high or low in absolute terms.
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
    For each anomaly, add a 'reason' column with plain-English explanation.
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Compute each device's typical CPU level.
    mean_cpu_by_device = (
        df.groupby("device_id")["cpu_usage_percent"].mean().to_dict()
    )

    anomalies = df[df["cpu_anomaly"] == -1].copy()
    if anomalies.empty:
        return anomalies

    reasons = []
    for _, row in anomalies.iterrows():
        device_mean_cpu = mean_cpu_by_device.get(row["device_id"], row["cpu_usage_percent"])
        reasons.append(build_plain_english_reason(row, device_mean_cpu))

    anomalies["reason"] = reasons
    return anomalies


if __name__ == "__main__":
    INPUT_CSV = "fake_telemetry.csv"

    df_with_flags = detect_cpu_anomalies(INPUT_CSV, contamination=0.05)
    anomalies_with_reasons = explain_anomalies(df_with_flags)

    if anomalies_with_reasons.empty:
        print("No CPU anomalies were detected.")
    else:
        print("CPU anomalies with explanations:")
        for _, row in anomalies_with_reasons.iterrows():
            print(
                f"- {row['timestamp']} | {row['device_id']} | CPU={row['cpu_usage_percent']:.1f}%"
            )
            print(f"  Explanation: {row['reason']}")



