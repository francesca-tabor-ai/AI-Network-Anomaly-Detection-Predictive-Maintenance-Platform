import pandas as pd
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt


def detect_cpu_anomalies(
    csv_path: str,
    contamination: float = 0.05,
    random_state: int = 42,
):
    """
    Detect unusual CPU usage values in a telemetry CSV file using IsolationForest.

    :param csv_path: Path to the CSV file with telemetry data.
    :param contamination: Expected fraction of anomalous points in the data.
    :param random_state: Seed for reproducibility.
    :return: DataFrame with an extra column 'cpu_anomaly' (-1 = anomaly, 1 = normal).
    """
    # Load the CSV into a DataFrame.
    df = pd.read_csv(csv_path)

    # Convert timestamp to datetime for nicer plotting.
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Use only the CPU usage column as our feature for simplicity.
    X = df[["cpu_usage_percent"]]

    # Create and fit the IsolationForest model.
    model = IsolationForest(
        contamination=contamination,
        random_state=random_state,
    )
    model.fit(X)

    # Predict anomalies: -1 = anomaly, 1 = normal
    df["cpu_anomaly"] = model.predict(X)

    return df


if __name__ == "__main__":
    INPUT_CSV = "fake_telemetry.csv"

    # Run anomaly detection.
    result_df = detect_cpu_anomalies(INPUT_CSV, contamination=0.05)

    # Show the rows flagged as anomalies (unusual CPU values).
    anomalies = result_df[result_df["cpu_anomaly"] == -1]

    print("Detected CPU usage anomalies:")
    # Limit printed columns to keep output readable.
    print(
        anomalies[
            ["timestamp", "device_id", "cpu_usage_percent", "cpu_anomaly"]
        ].head(20)
    )

    # --- Plot CPU usage over time, highlighting anomalies in red ---
    plt.figure(figsize=(10, 5))

    # Normal points (label = 1) in blue.
    normal = result_df[result_df["cpu_anomaly"] == 1]
    plt.scatter(
        normal["timestamp"],
        normal["cpu_usage_percent"],
        s=15,
        c="blue",
        label="Normal",
        alpha=0.7,
    )

    # Anomalies (label = -1) in red.
    plt.scatter(
        anomalies["timestamp"],
        anomalies["cpu_usage_percent"],
        s=30,
        c="red",
        label="Anomaly",
        alpha=0.9,
    )

    plt.title("CPU Usage Over Time with Anomalies Highlighted")
    plt.xlabel("Time")
    plt.ylabel("CPU Usage (%)")
    plt.legend()
    plt.tight_layout()
    plt.show()



