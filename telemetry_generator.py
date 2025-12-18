import csv
import random
from datetime import datetime, timedelta


def generate_fake_telemetry_row(device_id: str, base_time: datetime) -> dict:
    """
    Generate a single row of fake network telemetry data.

    :param device_id: Identifier of the network device.
    :param base_time: Timestamp to use for this record.
    :return: Dictionary representing one telemetry record.
    """
    cpu_usage = round(random.uniform(5.0, 95.0), 2)  # Percent
    memory_usage = round(random.uniform(10.0, 90.0), 2)  # Percent

    # Latency in milliseconds, with a bias toward "normal" small values
    network_latency = round(random.gauss(mu=20.0, sigma=10.0), 2)
    network_latency = max(network_latency, 0.0)  # Latency cannot be negative

    # Packet loss as percentage, usually very small
    packet_loss = round(abs(random.gauss(mu=0.2, sigma=0.3)), 3)
    packet_loss = min(packet_loss, 100.0)  # Sanity cap

    return {
        "timestamp": base_time.isoformat(),
        "device_id": device_id,
        "cpu_usage_percent": cpu_usage,
        "memory_usage_percent": memory_usage,
        "network_latency_ms": network_latency,
        "packet_loss_percent": packet_loss,
    }


def generate_telemetry_csv(
    output_path: str,
    num_devices: int = 5,
    rows_per_device: int = 100,
    start_time: datetime | None = None,
    interval_seconds: int = 60,
) -> None:
    """
    Generate fake telemetry for multiple devices and save it as a CSV file.

    :param output_path: File path of the CSV to create.
    :param num_devices: How many unique devices to simulate.
    :param rows_per_device: How many rows to generate per device.
    :param start_time: Starting timestamp for the first record.
    :param interval_seconds: Time gap between consecutive records of the same device.
    """
    if start_time is None:
        start_time = datetime.utcnow()

    fieldnames = [
        "timestamp",
        "device_id",
        "cpu_usage_percent",
        "memory_usage_percent",
        "network_latency_ms",
        "packet_loss_percent",
    ]

    with open(output_path, mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

        for device_index in range(1, num_devices + 1):
            device_id = f"device-{device_index:03d}"
            for row_index in range(rows_per_device):
                # Each successive row for a device moves forward in time.
                current_time = start_time + timedelta(
                    seconds=row_index * interval_seconds
                )
                row = generate_fake_telemetry_row(device_id, current_time)
                writer.writerow(row)


if __name__ == "__main__":
    # Customize these values as needed.
    OUTPUT_FILE = "fake_telemetry.csv"
    NUM_DEVICES = 5
    ROWS_PER_DEVICE = 100
    INTERVAL_SECONDS = 60  # 1 minute between measurements per device

    generate_telemetry_csv(
        output_path=OUTPUT_FILE,
        num_devices=NUM_DEVICES,
        rows_per_device=ROWS_PER_DEVICE,
        interval_seconds=INTERVAL_SECONDS,
    )

    print(f"Fake telemetry CSV created at: {OUTPUT_FILE}")


