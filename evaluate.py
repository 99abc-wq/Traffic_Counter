import csv
from collections import Counter


def evaluate(csv_path, manual_vehicles, manual_pedestrians):
    counts = Counter()
    with open(csv_path, mode="r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            counts[row["category"]] += 1

    auto_v = counts["Vehicle"]
    auto_p = counts["Pedestrian"]

    def accuracy(auto, manual):
        if manual == 0:
            return 100.0 if auto == 0 else 0.0
        return max(0.0, (1.0 - abs(auto - manual) / manual) * 100.0)

    print(
        f"Vehicles    -> Manual: {manual_vehicles}, Auto: {auto_v}, "
        f"Error: {auto_v - manual_vehicles:+d}, Accuracy: {accuracy(auto_v, manual_vehicles):.2f}%"
    )
    print(
        f"Pedestrians -> Manual: {manual_pedestrians}, Auto: {auto_p}, "
        f"Error: {auto_p - manual_pedestrians:+d}, Accuracy: {accuracy(auto_p, manual_pedestrians):.2f}%"
    )


if __name__ == "__main__":
    print("=== 1. Highway Traffic (traffic.mp4) ===")
    evaluate("Outputs/counts.csv", manual_vehicles=15, manual_pedestrians=0)

    print("\n=== 2. Crowded Street (pedestrians.mp4) ===")
    evaluate("Outputs/pedestrian_counts.csv", manual_vehicles=1, manual_pedestrians=8)

    print("\n=== 3. Urban Crosswalk (traffic-1.mp4) ===")
    evaluate(
        "Outputs/mixed_counts.csv",
        manual_vehicles=14,
        manual_pedestrians=31,
    )