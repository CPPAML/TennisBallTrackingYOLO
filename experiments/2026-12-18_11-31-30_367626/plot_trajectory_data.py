import csv
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    csv_path = Path(__file__).resolve().with_name("trajectory.csv")

    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        required_columns = {"x_pixel", "y_pixel", "confidence"}
        missing_columns = required_columns - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                f"{csv_path.name} is missing columns: "
                f"{', '.join(sorted(missing_columns))}"
            )
        rows = list(reader)

    if not rows:
        raise ValueError(f"{csv_path.name} contains no trajectory data")

    plot_rows = [
        row for row in rows
        if all((row[column] or "").strip() for column in required_columns)
    ]
    if not plot_rows:
        raise ValueError(f"{csv_path.name} contains no rows with coordinates and confidence")

    x_pixels = [float(row["x_pixel"]) for row in plot_rows]
    y_pixels = [float(row["y_pixel"]) for row in plot_rows]
    confidences = [float(row["confidence"]) for row in plot_rows]
    print(f"Plotting {len(plot_rows)} detections; skipped {len(rows) - len(plot_rows)} rows without plot data.")

    figure, axes = plt.subplots()
    points = axes.scatter(
        x_pixels,
        y_pixels,
        c=confidences,
        cmap="viridis",
        vmin=0,
        vmax=1,
    )
    axes.set_title("Ball detections")
    axes.set_xlabel("x_pixel")
    axes.set_ylabel("y_pixel")
    axes.invert_yaxis()
    axes.set_aspect("equal", adjustable="box")
    figure.colorbar(points, ax=axes, label="Confidence")
    figure.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()