from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import os
import json

from density import generate_density_map
from classifier import load_zones, count_people_per_zone, classify_risk

model = YOLO("yolov8n.pt")

def run_full_pipeline(image_path: str):
    print(f"\n--- FIFA Crowd Safety Pipeline ---")
    print(f"Analyzing: {image_path}")

    # Step 1: Detect people
    results = model(image_path, classes=[0], verbose=False)
    result = results[0]
    person_count = len(result.boxes)
    print(f"Total people detected: {person_count}")

    # Step 2: Generate density map
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    density = generate_density_map(result, img.shape)

    # Step 3: Zone classification
    zones_data = load_zones("ai/data/stadium_zones.json")
    zone_counts = count_people_per_zone(result, img.shape, zones_data)
    zone_counts = classify_risk(zone_counts)

    # Step 4: Print zone report
    print("\nZone Risk Report:")
    for zone_id, data in zone_counts.items():
        print(f"  Zone {zone_id}: {data['count']} people — {data['risk']} ({data['occupancy_pct']}% capacity)")

    # Step 5: Build final output image with 4 panels
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))

    # Panel 1: Original image
    axes[0][0].imshow(img_rgb)
    axes[0][0].set_title("Original Image")
    axes[0][0].axis("off")

    # Panel 2: Detections
    axes[0][1].imshow(cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB))
    axes[0][1].set_title(f"Person Detection — {person_count} people")
    axes[0][1].axis("off")

    # Panel 3: Density heatmap
    axes[1][0].imshow(img_rgb, alpha=0.5)
    axes[1][0].imshow(density, cmap="jet", alpha=0.6)
    axes[1][0].set_title("Density Heatmap — red = most crowded")
    axes[1][0].axis("off")

    # Panel 4: Zone risk map
    axes[1][1].imshow(img_rgb)
    risk_colors = {
        "GREEN": (0, 1, 0, 0.3),
        "YELLOW": (1, 1, 0, 0.3),
        "RED": (1, 0, 0, 0.3)
    }
    h, w = img.shape[:2]
    for zone in zones_data["zones"]:
        zid = zone["id"]
        data = zone_counts[zid]
        color = risk_colors[data["risk"]]
        x_px = zone["x_start"] * w
        y_px = zone["y_start"] * h
        width_px = (zone["x_end"] - zone["x_start"]) * w
        height_px = (zone["y_end"] - zone["y_start"]) * h
        rect = patches.Rectangle(
            (x_px, y_px), width_px, height_px,
            linewidth=2,
            edgecolor=color[:3],
            facecolor=color
        )
        axes[1][1].add_patch(rect)
        axes[1][1].text(
            x_px + width_px / 2,
            y_px + height_px / 2,
            f"Zone {zid}\n{data['count']} people\n{data['risk']}",
            ha="center", va="center",
            fontsize=9, fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.5)
        )
    axes[1][1].set_title("Zone Risk Analysis")
    axes[1][1].axis("off")

    plt.suptitle("FIFA 2026 Crowd Safety Monitor — Full Analysis", fontsize=16)
    plt.tight_layout()

    os.makedirs("ai/outputs", exist_ok=True)
    out_path = f"ai/outputs/full_analysis_{os.path.basename(image_path)}"
    plt.savefig(out_path, dpi=150)
    print(f"\nFull analysis saved to {out_path}")

    plt.show()

    return {
        "person_count": person_count,
        "zone_counts": zone_counts,
        "density_map": density
    }

if __name__ == "__main__":
    run_full_pipeline("ai/data/test_crowd.jpg")