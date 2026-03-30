import json
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

def load_zones(zones_path: str):
    with open(zones_path, "r") as f:
        return json.load(f)

def count_people_per_zone(yolo_result, image_shape, zones_data):
    h, w = image_shape[:2]
    zone_counts = {}

    for zone in zones_data["zones"]:
        zone_counts[zone["id"]] = {
            "name": zone["name"],
            "count": 0,
            "max_capacity": zone["max_capacity"]
        }

    # For each detected person, figure out which zone they are in
    for box in yolo_result.boxes.xywh:
        cx = float(box[0]) / w  # convert to percentage
        cy = float(box[1]) / h  # convert to percentage

        for zone in zones_data["zones"]:
            if (zone["x_start"] <= cx <= zone["x_end"] and
                zone["y_start"] <= cy <= zone["y_end"]):
                zone_counts[zone["id"]]["count"] += 1
                break

    return zone_counts

def classify_risk(zone_counts):
    for zone_id, data in zone_counts.items():
        occupancy = data["count"] / data["max_capacity"]

        if occupancy < 0.6:
            data["risk"] = "GREEN"
            data["occupancy_pct"] = round(occupancy * 100, 1)
        elif occupancy < 0.85:
            data["risk"] = "YELLOW"
            data["occupancy_pct"] = round(occupancy * 100, 1)
        else:
            data["risk"] = "RED"
            data["occupancy_pct"] = round(occupancy * 100, 1)

    return zone_counts

def visualize_zones(image_path: str, yolo_result, zone_counts, zones_data):
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]

    fig, ax = plt.subplots(1, 1, figsize=(14, 9))
    ax.imshow(img_rgb)

    risk_colors = {
        "GREEN": (0, 1, 0, 0.3),
        "YELLOW": (1, 1, 0, 0.3),
        "RED": (1, 0, 0, 0.3)
    }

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
            facecolor=color,
        )
        ax.add_patch(rect)

        # Add zone label
        ax.text(
            x_px + width_px / 2,
            y_px + height_px / 2,
            f"Zone {zid}\n{data['count']} people\n{data['occupancy_pct']}%\n{data['risk']}",
            ha="center", va="center",
            fontsize=9, fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.5)
        )

    ax.set_title("FIFA Crowd Safety — Zone Risk Analysis", fontsize=14)
    ax.axis("off")

    os.makedirs("ai/outputs", exist_ok=True)
    out_path = f"ai/outputs/zones_{os.path.basename(image_path)}"
    plt.savefig(out_path)
    print(f"Zone analysis saved to {out_path}")

    plt.show()
    return zone_counts

if __name__ == "__main__":
    from ultralytics import YOLO

    model = YOLO("yolov8n.pt")
    results = model("ai/data/test_crowd.jpg", classes=[0], verbose=False)

    zones_data = load_zones("ai/data/stadium_zones.json")
    zone_counts = count_people_per_zone(results[0], results[0].orig_img.shape, zones_data)
    zone_counts = classify_risk(zone_counts)

    print("\nZone Risk Report:")
    for zone_id, data in zone_counts.items():
        print(f"  Zone {zone_id}: {data['count']} people — {data['risk']} ({data['occupancy_pct']}% capacity)")

    visualize_zones("ai/data/test_crowd.jpg", results[0], zone_counts, zones_data)