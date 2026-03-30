from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
import numpy as np
import os

from density import generate_density_map

model = YOLO("yolov8n.pt")

def run_pipeline(image_path: str):
    print(f"Running pipeline on: {image_path}")

    # Step 1: Detect people
    results = model(image_path, classes=[0], verbose=False)
    result = results[0]
    person_count = len(result.boxes)
    print(f"People detected: {person_count}")

    # Step 2: Generate density map
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    density = generate_density_map(result, img.shape)

    # Step 3: Show everything together
    fig, axes = plt.subplots(1, 3, figsize=(20, 7))

    axes[0].imshow(img_rgb)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"Detections: {person_count} people")
    axes[1].axis("off")

    axes[2].imshow(img_rgb, alpha=0.5)
    axes[2].imshow(density, cmap="jet", alpha=0.6)
    axes[2].set_title("Density Heatmap")
    axes[2].axis("off")

    plt.suptitle("FIFA Crowd Safety — AI Pipeline", fontsize=14)
    plt.tight_layout()

    os.makedirs("ai/outputs", exist_ok=True)
    out_path = f"ai/outputs/pipeline_{os.path.basename(image_path)}"
    plt.savefig(out_path)
    print(f"Pipeline output saved to {out_path}")

    plt.show()

    return {
        "person_count": person_count,
        "density_map": density,
        "image_path": image_path
    }

if __name__ == "__main__":
    run_pipeline("ai/data/test_crowd.jpg")