import numpy as np
import matplotlib.pyplot as plt
import cv2
import os

def generate_density_map(yolo_result, image_shape):
    h, w = image_shape[:2]
    density = np.zeros((h, w), dtype=np.float32)

    for box in yolo_result.boxes.xywh:
        cx, cy = int(box[0]), int(box[1])

        # Make sure the center point is within image bounds
        cx = min(max(cx, 0), w - 1)
        cy = min(max(cy, 0), h - 1)

        # Place a Gaussian blob at each detected person's center
        # Think of it like dropping a "heat drop" at each person's location
        y_grid, x_grid = np.ogrid[0:h, 0:w]
        sigma = 30  # controls how wide the heat spreads
        gaussian = np.exp(-((x_grid - cx)**2 + (y_grid - cy)**2) / (2 * sigma**2))
        density += gaussian

    return density

def visualize_density(image_path: str, yolo_result, save_output: bool = True):
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    density = generate_density_map(yolo_result, img.shape)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    axes[0].imshow(img_rgb)
    axes[0].set_title(f"Original — {len(yolo_result.boxes)} people detected")
    axes[0].axis("off")

    axes[1].imshow(img_rgb, alpha=0.5)
    axes[1].imshow(density, cmap="jet", alpha=0.6)
    axes[1].set_title("Density Heatmap — red = most crowded")
    axes[1].axis("off")

    plt.tight_layout()

    if save_output:
        os.makedirs("ai/outputs", exist_ok=True)
        out_path = f"ai/outputs/heatmap_{os.path.basename(image_path)}"
        plt.savefig(out_path)
        print(f"Heatmap saved to {out_path}")

    plt.show()
    return density

if __name__ == "__main__":
    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")
    results = model("ai/data/test_crowd.jpg", classes=[0], verbose=False)
    visualize_density("ai/data/test_crowd.jpg", results[0])