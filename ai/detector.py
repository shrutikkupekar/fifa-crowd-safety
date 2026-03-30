from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
import os

# Load YOLOv8 nano model
# "nano" is the smallest + fastest version — perfect for CPU
model = YOLO("yolov8n.pt")

def detect_crowd(image_path: str, save_output: bool = True):
    # classes=[0] means only detect "person" class, ignore cars, bikes etc
    results = model(image_path, classes=[0], verbose=False)
    result = results[0]

    # Count how many people were detected
    person_count = len(result.boxes)

    # Draw bounding boxes on the image
    annotated = result.plot()

    # Convert BGR (OpenCV format) to RGB (matplotlib format)
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    if save_output:
        os.makedirs("ai/outputs", exist_ok=True)
        output_path = f"ai/outputs/detected_{os.path.basename(image_path)}"
        cv2.imwrite(output_path, annotated)
        print(f"Saved to {output_path}")

    print(f"People detected: {person_count}")

    # Show the result visually
    plt.figure(figsize=(12, 8))
    plt.imshow(annotated_rgb)
    plt.title(f"Detected: {person_count} people")
    plt.axis("off")
    plt.show()

    return person_count, annotated_rgb

if __name__ == "__main__":
    detect_crowd("ai/data/test_crowd.jpg")