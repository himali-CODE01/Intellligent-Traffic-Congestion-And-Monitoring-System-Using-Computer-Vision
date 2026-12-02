
import os
import cv2
import pandas as pd
from ultralytics import YOLO

# Project paths
INPUT_VIDEO = "videos/traffic_india.mp4"
OUTPUT_DIR = "results"
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "traffic_data.csv")
OUTPUT_VIDEO = os.path.join(OUTPUT_DIR, "detected_traffic.mp4")

# YOLO vehicle classes
VEHICLE_CLASSES = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

def classify_congestion(total):
    if total <= 7:
        return "LOW"
    elif total <= 14:
        return "MEDIUM"
    return "HIGH"

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(INPUT_VIDEO):
        raise FileNotFoundError(
            f"Input video not found: {INPUT_VIDEO}. "
            "Place traffic_india.mp4 inside the videos folder."
        )

    print("Loading YOLOv8n model...")
    model = YOLO("yolov8n.pt")

    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        raise RuntimeError("Could not open input video.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        OUTPUT_VIDEO,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    records = []
    frame_number = 0

    print("Processing video...")

    while True:
        success, frame = cap.read()
        if not success:
            break

        results = model.predict(
            frame,
            conf=0.35,
            classes=list(VEHICLE_CLASSES.keys()),
            verbose=False
        )

        counts = {name: 0 for name in VEHICLE_CLASSES.values()}

        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                if class_id in VEHICLE_CLASSES:
                    counts[VEHICLE_CLASSES[class_id]] += 1

        total = sum(counts.values())
        congestion = classify_congestion(total)

        annotated = results[0].plot()
        cv2.putText(
            annotated,
            f"Vehicles: {total} | Congestion: {congestion}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2
        )

        writer.write(annotated)

        records.append({
            "Frame": frame_number,
            **counts,
            "Total_Vehicles": total,
            "Congestion_Level": congestion
        })

        frame_number += 1

        if frame_number % 25 == 0:
            print(f"Processed {frame_number} frames")

    cap.release()
    writer.release()

    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_CSV, index=False)

    print("\nProcessing completed.")
    print(f"Frames processed: {frame_number}")
    print(f"CSV saved: {OUTPUT_CSV}")
    print(f"Annotated video saved: {OUTPUT_VIDEO}")

if __name__ == "__main__":
    main()
