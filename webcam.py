from ultralytics import YOLO
import cv2

def main():
    print("🔍 Loading YOLO model...")
    model = YOLO(r"C:\Users\shres\OneDrive\Desktop\Garbage_Detection_Demo\Garbage_detection\best.pt")  # Ensure best.pt is in same folder

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Error: Could not open webcam.")
        return

    print("✅ Webcam started! Press 'Q' to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Failed to grab frame.")
            break

        # Run YOLO prediction
        results = model(frame)

        # Get detections and draw bounding boxes manually with label
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            conf = float(box.conf[0])

            # Get coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Draw rectangle and label
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} ({conf:.2f})", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Show frame
        cv2.imshow("🟢 YOLOv8 Object Detection", frame)

        # Exit with 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("👋 Exiting...")
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
