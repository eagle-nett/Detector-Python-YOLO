# yolo_realtime.py
from ultralytics import YOLO
import cv2

# load pretrained model (yolov8n hoặc yolov8s, yolov8m tùy hiệu năng)
model = YOLO("yolov8n.pt")  # nếu chưa có sẽ tự tải (cần internet)

cap = cv2.VideoCapture(2)  # 0 = default webcam, hoặc đường dẫn file video
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps    = cap.get(cv2.CAP_PROP_FPS) or 20.0

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter("output_yolo.mp4", fourcc, fps, (width, height))

while True:
    ret, frame = cap.read()
    if not ret: break

    results = model(frame)[0]  # chạy inference
    boxes = results.boxes  # Boxes object

    # vẽ bounding box + label
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        cls  = int(box.cls[0])
        label = model.names[cls]
        text = f"{label} {conf:.2f}"
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
        cv2.putText(frame, text, (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

    out.write(frame)
    cv2.imshow("YOLOv8 Detection", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC để thoát
        break

cap.release()
out.release()
cv2.destroyAllWindows()
