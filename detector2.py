import cv2
import os
from ultralytics import YOLO
# có menu chọn 1 2 3 nhưng mới nhận diện cơ bản
# ========== CẤU HÌNH ==========
MODEL_PATH = "yolov8n.pt"  # bạn có thể đổi sang yolov8s.pt nếu muốn chính xác hơn
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load model YOLO
model = YOLO(MODEL_PATH)

def detect_image():
    image_path = input("Nhập đường dẫn ảnh (ví dụ: test.jpg): ").strip('"')
    if not os.path.exists(image_path):
        print("❌ Không tìm thấy file ảnh!")
        return

    results = model(image_path, show=True)
    save_path = os.path.join(OUTPUT_DIR, "result_image.jpg")
    results[0].save(filename=save_path)
    print(f"✅ Kết quả đã lưu tại: {save_path}")

def detect_video():
    video_path = input("Nhập đường dẫn video (ví dụ: video.mp4): ").strip('"')
    if not os.path.exists(video_path):
        print("❌ Không tìm thấy file video!")
        return

    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0

    output_path = os.path.join(OUTPUT_DIR, "result_video.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print("🎥 Đang xử lý video, nhấn ESC để dừng sớm...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)[0]
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            label = f"{model.names[cls]} {conf:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(frame, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

        out.write(frame)
        cv2.imshow("YOLOv8 Video Detection", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"✅ Kết quả video đã lưu tại: {output_path}")

def detect_webcam():
    print("📷 Đang mở webcam...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Không tìm thấy webcam! Hãy cắm webcam và thử lại.")
        return

    print("Nhấn ESC để thoát.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)[0]
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            label = f"{model.names[cls]} {conf:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(frame, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

        cv2.imshow("YOLOv8 Webcam Detection", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

def main():
    while True:
        print("\n==============================")
        print("🔍 CHỌN CHẾ ĐỘ NHẬN DIỆN:")
        print("1️⃣  Ảnh (Image)")
        print("2️⃣  Video")
        print("3️⃣  Webcam (nếu có)")
        print("0️⃣  Thoát")
        print("==============================")
        choice = input("Chọn: ").strip()

        if choice == "1":
            detect_image()
        elif choice == "2":
            detect_video()
        elif choice == "3":
            detect_webcam()
        elif choice == "0":
            print("👋 Thoát chương trình.")
            break
        else:
            print("⚠️ Vui lòng chọn 1, 2, 3 hoặc 0!")

if __name__ == "__main__":
    main()
