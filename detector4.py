from ultralytics import YOLO
import cv2
import os
from collections import Counter
#nâng cấp script thành phiên bản “pro 
# 1. Menu chọn 3 chế độ: Ảnh / Video / Webcam 
# 2.Chọn loại đối tượng muốn nhận diện (vd: “person”, “car”, “dog”, hoặc “all”)
# 3. Hiển thị hình nhận diện + Thống kê tổng số đối tượng mỗi loại sau khi xong
# --- Nhận diện Ảnh ---
def detect_image(model, target_class):
    path = input("📁 Nhập đường dẫn ảnh: ").strip('"')
    if not os.path.exists(path):
        print("❌ Không tìm thấy ảnh.")
        return
    results = model(path)
    result = results[0]
    names = model.names

    # Lọc kết quả
    detected_classes = [names[int(cls)] for cls in result.boxes.cls]
    if target_class != "all":
        filtered = [c for c in detected_classes if c.lower() == target_class.lower()]
    else:
        filtered = detected_classes

    # Vẽ ảnh
    annotated = result.plot()
    cv2.imshow("Nhận diện ảnh", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Thống kê
    print("\n📊 KẾT QUẢ THỐNG KÊ:")
    count = Counter(filtered)
    if not count:
        print("❌ Không tìm thấy đối tượng phù hợp.")
    else:
        for obj, num in count.items():
            print(f"- {obj}: {num}")
    print("✅ Hoàn thành!")

# --- Nhận diện Video ---
def detect_video(model, target_class):
    path = input("🎞 Nhập đường dẫn video: ").strip('"')
    if not os.path.exists(path):
        print("❌ Không tìm thấy video.")
        return

    results = model(path, stream=True)
    total_detected = []

    for r in results:
        frame = r.plot()
        names = model.names
        detected_classes = [names[int(cls)] for cls in r.boxes.cls]
        if target_class != "all":
            filtered = [c for c in detected_classes if c.lower() == target_class.lower()]
        else:
            filtered = detected_classes
        total_detected.extend(filtered)
        cv2.imshow("Nhận diện Video", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()
    print("\n📊 KẾT QUẢ THỐNG KÊ:")
    count = Counter(total_detected)
    for obj, num in count.items():
        print(f"- {obj}: {num}")
    print("✅ Hoàn thành!")

# --- Nhận diện Webcam ---
def detect_webcam(model, target_class):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Không mở được webcam.")
        return
    total_detected = []
    print("Nhấn 'q' để thoát.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame)
        names = model.names
        detected_classes = [names[int(cls)] for cls in results[0].boxes.cls]
        if target_class != "all":
            filtered = [c for c in detected_classes if c.lower() == target_class.lower()]
        else:
            filtered = detected_classes
        total_detected.extend(filtered)

        annotated = results[0].plot()
        cv2.imshow("Nhận diện Webcam", annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n📊 KẾT QUẢ THỐNG KÊ:")
    count = Counter(total_detected)
    for obj, num in count.items():
        print(f"- {obj}: {num}")
    print("✅ Hoàn thành!")

# --- Menu chính ---
def main():
    print("\n🔍 CHỌN CHẾ ĐỘ NHẬN DIỆN:")
    print("1 - Ảnh")
    print("2 - Video")
    print("3 - Webcam")
    choice = input("👉 Nhập lựa chọn: ")

    print("\n🚀 Đang tải mô hình YOLOv8x (chính xác cao)...")
    model = YOLO("yolov8x.pt")

    print("\n🎯 Nhập loại đối tượng muốn nhận diện (ví dụ: person, car, dog, all):")
    target_class = input("👉 Nhập loại: ").strip().lower()

    if choice == "1":
        detect_image(model, target_class)
    elif choice == "2":
        detect_video(model, target_class)
    elif choice == "3":
        detect_webcam(model, target_class)
    else:
        print("❌ Lựa chọn không hợp lệ.")

if __name__ == "__main__":
    main()
