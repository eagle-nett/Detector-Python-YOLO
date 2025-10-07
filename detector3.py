from ultralytics import YOLO
import cv2
import os
# có menu chọn 1 2 3 và nhận diện nâng cao - dùng model YOLOv8 pre-trained “yolov8n.pt” và mặc định chỉ hiển thị nhãn “person” (người)
#person, bicycle, car, motorbike, airplane, bus, train, truck,
#boat, traffic light, fire hydrant, stop sign, parking meter, bench,
#bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe,
#backpack, umbrella, handbag, tie, suitcase, frisbee, skis, snowboard,
##sports ball, kite, baseball bat, baseball glove, skateboard, surfboard,
#tennis racket, bottle, wine glass, cup, fork, knife, spoon, bowl,
#banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza,
#donut, cake, chair, couch, potted plant, bed, dining table, toilet,
#tv, laptop, mouse, remote, keyboard, cell phone, microwave, oven,
#toaster, sink, refrigerator, book, clock, vase, scissors, teddy bear,
#hair drier, toothbrush

def detect_image(model):
    path = input("📁 Nhập đường dẫn ảnh: ").strip('"')
    if not os.path.exists(path):
        print("❌ Không tìm thấy ảnh.")
        return
    results = model(path, show=True)
    results[0].show()  # hiển thị
    print("✅ Nhận diện xong!")

def detect_video(model):
    path = input("🎞 Nhập đường dẫn video: ").strip('"')
    if not os.path.exists(path):
        print("❌ Không tìm thấy video.")
        return
    results = model(path, show=True)
    print("✅ Nhận diện xong!")

def detect_webcam(model):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Không mở được webcam.")
        return
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame)
        annotated_frame = results[0].plot()
        cv2.imshow("Webcam Detection", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

def main():
    print("\n🔍 CHỌN CHẾ ĐỘ NHẬN DIỆN:")
    print("1 - Ảnh")
    print("2 - Video")
    print("3 - Webcam")
    choice = input("👉 Nhập lựa chọn: ")

    print("\n🚀 Đang tải mô hình YOLOv8x (chính xác cao hơn)...")
    model = YOLO("yolov8x.pt")  # bạn có thể đổi sang yolov11x.pt nếu đã cài

    if choice == "1":
        detect_image(model)
    elif choice == "2":
        detect_video(model)
    elif choice == "3":
        detect_webcam(model)
    else:
        print("❌ Lựa chọn không hợp lệ.")

if __name__ == "__main__":
    main()
