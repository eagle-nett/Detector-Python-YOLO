# 🧠 YOLO Object Detector
[![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-ultralytics-brightgreen?logo=yolo)](https://github.com/ultralytics/ultralytics)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-red?logo=opencv)](https://opencv.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

> Ứng dụng **AI (Trí tuệ nhân tạo)** trong lĩnh vực **Computer Vision**, sử dụng mô hình **YOLOv8** để nhận diện con người, động vật, phương tiện và các vật thể khác trong **ảnh**, **video** hoặc **webcam** theo thời gian thực.

---
![result_image](https://github.com/user-attachments/assets/79cc7c12-08b9-44ce-a8ad-ecc8bf8caa9a)

## 🚀 Giới thiệu

**YOLO Object Detector** cho phép bạn:
- 📸 **Ảnh** → tải lên file ảnh để nhận diện & thống kê đối tượng.  
- 🎞️ **Video** → quét video, hiển thị khung nhận diện theo thời gian thực.  
- 🎥 **Webcam** → bật camera để phát hiện người & vật thể trực tiếp.

Ngoài ra, bạn có thể **lọc theo loại đối tượng cụ thể**  
(ví dụ: `person`, `car`, `dog`,....) hoặc chọn `all` để nhận diện toàn bộ.

Kết quả hiển thị trực quan bằng khung màu bao quanh từng đối tượng, kèm **thống kê chi tiết cuối cùng**.

<img width="1311" height="245" alt="image" src="https://github.com/user-attachments/assets/ede4cc97-0511-4eb3-bd61-7ff223acb5c5" />

---

## ⚙️ Công nghệ sử dụng

| Thành phần | Mô tả |
|-------------|-------|
| 🐍 **Python 3.9+** | Ngôn ngữ chính của dự án |
| 🤖 **YOLOv8 (yolov8n.pt)** | Mô hình Deep Learning do Ultralytics phát triển |
| 🎥 **OpenCV** | Hiển thị ảnh, video và webcam |
| 🔢 **collections.Counter** | Thống kê đối tượng được nhận diện |

---

## ✨ Tính năng nổi bật

✅ Nhận diện **ảnh**, **video** hoặc **webcam**  
✅ Lọc đối tượng theo loại (`person`, `car`, `dog`, `all`, …)  
✅ Thống kê **tổng số lượng đối tượng phát hiện được**  
✅ Giao diện **console thân thiện**, dễ sử dụng  
✅ Dễ mở rộng sang web UI hoặc API phục vụ ứng dụng lớn hơn

<img width="1354" height="813" alt="image" src="https://github.com/user-attachments/assets/3739b0e2-c2ad-4bbb-946c-86bd9622691b" />

---

## 💡 Ứng dụng thực tế (MỞ RỘNG)

- 🧍‍♂️ Hệ thống **giám sát an ninh**  
- 🚶‍♀️ **Đếm người** ra vào khu vực  
- 🚗 **Phân tích lưu lượng xe cộ**  
- 🏭 **Phân loại sản phẩm, đồ vật** trong nhà máy  
- 🎓 Ứng dụng **học tập & trình diễn AI** cơ bản  

---
### model này thực ra có thể nhận diện 80 loại đối tượng (theo tập COCO), gồm:

person, bicycle, car, motorbike, airplane, bus, train, truck,
boat, traffic light, fire hydrant, stop sign, parking meter, bench,
bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe,
backpack, umbrella, handbag, tie, suitcase, frisbee, skis, snowboard,
sports ball, kite, baseball bat, baseball glove, skateboard, surfboard,
tennis racket, bottle, wine glass, cup, fork, knife, spoon, bowl,
banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza,
donut, cake, chair, couch, potted plant, bed, dining table, toilet,
tv, laptop, mouse, remote, keyboard, cell phone, microwave, oven,
toaster, sink, refrigerator, book, clock, vase, scissors, teddy bear,
hair drier, toothbrush

## 🧩 Cài đặt & Chạy thử

### 1️⃣ Cài thư viện cần thiết
```bash
pip install ultralytics opencv-python
```
1&2. yolov8n.pt → nhanh, nhẹ

3&4. yolov8x.pt → chính xác cao nhất

| Phiên bản   | Tên file     | Tốc độ (FPS) | Độ chính xác          | Kích thước file | Gợi ý dùng                         |
| ----------- | ------------ | ------------ | --------------------- | --------------- | ---------------------------------- |
| **YOLOv8n** | `yolov8n.pt` | ⚡ Rất nhanh  | 🟡 Trung bình         | ~6 MB           | Máy yếu, test nhanh                |
| **YOLOv8s** | `yolov8s.pt` | Nhanh        | Khá tốt               | ~20 MB          | Laptop tầm trung                   |
| **YOLOv8m** | `yolov8m.pt` | Trung bình   | 🟢 Tốt                | ~50 MB          | Dùng ổn định                       |
| **YOLOv8l** | `yolov8l.pt` | Chậm hơn     | 🟢 Rất tốt            | ~80 MB          | Khi cần chính xác hơn              |
| **YOLOv8x** | `yolov8x.pt` | 🐢 Chậm nhất | 🔵 Chính xác cao nhất | ~130 MB         | Khi cần độ chính xác cao, GPU mạnh |

