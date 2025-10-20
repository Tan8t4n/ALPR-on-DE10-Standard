from ultralytics import YOLO
import cv2

# --- Bước 1: Load mô hình YOLO đã huấn luyện ---
model = YOLO("best_v5n.pt")  # Thay bằng đường dẫn mô hình của bạn

# --- Bước 2: Đọc hình ảnh đầu vào ---
image_path = "plate184.jpg"  # Thay bằng đường dẫn hình ảnh
image = cv2.imread(image_path)

# --- Bước 3: Dự đoán vật thể trong ảnh ---
results = model(image)

# --- Bước 4: Vẽ bounding boxes lên ảnh ---
for r in results:
    for box in r.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])  # Tọa độ hộp
        cls_id = int(box.cls[0])  # ID lớp
        label = model.names[cls_id]  # Tên lớp
        conf = box.conf[0].item()  # Độ tin cậy

        # Vẽ hộp và label
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, f"{label} {conf:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

# --- Bước 5: Hiển thị ảnh kết quả ---
cv2.imshow("YOLO Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()