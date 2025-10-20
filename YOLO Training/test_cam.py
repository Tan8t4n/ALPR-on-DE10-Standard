from ultralytics import YOLO
import cv2

# --- Bước 1: Load mô hình YOLO đã huấn luyện ---
model = YOLO("best_v8.pt")  # Thay bằng đường dẫn mô hình của bạn

# --- Bước 2: Khởi tạo webcam ---
cap = cv2.VideoCapture(0)  # 0 = webcam mặc định, nếu có nhiều camera thì thử 1,2,...

if not cap.isOpened():
    print("Không mở được webcam!")
    exit()

# --- Bước 3: Vòng lặp đọc từng frame từ webcam ---
while True:
    ret, frame = cap.read()
    if not ret:
        print("Không đọc được frame từ webcam!")
        break

    # --- Bước 4: Dự đoán vật thể ---
    results = model(frame)

    # --- Bước 5: Vẽ bounding boxes ---
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            conf = box.conf[0].item()

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # --- Bước 6: Hiển thị frame kết quả ---
    cv2.imshow("YOLO Webcam Detection", frame)

    # Nhấn phím q để thoát
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- Bước 7: Giải phóng tài nguyên ---
cap.release()
cv2.destroyAllWindows()
