from ultralytics import YOLO 
import os
import cv2

# ======= CẤU HÌNH =======
model_path = 'best_v5n.pt'                    # Đường dẫn tới mô hình YOLO đã train
image_folder = 'test'                     # Folder chứa ảnh test
output_folder = 'results'                 # Folder chứa kết quả đầu ra
confidence_threshold = 0.7               # Ngưỡng độ tin cậy (0 - 1)

# ======= TẠO FOLDER KẾT QUẢ (NẾU CHƯA CÓ) =======
os.makedirs(output_folder, exist_ok=True)

# ======= LOAD MÔ HÌNH =======
model = YOLO(model_path)

# ======= DUYỆT QUA CÁC ẢNH TRONG FOLDER =======
for filename in os.listdir(image_folder):
    if filename.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp')):
        img_path = os.path.join(image_folder, filename)

        # ======= NHẬN DẠNG VỚI YOLO CÓ THRESHOLD =======
        results = model(img_path, conf=confidence_threshold)

        # ======= VẼ KẾT QUẢ LÊN ẢNH =======
        annotated_frame = results[0].plot()

        # ======= LƯU ẢNH KẾT QUẢ =======
        output_path = os.path.join(output_folder, filename)
        cv2.imwrite(output_path, annotated_frame)

        print(f"[✓] Đã xử lý: {filename}")
