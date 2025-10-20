import cv2
import numpy as np
import onnxruntime as ort

# ==== CONFIG ====
MODEL_PATH = "best_v8.onnx"
IMG_SIZE = 320
CONF_THRESHOLD = 0.5
IOU_THRESHOLD = 0.4

# ==== Load ONNX ====
session = ort.InferenceSession(MODEL_PATH, providers=['CPUExecutionProvider'])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

# ==== Hàm tiền xử lý ====
def preprocess(frame):
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
    img = np.expand_dims(img, axis=0)   # thêm batch
    return img

# ==== Hàm hậu xử lý (YOLOv8 style) ====
def postprocess(pred, orig_shape):
    boxes, scores, class_ids = [], [], []
    pred = np.squeeze(pred)  # (num, 85)

    if pred.ndim == 1:
        return boxes, scores, class_ids

    for det in pred:
        conf = det[4]
        if conf < CONF_THRESHOLD:
            continue
        cls_scores = det[5:]
        cls_id = np.argmax(cls_scores)
        score = cls_scores[cls_id] * conf
        if score < CONF_THRESHOLD:
            continue

        # Lúc này YOLOv8 export thường đã cho bbox dạng XYXY theo ảnh resize (320x320)
        x1, y1, x2, y2 = det[0:4]

        # scale về khung hình gốc
        h_ratio = orig_shape[0] / IMG_SIZE
        w_ratio = orig_shape[1] / IMG_SIZE
        x1 = int(x1 * w_ratio)
        y1 = int(y1 * h_ratio)
        x2 = int(x2 * w_ratio)
        y2 = int(y2 * h_ratio)

        boxes.append([x1, y1, x2, y2])
        scores.append(float(score))
        class_ids.append(int(cls_id))

    # Non-Maximum Suppression
    idxs = cv2.dnn.NMSBoxes(boxes, scores, CONF_THRESHOLD, IOU_THRESHOLD)
    final_boxes, final_scores, final_ids = [], [], []
    if len(idxs) > 0:
        for i in idxs.flatten():
            final_boxes.append(boxes[i])
            final_scores.append(scores[i])
            final_ids.append(class_ids[i])
    return final_boxes, final_scores, final_ids

# ==== Webcam loop ====
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = preprocess(frame)
    pred = session.run([output_name], {input_name: img})[0]
    print(pred.shape)         # ví dụ (1, 84, 8400) hoặc (1, 8400, 85)
    print(pred[0, 0, :10])    # in thử 10 giá trị đầu tiên
    
    boxes, scores, class_ids = postprocess(pred, frame.shape[:2])

    for box, score, cls in zip(boxes, scores, class_ids):
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"ID:{cls} {score:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("YOLOv8 ONNX Webcam", frame)
    
    if cv2.waitKey(1) & 0xFF == 27:  # ESC để thoát
        break

cap.release()
cv2.destroyAllWindows()
