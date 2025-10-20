from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('yolov8n.pt')

    model.train(
        data='data.yaml',   
        epochs=30,          
        imgsz=256,
        batch=16,
        workers=8,
        optimizer='AdamW',
        device='cuda',
        patience = 10,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5
    )
