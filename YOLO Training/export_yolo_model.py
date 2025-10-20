from ultralytics import YOLO

def export_all_formats(model_path):
    # Load mô hình đã train (.pt)
    model = YOLO(model_path)

    # Danh sách các định dạng hỗ trợ
    formats = [ 'onnx', 'openvino', 'engine', 'saved_model']

    # Xuất từng định dạng
    for fmt in formats:
        try:
            print(f'🔄 Exporting to {fmt} ...')
            model.export(format=fmt)
            print(f'✅ Done: {fmt}')
        except Exception as e:
            print(f'❌ Failed to export {fmt}: {e}')

if __name__ == '__main__':
    # Đường dẫn đến file .pt sau khi train
    model_file = 'runs/detect/train7/weights/best.pt'  # hoặc 'best.pt'
    export_all_formats(model_file)
