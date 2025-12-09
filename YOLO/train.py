from ultralytics import YOLO
import torch

def main():
    device = '0' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    if device == 'cpu':
        print("警告: 未檢測到 GPU，訓練會非常緩慢！")

    model = YOLO('yolo11n.pt')

    results = model.train(
        data='endo_data.yaml',
        epochs=100,
        imgsz=640,
        batch=16,
        device=device,
        name='endo_yolo_run',
        patience=20,
        augment=True,
        workers=8
    )

    metrics = model.val()
    print(f"mAP50: {metrics.box.map50}")
    print(f"mAP50-95: {metrics.box.map}")

if __name__ == '__main__':
    main()
