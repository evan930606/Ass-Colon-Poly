import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from pytorch_312.train import SwinUNet, CONFIG  # 從 train.py 匯入模型定義

def predict_single_image(model, image_path, save_path):
    model.eval()
    
    # 讀取圖片
    original_image = cv2.imread(image_path)
    original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
    h, w, _ = original_image.shape
    
    # 預處理 (與 Validation 相同)
    transform = A.Compose([
        A.Resize(CONFIG["IMG_SIZE"], CONFIG["IMG_SIZE"]),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    
    transformed = transform(image=original_image)["image"].unsqueeze(0).to(CONFIG["DEVICE"])

    # 推論
    with torch.no_grad():
        logits = model(transformed)
        preds = torch.sigmoid(logits)
        preds = (preds > 0.5).float()
    
    # 後處理：轉回 CPU numpy 並 Resize 回原始大小
    pred_mask = preds[0][0].cpu().numpy()
    pred_mask = cv2.resize(pred_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    
    # 視覺化結果 (原圖 + 遮罩)
    # 將遮罩轉為紅色覆蓋在原圖上
    mask_colored = np.zeros_like(original_image)
    mask_colored[:, :, 0] = pred_mask * 255 # Red channel
    
    # 疊加 (Original 0.7 + Mask 0.3)
    result = cv2.addWeighted(original_image, 0.7, mask_colored, 0.3, 0)
    
    # 存檔 (轉回 BGR 給 cv2 存檔)
    cv2.imwrite(save_path, cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
    print(f"Result saved to {save_path}")

def run_test_dataset():
    # 載入模型
    model = SwinUNet().to(CONFIG["DEVICE"])
    
    if os.path.exists(CONFIG["MODEL_SAVE_PATH"]):
        model.load_state_dict(torch.load(CONFIG["MODEL_SAVE_PATH"], weights_only=True))
        print("Weights loaded successfully.")
    else:
        print("No weights found! Please train first.")
        return

    # 設定測試資料路徑
    test_img_dir = os.path.join(CONFIG["ROOT_DIR"], "EndoScene", "TestDataset", "images")
    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)
    
    images = os.listdir(test_img_dir)
    
    # 測試前 5 張圖片
    for img_name in images[:5]:
        img_path = os.path.join(test_img_dir, img_name)
        save_path = os.path.join(output_dir, f"pred_{img_name}")
        predict_single_image(model, img_path, save_path)

if __name__ == "__main__":
    run_test_dataset()