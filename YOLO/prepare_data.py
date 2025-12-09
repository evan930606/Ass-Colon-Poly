import os
import cv2
import numpy as np
from glob import glob
from tqdm import tqdm

# 定義你的資料集根目錄結構
DATA_ROOT = "../image" 

# 定義需要轉換的子資料集路徑
SUB_DATASETS = [
    "EndoScene/TrainDataset",
    "EndoScene/ValidationDataset",
    "EndoScene/TestDataset",
    "kvasir-seg",
    "kvasir-sessile"
]

def mask_to_yolo_bbox(mask_path, label_path):
    # 讀取 Mask
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return
    
    h, w = mask.shape
    
    # --- 修正重點開始 ---
    # 檢查最大像素值。如果最大值很小 (例如 1)，代表它是 normalized mask，需放大到 255
    if np.max(mask) <= 1:
        mask = mask * 255
    
    # 確保轉為 uint8 格式
    mask = mask.astype(np.uint8)
    
    # 二值化：只要大於 0 的都當作病灶 (比 127 更安全)
    _, thresh = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # --- 修正重點結束 ---
    
    # 尋找輪廓
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    bboxes = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 50: # 過濾太小的雜訊
            continue
            
        x, y, bw, bh = cv2.boundingRect(cnt)
        
        # 轉換為 YOLO 格式
        x_center = (x + bw / 2) / w
        y_center = (y + bh / 2) / h
        width = bw / w
        height = bh / h
        
        # 限制邊界在 0~1 之間 (避免浮點數誤差導致超出邊界)
        x_center = min(max(x_center, 0.0), 1.0)
        y_center = min(max(y_center, 0.0), 1.0)
        width = min(max(width, 0.0), 1.0)
        height = min(max(height, 0.0), 1.0)

        bboxes.append(f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    
    # 寫入 txt
    with open(label_path, 'w') as f:
        if bboxes:
            f.write('\n'.join(bboxes))
        else:
            pass # 空檔案代表背景

def process_datasets():
    print("開始轉換 Mask 至 YOLO Labels 格式 (修正版)...")
    
    for sub in SUB_DATASETS:
        mask_dir = os.path.join(DATA_ROOT, sub, "masks")
        label_dir = os.path.join(DATA_ROOT, sub, "labels") 
        
        if not os.path.exists(mask_dir):
            print(f"跳過: {mask_dir} 不存在")
            continue
            
        os.makedirs(label_dir, exist_ok=True)
        
        mask_files = glob(os.path.join(mask_dir, "*.*"))
        
        for mask_file in tqdm(mask_files, desc=f"Processing {sub}"):
            basename = os.path.splitext(os.path.basename(mask_file))[0]
            label_file = os.path.join(label_dir, f"{basename}.txt")
            mask_to_yolo_bbox(mask_file, label_file)

if __name__ == "__main__":
    process_datasets()
    print("轉換完成！")