import torch
from ultralytics import YOLO
import time
import pandas as pd
from pathlib import Path
import os
import cv2
from tqdm import tqdm # 用來顯示進度條

# ================= 設定區域 =================
RUN_NAME = 'endo_yolo_run3' 
MODEL_PATH = f'runs/detect/{RUN_NAME}/weights/best.pt'
DATA_YAML = 'endo_data.yaml'
IMG_SIZE = 640
CONF_THRES = 0.25
IOU_THRES = 0.45

# 🔥 修改 1: 指定新的測試資料夾
TEST_IMG_DIR = Path('./AugmentedDataset_BlackBorder/images')
# 🔥 修改 2: 指定結果儲存資料夾
SAVE_DIR = Path('inference_results')
# ===========================================

def main():
    print(f"🚀 開始載入模型: {MODEL_PATH}")
    
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 錯誤：找不到權重檔 {MODEL_PATH}")
        return
    
    device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
    print(f"   使用裝置: {device}")

    model = YOLO(MODEL_PATH)

    # ---------------------------------------------------------
    # PART 1 ~ 4: 原始數據評估 (維持使用 endo_data.yaml 的設定)
    # ---------------------------------------------------------
    # 如果你不需要看原始測試集的 mAP，可以把下面這幾行註解掉
    print("\n📊 [Part 1] 正在計算標準 Test Set 的 mAP (供參考)...")
    try:
        metrics = model.val(data=DATA_YAML, split='test', imgsz=IMG_SIZE, device=0, verbose=False)
        map50 = metrics.box.map50
        print(f"   👉 Standard Test Set mAP@0.5: {map50:.4f}")
    except Exception as e:
        print(f"   ⚠️ 跳過 mAP 計算 (可能是路徑或標註問題): {e}")

    # ---------------------------------------------------------
    # PART 5: 針對 AugmentedDataset_BlackBorder 進行全量推論
    # ---------------------------------------------------------
    print(f"\n🎨 [Part 5] 正在對新資料夾進行推論: {TEST_IMG_DIR}")
    print(f"   💾 結果將儲存至: {SAVE_DIR.resolve()}")
    
    # 建立輸出資料夾
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    
    # 搜尋所有圖片
    img_files = list(TEST_IMG_DIR.glob("*.jpg")) + list(TEST_IMG_DIR.glob("*.png")) + list(TEST_IMG_DIR.glob("*.bmp"))
    
    if not img_files:
        print(f"❌ 錯誤：在 {TEST_IMG_DIR} 找不到任何圖片！")
        return

    print(f"   共找到 {len(img_files)} 張圖片，開始處理...")

    # 使用 stream=True 進行批次推論，避免記憶體溢出，並顯示進度條
    # stream=True 會回傳一個 generator，比起一次 predict 整個 list 更省記憶體
    results_generator = model.predict(
        source=img_files, 
        conf=CONF_THRES, 
        iou=IOU_THRES, 
        device=0, 
        stream=True,
        verbose=False
    )
    
    # 使用 tqdm 顯示進度條
    for result in tqdm(results_generator, total=len(img_files), desc="Inference"):
        # 繪製預測框
        res_plotted = result.plot()
        
        # 取得原檔名
        orig_name = Path(result.path).stem
        save_path = SAVE_DIR / f"{orig_name}_result.jpg"
        
        # 儲存圖片
        cv2.imwrite(str(save_path), res_plotted)

    print(f"\n✅ 全部完成！請查看資料夾: {SAVE_DIR}")

if __name__ == "__main__":
    main()