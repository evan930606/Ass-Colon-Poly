from ultralytics import YOLO
import cv2
import os
import glob
from pathlib import Path

# --- 設定區域 ---
# 請去你的 runs/detect 資料夾看，最新的訓練結果資料夾叫什麼名字？
# 如果是第二次跑，可能叫 'endo_yolo_run2'
RUN_NAME = 'endo_yolo_run3' 

# 權重檔路徑
MODEL_PATH = f'runs/detect/{RUN_NAME}/weights/best.pt'

# 測試圖片路徑 (使用 pathlib 處理路徑更安全)
TEST_IMAGES_DIR = Path('../image/EndoScene/TestDataset/images')
# ----------------

def run_inference():
    # 1. 檢查權重檔是否存在
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 錯誤：找不到權重檔: {MODEL_PATH}")
        print(f"   請檢查 'runs/detect/' 資料夾，確認你的訓練結果資料夾名稱是否為 '{RUN_NAME}'？")
        print("   (YOLO 會自動將新訓練命名為 endo_yolo_run2, endo_yolo_run3...)")
        return
    
    print(f"✅ 載入訓練權重: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    # 2. 搜尋圖片 (支援 jpg, png, bmp)
    print(f"📂 正在搜尋圖片路徑: {TEST_IMAGES_DIR.resolve()}")
    
    extensions = ['*.jpg', '*.png', '*.bmp', '*.jpeg']
    image_files = []
    
    for ext in extensions:
        # 搜尋該目錄下的所有圖片格式
        image_files.extend(list(TEST_IMAGES_DIR.glob(ext)))

    if not image_files:
        print("❌ 錯誤：找不到測試圖片")
        print("   請確認路徑是否正確，或資料夾內是否有圖片。")
        return

    print(f"   找到 {len(image_files)} 張圖片")
    
    # 只測試前 5 張
    sample_images = image_files[:5]

    # 3. 執行推論
    # conf=0.25 是信心度門檻，你可以調高 (例如 0.5) 來過濾不確定的框
    results = model.predict(sample_images, conf=0.25, iou=0.45, device=0)

    # 4. 顯示結果
    save_dir = Path("inference_results")
    save_dir.mkdir(exist_ok=True)
    
    for i, result in enumerate(results):
        # 繪製結果圖
        res_plotted = result.plot()
        
        # 取得原檔名
        orig_name = Path(result.path).stem
        save_path = save_dir / f"result_{orig_name}.jpg"
        
        cv2.imwrite(str(save_path), res_plotted)
        print(f"   💾 結果已保存至: {save_path}")

if __name__ == '__main__':
    run_inference()