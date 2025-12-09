import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
import numpy as np
import cv2
import os
import time
import pandas as pd
from scipy.spatial.distance import directed_hausdorff
from thop import profile  # 用於計算 FLOPs 和參數
from thop import clever_format

# 匯入你的模型與設定
from train import SwinUNet, PolypDataset, CONFIG

# --- 設定 ---
SAVE_DIR = "report_results"  # 視覺化圖片存檔位置
os.makedirs(SAVE_DIR, exist_ok=True)

# --- 工具函數：計算 Hausdorff Distance 95% ---
def calculate_hd95(pred, target):
    if np.sum(pred) == 0 or np.sum(target) == 0:
        return 0.0 # 避免空集合報錯
    
    pred_points = np.argwhere(pred > 0)
    target_points = np.argwhere(target > 0)
    
    d1 = directed_hausdorff(pred_points, target_points)[0]
    d2 = directed_hausdorff(target_points, pred_points)[0]
    
    return max(d1, d2)

# --- 工具函數：計算混淆矩陣相關指標 ---
def calculate_batch_metrics(pred_logits, target, smooth=1e-5):
    # Sigmoid + Threshold
    pred_prob = torch.sigmoid(pred_logits)
    pred_bin = (pred_prob > 0.5).float()
    
    # 轉為 Numpy 用於 HD95 (Batch=1)
    pred_np = pred_bin.squeeze().cpu().numpy()
    target_np = target.squeeze().cpu().numpy()
    
    # Flatten
    pred_flat = pred_bin.view(-1)
    target_flat = target.view(-1)
    
    # 混淆矩陣元素 (全部都要 .sum() 轉為純量)
    TP = (pred_flat * target_flat).sum()
    FP = pred_flat.sum() - TP
    FN = target_flat.sum() - TP
    
    # [修正點] TN 必須加上 .sum()
    # TN = (1 - pred) * (1 - target) -> 這裡計算的是每個像素是不是 TN
    TN = ((1 - pred_flat) * (1 - target_flat)).sum()

    # 1. Dice (F1-Score)
    dice = (2. * TP + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)
    # 2. IoU
    iou = (TP + smooth) / (pred_flat.sum() + target_flat.sum() - TP + smooth)
    # 3. Recall (Sensitivity) - 避免漏抓
    recall = (TP + smooth) / (TP + FN + smooth)
    # 4. Precision - 避免誤報
    precision = (TP + smooth) / (TP + FP + smooth)
    # 5. Specificity - 背景排除能力
    specificity = (TN + smooth) / (TN + FP + smooth)
    
    # 6. HD95
    hd95 = calculate_hd95(pred_np, target_np)

    return {
        "Dice": dice.item(),
        "mIoU": iou.item(),
        "Recall": recall.item(),
        "Precision": precision.item(),
        "Specificity": specificity.item(),
        "HD95": hd95
    }, pred_np # 回傳預測圖以便視覺化

# --- 功能 1: 模型複雜度與速度測試 ---
def benchmark_model(model, device, input_size=224):
    print(f"\n[Benchmarking] Running speed and complexity analysis...")
    dummy_input = torch.randn(1, 3, input_size, input_size).to(device)
    
    # 1. 計算 FLOPs 與 Params
    flops, params = profile(model, inputs=(dummy_input,), verbose=False)
    flops_str, params_str = clever_format([flops, params], "%.3f")
    
    # 2. 計算 FPS (Frames Per Second)
    model.eval()
    # 暖身 (Warmup)
    for _ in range(10):
        _ = model(dummy_input)
    
    # 正式測速
    start_time = time.time()
    iterations = 100
    with torch.no_grad():
        for _ in range(iterations):
            _ = model(dummy_input)
    end_time = time.time()
    
    fps = iterations / (end_time - start_time)
    
    print(f"  - Parameters : {params_str}")
    print(f"  - FLOPs      : {flops_str}")
    print(f"  - FPS        : {fps:.2f} (on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    
    return {"Params": params_str, "FLOPs": flops_str, "FPS": f"{fps:.2f}"}

# --- 功能 2: 視覺化存圖 ---
def save_comparison(image_tensor, mask_tensor, pred_np, index):
    # 處理影像: Tensor -> Numpy (H, W, C) -> Denormalize
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    img = image_tensor.squeeze().cpu().permute(1, 2, 0).numpy()
    img = (img * std + mean) * 255.0
    img = np.clip(img, 0, 255).astype(np.uint8)
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) # For OpenCV save

    # 處理 Mask
    gt_mask = mask_tensor.squeeze().cpu().numpy() * 255
    gt_mask = gt_mask.astype(np.uint8)
    
    # 處理 Prediction
    pred_mask = (pred_np * 255).astype(np.uint8)
    
    # 繪製輪廓 (Green for GT, Red for Pred)
    contours_gt, _ = cv2.findContours(gt_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours_pred, _ = cv2.findContours(pred_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    vis_img = img_bgr.copy()
    cv2.drawContours(vis_img, contours_gt, -1, (0, 255, 0), 2)   # GT = 綠色
    cv2.drawContours(vis_img, contours_pred, -1, (0, 0, 255), 2) # Pred = 紅色

    # 拼接圖片: 原圖 | GT | 預測 | 疊加對比
    # 轉成 3 channel 方便拼接
    gt_show = cv2.cvtColor(gt_mask, cv2.COLOR_GRAY2BGR)
    pred_show = cv2.cvtColor(pred_mask, cv2.COLOR_GRAY2BGR)
    
    # 加文字標籤
    cv2.putText(gt_show, "Ground Truth", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(pred_show, "Prediction", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.putText(vis_img, "Overlay (G:GT, R:Pred)", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    final_row = np.hstack([img_bgr, gt_show, pred_show, vis_img])
    cv2.imwrite(os.path.join(SAVE_DIR, f"result_{index}.png"), final_row)

# --- 主程式 ---
def main():
    # 1. 初始化資料與模型
    test_transform = A.Compose([
        A.Resize(CONFIG["IMG_SIZE"], CONFIG["IMG_SIZE"]),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    test_dataset = PolypDataset(CONFIG["ROOT_DIR"], subset="TestDataset", transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False) # 評估時 Batch=1

    model = SwinUNet().to(CONFIG["DEVICE"])
    try:
        model.load_state_dict(torch.load(CONFIG["MODEL_SAVE_PATH"], weights_only=True))
        print("Weights Loaded.")
    except:
        print("Weights NOT found. Initialize random weights.")

    # 2. 執行基準測試 (Benchmark)
    benchmark_data = benchmark_model(model, CONFIG["DEVICE"])

    # 3. 執行定量評估 (Quantitative)
    model.eval()
    metrics_sum = {"Dice": 0, "mIoU": 0, "Recall": 0, "Precision": 0, "Specificity": 0, "HD95": 0}
    num_samples = len(test_loader)
    
    print(f"\n[Evaluation] Processing {num_samples} images...")
    
    with torch.no_grad():
        for i, (data, target) in enumerate(tqdm(test_loader)):
            data, target = data.to(CONFIG["DEVICE"]), target.to(CONFIG["DEVICE"])
            
            logits = model(data)
            
            # 計算指標
            batch_metrics, pred_np = calculate_batch_metrics(logits, target)
            for k, v in batch_metrics.items():
                metrics_sum[k] += v
                
            # 4. 定性分析 (Qualitative): 每 10 張存一張圖，或針對特定案例存圖
            if i % 10 == 0:  
                save_comparison(data, target, pred_np, i)

    # 計算平均
    avg_metrics = {k: v / num_samples for k, v in metrics_sum.items()}

    # --- 5. 產生最終報表 ---
    print("\n" + "="*50)
    print(" EXPERIMENTAL RESULTS REPORT ")
    print("="*50)
    
    # 表 1: 模型效能 (Quantitative Results)
    df_metrics = pd.DataFrame([avg_metrics])
    df_metrics = df_metrics.round(4)
    print("\n[Table 1] Quantitative Evaluation on Test Dataset")
    print(df_metrics.to_string(index=False))
    
    # 表 2: 模型複雜度與效率 (Model Complexity)
    print("\n[Table 2] Model Complexity & Efficiency")
    df_bench = pd.DataFrame([benchmark_data])
    print(df_bench.to_string(index=False))
    
    print("\n" + "="*50)
    print(f"Visual results saved to: {os.path.abspath(SAVE_DIR)}")
    print("="*50)

if __name__ == "__main__":
    main()