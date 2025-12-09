import cv2
import numpy as np
import matplotlib.pyplot as plt

def create_low_stimulus_visualization(original_path, mask_path, save_path="result_low_stimulus.jpg"):
    """
    輸入: 
      - original_path: 原始內視鏡照片路徑
      - mask_path: 對應的標註遮罩路徑 (黑底白病灶) 或 畫了框的圖
    輸出:
      - 儲存一張經過「抗疲勞配色」處理的圖片
    """
    
    # 1. 讀取圖片
    img = cv2.imread(original_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        print(f"找不到原始圖片: {original_path}")
        return
    
    # 轉為 RGB 以便 Matplotlib 顯示或色彩處理
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # ==========================================
    # 設定配色參數 (依據簡報的人因工程建議)
    # ==========================================
    
    # 米灰色背景 (Rice Grey / Beige) - 降低黑色邊框的對比壓力
    # RGB: (225, 222, 210) 類似羊皮紙色，比純白柔和，比純黑低壓
    COLOR_BG = (225, 222, 210) 
    
    # 柔和青 (Teal / Soft Turquoise) - 標註框顏色
    # RGB: (32, 178, 170) 
    # 優點: 紅色黏膜的互補色，清楚但不如螢光綠刺眼
    COLOR_BOX = (32, 178, 170)
    
    # 填充色 (稍微淡一點的青色，做半透明填充)
    COLOR_FILL = (32, 178, 170)
    
    # ==========================================
    # 步驟 1: 處理背景 (將黑色邊框換成米灰色)
    # ==========================================
    
    # 建立一個米灰色底圖
    result_img = np.full_like(img_rgb, COLOR_BG)
    
    # 產生內視鏡的「視窗遮罩」
    # 假設內視鏡畫面是有內容的，而四角是純黑 (或接近黑)
    # 轉灰階 -> 二值化找出有畫面的區域
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, content_mask = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    
    # 將原始影像的「內容區域」貼到米灰色底圖上
    # 這樣四個角落就會變成米灰色，而不是刺眼的黑色
    result_img = np.where(content_mask[:, :, None] == 255, img_rgb, result_img)

    # ==========================================
    # 步驟 2: 繪製低刺激標註框 (從 Mask 轉 YOLO Box)
    # ==========================================
    
    if mask is not None:
        # 如果 mask 不是二值化，先做簡單處理
        _, thresh = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        
        # 找輪廓 (模擬 YOLO 抓到的 BBox)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 為了畫半透明方框，需要一個 Overlay 層
        overlay = result_img.copy()
        
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            
            # 過濾太小的雜訊
            if w * h < 100: continue
            
            # 1. 畫半透明填充 (Fill)
            # 讓框內的病灶稍微帶一點青色濾鏡，強調重點
            cv2.rectangle(overlay, (x, y), (x+w, y+h), COLOR_FILL, -1)
            
            # 2. 畫框線 (Stroke)
            # 線寬設為 2-3，不要太粗
            cv2.rectangle(result_img, (x, y), (x+w, y+h), COLOR_BOX, 2)
            
            # 3. 畫標籤文字背景 (Label Background)
            text = "Polyp"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 1
            (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
            
            # 標籤底色 (同框色)
            cv2.rectangle(result_img, (x, y - text_h - 5), (x + text_w + 10, y), COLOR_BOX, -1)
            
            # 標籤文字 (白色)
            cv2.putText(result_img, text, (x + 5, y - 5), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

        # 混合半透明層 (Alpha Blending)
        # alpha = 0.2 (20% 的填充透明度)
        alpha = 0.2
        result_img = cv2.addWeighted(overlay, alpha, result_img, 1 - alpha, 0)

    # ==========================================
    # 顯示與儲存
    # ==========================================
    
    # 轉回 BGR 供 OpenCV 存檔
    result_bgr = cv2.cvtColor(result_img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(save_path, result_bgr)
    print(f"✅ 處理完成！已儲存至: {save_path}")
    
    # 在 Notebook 中顯示對比
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.title("Original (Black BG + High Contrast)")
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    
    plt.subplot(1, 2, 2)
    plt.title("Low Visual Fatigue (Rice Grey + Teal)")
    plt.imshow(result_img)
    plt.axis("off")
    
    plt.show()

# --- 使用範例 ---
# 請替換成您的圖片路徑
# create_low_stimulus_visualization("image.jpg", "mask.png")