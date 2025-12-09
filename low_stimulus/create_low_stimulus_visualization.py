import cv2
import numpy as np
import matplotlib.pyplot as plt

def create_low_stimulus_visualization(original_path, mask_path, save_path="result_low_stimulus.jpg"):
    img = cv2.imread(original_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        print(f"找不到原始圖片: {original_path}")
        return
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    COLOR_BG = (225, 222, 210)
    COLOR_BOX = (32, 178, 170)
    COLOR_FILL = (32, 178, 170)
    
    result_img = np.full_like(img_rgb, COLOR_BG)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, content_mask = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    
    result_img = np.where(content_mask[:, :, None] == 255, img_rgb, result_img)

    if mask is not None:
        _, thresh = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        overlay = result_img.copy()
        
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w * h < 100:
                continue
            
            cv2.rectangle(overlay, (x, y), (x + w, y + h), COLOR_FILL, -1)
            cv2.rectangle(result_img, (x, y), (x + w, y + h), COLOR_BOX, 2)
            
            text = "Polyp"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 1
            (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
            
            cv2.rectangle(result_img, (x, y - text_h - 5), (x + text_w + 10, y), COLOR_BOX, -1)
            cv2.putText(result_img, text, (x + 5, y - 5), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

        alpha = 0.2
        result_img = cv2.addWeighted(overlay, alpha, result_img, 1 - alpha, 0)
    
    result_bgr = cv2.cvtColor(result_img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(save_path, result_bgr)
    print(f"處理完成！已儲存至: {save_path}")
    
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
