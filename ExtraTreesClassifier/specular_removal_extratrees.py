import cv2
import numpy as np
import joblib
import os
from pathlib import Path

MODEL_PATH = "specular_model_supervised.pkl"

INPUT_IMAGES = [
    "./test_image/cju0sxqiclckk08551ycbwhno.jpg",
    "./test_image/cju0tl3uz8blh0993wxvn7ly3.jpg",
    "./test_image/cju1c0qb4tzi308355wtsnp0y.jpg"
]

OUTPUT_BASE_DIR = "./result/specular_removal_structure"

BLUR_KERNEL_SIZE = 91

CANNY_LOW = 30
CANNY_HIGH = 100

EDGE_OPACITY = 0.15

MASK_PROB_THRESH = 0.55


def extract_features(img, window_size=7):
    img_float = img.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) / 255.0

    v = hsv[:, :, 2] / 255.0
    s = hsv[:, :, 1] / 255.0
    l = lab[:, :, 0] / 255.0

    b_ch, g_ch, r_ch = cv2.split(img_float)
    intensity = (b_ch + g_ch + r_ch) / 3.0

    eps = 1e-6
    rg_ratio = r_ch / (g_ch + eps)
    gb_ratio = g_ch / (b_ch + eps)

    mean = cv2.blur(img_gray, (window_size, window_size))
    sqr_mean = cv2.blur(img_gray ** 2, (window_size, window_size))
    std_dev = np.sqrt(np.maximum(sqr_mean - mean ** 2, 0))

    sobelx = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)
    gradient = np.sqrt(sobelx ** 2 + sobely ** 2)

    features = np.dstack((v, s, l, intensity, rg_ratio, gb_ratio, std_dev, gradient))
    return features.reshape(-1, 8)


def predict_mask(img, model, prob_thresh=MASK_PROB_THRESH):
    h, w = img.shape[:2]
    features_flat = extract_features(img)

    prob = model.predict_proba(features_flat)[:, 1]
    prob_map = prob.reshape(h, w).astype(np.float32)

    mask_binary = (prob_map >= prob_thresh).astype(np.uint8) * 255

    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    mask_binary = cv2.morphologyEx(mask_binary, cv2.MORPH_OPEN, kernel_small, iterations=1)
    mask_binary = cv2.dilate(mask_binary, kernel_big, iterations=2)

    return mask_binary, prob_map


def full_gradient_compression_fix(img, mask_binary):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_orig, a_orig, b_orig = cv2.split(lab)

    k_size = (BLUR_KERNEL_SIZE, BLUR_KERNEL_SIZE)
    l_blurred = cv2.GaussianBlur(l_orig, k_size, 0)
    a_blurred = cv2.GaussianBlur(a_orig, k_size, 0)
    b_blurred = cv2.GaussianBlur(b_orig, k_size, 0)

    mask_soft = cv2.GaussianBlur(mask_binary, (21, 21), 0)
    alpha = mask_soft.astype(np.float32) / 255.0

    def blend_channel(orig, blurred, alpha_mask):
        orig_f = orig.astype(np.float32)
        blurred_f = blurred.astype(np.float32)
        blended = orig_f * (1.0 - alpha_mask) + blurred_f * alpha_mask
        return blended.astype(np.uint8)

    l_final = blend_channel(l_orig, l_blurred, alpha)
    a_final = blend_channel(a_orig, a_blurred, alpha)
    b_final = blend_channel(b_orig, b_blurred, alpha)

    merged_lab = cv2.merge((l_final, a_final, b_final))
    return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)


def restore_structure_edges(original_img, repaired_img, mask_binary):
    print("   -> (3/3) 執行結構重建 (Edge Reconstruction)...")

    gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray_blur, CANNY_LOW, CANNY_HIGH)

    kernel_big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_for_edges = cv2.dilate(mask_binary, kernel_big, iterations=2)

    edges_broken = cv2.bitwise_and(edges, edges, mask=cv2.bitwise_not(mask_for_edges))

    edges_reconnected = cv2.inpaint(edges_broken, mask_for_edges, 5, cv2.INPAINT_NS)

    edges_soft = cv2.GaussianBlur(edges_reconnected, (3, 3), 0)

    mask_edge_region = cv2.dilate(mask_for_edges, kernel_big, iterations=1)

    edge_pattern = edges_soft.astype(np.float32) / 255.0
    mask_edge_f = mask_edge_region.astype(np.float32) / 255.0

    edge_pattern = edge_pattern * mask_edge_f

    lab_repaired = cv2.cvtColor(repaired_img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab_repaired)
    l_float = l.astype(np.float32)

    l_enhanced = l_float * (1.0 - edge_pattern * EDGE_OPACITY)
    l_final = np.clip(l_enhanced, 0, 255).astype(np.uint8)

    merged_lab = cv2.merge((l_final, a, b))
    final_result = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)

    return final_result, edges_broken, edges_reconnected


def process_single_image(img_path, output_dir, model):
    filename = Path(img_path).name
    stem = Path(img_path).stem
    print(f"正在處理: {filename}")

    img = cv2.imread(img_path)
    if img is None:
        print("讀檔失敗，略過。")
        return

    os.makedirs(output_dir, exist_ok=True)

    mask_binary, mask_prob = predict_mask(img, model)

    print("   -> (1/3) Gradient Compression / Color Fix ...")
    result_gradient = full_gradient_compression_fix(img, mask_binary)

    print("   -> (2/3) Edge Detection & Inpainting ...")
    final_result, edges_broken, edges_fixed = restore_structure_edges(
        img, result_gradient, mask_binary
    )

    cv2.imwrite(os.path.join(output_dir, f"{stem}_0_mask.png"), mask_binary)
    cv2.imwrite(os.path.join(output_dir, f"{stem}_1_original.jpg"), img)
    cv2.imwrite(os.path.join(output_dir, f"{stem}_2_gradient_fix.jpg"), result_gradient)
    cv2.imwrite(os.path.join(output_dir, f"{stem}_3_edges_broken.png"), edges_broken)
    cv2.imwrite(os.path.join(output_dir, f"{stem}_4_edges_reconnected.png"), edges_fixed)
    cv2.imwrite(os.path.join(output_dir, f"{stem}_5_result_structure.jpg"), final_result)

    print("完成。")
    print("-" * 50)


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"找不到模型: {MODEL_PATH}")
        return

    clf_model = joblib.load(MODEL_PATH)
    print("模型載入成功。")
    print("=" * 50)

    for i, img_path in enumerate(INPUT_IMAGES):
        if not os.path.exists(img_path):
            print(f"找不到圖片: {img_path}，略過。")
            continue
        subdir_name = f"test{i+1}"
        output_dir = os.path.join(OUTPUT_BASE_DIR, subdir_name)
        process_single_image(img_path, output_dir, clf_model)

if __name__ == "__main__":
    main()

