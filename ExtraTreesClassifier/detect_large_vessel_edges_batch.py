import cv2
import numpy as np
import os
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def extract_pixel_features(img_bgr):
    h_img, w_img = img_bgr.shape[:2]

    b, g, r = cv2.split(img_bgr)

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g_clahe = clahe.apply(g)

    gx = cv2.Sobel(g_clahe, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_clahe, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)
    grad_mag = cv2.normalize(
        grad_mag, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)

    feats = np.stack(
        [b, g, r, h, s, v, g_clahe, grad_mag],
        axis=-1
    )

    features_flat = feats.reshape(-1, feats.shape[-1]).astype(np.float32)
    return features_flat, g_clahe


def generate_seed_masks(g_clahe, canny_low=80, canny_high=200):
    edges_all = cv2.Canny(g_clahe, canny_low, canny_high)

    _, mask_bin = cv2.threshold(
        g_clahe, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    kernel_close = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (7, 7)
    )
    mask_close = cv2.morphologyEx(mask_bin, cv2.MORPH_CLOSE, kernel_close)

    kernel_open = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (5, 5)
    )
    mask_open = cv2.morphologyEx(mask_close, cv2.MORPH_OPEN, kernel_open)

    seed_pos_mask = cv2.bitwise_and(edges_all, mask_open)

    seed_neg_mask = cv2.bitwise_and(
        255 - mask_open,
        255 - edges_all
    )

    return edges_all, seed_pos_mask, seed_neg_mask


def ml_vessel_detection(img_bgr,
                        max_pos_samples=5000,
                        max_neg_samples=5000,
                        min_keep_area=50,
                        max_keep_area=5000):
    h_img, w_img = img_bgr.shape[:2]

    feats_all, g_clahe = extract_pixel_features(img_bgr)

    edges_all, seed_pos_mask, seed_neg_mask = generate_seed_masks(g_clahe)

    flat_pos = seed_pos_mask.reshape(-1) > 0
    flat_neg = seed_neg_mask.reshape(-1) > 0

    pos_idx = np.where(flat_pos)[0]
    neg_idx = np.where(flat_neg)[0]

    if len(pos_idx) == 0 or len(neg_idx) == 0:
        mask_ml = np.zeros((h_img, w_img), dtype=np.uint8)
        edges_refined = np.zeros_like(mask_ml)
        overlay = img_bgr.copy()
        return mask_ml, edges_all, edges_refined, overlay

    rng = np.random.default_rng(42)
    if len(pos_idx) > max_pos_samples:
        pos_idx = rng.choice(pos_idx, size=max_pos_samples, replace=False)
    if len(neg_idx) > max_neg_samples:
        neg_idx = rng.choice(neg_idx, size=max_neg_samples, replace=False)

    X_pos = feats_all[pos_idx]
    X_neg = feats_all[neg_idx]
    y_pos = np.ones(len(pos_idx), dtype=np.int32)
    y_neg = np.zeros(len(neg_idx), dtype=np.int32)

    X_train = np.vstack([X_pos, X_neg])
    y_train = np.concatenate([y_pos, y_neg])

    clf = make_pipeline(
        StandardScaler(),
        LinearSVC(C=1.0, class_weight='balanced', max_iter=5000)
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(feats_all)
    mask_ml = (y_pred.reshape(h_img, w_img) > 0).astype(np.uint8) * 255

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_ml, connectivity=8
    )
    mask_clean = np.zeros_like(mask_ml)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if min_keep_area <= area <= max_keep_area:
            mask_clean[labels == i] = 255

    mask_ml = mask_clean

    edges_refined = cv2.bitwise_and(edges_all, mask_ml)

    overlay = img_bgr.copy()
    overlay[edges_refined > 0] = [255, 255, 0]

    return mask_ml, edges_all, edges_refined, overlay


def process_image(input_path, out_dir):
    print(f"Processing: {input_path}")
    img = cv2.imread(input_path)
    if img is None:
        print(f"[WARN] 無法讀取影像：{input_path}")
        return

    mask_ml, edges_all, edges_refined, overlay = ml_vessel_detection(img)

    os.makedirs(out_dir, exist_ok=True)

    cv2.imwrite(os.path.join(out_dir, "1_original.png"), img)
    cv2.imwrite(os.path.join(out_dir, "2_ml_mask_bw.png"), mask_ml)
    cv2.imwrite(os.path.join(out_dir, "3_canny_bw.png"), edges_all)
    cv2.imwrite(os.path.join(out_dir, "4_ml_and_canny_bw.png"), edges_refined)
    cv2.imwrite(os.path.join(out_dir, "5_overlay_color.png"), overlay)

    print(f"Saved results to: {out_dir}")


if __name__ == "__main__":
    image_jobs = [
        ("./test_image/cju0sxqiclckk08551ycbwhno.jpg",
         "./result/detect_large_vessel_edges/test1"),
        ("./test_image/cju0tl3uz8blh0993wxvn7ly3.jpg",
         "./result/detect_large_vessel_edges/test2"),
        ("./test_image/cju1c0qb4tzi308355wtsnp0y.jpg",
         "./result/detect_large_vessel_edges/test3"),
    ]

    for in_path, out_dir in image_jobs:
        process_image(in_path, out_dir)
