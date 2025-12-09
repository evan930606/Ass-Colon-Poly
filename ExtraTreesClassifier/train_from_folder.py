import os
import cv2
import numpy as np
import joblib
from sklearn.ensemble import ExtraTreesClassifier
import glob
from pathlib import Path

ROOT_DIR = "../dataset"

MODEL_OUTPUT = "specular_model_supervised.pkl"

MAX_IMAGES_TO_TRAIN = 300
SAMPLES_PER_IMAGE = 2000


def extract_features(img, window_size=7):
    img_float = img.astype(np.float32) / 255.0

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) / 255.0

    v = hsv[:, :, 2] / 255.0
    s = hsv[:, :, 1] / 255.0
    l = lab[:, :, 0] / 255.0

    b, g, r = cv2.split(img_float)
    intensity = (b + g + r) / 3.0

    eps = 1e-6
    rg_ratio = r / (g + eps)
    gb_ratio = g / (b + eps)

    mean = cv2.blur(img_gray, (window_size, window_size))
    sqr_mean = cv2.blur(img_gray ** 2, (window_size, window_size))
    std_dev = np.sqrt(np.maximum(sqr_mean - mean ** 2, 0))

    sobelx = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)
    gradient = np.sqrt(sobelx ** 2 + sobely ** 2)

    features = np.dstack((v, s, l, intensity, rg_ratio, gb_ratio, std_dev, gradient))
    return features.reshape(-1, 8)


def get_image_mask_pairs(root_dir):
    img_dir = os.path.join(root_dir, "image")
    mask_dir = os.path.join(root_dir, "masks")

    print(f"正在搜尋路徑：")
    print(f"  - 圖片: {os.path.abspath(img_dir)}")
    print(f"  - 遮罩: {os.path.abspath(mask_dir)}")

    if not os.path.exists(img_dir) or not os.path.exists(mask_dir):
        img_dir = root_dir
        mask_dir = root_dir
        print(f"⚠️ 警告：找不到標準 image/masks 資料夾，將嘗試在 {root_dir} 搜尋...")

    img_exts = ['*.jpg', '*.png', '*.bmp']
    all_imgs = []
    for ext in img_exts:
        all_imgs.extend(glob.glob(os.path.join(img_dir, ext)))
        all_imgs.extend(glob.glob(os.path.join(img_dir, "**", ext), recursive=True))

    pairs = []
    print("正在配對圖片與遮罩...")

    for img_path in all_imgs:
        filename = Path(img_path).stem

        possible_masks = [
            os.path.join(mask_dir, filename + ".png"),
            os.path.join(mask_dir, filename + ".jpg"),
            os.path.join(mask_dir, filename + ".tif"),
            os.path.join(mask_dir, "masks", filename + ".png")
        ]

        found_mask = None
        for m_path in possible_masks:
            if os.path.exists(m_path):
                found_mask = m_path
                break

        if found_mask:
            pairs.append((img_path, found_mask))

    return pairs


def main():
    pairs = get_image_mask_pairs(ROOT_DIR)

    if not pairs:
        print("錯誤：找不到配對的圖片與遮罩！")
        return

    print(f"成功配對 {len(pairs)} 組資料。")

    np.random.seed(42)
    np.random.shuffle(pairs)
    target_pairs = pairs[:MAX_IMAGES_TO_TRAIN]

    X_list = []
    y_list = []

    print(f"[2/4] 開始提取特徵 (使用真實 Mask 訓練)...")

    for i, (img_path, mask_path) in enumerate(target_pairs):
        img = cv2.imread(img_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if img is None or mask is None:
            continue

        if img.shape[:2] != mask.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

        _, mask_binary = cv2.threshold(mask, 127, 1, cv2.THRESH_BINARY)

        labels_flat = mask_binary.reshape(-1)

        specular_indices = np.where(labels_flat == 1)[0]
        background_indices = np.where(labels_flat == 0)[0]

        if len(specular_indices) < 10:
            continue

        n_samples = SAMPLES_PER_IMAGE // 2

        if len(specular_indices) > n_samples:
            chosen_spec = np.random.choice(specular_indices, n_samples, replace=False)
        else:
            chosen_spec = specular_indices

        if len(background_indices) > n_samples:
            chosen_bg = np.random.choice(background_indices, n_samples, replace=False)
        else:
            chosen_bg = background_indices

        selected_indices = np.concatenate([chosen_spec, chosen_bg])

        feats_flat = extract_features(img)

        X_list.append(feats_flat[selected_indices])
        y_list.append(labels_flat[selected_indices])

        if (i + 1) % 20 == 0:
            print(f"      已處理 {i+1} / {len(target_pairs)} 張...")

    if not X_list:
        print("錯誤：沒有提取到特徵。")
        return

    X_train = np.vstack(X_list)
    y_train = np.concatenate(y_list)

    print(f"[3/4] 訓練模型中 (樣本數: {len(y_train)})...")

    clf = ExtraTreesClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
    clf.fit(X_train, y_train)

    print(f"[4/4] 儲存模型至: {MODEL_OUTPUT}")
    joblib.dump(clf, MODEL_OUTPUT)


if __name__ == "__main__":
    main()
