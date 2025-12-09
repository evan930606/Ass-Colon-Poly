import os
import shutil

def main():
    img_dataset_dir = "../dataset/image"
    mask_dataset_dir = "../dataset/masks"
    mask_source_base = "../image/remove_specular_reflection/Annotations"

    if not os.path.exists(img_dataset_dir):
        return
    if not os.path.exists(mask_dataset_dir):
        os.makedirs(mask_dataset_dir)

    n_input = input("請輸入數字 n (例如 0, 1, 12): ").strip()
    n = int(n_input)

    folder_n_str = f"{n:03d}"
    prefix_n_str = str(n)

    mask_source_dir = os.path.join(mask_source_base, f"hyperK_{folder_n_str}")
    if not os.path.exists(mask_source_dir):
        return

    files = [
        f for f in os.listdir(img_dataset_dir)
        if os.path.isfile(os.path.join(img_dataset_dir, f)) and f[0].isdigit()
    ]

    count = 0

    for filename in files:
        src_img_path = os.path.join(img_dataset_dir, filename)
        src_mask_path = os.path.join(mask_source_dir, filename)
        dst_mask_temp_path = os.path.join(mask_dataset_dir, filename)

        if os.path.exists(src_mask_path):
            shutil.move(src_mask_path, dst_mask_temp_path)

            new_filename = f"h{prefix_n_str}_{filename}"
            new_img_path = os.path.join(img_dataset_dir, new_filename)
            new_mask_path = os.path.join(mask_dataset_dir, new_filename)

            os.rename(src_img_path, new_img_path)
            os.rename(dst_mask_temp_path, new_mask_path)
            count += 1

if __name__ == "__main__":
    main()
