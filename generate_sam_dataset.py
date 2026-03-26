import os
import cv2
import numpy as np
import torch
from segment_anything import sam_model_registry, SamPredictor
# -----------------------------
# SAM 初期化
# -----------------------------
SAM_CHECKPOINT = "/home/tomomaya/kazuk/uninet+MRMG/sam_vit_b_01ec64.pth"  # ←実パスに合わせる
MODEL_TYPE = "vit_b"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

sam = sam_model_registry[MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
sam.to(device=DEVICE)
sam_predictor = SamPredictor(sam)


def process_images_with_sam(input_folder, output_folder, classname, sam_predictor):
    if not os.path.exists(input_folder):
        print(f"Skipping: {input_folder}")
        return

    os.makedirs(output_folder, exist_ok=True)

    for idx, file_name in enumerate(os.listdir(input_folder)):
        if not file_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            continue

        input_path = os.path.join(input_folder, file_name)
        img_bgr = cv2.imread(input_path)
        if img_bgr is None:
            continue

        h, w = img_bgr.shape[:2]

        # クラス別 bbox（既に使っている想定）
        x1, y1, x2, y2 = get_default_bbox_for_class(classname, w, h)
        box = np.array([[x1, y1, x2, y2]], dtype=np.float32)

        sam_predictor.set_image(img_bgr[:, :, ::-1])
        masks, _, _ = sam_predictor.predict(
            box=box,
            multimask_output=False
        )

        mask = (masks[0] * 255).astype(np.uint8)
        fg = cv2.bitwise_and(img_bgr, img_bgr, mask=mask)

        # 保存
        base = os.path.splitext(file_name)[0]
        cv2.imwrite(os.path.join(output_folder, f"{base}_raw.png"), img_bgr)
        cv2.imwrite(os.path.join(output_folder, f"{base}_mask.png"), mask)
        cv2.imwrite(os.path.join(output_folder, f"{base}_fg.png"), fg)

def get_default_bbox_for_class(classname, w, h):
    """
    VisA の各クラスに対して適切な初期 bbox を返す。
    まずは全クラス共通の '中央70%領域' を使用。
    後でクラス別最適化をここに追加可能。
    """

    # 中央70%領域
    scale = 0.70
    box_w = int(w * scale)
    box_h = int(h * scale)

    x1 = (w - box_w) // 2
    y1 = (h - box_h) // 2
    x2 = x1 + box_w
    y2 = y1 + box_h

    return x1, y1, x2, y2

class_names = [
    "pcb3", "pipe_fryum", "candle", "capsules", "cashew",
    "chewinggum", "fryum", "macaroni1", "macaroni2",
    "pcb1", "pcb2", "pcb4"
]

sub_folders = [
    "train/normal/pict",
    "test/normal/pict",
    "test/anomaly/pict"
]

base_input_path = "/home/tomomaya/visa/visa_dataset"
base_output_path = "/home/tomomaya/visa/visa_dataset_sam"

if __name__ == "__main__":

    for class_name in class_names:
        for sub in sub_folders:

            input_folder = os.path.join(
                base_input_path, class_name, sub
            )

            output_folder = os.path.join(
                base_output_path,
                class_name,
                sub
            )

            print(f"[SAM] {class_name} | {sub}")
            process_images_with_sam(
                input_folder,
                output_folder,
                class_name,
                sam_predictor
            )

    print("\n✨ SAM preprocessing finished.\n")
