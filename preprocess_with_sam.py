# preprocess_with_sam.py
# reduce_plotclass.py の前で import して使える

import cv2
import numpy as np
import tensorflow as tf
from segment_anything import sam_model_registry, SamPredictor

# SAMモデル読み込み
sam_checkpoint = "sam_vit_b_01ec64.pth"
model_type = "vit_b"
sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
predictor = SamPredictor(sam)

# ---------------------------------------------
# SAM で前景抽出 → TensorFlow テンソルで返す
# ---------------------------------------------
def load_and_extract_tf(path, img_size=(224, 224)):
    path = path.numpy().decode()

    # OpenCVで画像読み込み
    img = cv2.imread(path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # SAM 前景抽出
    predictor.set_image(img_rgb)
    h, w = img_rgb.shape[:2]
    ip = np.array([[w // 2, h // 2]])
    il = np.array([1])

    masks, scores, _ = predictor.predict(
        point_coords=ip,
        point_labels=il,
        multimask_output=True
    )
    mask = masks[np.argmax(scores)]

    fg = img_rgb.copy()
    fg[mask == 0] = 0

    # TensorFlow形式へ
    fg = cv2.resize(fg, img_size)
    fg = fg.astype(np.float32) / 255.0

    return fg

# ---------------------------------------------
# tf.data.Dataset 対応 wrapper
# ---------------------------------------------
def tf_wrapper(path):
    img = tf.py_function(load_and_extract_tf, [path], Tout=tf.float32)
    img.set_shape([None, None, 3])  # 必須
    return img
