"""
ファイル: reduce_plotclass_with_SAM_and_eval.py
内容:
 1) reduce_plotclass に完全統合した SAM 前処理付きパイプライン
 2) VisA 全クラス（12種）の最適パラメータ表を辞書形式で添付
 3) AUC 変化を比較するための一括評価関数／スクリプト

使い方（概要）:
 - PyTorch/SAM は前処理（マスク生成）に使用します。TensorFlow(MRMG)は既存コードを流用します。
 - 必要な箇所は # TODO として目立つコメントを残しています。そこに自分の MRMG -> reduce_plotclass の関数を接続してください。

依存:
 pip install torch torchvision opencv-python pillow git+https://github.com/facebookresearch/segment-anything.git
 pip install tensorflow scikit-learn tqdm

注意:
 - SAM モデルの checkpoint パス(sam_vit_b_01ec64.pth 等)は事前にダウンロードしておいてください。
 - SAM はGPU（CUDA）で動かすと高速です。

"""

# ======================================================
# 共通設定・ユーティリティ
# ======================================================
import os
import time
import cv2
import numpy as np
import torch
from segment_anything import sam_model_registry, SamPredictor
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
import tensorflow as tf

# ------------------
# SAM 初期化
# ------------------
SAM_CHECKPOINT = os.environ.get('SAM_CHECKPOINT', 'sam_vit_b_01ec64.pth')
SAM_MODEL_TYPE = "vit_b"
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

sam = sam_model_registry[SAM_MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
sam.to(DEVICE)
predictor = SamPredictor(sam)

# ======================================================
# VisA クラス別パラメータ表（12クラス想定）
# keys は VisA のクラス名と合わせてください
# ======================================================
VISA_PROMPT_PARAMS = {
    # 以下は例・推奨設定。必要に応じてチューニングしてください。
    'capsules':      {'bbox': (0.1,0.1,0.9,0.9), 'pos': [(0.5,0.5)], 'neg': [(0.05,0.05),(0.95,0.05),(0.05,0.95),(0.95,0.95)]},
    'candle':        {'bbox': (0.15,0.15,0.85,0.85), 'pos': [(0.5,0.5),(0.4,0.3),(0.6,0.3),(0.4,0.7),(0.6,0.7)], 'neg': [(0.02,0.02),(0.98,0.02),(0.02,0.98),(0.98,0.98)]},
    'pcb':           {'bbox': (0.08,0.08,0.92,0.92), 'pos': [(0.5,0.5),(0.3,0.3),(0.7,0.3),(0.3,0.7),(0.7,0.7)], 'neg': [(0.02,0.02),(0.98,0.02),(0.02,0.98),(0.98,0.98)]},
    'macaroni':      {'bbox': (0.15,0.15,0.85,0.85), 'pos': [(0.5,0.5),(0.45,0.35),(0.55,0.35),(0.45,0.65),(0.55,0.65)], 'neg': [(0.05,0.05),(0.95,0.05),(0.05,0.95),(0.95,0.95)]},
    'transistor':    {'bbox': (0.1,0.1,0.9,0.9), 'pos': [(0.5,0.5)], 'neg': [(0.02,0.02),(0.98,0.02),(0.02,0.98),(0.98,0.98)]},
    'chewinggum':    {'bbox': (0.12,0.12,0.88,0.88), 'pos': [(0.5,0.5),(0.4,0.35),(0.6,0.35),(0.4,0.65),(0.6,0.65)], 'neg': [(0.05,0.05),(0.95,0.05),(0.05,0.95),(0.95,0.95)]},
    'screw':         {'bbox': (0.25,0.25,0.75,0.75), 'pos': [(0.5,0.5)], 'neg': [(0.1,0.1),(0.9,0.1),(0.1,0.9),(0.9,0.9)]},
    'pill':          {'bbox': (0.25,0.25,0.75,0.75), 'pos': [(0.5,0.5)], 'neg': [(0.1,0.1),(0.9,0.1),(0.1,0.9),(0.9,0.9)]},
    'glass':         {'bbox': (0.1,0.1,0.9,0.9), 'pos': [(0.5,0.5),(0.45,0.35),(0.55,0.35)], 'neg': [(0.05,0.05),(0.95,0.05),(0.05,0.95),(0.95,0.95)]},
    'leather':       {'bbox': (0.12,0.12,0.88,0.88), 'pos': [(0.5,0.5),(0.4,0.4),(0.6,0.6)], 'neg': [(0.05,0.05),(0.95,0.05),(0.05,0.95),(0.95,0.95)]},
    'zipper':        {'bbox': (0.12,0.12,0.88,0.88), 'pos': [(0.5,0.5),(0.48,0.35),(0.52,0.35)], 'neg': [(0.05,0.05),(0.95,0.05),(0.05,0.95),(0.95,0.95)]},
    'default':       {'bbox': (0.1,0.1,0.9,0.9), 'pos': [(0.5,0.5)], 'neg': [(0.05,0.05),(0.95,0.05),(0.05,0.95),(0.95,0.95)]}
}

# ヘルパー: 正負点と bbox を predictor が要求するフォーマットに変換
def build_prompt_from_params(h, w, params):
    left, top, right, bottom = params['bbox']
    bbox = np.array([int(w*left), int(h*top), int(w*right), int(h*bottom)])

    pos = [(int(w*x), int(h*y)) for (x,y) in params['pos']]
    neg = [(int(w*x), int(h*y)) for (x,y) in params['neg']]

    points = np.array(pos + neg)
    labels = np.array([1]*len(pos) + [0]*len(neg))
    return points, labels, bbox

# ======================================================
# SAM を用いた前景抽出関数（クラス名で最適化）
# ======================================================

def extract_foreground_with_sam_np(image_path, classname='default', postproc=True, img_size=(224,224)):
    """ numpy 入出力版: tf.data 用ではない単発処理向け
    戻り値:
      fg_img: 前景を残したRGB numpy array (H,W,3) float32 [0,1]
      mask: binary mask uint8 (H,W)
    """
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(image_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]

    params = VISA_PROMPT_PARAMS.get(classname, VISA_PROMPT_PARAMS['default'])
    points, labels, bbox = build_prompt_from_params(h, w, params)

    # predictor に渡すには float 型で座標が必要
    predictor.set_image(img_rgb)
    masks, scores, _ = predictor.predict(
        point_coords=points.astype(float),
        point_labels=labels.astype(int),
        box=bbox.astype(int),
        multimask_output=True
    )

    best_idx = int(np.argmax(scores))
    mask = masks[best_idx].astype(np.uint8)

    # マスクの後処理
    if postproc:
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    fg = img_rgb.copy()
    fg[mask==0] = 0

    fg = cv2.resize(fg, img_size)
    fg = fg.astype(np.float32) / 255.0
    return fg, mask

# ======================================================
# tf.data.Dataset に統合するラッパー
# ======================================================

def sam_tf_wrapper(path, classname_tf, img_size=(224,224)):
    # path: tf.string, classname_tf: tf.string
    def _py(path_str, classname_str):
        return extract_foreground_with_sam_np(path_str.decode('utf-8'), classname_str.decode('utf-8'), img_size=img_size)[0]

    img = tf.py_function(func=_py, inp=[path, classname_tf], Tout=tf.float32)
    img.set_shape([img_size[0], img_size[1], 3])
    return img

# ======================================================
# reduce_plotclass.py と連携するためのアダプタ
# (ユーザーの既存関数名に合わせて差し替えて使う)
# ======================================================

def create_sam_preprocessed_dataset(image_paths, class_names, batch_size=16, img_size=(224,224)):
    """
    image_paths: list of str
    class_names: list of str (対応するクラス名)
    returns: tf.data.Dataset yielding batches of preprocessed images
    """
    paths_ds = tf.data.Dataset.from_tensor_slices(image_paths)
    classes_ds = tf.data.Dataset.from_tensor_slices(class_names)
    ds = tf.data.Dataset.zip((paths_ds, classes_ds))

    def map_fn(path, cls):
        img = sam_tf_wrapper(path, cls, img_size=img_size)
        return img

    ds = ds.map(map_fn, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

# ======================================================
# AUC 変化を比較する一括評価ユーティリティ
# - 既存 MRMG の処理関数（特徴抽出→スコア→AUC）はユーザの関数を使う
# - ここでは "run_mrmg_on_dataset" をユーザが実装・接続する想定
# ======================================================

# --------------- ユーザーが実装する必要がある関数（TODO） ---------------
# 例:
# def run_mrmg_on_batch(batch_images):
#     # batch_images: numpy array shape (B,H,W,3)
#     # return: anomaly_scores: numpy array shape (B,)
#     pass
#
# def compute_auc_for_class(ground_truth_labels, anomaly_scores):
#     return roc_auc_score(ground_truth_labels, anomaly_scores)
# ---------------------------------------------------------------------------


def evaluate_auc_change(
    image_paths, class_names, gt_labels,   # lists, aligned
    baseline_run_fn,   # function(image_paths_subset) -> anomaly_scores
    use_sam=True,
    img_size=(224,224),
    batch_size=16,
    reduce_step=10,
    points_to_reduce=None   # optional: list of int for reduce_by values
):
    """
    baseline_run_fn: 関数。引数は list of image paths, 戻りは ndarray anomaly_scores
    gt_labels: 0/1 labels aligned with image_paths

    戻り値: dict with keys:
        'baseline_auc', 'sam_auc', 'per_point_results' (list of dicts)
    """
    n = len(image_paths)
    assert len(class_names) == n and len(gt_labels) == n

    if points_to_reduce is None:
        points_to_reduce = list(range(0, min(100, n)+1, reduce_step))

    results = {'baseline':{}, 'sam':{}, 'per_point':[]}

    # Baseline（既存 pipeline にそのまま渡す）
    print('== Baseline run ==')
    baseline_scores = baseline_run_fn(image_paths)
    baseline_auc = roc_auc_score(gt_labels, baseline_scores)
    results['baseline']['scores'] = baseline_scores
    results['baseline']['auc'] = float(baseline_auc)
    print(f'Baseline AUC: {baseline_auc:.4f}')

    # SAM 前処理あり
    if use_sam:
        print('== SAM preprocessed run ==')
        # すべての画像を SAM 前処理して一時保存（メモリ節約のためバッチ処理）
        sam_scores = []
        batch_images = []
        batch_paths = []
        for p, cls in tqdm(zip(image_paths, class_names), total=len(image_paths)):
            fg, _ = extract_foreground_with_sam_np(p, classname=cls, img_size=img_size)
            batch_images.append(fg)
            batch_paths.append(p)
            if len(batch_images) >= batch_size:
                # baseline_run_fn を使って同じ MRMG 実行関数で評価
                imgs_np = np.stack(batch_images, axis=0)
                # TODO: もし baseline_run_fn はパスを受け取る想定なら別のフックを用意
                # ここでは model が numpy images を受け取れることを想定
                batch_scores = baseline_run_fn(imgs_np)
                sam_scores.extend(batch_scores.tolist())
                batch_images, batch_paths = [], []
        # 残り
        if len(batch_images) > 0:
            imgs_np = np.stack(batch_images, axis=0)
            batch_scores = baseline_run_fn(imgs_np)
            sam_scores.extend(batch_scores.tolist())

        sam_auc = roc_auc_score(gt_labels, np.array(sam_scores))
        results['sam']['scores'] = np.array(sam_scores)
        results['sam']['auc'] = float(sam_auc)
        print(f'SAM AUC: {sam_auc:.4f}')

    # さらにポイントを削減して実験する (例: プロットの10点ずつ削減など)
    print('== Per-point reduction experiments ==')
    for reduce_by in points_to_reduce:
        # TODO: ユーザーの reduce_plotclass に合わせてサブセットを作る
        # ここでは単純に image_paths[:n-reduce_by] を使用
        subset_paths = image_paths[:max(1, n - reduce_by)]
        subset_labels = gt_labels[:max(1, n - reduce_by)]

        base_scores = baseline_run_fn(subset_paths)
        base_auc = roc_auc_score(subset_labels, base_scores)

        if use_sam:
            # サブセットに対して SAM 前処理＆評価
            sam_scores_sub = []
            for p, cls in zip(subset_paths, class_names[:len(subset_paths)]):
                fg, _ = extract_foreground_with_sam_np(p, classname=cls, img_size=img_size)
                # baseline_run_fn が numpy images を受け取る場合
                s = baseline_run_fn(np.expand_dims(fg, axis=0))
                sam_scores_sub.append(float(s[0]))
            sam_auc_sub = roc_auc_score(subset_labels, np.array(sam_scores_sub))
        else:
            sam_auc_sub = None

        results['per_point'].append({
            'reduce_by': reduce_by,
            'baseline_auc': float(base_auc),
            'sam_auc': float(sam_auc_sub) if sam_auc_sub is not None else None,
            'n_images': len(subset_paths)
        })
        print(f'reduce_by={reduce_by}: baseline_auc={base_auc:.4f}, sam_auc={sam_auc_sub if sam_auc_sub is not None else "-"}')

    return results

# ======================================================
# CLI 風の実行例（ユーザーはここを編集して自分のパイプラインに合わせる）
# ======================================================
if __name__ == '__main__':
    # --- テスト用途の簡易例 ---
    # TODO: 以下はサンプル。実データパス・クラス名・gtラベルはユーザで差し替え。
    sample_image_dir = 'data/visA_sample/raw'
    image_paths = [os.path.join(sample_image_dir, p) for p in os.listdir(sample_image_dir) if p.lower().endswith('.jpg')]
    image_paths = sorted(image_paths)

    # サンプルのクラス名リスト（画像順に合わせる）
    class_names = ['default'] * len(image_paths)  # 実運用では各画像のクラス名を与える

    # サンプル GT (0/1)
    gt_labels = [0] * len(image_paths)  # 実データでは正確な GT を渡す

    # TODO: ユーザーの MRMG 実行関数をここで定義 / import
    def dummy_mrmg_run(input_batch):
        # 入力が paths(list) の場合、ここをパス版に対応させる
        # 入力が numpy images の場合: shape (B,H,W,3)
        if isinstance(input_batch, list) or isinstance(input_batch, tuple):
            # ここではランダムスコアを返すダミー
            return np.random.rand(len(input_batch))
        else:
            # numpy array
            return np.random.rand(input_batch.shape[0])

    results = evaluate_auc_change(
        image_paths=image_paths,
        class_names=class_names,
        gt_labels=gt_labels,
        baseline_run_fn=dummy_mrmg_run,
        use_sam=True,
        img_size=(224,224),
        batch_size=8,
        reduce_step=10
    )

    # 結果出力（CSV等に保存するコードを追加可能）
    import json
    with open('auc_comparison_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print('結果を auc_comparison_results.json に保存しました。')
