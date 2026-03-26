#data_load.py
# データロードユーティリティ群

import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
# TensorFlowがGPUを使うよう明示
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.experimental.set_memory_growth(gpus[0], True)
    except RuntimeError as e:
        print(e)

def _image_generator(path, size):
    for root, _, files in os.walk(path):
        for fname in files:
            if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                fpath = os.path.join(root, fname)
                img = load_img(fpath, target_size=(size, size))
                yield img_to_array(img).astype('float32')

def load_train_data(class_name, size, batch_size=32):
    path = f"/home/tomomaya/visa/visa_dataset/{class_name}/train/normal/pict"
    return tf.data.Dataset.from_generator(
        lambda: _image_generator(path, size),
        output_signature=tf.TensorSpec(shape=(size, size, 3), dtype=tf.float32)
    ).batch(batch_size)

def load_train_data_sam(class_name, size, batch_size=32):
    path = f"/home/tomomaya/visa/visa_dataset_sam/{class_name}/train/normal/pict"
    return tf.data.Dataset.from_generator(
        lambda: _image_generator(path, size),
        output_signature=tf.TensorSpec(shape=(size, size, 3), dtype=tf.float32)
    ).batch(batch_size)

def load_train_data_edge_sam(class_name, size, batch_size=32):
    path = f"/home/tomomaya/visa/visa_dataset_edge_sam/{class_name}_edge_unsharp_mask/train/normal/pict"
    return tf.data.Dataset.from_generator(
        lambda: _image_generator(path, size),
        output_signature=tf.TensorSpec(shape=(size, size, 3), dtype=tf.float32)
    ).batch(batch_size)

def load_train_data_edge(class_name, size, batch_size=32):
    path = f"/home/tomomaya/visa/visa_dataset/{class_name}_edge_unsharp_mask/train/normal/pict"
    return tf.data.Dataset.from_generator(
        lambda: _image_generator(path, size),
        output_signature=tf.TensorSpec(shape=(size, size, 3), dtype=tf.float32)
    ).batch(batch_size)

def load_seijou_data(class_name, size, batch_size=32):
    path = f"/home/tomomaya/visa/visa_dataset/{class_name}/test/normal/pict"
    return tf.data.Dataset.from_generator(
        lambda: _image_generator(path, size),
        output_signature=tf.TensorSpec(shape=(size, size, 3), dtype=tf.float32)
    ).batch(batch_size)

def load_ijou_data(class_name, size, batch_size=32):
    path = f"/home/tomomaya/visa/visa_dataset/{class_name}/test/anomaly/pict"

    def gen():
        for root, _, files in os.walk(path):
            for fname in files:
                if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')) and "good" not in fname.lower():
                    fpath = os.path.join(root, fname)
                    img = load_img(fpath, target_size=(size, size))
                    yield img_to_array(img).astype('float32')

    return tf.data.Dataset.from_generator(
        gen,
        output_signature=tf.TensorSpec(shape=(size, size, 3), dtype=tf.float32)
    ).batch(batch_size)
