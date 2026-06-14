"""
MobileNetV3-Small (ImageNet pretrained) + a small classification head.

  * Pretrained features already encode "car-like edges", "wheel-like
    curves", "windshield-like reflectance". You'd never learn equally
    rich features from scratch on 64x64 binary crops in one epoch.
  * Far more robust to texture distractors (leaves, shadows, glare)
    because the backbone has seen millions of natural images.
  * Same forward latency as your custom model on CPU and tiny on GPU.
"""
import tensorflow as tf
from tensorflow.keras import applications, layers, models

from config import IMG_SIZE

BACKBONE_NAME = "backbone"


def build_model(trainable_backbone: bool = False) -> tf.keras.Model:
    backbone = applications.MobileNetV3Small(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
        include_preprocessing=False,   # we feed [0,1] ourselves
    )
    backbone._name = BACKBONE_NAME
    backbone.trainable = trainable_backbone

    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    # MobileNetV3 expects [-1, 1]
    x = layers.Rescaling(2.0, offset=-1.0)(inputs)
    x = backbone(x, training=trainable_backbone)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return models.Model(inputs, outputs, name="parking_classifier")
