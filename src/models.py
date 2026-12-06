"""Architectures : baseline CNN et MobileNetV2 (transfer learning).

Les modèles sortent un LOGIT (pas de sigmoid) : nécessaire pour le temperature scaling.
Le MobileNetV2 est construit "à plat" (pas de sous-modèle imbriqué) pour que Grad-CAM
puisse accéder directement à la couche `out_relu`.
"""
import tensorflow as tf

from . import config as C

keras = tf.keras
layers = tf.keras.layers

HEAD_LAYERS = ("gap", "head_dropout", "logit")


def build_baseline_cnn(input_shape=(C.IMG_SIZE, C.IMG_SIZE, 3)) -> keras.Model:
    inputs = keras.Input(shape=input_shape, name="image")
    x = inputs
    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(128, 3, padding="same", activation="relu", name="last_conv")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(C.DROPOUT, name="head_dropout")(x)
    outputs = layers.Dense(1, name="logit")(x)
    return keras.Model(inputs, outputs, name="baseline_cnn")


def build_mobilenetv2(input_shape=(C.IMG_SIZE, C.IMG_SIZE, 3)) -> keras.Model:
    base = keras.applications.MobileNetV2(input_shape=input_shape, include_top=False, weights="imagenet")
    x = layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = layers.Dropout(C.DROPOUT, name="head_dropout")(x)
    outputs = layers.Dense(1, name="logit")(x)
    model = keras.Model(base.input, outputs, name="medvision_mobilenetv2")
    freeze_backbone(model)
    return model


def freeze_backbone(model: keras.Model) -> None:
    """Phase 1 : seule la tête est entraînable."""
    for layer in model.layers:
        layer.trainable = layer.name in HEAD_LAYERS


def unfreeze_top(model: keras.Model, n_layers: int = C.N_UNFROZEN_LAYERS) -> None:
    """Phase 2 : dégèle les n dernières couches du backbone (BatchNorm restent gelées)."""
    freeze_backbone(model)
    backbone = [l for l in model.layers
                if l.name not in HEAD_LAYERS and not isinstance(l, layers.InputLayer)]
    for layer in backbone[-n_layers:]:
        if not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True


def compile_model(model: keras.Model, lr: float) -> keras.Model:
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss=keras.losses.BinaryCrossentropy(from_logits=True),
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.0),   # logit 0 = proba 0.5
            keras.metrics.AUC(name="auc", from_logits=True),
            keras.metrics.Recall(name="recall", thresholds=0.0),
            keras.metrics.Precision(name="precision", thresholds=0.0),
        ],
    )
    return model


def count_trainable(model: keras.Model) -> int:
    return int(sum(tf.size(w).numpy() for w in model.trainable_weights))
