"""Proposed hybrid classifier, its ablation variants, and baselines.

hybrid_v1  = the model described in the submitted paper (Table II):
             Conv(64) -> MaxPool -> Flatten -> Dense(128) -> Reshape(16x8)
             -> MHA(4 heads, key_dim 8) -> Add -> LayerNorm -> Flatten
             -> Dense(128) -> Dense(64) -> Dense(N, softmax)
             ~33.6 M params, 99.9 % of them in Dense(1).

hybrid_v2  = RECOMMENDED fix for the reviewers' novelty / design concern:
             attention is applied over SPATIAL tokens of the conv feature map
             (each token = one image region) with positional embedding, instead
             of over 16 arbitrary chunks of a dense vector. ~0.3 M params.

Ablations (switch off one component at a time): no_attention, no_residual,
no_layernorm, cnn_only, attention_only.
"""
import tensorflow as tf
from tensorflow.keras import layers as L


# --------------------------------------------------------------- v1 (paper)
def hybrid_v1(n_classes, size=128, attention=True, residual=True, layernorm=True,
              conv=True, name="hybrid_v1"):
    inp = L.Input((size, size, 3))
    x = inp
    if conv:
        x = L.Conv2D(64, 3, padding="same", activation="relu")(x)
        x = L.MaxPooling2D(2)(x)
    else:                                   # attention-only: no conv feature extractor
        x = L.AveragePooling2D(2)(x)
    x = L.Flatten()(x)
    x = L.Dense(128, activation="relu")(x)
    t = L.Reshape((16, 8))(x)
    h = t
    if attention:
        a = L.MultiHeadAttention(num_heads=4, key_dim=8)(t, t)
        h = L.Add()([a, t]) if residual else a
    if layernorm:
        h = L.LayerNormalization()(h)
    x = L.Flatten()(h)
    x = L.Dense(128, activation="relu")(x)
    x = L.Dense(64, activation="relu")(x)
    out = L.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inp, out, name=name)


# -------------------------------------------------------- v2 (recommended)
class PosEmbed(L.Layer):
    def build(self, s):
        self.pos = self.add_weight(name="pos", shape=(1, s[1], s[2]),
                                   initializer="random_normal")

    def call(self, x):
        return x + self.pos


def _conv_bn(x, f, s=1):
    x = L.Conv2D(f, 3, strides=s, padding="same", use_bias=False)(x)
    x = L.BatchNormalization()(x)
    return L.Activation("gelu")(x)


def _encoder(x, dim, heads, attention=True, residual=True, layernorm=True, drop=0.1):
    h = L.LayerNormalization()(x) if layernorm else x
    if attention:
        h = L.MultiHeadAttention(heads, dim // heads, dropout=drop)(h, h)
        x = L.Add()([x, h]) if residual else h
    h = L.LayerNormalization()(x) if layernorm else x
    h = L.Dense(dim * 2, activation="gelu")(h)
    h = L.Dropout(drop)(h)
    h = L.Dense(dim)(h)
    return L.Add()([x, h]) if residual else h


def hybrid_v2(n_classes, size=128, dim=64, heads=4, depth=2, attention=True,
              residual=True, layernorm=True, conv=True, name="hybrid_v2"):
    inp = L.Input((size, size, 3))
    if conv:                               # 128 -> 16 spatial grid (256 tokens)
        x = _conv_bn(inp, 32, 2)
        x = _conv_bn(x, 32)
        x = _conv_bn(x, 64, 2)
        x = _conv_bn(x, dim, 2)
    else:                                  # ViT-style 8x8 patchify (attention-only)
        x = L.Conv2D(dim, 8, strides=8)(inp)
    g = x.shape[1]
    t = L.Reshape((g * g, dim))(x)
    t = PosEmbed()(t)
    for _ in range(depth):
        t = _encoder(t, dim, heads, attention, residual, layernorm)
    t = L.LayerNormalization()(t) if layernorm else t
    x = L.GlobalAveragePooling1D()(t)
    x = L.Dropout(0.2)(x)
    out = L.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inp, out, name=name)


ABLATIONS = {
    "full":           dict(),
    "no_attention":   dict(attention=False),
    "no_residual":    dict(residual=False),
    "no_layernorm":   dict(layernorm=False),
    "cnn_only":       dict(attention=False, layernorm=False),
    "attention_only": dict(conv=False),
}


# --------------------------------------------------------------- baselines
def baseline(name, n_classes, size=128, pretrained=True):
    apps = tf.keras.applications
    table = {
        "ResNet50":       (apps.ResNet50, apps.resnet50.preprocess_input),
        "DenseNet121":    (apps.DenseNet121, apps.densenet.preprocess_input),
        "MobileNetV2":    (apps.MobileNetV2, apps.mobilenet_v2.preprocess_input),
        "EfficientNetB0": (apps.EfficientNetB0, lambda x: x),   # has own rescaling
        "ConvNeXtTiny":   (apps.ConvNeXtTiny, lambda x: x),
    }
    ctor, prep = table[name]
    inp = L.Input((size, size, 3))
    x = L.Lambda(lambda z: prep(z * 255.0))(inp)               # loader gives [0,1]
    base = ctor(include_top=False, weights="imagenet" if pretrained else None,
                input_shape=(size, size, 3), pooling="avg")
    x = base(x)
    x = L.Dropout(0.2)(x)
    out = L.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inp, out, name=name)


BASELINES = ["ResNet50", "DenseNet121", "MobileNetV2", "EfficientNetB0", "ConvNeXtTiny"]


# ------------------------------------------- v3: pretrained CNN + Transformer encoder
def hybrid_v3(n_classes, size=128, dim=128, heads=4, depth=2, attention=True,
              residual=True, layernorm=True, conv=True, name="hybrid_v3"):
    """ImageNet-pretrained EfficientNet-B0 feature map (4x4x1280 at 128 px) ->
    1x1 projection -> 16 spatial tokens + position embedding -> 2 Transformer
    encoder blocks (MHA + MLP, residual, LayerNorm) -> mean token -> softmax.
    The CNN gives local texture features, the encoder relates image regions."""
    inp = L.Input((size, size, 3))
    if conv:
        base = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet",
                                                    input_shape=(size, size, 3))
        x = base(L.Lambda(lambda z: z * 255.0)(inp))
        x = L.Conv2D(dim, 1, activation="gelu")(x)
    else:                                   # attention-only ablation: ViT-style patches
        x = L.Conv2D(dim, 16, strides=16)(inp)
    g1, g2 = x.shape[1], x.shape[2]
    t = L.Reshape((g1 * g2, dim))(x)
    t = PosEmbed()(t)
    for _ in range(depth):
        t = _encoder(t, dim, heads, attention, residual, layernorm)
    t = L.LayerNormalization()(t) if layernorm else t
    x = L.GlobalAveragePooling1D()(t)
    x = L.Dropout(0.3)(x)
    out = L.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inp, out, name=name)


# ------------------------- v4: CNN path kept intact + gated Transformer branch
class ZeroGate(L.Layer):
    """Learnable scalar initialised at 0 (ReZero / LayerScale idea): at the start
    the model is exactly the pretrained CNN; the Transformer branch is added only
    as far as it helps the training loss."""
    def build(self, s):
        self.g = self.add_weight(name="g", shape=(), initializer="zeros")

    def call(self, x):
        return x * self.g


def hybrid_v4(n_classes, size=128, dim=256, heads=4, depth=2, attention=True,
              residual=True, layernorm=True, conv=True, name="hybrid_v4"):
    """EfficientNet-B0 (ImageNet) -> 4x4x1280 feature map.
    Branch 1 (local):  global average pooling of the CNN map (1280-d).
    Branch 2 (global): 1x1 projection -> 16 region tokens + position embedding ->
                       2 Transformer encoder blocks -> mean token -> back to 1280-d
                       -> zero-initialised gate.
    Fused feature = branch1 + gate * branch2 -> dropout -> softmax.
    With conv=False (attention-only ablation) the CNN is replaced by 16x16 patches."""
    inp = L.Input((size, size, 3))
    if conv:
        base = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet",
                                                    input_shape=(size, size, 3))
        fmap = base(L.Lambda(lambda z: z * 255.0)(inp))
    else:
        fmap = L.Conv2D(1280, 16, strides=16)(inp)
    local = L.GlobalAveragePooling2D()(fmap)
    if not (attention or layernorm):           # cnn_only ablation = plain CNN
        x = local
    else:
        t = L.Conv2D(dim, 1)(fmap)
        g1, g2 = t.shape[1], t.shape[2]
        t = L.Reshape((g1 * g2, dim))(t)
        t = PosEmbed()(t)
        for _ in range(depth):
            t = _encoder(t, dim, heads, attention, residual, layernorm)
        t = L.LayerNormalization()(t) if layernorm else t
        t = L.GlobalAveragePooling1D()(t)
        t = L.Dense(1280)(t)
        x = L.Add()([local, ZeroGate()(t)]) if residual else t
    x = L.Dropout(0.2)(x)
    out = L.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inp, out, name=name)


def build(arch, n_classes, variant="full", size=128):
    if arch == "hybrid_v1":
        return hybrid_v1(n_classes, size, **ABLATIONS[variant], name=f"v1_{variant}")
    if arch == "hybrid_v2":
        return hybrid_v2(n_classes, size, **ABLATIONS[variant], name=f"v2_{variant}")
    if arch == "hybrid_v4":
        return hybrid_v4(n_classes, size, **ABLATIONS[variant], name=f"v4_{variant}")
    if arch == "hybrid_v3":
        return hybrid_v3(n_classes, size, **ABLATIONS[variant], name=f"v3_{variant}")
    return baseline(arch, n_classes, size)
