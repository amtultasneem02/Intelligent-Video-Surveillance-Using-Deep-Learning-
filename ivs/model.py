"""The spatio-temporal autoencoder (STAE).

Architecture from Chong and Tay, "Abnormal Event Detection in Videos using Spatiotemporal
Autoencoder" (ISNN 2017, arXiv:1701.01546):

    input 227x227x10 frames
    -> Conv3D 128 filters 11x11, stride 4      (spatial encoder: what things look like)
    -> Conv3D 64 filters 5x5, stride 2
    -> ConvLSTM 64 -> ConvLSTM 32 -> ConvLSTM 64  (temporal encoder/decoder: how things move)
    -> Conv3DTranspose 128 5x5, stride 2       (spatial decoder)
    -> Conv3DTranspose 1 11x11, stride 4       -> rebuilt 227x227x10 frames

Change from the first version: inputs are scaled to [0, 1] and the last layer uses a sigmoid,
so the output range matches the input range exactly.
"""

from __future__ import annotations

import keras
from keras import layers

from .config import SIZE, WINDOW


def build_stae(size: int = SIZE, window: int = WINDOW, learning_rate: float = 1e-4) -> keras.Model:
    inputs = keras.Input(shape=(size, size, window, 1), name="frames")
    x = layers.Conv3D(128, (11, 11, 1), strides=(4, 4, 1), padding="valid", activation="tanh")(inputs)
    x = layers.Conv3D(64, (5, 5, 1), strides=(2, 2, 1), padding="valid", activation="tanh")(x)

    # ConvLSTM2D expects (time, height, width, channels): move the time axis to the front.
    x = layers.Permute((3, 1, 2, 4))(x)
    x = layers.ConvLSTM2D(64, (3, 3), padding="same", dropout=0.4, recurrent_dropout=0.3, return_sequences=True)(x)
    x = layers.ConvLSTM2D(32, (3, 3), padding="same", dropout=0.3, return_sequences=True)(x)
    x = layers.ConvLSTM2D(64, (3, 3), padding="same", dropout=0.5, return_sequences=True)(x)
    x = layers.Permute((2, 3, 1, 4))(x)

    x = layers.Conv3DTranspose(128, (5, 5, 1), strides=(2, 2, 1), padding="valid", activation="tanh")(x)
    outputs = layers.Conv3DTranspose(1, (11, 11, 1), strides=(4, 4, 1), padding="valid",
                                     activation="sigmoid", name="rebuilt")(x)

    model = keras.Model(inputs, outputs, name="stae")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss="mse")
    return model


def load(path) -> keras.Model:
    return keras.models.load_model(path)
