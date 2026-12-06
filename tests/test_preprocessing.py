import numpy as np

from src.preprocessing import denormalize, normalize, to_model_input


def test_output_shape_and_range():
    img = np.random.randint(0, 256, size=(300, 280), dtype=np.uint8)
    x = to_model_input(img)
    assert x.shape == (1, 224, 224, 3)
    assert x.dtype == np.float32
    assert x.min() >= -1.0 and x.max() <= 1.0


def test_batch_and_channel_formats():
    batch = np.random.randint(0, 256, size=(4, 224, 224, 1), dtype=np.uint8)
    assert to_model_input(batch).shape == (4, 224, 224, 3)


def test_normalization_matches_mobilenetv2():
    # mobilenet_v2.preprocess_input : x / 127.5 - 1
    assert normalize(np.float32(0)) == -1.0
    assert normalize(np.float32(255)) == 1.0
    assert np.isclose(denormalize(normalize(np.float32(100))), 100)


def test_three_channels_are_identical():
    img = np.random.randint(0, 256, size=(224, 224), dtype=np.uint8)
    x = to_model_input(img)[0]
    assert np.array_equal(x[..., 0], x[..., 1]) and np.array_equal(x[..., 1], x[..., 2])
