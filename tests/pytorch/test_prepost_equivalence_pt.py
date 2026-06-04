import math

import numpy as np
import torch
from torch.nn.functional import pad
from torchvision.transforms import functional as F

from doctr.models.detection.differentiable_binarization.base import DBPostProcessor
from doctr.models.preprocessor import PreProcessor


def _reference_preprocess_sample(
    x,
    output_size,
    mean,
    std,
    preserve_aspect_ratio=False,
    symmetric_pad=False,
):
    tensor = torch.from_numpy(x.copy()).permute(2, 0, 1)
    target_ratio = output_size[0] / output_size[1]
    actual_ratio = tensor.shape[-2] / tensor.shape[-1]

    if not preserve_aspect_ratio or target_ratio == actual_ratio:
        tensor = F.resize(tensor, output_size, interpolation=F.InterpolationMode.BILINEAR, antialias=True)
    else:
        if actual_ratio > target_ratio:
            tmp_size = (output_size[0], max(int(output_size[0] / actual_ratio), 1))
        else:
            tmp_size = (max(int(output_size[1] * actual_ratio), 1), output_size[1])

        tensor = F.resize(tensor, tmp_size, interpolation=F.InterpolationMode.BILINEAR, antialias=True)
        pad_values = (0, output_size[1] - tensor.shape[-1], 0, output_size[0] - tensor.shape[-2])
        if symmetric_pad:
            half_pad = (math.ceil(pad_values[1] / 2), math.ceil(pad_values[3] / 2))
            pad_values = (half_pad[0], pad_values[1] - half_pad[0], half_pad[1], pad_values[3] - half_pad[1])
        tensor = pad(tensor, pad_values)

    if tensor.dtype == torch.uint8:
        tensor = tensor.to(dtype=torch.float32).div(255).clip(0, 1)
    else:
        tensor = tensor.to(dtype=torch.float32)

    mean_tensor = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
    std_tensor = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)
    return (tensor - mean_tensor) / std_tensor


def _reference_preprocess_batches(samples, output_size, batch_size, mean, std, **kwargs):
    tensors = [_reference_preprocess_sample(sample, output_size, mean, std, **kwargs) for sample in samples]
    return [torch.stack(tensors[idx : idx + batch_size], dim=0) for idx in range(0, len(tensors), batch_size)]


def test_preprocessor_list_matches_reference_for_variable_shapes():
    rng = np.random.default_rng(123)
    samples = [
        rng.integers(0, 256, size=(80, 40, 3), dtype=np.uint8),
        rng.integers(0, 256, size=(32, 128, 3), dtype=np.uint8),
        rng.integers(0, 256, size=(47, 73, 3), dtype=np.uint8),
        rng.random(size=(21, 65, 3), dtype=np.float32),
    ]
    output_size = (32, 128)
    batch_size = 2
    mean = (0.694, 0.695, 0.693)
    std = (0.299, 0.296, 0.301)

    processor = PreProcessor(
        output_size,
        batch_size,
        mean=mean,
        std=std,
        preserve_aspect_ratio=True,
        symmetric_pad=True,
    )

    actual = processor(samples)
    expected = _reference_preprocess_batches(
        samples,
        output_size,
        batch_size,
        mean,
        std,
        preserve_aspect_ratio=True,
        symmetric_pad=True,
    )

    assert len(actual) == len(expected)
    for actual_batch, expected_batch in zip(actual, expected):
        torch.testing.assert_close(actual_batch, expected_batch, rtol=0, atol=0)


def test_dbpostprocessor_straight_matches_baseline_boxes():
    proba_map = np.zeros((1, 64, 64, 1), dtype=np.float32)
    proba_map[0, 10:21, 12:31, 0] = 0.91
    proba_map[0, 34:47, 40:55, 0] = 0.73
    proba_map[0, 5:7, 5:7, 0] = 0.95

    out = DBPostProcessor(assume_straight_pages=True)(proba_map)[0][0]

    expected = np.array(
        [
            [0.546875, 0.453125, 0.953125, 0.828125, 0.63549101],
            [0.109375, 0.078125, 0.578125, 0.421875, 0.79245830],
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(out, expected, rtol=1e-7, atol=1e-7)


def test_dbpostprocessor_rotated_matches_baseline_boxes():
    proba_map = np.zeros((1, 64, 64, 1), dtype=np.float32)
    proba_map[0, 10:21, 12:31, 0] = 0.91
    proba_map[0, 34:47, 40:55, 0] = 0.73
    proba_map[0, 5:7, 5:7, 0] = 0.95

    out = DBPostProcessor(assume_straight_pages=False)(proba_map)[0][0]

    expected = np.array(
        [
            [
                [0.546875, 0.453125],
                [0.921875, 0.453125],
                [0.921875, 0.796875],
                [0.546875, 0.796875],
                [0.0, 0.73000002],
            ],
            [
                [0.109375, 0.078125],
                [0.546875, 0.078125],
                [0.546875, 0.390625],
                [0.109375, 0.390625],
                [0.0, 0.91000003],
            ],
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(out, expected, rtol=1e-7, atol=1e-7)
