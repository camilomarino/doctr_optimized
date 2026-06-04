# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

import math
from typing import Any, overload

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn.functional import pad
from torchvision.transforms import functional as F
from torchvision.transforms import transforms as T

from doctr.transforms import Resize
from doctr.utils import Sample
from doctr.utils.multithreading import multithread_exec

__all__ = ["PreProcessor"]


class PreProcessor(nn.Module):
    """Implements an abstract preprocessor object which performs casting, resizing, batching and normalization.

    Args:
        output_size: expected size of each page in format (H, W)
        batch_size: the size of page batches
        mean: mean value of the training distribution by channel
        std: standard deviation of the training distribution by channel
        **kwargs: additional arguments for the resizing operation
    """

    def __init__(
        self,
        output_size: tuple[int, int],
        batch_size: int,
        mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        std: tuple[float, float, float] = (1.0, 1.0, 1.0),
        backend: str = "torch",
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if backend not in ("torch", "opencv"):
            raise ValueError("backend is expected to be either 'torch' or 'opencv'")
        self.batch_size = batch_size
        self.backend = backend
        self.resize: T.Resize = Resize(output_size, **kwargs)
        # Perform the division by 255 at the same time
        self.normalize = T.Normalize(mean, std)
        self._mean = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
        self._std = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)
        self._mean_np = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
        self._std_np = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)
        self._pad_value_np = ((0.0 - self._mean_np) / self._std_np).reshape(3, 1, 1)

    @overload
    def batch_inputs(
        self,
        samples: list[torch.Tensor],
    ) -> list[torch.Tensor]: ...

    @overload
    def batch_inputs(
        self,
        samples: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]: ...

    def batch_inputs(
        self, samples: list[torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]]
    ) -> list[torch.Tensor] | tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Gather samples into batches for inference purposes

        Args:
            samples: list of samples of shape (C, H, W) or
                list of tuples of samples and masks of shape (C, H, W) and (1, H, W) respectively

        Returns:
            list of batched samples (*, C, H, W) or tuple of lists of batched samples and masks
        """
        if isinstance(samples[0], tuple):
            imgs, masks = zip(*samples)

            img_batches = [
                torch.stack(imgs[idx : idx + self.batch_size], dim=0) for idx in range(0, len(imgs), self.batch_size)
            ]

            mask_batches = [
                torch.stack(masks[idx : idx + self.batch_size], dim=0)
                for idx in range(0, len(masks), self.batch_size)
            ]

            return img_batches, mask_batches

        return [
            torch.stack(
                samples[idx : idx + self.batch_size],
                dim=0,
            )
            for idx in range(0, len(samples), self.batch_size)
        ]

    def _resize_image(self, tensor: torch.Tensor) -> torch.Tensor:
        target_ratio = self.resize.size[0] / self.resize.size[1]
        actual_ratio = tensor.shape[-2] / tensor.shape[-1]

        if not self.resize.preserve_aspect_ratio or target_ratio == actual_ratio:
            return F.resize(
                tensor,
                self.resize.size,
                interpolation=self.resize.interpolation,
                antialias=self.resize.antialias,
            )

        if actual_ratio > target_ratio:
            tmp_size = (self.resize.size[0], max(int(self.resize.size[0] / actual_ratio), 1))
        else:
            tmp_size = (max(int(self.resize.size[1] * actual_ratio), 1), self.resize.size[1])

        tensor = F.resize(tensor, tmp_size, self.resize.interpolation, antialias=True)
        pad_values = (0, self.resize.size[1] - tensor.shape[-1], 0, self.resize.size[0] - tensor.shape[-2])

        if self.resize.symmetric_pad:
            half_pad = (math.ceil(pad_values[1] / 2), math.ceil(pad_values[3] / 2))
            pad_values = (half_pad[0], pad_values[1] - half_pad[0], half_pad[1], pad_values[3] - half_pad[1])

        return pad(tensor, pad_values)

    def _to_float_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.dtype == torch.uint8:
            return tensor.to(dtype=torch.float32).div_(255).clamp_(0, 1)
        return tensor.to(dtype=torch.float32, copy=True)

    def _normalize_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.sub_(self._mean).div_(self._std)

    @staticmethod
    def _get_opencv_interpolation(height: int, width: int, output_height: int, output_width: int) -> int:
        return cv2.INTER_AREA if output_height < height or output_width < width else cv2.INTER_LINEAR

    def _opencv_sample_into(self, x: np.ndarray, out: np.ndarray, preserve_aspect_ratio: bool | None = None) -> None:
        output_height, output_width = self.resize.size
        target_ratio = output_height / output_width
        actual_ratio = x.shape[0] / x.shape[1]
        preserve_aspect_ratio = (
            self.resize.preserve_aspect_ratio if preserve_aspect_ratio is None else preserve_aspect_ratio
        )

        if not preserve_aspect_ratio or target_ratio == actual_ratio:
            tmp_height, tmp_width = output_height, output_width
        elif actual_ratio > target_ratio:
            tmp_height, tmp_width = output_height, max(int(output_height / actual_ratio), 1)
        else:
            tmp_height, tmp_width = max(int(output_width * actual_ratio), 1), output_width

        interpolation = self._get_opencv_interpolation(x.shape[0], x.shape[1], tmp_height, tmp_width)
        resized = cv2.resize(x, (tmp_width, tmp_height), interpolation=interpolation)
        if resized.dtype == np.uint8:
            arr = resized.astype(np.float32)
            arr *= 1 / 255.0
        else:
            arr = resized.astype(np.float32, copy=False)

        arr = arr.transpose(2, 0, 1)
        arr -= self._mean_np
        arr /= self._std_np

        if tmp_height == output_height and tmp_width == output_width:
            out[...] = arr
            return

        out[...] = self._pad_value_np
        if self.resize.symmetric_pad:
            left = math.ceil((output_width - tmp_width) / 2)
            top = math.ceil((output_height - tmp_height) / 2)
        else:
            left, top = 0, 0
        out[:, top : top + tmp_height, left : left + tmp_width] = arr

    def _opencv_batch_transforms(
        self, samples: list[np.ndarray], preserve_aspect_ratio: bool | None = None
    ) -> list[torch.Tensor]:
        chunks = [samples[idx : idx + self.batch_size] for idx in range(0, len(samples), self.batch_size)]
        if not chunks:
            return []
        if len(chunks) >= 2:
            return list(
                multithread_exec(
                    self._opencv_transform_batch,
                    [(chunk, preserve_aspect_ratio) for chunk in chunks],
                )
            )
        return [self._opencv_transform_batch((chunks[0], preserve_aspect_ratio))]

    def _opencv_transform_batch(self, batch: tuple[list[np.ndarray], bool | None]) -> torch.Tensor:
        chunk, preserve_aspect_ratio = batch
        output_height, output_width = self.resize.size
        out = np.empty((len(chunk), 3, output_height, output_width), dtype=np.float32)
        for sample_idx, sample in enumerate(chunk):
            self._opencv_sample_into(sample, out[sample_idx], preserve_aspect_ratio)
        return torch.from_numpy(out)

    def sample_transforms(self, x: np.ndarray) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise AssertionError("expected list of 3D Tensors")
        if x.dtype not in (np.uint8, np.float32, np.float16):
            raise TypeError("unsupported data type for numpy.ndarray")
        tensor = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)
        # Resizing
        if self.resize.return_padding_mask:
            sample = self.resize(Sample(image=tensor))
            tensor, mask = sample.image, sample.mask
        else:
            tensor = self._resize_image(tensor)
        # Data type
        tensor = self._normalize_tensor(self._to_float_tensor(tensor))

        return (tensor, mask) if self.resize.return_padding_mask else tensor

    def __call__(
        self, x: np.ndarray | list[np.ndarray]
    ) -> list[torch.Tensor] | tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Prepare document data for model forwarding

        Args:
            x: list of images (np.array) or a single image (np.array) of shape (H, W, C)

        Returns:
            list of page batches (*, C, H, W) or tuple of lists of page batches and padding masks
        """
        # Input type check
        if isinstance(x, np.ndarray):
            if x.ndim != 4:
                raise AssertionError("expected 4D Tensor")
            if x.dtype not in (np.uint8, np.float32, np.float16):
                raise TypeError("unsupported data type for numpy.ndarray")
            if self.backend == "opencv" and not self.resize.return_padding_mask:
                return self._opencv_batch_transforms(list(x), preserve_aspect_ratio=False)
            tensor = torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2)

            # Resizing
            if tensor.shape[-2] != self.resize.size[0] or tensor.shape[-1] != self.resize.size[1]:
                tensor = F.resize(
                    tensor, self.resize.size, interpolation=self.resize.interpolation, antialias=self.resize.antialias
                )
            # Data type
            tensor = self._normalize_tensor(self._to_float_tensor(tensor))
            img_batches = [tensor]

            if self.resize.return_padding_mask:
                h, w = self.resize.size
                mask = torch.zeros((x.shape[0], h, w), dtype=torch.bool)
                mask_batches = [mask]

        elif isinstance(x, list) and all(isinstance(sample, np.ndarray) for sample in x):
            if self.backend == "opencv" and not self.resize.return_padding_mask:
                if any(sample.ndim != 3 for sample in x):
                    raise AssertionError("expected list of 3D Tensors")
                if any(sample.dtype not in (np.uint8, np.float32, np.float16) for sample in x):
                    raise TypeError("unsupported data type for numpy.ndarray")
                return self._opencv_batch_transforms(x)
            # Sample transform (to tensor, resize)
            samples = list(multithread_exec(self.sample_transforms, x))
            # Batching
            if self.resize.return_padding_mask:
                img_batches, mask_batches = self.batch_inputs(samples)
            else:
                img_batches = self.batch_inputs(samples)
        else:
            raise TypeError(f"invalid input type: {type(x)}")

        # Batch transforms (normalize)
        if self.resize.return_padding_mask:
            return img_batches, mask_batches

        return img_batches
