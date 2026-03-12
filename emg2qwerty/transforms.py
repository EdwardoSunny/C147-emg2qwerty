# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np
import torch
import torchaudio


TTransformIn = TypeVar("TTransformIn")
TTransformOut = TypeVar("TTransformOut")
Transform = Callable[[TTransformIn], TTransformOut]


@dataclass
class ToTensor:
    """Extracts the specified ``fields`` from a numpy structured array
    and stacks them into a ``torch.Tensor``.

    Following TNC convention as a default, the returned tensor is of shape
    (time, field/batch, electrode_channel).

    Args:
        fields (list): List of field names to be extracted from the passed in
            structured numpy ndarray.
        stack_dim (int): The new dimension to insert while stacking
            ``fields``. (default: 1)
    """

    fields: Sequence[str] = ("emg_left", "emg_right")
    stack_dim: int = 1

    def __call__(self, data: np.ndarray) -> torch.Tensor:
        return torch.stack(
            [torch.as_tensor(data[f]) for f in self.fields], dim=self.stack_dim
        )


@dataclass
class Lambda:
    """Applies a custom lambda function as a transform.

    Args:
        lambd (lambda): Lambda to wrap within.
    """

    lambd: Transform[Any, Any]

    def __call__(self, data: Any) -> Any:
        return self.lambd(data)


@dataclass
class ForEach:
    """Applies the provided ``transform`` over each item of a batch
    independently. By default, assumes the input is of shape (T, N, ...).

    Args:
        transform (Callable): The transform to apply to each batch item of
            the input tensor.
        batch_dim (int): The bach dimension, i.e., the dim along which to
            unstack/unbind the input tensor prior to mapping over
            ``transform`` and restacking. (default: 1)
    """

    transform: Transform[torch.Tensor, torch.Tensor]
    batch_dim: int = 1

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [self.transform(t) for t in tensor.unbind(self.batch_dim)],
            dim=self.batch_dim,
        )


@dataclass
class Compose:
    """Compose a chain of transforms.

    Args:
        transforms (list): List of transforms to compose.
    """

    transforms: Sequence[Transform[Any, Any]]

    def __call__(self, data: Any) -> Any:
        for transform in self.transforms:
            data = transform(data)
        return data


@dataclass
class RandomBandRotation:
    """Applies band rotation augmentation by shifting the electrode channels
    by an offset value randomly chosen from ``offsets``. By default, assumes
    the input is of shape (..., C).

    NOTE: If the input is 3D with batch dim (TNC), then this transform
    applies band rotation for all items in the batch with the same offset.
    To apply different rotations each batch item, use the ``ForEach`` wrapper.

    Args:
        offsets (list): List of integers denoting the offsets by which the
            electrodes are allowed to be shift. A random offset from this
            list is chosen for each application of the transform.
        channel_dim (int): The electrode channel dimension. (default: -1)
    """

    offsets: Sequence[int] = (-1, 0, 1)
    channel_dim: int = -1

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        offset = np.random.choice(self.offsets) if len(self.offsets) > 0 else 0
        return tensor.roll(offset, dims=self.channel_dim)


@dataclass
class TemporalAlignmentJitter:
    """Applies a temporal jittering augmentation that randomly jitters the
    alignment of left and right EMG data by up to ``max_offset`` timesteps.
    The input must be of shape (T, ...).

    Args:
        max_offset (int): The maximum amount of alignment jittering in terms
            of number of timesteps.
        stack_dim (int): The dimension along which the left and right data
            are stacked. See ``ToTensor()``. (default: 1)
    """

    max_offset: int
    stack_dim: int = 1

    def __post_init__(self) -> None:
        assert self.max_offset >= 0

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        assert tensor.shape[self.stack_dim] == 2
        left, right = tensor.unbind(self.stack_dim)

        offset = np.random.randint(-self.max_offset, self.max_offset + 1)
        if offset > 0:
            left = left[offset:]
            right = right[:-offset]
        if offset < 0:
            left = left[:offset]
            right = right[-offset:]

        return torch.stack([left, right], dim=self.stack_dim)


@dataclass
class EMGTimeChannelMask:
    """Applies time masking and electrode channel masking to raw EMG.

    Intended for tensors of shape (T, bands, channels), such as output from
    ``ToTensor`` before spectrogram conversion.

    Args:
        n_time_masks: Maximum number of time masks to apply.
        time_mask_param: Maximum width (timesteps) for each time mask.
        n_channel_masks: Maximum number of channel masks to apply.
        channel_mask_param: Maximum width (channels over flattened bands*channels)
            for each channel mask.
        stack_dim: Band dimension. (default: 1)
        channel_dim: Electrode channel dimension. (default: 2)
        mask_value: Value used for masked entries. (default: 0.0)
    """

    n_time_masks: int = 0
    time_mask_param: int = 0
    n_channel_masks: int = 0
    channel_mask_param: int = 0
    stack_dim: int = 1
    channel_dim: int = 2
    mask_value: float = 0.0

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        x = tensor.clone()
        T = x.shape[0]

        # Time masking: mask all channels over random time spans.
        n_t_masks = np.random.randint(self.n_time_masks + 1)
        for _ in range(n_t_masks):
            width = np.random.randint(self.time_mask_param + 1)
            if width <= 0 or width > T:
                continue
            start = np.random.randint(T - width + 1)
            x[start : start + width] = self.mask_value

        # Channel masking across flattened (bands * channels).
        sdim = self.stack_dim % x.ndim
        cdim = self.channel_dim % x.ndim
        assert sdim != cdim
        bands = x.shape[sdim]
        channels = x.shape[cdim]
        total_channels = bands * channels

        n_c_masks = np.random.randint(self.n_channel_masks + 1)
        for _ in range(n_c_masks):
            width = np.random.randint(self.channel_mask_param + 1)
            if width <= 0 or width > total_channels:
                continue
            start = np.random.randint(total_channels - width + 1)
            flat_indices = np.arange(start, start + width)
            for flat_idx in flat_indices:
                band_idx = int(flat_idx // channels)
                channel_idx = int(flat_idx % channels)
                index = [slice(None)] * x.ndim
                index[sdim] = band_idx
                index[cdim] = channel_idx
                x[tuple(index)] = self.mask_value

        return x


@dataclass
class RandomChannelDropoutN:
    """Randomly masks exactly ``n`` EMG channels."""

    n: int
    fill_value: float = 0.0
    channel_dim: int = -1

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        channel_dim = self.channel_dim % tensor.ndim
        num_channels = tensor.shape[channel_dim]
        if self.n <= 0:
            return tensor
        if self.n > num_channels:
            raise ValueError(f"n ({self.n}) > num_channels ({num_channels})")

        drop_indices = np.random.choice(num_channels, self.n, replace=False)
        mask = torch.ones(num_channels, device=tensor.device, dtype=tensor.dtype)
        mask[drop_indices] = 0
        shape = [1] * tensor.ndim
        shape[channel_dim] = num_channels
        mask = mask.view(shape)
        return tensor * mask + self.fill_value * (1 - mask)


@dataclass
class Downsample:
    """Downsamples input along time dimension by fixed stride."""

    stride: int = 2
    time_dim: int = 0

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.stride <= 1:
            return tensor
        tdim = self.time_dim % tensor.ndim
        indices = torch.arange(0, tensor.shape[tdim], self.stride, device=tensor.device)
        return tensor.index_select(tdim, indices)


@dataclass
class AmplitudeScaling:
    """Randomly scales EMG amplitude by a sampled factor."""

    min_scale: float = 0.8
    max_scale: float = 1.2

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        scale = float(np.random.uniform(self.min_scale, self.max_scale))
        return tensor * scale


@dataclass
class TimeWarping:
    """Applies mild global time warping and resamples to original length."""

    warp_strength: float = 0.2

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        T = tensor.shape[0]
        if T <= 2 or self.warp_strength <= 0:
            return tensor

        warp_factor = float(
            np.random.uniform(1 - self.warp_strength, 1 + self.warp_strength)
        )
        orig = np.linspace(0.0, 1.0, T)
        warped = np.clip(orig * warp_factor, 0.0, 1.0)

        flat = tensor.detach().cpu().numpy().reshape(T, -1)
        warped_flat = np.empty_like(flat)
        for i in range(flat.shape[1]):
            warped_flat[:, i] = np.interp(orig, warped, flat[:, i])

        warped_tensor = torch.from_numpy(warped_flat.reshape(tensor.shape))
        return warped_tensor.to(device=tensor.device, dtype=tensor.dtype)


@dataclass
class LogSpectrogramWithPhaseRandomization:
    """Log-spectrogram with randomized phase while keeping original magnitude."""

    n_fft: int = 64
    hop_length: int = 16

    def __post_init__(self) -> None:
        self.spectrogram = torchaudio.transforms.Spectrogram(
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            normalized=True,
            center=False,
            power=None,
        )

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        x = tensor.movedim(0, -1)
        spec = self.spectrogram(x)
        random_phase = torch.rand_like(spec.real) * 2 * np.pi
        spec_random = torch.abs(spec) * torch.exp(1j * random_phase)
        logspec = torch.log10(torch.abs(spec_random) + 1e-6)
        return logspec.movedim(-1, 0)


@dataclass
class SpectrogramAugment:
    """Adds Gaussian frequency noise to a log spectrogram."""

    noise_std: float = 0.1

    def __call__(self, spec: torch.Tensor) -> torch.Tensor:
        noise_shape = [1] * (spec.dim() - 1) + [spec.shape[-1]]
        noise = torch.randn(noise_shape, device=spec.device, dtype=spec.dtype)
        return spec + noise * self.noise_std


@dataclass
class LogSpectrogram:
    """Creates log10-scaled spectrogram from an EMG signal. In the case of
    multi-channeled signal, the channels are treated independently.
    The input must be of shape (T, ...) and the returned spectrogram
    is of shape (T, ..., freq).

    Args:
        n_fft (int): Size of FFT, creates n_fft // 2 + 1 frequency bins.
            (default: 64)
        hop_length (int): Number of samples to stride between consecutive
            STFT windows. (default: 16)
    """

    n_fft: int = 64
    hop_length: int = 16

    def __post_init__(self) -> None:
        self.spectrogram = torchaudio.transforms.Spectrogram(
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            normalized=True,
            # Disable centering of FFT windows to avoid padding inconsistencies
            # between train and test (due to differing window lengths), as well
            # as to be more faithful to real-time/streaming execution.
            center=False,
        )

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        x = tensor.movedim(0, -1)  # (T, ..., C) -> (..., C, T)
        spec = self.spectrogram(x)  # (..., C, freq, T)
        logspec = torch.log10(spec + 1e-6)  # (..., C, freq, T)
        return logspec.movedim(-1, 0)  # (T, ..., C, freq)


@dataclass
class SpecAugment:
    """Applies time and frequency masking as per the paper
    "SpecAugment: A Simple Data Augmentation Method for Automatic Speech
    Recognition, Park et al" (https://arxiv.org/abs/1904.08779).

    Args:
        n_time_masks (int): Maximum number of time masks to apply,
            uniformly sampled from 0. (default: 0)
        time_mask_param (int): Maximum length of each time mask,
            uniformly sampled from 0. (default: 0)
        iid_time_masks (int): Whether to apply different time masks to
            each band/channel (default: True)
        n_freq_masks (int): Maximum number of frequency masks to apply,
            uniformly sampled from 0. (default: 0)
        freq_mask_param (int): Maximum length of each frequency mask,
            uniformly sampled from 0. (default: 0)
        iid_freq_masks (int): Whether to apply different frequency masks to
            each band/channel (default: True)
        mask_value (float): Value to assign to the masked columns (default: 0.)
    """

    n_time_masks: int = 0
    time_mask_param: int = 0
    iid_time_masks: bool = True
    n_freq_masks: int = 0
    freq_mask_param: int = 0
    iid_freq_masks: bool = True
    mask_value: float = 0.0

    def __post_init__(self) -> None:
        self.time_mask = torchaudio.transforms.TimeMasking(
            self.time_mask_param, iid_masks=self.iid_time_masks
        )
        self.freq_mask = torchaudio.transforms.FrequencyMasking(
            self.freq_mask_param, iid_masks=self.iid_freq_masks
        )

    def __call__(self, specgram: torch.Tensor) -> torch.Tensor:
        # (T, ..., C, freq) -> (..., C, freq, T)
        x = specgram.movedim(0, -1)

        # Time masks
        n_t_masks = np.random.randint(self.n_time_masks + 1)
        for _ in range(n_t_masks):
            x = self.time_mask(x, mask_value=self.mask_value)

        # Frequency masks
        n_f_masks = np.random.randint(self.n_freq_masks + 1)
        for _ in range(n_f_masks):
            x = self.freq_mask(x, mask_value=self.mask_value)

        # (..., C, freq, T) -> (T, ..., C, freq)
        return x.movedim(-1, 0)
