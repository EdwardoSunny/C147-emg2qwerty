# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence

import torch
from torch import nn


class SpectrogramNorm(nn.Module):
    """A `torch.nn.Module` that applies 2D batch normalization over spectrogram
    per electrode channel per band. Inputs must be of shape
    (T, N, num_bands, electrode_channels, frequency_bins).

    With left and right bands and 16 electrode channels per band, spectrograms
    corresponding to each of the 2 * 16 = 32 channels are normalized
    independently using `nn.BatchNorm2d` such that stats are computed
    over (N, freq, time) slices.

    Args:
        channels (int): Total number of electrode channels across bands
            such that the normalization statistics are calculated per channel.
            Should be equal to num_bands * electrode_chanels.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels

        self.batch_norm = nn.BatchNorm2d(channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T, N, bands, C, freq = inputs.shape  # (T, N, bands=2, C=16, freq)
        assert self.channels == bands * C

        x = inputs.movedim(0, -1)  # (N, bands=2, C=16, freq, T)
        x = x.reshape(N, bands * C, freq, T)
        x = self.batch_norm(x)
        x = x.reshape(N, bands, C, freq, T)
        return x.movedim(-1, 0)  # (T, N, bands=2, C=16, freq)


class RotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that takes an input tensor of shape
    (T, N, electrode_channels, ...) corresponding to a single band, applies
    an MLP after shifting/rotating the electrodes for each positional offset
    in ``offsets``, and pools over all the outputs.

    Returns a tensor of shape (T, N, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input of
            shape (T, N, C, ...), this should be equal to C * ... (that is,
            the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
    ) -> None:
        super().__init__()

        assert len(mlp_features) > 0
        mlp: list[nn.Module] = []
        for out_features in mlp_features:
            mlp.extend(
                [
                    nn.Linear(in_features, out_features),
                    nn.ReLU(),
                ]
            )
            in_features = out_features
        self.mlp = nn.Sequential(*mlp)

        assert pooling in {"max", "mean"}, f"Unsupported pooling: {pooling}"
        self.pooling = pooling

        self.offsets = offsets if len(offsets) > 0 else (0,)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # (T, N, C, ...)

        # Create a new dim for band rotation augmentation with each entry
        # corresponding to the original tensor with its electrode channels
        # shifted by one of ``offsets``:
        # (T, N, C, ...) -> (T, N, rotation, C, ...)
        x = torch.stack([x.roll(offset, dims=2) for offset in self.offsets], dim=2)

        # Flatten features and pass through MLP:
        # (T, N, rotation, C, ...) -> (T, N, rotation, mlp_features[-1])
        x = self.mlp(x.flatten(start_dim=3))

        # Pool over rotations:
        # (T, N, rotation, mlp_features[-1]) -> (T, N, mlp_features[-1])
        if self.pooling == "max":
            return x.max(dim=2).values
        else:
            return x.mean(dim=2)


class MultiBandRotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that applies a separate instance of
    `RotationInvariantMLP` per band for inputs of shape
    (T, N, num_bands, electrode_channels, ...).

    Returns a tensor of shape (T, N, num_bands, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input
            of shape (T, N, num_bands, C, ...), this should be equal to
            C * ... (that is, the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
        num_bands (int): ``num_bands`` for an input of shape
            (T, N, num_bands, C, ...). (default: 2)
        stack_dim (int): The dimension along which the left and right data
            are stacked. (default: 2)
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
        num_bands: int = 2,
        stack_dim: int = 2,
    ) -> None:
        super().__init__()
        self.num_bands = num_bands
        self.stack_dim = stack_dim

        # One MLP per band
        self.mlps = nn.ModuleList(
            [
                RotationInvariantMLP(
                    in_features=in_features,
                    mlp_features=mlp_features,
                    pooling=pooling,
                    offsets=offsets,
                )
                for _ in range(num_bands)
            ]
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        assert inputs.shape[self.stack_dim] == self.num_bands

        inputs_per_band = inputs.unbind(self.stack_dim)
        outputs_per_band = [
            mlp(_input) for mlp, _input in zip(self.mlps, inputs_per_band)
        ]
        return torch.stack(outputs_per_band, dim=self.stack_dim)


class TDSConv2dBlock(nn.Module):
    """A 2D temporal convolution block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        channels (int): Number of input and output channels. For an input of
            shape (T, N, num_features), the invariant we want is
            channels * width = num_features.
        width (int): Input width. For an input of shape (T, N, num_features),
            the invariant we want is channels * width = num_features.
        kernel_width (int): The kernel size of the temporal convolution.
    """

    def __init__(self, channels: int, width: int, kernel_width: int) -> None:
        super().__init__()
        self.channels = channels
        self.width = width

        self.conv2d = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=(1, kernel_width),
        )
        self.relu = nn.ReLU()
        self.layer_norm = nn.LayerNorm(channels * width)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T_in, N, C = inputs.shape  # TNC

        # TNC -> NCT -> NcwT
        x = inputs.movedim(0, -1).reshape(N, self.channels, self.width, T_in)
        x = self.conv2d(x)
        x = self.relu(x)
        x = x.reshape(N, C, -1).movedim(-1, 0)  # NcwT -> NCT -> TNC

        # Skip connection after downsampling
        T_out = x.shape[0]
        x = x + inputs[-T_out:]

        # Layer norm over C
        return self.layer_norm(x)  # TNC


class TDSFullyConnectedBlock(nn.Module):
    """A fully connected block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
    """

    def __init__(self, num_features: int) -> None:
        super().__init__()

        self.fc_block = nn.Sequential(
            nn.Linear(num_features, num_features),
            nn.ReLU(),
            nn.Linear(num_features, num_features),
        )
        self.layer_norm = nn.LayerNorm(num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # TNC
        x = self.fc_block(x)
        x = x + inputs
        return self.layer_norm(x)  # TNC


class TDSConvEncoder(nn.Module):
    """A time depth-separable convolutional encoder composing a sequence
    of `TDSConv2dBlock` and `TDSFullyConnectedBlock` as per
    "Sequence-to-Sequence Speech Recognition with Time-Depth Separable
    Convolutions, Hannun et al" (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        block_channels (list): A list of integers indicating the number
            of channels per `TDSConv2dBlock`.
        kernel_width (int): The kernel size of the temporal convolutions.
    """

    def __init__(
        self,
        num_features: int,
        block_channels: Sequence[int] = (24, 24, 24, 24),
        kernel_width: int = 32,
    ) -> None:
        super().__init__()

        assert len(block_channels) > 0
        tds_conv_blocks: list[nn.Module] = []
        for channels in block_channels:
            assert num_features % channels == 0, (
                "block_channels must evenly divide num_features"
            )
            tds_conv_blocks.extend(
                [
                    TDSConv2dBlock(channels, num_features // channels, kernel_width),
                    TDSFullyConnectedBlock(num_features),
                ]
            )
        self.tds_conv_blocks = nn.Sequential(*tds_conv_blocks)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.tds_conv_blocks(inputs)  # (T, N, num_features)


class TDSLSTMEncoder(nn.Module):
    """LSTM encoder head on top of TDS features, projected back to input dim."""

    def __init__(
        self,
        num_features: int,
        lstm_hidden_size: int = 128,
        num_lstm_layers: int = 2,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=lstm_hidden_size,
            num_layers=num_lstm_layers,
            batch_first=False,
            bidirectional=bidirectional,
        )
        out_features = lstm_hidden_size * (2 if bidirectional else 1)
        self.fc_block = TDSFullyConnectedBlock(out_features)
        self.out_layer = nn.Linear(out_features, num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        with torch.backends.cudnn.flags(enabled=False):
            x, _ = self.lstm(inputs.contiguous())
        x = self.fc_block(x)
        return self.out_layer(x)


class TDSRNNEncoder(nn.Module):
    """Vanilla RNN encoder head on top of TDS features."""

    def __init__(
        self,
        num_features: int,
        rnn_hidden_size: int = 128,
        num_rnn_layers: int = 2,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        self.rnn = nn.RNN(
            input_size=num_features,
            hidden_size=rnn_hidden_size,
            num_layers=num_rnn_layers,
            batch_first=False,
            bidirectional=bidirectional,
        )
        out_features = rnn_hidden_size * (2 if bidirectional else 1)
        self.fc_block = TDSFullyConnectedBlock(out_features)
        self.out_layer = nn.Linear(out_features, num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        with torch.backends.cudnn.flags(enabled=False):
            x, _ = self.rnn(inputs.contiguous())
        x = self.fc_block(x)
        return self.out_layer(x)


class TDSGRUEncoder(nn.Module):
    """GRU encoder head on top of TDS features."""

    def __init__(
        self,
        num_features: int,
        gru_hidden_size: int = 128,
        num_gru_layers: int = 2,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=num_features,
            hidden_size=gru_hidden_size,
            num_layers=num_gru_layers,
            batch_first=False,
            bidirectional=bidirectional,
        )
        out_features = gru_hidden_size * (2 if bidirectional else 1)
        self.fc_block = TDSFullyConnectedBlock(out_features)
        self.out_layer = nn.Linear(out_features, num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        with torch.backends.cudnn.flags(enabled=False):
            x, _ = self.gru(inputs.contiguous())
        x = self.fc_block(x)
        return self.out_layer(x)


class ConvSubsampler1d(nn.Module):
    """1D convolutional frontend that downsamples temporal resolution.

    Input shape: (T, N, in_features)
    Output shape: (T_out, N, out_features)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        kernel_sizes: Sequence[int] = (5, 5),
        strides: Sequence[int] = (2, 2),
    ) -> None:
        super().__init__()
        assert len(kernel_sizes) == len(strides)
        assert len(kernel_sizes) > 0

        self.kernel_sizes = tuple(kernel_sizes)
        self.strides = tuple(strides)

        conv_layers: list[nn.Module] = []
        norm_layers: list[nn.Module] = []
        c_in = in_features
        for kernel_size, stride in zip(self.kernel_sizes, self.strides):
            conv_layers.append(
                nn.Conv1d(
                    in_channels=c_in,
                    out_channels=out_features,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=kernel_size // 2,
                )
            )
            norm_layers.append(nn.BatchNorm1d(out_features))
            c_in = out_features

        self.conv_layers = nn.ModuleList(conv_layers)
        self.norm_layers = nn.ModuleList(norm_layers)
        self.activation = nn.SiLU()

    @staticmethod
    def _conv1d_out_length(
        lengths: torch.Tensor, kernel_size: int, stride: int
    ) -> torch.Tensor:
        padding = kernel_size // 2
        return ((lengths + 2 * padding - (kernel_size - 1) - 1) // stride) + 1

    def output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        lengths = input_lengths.clone()
        for kernel_size, stride in zip(self.kernel_sizes, self.strides):
            lengths = self._conv1d_out_length(lengths, kernel_size, stride)
        return lengths

    def forward(
        self,
        inputs: torch.Tensor,
        input_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # (T, N, F) -> (N, F, T)
        x = inputs.permute(1, 2, 0)

        for conv, norm in zip(self.conv_layers, self.norm_layers):
            x = conv(x)
            x = norm(x)
            x = self.activation(x)

        # (N, F_out, T_out) -> (T_out, N, F_out)
        x = x.permute(2, 0, 1)
        output_lengths = self.output_lengths(input_lengths)
        return x, output_lengths


class ConformerFeedForward(nn.Module):
    def __init__(
        self,
        d_model: int,
        expansion_factor: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        hidden_dim = d_model * expansion_factor
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


class ConformerConvModule(nn.Module):
    def __init__(
        self,
        d_model: int,
        kernel_size: int = 31,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.pointwise_conv1 = nn.Linear(d_model, 2 * d_model)
        self.glu = nn.GLU(dim=-1)
        self.depthwise_conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.activation = nn.SiLU()
        self.pointwise_conv2 = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # (T, N, D) -> (N, T, D)
        x = inputs.transpose(0, 1)
        x = self.layer_norm(x)
        x = self.pointwise_conv1(x)
        x = self.glu(x)

        # (N, T, D) -> (N, D, T) for depthwise conv
        x = x.transpose(1, 2)
        x = self.depthwise_conv(x)
        x = self.batch_norm(x)
        x = self.activation(x)

        # (N, D, T) -> (N, T, D)
        x = x.transpose(1, 2)
        x = self.pointwise_conv2(x)
        x = self.dropout(x)
        return x.transpose(0, 1)


class ConformerBlock(nn.Module):
    """Conformer block with Macaron FFN + MHSA + depthwise conv + FFN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        feedforward_expansion: int = 4,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.ffn1 = ConformerFeedForward(
            d_model=d_model,
            expansion_factor=feedforward_expansion,
            dropout=dropout,
        )
        self.attn_layer_norm = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=False,
        )
        self.attn_dropout = nn.Dropout(dropout)
        self.conv_module = ConformerConvModule(
            d_model=d_model,
            kernel_size=conv_kernel_size,
            dropout=dropout,
        )
        self.ffn2 = ConformerFeedForward(
            d_model=d_model,
            expansion_factor=feedforward_expansion,
            dropout=dropout,
        )
        self.final_layer_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        inputs: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = inputs
        x = x + 0.5 * self.ffn1(x)

        attn_in = self.attn_layer_norm(x)
        attn_out, _ = self.self_attn(
            attn_in,
            attn_in,
            attn_in,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + self.attn_dropout(attn_out)

        x = x + self.conv_module(x)
        x = x + 0.5 * self.ffn2(x)
        return self.final_layer_norm(x)


class ConformerEncoder(nn.Module):
    def __init__(
        self,
        in_features: int,
        encoder_dim: int,
        num_layers: int,
        num_heads: int,
        feedforward_expansion: int = 4,
        conv_kernel_size: int = 31,
        conv_subsample_kernel_sizes: Sequence[int] = (5, 5),
        conv_subsample_strides: Sequence[int] = (2, 2),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.subsampler = ConvSubsampler1d(
            in_features=in_features,
            out_features=encoder_dim,
            kernel_sizes=conv_subsample_kernel_sizes,
            strides=conv_subsample_strides,
        )
        self.blocks = nn.ModuleList(
            [
                ConformerBlock(
                    d_model=encoder_dim,
                    num_heads=num_heads,
                    feedforward_expansion=feedforward_expansion,
                    conv_kernel_size=conv_kernel_size,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

    @staticmethod
    def _padding_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
        # True values are masked (padding positions)
        arange = torch.arange(max_len, device=lengths.device).unsqueeze(0)
        return arange >= lengths.unsqueeze(1)

    def forward(
        self,
        inputs: torch.Tensor,
        input_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x, lengths = self.subsampler(inputs, input_lengths)
        padding_mask = self._padding_mask(lengths, x.shape[0])

        for block in self.blocks:
            x = block(x, key_padding_mask=padding_mask)

        return x, lengths
