# from typing import Optional

# import torch
# from torch import nn
# from torch.nn.utils import weight_norm

# from vocos.modules import ConvNeXtBlock, ResBlock1, AdaLayerNorm


# class Backbone(nn.Module):
#     """Base class for the generator's backbone. It preserves the same temporal resolution across all layers."""

#     def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
#         """
#         Args:
#             x (Tensor): Input tensor of shape (B, C, L), where B is the batch size,
#                         C denotes output features, and L is the sequence length.

#         Returns:
#             Tensor: Output of shape (B, L, H), where B is the batch size, L is the sequence length,
#                     and H denotes the model dimension.
#         """
#         raise NotImplementedError("Subclasses must implement the forward method.")


# class VocosBackbone(Backbone):
#     """
#     Vocos backbone module built with ConvNeXt blocks. Supports additional conditioning with Adaptive Layer Normalization

#     Args:
#         input_channels (int): Number of input features channels.
#         dim (int): Hidden dimension of the model.
#         intermediate_dim (int): Intermediate dimension used in ConvNeXtBlock.
#         num_layers (int): Number of ConvNeXtBlock layers.
#         layer_scale_init_value (float, optional): Initial value for layer scaling. Defaults to `1 / num_layers`.
#         adanorm_num_embeddings (int, optional): Number of embeddings for AdaLayerNorm.
#                                                 None means non-conditional model. Defaults to None.
#     """

#     def __init__(
#         self,
#         input_channels: int,
#         dim: int,
#         intermediate_dim: int,
#         num_layers: int,
#         layer_scale_init_value: Optional[float] = None,
#         adanorm_num_embeddings: Optional[int] = None,
#     ):
#         super().__init__()
#         self.input_channels = input_channels
#         self.embed = nn.Conv1d(input_channels, dim, kernel_size=7, padding=3)
#         self.adanorm = adanorm_num_embeddings is not None
#         if adanorm_num_embeddings:
#             self.norm = AdaLayerNorm(adanorm_num_embeddings, dim, eps=1e-6)
#         else:
#             self.norm = nn.LayerNorm(dim, eps=1e-6)
#         layer_scale_init_value = layer_scale_init_value or 1 / num_layers
#         self.convnext = nn.ModuleList(
#             [
#                 ConvNeXtBlock(
#                     dim=dim,
#                     intermediate_dim=intermediate_dim,
#                     layer_scale_init_value=layer_scale_init_value,
#                     adanorm_num_embeddings=adanorm_num_embeddings,
#                 )
#                 for _ in range(num_layers)
#             ]
#         )
#         self.final_layer_norm = nn.LayerNorm(dim, eps=1e-6)
#         self.apply(self._init_weights)

#     def _init_weights(self, m):
#         if isinstance(m, (nn.Conv1d, nn.Linear)):
#             nn.init.trunc_normal_(m.weight, std=0.02)
#             nn.init.constant_(m.bias, 0)

#     def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
#         bandwidth_id = kwargs.get('bandwidth_id', None)
#         x = self.embed(x)
#         if self.adanorm:
#             assert bandwidth_id is not None
#             x = self.norm(x.transpose(1, 2), cond_embedding_id=bandwidth_id)
#         else:
#             x = self.norm(x.transpose(1, 2))
#         x = x.transpose(1, 2)
#         for conv_block in self.convnext:
#             x = conv_block(x, cond_embedding_id=bandwidth_id)
#         x = self.final_layer_norm(x.transpose(1, 2))
#         return x


# class VocosResNetBackbone(Backbone):
#     """
#     Vocos backbone module built with ResBlocks.

#     Args:
#         input_channels (int): Number of input features channels.
#         dim (int): Hidden dimension of the model.
#         num_blocks (int): Number of ResBlock1 blocks.
#         layer_scale_init_value (float, optional): Initial value for layer scaling. Defaults to None.
#     """

#     def __init__(
#         self, input_channels, dim, num_blocks, layer_scale_init_value=None,
#     ):
#         super().__init__()
#         self.input_channels = input_channels
#         self.embed = weight_norm(nn.Conv1d(input_channels, dim, kernel_size=3, padding=1))
#         layer_scale_init_value = layer_scale_init_value or 1 / num_blocks / 3
#         self.resnet = nn.Sequential(
#             *[ResBlock1(dim=dim, layer_scale_init_value=layer_scale_init_value) for _ in range(num_blocks)]
#         )

#     def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
#         x = self.embed(x)
#         x = self.resnet(x)
#         x = x.transpose(1, 2)
#         return x
from typing import Optional

import torch
from torch import nn
from torch.nn.utils import weight_norm
import torch.nn.functional as F

from vocos.modules import ConvNeXtBlock, ResBlock1, AdaLayerNorm


class Backbone(nn.Module):
    """
    Base class for the generator's backbone.
    It preserves the same temporal resolution across all layers.

    Input:
        x: (B, C, T)
    Output:
        (B, T, H)
    """

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        raise NotImplementedError("Subclasses must implement the forward method.")


class VocosBackbone(Backbone):
    """
    Vocos backbone module built with ConvNeXt blocks.
    Supports additional conditioning with Adaptive Layer Normalization.

    Args:
        input_channels (int): Number of input feature channels.
        dim (int): Hidden dimension of the model.
        intermediate_dim (int): Intermediate dimension used in ConvNeXtBlock.
        num_layers (int): Number of ConvNeXtBlock layers.
        layer_scale_init_value (float, optional): Initial value for layer scaling.
                                                  Defaults to `1 / num_layers`.
        adanorm_num_embeddings (int, optional): Number of embeddings for AdaLayerNorm.
                                                None means non-conditional model.
        causal (bool, optional): If True, use causal convs (no future frames).
                                 Defaults to True.
    """

    def __init__(
        self,
        input_channels: int,
        dim: int,
        intermediate_dim: int,
        num_layers: int,
        layer_scale_init_value: Optional[float] = None,
        adanorm_num_embeddings: Optional[int] = None,
        causal: bool = True,
    ):
        super().__init__()
        self.input_channels = input_channels
        self.causal = causal

        # Embedding conv:
        #   non-causal: padding = kernel_size // 2 (same as original Vocos)
        #   causal: padding = 0, manual left padding in forward()
        kernel_size = 7
        padding = 0 if causal else kernel_size // 2
        self.embed = nn.Conv1d(input_channels, dim, kernel_size=kernel_size, padding=padding)

        self.adanorm = adanorm_num_embeddings is not None
        if adanorm_num_embeddings:
            self.norm = AdaLayerNorm(adanorm_num_embeddings, dim, eps=1e-6)
        else:
            self.norm = nn.LayerNorm(dim, eps=1e-6)

        layer_scale_init_value = layer_scale_init_value or 1.0 / num_layers

        # ConvNeXt stack – pass causal flag down
        self.convnext = nn.ModuleList(
            [
                ConvNeXtBlock(
                    dim=dim,
                    intermediate_dim=intermediate_dim,
                    layer_scale_init_value=layer_scale_init_value,
                    adanorm_num_embeddings=adanorm_num_embeddings,
                    causal=causal,
                )
                for _ in range(num_layers)
            ]
        )

        self.final_layer_norm = nn.LayerNorm(dim, eps=1e-6)

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Args:
            x: (B, C_in, T)

        Returns:
            (B, T, dim)
        """
        bandwidth_id = kwargs.get("bandwidth_id", None)

        # ---- CAUSAL PADDING for input embedding ----
        # For kernel_size=7, we need 6 past samples -> pad_left = k - 1
        if self.causal:
            pad_left = 7 - 1
            x = F.pad(x, (pad_left, 0))  # (left, right)
        # --------------------------------------------

        x = self.embed(x)  # (B, dim, T)

        # LayerNorm (and AdaLayerNorm) use (B, T, C) convention
        if self.adanorm:
            assert bandwidth_id is not None, "bandwidth_id must be provided when using AdaLayerNorm."
            x = self.norm(x.transpose(1, 2), cond_embedding_id=bandwidth_id)
        else:
            x = self.norm(x.transpose(1, 2))

        x = x.transpose(1, 2)  # (B, dim, T)

        # ConvNeXt blocks (each is causal if configured so)
        for conv_block in self.convnext:
            x = conv_block(x, cond_embedding_id=bandwidth_id)

        # Final LayerNorm over channel dimension
        x = self.final_layer_norm(x.transpose(1, 2))  # (B, T, dim)
        return x


class VocosResNetBackbone(Backbone):
    """
    Vocos backbone module built with (causal) ResBlocks.

    Args:
        input_channels (int): Number of input feature channels.
        dim (int): Hidden dimension of the model.
        num_blocks (int): Number of ResBlock1 blocks.
        layer_scale_init_value (float, optional): Initial value for layer scaling.
        causal (bool, optional): If True, use causal convs (no future frames)
                                 in the embedding conv. Assumes ResBlock1 is causal.
                                 Defaults to True.
    """

    def __init__(
        self,
        input_channels: int,
        dim: int,
        num_blocks: int,
        layer_scale_init_value: Optional[float] = None,
        causal: bool = True,
    ):
        super().__init__()
        self.input_channels = input_channels
        self.causal = causal

        kernel_size = 3
        padding = 0 if causal else kernel_size // 2

        # Causal embedding conv (manual left pad if causal=True)
        self.embed = weight_norm(
            nn.Conv1d(input_channels, dim, kernel_size=kernel_size, padding=padding)
        )

        layer_scale_init_value = layer_scale_init_value or 1.0 / (num_blocks * 3.0)

        # NOTE: This assumes your ResBlock1 in vocos.modules is already a causal implementation.
        self.resnet = nn.Sequential(
            *[ResBlock1(dim=dim, layer_scale_init_value=layer_scale_init_value) for _ in range(num_blocks)]
        )

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Args:
            x: (B, C_in, T)

        Returns:
            (B, T, dim)
        """
        # Causal padding before embed conv
        if self.causal:
            pad_left = 3 - 1  # for kernel_size=3
            x = F.pad(x, (pad_left, 0))

        x = self.embed(x)      # (B, dim, T)
        x = self.resnet(x)     # (B, dim, T) – ResBlock1 is assumed causal
        x = x.transpose(1, 2)  # (B, T, dim)
        return x
