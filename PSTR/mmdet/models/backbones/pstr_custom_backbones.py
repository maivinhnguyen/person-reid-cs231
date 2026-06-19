import importlib.util
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import BaseModule

from ..builder import BACKBONES


def _load_module_from_file(module_path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, str(module_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module spec from: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _resolve_checkpoint_path(checkpoint_path: str, *roots: Path) -> str:
    ckpt = Path(checkpoint_path).expanduser()
    candidates = []
    if ckpt.is_absolute():
        candidates.append(ckpt)
    else:
        candidates.append(Path.cwd() / ckpt)
        for root in roots:
            candidates.append(root / ckpt)
            candidates.append(root / "checkpoints" / ckpt.name)

    unique = []
    seen = set()
    for path in candidates:
        resolved = path.resolve()
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        unique.append(resolved)

    for path in unique:
        if path.exists():
            return str(path)

    searched = "\n".join(f"- {p}" for p in unique)
    raise FileNotFoundError(
        f"Cannot find checkpoint from `{checkpoint_path}`. Searched:\n{searched}"
    )


@BACKBONES.register_module()
class SOLIDERSwinTinyBackbone(BaseModule):
    """SOLIDER Swin-Tiny backbone wrapper for PSTR.

    Returns only tuple feature maps so PSTR neck can consume them directly.
    """

    def __init__(
        self,
        checkpoint_path,
        solider_root=None,
        out_indices=(1, 2, 3),
        semantic_weight=0.5,
        init_cfg=None,
    ):
        super().__init__(init_cfg)

        pstr_root = Path(__file__).resolve().parents[3]
        cs231_root = Path(__file__).resolve().parents[4]
        if solider_root is None:
            solider_root = cs231_root / "SOLIDER"
        else:
            solider_root = Path(solider_root)

        self.pstr_root = pstr_root
        self.solider_root = solider_root
        self.out_indices = tuple(out_indices)
        self.semantic_weight = float(semantic_weight)
        if not self.out_indices:
            raise ValueError("`out_indices` cannot be empty")
        if min(self.out_indices) < 0 or max(self.out_indices) > 3:
            raise ValueError(f"`out_indices` must be within [0, 3], got {self.out_indices}")
        if not (0.0 <= self.semantic_weight <= 1.0):
            raise ValueError(
                f"`semantic_weight` must be in [0, 1], got {self.semantic_weight}"
            )

        self.checkpoint_path = _resolve_checkpoint_path(
            checkpoint_path, self.pstr_root, self.solider_root
        )

        module_path = self.solider_root / "swin_transformer.py"
        solider_module = _load_module_from_file(module_path, "solider_swin_transformer_tiny")
        if not hasattr(solider_module, "swin_tiny_patch4_window7_224"):
            raise AttributeError("SOLIDER module missing `swin_tiny_patch4_window7_224`")

        self.body = solider_module.swin_tiny_patch4_window7_224(
            out_indices=self.out_indices,
            semantic_weight=self.semantic_weight,
        )
        # Swin-Tiny stage channels are [96, 192, 384, 768].
        self.num_channels = [96 * (2**i) for i in self.out_indices]
        self._weights_initialized = False

    @staticmethod
    def _torch_load_cpu(checkpoint_path: str):
        # Keep compatibility with torch<2.0 (no weights_only arg).
        try:
            return torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        except TypeError:
            return torch.load(checkpoint_path, map_location="cpu")

    def _build_fallback_state_dict(self) -> OrderedDict:
        ckpt = self._torch_load_cpu(self.checkpoint_path)
        if isinstance(ckpt, dict) and "teacher" in ckpt:
            ckpt = ckpt["teacher"]

        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            raw_state_dict = ckpt["state_dict"]
        elif isinstance(ckpt, dict) and "model" in ckpt:
            raw_state_dict = ckpt["model"]
        else:
            raw_state_dict = ckpt

        if not isinstance(raw_state_dict, (dict, OrderedDict)):
            raise TypeError(
                f"Unsupported checkpoint format for `{self.checkpoint_path}`: "
                f"{type(raw_state_dict)}"
            )

        state_dict = OrderedDict()
        for k, v in raw_state_dict.items():
            new_k = k
            if new_k.startswith("backbone."):
                new_k = new_k[9:]
            elif new_k.startswith("base."):
                new_k = new_k[5:]
            if new_k.startswith("module."):
                new_k = new_k[7:]
            state_dict[new_k] = v
        return state_dict

    def _interpolate_relative_position_bias(self, state_dict: OrderedDict):
        model_state = self.body.state_dict()
        table_keys = [
            k for k in state_dict.keys() if "relative_position_bias_table" in k and k in model_state
        ]
        for key in table_keys:
            table_pretrained = state_dict[key]
            table_current = model_state[key]
            if table_pretrained.ndim != 2 or table_current.ndim != 2:
                continue
            l1, n_h1 = table_pretrained.size()
            l2, n_h2 = table_current.size()
            if n_h1 != n_h2 or l1 == l2:
                continue
            s1 = int(l1**0.5)
            s2 = int(l2**0.5)
            if s1 * s1 != l1 or s2 * s2 != l2:
                continue
            table_pretrained_resized = F.interpolate(
                table_pretrained.permute(1, 0).reshape(1, n_h1, s1, s1),
                size=(s2, s2),
                mode="bicubic",
            )
            state_dict[key] = table_pretrained_resized.view(n_h2, l2).permute(1, 0).contiguous()

    def _load_with_fallback(self):
        state_dict = self._build_fallback_state_dict()
        model_state = self.body.state_dict()

        # Keep behavior similar to SOLIDER init for absolute position embedding.
        if state_dict.get("absolute_pos_embed") is not None and "absolute_pos_embed" in model_state:
            absolute_pos_embed = state_dict["absolute_pos_embed"]
            n1, l, c1 = absolute_pos_embed.size()
            n2, c2, h, w = model_state["absolute_pos_embed"].size()
            if n1 == n2 and c1 == c2 and l == h * w:
                state_dict["absolute_pos_embed"] = absolute_pos_embed.view(
                    n2, h, w, c2
                ).permute(0, 3, 1, 2).contiguous()

        self._interpolate_relative_position_bias(state_dict)

        compatible = OrderedDict()
        skipped_mismatch = []
        for k, v in state_dict.items():
            if k not in model_state:
                continue
            if model_state[k].shape != v.shape:
                skipped_mismatch.append((k, tuple(v.shape), tuple(model_state[k].shape)))
                continue
            compatible[k] = v

        if not compatible:
            raise RuntimeError(
                f"No compatible keys found when loading `{self.checkpoint_path}`."
            )

        incompatible = self.body.load_state_dict(compatible, strict=False)
        print(
            "[INFO] SOLIDER fallback loader: "
            f"loaded={len(compatible)}, "
            f"missing={len(incompatible.missing_keys)}, "
            f"unexpected={len(incompatible.unexpected_keys)}, "
            f"shape_mismatch={len(skipped_mismatch)}"
        )
        if skipped_mismatch:
            preview = ", ".join(
                f"{name}:{src}->{dst}" for name, src, dst in skipped_mismatch[:5]
            )
            print(f"[INFO] SOLIDER fallback skipped mismatched shapes (first 5): {preview}")

    def init_weights(self):
        if self._weights_initialized:
            return
        try:
            self.body.init_weights(self.checkpoint_path)
        except Exception as exc:
            print(
                "[WARN] SOLIDER default init_weights failed with checkpoint "
                f"`{self.checkpoint_path}`: {exc}\n"
                "[WARN] Trying fallback checkpoint loader for remapped keys..."
            )
            self._load_with_fallback()
        self._weights_initialized = True

    def _build_semantic_weight(self, images: torch.Tensor) -> torch.Tensor:
        batch_size = images.shape[0]
        w = images.new_full((batch_size, 1), self.semantic_weight)
        return torch.cat([w, 1 - w], dim=1)

    def forward(self, x):
        semantic_weight = self._build_semantic_weight(x)
        _, outs = self.body(x, semantic_weight=semantic_weight)
        outs = tuple(outs)
        if len(outs) != len(self.num_channels):
            raise RuntimeError(
                f"Expected {len(self.num_channels)} output levels, got {len(outs)}"
            )
        for i, (feat, expected_c) in enumerate(zip(outs, self.num_channels)):
            if feat.shape[1] != expected_c:
                raise RuntimeError(
                    f"Level {i} channel mismatch: expected {expected_c}, got {feat.shape[1]}"
                )
        return outs


def _drop_path(x, drop_prob=0.0, training=False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        return _drop_path(x, self.drop_prob, self.training)


class ConvNeXtLayerNorm(nn.Module):
    """LayerNorm supporting channels_last and channels_first."""

    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        if data_format not in ("channels_last", "channels_first"):
            raise ValueError(f"Unsupported data_format: {data_format}")
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim, drop_path=0.0, layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = ConvNeXtLayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        if layer_scale_init_value > 0:
            self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim))
        else:
            self.gamma = None
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x):
        residual = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)
        x = residual + self.drop_path(x)
        return x


class ConvNeXtFeatureExtractor(nn.Module):
    def __init__(
        self,
        depths=(3, 3, 27, 3),
        dims=(96, 192, 384, 768),
        out_indices=(1, 2, 3),
        drop_path_rate=0.0,
        layer_scale_init_value=1e-6,
    ):
        super().__init__()
        self.dims = tuple(dims)
        self.out_indices = tuple(out_indices)
        if not self.out_indices:
            raise ValueError("`out_indices` cannot be empty")
        if min(self.out_indices) < 0 or max(self.out_indices) > 3:
            raise ValueError(f"`out_indices` must be within [0, 3], got {self.out_indices}")

        self.downsample_layers = nn.ModuleList()
        stem = nn.Sequential(
            nn.Conv2d(3, dims[0], kernel_size=4, stride=4),
            ConvNeXtLayerNorm(dims[0], eps=1e-6, data_format="channels_first"),
        )
        self.downsample_layers.append(stem)
        for i in range(3):
            downsample_layer = nn.Sequential(
                ConvNeXtLayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList()
        dp_rates = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        cursor = 0
        for i in range(4):
            blocks = []
            for j in range(depths[i]):
                blocks.append(
                    ConvNeXtBlock(
                        dim=dims[i],
                        drop_path=dp_rates[cursor + j],
                        layer_scale_init_value=layer_scale_init_value,
                    )
                )
            self.stages.append(nn.Sequential(*blocks))
            cursor += depths[i]

        # keep final norm to maximize checkpoint loading coverage
        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        outs = []
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
            if i in self.out_indices:
                outs.append(x)
        return tuple(outs)


def _load_convnext_state_dict(checkpoint_path: str):
    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        ckpt = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(ckpt, dict):
        if "model" in ckpt:
            state_dict = ckpt["model"]
        elif "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            state_dict = ckpt
    else:
        state_dict = ckpt

    cleaned = OrderedDict()
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[7:]
        if key.startswith("head."):
            continue
        cleaned[key] = value
    return cleaned


@BACKBONES.register_module()
class ConvNeXtSmallBackbone(BaseModule):
    """ConvNeXt-Small wrapper that outputs multi-scale features for PSTR."""

    def __init__(
        self,
        checkpoint_path,
        convnext_root=None,
        out_indices=(1, 2, 3),
        drop_path_rate=0.0,
        layer_scale_init_value=1e-6,
        init_cfg=None,
    ):
        super().__init__(init_cfg)
        pstr_root = Path(__file__).resolve().parents[3]
        cs231_root = Path(__file__).resolve().parents[4]
        if convnext_root is None:
            convnext_root = cs231_root / "ConvNeXt"
        else:
            convnext_root = Path(convnext_root)

        self.pstr_root = pstr_root
        self.convnext_root = convnext_root
        self.out_indices = tuple(out_indices)
        self.checkpoint_path = _resolve_checkpoint_path(
            checkpoint_path, self.pstr_root, self.convnext_root
        )
        self.body = ConvNeXtFeatureExtractor(
            depths=(3, 3, 27, 3),
            dims=(96, 192, 384, 768),
            out_indices=self.out_indices,
            drop_path_rate=float(drop_path_rate),
            layer_scale_init_value=float(layer_scale_init_value),
        )
        self.num_channels = [self.body.dims[i] for i in self.out_indices]
        self._weights_initialized = False

    def init_weights(self):
        if self._weights_initialized:
            return

        cleaned = _load_convnext_state_dict(self.checkpoint_path)
        self.body.load_state_dict(cleaned, strict=False)
        self._weights_initialized = True

    def forward(self, x):
        outs = self.body(x)
        if len(outs) != len(self.num_channels):
            raise RuntimeError(
                f"Expected {len(self.num_channels)} output levels, got {len(outs)}"
            )
        for i, (feat, expected_c) in enumerate(zip(outs, self.num_channels)):
            if feat.shape[1] != expected_c:
                raise RuntimeError(
                    f"Level {i} channel mismatch: expected {expected_c}, got {feat.shape[1]}"
                )
        return outs


@BACKBONES.register_module()
class ConvNeXtTinyBackbone(BaseModule):
    """ConvNeXt-Tiny wrapper that outputs multi-scale features for PSTR."""

    def __init__(
        self,
        checkpoint_path,
        convnext_root=None,
        out_indices=(1, 2, 3),
        drop_path_rate=0.0,
        layer_scale_init_value=1e-6,
        init_cfg=None,
    ):
        super().__init__(init_cfg)
        pstr_root = Path(__file__).resolve().parents[3]
        cs231_root = Path(__file__).resolve().parents[4]
        if convnext_root is None:
            convnext_root = cs231_root / "ConvNeXt"
        else:
            convnext_root = Path(convnext_root)

        self.pstr_root = pstr_root
        self.convnext_root = convnext_root
        self.out_indices = tuple(out_indices)
        self.checkpoint_path = _resolve_checkpoint_path(
            checkpoint_path, self.pstr_root, self.convnext_root
        )
        self.body = ConvNeXtFeatureExtractor(
            depths=(3, 3, 9, 3),
            dims=(96, 192, 384, 768),
            out_indices=self.out_indices,
            drop_path_rate=float(drop_path_rate),
            layer_scale_init_value=float(layer_scale_init_value),
        )
        self.num_channels = [self.body.dims[i] for i in self.out_indices]
        self._weights_initialized = False

    def init_weights(self):
        if self._weights_initialized:
            return

        cleaned = _load_convnext_state_dict(self.checkpoint_path)
        self.body.load_state_dict(cleaned, strict=False)
        self._weights_initialized = True

    def forward(self, x):
        outs = self.body(x)
        if len(outs) != len(self.num_channels):
            raise RuntimeError(
                f"Expected {len(self.num_channels)} output levels, got {len(outs)}"
            )
        for i, (feat, expected_c) in enumerate(zip(outs, self.num_channels)):
            if feat.shape[1] != expected_c:
                raise RuntimeError(
                    f"Level {i} channel mismatch: expected {expected_c}, got {feat.shape[1]}"
                )
        return outs
