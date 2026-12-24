from __future__ import annotations

from functools import partial
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

from ..config import Config


def trunc_normal_(tensor: torch.Tensor, std: float = 0.02) -> torch.Tensor:
    """torch-native replacement for timm.trunc_normal_."""
    return nn.init.trunc_normal_(tensor, std=std)


class DropPath(nn.Module):
    """Stochastic depth, implemented locally so MAET does not require timm."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x

        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(
            shape,
            dtype=x.dtype,
            device=x.device,
        )
        random_tensor.floor_()

        return x.div(keep_prob) * random_tensor


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer=nn.GELU,
        drop: float = 0.0,
    ):
        super().__init__()

        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()

        if dim % num_heads != 0:
            raise ValueError(
                f"embed_dim={dim} must be divisible by num_heads={num_heads}"
            )

        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=False)

        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.v_bias = nn.Parameter(torch.zeros(dim))
        else:
            self.q_bias = None
            self.v_bias = None

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        relative_position_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, seq_len, dim = x.shape

        qkv_bias = None
        if self.q_bias is not None:
            qkv_bias = torch.cat(
                (
                    self.q_bias,
                    torch.zeros_like(self.v_bias, requires_grad=False),
                    self.v_bias,
                )
            )

        qkv = F.linear(
            input=x,
            weight=self.qkv.weight,
            bias=qkv_bias,
        )
        qkv = qkv.reshape(
            batch_size,
            seq_len,
            3,
            self.num_heads,
            -1,
        ).permute(2, 0, 3, 1, 4)

        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = q.float() @ k.float().transpose(-2, -1)

        if relative_position_bias is not None:
            attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            mask = mask.bool()
            attn = attn.masked_fill(
                ~mask[:, None, None, :],
                float("-inf"),
            )

        attn = attn.softmax(dim=-1).type_as(x)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(
            batch_size,
            seq_len,
            dim,
        )
        x = self.proj(x)
        x = self.proj_drop(x)

        return x


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        with_mixffn: bool = False,
        layer_scale_init_values: Optional[float] = 0.1,
        max_eeg_len: int = 6,
        prompt: bool = False,
        prompt_len: int = 2,
    ):
        super().__init__()

        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

        self.drop_path = (
            DropPath(drop_path)
            if drop_path > 0.0
            else nn.Identity()
        )

        self.norm2_eeg = norm_layer(dim)
        self.norm2_eye = norm_layer(dim)

        mlp_hidden_dim = int(dim * mlp_ratio)

        self.mlp_eeg = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )
        self.mlp_eye = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

        self.mlp_vl = None
        self.norm2_vl = None

        if with_mixffn:
            self.mlp_vl = Mlp(
                in_features=dim,
                hidden_features=mlp_hidden_dim,
                act_layer=act_layer,
                drop=drop,
            )
            self.norm2_vl = norm_layer(dim)

        if layer_scale_init_values is None:
            self.gamma_1 = 1.0
            self.gamma_2 = 1.0
        else:
            self.gamma_1 = nn.Parameter(
                layer_scale_init_values * torch.ones(dim)
            )
            self.gamma_2 = nn.Parameter(
                layer_scale_init_values * torch.ones(dim)
            )

        self.max_eeg_len = max_eeg_len
        self.prompt_len = prompt_len

        self.eeg_prompt = (
            nn.Parameter(torch.zeros(1, prompt_len, dim))
            if prompt
            else None
        )
        self.eye_prompt = (
            nn.Parameter(torch.zeros(1, prompt_len, dim))
            if prompt
            else None
        )

        if self.eeg_prompt is not None:
            trunc_normal_(self.eeg_prompt, std=0.02)

        if self.eye_prompt is not None:
            trunc_normal_(self.eye_prompt, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        modality_type: Optional[str] = None,
    ) -> torch.Tensor:
        if modality_type == "eeg" and self.eeg_prompt is not None:
            prompt = self.eeg_prompt.expand(x.size(0), -1, -1)
            x = torch.cat((x, prompt), dim=1)

        elif modality_type == "eye" and self.eye_prompt is not None:
            prompt = self.eye_prompt.expand(x.size(0), -1, -1)
            x = torch.cat((x, prompt), dim=1)

        x = x + self.drop_path(
            self.gamma_1 * self.attn(self.norm1(x))
        )

        if modality_type == "eye":
            x = x + self.drop_path(
                self.gamma_2 * self.mlp_eye(self.norm2_eye(x))
            )

        elif modality_type == "eeg":
            x = x + self.drop_path(
                self.gamma_2 * self.mlp_eeg(self.norm2_eeg(x))
            )

        else:
            if self.mlp_vl is None:
                eeg_x = x[:, : self.max_eeg_len]
                eye_x = x[:, self.max_eeg_len :]

                eeg_x = eeg_x + self.drop_path(
                    self.gamma_2
                    * self.mlp_eeg(self.norm2_eeg(eeg_x))
                )
                eye_x = eye_x + self.drop_path(
                    self.gamma_2
                    * self.mlp_eye(self.norm2_eye(eye_x))
                )

                x = torch.cat((eeg_x, eye_x), dim=1)

            else:
                x = x + self.drop_path(
                    self.gamma_2
                    * self.mlp_vl(self.norm2_vl(x))
                )

        if modality_type == "eeg" and self.eeg_prompt is not None:
            x = x[:, :-self.prompt_len, :]

        elif modality_type == "eye" and self.eye_prompt is not None:
            x = x[:, :-self.prompt_len, :]

        return x


class MultiViewEmbedding(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        heads: int,
    ):
        super().__init__()

        self.output_dim = output_dim
        self.heads = heads

        self.transform1 = nn.Linear(input_dim, output_dim)
        self.transform2 = nn.Linear(
            input_dim,
            output_dim * heads,
        )

        self.sigmoid = nn.Sigmoid()
        self.bn = nn.BatchNorm1d(output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError(
                f"MultiViewEmbedding expects [B, D], got {tuple(x.shape)}"
            )

        batch_size = x.size(0)

        x1 = self.transform1(x).unsqueeze(1).repeat(
            1,
            self.heads,
            1,
        )

        x2 = self.sigmoid(
            self.transform2(x)
        ).reshape(
            batch_size,
            self.heads,
            self.output_dim,
        )

        x = x1 * x2
        x = self.bn(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)

        return x


class Fusion(nn.Module):
    def __init__(self, dim: int):
        super().__init__()

        self.weight = nn.Parameter(torch.randn(dim, 1))
        self.softmax = nn.Softmax(dim=1)

    def forward(
        self,
        eeg: torch.Tensor,
        eye: torch.Tensor,
    ) -> torch.Tensor:
        eeg_score = eeg @ self.weight
        eye_score = eye @ self.weight

        scores = torch.cat(
            [eeg_score, eye_score],
            dim=-1,
        )
        alpha = self.softmax(scores)

        eeg = eeg * alpha[:, 0].unsqueeze(1)
        eye = eye * alpha[:, 1].unsqueeze(1)

        return eeg + eye


class ReverseLayerF(Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        alpha: float,
    ) -> torch.Tensor:
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


class MAET(nn.Module):
    """
    Multimodal Adaptive Emotion Transformer adapted to the project contract.

    Input:
        batch["eeg"]: [B, 62, 5]
        batch["eye"]: [B, 33]

    Output:
        {
            "logits": [B, 7],
            "embedding": [B, embed_dim],
            # optional:
            "domain_logits": [B, num_domains]
        }

    EEG is flattened INSIDE this architecture:
        [B, 62, 5] -> [B, 310]

    MultiViewEmbedding then converts:
        EEG [B, 310] -> [B, eeg_seq_len, embed_dim]
        Eye [B, 33]  -> [B, eye_seq_len, embed_dim]
    """

    def __init__(
        self,
        cfg: Config,
    ):
        super().__init__()

        self.cfg = cfg

        self.use_eeg = bool(
            getattr(cfg, "USE_EEG", True)
        )
        self.use_eye = bool(
            getattr(cfg, "USE_EYE", True)
        )

        if not self.use_eeg and not self.use_eye:
            raise ValueError(
                "MAET requires at least one modality: "
                "USE_EEG or USE_EYE."
            )

        self.eeg_channels = int(
            getattr(cfg, "EEG_CHANNELS", 62)
        )
        self.eeg_bands = int(
            getattr(cfg, "EEG_BANDS", 5)
        )
        self.eeg_dim = (
            self.eeg_channels * self.eeg_bands
        )
        self.eye_dim = int(
            getattr(cfg, "EYE_DIM", 33)
        )
        self.num_classes = int(
            getattr(cfg, "NUM_CLASSES", 7)
        )

        # Original MAET defaults.
        self.embed_dim = int(
            getattr(cfg, "MAET_EMBED_DIM", 32)
        )
        self.depth = int(
            getattr(cfg, "MAET_DEPTH", 3)
        )
        self.eeg_seq_len = int(
            getattr(cfg, "MAET_EEG_SEQ_LEN", 5)
        )
        self.eye_seq_len = int(
            getattr(cfg, "MAET_EYE_SEQ_LEN", 5)
        )
        self.num_heads = int(
            getattr(cfg, "MAET_NUM_HEADS", 4)
        )
        self.mlp_ratio = float(
            getattr(cfg, "MAET_MLP_RATIO", 4.0)
        )
        self.qkv_bias = bool(
            getattr(cfg, "MAET_QKV_BIAS", True)
        )
        self.drop_rate = float(
            getattr(cfg, "MAET_DROP_RATE", 0.0)
        )
        self.attn_drop_rate = float(
            getattr(cfg, "MAET_ATTN_DROP_RATE", 0.0)
        )
        self.drop_path_rate = float(
            getattr(cfg, "MAET_DROP_PATH_RATE", 0.0)
        )
        self.layer_scale_init_values = getattr(
            cfg,
            "MAET_LAYER_SCALE_INIT_VALUES",
            0.1,
        )
        self.mixffn_start_layer_index = int(
            getattr(
                cfg,
                "MAET_MIXFFN_START_LAYER_INDEX",
                2,
            )
        )
        self.use_pos_embed = bool(
            getattr(cfg, "MAET_USE_POS_EMBED", True)
        )
        self.prompt = bool(
            getattr(cfg, "MAET_PROMPT", False)
        )
        self.prompt_len = int(
            getattr(cfg, "MAET_PROMPT_LEN", 2)
        )

        self.domain_generalization = bool(
            getattr(
                cfg,
                "MAET_DOMAIN_GENERALIZATION",
                False,
            )
        )
        self.num_domains = int(
            getattr(cfg, "MAET_NUM_DOMAINS", 19)
        )
        self.domain_alpha = float(
            getattr(cfg, "MAET_DOMAIN_ALPHA", 0.0)
        )

        norm_layer = partial(
            nn.LayerNorm,
            eps=1e-6,
        )

        self.eeg_transform = MultiViewEmbedding(
            self.eeg_dim,
            self.embed_dim,
            self.eeg_seq_len,
        )
        self.eye_transform = MultiViewEmbedding(
            self.eye_dim,
            self.embed_dim,
            self.eye_seq_len,
        )

        self.eeg_cls_token = nn.Parameter(
            torch.zeros(1, 1, self.embed_dim)
        )
        self.eye_cls_token = nn.Parameter(
            torch.zeros(1, 1, self.embed_dim)
        )

        if self.use_pos_embed:
            self.eeg_pos_embed = nn.Parameter(
                torch.zeros(
                    1,
                    self.eeg_seq_len + 1,
                    self.embed_dim,
                )
            )
            self.eye_pos_embed = nn.Parameter(
                torch.zeros(
                    1,
                    self.eye_seq_len + 1,
                    self.embed_dim,
                )
            )
        else:
            self.eeg_pos_embed = None
            self.eye_pos_embed = None

        self.eeg_type_embed = nn.Parameter(
            torch.zeros(1, 1, self.embed_dim)
        )
        self.eye_type_embed = nn.Parameter(
            torch.zeros(1, 1, self.embed_dim)
        )

        self.pos_drop = nn.Dropout(
            p=self.drop_rate
        )

        dpr = torch.linspace(
            0,
            self.drop_path_rate,
            self.depth,
        ).tolist()

        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=self.embed_dim,
                    num_heads=self.num_heads,
                    mlp_ratio=self.mlp_ratio,
                    qkv_bias=self.qkv_bias,
                    drop=self.drop_rate,
                    attn_drop=self.attn_drop_rate,
                    drop_path=dpr[i],
                    norm_layer=norm_layer,
                    with_mixffn=(
                        i
                        >= self.mixffn_start_layer_index
                    ),
                    layer_scale_init_values=(
                        self.layer_scale_init_values
                    ),
                    max_eeg_len=(
                        self.eeg_seq_len + 1
                    ),
                    prompt=self.prompt,
                    prompt_len=self.prompt_len,
                )
                for i in range(self.depth)
            ]
        )

        self.norm = norm_layer(self.embed_dim)

        self.fusion = Fusion(self.embed_dim)

        self.head = nn.Linear(
            self.embed_dim,
            self.num_classes,
        )
        self.head_eeg = nn.Linear(
            self.embed_dim,
            self.num_classes,
        )
        self.head_eye = nn.Linear(
            self.embed_dim,
            self.num_classes,
        )

        self.domain_classifier = None
        if self.domain_generalization:
            self.domain_classifier = nn.Sequential(
                nn.Linear(
                    self.embed_dim,
                    self.embed_dim,
                ),
                nn.GELU(),
                nn.Linear(
                    self.embed_dim,
                    self.num_domains,
                ),
            )

        self._init_parameters()

    def _init_parameters(self) -> None:
        if self.eeg_pos_embed is not None:
            trunc_normal_(
                self.eeg_pos_embed,
                std=0.02,
            )

        if self.eye_pos_embed is not None:
            trunc_normal_(
                self.eye_pos_embed,
                std=0.02,
            )

        trunc_normal_(
            self.eeg_cls_token,
            std=0.02,
        )
        trunc_normal_(
            self.eye_cls_token,
            std=0.02,
        )
        trunc_normal_(
            self.eeg_type_embed,
            std=0.02,
        )
        trunc_normal_(
            self.eye_type_embed,
            std=0.02,
        )

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            trunc_normal_(
                module.weight,
                std=0.02,
            )
            if module.bias is not None:
                nn.init.constant_(
                    module.bias,
                    0,
                )

        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(
                module.bias,
                0,
            )
            nn.init.constant_(
                module.weight,
                1.0,
            )

    def _prepare_inputs(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        eeg = None
        eye = None

        if self.use_eeg:
            eeg = batch["eeg"]

            expected = (
                self.eeg_channels,
                self.eeg_bands,
            )

            if (
                eeg.ndim != 3
                or tuple(eeg.shape[1:]) != expected
            ):
                raise ValueError(
                    "MAET expects EEG "
                    f"[B, {self.eeg_channels}, "
                    f"{self.eeg_bands}], "
                    f"got {tuple(eeg.shape)}"
                )

            eeg = eeg.flatten(start_dim=1)

        if self.use_eye:
            eye = batch["eye"]

            if (
                eye.ndim != 2
                or eye.shape[1] != self.eye_dim
            ):
                raise ValueError(
                    "MAET expects Eye "
                    f"[B, {self.eye_dim}], "
                    f"got {tuple(eye.shape)}"
                )

        return eeg, eye

    def forward_features(
        self,
        eeg: Optional[torch.Tensor],
        eye: Optional[torch.Tensor],
    ) -> Tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        str,
    ]:
        eeg_tokens = None
        eye_tokens = None

        if eeg is not None:
            eeg_tokens = self.eeg_transform(eeg)
            eeg_cls = self.eeg_cls_token.expand(
                eeg_tokens.size(0),
                -1,
                -1,
            )

        if eye is not None:
            eye_tokens = self.eye_transform(eye)
            eye_cls = self.eye_cls_token.expand(
                eye_tokens.size(0),
                -1,
                -1,
            )

        if eye is None:
            x = torch.cat(
                (eeg_cls, eeg_tokens),
                dim=1,
            )
            modality_type = "eeg"

            x = x + self.eeg_type_embed.expand(
                x.size(0),
                x.size(1),
                -1,
            )

            if self.eeg_pos_embed is not None:
                x = x + self.eeg_pos_embed

        elif eeg is None:
            x = torch.cat(
                (eye_cls, eye_tokens),
                dim=1,
            )
            modality_type = "eye"

            x = x + self.eye_type_embed.expand(
                x.size(0),
                x.size(1),
                -1,
            )

            if self.eye_pos_embed is not None:
                x = x + self.eye_pos_embed

        else:
            x = torch.cat(
                (
                    eeg_cls,
                    eeg_tokens,
                    eye_cls,
                    eye_tokens,
                ),
                dim=1,
            )
            modality_type = "multimodal"

            type_embed = torch.cat(
                [
                    self.eeg_type_embed.expand(
                        x.size(0),
                        self.eeg_seq_len + 1,
                        -1,
                    ),
                    self.eye_type_embed.expand(
                        x.size(0),
                        self.eye_seq_len + 1,
                        -1,
                    ),
                ],
                dim=1,
            )
            x = x + type_embed

            if (
                self.eeg_pos_embed is not None
                and self.eye_pos_embed is not None
            ):
                pos_embed = torch.cat(
                    [
                        self.eeg_pos_embed.expand(
                            x.size(0),
                            -1,
                            -1,
                        ),
                        self.eye_pos_embed.expand(
                            x.size(0),
                            -1,
                            -1,
                        ),
                    ],
                    dim=1,
                )
                x = x + pos_embed

        x = self.pos_drop(x)

        block_modality = (
            modality_type
            if modality_type != "multimodal"
            else None
        )

        for block in self.blocks:
            x = block(
                x,
                modality_type=block_modality,
            )

        x = self.norm(x)

        domain_logits = None

        if self.domain_classifier is not None:
            reverse_x = ReverseLayerF.apply(
                x[:, 0],
                self.domain_alpha,
            )
            domain_logits = self.domain_classifier(
                reverse_x
            )

        if modality_type == "eeg":
            embedding = x[:, 1:].mean(dim=1)

        elif modality_type == "eye":
            embedding = x[:, 1:].mean(dim=1)

        else:
            eeg_cls_out = x[:, 0]
            eye_cls_index = self.eeg_seq_len + 1
            eye_cls_out = x[:, eye_cls_index]

            embedding = self.fusion(
                eeg_cls_out,
                eye_cls_out,
            )

        modality_embeddings = None
        if modality_type == "multimodal":
            modality_embeddings = {"eeg": eeg_cls_out, "eye": eye_cls_out}

        return embedding, domain_logits, modality_type, modality_embeddings

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        eeg, eye = self._prepare_inputs(batch)

        (
            embedding,
            domain_logits,
            modality_type,
            modality_embeddings,
        ) = self.forward_features(
            eeg=eeg,
            eye=eye,
        )

        if modality_type == "eeg":
            logits = self.head_eeg(embedding)

        elif modality_type == "eye":
            logits = self.head_eye(embedding)

        else:
            logits = self.head(embedding)

        output = {
            "logits": logits,
            "embedding": embedding,
        }

        if domain_logits is not None:
            output["domain_logits"] = domain_logits

        if modality_embeddings is not None:
            output["eeg_logits"] = self.head_eeg(modality_embeddings["eeg"])
            output["eye_logits"] = self.head_eye(modality_embeddings["eye"])

        return output


def build_model(cfg: Config) -> nn.Module:
    """Entrypoint used by the dynamic model loader."""
    return MAET(cfg)
