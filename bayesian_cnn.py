from __future__ import annotations
import math
from typing import Dict, List, Tuple, Any, Type
import numpy as np
import scipy.stats as stats

import torch
import torch.nn as nn
import torch.nn.functional as F
from bayes_layers import BayesConv2d, BayesLinear


class SEBlock(nn.Module):
    """Squeeze-and-Excitation 注意力模块（通道注意力）。"""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        reduced = max(1, channels // reduction)
        self.fc1 = nn.Conv2d(channels, reduced, kernel_size=1, bias=True)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(reduced, channels, kernel_size=1, bias=True)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = F.adaptive_avg_pool2d(x, (1, 1))
        z = self.fc1(s)
        z = self.act(z)
        z = self.fc2(z)
        w = self.gate(z)
        return x * w


class SelfAttentionBlock(nn.Module):
    """Self-attention block for spatial attention."""
    def __init__(self, in_channels: int):
        super().__init__()
        self.query = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.key = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.value = nn.Conv2d(in_channels, in_channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, C, height, width = x.size()
        proj_query = self.query(x).view(batch_size, -1, width * height).permute(0, 2, 1)
        proj_key = self.key(x).view(batch_size, -1, width * height)
        energy = torch.bmm(proj_query, proj_key)
        attention = F.softmax(energy, dim=-1)
        proj_value = self.value(x).view(batch_size, -1, width * height)
        
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(batch_size, C, height, width)
        
        out = self.gamma * out + x
        return out


class DropoutSparse2d(nn.Module):
    """2D EGSG gate with optional train-time or MC-inference channel dropout."""

    def __init__(
        self,
        p: float = 0.2,
        sparsity_target: float = 0.25,
        alpha: float = 8.0,
    ) -> None:
        super().__init__()
        if p < 0.0 or p >= 1.0:
            raise ValueError("Dropout 概率 p 需在 [0, 1) 区间内")
        self.p = p
        self.base_p = p
        self.sparsity_target = sparsity_target
        self.alpha = alpha
        self.mc_dropout = False
        self.last_gate: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        stochastic_mask = self.training or self.mc_dropout
        if self.p > 0 and stochastic_mask:
            keep_prob = 1.0 - self.p
            mask = torch.bernoulli(
                x.new_empty(x.size(0), x.size(1), 1, 1).fill_(keep_prob)
            ) / keep_prob
            x = x * mask

        channel_energy = x.abs().mean(dim=(2, 3), keepdim=True)
        channel_norm = channel_energy / (channel_energy.mean(dim=1, keepdim=True) + 1e-6)
        gate = torch.sigmoid(self.alpha * (channel_norm - self.sparsity_target))
        self.last_gate = gate.detach()
        x = x * gate
        return x

    def set_mc_dropout(self, state: bool) -> None:
        self.mc_dropout = state


class DropoutSparse1d(nn.Module):
    """带稀疏门控的一维 Monte Carlo Dropout."""

    def __init__(
        self,
        p: float = 0.2,
        sparsity_target: float = 0.25,
        alpha: float = 6.0,
        mc_dropout: bool = False,
    ) -> None:
        super().__init__()
        if p < 0.0 or p >= 1.0:
            raise ValueError("Dropout 概率 p 需在 [0, 1) 区间内")
        self.p = p
        self.base_p = p
        self.sparsity_target = sparsity_target
        self.alpha = alpha
        self.mc_dropout = mc_dropout
        self.last_gate: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        stochastic_mask = self.training or self.mc_dropout
        if self.p > 0 and stochastic_mask:
            keep_prob = 1.0 - self.p
            mask = torch.bernoulli(x.new_empty(x.size(0), x.size(1)).fill_(keep_prob)) / keep_prob
            x = x * mask

        feature_energy = x.abs()
        feature_norm = feature_energy / (feature_energy.mean(dim=1, keepdim=True) + 1e-6)
        gate = torch.sigmoid(self.alpha * (feature_norm - self.sparsity_target))
        self.last_gate = gate.detach()
        x = x * gate
        return x

    def set_mc_dropout(self, state: bool) -> None:
        self.mc_dropout = state


class BayesianConvBlock(nn.Module):
    """卷积 + 归一化 + 激活 + Dropout-Sparse"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
        dropout_p: float = 0.2,
        sparsity_target: float = 0.25,
        use_se: bool = False,
        use_egsg: bool = True,
        conv_layer_cls: Type[nn.Module] = nn.Conv2d,
        conv_kwargs: Dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        if conv_layer_cls is nn.Conv2d:
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=True)
        else:
            ck = conv_kwargs or {}
            self.conv = conv_layer_cls(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                bias=True,
                **ck,
            )
        self.norm = nn.LayerNorm([out_channels, 1, 1])  # 将根据实际特征图尺寸自适应
        self.activation = nn.SiLU()
        self.use_se = use_se
        self.se: nn.Module | None = SEBlock(out_channels) if use_se else None
        self.use_egsg = bool(use_egsg)
        self.dropout = (
            DropoutSparse2d(dropout_p, sparsity_target, alpha=8.0)
            if self.use_egsg
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        # LayerNorm 需要完整的 [C, H, W] 维度
        B, C, H, W = x.shape
        if not hasattr(self, '_norm_shape_initialized') or self._norm_shape != (C, H, W):
            self.norm = nn.LayerNorm([C, H, W], elementwise_affine=True).to(x.device)
            self._norm_shape = (C, H, W)
            self._norm_shape_initialized = True
        x = self.norm(x)
        x = self.activation(x)
        if self.use_se and self.se is not None:
            x = self.se(x)
        x = self.dropout(x)
        return x


class BayesianCNN(nn.Module):
    """用于 SER 的贝叶斯卷积神经网络."""

    def __init__(
        self,
        input_shape: Tuple[int, int, int],
        num_classes: int,
        global_feat_dim: int = 0,
        whisper_only: bool = False,
        linear_head_only: bool = False,
        mc_dropout: bool = False,
        pooling: str = "avg",  # 可选：\"avg\"、\"avgmax\"、\"attn\"
        use_se: bool = False,
        use_attention: bool = False,
        dropout_p_conv: float | None = None,
        dropout_p_fc: float | None = None,
        dropout_position: str = "conv_and_fc",
        use_egsg: bool = True,
        use_bayes_layers: bool = False,
        prior_sigma: float = 0.1,
        posterior_init_rho: float = -3.0,
        learned_proj_enabled: bool = False,
        proj_dim: int | None = None,
    ) -> None:
        super().__init__()
        channels, height, width = input_shape

        self.mc_dropout = mc_dropout
        self.pooling = pooling
        self.use_attention = use_attention
        self.use_bayes_layers = use_bayes_layers
        self.use_egsg = bool(use_egsg)
        self.whisper_only = bool(whisper_only)
        self.linear_head_only = bool(linear_head_only)
        self._prior_sigma = prior_sigma
        self._posterior_init_rho = posterior_init_rho

        # The first convolutional layer's input channels depend on the input shape
        in_channels = channels

        conv_default_ps = [0.08, 0.12, 0.15, 0.20]
        if dropout_position in ("final_fc_only", "all_fc"):
            conv_ps = [0.0, 0.0, 0.0, 0.0]
        elif dropout_p_conv is not None:
            conv_ps = [float(dropout_p_conv)] * 4
        else:
            conv_ps = conv_default_ps

        # 选择卷积层实现（标准/变分）
        conv_layer_cls: Type[nn.Module] = nn.Conv2d if not use_bayes_layers else BayesConv2d
        conv_kwargs: Dict[str, Any] | None = None if not use_bayes_layers else {
            "prior_sigma": prior_sigma,
            "posterior_init_rho": posterior_init_rho,
            "mc_sampling": mc_dropout,
        }

        self.features: nn.Module | None = None
        self.self_attention: nn.Module | None = None
        self.attn_conv: nn.Module | None = None
        if not self.whisper_only:
            self.features = nn.Sequential(
                BayesianConvBlock(in_channels, 32, kernel_size=5, dropout_p=conv_ps[0], sparsity_target=0.18, use_se=use_se, use_egsg=self.use_egsg, conv_layer_cls=conv_layer_cls, conv_kwargs=conv_kwargs),
                nn.MaxPool2d(2),
                BayesianConvBlock(32, 64, kernel_size=3, dropout_p=conv_ps[1], sparsity_target=0.22, use_se=use_se, use_egsg=self.use_egsg, conv_layer_cls=conv_layer_cls, conv_kwargs=conv_kwargs),
                nn.MaxPool2d(2),
                BayesianConvBlock(64, 128, kernel_size=3, dropout_p=conv_ps[2], sparsity_target=0.28, use_se=use_se, use_egsg=self.use_egsg, conv_layer_cls=conv_layer_cls, conv_kwargs=conv_kwargs),
                BayesianConvBlock(128, 128, kernel_size=3, dropout_p=conv_ps[3], sparsity_target=0.32, use_se=use_se, use_egsg=self.use_egsg, conv_layer_cls=conv_layer_cls, conv_kwargs=conv_kwargs),
                nn.MaxPool2d(2),
            )

            # 为注意力池化做准备：得到最终特征图通道数
            with torch.no_grad():
                dummy = torch.zeros(1, *input_shape)
                feat_map = self.features(dummy)
                final_channels = feat_map.shape[1]

            if self.use_attention:
                self.self_attention = SelfAttentionBlock(final_channels)

            if self.pooling == "attn":
                self.attn_conv = nn.Conv2d(final_channels, 1, kernel_size=1, bias=True)

            with torch.no_grad():
                dummy = torch.zeros(1, *input_shape)
                feature_dim = self._forward_features(dummy).shape[1]
        else:
            feature_dim = 0

        # 如果有全局的 Whisper/外部特征，将其维度并入全连层输入
        self.global_feat_dim = int(global_feat_dim) if global_feat_dim is not None else 0
        if self.whisper_only and self.global_feat_dim <= 0:
            raise ValueError("whisper_only=True requires a positive global_feat_dim.")
        # learned projection for global features (可选)：将外部全局特征通过小型 MLP 投影后再拼接
        self.learned_proj_enabled = bool(learned_proj_enabled)
        self.proj_dim = int(proj_dim) if proj_dim is not None else None
        # 根据是否启用 learned_proj 决定 classifier 的输入维度
        # 只有当存在有效的全局特征维度 (>0) 时，且启用了 learned_proj，才使用投影维度；否则使用实际的全局特征维度
        effective_global_dim = (
            self.proj_dim
            if (self.learned_proj_enabled and self.proj_dim is not None and self.global_feat_dim > 0)
            else self.global_feat_dim
        )
        total_feature_dim = feature_dim + (effective_global_dim if effective_global_dim is not None else 0)

        # 选择全连接层实现（标准/变分）
        fc_layer_cls: Type[nn.Module] = nn.Linear if not use_bayes_layers else BayesLinear
        if self.linear_head_only:
            self.classifier = nn.Linear(total_feature_dim, num_classes) if fc_layer_cls is nn.Linear else fc_layer_cls(
                total_feature_dim,
                num_classes,
                bias=True,
                prior_sigma=prior_sigma,
                posterior_init_rho=posterior_init_rho,
                mc_sampling=mc_dropout,
            )
        else:
            fc1 = nn.Linear(total_feature_dim, 256) if fc_layer_cls is nn.Linear else fc_layer_cls(
                total_feature_dim, 256, bias=True, prior_sigma=prior_sigma, posterior_init_rho=posterior_init_rho, mc_sampling=mc_dropout
            )
            fc2 = nn.Linear(256, num_classes) if fc_layer_cls is nn.Linear else fc_layer_cls(
                256, num_classes, bias=True, prior_sigma=prior_sigma, posterior_init_rho=posterior_init_rho, mc_sampling=mc_dropout
            )

            dropout1: nn.Module = (
                DropoutSparse1d(
                    (0.0 if dropout_position == "final_fc_only" else (float(dropout_p_fc) if dropout_p_fc is not None else 0.12)),
                    sparsity_target=0.28,
                    mc_dropout=mc_dropout,
                )
                if self.use_egsg
                else nn.Identity()
            )
            dropout2: nn.Module = (
                DropoutSparse1d(
                    (float(dropout_p_fc) if dropout_p_fc is not None else 0.08),
                    sparsity_target=0.22,
                    mc_dropout=mc_dropout,
                )
                if self.use_egsg
                else nn.Identity()
            )
            self.classifier = nn.Sequential(dropout1, fc1, nn.SiLU(), dropout2, fc2)

        # 如果启用了 learned projection，则构造投影模块（小型 MLP）
        if self.learned_proj_enabled and (self.global_feat_dim is not None) and (self.proj_dim is not None) and self.global_feat_dim > 0:
            self.learned_proj = nn.Sequential(
                nn.Linear(self.global_feat_dim, self.proj_dim),
                nn.SiLU(),
                nn.Linear(self.proj_dim, self.proj_dim),
            )
        else:
            self.learned_proj = None

        self._initialize_parameters()

    def _initialize_parameters(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if self.whisper_only or self.features is None:
            return x.new_zeros((x.shape[0], 0))

        x = self.features(x)

        # Apply self-attention if enabled
        if self.use_attention and self.self_attention is not None:
            x = self.self_attention(x)
            
        if self.pooling == "avg":
            x = F.adaptive_avg_pool2d(x, output_size=(1, 1))
        elif self.pooling == "avgmax":
            avg = F.adaptive_avg_pool2d(x, output_size=(1, 1))
            mx = F.adaptive_max_pool2d(x, output_size=(1, 1))
            x = torch.cat([avg, mx], dim=1)
        elif self.pooling == "attn" and self.attn_conv is not None:
            # 生成空间注意力图，对 H×W 做加权汇聚
            B, C, H, W = x.shape
            attn_logits = self.attn_conv(x)  # [B, 1, H, W]
            attn = torch.softmax(attn_logits.view(B, -1), dim=-1).view(B, 1, H, W)
            x = (x * attn).sum(dim=(2, 3), keepdim=True)
        else:
            # 回退到平均池化
            x = F.adaptive_avg_pool2d(x, output_size=(1, 1))
        x = torch.flatten(x, start_dim=1)
        return x

    def forward(self, x: torch.Tensor, global_feat: torch.Tensor | None = None) -> torch.Tensor:
        feature_vec = self._forward_features(x)
        # 若传入全局特征，则拼接到特征向量尾部
        # 仅在声明了有效的全局特征维度时才拼接（避免初始化期误判导致维度不一致）
        if (global_feat is not None) and (self.global_feat_dim is not None) and (self.global_feat_dim > 0):
            # 保证 global_feat 为二维 [B, D]
            if global_feat.dim() == 1:
                global_feat = global_feat.unsqueeze(0).expand(feature_vec.size(0), -1)
            elif global_feat.size(0) != feature_vec.size(0):
                global_feat = global_feat.view(feature_vec.size(0), -1)
            # 若启用 learned projection，则先投影再拼接
            if self.learned_proj is not None:
                gf = global_feat.to(feature_vec.device).float()
                projected = self.learned_proj(gf)
                feature_vec = torch.cat([feature_vec, projected], dim=1)
            else:
                feature_vec = torch.cat([feature_vec, global_feat.to(feature_vec.device)], dim=1)
        elif self.whisper_only:
            raise ValueError("Whisper-only mode requires global_feat during forward().")
        logits = self.classifier(feature_vec)
        return logits

    def set_mc_dropout(self, state: bool) -> None:
        for module in self.modules():
            if isinstance(module, (DropoutSparse1d, DropoutSparse2d)):
                module.set_mc_dropout(state)
            elif isinstance(module, (BayesConv2d, BayesLinear)):
                # The legacy flag name controls posterior weight sampling here,
                # not a dropout mask in the convolutional backbone.
                module.set_mc_sampling(state)
        self.mc_dropout = state

    def kl_divergence(self) -> torch.Tensor:
        """Aggregate KL divergence across variational Bayes layers.

        This enables the training script to apply KL annealing when
        `use_bayes_layers=True`. If the model contains no variational
        layers, returns a zero scalar tensor on the appropriate device.
        """
        total_kl: torch.Tensor | None = None
        for module in self.modules():
            if isinstance(module, (BayesConv2d, BayesLinear)):
                kl = module.kl_loss()
                if total_kl is None:
                    total_kl = kl
                else:
                    total_kl = total_kl + kl
        if total_kl is None:
            try:
                device = next(self.parameters()).device
            except StopIteration:
                device = torch.device("cpu")
            total_kl = torch.tensor(0.0, device=device)
        return total_kl

    def sample_predict(self, x: torch.Tensor, mc_samples: int = 100, global_feat: torch.Tensor | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
        self.set_mc_dropout(True)
        self.eval()

        logits_samples = []
        with torch.no_grad():
            for _ in range(mc_samples):
                logits = self.forward(x, global_feat)
                logits_samples.append(logits.unsqueeze(0))
        logits_stack = torch.cat(logits_samples, dim=0)
        probs = logits_stack.softmax(dim=-1)
        mean_prob = probs.mean(dim=0)
        var_prob = probs.var(dim=0, unbiased=False)
        return mean_prob, var_prob

    def predict_with_confidence(
        self, 
        x: torch.Tensor, 
        mc_samples: int = 100, 
        confidence_level: float = 0.95,
        enable_mc_dropout: bool = True,
        global_feat: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        """
        使用Monte Carlo采样预测并计算置信区间
        
        Args:
            x: 输入张量
            mc_samples: Monte Carlo采样次数
            confidence_level: 置信水平 (0.95 表示95%置信区间)
            
        Returns:
            包含预测结果和置信区间的字典
        """
        self.set_mc_dropout(enable_mc_dropout)
        self.eval()

        logits_samples = []
        with torch.no_grad():
            for _ in range(mc_samples):
                logits = self.forward(x, global_feat)
                logits_samples.append(logits.unsqueeze(0))
        
        # 堆叠所有采样结果 [mc_samples, batch_size, num_classes]
        logits_stack = torch.cat(logits_samples, dim=0)
        probs_stack = logits_stack.softmax(dim=-1)
        
        # 计算统计量
        mean_logits = logits_stack.mean(dim=0)
        std_logits = logits_stack.std(dim=0, unbiased=False)
        mean_probs = probs_stack.mean(dim=0)
        var_probs = probs_stack.var(dim=0, unbiased=False)
        std_probs = probs_stack.std(dim=0, unbiased=False)
        
        # 计算置信区间
        alpha = 1 - confidence_level
        z_score = stats.norm.ppf(1 - alpha/2)  # 双侧检验
        
        # Logits的置信区间
        logits_ci_lower = mean_logits - z_score * std_logits
        logits_ci_upper = mean_logits + z_score * std_logits
        
        # 概率的置信区间 (需要确保在[0,1]范围内)
        probs_ci_lower = torch.clamp(mean_probs - z_score * std_probs, min=0.0, max=1.0)
        probs_ci_upper = torch.clamp(mean_probs + z_score * std_probs, min=0.0, max=1.0)
        
        # 预测不确定性度量
        # 1. 预测熵 (Predictive Entropy)
        predictive_entropy = -torch.sum(mean_probs * torch.log(mean_probs + 1e-8), dim=-1)
        
        # 2. 互信息 (Mutual Information) - 衡量认知不确定性
        entropy_samples = -torch.sum(probs_stack * torch.log(probs_stack + 1e-8), dim=-1)
        expected_entropy = entropy_samples.mean(dim=0)
        mutual_info = predictive_entropy - expected_entropy
        
        # 3. 变异系数 (Coefficient of Variation)
        max_probs = mean_probs.max(dim=-1)[0]
        max_prob_std = std_probs.gather(-1, mean_probs.argmax(dim=-1, keepdim=True)).squeeze(-1)
        coefficient_of_variation = max_prob_std / (max_probs + 1e-8)
        
        # 4. 置信区间宽度
        ci_width_probs = probs_ci_upper - probs_ci_lower
        mean_ci_width = ci_width_probs.mean(dim=-1)
        
        return {
            # 基本预测结果
            'mean_logits': mean_logits,
            'std_logits': std_logits,
            'mean_probs': mean_probs,
            'var_probs': var_probs,
            'std_probs': std_probs,
            'predictions': mean_probs.argmax(dim=-1),
            
            # 置信区间
            'logits_ci_lower': logits_ci_lower,
            'logits_ci_upper': logits_ci_upper,
            'probs_ci_lower': probs_ci_lower,
            'probs_ci_upper': probs_ci_upper,
            'confidence_level': torch.tensor(confidence_level),
            
            # 不确定性度量
            'predictive_entropy': predictive_entropy,
            'mutual_information': mutual_info,
            'coefficient_of_variation': coefficient_of_variation,
            'mean_ci_width': mean_ci_width,
            
            # 原始采样数据
            'logits_samples': logits_stack,
            'probs_samples': probs_stack,
            'mc_samples': torch.tensor(mc_samples)
        }


def monte_carlo_predict(
    model: BayesianCNN,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    mc_samples: int = 100,
    enable_mc_dropout: bool = True,
) -> Tuple[List[int], List[int], torch.Tensor, torch.Tensor]:
    model.eval()
    model.set_mc_dropout(enable_mc_dropout)

    all_targets: List[int] = []
    all_preds: List[int] = []
    all_prob_means: List[torch.Tensor] = []
    all_prob_vars: List[torch.Tensor] = []

    with torch.no_grad():
        for inputs, targets in dataloader:
            # 支持 inputs 为 (spec_tensor, global_whisper_tensor)
            if isinstance(inputs, (list, tuple)):
                inputs_tensor = inputs[0].to(device)
                global_feat = inputs[1].to(device)
            else:
                inputs_tensor = inputs.to(device)
                global_feat = None

            targets = targets.to(device)

            logits_samples = []
            for _ in range(mc_samples):
                if global_feat is not None:
                    logits = model(inputs_tensor, global_feat)
                else:
                    logits = model(inputs_tensor)
                logits_samples.append(logits.unsqueeze(0))
            logits_tensor = torch.cat(logits_samples, dim=0)
            probs = logits_tensor.softmax(dim=-1)
            mean_prob = probs.mean(dim=0)
            var_prob = probs.var(dim=0, unbiased=False)

            preds = mean_prob.argmax(dim=-1)

            all_targets.extend(targets.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_prob_means.append(mean_prob.cpu())
            all_prob_vars.append(var_prob.cpu())

    stacked_means = torch.cat(all_prob_means, dim=0)
    stacked_vars = torch.cat(all_prob_vars, dim=0)
    return all_targets, all_preds, stacked_means, stacked_vars


def monte_carlo_predict_with_confidence(
    model: BayesianCNN,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    mc_samples: int = 100,
    confidence_level: float = 0.95,
    enable_mc_dropout: bool = True,
) -> Dict[str, any]:
    """
    使用Monte Carlo采样对整个数据集进行预测并计算置信区间
    
    Args:
        model: 贝叶斯CNN模型
        dataloader: 数据加载器
        device: 计算设备
        mc_samples: Monte Carlo采样次数
        confidence_level: 置信水平
        
    Returns:
        包含预测结果、置信区间和不确定性度量的字典
    """
    model.eval()
    model.set_mc_dropout(enable_mc_dropout)

    all_targets = []
    all_predictions = []
    all_mean_probs = []
    all_var_probs = []
    all_std_probs = []
    all_probs_ci_lower = []
    all_probs_ci_upper = []
    all_logits_ci_lower = []
    all_logits_ci_upper = []
    all_predictive_entropy = []
    all_mutual_info = []
    all_coefficient_of_variation = []
    all_mean_ci_width = []

    with torch.no_grad():
        for inputs, targets in dataloader:
            # 支持 inputs 为 (spec_tensor, global_whisper_tensor)
            if isinstance(inputs, (list, tuple)):
                inputs_tensor = inputs[0].to(device)
                global_feat = inputs[1].to(device)
            else:
                inputs_tensor = inputs.to(device)
                global_feat = None

            targets = targets.to(device)

            # 使用新的置信区间预测方法
            confidence_results = model.predict_with_confidence(
                inputs_tensor, mc_samples=mc_samples, confidence_level=confidence_level, enable_mc_dropout=enable_mc_dropout, global_feat=global_feat
            )

            # 收集结果
            all_targets.extend(targets.cpu().tolist())
            all_predictions.extend(confidence_results['predictions'].cpu().tolist())
            all_mean_probs.append(confidence_results['mean_probs'].cpu())
            all_var_probs.append(confidence_results['var_probs'].cpu())
            all_std_probs.append(confidence_results['std_probs'].cpu())
            all_probs_ci_lower.append(confidence_results['probs_ci_lower'].cpu())
            all_probs_ci_upper.append(confidence_results['probs_ci_upper'].cpu())
            all_logits_ci_lower.append(confidence_results['logits_ci_lower'].cpu())
            all_logits_ci_upper.append(confidence_results['logits_ci_upper'].cpu())
            all_predictive_entropy.extend(confidence_results['predictive_entropy'].cpu().tolist())
            all_mutual_info.extend(confidence_results['mutual_information'].cpu().tolist())
            all_coefficient_of_variation.extend(confidence_results['coefficient_of_variation'].cpu().tolist())
            all_mean_ci_width.extend(confidence_results['mean_ci_width'].cpu().tolist())

    # 合并所有批次的结果
    return {
        'targets': all_targets,
        'predictions': all_predictions,
        'mean_probs': torch.cat(all_mean_probs, dim=0),
        'var_probs': torch.cat(all_var_probs, dim=0),
        'std_probs': torch.cat(all_std_probs, dim=0),
        'probs_ci_lower': torch.cat(all_probs_ci_lower, dim=0),
        'probs_ci_upper': torch.cat(all_probs_ci_upper, dim=0),
        'logits_ci_lower': torch.cat(all_logits_ci_lower, dim=0),
        'logits_ci_upper': torch.cat(all_logits_ci_upper, dim=0),
        'predictive_entropy': all_predictive_entropy,
        'mutual_information': all_mutual_info,
        'coefficient_of_variation': all_coefficient_of_variation,
        'mean_ci_width': all_mean_ci_width,
        'confidence_level': confidence_level,
        'mc_samples': mc_samples
    }


    # Note: kl_divergence method intentionally removed in this patch to avoid
    # duplicate/incorrect definitions; if variational Bayes layers are used,
    # implement model.kl_divergence() in the Bayes model class to aggregate KL losses.
