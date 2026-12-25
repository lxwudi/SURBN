from __future__ import annotations
import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def posterior_std(rho: torch.Tensor) -> torch.Tensor:
    """Return the posterior standard deviation from its log variance."""
    return torch.exp(0.5 * rho)


class BayesLinear(nn.Module):
    """Variational Bayesian Linear layer with Gaussian posterior and prior.

    Posterior: q(w) = N(mu, sigma^2) with sigma = exp(rho / 2)
    Prior:     p(w) = N(0, prior_sigma^2)
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        prior_sigma: float = 0.1,
        posterior_init_rho: float = -3.0,
        mc_sampling: bool = False,
        mc_dropout: bool | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.prior_sigma = float(prior_sigma)
        self.posterior_init_rho = float(posterior_init_rho)
        self.mc_sampling = bool(mc_sampling if mc_dropout is None else mc_dropout)

        # Posterior parameters
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias_mu = nn.Parameter(torch.empty(out_features))
            self.bias_rho = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias_mu', None)
            self.register_parameter('bias_rho', None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_normal_(self.weight_mu, nonlinearity='relu')
        with torch.no_grad():
            self.weight_rho.fill_(self.posterior_init_rho)
            if self.bias_mu is not None:
                nn.init.zeros_(self.bias_mu)
            if self.bias_rho is not None:
                self.bias_rho.fill_(self.posterior_init_rho)

    def kl_loss(self) -> torch.Tensor:
        # KL(q||p) for Gaussian posterior q and zero-mean Gaussian prior p
        sigma_w = posterior_std(self.weight_rho)
        prior_sigma = torch.tensor(self.prior_sigma, device=sigma_w.device)
        kl_w = torch.sum(torch.log(prior_sigma / sigma_w) + (sigma_w.pow(2) + self.weight_mu.pow(2)) / (2 * prior_sigma.pow(2)) - 0.5)
        kl_b = torch.tensor(0.0, device=kl_w.device)
        if self.bias_mu is not None and self.bias_rho is not None:
            sigma_b = posterior_std(self.bias_rho)
            kl_b = torch.sum(torch.log(prior_sigma / sigma_b) + (sigma_b.pow(2) + self.bias_mu.pow(2)) / (2 * prior_sigma.pow(2)) - 0.5)
        return kl_w + kl_b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        train_or_mc = self.training or self.mc_sampling
        if train_or_mc:
            eps_w = torch.randn_like(self.weight_mu)
            sigma_w = posterior_std(self.weight_rho)
            weight = self.weight_mu + sigma_w * eps_w
            if self.bias_mu is not None:
                eps_b = torch.randn_like(self.bias_mu)
                sigma_b = posterior_std(self.bias_rho)
                bias = self.bias_mu + sigma_b * eps_b
            else:
                bias = None
        else:
            weight = self.weight_mu
            bias = self.bias_mu if self.bias_mu is not None else None
        return F.linear(x, weight, bias)

    def set_mc_sampling(self, state: bool) -> None:
        self.mc_sampling = bool(state)

    def set_mc_dropout(self, state: bool) -> None:
        self.set_mc_sampling(state)


class BayesConv2d(nn.Module):
    """Variational Bayesian Conv2d layer with Gaussian posterior and prior.

    Posterior: q(w) = N(mu, sigma^2) with sigma = exp(rho / 2)
    Prior:     p(w) = N(0, prior_sigma^2)
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Tuple[int, int],
        stride: int | Tuple[int, int] = 1,
        padding: int | Tuple[int, int] = 0,
        dilation: int | Tuple[int, int] = 1,
        groups: int = 1,
        bias: bool = True,
        prior_sigma: float = 0.1,
        posterior_init_rho: float = -3.0,
        mc_sampling: bool = False,
        mc_dropout: bool | None = None,
    ) -> None:
        super().__init__()
        if isinstance(kernel_size, int):
            kH = kW = kernel_size
        else:
            kH, kW = kernel_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kH, kW)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)
        self.dilation = dilation if isinstance(dilation, tuple) else (dilation, dilation)
        self.groups = groups
        self.prior_sigma = float(prior_sigma)
        self.posterior_init_rho = float(posterior_init_rho)
        self.mc_sampling = bool(mc_sampling if mc_dropout is None else mc_dropout)

        # Posterior parameters
        self.weight_mu = nn.Parameter(torch.empty(out_channels, in_channels // groups, kH, kW))
        self.weight_rho = nn.Parameter(torch.empty(out_channels, in_channels // groups, kH, kW))
        if bias:
            self.bias_mu = nn.Parameter(torch.empty(out_channels))
            self.bias_rho = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter('bias_mu', None)
            self.register_parameter('bias_rho', None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_normal_(self.weight_mu, nonlinearity='relu')
        with torch.no_grad():
            self.weight_rho.fill_(self.posterior_init_rho)
            if self.bias_mu is not None:
                nn.init.zeros_(self.bias_mu)
            if self.bias_rho is not None:
                self.bias_rho.fill_(self.posterior_init_rho)

    def kl_loss(self) -> torch.Tensor:
        sigma_w = posterior_std(self.weight_rho)
        prior_sigma = torch.tensor(self.prior_sigma, device=sigma_w.device)
        kl_w = torch.sum(torch.log(prior_sigma / sigma_w) + (sigma_w.pow(2) + self.weight_mu.pow(2)) / (2 * prior_sigma.pow(2)) - 0.5)
        kl_b = torch.tensor(0.0, device=kl_w.device)
        if self.bias_mu is not None and self.bias_rho is not None:
            sigma_b = posterior_std(self.bias_rho)
            kl_b = torch.sum(torch.log(prior_sigma / sigma_b) + (sigma_b.pow(2) + self.bias_mu.pow(2)) / (2 * prior_sigma.pow(2)) - 0.5)
        return kl_w + kl_b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        train_or_mc = self.training or self.mc_sampling
        if train_or_mc:
            eps_w = torch.randn_like(self.weight_mu)
            sigma_w = posterior_std(self.weight_rho)
            weight = self.weight_mu + sigma_w * eps_w
            if self.bias_mu is not None:
                eps_b = torch.randn_like(self.bias_mu)
                sigma_b = posterior_std(self.bias_rho)
                bias = self.bias_mu + sigma_b * eps_b
            else:
                bias = None
        else:
            weight = self.weight_mu
            bias = self.bias_mu if self.bias_mu is not None else None

        return F.conv2d(
            x,
            weight,
            bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )

    def set_mc_sampling(self, state: bool) -> None:
        self.mc_sampling = bool(state)

    def set_mc_dropout(self, state: bool) -> None:
        self.set_mc_sampling(state)
