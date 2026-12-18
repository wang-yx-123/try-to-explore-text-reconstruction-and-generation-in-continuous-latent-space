from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class VAEConfig:
    vocab_size: int = 1024
    max_length: int = 64
    width: int = 128
    layers: int = 2
    heads: int = 4
    latent_dim: int = 64
    dropout: float = 0.1


def transformer(config: VAEConfig) -> nn.Module:
    layer = nn.TransformerEncoderLayer(
        config.width, config.heads, 4 * config.width, config.dropout,
        activation='gelu', batch_first=True, norm_first=True,
    )
    return nn.TransformerEncoder(
        layer, config.layers, norm=nn.LayerNorm(config.width), enable_nested_tensor=False,
    )


class TextVAE(nn.Module):
    def __init__(self, config: VAEConfig):
        super().__init__()
        self.config = config
        self.tokens = nn.Embedding(config.vocab_size, config.width, padding_idx=0)
        self.encoder_positions = nn.Embedding(config.max_length, config.width)
        self.encoder = transformer(config)
        self.to_mu = nn.Linear(config.width, config.latent_dim)
        self.to_logvar = nn.Linear(config.width, config.latent_dim)
        nn.init.zeros_(self.to_logvar.weight)
        nn.init.zeros_(self.to_logvar.bias)
        self.from_latent = nn.Linear(config.latent_dim, config.width)
        self.decoder_positions = nn.Embedding(config.max_length, config.width)
        self.decoder = transformer(config)
        self.classifier = nn.Linear(config.width, config.vocab_size)

    def encode(self, ids: torch.Tensor):
        valid = ids.ne(0)
        positions = torch.arange(ids.shape[1], device=ids.device)
        embedded = self.tokens(ids) * math.sqrt(self.config.width) + self.encoder_positions(positions)
        hidden = self.encoder(embedded, src_key_padding_mask=~valid)
        mu = self.to_mu(hidden)
        logvar = self.to_logvar(hidden).clamp(-12, 6)
        return mu, logvar, valid

    def decode(self, z: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(z.shape[1], device=z.device)
        hidden = self.from_latent(z) + self.decoder_positions(positions)
        hidden = self.decoder(hidden, src_key_padding_mask=~valid)
        return self.classifier(hidden)

    def parameter_counts(self) -> dict[str, int]:
        def count(*modules: nn.Module) -> int:
            return sum(p.numel() for module in modules for p in module.parameters())

        return {
            'encoder': count(self.tokens, self.encoder_positions, self.encoder, self.to_mu, self.to_logvar),
            'decoder': count(self.from_latent, self.decoder_positions, self.decoder, self.classifier),
            'total': count(self),
        }


def sample_latent(mu: torch.Tensor, logvar: torch.Tensor, generator: torch.Generator | None = None):
    noise = torch.randn(mu.shape, dtype=mu.dtype, device=mu.device, generator=generator)
    return mu + torch.exp(0.5 * logvar) * noise


def gaussian_kl(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL to a standard normal, summed over coordinates of each token's latent vector."""
    return 0.5 * (mu.square() + torch.expm1(logvar) - logvar).sum(dim=-1)


def vae_losses(model: TextVAE, ids: torch.Tensor):
    mu, logvar, valid = model.encode(ids)
    logits = model.decode(sample_latent(mu, logvar), valid)
    ce = F.cross_entropy(logits.flatten(0, 1), ids.flatten(), ignore_index=0)
    kl = (gaussian_kl(mu, logvar) * valid).sum() / valid.sum()
    return ce, kl
