"""Generic autoregressive conditional Normalizing-Flow over the next increment.

Shared across modalities (gait strides, handwriting pen moves). Same design as
Reach-SharedControl-NF (GRU history + optional condition -> zuko NSF) but with a
configurable increment dimension and optional conditioning vector:

    q(v_t | history(v_{<t}), c_t)

- gait:  v = next stride-feature vector (4-D), no condition c  (autoregressive prior)
- spiral: v = next pen move (dx,dy,dpressure, 3-D), c = local intended spiral heading

GMMHead is the multimodality baseline (Ablation), as in HD-EPIC-NF/Reach.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import zuko


class Encoder(nn.Module):
    def __init__(self, v_dim, cond_dim=0, gru_hidden=32, ctx_dim=64):
        super().__init__()
        self.gru = nn.GRU(v_dim, gru_hidden, batch_first=True)
        self.cond_dim = cond_dim
        din = gru_hidden + cond_dim
        self.head = nn.Sequential(nn.Linear(din, ctx_dim), nn.ReLU(),
                                  nn.Linear(ctx_dim, ctx_dim), nn.ReLU())
        self.ctx_dim = ctx_dim

    def forward(self, hist, cond=None):
        _, h = self.gru(hist)
        h = h.squeeze(0)
        if self.cond_dim and cond is not None:
            h = torch.cat([h, cond], dim=-1)
        return self.head(h)


class FlowHead(nn.Module):
    def __init__(self, v_dim, ctx_dim, transforms=3, hidden=(64, 64)):
        super().__init__()
        self.flow = zuko.flows.NSF(features=v_dim, context=ctx_dim,
                                   transforms=transforms, hidden_features=hidden)

    def log_prob(self, ctx, v):
        return self.flow(ctx).log_prob(v)

    def sample(self, ctx, n=1):
        return self.flow(ctx).sample((n,)).permute(1, 0, 2)


class GMMHead(nn.Module):
    def __init__(self, v_dim, ctx_dim, k=8):
        super().__init__()
        self.k, self.d = k, v_dim
        self.net = nn.Linear(ctx_dim, k * (1 + 2 * v_dim))

    def _p(self, ctx):
        o = self.net(ctx); k, d = self.k, self.d
        logit = o[:, :k]
        mu = o[:, k:k + k * d].view(-1, k, d)
        log_sd = o[:, k + k * d:].view(-1, k, d).clamp(-6, 3)
        return logit, mu, log_sd

    def log_prob(self, ctx, v):
        logit, mu, log_sd = self._p(ctx)
        v = v.unsqueeze(1)
        comp = -0.5 * (((v - mu) / log_sd.exp()) ** 2 + 2 * log_sd
                       + math.log(2 * math.pi)).sum(-1)
        return torch.logsumexp(logit.log_softmax(-1) + comp, dim=-1)

    def sample(self, ctx, n=1):
        logit, mu, log_sd = self._p(ctx)
        idx = torch.multinomial(logit.softmax(-1), n, replacement=True)
        b = torch.arange(ctx.shape[0]).unsqueeze(1)
        m = mu[b, idx]; s = log_sd[b, idx].exp()
        return m + s * torch.randn_like(s)


class ClinicalFlow(nn.Module):
    def __init__(self, v_dim, cond_dim=0, head="flow", ctx_dim=64, **kw):
        super().__init__()
        self.enc = Encoder(v_dim, cond_dim, ctx_dim=ctx_dim)
        self.head_kind = head
        self.head = (FlowHead(v_dim, ctx_dim, **kw) if head == "flow"
                     else GMMHead(v_dim, ctx_dim, **kw))

    def _ctx(self, b):
        return self.enc(b["hist"], b.get("cond"))

    def log_prob(self, b):
        return self.head.log_prob(self._ctx(b), b["v"])

    def nll(self, b):
        return -self.log_prob(b).mean()

    @torch.no_grad()
    def expected_v(self, b, n=32):
        return self.head.sample(self._ctx(b), n).mean(dim=1)
