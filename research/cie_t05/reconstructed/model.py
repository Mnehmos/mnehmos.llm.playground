"""Two-block causal byte transformer and exact restart utilities."""
import torch
from torch import nn
from torch.nn import functional as F

D, H, W, V, T = 64, 4, 16, 128, 128
SEED = 77
LR = 0.001

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.q, self.k, self.v, self.o = (nn.Linear(D, D) for _ in range(4))
        self.ffnorm = nn.LayerNorm(D)
        self.up = nn.Linear(D, 128)
        self.down = nn.Linear(128, D)

    def forward(self, x, mask, edit, trace):
        b, t, _ = x.shape
        z = self.norm(x)
        q, k, v = [m(z).reshape(b, t, H, W).transpose(1, 2) for m in (self.q, self.k, self.v)]
        score = q @ k.transpose(-1, -2) / 4
        a = score.masked_fill(mask, -torch.inf).softmax(-1)
        if edit is not None:
            a, v = edit("routing", a, v)
        h = a @ v
        if edit is not None:
            h = edit("heads", h, None)
        attention = self.o(h.transpose(1, 2).reshape(b, t, D))
        residual = x + attention
        ff = self.down(F.gelu(self.up(self.ffnorm(residual))))
        if trace is not None:
            trace.update(q=q, k=k, v=v, a=a, h=h, z=z, attention=attention, residual=residual, ff=ff)
        return residual + ff

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(V, D)
        self.position = nn.Embedding(T, D)
        self.blocks = nn.ModuleList(Block() for _ in range(2))
        self.norm = nn.LayerNorm(D)
        self.apply(self.initialize)

    @staticmethod
    def initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear):
            nn.init.zeros_(module.bias)

    def forward(self, ids, traces=None, edit=None):
        t = ids.shape[1]
        x = self.token(ids) + self.position.weight[:t]
        mask = torch.ones(t, t, dtype=torch.bool).triu(1)
        for i, block in enumerate(self.blocks):
            local_edit = None if edit is None else lambda *args: edit(i, *args)
            x = block(x, mask, local_edit, None if traces is None else traces[i])
        return F.linear(self.norm(x), self.token.weight)

def optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01, foreach=False)

def initialize():
    torch.manual_seed(SEED)
    model = Model()
    assert sum(p.numel() for p in model.parameters()) == 83456
    return model, optimizer(model)
