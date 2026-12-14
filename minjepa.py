"""
minjepa.py: a JEPA (Joint-Embedding Predictive Architecture) in one small file.

The idea (Assran et al. 2023, "I-JEPA"; LeCun 2022): show a model part of an image and ask it to
predict the *meaning* of the hidden parts, not their pixels. Three pieces:

  context encoder   sees only the visible patches                     (trained by gradient)
  target encoder    sees the whole image, makes the answers           (a slow copy of the context encoder)
  predictor         from the visible patches' features, guesses the   (trained by gradient)
                    target encoder's features at the hidden places

The loss is the distance between the guess and the answer, in feature space. No pixels are ever
reconstructed, no labels are used, and there are no negative pairs. The target encoder is never
trained directly: after each step it moves a little towards the context encoder (an exponential
moving average). That slow copy is what stops the trivial answer of "everything maps to zero".

At the end we check the features are useful: freeze the encoder, train only a linear classifier on
top (a "linear probe") and compare it with the same probe on an untrained encoder.

Run: python minjepa.py            (CIFAR-10 downloads itself, about 170 MB)
"""
import copy, math, random, time
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision, torchvision.transforms as T

# ---- settings -------------------------------------------------------------------------------------
IMG, PATCH = 32, 4               # 32x32 images cut into 4x4 patches: an 8x8 grid of 64 patches
GRID = IMG // PATCH
DIM, DEPTH, HEADS = 192, 6, 3     # the encoder: a tiny Vision Transformer
PDIM, PDEPTH = 96, 3              # the predictor: narrower and shallower
EPOCHS, BATCH, LR, WD = 30, 256, 1e-3, 0.05
EMA_START, EMA_END = 0.996, 1.0   # how slowly the target encoder follows
DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
torch.manual_seed(0); random.seed(0)

# ---- a Transformer block ------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.heads = heads

    def forward(self, x):                                   # x: (batch, tokens, dim)
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v)         # every token looks at every token
        x = x + self.proj(a.transpose(1, 2).reshape(B, N, D))
        return x + self.mlp(self.n2(x))

def positions(n, dim):
    """Fixed sine/cosine position codes for an n x n grid, so a token knows where it sits."""
    y, x = torch.meshgrid(torch.arange(n), torch.arange(n), indexing='ij')
    freq = 1.0 / 10000 ** (torch.arange(dim // 4) / (dim // 4))
    out = [f(c.flatten()[:, None] * freq) for c in (y, x) for f in (torch.sin, torch.cos)]
    return torch.cat(out, dim=1)                            # (n*n, dim)

# ---- the encoder: image patches -> one feature vector per patch ----------------------------------
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Conv2d(3, DIM, PATCH, PATCH)         # each 4x4x3 patch -> a DIM vector
        self.register_buffer('pos', positions(GRID, DIM))
        self.blocks = nn.ModuleList(Block(DIM, HEADS) for _ in range(DEPTH))
        self.norm = nn.LayerNorm(DIM)

    def forward(self, img, keep=None):                       # keep: which patches it may see
        x = self.embed(img).flatten(2).transpose(1, 2) + self.pos
        if keep is not None: x = x[:, keep]
        for b in self.blocks: x = b(x)
        return self.norm(x)

# ---- the predictor: visible features + "where" -> guessed features at hidden places -------------
class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp, self.out = nn.Linear(DIM, PDIM), nn.Linear(PDIM, DIM)
        self.mask = nn.Parameter(torch.zeros(1, 1, PDIM))    # one learned "something goes here" token
        self.register_buffer('pos', positions(GRID, PDIM))
        self.blocks = nn.ModuleList(Block(PDIM, HEADS) for _ in range(PDEPTH))
        self.norm = nn.LayerNorm(PDIM)

    def forward(self, ctx, keep, hide):
        B = ctx.shape[0]
        x = self.inp(ctx) + self.pos[keep]                   # what we saw, and where
        q = self.mask.expand(B, len(hide), -1) + self.pos[hide]   # where we must guess
        x = torch.cat([x, q], dim=1)
        for b in self.blocks: x = b(x)
        return self.out(self.norm(x[:, -len(hide):]))        # only the guesses

# ---- masks: hide a few rectangles, show most of the rest ----------------------------------------
def block(scale, aspect):
    area = scale * GRID * GRID
    h = max(1, min(GRID, round(math.sqrt(area * aspect))))
    w = max(1, min(GRID, round(math.sqrt(area / aspect))))
    top, left = random.randint(0, GRID - h), random.randint(0, GRID - w)
    return {(top + i) * GRID + left + j for i in range(h) for j in range(w)}

def masks():
    """Four target rectangles (15-20% of the image each) and a large context block that leaves them out."""
    hide = set().union(*(block(random.uniform(.15, .2), random.uniform(.75, 1.5)) for _ in range(4)))
    keep = block(random.uniform(.85, 1.0), 1.0) - hide
    if len(keep) < 4: return masks()
    return torch.tensor(sorted(keep)), torch.tensor(sorted(hide))

# ---- data -----------------------------------------------------------------------------------------
norm = T.Normalize((0.491, 0.482, 0.447), (0.247, 0.243, 0.262))
train_tf = T.Compose([T.RandomResizedCrop(IMG, scale=(0.3, 1.0)), T.RandomHorizontalFlip(), T.ToTensor(), norm])
plain_tf = T.Compose([T.ToTensor(), norm])
train = torchvision.datasets.CIFAR10('data', train=True, download=True, transform=train_tf)
loader = torch.utils.data.DataLoader(train, BATCH, shuffle=True, drop_last=True, num_workers=2, persistent_workers=True)

# ---- the linear probe: how good are the features? -------------------------------------------------
@torch.no_grad()
def features(enc, split):
    data = torchvision.datasets.CIFAR10('data', train=split, download=True, transform=plain_tf)
    xs, ys = [], []
    for img, y in torch.utils.data.DataLoader(data, 512):
        xs.append(enc(img.to(DEVICE)).mean(1).cpu()); ys.append(y)   # average the patch features
    return torch.cat(xs), torch.cat(ys)

def probe(enc):
    enc.eval()
    (xtr, ytr), (xte, yte) = features(enc, True), features(enc, False)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    xtr, xte = ((xtr - mu) / sd).to(DEVICE), ((xte - mu) / sd).to(DEVICE)
    clf = nn.Linear(DIM, 10).to(DEVICE)
    opt = torch.optim.AdamW(clf.parameters(), 1e-3, weight_decay=1e-4)
    for _ in range(100):                                     # 100 passes of full-batch-ish training
        for i in torch.randperm(len(xtr)).split(1024):
            loss = F.cross_entropy(clf(xtr[i]), ytr[i].to(DEVICE))
            opt.zero_grad(); loss.backward(); opt.step()
    enc.train()
    return (clf(xte).argmax(1).cpu() == yte).float().mean().item()

# ---- training -------------------------------------------------------------------------------------
context, predictor = Encoder().to(DEVICE), Predictor().to(DEVICE)
target = copy.deepcopy(context).requires_grad_(False)        # the slow copy

print(f'device {DEVICE}; untrained encoder, linear probe accuracy: {probe(context):.1%}')

params = list(context.parameters()) + list(predictor.parameters())
opt = torch.optim.AdamW(params, LR, weight_decay=WD)
steps, step = EPOCHS * len(loader), 0
for epoch in range(EPOCHS):
    t0, total = time.time(), 0.0
    for img, _ in loader:                                    # the labels are thrown away
        img = img.to(DEVICE)
        lr = LR * min(1, step / 1000) * 0.5 * (1 + math.cos(math.pi * step / steps))   # warm up, then cosine
        for g in opt.param_groups: g['lr'] = lr
        keep, hide = masks()
        keep, hide = keep.to(DEVICE), hide.to(DEVICE)

        with torch.no_grad():                                # the answers: target features at hidden places
            answer = F.layer_norm(target(img), (DIM,))[:, hide]
        guess = predictor(context(img, keep), keep, hide)
        loss = F.mse_loss(guess, answer)                     # compared in feature space, never in pixels

        opt.zero_grad(); loss.backward(); opt.step()

        m = EMA_START + (EMA_END - EMA_START) * step / steps  # the target follows, more slowly over time
        with torch.no_grad():
            for t, c in zip(target.parameters(), context.parameters()): t.lerp_(c, 1 - m)
        step += 1; total += loss.item()

    with torch.no_grad():                                    # a collapse check: do features still differ between images?
        spread = target(img).mean(1).std(0).mean().item()
    print(f'epoch {epoch + 1:2d}  loss {total / len(loader):.4f}  feature spread {spread:.3f}  {time.time() - t0:.0f}s')

print(f'trained encoder, linear probe accuracy: {probe(target):.1%}')
torch.save(target.state_dict(), 'minjepa.pt')
