# Génère le notebook du TP Diffusion latente et génération texte-image (latent_diffusion_tp.ipynb).
import sys
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

cells = []
def md(s): cells.append(new_markdown_cell(s.strip("\n")))
def code(s): cells.append(new_code_cell(s.strip("\n")))

md(r'''
# TP – Diffusion latente et génération texte-image
### De l'autoencodeur au conditionnement par cross-attention avec PyTorch

On construit, brique par brique, un **mini Latent Diffusion Model** texte → image sur Fashion-MNIST (32×32) :
1. un **VAE** $(E,D)$ qui compresse $x$ en un latent $z=E(x)$ de taille $4\times8\times8$ ;
2. un **U-Net** $\epsilon_\theta(z_t,t,c)$ qui débruite les latents, conditionné par **cross-attention** ;
3. l'**encodeur de texte de CLIP** $\tau$, gelé, qui transforme un prompt $y$ en condition $c=\tau(y)$ ;

puis on applique le **Classifier-Free Guidance** et on explore **Stable Diffusion v1.5** avec `diffusers`.

**Plan** : 0. Configuration · 1. Rappels · A. Autoencodeur · B. Encodage du texte · C. U-Net conditionné · D. Entraînement latent · E. Génération texte-image · F. Stable Diffusion · Questions · Discussion.
''')

md(r'''
## 0. Configuration
Même logique de device que dans les TP précédents (`mps`, sinon `cuda`, sinon `cpu`), en **float32** partout (la fiche le recommande sur mps en cas d'images noires ou de NaN). Les modèles entraînés sont mis en cache dans le dossier de sorties : une réexécution recharge les poids au lieu de réentraîner.
''')

code(r'''
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import math, time, json, zlib, platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

SEED = 0
torch.manual_seed(SEED); np.random.seed(SEED)

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

OUT = Path(os.environ.get("LDM_OUT", "outputs_latent")); OUT.mkdir(parents=True, exist_ok=True)
FMNIST_ROOT = Path(os.environ.get("FMNIST_ROOT", "outputs/data"))
try:
    import psutil
    _phys = psutil.cpu_count(logical=False) or os.cpu_count()
except Exception:
    _phys = os.cpu_count()
N_THREADS = int(os.environ.get("DDPM_THREADS", "0") or 0) or max(1, min(6, _phys))
if device.type == "cpu":
    torch.set_num_threads(N_THREADS)

GPU = device.type in ("cuda", "mps")
VAE_EPOCHS = int(os.environ.get("LDM_VAE_EPOCHS", "0") or 0) or (10 if GPU else 3)
LDM_STEPS = int(os.environ.get("LDM_STEPS", "0") or 0) or (20000 if GPU else 3000)
N_PER_CLASS = int(os.environ.get("LDM_N_PER_CLASS", "50"))
RUN_SD = os.environ.get("LDM_SKIP_SD", "0") != "1"
SD_SIZE = int(os.environ.get("LDM_SD_SIZE", "512"))
FAKE_TEXT = os.environ.get("LDM_FAKE_TEXT", "0") == "1"      # tests uniquement (pas de téléchargement CLIP)
RETRAIN = os.environ.get("LDM_RETRAIN", "0") == "1"

PROGRESS_FILE = OUT / "progress.txt"
PROGRESS_FILE.write_text("", encoding="utf-8")
def log_progress(msg):
    with open(PROGRESS_FILE, "a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S") + "  " + msg + "\n")

def sync():
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()

print(f"{platform.system()} | PyTorch {torch.__version__} | device {device} | threads {torch.get_num_threads()}")
print(f"VAE : {VAE_EPOCHS} époques | LDM : {LDM_STEPS} itérations | {N_PER_CLASS} images/classe pour l'évaluation")
print(f"Partie F (Stable Diffusion) : {'oui, ' + str(SD_SIZE) + 'x' + str(SD_SIZE) if RUN_SD else 'désactivée'}")
log_progress(f"Démarrage | device={device} | threads={torch.get_num_threads()}")
''')

md(r'''
## 1. Rappels mathématiques

**VAE.** $q_\phi(z\mid x)=\mathcal N(\mu_\phi(x),\operatorname{diag}\sigma_\phi^2(x))$, reparamétrisation $z=\mu_\phi+\sigma_\phi\odot\epsilon$,
$$L_{VAE}=\|x-D(z)\|_2^2+\lambda_{KL}\,D_{KL}\big(q_\phi(z\mid x)\,\|\,\mathcal N(0,I)\big),\qquad \lambda_{KL}\text{ petit}.$$

**Diffusion latente.** $z_0=\gamma E(x)$ avec $\gamma=1/\operatorname{std}(E(x))$ ; $z_t=\sqrt{\bar\alpha_t}z_0+\sqrt{1-\bar\alpha_t}\epsilon$ ;
$L_{LDM}=\mathbb E\|\epsilon-\epsilon_\theta(z_t,t,\tau(y))\|_2^2$ ; décodage $\hat x=D(\hat z_0/\gamma)$.

**Cross-attention.** $Q=W_Qh$ (image), $K=W_Kc$, $V=W_Vc$ (texte), $\operatorname{Att}(Q,K,V)=\operatorname{softmax}\!\big(QK^\top/\sqrt d\big)V$.

**Classifier-Free Guidance.** À l'entraînement, le texte est remplacé par $\varnothing$ avec une probabilité de 10 %. Au sampling :
$$\hat\epsilon=\epsilon_\theta(z_t,t,\varnothing)+s\,\big[\epsilon_\theta(z_t,t,c)-\epsilon_\theta(z_t,t,\varnothing)\big].$$
$s=0$ : non conditionnel ; $s=1$ : conditionnel simple ; $s>1$ : renforce le respect du prompt.
''')

md(r'''
## Partie A – Autoencodeur

### A.1 Fashion-MNIST en 32×32, dans $[-1,1]$
''')

code(r'''
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

def load_fmnist32(train=True):
    test_npz = os.environ.get("LDM_TEST_NPZ")
    if test_npz:
        d = np.load(test_npz)
        X, y = torch.from_numpy(d["X"].astype(np.float32)), torch.from_numpy(d["y"].astype(np.int64))
    else:
        from torchvision import datasets
        ds = datasets.FashionMNIST(root=str(FMNIST_ROOT), train=train, download=True)
        X = ds.data.float()[:, None] / 255.0
        y = ds.targets.long()
    X = F.interpolate(X, size=(32, 32), mode="bilinear", align_corners=False).clamp(0, 1)
    return X * 2 - 1, y

X_train, y_train = load_fmnist32(True)
X_test, y_test = load_fmnist32(False)
print("train", tuple(X_train.shape), "| test", tuple(X_test.shape), f"| min {X_train.min():.2f} max {X_train.max():.2f}")


def to_img(x):
    return ((x.detach().float().clamp(-1, 1) + 1) / 2).cpu()


def show_rows(rows, labels, title, fname, size=0.9):
    ncol = rows[0].size(0)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(ncol * size + 1.8, len(rows) * size + 0.5))
    axes = np.array(axes).reshape(len(rows), ncol)
    for i, (x, lab) in enumerate(zip(rows, labels)):
        x = to_img(x)
        for j in range(ncol):
            axes[i, j].imshow(x[j, 0], cmap="gray", vmin=0, vmax=1)
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
        axes[i, 0].set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=8)
    fig.suptitle(title)
    plt.tight_layout()
    fig.savefig(OUT / fname, dpi=110)
    plt.show()


show_rows([X_train[(y_train == k).nonzero()[:8, 0]] for k in range(10)], CLASSES,
          "Fashion-MNIST redimensionné en 32×32", "A_donnees.png")
''')

md(r'''
### A.2 VAE convolutionnel, latent $4\times8\times8$, $\lambda_{KL}=10^{-6}$
Encodeur : 32×32 → 16×16 → 8×8 (convolutions à pas 2, GroupNorm, SiLU), puis une couche qui donne $\mu$ et $\log\sigma^2$ (4 canaux chacun). Le décodeur est symétrique, avec une sortie `tanh` dans $[-1,1]$.
''')

code(r'''
def gn(c):
    return nn.GroupNorm(8, c)


class VAE(nn.Module):
    def __init__(self, z_ch=4):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 64, 4, 2, 1), gn(64), nn.SiLU(),            # 16x16
            nn.Conv2d(64, 128, 4, 2, 1), gn(128), nn.SiLU(),          # 8x8
            nn.Conv2d(128, 128, 3, padding=1), gn(128), nn.SiLU(),
            nn.Conv2d(128, 2 * z_ch, 1))
        self.dec = nn.Sequential(
            nn.Conv2d(z_ch, 128, 3, padding=1), gn(128), nn.SiLU(),
            nn.Conv2d(128, 128, 3, padding=1), gn(128), nn.SiLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), gn(64), nn.SiLU(),  # 16x16
            nn.ConvTranspose2d(64, 32, 4, 2, 1), gn(32), nn.SiLU(),   # 32x32
            nn.Conv2d(32, 1, 3, padding=1), nn.Tanh())

    def encode(self, x):
        mu, logvar = self.enc(x).chunk(2, dim=1)
        return mu, logvar.clamp(-30, 20)

    def decode(self, z):
        return self.dec(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)       # reparamétrisation
        return self.decode(z), mu, logvar


LAMBDA_KL = 1e-6

def vae_loss(x, x_hat, mu, logvar):
    rec = ((x - x_hat) ** 2).sum(dim=(1, 2, 3)).mean()
    kl = 0.5 * (mu ** 2 + logvar.exp() - 1 - logvar).sum(dim=(1, 2, 3)).mean()
    return rec + LAMBDA_KL * kl, rec, kl


vae = VAE().to(device)
vae_path = OUT / "vae.pt"
vae_hist = []
if vae_path.exists() and not RETRAIN:
    vae.load_state_dict(torch.load(vae_path, map_location=device))
    if (OUT / "vae_hist.json").exists():
        vae_hist = json.load(open(OUT / "vae_hist.json"))
    print("VAE rechargé.")
else:
    torch.manual_seed(SEED)
    opt = torch.optim.Adam(vae.parameters(), lr=1e-3)
    t0 = time.time()
    for epoch in range(VAE_EPOCHS):
        perm = torch.randperm(X_train.size(0))
        for i in range(0, X_train.size(0), 128):
            x = X_train[perm[i:i + 128]].to(device)
            x_hat, mu, logvar = vae(x)
            loss, rec, kl = vae_loss(x, x_hat, mu, logvar)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            vae_hist.append([loss.item(), rec.item(), kl.item()])
        log_progress(f"[A VAE] époque {epoch + 1}/{VAE_EPOCHS}  rec {np.mean([h[1] for h in vae_hist[-200:]]):.2f}  ({(time.time() - t0) / 60:.1f} min)")
    torch.save(vae.state_dict(), vae_path)
    json.dump(vae_hist, open(OUT / "vae_hist.json", "w"))
vae.eval()
for p in vae.parameters():
    p.requires_grad_(False)                       # A.4 : VAE gelé
print(f"Paramètres du VAE : {sum(p.numel() for p in vae.parameters()):,}")

if vae_hist:
    h = np.array(vae_hist)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    w = min(50, len(h))
    for ax, k, name in ((axes[0], 1, "reconstruction ||x - D(z)||² (somme sur l'image)"), (axes[1], 2, "KL (somme sur le latent)")):
        ax.plot(h[:, k], alpha=.25); ax.plot(np.arange(w - 1, len(h)), np.convolve(h[:, k], np.ones(w) / w, mode="valid"))
        ax.set_title(name); ax.set_xlabel("itération"); ax.set_yscale("log"); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(OUT / "A_vae_loss.png", dpi=110); plt.show()
''')

md(r'''
### A.3 Reconstructions, facteur de compression et PSNR
''')

code(r'''
with torch.no_grad():
    xt = X_test[:2000].to(device)
    mu, _ = vae.encode(xt)
    rec = vae.decode(mu)
    mse01 = (((rec + 1) / 2 - (xt + 1) / 2) ** 2).mean(dim=(1, 2, 3))
    psnr = (10 * torch.log10(1 / mse01)).mean().item()

n_pix, n_lat = 1 * 32 * 32, 4 * 8 * 8
print(f"Image : 1x32x32 = {n_pix} valeurs | latent : 4x8x8 = {n_lat} valeurs -> facteur de compression x{n_pix / n_lat:.0f} (spatial : x{(32 * 32) // (8 * 8)})")
print(f"PSNR moyen de reconstruction sur 2000 images de test : {psnr:.2f} dB")
show_rows([xt[:10], rec[:10]], ["original", "VAE"], f"Reconstructions du VAE (PSNR {psnr:.1f} dB)", "A_reconstructions.png")
''')

md(r'''
### A.4 VAE gelé, facteur $\gamma$ et pré-calcul des latents
On encode tout le jeu d'entraînement (moyenne $\mu_\phi(x)$, sans tirage aléatoire), puis $\gamma=1/\operatorname{std}(E(x))$, de sorte que les latents aient une variance d'ordre 1, comme le bruit $\epsilon$.
''')

code(r'''
with torch.no_grad():
    lat = torch.cat([vae.encode(X_train[i:i + 1000].to(device))[0] for i in range(0, X_train.size(0), 1000)])
raw_std = lat.std().item()
gamma = 1.0 / raw_std
Z_train = (lat * gamma).contiguous()
print(f"std brute des latents = {raw_std:.4f} -> gamma = {gamma:.4f}")
print(f"Après normalisation : moyenne {Z_train.mean():.3f}, std {Z_train.std():.3f}, std par canal {Z_train.std(dim=(0, 2, 3)).cpu().numpy().round(3)}")
print(f"Avec le facteur 0.18215 de Stable Diffusion, la std serait {raw_std * 0.18215:.4f} (au lieu de 1) : facteur inadapté à ce VAE.")
torch.save({"gamma": gamma}, OUT / "gamma.pt")
log_progress(f"Partie A terminée (PSNR {psnr:.1f} dB, gamma {gamma:.3f})")
''')

md(r'''
## Partie B – Encodage du texte avec CLIP (gelé)
Chaque classe reçoit plusieurs descriptions. À l'entraînement, on tire au hasard l'une d'elles à chaque itération : le modèle apprend la classe plutôt qu'une phrase précise.
''')

code(r'''
NAMES = ["t-shirt", "pair of trousers", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle boot"]
TEMPLATES = ["a photo of a {}", "a grayscale image of a {}", "a picture of a {}",
             "a black and white photo of a {}", "a low resolution photo of a {}"]
PROMPTS = [[t.format(n) for t in TEMPLATES] for n in NAMES]
print("Exemples :", PROMPTS[7][0], "|", PROMPTS[8][1], "|", PROMPTS[0][4])

if FAKE_TEXT:
    # Mode test uniquement : embeddings aléatoires déterministes, pas de téléchargement.
    print("ATTENTION : encodeur de texte factice (mode test).")
    tokenizer = text_encoder = None
    @torch.no_grad()
    def encode_text(prompts):
        out = []
        for p in prompts:
            g = torch.Generator().manual_seed(zlib.crc32(p.encode("utf-8")))
            out.append(torch.randn(77, 512, generator=g))
        return torch.stack(out).to(device)
    @torch.no_grad()
    def pooled_text(prompts):
        return encode_text(prompts)[:, 0]
else:
    from transformers import CLIPTokenizer, CLIPTextModel
    name = "openai/clip-vit-base-patch32"
    tokenizer = CLIPTokenizer.from_pretrained(name)
    text_encoder = CLIPTextModel.from_pretrained(name).to(device).eval()
    for p in text_encoder.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def encode_text(prompts):
        tok = tokenizer(prompts, padding="max_length", max_length=77,
                        truncation=True, return_tensors="pt").to(device)
        return text_encoder(**tok).last_hidden_state            # [B, 77, 512]

    @torch.no_grad()
    def pooled_text(prompts):
        tok = tokenizer(prompts, padding="max_length", max_length=77, truncation=True, return_tensors="pt").to(device)
        return text_encoder(**tok).pooler_output                # [B, 512]

TEXT_CACHE = torch.stack([encode_text(p) for p in PROMPTS])      # [10, 5, 77, 512]
NULL_EMB = encode_text([""])                                     # [1, 77, 512]
torch.save({"text": TEXT_CACHE.cpu(), "null": NULL_EMB.cpu()}, OUT / "text_cache.pt")
print("Cache des embeddings :", tuple(TEXT_CACHE.shape), "| chaîne vide :", tuple(NULL_EMB.shape))

with torch.no_grad():
    pe = F.normalize(pooled_text([p[0] for p in PROMPTS]), dim=1)
sim = (pe @ pe.T).cpu().numpy()
plt.figure(figsize=(6.5, 5.5))
plt.imshow(sim, cmap="viridis"); plt.colorbar(label="similarité cosinus")
plt.xticks(range(10), NAMES, rotation=60, ha="right"); plt.yticks(range(10), NAMES)
plt.title("CLIP : similarité entre les prompts « a photo of a … »")
plt.tight_layout(); plt.savefig(OUT / "B_similarite_clip.png", dpi=110); plt.show()
log_progress("Partie B terminée")
''')

md(r'''
## Partie C – U-Net conditionné par cross-attention
U-Net sur les latents $4\times8\times8$ : blocs résiduels (GroupNorm, SiLU, embedding du temps), avec un bloc de **cross-attention** après chaque bloc résiduel, aux résolutions **8×8 et 4×4**. Les requêtes viennent de l'image, les clés et valeurs des 77 jetons CLIP (dimension 512), projetées par `nn.MultiheadAttention` (`kdim=vdim=512`).
''')

code(r'''
class CrossAttention(nn.Module):
    def __init__(self, channels, context_dim=512, heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.attn = nn.MultiheadAttention(channels, heads,
                                          kdim=context_dim, vdim=context_dim, batch_first=True)
        self.last_shapes = None
        self.record = False

    def forward(self, h, context):
        B, C, H, W = h.shape
        q = self.norm(h).flatten(2).transpose(1, 2)                 # [B, HW, C]
        out, weights = self.attn(q, context, context, need_weights=self.record, average_attn_weights=False)
        if self.record:                                             # diagnostic des dimensions (question 3)
            self.last_shapes = {"h": (B, C, H, W), "Q (entrée)": tuple(q.shape), "K,V (entrée)": tuple(context.shape),
                                "attention [B, têtes, HW, jetons]": tuple(weights.shape), "sortie": tuple(out.shape)}
        out = out.transpose(1, 2).reshape(B, C, H, W)                # retour en [B, C, H, W]
        return h + out                                              # connexion résiduelle


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half - 1))
        args = t.float()[:, None] * freqs[None, :]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, t_dim):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(8, in_ch), nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.t_proj = nn.Linear(t_dim, out_ch)
        self.norm2, self.conv2 = nn.GroupNorm(8, out_ch), nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, te):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.t_proj(F.silu(te))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class CondUNet(nn.Module):
    def __init__(self, z_ch=4, c1=64, c2=128, t_dim=256, context_dim=512):
        super().__init__()
        self.time_mlp = nn.Sequential(SinusoidalPosEmb(c1), nn.Linear(c1, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.inc = nn.Conv2d(z_ch, c1, 3, padding=1)
        self.down1, self.att_d1 = ResBlock(c1, c1, t_dim), CrossAttention(c1, context_dim)   # 8x8
        self.ds = nn.Conv2d(c1, c1, 4, 2, 1)                                                  # -> 4x4
        self.down2, self.att_d2 = ResBlock(c1, c2, t_dim), CrossAttention(c2, context_dim)   # 4x4
        self.mid1, self.att_m = ResBlock(c2, c2, t_dim), CrossAttention(c2, context_dim)
        self.mid2 = ResBlock(c2, c2, t_dim)
        self.up2, self.att_u2 = ResBlock(c2 + c2, c2, t_dim), CrossAttention(c2, context_dim)  # 4x4
        self.us = nn.ConvTranspose2d(c2, c1, 4, 2, 1)                                          # -> 8x8
        self.up1, self.att_u1 = ResBlock(c1 + c1, c1, t_dim), CrossAttention(c1, context_dim)  # 8x8
        self.out = nn.Sequential(nn.GroupNorm(8, c1), nn.SiLU(), nn.Conv2d(c1, z_ch, 3, padding=1))

    def forward(self, z, t, context):
        te = self.time_mlp(t)
        x = self.inc(z)
        h1 = self.att_d1(self.down1(x, te), context)
        h2 = self.att_d2(self.down2(self.ds(h1), te), context)
        m = self.mid2(self.att_m(self.mid1(h2, te), context), te)
        u2 = self.att_u2(self.up2(torch.cat([m, h2], 1), te), context)
        u1 = self.att_u1(self.up1(torch.cat([self.us(u2), h1], 1), te), context)
        return self.out(u1)


ldm = CondUNet().to(device)
for m in ldm.modules():
    if isinstance(m, CrossAttention):
        m.record = True
with torch.no_grad():
    _o = ldm(Z_train[:2], torch.tensor([10, 500], device=device), TEXT_CACHE[0, :2])
print("Sortie :", tuple(_o.shape), "| paramètres du U-Net :", f"{sum(p.numel() for p in ldm.parameters()):,}")
print("\nDimensions observées dans la cross-attention (question 3) :")
for nm in ("att_d1", "att_d2"):
    print(f"  {nm} ->", getattr(ldm, nm).last_shapes)
for m in ldm.modules():
    if isinstance(m, CrossAttention):
        m.record = False
''')

md(r'''
## Partie D – Entraînement latent conditionnel
À chaque itération : (1) mini-batch de latents $z_0$ et de leurs embeddings (une des 5 descriptions de la classe, tirée au hasard) ; (2) remplacement de $c$ par $\tau(\varnothing)$ avec une probabilité de 0,1 ; (3) $t$, $\epsilon$, puis $z_t$ ; (4) MSE sur le bruit ; (5) sauvegarde régulière des poids et d'une grille d'échantillons.
Calendrier : $T=1000$, $\beta$ linéaire de $10^{-4}$ à $0.02$ (donc $\bar\alpha_T\approx4\cdot10^{-5}$, un vrai bruit pur). Pour le sampling, on utilise une moyenne mobile exponentielle (EMA) des poids.
''')

code(r'''
T = 1000
betas = torch.linspace(1e-4, 0.02, T, device=device)
alpha_bar = torch.cumprod(1 - betas, dim=0)

ema = CondUNet().to(device)
ema.load_state_dict(ldm.state_dict())
for p in ema.parameters():
    p.requires_grad_(False)


@torch.no_grad()
def generate_emb(c, c_null, alpha_bar, steps=50, s=3.0, net=None, seed=None):
    """DDIM (eta=0) avec CFG, à partir d'embeddings déjà calculés."""
    net = net or ema
    net.eval()
    B = c.size(0)
    g = torch.Generator(device="cpu").manual_seed(seed) if seed is not None else None
    z = torch.randn(B, 4, 8, 8, generator=g).to(device)
    times = torch.linspace(len(alpha_bar) - 1, 0, steps).long().tolist()
    for t, t_prev in zip(times, times[1:] + [-1]):
        tt = torch.full((2 * B,), t, device=device, dtype=torch.long)
        eps_u, eps_c = net(torch.cat([z, z]), tt, torch.cat([c_null, c])).chunk(2)   # 2 évaluations par pas
        eps = eps_u + s * (eps_c - eps_u)                                            # CFG
        a_t = alpha_bar[t]
        a_p = alpha_bar[t_prev] if t_prev >= 0 else torch.ones_like(a_t)
        z0_hat = (z - torch.sqrt(1 - a_t) * eps) / torch.sqrt(a_t)
        z = torch.sqrt(a_p) * z0_hat + torch.sqrt(1 - a_p) * eps                     # pas DDIM
    return vae.decode(z / gamma).clamp(-1, 1)


@torch.no_grad()
def generate(prompts, alpha_bar, steps=50, s=3.0):
    B = len(prompts)
    c = encode_text(prompts)
    c_null = encode_text([""] * B)
    return generate_emb(c, c_null, alpha_bar, steps, s)


def class_grid(step_label, s=3.0):
    c = TEXT_CACHE[:, 0].repeat_interleave(4, 0)
    x = generate_emb(c, NULL_EMB.expand(c.size(0), -1, -1), alpha_bar, steps=25, s=s, seed=0)
    show_rows([x[4 * k:4 * k + 4] for k in range(10)], NAMES, f"Échantillons, {step_label}, s={s}", f"D_grille_{step_label}.png", size=0.7)


ldm_path = OUT / "ldm_ema.pt"
ldm_losses = []
if ldm_path.exists() and not RETRAIN:
    ema.load_state_dict(torch.load(ldm_path, map_location=device))
    if (OUT / "ldm_losses.json").exists():
        ldm_losses = json.load(open(OUT / "ldm_losses.json"))
    print("U-Net latent (EMA) rechargé.")
    log_progress("[D] U-Net latent rechargé")
else:
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(ldm.parameters(), lr=2e-4)
    y_dev = y_train.to(device)
    save_every = max(1, LDM_STEPS // 4)
    t0 = time.time()
    for step in range(1, LDM_STEPS + 1):
        idx = torch.randint(0, Z_train.size(0), (128,), device=device)
        z0, y = Z_train[idx], y_dev[idx]                                         # 1
        c = TEXT_CACHE[y, torch.randint(0, len(TEMPLATES), (128,), device=device)]
        drop = torch.rand(128, device=device) < 0.1                              # 2
        c = torch.where(drop[:, None, None], NULL_EMB.expand_as(c), c)
        t = torch.randint(0, T, (128,), device=device)                           # 3
        eps = torch.randn_like(z0)
        a = alpha_bar[t].view(-1, 1, 1, 1)
        zt = a.sqrt() * z0 + (1 - a).sqrt() * eps
        loss = F.mse_loss(ldm(zt, t, c), eps)                                    # 4
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        with torch.no_grad():
            dec = min(0.999, (1 + step) / (10 + step))
            for pe_, p in zip(ema.parameters(), ldm.parameters()):
                pe_.mul_(dec).add_(p, alpha=1 - dec)
        ldm_losses.append(loss.item())
        if step == 1 or step % 25 == 0:
            el = time.time() - t0
            log_progress(f"[D LDM] {step}/{LDM_STEPS}  loss {np.mean(ldm_losses[-25:]):.4f}  {el / step * 1000:.0f} ms/it  "
                         f"reste ~{el / step * (LDM_STEPS - step) / 60:.1f} min")
        if step % save_every == 0 or step == LDM_STEPS:                          # 5
            torch.save(ema.state_dict(), ldm_path)
            class_grid(f"iteration_{step}")
    json.dump(ldm_losses, open(OUT / "ldm_losses.json", "w"))
    log_progress(f"[D] entraînement terminé en {(time.time() - t0) / 60:.1f} min")
ema.eval()

if ldm_losses:
    w = min(100, len(ldm_losses))
    plt.figure(figsize=(7, 3.8))
    plt.plot(ldm_losses, alpha=.2)
    plt.plot(np.arange(w - 1, len(ldm_losses)), np.convolve(ldm_losses, np.ones(w) / w, mode="valid"))
    plt.yscale("log"); plt.xlabel("itération"); plt.ylabel("MSE sur le bruit")
    plt.title("Entraînement du U-Net latent conditionné"); plt.grid(alpha=.3, which="both")
    plt.tight_layout(); plt.savefig(OUT / "D_loss.png", dpi=110); plt.show()
''')

md(r'''
## Partie E – Génération texte-image

### E.1 Classifieur d'évaluation (Fashion-MNIST 32×32)
Il sert à mesurer la **conformité au prompt** : la proportion d'images générées que le classifieur range dans la classe demandée.
''')

code(r'''
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 8 * 8, 128), nn.ReLU())
        self.head = nn.Linear(128, 10)

    def forward(self, x, return_features=False):
        h = self.features(x)
        return (self.head(h), h) if return_features else self.head(h)


clf = SmallCNN().to(device)
clf_path = OUT / "classifier32.pt"
if clf_path.exists() and not RETRAIN:
    clf.load_state_dict(torch.load(clf_path, map_location=device))
else:
    torch.manual_seed(SEED)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    for epoch in range(2):
        perm = torch.randperm(X_train.size(0))
        for i in range(0, X_train.size(0), 256):
            idx = perm[i:i + 256]
            loss = F.cross_entropy(clf(X_train[idx].to(device)), y_train[idx].to(device))
            opt.zero_grad(); loss.backward(); opt.step()
    torch.save(clf.state_dict(), clf_path)
clf.eval()
with torch.no_grad():
    acc = (torch.cat([clf(X_test[i:i + 1000].to(device)).argmax(1).cpu() for i in range(0, X_test.size(0), 1000)]) == y_test).float().mean().item()
print(f"Précision du classifieur sur le test réel : {acc:.3f}")


@torch.no_grad()
def judge(x, target):
    logits, h = clf(x.to(device), return_features=True)
    p = F.softmax(logits, 1).cpu()
    target = torch.as_tensor(target)
    return (p.argmax(1) == target).float(), p.max(1).values, h.cpu()


def intra_class_diversity(h, labels):
    vals = []
    for k in labels.unique():
        hk = h[labels == k]
        if len(hk) > 1:
            vals.append(torch.pdist(hk).mean().item())
    return float(np.mean(vals))


with torch.no_grad():
    idx_real = torch.cat([(y_test == k).nonzero()[:N_PER_CLASS, 0] for k in range(10)])
    _, _, h_real = judge(X_test[idx_real], y_test[idx_real])
DIV_REAL = intra_class_diversity(h_real, y_test[idx_real])
log_progress(f"[E] classifieur prêt (précision {acc:.3f})")
''')

md(r'''
### E.2 Effet de l'échelle de guidance $s\in\{0,1,3,7\}$
Pour chaque $s$ : 10 classes × $N$ images, 50 pas DDIM, mêmes graines.
- **conformité** : part des images classées dans la classe demandée ;
- **confiance** : probabilité moyenne du classifieur ;
- **diversité intra-classe** : distance moyenne entre images d'une même classe dans l'espace des caractéristiques du classifieur, rapportée à celle des vraies images (1 = autant de variété que les vraies images).
''')

code(r'''
labels_eval = torch.arange(10).repeat_interleave(N_PER_CLASS)
c_eval = TEXT_CACHE[labels_eval.to(device), 0]
res_s, grids_s = [], {}
for s in (0.0, 1.0, 3.0, 7.0):
    t0 = time.time()
    xs = torch.cat([generate_emb(c_eval[i:i + 250], NULL_EMB.expand(min(250, c_eval.size(0) - i), -1, -1),
                                 alpha_bar, steps=50, s=s, seed=1000 + i)
                    for i in range(0, c_eval.size(0), 250)])
    sync(); dt = time.time() - t0
    ok, conf, h = judge(xs, labels_eval)
    res_s.append({"s": s, "conformité au prompt": ok.mean().item(), "confiance moyenne": conf.mean().item(),
                  "diversité intra-classe (/ réel)": intra_class_diversity(h, labels_eval) / DIV_REAL,
                  f"temps ({len(xs)} images, s)": dt})
    grids_s[s] = xs.view(10, N_PER_CLASS, 1, 32, 32)[:, :8]
    log_progress(f"[E] s={s} conformité {ok.mean().item():.3f} ({dt:.0f}s)")
    if s == 3.0:
        per_class = ok.view(10, N_PER_CLASS).mean(1).numpy()
dfS = pd.DataFrame(res_s)
dfS.to_csv(OUT / "E_guidance.csv", index=False)
print(f"Référence : conformité du classifieur sur de vraies images = {acc:.3f} (chance = 0.10)")
display(dfS.style.format(precision=3))

for s, g in grids_s.items():
    show_rows([g[k] for k in range(10)], NAMES, f"Prompt « a photo of a … », s = {s:g}", f"E_grille_s{s:g}.png", size=0.7)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].plot(dfS["s"], dfS["conformité au prompt"], marker="o", label="conformité")
axes[0].plot(dfS["s"], dfS["confiance moyenne"], marker="s", label="confiance")
axes[0].axhline(0.1, ls=":", color="gray", label="hasard"); axes[0].set_xlabel("s"); axes[0].legend(); axes[0].grid(alpha=.3)
axes[0].set_title("Alignement au texte")
axes[1].plot(dfS["s"], dfS["diversité intra-classe (/ réel)"], marker="o", color="tab:green")
axes[1].axhline(1.0, ls=":", color="gray", label="vraies images"); axes[1].set_xlabel("s"); axes[1].legend(); axes[1].grid(alpha=.3)
axes[1].set_title("Diversité intra-classe")
plt.tight_layout(); plt.savefig(OUT / "E_guidance_courbes.png", dpi=110); plt.show()

print("Conformité par classe à s=3 :")
display(pd.DataFrame({"classe": NAMES, "conformité": per_class}).set_index("classe").T.style.format(precision=2))
''')

md(r'''
### E.3 Prompts nouveaux et autres langues
Le modèle n'a vu que les 5 gabarits anglais. On teste, à $s=3$ :
- une **formulation anglaise inédite** (« a stylish {} for sale ») ;
- le **français** et l'**arabe**.

CLIP a été entraîné principalement sur des légendes en anglais, et son tokenizer découpe l'arabe en nombreux fragments d'octets. On s'attend donc à une forte baisse de la conformité en arabe. Ce point sert à la question 6.
''')

code(r'''
LANG_PROMPTS = {
    "anglais (gabarit vu)": [PROMPTS[k][0] for k in range(10)],
    "anglais (formulation inédite)": [f"a stylish {n} for sale" for n in NAMES],
    "français": ["une photo d'un t-shirt", "une photo d'un pantalon", "une photo d'un pull", "une photo d'une robe",
                 "une photo d'un manteau", "une photo d'une sandale", "une photo d'une chemise", "une photo d'une basket",
                 "une photo d'un sac", "une photo d'une bottine"],
    "arabe": ["صورة قميص قصير الأكمام", "صورة بنطال", "صورة كنزة", "صورة فستان", "صورة معطف",
              "صورة صندل", "صورة قميص", "صورة حذاء رياضي", "صورة حقيبة", "صورة جزمة قصيرة"],
}
n_l = max(10, N_PER_CLASS // 2)
lab_l = torch.arange(10).repeat_interleave(n_l)
res_lang, rows_lang = [], []
for lang, prompts in LANG_PROMPTS.items():
    emb = encode_text(prompts)                                   # [10, 77, 512]
    c = emb[lab_l.to(device)]
    xs = generate_emb(c, NULL_EMB.expand(c.size(0), -1, -1), alpha_bar, steps=50, s=3.0, seed=7)
    ok, conf, _ = judge(xs, lab_l)
    n_tok = (len(tokenizer(prompts[7]).input_ids) if tokenizer is not None else None)
    res_lang.append({"langue / formulation": lang, "exemple (sneaker)": prompts[7], "jetons CLIP (sneaker)": n_tok,
                     "conformité": ok.mean().item(), "confiance": conf.mean().item()})
    rows_lang.append(xs.view(10, n_l, 1, 32, 32)[:, 0])
dfL = pd.DataFrame(res_lang)
dfL.to_csv(OUT / "E_langues.csv", index=False)
display(dfL)
fig, axes = plt.subplots(len(rows_lang), 10, figsize=(10 * 0.8 + 2.4, len(rows_lang) * 0.8 + 0.8))
for i, (r, lang) in enumerate(zip(rows_lang, LANG_PROMPTS)):
    for j in range(10):
        axes[i, j].imshow(to_img(r[j])[0], cmap="gray", vmin=0, vmax=1); axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
        if i == 0:
            axes[i, j].set_title(NAMES[j], fontsize=7)
    axes[i, 0].set_ylabel(lang, rotation=0, ha="right", va="center", fontsize=8)
fig.suptitle("Même classe demandée dans différentes langues (s = 3)")
plt.tight_layout(); plt.savefig(OUT / "E_langues.png", dpi=110); plt.show()
log_progress("Partie E terminée")
''')

md(r'''
## Partie F – Exploration d'un modèle pré-entraîné : Stable Diffusion v1.5
Téléchargement de plusieurs gigaoctets au premier lancement (poids en demi-précision, convertis en float32 pour le calcul). Sur CPU, chaque image $512\times512$ prend plusieurs minutes. Le nombre d'images est donc limité à l'essentiel : chaque facteur (graine, étapes, guidance, prompt négatif, langue) est varié **séparément** autour d'une configuration de base.
''')

code(r'''
sd_rows, sd_images = [], []
if RUN_SD:
    from diffusers import StableDiffusionPipeline, DDIMScheduler
    model_id = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    t0 = time.time()
    try:
        pipe = StableDiffusionPipeline.from_pretrained(model_id, variant="fp16", torch_dtype=torch.float32)
    except Exception as e:
        print("Variante fp16 indisponible, téléchargement des poids float32 :", type(e).__name__)
        pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float32)
    pipe = pipe.to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.enable_attention_slicing()
    pipe.set_progress_bar_config(disable=True)
    log_progress(f"[F] Stable Diffusion chargé en {(time.time() - t0) / 60:.1f} min")

    # F.1 Dimensions
    tok = pipe.tokenizer(["a watercolor painting of a Moroccan medina"], padding="max_length",
                         max_length=pipe.tokenizer.model_max_length, return_tensors="pt")
    with torch.no_grad():
        emb_sd = pipe.text_encoder(tok.input_ids.to(device))[0]
    lat_shape = (1, pipe.unet.config.in_channels, SD_SIZE // pipe.vae_scale_factor, SD_SIZE // pipe.vae_scale_factor)
    print(f"Embeddings textuels SD : {tuple(emb_sd.shape)}  (77 jetons x 768, CLIP ViT-L/14)")
    print(f"Latents SD pour {SD_SIZE}x{SD_SIZE} : {lat_shape}  -> facteur spatial {pipe.vae_scale_factor}, "
          f"compression x{3 * SD_SIZE * SD_SIZE / np.prod(lat_shape):.0f}")
    print(f"Facteur de normalisation des latents du VAE de SD : {pipe.vae.config.scaling_factor}")
    print(f"Paramètres : U-Net {sum(p.numel() for p in pipe.unet.parameters()) / 1e6:.0f} M | "
          f"VAE {sum(p.numel() for p in pipe.vae.parameters()) / 1e6:.0f} M | "
          f"texte {sum(p.numel() for p in pipe.text_encoder.parameters()) / 1e6:.0f} M")

    BASE = dict(prompt="a watercolor painting of a Moroccan medina", seed=42, steps=30, guidance=7.5, negative=None)
    experiments = [("base", {})]
    experiments += [(f"graine {s}", {"seed": s}) for s in (1, 7)]
    experiments += [(f"{n} étapes", {"steps": n}) for n in (10, 50)]
    experiments += [(f"guidance {g}", {"guidance": g}) for g in (1.0, 15.0)]
    experiments += [("prompt négatif", {"negative": "people, text, blurry, low quality"})]
    experiments += [("français", {"prompt": "une peinture à l'aquarelle d'une médina marocaine"}),
                    ("arabe", {"prompt": "لوحة بالألوان المائية لمدينة عتيقة مغربية"})]
    for label, change in experiments:
        cfg = {**BASE, **change}
        t0 = time.time()
        res = pipe(cfg["prompt"], height=SD_SIZE, width=SD_SIZE, num_inference_steps=cfg["steps"],
                   guidance_scale=cfg["guidance"], negative_prompt=cfg["negative"],
                   generator=torch.Generator("cpu").manual_seed(cfg["seed"]))
        dt = time.time() - t0
        img = res.images[0]
        flagged = bool(res.nsfw_content_detected[0]) if getattr(res, "nsfw_content_detected", None) else False
        fname = f"F_{label.replace(' ', '_')}.png"
        img.save(OUT / fname)
        n_tok = len(pipe.tokenizer(cfg["prompt"]).input_ids)
        sd_rows.append({"variante": label, "prompt": cfg["prompt"], "graine": cfg["seed"], "étapes": cfg["steps"],
                        "guidance": cfg["guidance"], "prompt négatif": cfg["negative"] or "–", "jetons": n_tok,
                        "NFE U-Net": cfg["steps"] * (2 if cfg["guidance"] > 1 else 1), "temps (s)": round(dt, 1),
                        "filtré": flagged})
        sd_images.append((label, img))
        log_progress(f"[F] {label} : {dt:.0f}s")
    dfF = pd.DataFrame(sd_rows)
    dfF.to_csv(OUT / "F_stable_diffusion.csv", index=False)
    display(dfF)
    ncol = 5
    nrow = math.ceil(len(sd_images) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 3.2, nrow * 3.5))
    for ax in np.array(axes).reshape(-1):
        ax.axis("off")
    for ax, (label, img) in zip(np.array(axes).reshape(-1), sd_images):
        ax.imshow(img); ax.set_title(label, fontsize=10)
    fig.suptitle("Stable Diffusion v1.5 : un facteur varié à la fois (base : graine 42, 30 étapes, guidance 7.5)")
    plt.tight_layout(); plt.savefig(OUT / "F_comparaison.png", dpi=100); plt.show()
    log_progress("Partie F terminée")
else:
    print("Partie F désactivée (LDM_SKIP_SD=1).")
''')

md(r'''
## Questions d'analyse

**1. Pourquoi la diffusion latente est-elle moins coûteuse ? Quelle information peut être perdue ?**
Le U-Net travaille sur $4\times8\times8=256$ valeurs au lieu de $32\times32=1024$ pixels ici. Pour Stable Diffusion, c'est $4\times64\times64$ au lieu de $3\times512\times512$, soit **48 fois moins**. Le coût des convolutions est proportionnel au nombre de positions, et celui de l'attention à leur carré : à chaque pas, et sur des dizaines de pas, le gain est énorme. Le VAE n'est appelé qu'**une fois**, au décodage final. En contrepartie, le VAE est une compression avec perte : les **détails fins et hautes fréquences** (textures, petits motifs, texte dans l'image, contours nets) peuvent disparaître. La qualité maximale du LDM est bornée par celle de la reconstruction du VAE (PSNR mesuré en A.3).

**2. Pourquoi normaliser les latents ? Peut-on réutiliser le facteur 0,18215 de Stable Diffusion ?**
Le processus de diffusion suppose des données de variance d'ordre 1. Ainsi, $z_t=\sqrt{\bar\alpha_t}z_0+\sqrt{1-\bar\alpha_t}\epsilon$ mélange signal et bruit à la même échelle, et $z_T$ est bien proche de $\mathcal N(0,I)$. Avec $\lambda_{KL}$ très petit, rien ne fixe l'échelle des latents du VAE : elle est arbitraire. Si elle est trop grande, le signal domine encore à $t=T$ et le sampling part d'une loi qui ne correspond pas. Si elle est trop petite, le signal disparaît dès les premiers pas et la plupart des niveaux de bruit sont inutiles. **Le facteur 0,18215 est propre au VAE de Stable Diffusion**, estimé sur ses latents. Il ne vaut rien pour un autre VAE : la cellule A.4 montre qu'avec ce facteur nos latents auraient une variance très éloignée de 1. Il faut recalculer $\gamma$ pour chaque autoencodeur.

**3. Dimensions de Q, K, V et de la matrice d'attention** (avec $B$ = batch, voir la sortie de la partie C) :
- résolution 8×8, $C=64$ canaux : $Q\in\mathbb R^{B\times64\times64}$ (64 positions × 64 canaux) ; $K,V$ entrent en $B\times77\times512$ et sont projetés en $B\times77\times64$ ; avec 4 têtes de dimension $d=16$, la matrice d'attention est $B\times4\times64\times77$ ;
- résolution 4×4, $C=128$ : $Q\in\mathbb R^{B\times16\times128}$, $K,V\to B\times77\times128$, attention $B\times4\times16\times77$ ($d=32$).

Chaque position de l'image distribue son attention sur les 77 jetons du texte.

**4. Pourquoi le CFG double-t-il le nombre d'évaluations du réseau par étape ?**
$\hat\epsilon$ combine deux prédictions **différentes** au même point $(z_t,t)$ : $\epsilon_\theta(z_t,t,\varnothing)$ et $\epsilon_\theta(z_t,t,c)$. Il faut donc deux passages par pas : dans le code, un seul passage sur un batch doublé `torch.cat([z, z])`, ce qui revient au même coût. Pour Stable Diffusion, 30 pas avec guidance correspondent à 60 évaluations du U-Net ; avec `guidance_scale=1`, `diffusers` n'en fait qu'une par pas (voir la colonne NFE du tableau F).

**5. Effet d'un $s$ trop grand.**
On extrapole loin au-delà de la prédiction conditionnelle. Les images deviennent plus « typiques » de la classe, mais **saturées et contrastées**, avec des artefacts, et la **diversité chute** : toutes les images d'un prompt se ressemblent (courbe de diversité de E.2). Au-delà d'un certain point, la qualité visuelle se dégrade, car $\hat\epsilon$ sort de la zone où le réseau a été entraîné. Le gain de conformité plafonne, voire recule.

**6. Limites et biais selon la langue ou le contexte culturel du prompt.**
Voir E.3 et F. CLIP a été entraîné sur des paires image-légende du web, majoritairement **en anglais**. Le français, proche par son alphabet et ses mots apparentés, est encore partiellement compris. L'**arabe** est découpé en nombreux fragments d'octets (colonne « jetons ») et très mal représenté : la conformité s'effondre et l'image ne suit plus le prompt. Pour Stable Diffusion, le prompt « médina marocaine » a toutes les chances de produire une vision **stéréotypée** : imagerie orientaliste de carte postale, couleurs et motifs génériques, absence de la diversité réelle des médinas. C'est le reflet des images les plus fréquentes dans les données d'entraînement plutôt que de la réalité. Ces biais touchent donc à la fois la **qualité de service** selon la langue de l'utilisateur et la **représentation** des cultures.

**7. Pourquoi une image plausible ne suffit-elle pas dans une application médicale ?**
Un modèle génératif optimise la **vraisemblance visuelle**, pas la **vérité clinique**. Une image peut sembler réaliste et pourtant contenir une anatomie incohérente ou des lésions **inventées** (hallucinations). À l'inverse, elle peut avoir **effacé** un détail pathologique fin, précisément le type d'information que la compression du VAE et le sampling tendent à perdre. En médecine, il faut en plus garantir la **fidélité** à un patient réel ou à une distribution clinique validée, une **traçabilité** (marquage des images synthétiques), une validation par des experts et des métriques cliniques, l'**absence de mémorisation** de données de patients, et une évaluation des biais sur les populations sous-représentées. « Ça a l'air vrai » n'est pas un critère de sécurité.
''')

code(r'''
print("=== Synthèse automatique de VOS mesures ===\n")
print(f"VAE : PSNR {psnr:.2f} dB, compression x{n_pix / n_lat:.0f}, gamma = {gamma:.3f} (std brute {raw_std:.3f})")
print(f"U-Net latent : {sum(p.numel() for p in ema.parameters()):,} paramètres, {len(ldm_losses)} itérations"
      + (f", MSE finale {np.mean(ldm_losses[-200:]):.4f}" if ldm_losses else ""))
print("\nGuidance (question 5) :")
for _, r in dfS.iterrows():
    print(f"  s={r['s']:g} : conformité {r['conformité au prompt']:.2f} | diversité intra-classe {r['diversité intra-classe (/ réel)']:.2f} x réel")
best = dfS.loc[dfS["conformité au prompt"].idxmax()]
print(f"  -> meilleure conformité à s={best['s']:g} ; diversité à s=7 vs s=1 : "
      f"{dfS.loc[dfS['s'] == 7.0, 'diversité intra-classe (/ réel)'].iloc[0] / dfS.loc[dfS['s'] == 1.0, 'diversité intra-classe (/ réel)'].iloc[0]:.2f}x")
print("\nLangues (question 6) :")
for _, r in dfL.iterrows():
    print(f"  {r['langue / formulation']:30s} conformité {r['conformité']:.2f}" + (f" | {r['jetons CLIP (sneaker)']} jetons" if r['jetons CLIP (sneaker)'] else ""))
if RUN_SD and sd_rows:
    base_t = dfF.loc[dfF["variante"] == "base", "temps (s)"].iloc[0]
    print(f"\nStable Diffusion : {base_t:.0f} s par image {SD_SIZE}x{SD_SIZE} en 30 étapes sur {device}")
    for _, r in dfF.iterrows():
        print(f"  {r['variante']:15s} {r['NFE U-Net']:3d} NFE  {r['temps (s)']:6.1f} s  ({r['jetons']} jetons)")
''')

md(r'''
## Discussion

**Qualité.** Le mini-LDM produit des vêtements reconnaissables en 32×32, mais un peu flous. Leur qualité est bornée par la reconstruction du VAE (PSNR de A.3) et par la courte durée d'entraînement. Stable Diffusion montre ce que donne la même architecture à grande échelle (≈ 860 M paramètres pour le U-Net, des milliards d'images).

**Alignement au texte.** Sans guidance ($s=0$), la classe générée est aléatoire, et la conformité est proche du hasard (10 %). Avec $s=1$, le texte est pris en compte. Avec $s=3$ à $7$, la conformité augmente encore, au prix de la diversité. La formulation exacte du prompt compte : les gabarits vus à l'entraînement fonctionnent mieux que les phrases inédites. Le conditionnement reste toutefois robuste aux paraphrases anglaises proches, grâce à l'espace sémantique de CLIP.

**Coût de calcul.** L'entraînement du LDM ne porte que sur 256 valeurs par image, d'où un U-Net petit et rapide. Le CFG double le coût du sampling. Sur CPU, Stable Diffusion coûte plusieurs minutes par image : c'est pour cela que la diffusion latente, DDIM (30 pas au lieu de 1000) et le découpage de l'attention (`enable_attention_slicing`, qui réduit la mémoire) sont indispensables.

**Biais observés.** La forte dépendance à l'anglais vient de l'encodeur CLIP (E.3 et F). S'y ajoute le risque de stéréotypes visuels sur les sujets culturels, que l'on voit sur les images de la médina. Les images générées doivent être présentées comme **synthétiques**, et ces modèles ne doivent pas servir sans validation dans des domaines sensibles (question 7).
''')

code(r'''
print(f"Machine : {platform.system()} {platform.release()} | {platform.processor()} | device {device} | {torch.get_num_threads()} threads")
log_progress("Notebook terminé.")
''')

nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "ddpm-venv", "display_name": "Python (TP DDPM .venv)", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
out = sys.argv[1] if len(sys.argv) > 1 else "latent_diffusion_tp.ipynb"
nbformat.write(nb, out)
print("Notebook écrit :", out)