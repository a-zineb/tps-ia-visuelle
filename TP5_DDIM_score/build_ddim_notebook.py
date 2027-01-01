# Génère le notebook du TP DDIM et modèles à base de score (ddim_score_tp.ipynb).
import sys
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

cells = []
def md(s): cells.append(new_markdown_cell(s.strip("\n")))
def code(s): cells.append(new_code_cell(s.strip("\n")))

md(r'''
# TP – DDIM et modèles de diffusion à base de score
### Sampling accéléré, score matching et équations différentielles stochastiques avec PyTorch

Ce TP prolonge le TP DDPM : on **réutilise le U-Net $\epsilon_\theta$ entraîné en DDPM** (sans réentraînement) avec l'échantillonneur DDIM, puis on passe au point de vue **score** : denoising score matching (2D puis images, VE-SDE) et sampling par SDE inverse, ODE de probabilité et prédicteur–correcteur.

**Plan** : 0. Configuration · 1. Rappels · A. Sampling DDIM · B. Déterminisme, interpolation, inversion · C. Du bruit au score (2D) · D. Entraînement VE-SDE · E. Sampling à base de score · Questions d'analyse · Discussion.
''')

md(r'''
## 0. Configuration

On garde la sélection du device du TP précédent (`mps` si disponible, sinon `cuda`, sinon `cpu`) et la normalisation des images dans $[-1,1]$.

**Modèle DDPM réutilisé.** Le TP DDPM a produit trois U-Net. Le modèle principal ici est `T100_scaled` ($T=100$, $\beta$ de $10^{-3}$ à $0.2$), le seul pour lequel $\bar\alpha_T\approx0$, c'est-à-dire pour lequel $x_T$ est vraiment un bruit pur, ce qui est le point de départ de DDIM. Le modèle `T300` ($T=300$, $\beta$ de $10^{-4}$ à $0.02$) sert pour l'inversion à 200 étapes, impossible avec $T=100$.
Conformément à la fiche, **le calendrier $\beta_t$ et $T$ utilisés au sampling sont exactement ceux de l'entraînement** de chaque modèle.
''')

code(r'''
import os, math, time, json, platform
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

DDPM_DIR = Path(os.environ.get("DDPM_OUT", "outputs"))          # poids du TP DDPM
OUT = Path(os.environ.get("DDIM_OUT", "outputs_ddim"))
OUT.mkdir(parents=True, exist_ok=True)

try:
    import psutil
    _phys = psutil.cpu_count(logical=False) or os.cpu_count()
except Exception:
    _phys = os.cpu_count()
N_THREADS = int(os.environ.get("DDPM_THREADS", "0") or 0) or max(1, min(6, _phys))
if device.type == "cpu":
    torch.set_num_threads(N_THREADS)

_default_ve = 8000 if device.type in ("cuda", "mps") else 2000
VE_STEPS = int(os.environ.get("DDIM_VE_STEPS", "0") or 0) or _default_ve   # itérations partie D
N_EVAL = int(os.environ.get("DDIM_N_EVAL", "192"))                         # images par configuration évaluée
RETRAIN_VE = os.environ.get("DDIM_RETRAIN", "0") == "1"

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

print(f"Système : {platform.system()} | PyTorch {torch.__version__} | device : {device} | threads : {torch.get_num_threads()}")
print(f"Poids DDPM : {DDPM_DIR.resolve()} | sorties : {OUT.resolve()}")
print(f"Itérations VE-SDE (partie D) : {VE_STEPS} | images par configuration évaluée : {N_EVAL}")
log_progress(f"Démarrage | device={device} | threads={torch.get_num_threads()}")
''')

md(r'''
## 1. Rappels mathématiques

**Estimation de l'image propre.** De $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\epsilon$ on tire
$$\hat x_0(x_t,t)=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\epsilon_\theta(x_t,t)}{\sqrt{\bar\alpha_t}}.$$

**Transition DDIM** de $t$ vers $s<t$ :
$$x_s=\sqrt{\bar\alpha_s}\,\hat x_0+\sqrt{1-\bar\alpha_s-\sigma_t^2}\;\epsilon_\theta(x_t,t)+\sigma_t z,\qquad
\sigma_t(\eta)=\eta\sqrt{\frac{1-\bar\alpha_s}{1-\bar\alpha_t}}\sqrt{1-\frac{\bar\alpha_t}{\bar\alpha_s}}.$$
$\eta=0$ : déterministe ; $\eta=1$ : stochastique, de type DDPM. Au dernier pas, $\bar\alpha_s=1$.

**Score et bruit.** $\nabla_{x_t}\log q(x_t\mid x_0)=-\epsilon/\sqrt{1-\bar\alpha_t}$, donc $s_\theta(x_t,t)\approx-\epsilon_\theta(x_t,t)/\sqrt{1-\bar\alpha_t}$.

**SDE.** Direct : $dx=f(x,t)\,dt+g(t)\,dw$. Inverse : $dx=[f(x,t)-g(t)^2\nabla_x\log p_t(x)]\,dt+g(t)\,d\bar w$.
ODE de probabilité (mêmes marginales) : $\frac{dx}{dt}=f(x,t)-\frac12g(t)^2\nabla_x\log p_t(x)$.
VP-SDE : $f=-\frac12\beta(t)x$, $g=\sqrt{\beta(t)}$. VE-SDE : $f=0$, $\sigma(t)=\sigma_{\min}(\sigma_{\max}/\sigma_{\min})^t$, $g(t)^2=\frac{d\sigma^2(t)}{dt}$, $t\in[0,1]$.

**Denoising score matching** avec $x_t=x_0+\sigma(t)\epsilon$ et $\lambda(t)=\sigma^2(t)$ :
$$L_{DSM}(\theta)=\mathbb{E}_{x_0,t,\epsilon}\big[\|\sigma(t)\,s_\theta(x_t,t)+\epsilon\|_2^2\big].$$
''')

md(r'''
### Code réutilisé du TP DDPM
Même calendrier de bruit, même U-Net (architecture identique, pour pouvoir recharger les poids), mêmes fonctions d'affichage.
''')

code(r'''
def linear_beta_schedule(T, beta_start=1e-4, beta_end=0.02):
    return torch.linspace(beta_start, beta_end, T, dtype=torch.float32)


class Diffusion:
    def __init__(self, T, beta_start=1e-4, beta_end=0.02, device="cpu"):
        self.T = T
        self.betas = linear_beta_schedule(T, beta_start, beta_end).to(device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)
        self.sqrt_recip_alphas = 1.0 / torch.sqrt(self.alphas)
        self.sigmas = torch.sqrt(self.betas)

    @torch.no_grad()
    def sample_ddpm(self, model, x_T):
        """Sampling ancestral DDPM (T passages dans le réseau), à partir d'un x_T donné."""
        x = x_T
        for t_int in range(self.T - 1, -1, -1):
            t = torch.full((x.size(0),), t_int, device=x.device, dtype=torch.long)
            eps = model(x, t)
            x = self.sqrt_recip_alphas[t_int] * (x - self.betas[t_int] / self.sqrt_one_minus_alpha_bars[t_int] * eps)
            if t_int > 0:
                x = x + self.sigmas[t_int] * torch.randn_like(x)
        return x.clamp(-1, 1)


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
    def __init__(self, in_ch, out_ch, t_dim, groups=8):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.t_proj = nn.Linear(t_dim, out_ch)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.t_proj(F.silu(t_emb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    def __init__(self, in_ch=1, base=32, t_dim=128):
        super().__init__()
        c1, c2, c3 = base, base * 2, base * 4
        self.time_mlp = nn.Sequential(SinusoidalPosEmb(base), nn.Linear(base, t_dim),
                                      nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.inc = nn.Conv2d(in_ch, c1, 3, padding=1)
        self.down1 = ResBlock(c1, c1, t_dim)
        self.ds1 = nn.Conv2d(c1, c1, 4, stride=2, padding=1)
        self.down2 = ResBlock(c1, c2, t_dim)
        self.ds2 = nn.Conv2d(c2, c2, 4, stride=2, padding=1)
        self.mid1 = ResBlock(c2, c3, t_dim)
        self.mid2 = ResBlock(c3, c3, t_dim)
        self.us2 = nn.ConvTranspose2d(c3, c2, 4, stride=2, padding=1)
        self.up2 = ResBlock(c2 + c2, c2, t_dim)
        self.us1 = nn.ConvTranspose2d(c2, c1, 4, stride=2, padding=1)
        self.up1 = ResBlock(c1 + c1, c1, t_dim)
        self.out = nn.Sequential(nn.GroupNorm(8, c1), nn.SiLU(), nn.Conv2d(c1, in_ch, 3, padding=1))

    def forward(self, x, t):
        te = self.time_mlp(t)
        x = self.inc(x)
        h1 = self.down1(x, te)
        h2 = self.down2(self.ds1(h1), te)
        m = self.mid2(self.mid1(self.ds2(h2), te), te)
        u2 = self.up2(torch.cat([self.us2(m), h2], dim=1), te)
        u1 = self.up1(torch.cat([self.us1(u2), h1], dim=1), te)
        return self.out(u1)


def to_img(x):
    return ((x.detach().float().clamp(-1, 1) + 1) / 2).cpu()


def show_grid(x, ncol=8, title="", fname=None, size=1.0):
    x = to_img(x)
    n = x.size(0)
    nrow = math.ceil(n / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * size, nrow * size + 0.4))
    axes = np.array(axes).reshape(-1)
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i < n:
            ax.imshow(x[i, 0], cmap="gray", vmin=0, vmax=1)
    fig.suptitle(title)
    plt.tight_layout()
    if fname:
        fig.savefig(OUT / fname, dpi=120)
    plt.show()


def show_rows(rows, labels, title, fname, ncol=8, size=1.0):
    """Une ligne d'images par méthode, avec son nom à gauche."""
    fig, axes = plt.subplots(len(rows), ncol, figsize=(ncol * size + 1.6, len(rows) * size + 0.5))
    axes = np.array(axes).reshape(len(rows), ncol)
    for i, (x, lab) in enumerate(zip(rows, labels)):
        x = to_img(x)
        for j in range(ncol):
            axes[i, j].imshow(x[j, 0], cmap="gray", vmin=0, vmax=1)
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
        axes[i, 0].set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=9)
    fig.suptitle(title)
    plt.tight_layout()
    fig.savefig(OUT / fname, dpi=120)
    plt.show()
''')

md(r'''
### Données et outil d'évaluation de la qualité
On recharge Fashion-MNIST (déjà téléchargé au TP DDPM).

Pour remplir la colonne « qualité » des tableaux sans se limiter à l'œil, on entraîne en 2 époques un **petit classifieur CNN** sur Fashion-MNIST et on l'utilise comme extracteur de caractéristiques. Pour chaque ensemble d'images générées on calcule :
- **FD** : distance de Fréchet entre les caractéristiques des images générées et celles d'images réelles (principe du FID, mais avec ce petit réseau et peu d'images). C'est un indicateur **relatif** : plus bas = plus proche des vraies images. La valeur « réel vs réel » donne le plancher ;
- **confiance** : probabilité moyenne de la classe prédite (des images nettes et reconnaissables donnent une confiance élevée) ;
- **diversité** : entropie normalisée de la répartition des classes prédites (1 = les 10 classes également représentées).
''')

code(r'''
def load_fashion(train=True):
    test_npz = os.environ.get("DDIM_TEST_NPZ")          # uniquement pour tester le notebook
    if test_npz:
        d = np.load(test_npz)
        X, y = d["X"].astype(np.float32), d["y"].astype(np.int64)
    else:
        from torchvision import datasets
        ds = datasets.FashionMNIST(root=str(DDPM_DIR / "data"), train=train, download=True)
        X = ds.data.numpy().astype(np.float32)[:, None] / 255.0
        y = ds.targets.numpy().astype(np.int64)
    return torch.from_numpy(X) * 2 - 1, torch.from_numpy(y)


X_train, y_train = load_fashion(True)
X_test, y_test = load_fashion(False)
print("train", tuple(X_train.shape), "| test", tuple(X_test.shape))


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU())
        self.head = nn.Linear(128, 10)

    def forward(self, x, return_features=False):
        h = self.features(x)
        out = self.head(h)
        return (out, h) if return_features else out


clf_path = OUT / "classifier.pt"
clf = SmallCNN().to(device)
if clf_path.exists():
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
    acc = np.mean([(clf(X_test[i:i + 1000].to(device)).argmax(1).cpu() == y_test[i:i + 1000]).float().mean().item()
                   for i in range(0, X_test.size(0), 1000)])
print(f"Précision du classifieur sur le test réel : {acc:.3f}")
log_progress(f"Classifieur d'évaluation prêt (précision {acc:.3f})")


@torch.no_grad()
def features_probs(x):
    logits, h = clf(x.to(device).clamp(-1, 1), return_features=True)
    return h.double().cpu().numpy(), F.softmax(logits, 1).cpu().numpy()


def frechet(f1, f2):
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    w, v = np.linalg.eigh(s1)
    s1h = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    m = s1h @ s2 @ s1h
    tr_sqrt = np.sqrt(np.clip(np.linalg.eigvalsh((m + m.T) / 2), 0, None)).sum()
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * tr_sqrt)


g = torch.Generator().manual_seed(1)
_ref = X_test[torch.randperm(X_test.size(0), generator=g)]
REAL_FEATS, _ = features_probs(_ref[:N_EVAL])
_real2, _ = features_probs(_ref[N_EVAL:2 * N_EVAL])
FD_REAL = frechet(REAL_FEATS, _real2)


def quality(x):
    f, p = features_probs(x)
    hist = np.bincount(p.argmax(1), minlength=10) / len(p)
    ent = -(hist[hist > 0] * np.log(hist[hist > 0])).sum() / np.log(10)
    return {"FD": frechet(f, REAL_FEATS), "confiance": float(p.max(1).mean()), "diversité": abs(float(ent))}


print(f"Plancher de référence, FD réel vs réel ({N_EVAL} images) : {FD_REAL:.2f}")
''')

md(r'''
## Partie A – Sampling DDIM

### A.1 Rechargement du U-Net et du calendrier
''')

code(r'''
MODELS = {
    "T100_scaled": dict(T=100, beta_start=1e-3, beta_end=0.2),
    "T300": dict(T=300, beta_start=1e-4, beta_end=0.02),
}
nets, diffs = {}, {}
for name, cfg in MODELS.items():
    path = DDPM_DIR / f"unet_{name}.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable : il faut d'abord avoir exécuté le TP DDPM.")
    net = UNet().to(device)
    net.load_state_dict(torch.load(path, map_location=device))
    net.eval()
    nets[name] = net
    diffs[name] = Diffusion(cfg["T"], cfg["beta_start"], cfg["beta_end"], device=device)
    print(f"{name:12s} T={cfg['T']:3d}  beta {cfg['beta_start']:g}->{cfg['beta_end']:g}  "
          f"alpha_bar_T={diffs[name].alpha_bars[-1].item():.2e}")

MAIN = "T100_scaled"
model, diff = nets[MAIN], diffs[MAIN]
alpha_bar = diff.alpha_bars
''')

md(r'''
### A.2 Échantillonneur DDIM (squelette de la fiche complété)
À chaque pas $t\to s$ : (1) on prédit $\epsilon_\theta(x_t,t)$ ; (2) on estime $\hat x_0$ ; (3) on calcule $\sigma_t(\eta)$ ; (4) la **direction** vers $x_t$, $\sqrt{1-\bar\alpha_s-\sigma_t^2}\,\epsilon_\theta$ ; (5) on ajoute le bruit $\sigma_t z$ ; (6) on met à jour $x$.
''')

code(r'''
@torch.no_grad()
def sample_ddim(model, alpha_bar, x_T, steps=50, eta=0.0):
    T = len(alpha_bar)
    times = torch.linspace(T - 1, 0, steps).long().tolist()
    x = x_T
    for t, s in zip(times, times[1:] + [-1]):
        a_t = alpha_bar[t]
        a_s = alpha_bar[s] if s >= 0 else torch.ones_like(a_t)
        tt = torch.full((x.size(0),), t, device=x.device, dtype=torch.long)
        eps = model(x, tt)
        # (2) estimation de l'image propre
        x0_hat = (x - torch.sqrt(1 - a_t) * eps) / torch.sqrt(a_t)
        # (3) écart-type du bruit injecté
        sigma = eta * torch.sqrt((1 - a_s) / (1 - a_t)) * torch.sqrt(1 - a_t / a_s)
        # (4) direction pointant vers x_t
        direction = torch.sqrt(torch.clamp(1 - a_s - sigma ** 2, min=0.0)) * eps
        # (5) bruit
        noise = sigma * torch.randn_like(x) if eta > 0 else 0.0
        # (6) mise à jour
        x = torch.sqrt(a_s) * x0_hat + direction + noise
    return x.clamp(-1, 1)
''')

md(r'''
### A.3 DDPM ($T$ étapes) contre DDIM 10/20/50/100 étapes, à partir du **même** $x_T$
''')

code(r'''
torch.manual_seed(123)
x_T_show = torch.randn(8, 1, 28, 28, device=device)

rows, labels = [], []
torch.manual_seed(1)
rows.append(diff.sample_ddpm(model, x_T_show)); labels.append(f"DDPM T={diff.T}")
for eta in (0.0, 1.0):
    for steps in (10, 20, 50, 100):
        torch.manual_seed(1)
        rows.append(sample_ddim(model, alpha_bar, x_T_show, steps, eta)); labels.append(f"DDIM {steps} η={eta:g}")
show_rows(rows, labels, "Même x_T : DDPM et DDIM (η=0 déterministe, η=1 stochastique)", "A_comparaison_grille.png")
''')

md(r'''
### A.4 Qualité selon le nombre d'étapes et $\eta$
Chaque configuration génère $N_{\text{eval}}$ images à partir des **mêmes** bruits initiaux.
''')

code(r'''
torch.manual_seed(2024)
x_T_eval = torch.randn(N_EVAL, 1, 28, 28, device=device)

results_A = []
def eval_config(method, steps, eta, fn):
    torch.manual_seed(7)
    t0 = time.time(); x = fn(); sync(); dt = time.time() - t0
    q = quality(x)
    results_A.append({"méthode": method, "étapes": steps, "η": eta, f"temps {N_EVAL} img (s)": dt, **q})
    log_progress(f"[A] {method} {steps} étapes η={eta} : FD={q['FD']:.2f}, {dt:.0f}s")
    return x

eval_config("DDPM", diff.T, "–", lambda: diff.sample_ddpm(model, x_T_eval))
for eta in (0.0, 1.0):
    for steps in (10, 20, 50, 100):
        eval_config("DDIM", steps, eta, lambda: sample_ddim(model, alpha_bar, x_T_eval, steps, eta))

dfA = pd.DataFrame(results_A)
dfA.to_csv(OUT / "A_qualite.csv", index=False)
print(f"Référence : FD réel vs réel = {FD_REAL:.2f}")
display(dfA.style.format(precision=3))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
ddpm_row = dfA[dfA["méthode"] == "DDPM"].iloc[0]
for k, ax in zip(["FD", "confiance", "diversité"], axes):
    for eta in (0.0, 1.0):
        sub = dfA[(dfA["méthode"] == "DDIM") & (dfA["η"] == eta)]
        ax.plot(sub["étapes"], sub[k], marker="o", label=f"DDIM η={eta:g}")
    ax.axhline(ddpm_row[k], color="k", ls="--", label=f"DDPM ({diff.T} étapes)")
    if k == "FD":
        ax.axhline(FD_REAL, color="gray", ls=":", label="réel vs réel")
    ax.set_xscale("log"); ax.set_xticks([10, 20, 50, 100]); ax.set_xticklabels([10, 20, 50, 100])
    ax.set_xlabel("nombre d'étapes"); ax.set_title(k + (" (plus bas = mieux)" if k == "FD" else " (plus haut = mieux)"))
    ax.grid(alpha=.3); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "A_qualite_vs_etapes.png", dpi=120); plt.show()
''')

md(r'''
### A.5 Tableau de la fiche : temps de génération de 64 images
La colonne « qualité observée » est remplie à partir des mesures de A.4 (FD comparé à celui du DDPM). **À compléter par votre observation visuelle de la grille A.3.**
''')

code(r'''
x_T64 = x_T_eval[:64]
table_rows = [("DDPM", diff.T, None), ("DDIM", 100, 0.0), ("DDIM", 50, 0.0), ("DDIM", 50, 1.0),
              ("DDIM", 20, 0.0), ("DDIM", 10, 0.0), ("DDIM", 10, 1.0)]
fd_ddpm = ddpm_row["FD"]
tab = []
for method, steps, eta in table_rows:
    torch.manual_seed(7)
    t0 = time.time()
    if method == "DDPM":
        diff.sample_ddpm(model, x_T64)
    else:
        sample_ddim(model, alpha_bar, x_T64, steps, eta)
    sync(); dt = time.time() - t0
    match = dfA[(dfA["méthode"] == method) & (dfA["étapes"] == steps) & (dfA["η"] == ("–" if eta is None else eta))].iloc[0]
    ratio = match["FD"] / fd_ddpm
    verdict = ("référence" if method == "DDPM" else
               "meilleure que DDPM" if ratio < 0.9 else
               "comparable au DDPM" if ratio <= 1.15 else
               "légèrement dégradée" if ratio <= 1.6 else "nettement dégradée")
    tab.append({"Méthode": method, "Étapes": steps, "η": "–" if eta is None else f"{eta:g}",
                "Temps (s)": round(dt, 2), "Accélération": None,
                "Qualité observée": f"{verdict} (FD {match['FD']:.1f}, conf. {match['confiance']:.2f})"})
tab = pd.DataFrame(tab)
tab["Accélération"] = (tab.loc[0, "Temps (s)"] / tab["Temps (s)"]).round(1).astype(str) + "x"
tab.to_csv(OUT / "A_tableau_temps.csv", index=False)
log_progress("Partie A terminée")
display(tab)
''')

md(r'''
## Partie B – Déterminisme, interpolation et inversion

### B.1 Avec $\eta=0$, un même $x_T$ donne la même image
''')

code(r'''
x_T_b = torch.randn(8, 1, 28, 28, device=device)
torch.manual_seed(1); a = sample_ddim(model, alpha_bar, x_T_b, 50, 0.0)
torch.manual_seed(2); b = sample_ddim(model, alpha_bar, x_T_b, 50, 0.0)
torch.manual_seed(1); c = sample_ddim(model, alpha_bar, x_T_b, 50, 1.0)
torch.manual_seed(2); d = sample_ddim(model, alpha_bar, x_T_b, 50, 1.0)
print(f"η=0 : écart max entre deux exécutions (graines différentes) = {(a - b).abs().max().item():.2e}  -> déterministe")
print(f"η=1 : écart max entre deux exécutions (graines différentes) = {(c - d).abs().max().item():.2e}  -> stochastique")
show_rows([a, b, c, d], ["η=0, graine 1", "η=0, graine 2", "η=1, graine 1", "η=1, graine 2"],
          "Même x_T : η=0 reproductible, η=1 non", "B_determinisme.png")
''')

md(r'''
### B.2 Interpolation sphérique (slerp) entre deux bruits
$$x_T^{(\lambda)}=\frac{\sin((1-\lambda)\omega)}{\sin\omega}x_T^{(1)}+\frac{\sin(\lambda\omega)}{\sin\omega}x_T^{(2)}.$$
Comparaison avec l'interpolation linéaire : au milieu, la norme d'un mélange linéaire de deux bruits gaussiens indépendants est divisée par environ $\sqrt2$. Le point obtenu n'est donc plus un bruit « typique » pour le modèle, alors que slerp conserve la norme.
''')

code(r'''
def slerp(x1, x2, lam):
    a, b = x1.flatten(), x2.flatten()
    omega = torch.acos(torch.clamp((a @ b) / (a.norm() * b.norm()), -1, 1))
    so = torch.sin(omega)
    return (torch.sin((1 - lam) * omega) / so) * x1 + (torch.sin(lam * omega) / so) * x2

lams = torch.linspace(0, 1, 9).tolist()
rows, labels = [], []
for pair_seed in (11, 22, 33):
    g = torch.Generator(device="cpu").manual_seed(pair_seed)
    x1 = torch.randn(1, 1, 28, 28, generator=g).to(device)
    x2 = torch.randn(1, 1, 28, 28, generator=g).to(device)
    xs = torch.cat([slerp(x1, x2, l) for l in lams])
    rows.append(sample_ddim(model, alpha_bar, xs, 50, 0.0)); labels.append(f"slerp #{pair_seed}")
    if pair_seed == 11:
        xl = torch.cat([(1 - l) * x1 + l * x2 for l in lams])
        rows.append(sample_ddim(model, alpha_bar, xl, 50, 0.0)); labels.append("lerp #11")
        norms_s = [slerp(x1, x2, l).norm().item() for l in lams]
        norms_l = [((1 - l) * x1 + l * x2).norm().item() for l in lams]
show_rows(rows, labels, "Interpolation de x_T (DDIM 50 étapes, η=0), λ de 0 à 1", "B_interpolation.png", ncol=9)
print("Norme de x_T le long du chemin (slerp) :", np.round(norms_s, 1))
print("Norme de x_T le long du chemin (lerp)  :", np.round(norms_l, 1))
''')

md(r'''
### B.3 Inversion DDIM d'images réelles
On applique la mise à jour DDIM ($\eta=0$) **pour $t$ croissant** afin d'encoder une image réelle $x_0$ en un $x_T$, puis on reconstruit avec DDIM sur la même grille de pas. À chaque pas montant $u\to v$ ($u<v$) :
$$\hat x_0=\frac{x_u-\sqrt{1-\bar\alpha_u}\,\epsilon_\theta(x_u,v)}{\sqrt{\bar\alpha_u}},\qquad x_v=\sqrt{\bar\alpha_v}\,\hat x_0+\sqrt{1-\bar\alpha_v}\,\epsilon_\theta(x_u,v).$$
L'approximation $\epsilon_\theta(x_u,\cdot)\approx\epsilon_\theta(x_v,\cdot)$ est inévitable : on ne connaît pas encore $x_v$.
Avec $T=100$, on ne peut pas dépasser 100 pas. Les 200 pas demandés par la fiche sont donc mesurés sur le modèle `T300`.
''')

code(r'''
@torch.no_grad()
def invert_ddim(model, alpha_bar, x0, steps):
    T = len(alpha_bar)
    times = torch.linspace(T - 1, 0, steps).long().tolist()[::-1]     # même grille que sample_ddim
    levels = [-1] + times
    x = x0
    for u, v in zip(levels[:-1], levels[1:]):
        a_u = alpha_bar[u] if u >= 0 else torch.ones_like(alpha_bar[0])
        a_v = alpha_bar[v]
        tt = torch.full((x.size(0),), v, device=x.device, dtype=torch.long)
        eps = model(x, tt)
        x0_hat = (x - torch.sqrt(1 - a_u) * eps) / torch.sqrt(a_u)
        x = torch.sqrt(a_v) * x0_hat + torch.sqrt(1 - a_v) * eps
    return x


x_real = X_test[:64].to(device)
inv_rows, inv_labels, inv_res = [x_real[:8]], ["original"], []
for name, steps_list in (("T100_scaled", (20, 50, 100)), ("T300", (20, 50, 200))):
    net, ab = nets[name], diffs[name].alpha_bars
    for steps in steps_list:
        x_inv = invert_ddim(net, ab, x_real, steps)
        x_rec = sample_ddim(net, ab, x_inv, steps, 0.0)
        mse = F.mse_loss(x_rec, x_real).item()
        inv_res.append({"modèle": name, "étapes": steps, "MSE (pixels dans [-1,1])": mse,
                        "PSNR (dB, pixels [0,1])": 10 * math.log10(1 / (mse / 4)),
                        "norme moy. de x_T inversé": x_inv.flatten(1).norm(dim=1).mean().item(),
                        "norme attendue d'un bruit N(0,I)": math.sqrt(28 * 28)})
        inv_rows.append(x_rec[:8]); inv_labels.append(f"{name}, {steps} pas")
        log_progress(f"[B] inversion {name} {steps} pas : MSE={mse:.4f}")
dfB = pd.DataFrame(inv_res)
dfB.to_csv(OUT / "B_inversion.csv", index=False)
display(dfB.style.format(precision=4))
show_rows(inv_rows, inv_labels, "Inversion DDIM puis reconstruction", "B_inversion.png")
log_progress("Partie B terminée")
''')

md(r'''
## Partie C – Du bruit au score (données 2D)

Mélange de deux gaussiennes (poids 0,3 / 0,7). Avec $x_t=x_0+\sigma\epsilon$, la densité bruitée reste un mélange de gaussiennes de variance $s_0^2+\sigma^2$. Son score est donc connu **exactement** :
$$\nabla_x\log p_\sigma(x)=\sum_k r_k(x)\,\frac{\mu_k-x}{s_0^2+\sigma^2},\qquad r_k(x)=\text{responsabilité de la composante }k.$$
On peut ainsi comparer le score appris par un petit MLP (perte DSM) au vrai score.
''')

code(r'''
MU = torch.tensor([[-2.0, -2.0], [2.0, 2.0]])
W = torch.tensor([0.3, 0.7])
S0 = 0.4
SIG2D_MIN, SIG2D_MAX = 0.01, 6.0

def sigma2d(t):
    return SIG2D_MIN * (SIG2D_MAX / SIG2D_MIN) ** t

def t_of_sigma2d(s):
    return math.log(s / SIG2D_MIN) / math.log(SIG2D_MAX / SIG2D_MIN)

def sample_mixture(n, g=None):
    k = torch.multinomial(W, n, replacement=True, generator=g)
    return MU[k] + S0 * torch.randn(n, 2, generator=g)

def true_score(x, sigma):
    var = S0 ** 2 + sigma ** 2
    d2 = ((x[:, None, :] - MU[None]) ** 2).sum(-1)
    logw = torch.log(W)[None] - d2 / (2 * var)
    r = torch.softmax(logw, dim=1)
    return (r[:, :, None] * (MU[None] - x[:, None, :])).sum(1) / var


class ScoreMLP(nn.Module):
    def __init__(self, hidden=128, t_dim=32):
        super().__init__()
        self.emb = SinusoidalPosEmb(t_dim)
        self.net = nn.Sequential(nn.Linear(2 + t_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 2))

    def forward(self, x, t):
        return self.net(torch.cat([x, self.emb(t * 999)], dim=1))


def score2d(m, x, t):
    return m(x, t) / sigma2d(t)[:, None]                         # sortie divisée par sigma(t)


torch.manual_seed(SEED)
mlp = ScoreMLP()
opt = torch.optim.Adam(mlp.parameters(), lr=1e-3)
losses_2d = []
for step in range(5000):
    x0 = sample_mixture(1024)
    t = torch.rand(1024) * 0.999 + 0.001
    std = sigma2d(t)[:, None]
    eps = torch.randn_like(x0)
    loss = ((std * score2d(mlp, x0 + std * eps, t) + eps) ** 2).sum(1).mean()   # DSM pondérée par sigma^2
    opt.zero_grad(); loss.backward(); opt.step()
    losses_2d.append(loss.item())
log_progress(f"[C] MLP 2D entraîné, loss finale {np.mean(losses_2d[-200:]):.3f}")

plt.figure(figsize=(6, 3.5))
plt.plot(np.convolve(losses_2d, np.ones(100) / 100, mode="valid"))  # 5000 itérations
plt.yscale("log"); plt.title("Perte DSM du MLP 2D (moyenne glissante)"); plt.xlabel("itération"); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "C_loss.png", dpi=120); plt.show()
''')

code(r'''
levels = [0.05, 0.3, 1.0, 3.0]
gx = torch.linspace(-5, 5, 21)
XX, YY = torch.meshgrid(gx, gx, indexing="xy")
grid = torch.stack([XX.flatten(), YY.flatten()], 1)
pts = sample_mixture(1500, torch.Generator().manual_seed(0))

fig, axes = plt.subplots(2, len(levels), figsize=(4.2 * len(levels), 8.4))
err_rows = []
for j, s in enumerate(levels):
    t = torch.full((grid.size(0),), t_of_sigma2d(s))
    with torch.no_grad():
        sl = score2d(mlp, grid, t)
    st = true_score(grid, s)
    noisy = pts + s * torch.randn_like(pts)
    for i, (field, name) in enumerate(((sl, "appris"), (st, "exact"))):
        ax = axes[i, j]
        ax.scatter(noisy[:, 0], noisy[:, 1], s=2, alpha=0.25, color="tab:orange")
        u = field / (field.norm(dim=1, keepdim=True) + 1e-8)          # directions normalisées
        ax.quiver(grid[:, 0], grid[:, 1], u[:, 0], u[:, 1], field.norm(dim=1), cmap="viridis", scale=30)
        ax.set_title(f"score {name}, σ = {s}"); ax.set_xlim(-5, 5); ax.set_ylim(-5, 5); ax.set_aspect("equal")
    rel = ((sl - st).norm(dim=1) / (st.norm(dim=1) + 1e-8)).median().item()
    cos = F.cosine_similarity(sl, st, dim=1).mean().item()
    err_rows.append({"σ": s, "erreur relative médiane": rel, "cosinus moyen (direction)": cos})
fig.suptitle("Champ de score : flèches = direction de ∇log p_σ (couleur = norme), points = données bruitées")
plt.tight_layout(); plt.savefig(OUT / "C_champ_score.png", dpi=120); plt.show()
display(pd.DataFrame(err_rows).style.format(precision=3))
''')

md(r'''
**Vérification par génération.** On échantillonne avec la SDE inverse 2D (Euler–Maruyama) et le score appris. Si le score est correct, environ 30 % des points doivent aller vers la composante $(-2,-2)$ et 70 % vers $(2,2)$.
''')

code(r'''
@torch.no_grad()
def sample2d(n=2000, N=500):
    ts = torch.linspace(1.0, 0.001, N + 1)
    x = torch.randn(n, 2) * SIG2D_MAX
    for k in range(N):
        s_hi, s_lo = sigma2d(ts[k]), sigma2d(ts[k + 1])
        delta = s_hi ** 2 - s_lo ** 2
        x = x + delta * score2d(mlp, x, ts[k].repeat(n)) + math.sqrt(delta) * torch.randn_like(x)
    return x

torch.manual_seed(0)
gen2d = sample2d()
frac = (gen2d.sum(1) < 0).float().mean().item()
fig, axes = plt.subplots(1, 2, figsize=(9, 4.3))
ref = sample_mixture(2000, torch.Generator().manual_seed(1))
axes[0].scatter(ref[:, 0], ref[:, 1], s=3, alpha=.4); axes[0].set_title("données réelles")
axes[1].scatter(gen2d[:, 0], gen2d[:, 1], s=3, alpha=.4, color="tab:green"); axes[1].set_title("générées (SDE inverse, score appris)")
for ax in axes:
    ax.set_xlim(-5, 5); ax.set_ylim(-5, 5); ax.set_aspect("equal"); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "C_generation_2d.png", dpi=120); plt.show()
print(f"Part des points générés autour de (-2,-2) : {frac:.3f} (attendu 0.30)")
log_progress("Partie C terminée")
''')

md(r'''
## Partie D – Entraînement d'un modèle VE-SDE sur images

Même U-Net, mais le temps est **continu** ($t\in[0,1]$, passé au réseau sous la forme $t\times999$ pour l'embedding sinusoïdal), et la sortie est divisée par $\sigma(t)$ pour obtenir un score. Bruit : $x_t=x_0+\sigma(t)\epsilon$, avec $\sigma_{\min}=0.01$ et $\sigma_{\max}=50$.
''')

code(r'''
def sigma_t(t, sigma_min=0.01, sigma_max=50.0):
    return sigma_min * (sigma_max / sigma_min) ** t


def score_fn(model, x, t):
    std = sigma_t(t).view(-1, 1, 1, 1)
    return model(x, t * 999) / std          # t * 999 : embedding temporel


def dsm_loss(model, x0):
    t = torch.rand(x0.size(0), device=x0.device) * 0.999 + 0.001
    std = sigma_t(t).view(-1, 1, 1, 1)
    noise = torch.randn_like(x0)
    xt = x0 + std * noise
    score = score_fn(model, xt, t)
    # perte DSM pondérée par sigma^2 : ||sigma * s + eps||^2 (somme sur les pixels, moyenne sur le batch)
    return ((std * score + noise) ** 2).sum(dim=(1, 2, 3)).mean()
''')

code(r'''
ve_path = OUT / "unet_vesde.pt"
ve_model = UNet().to(device)
ve_losses = []
if ve_path.exists() and not RETRAIN_VE:
    ve_model.load_state_dict(torch.load(ve_path, map_location=device))
    if (OUT / "ve_losses.json").exists():
        ve_losses = json.load(open(OUT / "ve_losses.json"))
    print("Modèle VE-SDE déjà entraîné : rechargé (DDIM_RETRAIN=1 pour réentraîner).")
    log_progress("[D] modèle VE-SDE rechargé")
else:
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(ve_model.parameters(), lr=2e-4)
    Xtr = X_train.to(device)
    t0 = time.time()
    for step in range(1, VE_STEPS + 1):
        x0 = Xtr[torch.randint(0, Xtr.size(0), (128,), device=Xtr.device)]
        loss = dsm_loss(ve_model, x0)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(ve_model.parameters(), 1.0)
        opt.step()
        ve_losses.append(loss.item())
        if step == 1 or step % 25 == 0:
            el = time.time() - t0
            log_progress(f"[D VE-SDE] {step}/{VE_STEPS}  loss {np.mean(ve_losses[-25:]):.2f}  "
                         f"{el / step * 1000:.0f} ms/it  reste ~{el / step * (VE_STEPS - step) / 60:.1f} min")
    torch.save(ve_model.state_dict(), ve_path)
    json.dump(ve_losses, open(OUT / "ve_losses.json", "w"))
    log_progress(f"[D] entraînement terminé en {(time.time() - t0) / 60:.1f} min")
ve_model.eval()

if ve_losses:
    plt.figure(figsize=(7, 4))
    plt.plot(ve_losses, alpha=.2)
    w = min(100, len(ve_losses))
    plt.plot(np.arange(w - 1, len(ve_losses)), np.convolve(ve_losses, np.ones(w) / w, mode="valid"))
    plt.yscale("log"); plt.xlabel("itération"); plt.ylabel("L_DSM (somme sur 784 pixels)")
    plt.title("Entraînement VE-SDE : perte DSM pondérée par σ²"); plt.grid(alpha=.3, which="both")
    plt.tight_layout(); plt.savefig(OUT / "D_loss.png", dpi=120); plt.show()

with torch.no_grad():
    xb = X_test[:256].to(device)
    rows = []
    for tv in (0.05, 0.2, 0.4, 0.6, 0.8, 1.0):
        t = torch.full((xb.size(0),), tv, device=device)
        std = sigma_t(t).view(-1, 1, 1, 1)
        torch.manual_seed(0); noise = torch.randn_like(xb)
        l = ((std * score_fn(ve_model, xb + std * noise, t) + noise) ** 2).sum(dim=(1, 2, 3)).mean().item()
        rows.append({"t": tv, "σ(t)": sigma_t(torch.tensor(tv)).item(), "L_DSM": l, "L_DSM / pixel": l / 784})
display(pd.DataFrame(rows).style.format(precision=3))
''')

md(r'''
## Partie E – Sampling à base de score

On part de $x\sim\mathcal N(0,\sigma_{\max}^2I)$, avec des niveaux $\sigma_N>\dots>\sigma_0$ (répartis géométriquement, comme $\sigma(t)$) et $\Delta_i=\sigma_{i+1}^2-\sigma_i^2$ :
1. **SDE inverse** (Euler–Maruyama) : $x_i=x_{i+1}+\Delta_i\,s_\theta(x_{i+1},t_{i+1})+\sqrt{\Delta_i}\,z$ ;
2. **ODE de probabilité** (Euler) : $x_i=x_{i+1}+\frac12\Delta_i\,s_\theta(x_{i+1},t_{i+1})$ ;
3. **Prédicteur–correcteur** : un pas de SDE inverse puis un pas de Langevin $x\leftarrow x+\varepsilon s_\theta(x,t)+\sqrt{2\varepsilon}\,z$, avec $\varepsilon=2\big(r\,\|z\|_2/\|s_\theta(x,t)\|_2\big)^2$ et $r=0.16$.

**NFE** = nombre d'évaluations du réseau. À budget égal, PC n'a que NFE/2 niveaux (2 évaluations par niveau). Pour tous les samplers, on ajoute à la fin le même pas de débruitage $x\leftarrow x+\sigma_0^2\,s_\theta(x,t_0)$ (formule de Tweedie), qui coûte 1 NFE.
''')

code(r'''
@torch.no_grad()
def ve_sample(model, x_init, nfe, method, r=0.16):
    n = x_init.size(0)
    N = nfe // 2 if method == "pc" else nfe
    ts = torch.linspace(1.0, 1e-3, N + 1, device=device)
    x = x_init * sigma_t(ts[0])                                  # x ~ N(0, sigma_max^2 I)
    for k in range(N):
        t_hi, t_lo = ts[k].repeat(n), ts[k + 1].repeat(n)
        delta = sigma_t(ts[k]) ** 2 - sigma_t(ts[k + 1]) ** 2
        s = score_fn(model, x, t_hi)
        if method == "ode":
            x = x + 0.5 * delta * s
        else:
            x = x + delta * s + torch.sqrt(delta) * torch.randn_like(x)
            if method == "pc":                                   # correcteur de Langevin au niveau t_lo
                s2 = score_fn(model, x, t_lo)
                z = torch.randn_like(x)
                z_norm = z.flatten(1).norm(dim=1)
                s_norm = s2.flatten(1).norm(dim=1)
                eps = (2 * (r * z_norm / s_norm) ** 2).view(-1, 1, 1, 1)
                x = x + eps * s2 + torch.sqrt(2 * eps) * z
    t_end = ts[-1].repeat(n)
    x = x + sigma_t(ts[-1]) ** 2 * score_fn(model, x, t_end)     # débruitage final
    return x.clamp(-1, 1)


torch.manual_seed(99)
z_init = torch.randn(N_EVAL, 1, 28, 28, device=device)
results_E, samples_E = [], {}
for nfe in (50, 100, 200):
    for method in ("sde", "ode", "pc"):
        torch.manual_seed(5)
        t0 = time.time(); x = ve_sample(ve_model, z_init, nfe, method); sync(); dt = time.time() - t0
        q = quality(x)
        results_E.append({"sampler": {"sde": "SDE inverse", "ode": "ODE de probabilité", "pc": "Prédicteur–correcteur"}[method],
                          "NFE": nfe, "niveaux de bruit": nfe // 2 if method == "pc" else nfe,
                          f"temps {N_EVAL} img (s)": dt, **q})
        samples_E[(method, nfe)] = x[:8]
        log_progress(f"[E] {method} NFE={nfe} : FD={q['FD']:.2f}, {dt:.0f}s")
dfE = pd.DataFrame(results_E)
dfE.to_csv(OUT / "E_samplers.csv", index=False)
print(f"Référence : FD réel vs réel = {FD_REAL:.2f} | DDPM ({diff.T} NFE) = {fd_ddpm:.2f} | "
      f"DDIM 50 η=0 = {dfA[(dfA['méthode']=='DDIM')&(dfA['étapes']==50)&(dfA['η']==0.0)]['FD'].iloc[0]:.2f}")
display(dfE.style.format(precision=3))
''')

code(r'''
labels_m = {"sde": "SDE", "ode": "ODE", "pc": "PC"}
rows = [samples_E[(m, nfe)] for nfe in (50, 200) for m in ("sde", "ode", "pc")]
labs = [f"{labels_m[m]} NFE={nfe}" for nfe in (50, 200) for m in ("sde", "ode", "pc")]
show_rows(rows, labs, "VE-SDE : échantillons selon le sampler (même bruit initial)", "E_echantillons.png")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for k, ax in zip(["FD", "confiance", "diversité"], axes):
    for name in dfE["sampler"].unique():
        sub = dfE[dfE["sampler"] == name]
        ax.plot(sub["NFE"], sub[k], marker="o", label=name)
    if k == "FD":
        ax.axhline(FD_REAL, color="gray", ls=":", label="réel vs réel")
    ax.set_xlabel("NFE"); ax.set_title(k); ax.grid(alpha=.3); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "E_qualite_vs_nfe.png", dpi=120); plt.show()
log_progress("Partie E terminée")
''')

md(r'''
## Questions d'analyse

**1. Pourquoi un modèle entraîné en DDPM peut-il être utilisé avec DDIM sans réentraînement ?**
La perte $L_{\text{simple}}$ du DDPM ne dépend que des **marginales** $q(x_t\mid x_0)=\mathcal N(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I)$ : on tire $t$, on bruite $x_0$ en une seule opération, et on régresse $\epsilon$. Le caractère markovien du processus direct n'intervient jamais. DDIM construit une famille de processus **non markoviens**, indexée par $\eta$, qui ont exactement ces mêmes marginales. Le réseau optimal $\epsilon_\theta$ est donc le même pour toute cette famille, et seul l'échantillonneur change. Pour la même raison, on peut sauter des étapes : on définit le processus sur une sous-suite de pas $\tau_1<\dots<\tau_S$, et les marginales restent celles de l'entraînement.

**2. Effet de $\eta$ sur la diversité et la qualité, à 10 puis à 100 étapes.**
Voir le tableau A.4 et la synthèse automatique plus bas. Comportement attendu (Song et al., 2021) :
- **à peu d'étapes**, $\eta=0$ est nettement meilleur. Chaque grand pas stochastique injecte beaucoup de bruit, et les étapes restantes sont trop peu nombreuses pour le corriger ;
- **à beaucoup d'étapes**, l'écart se réduit et $\eta=1$ se rapproche du DDPM ;
- côté diversité, $\eta=0$ est une fonction déterministe de $x_T$, et toute la diversité vient du bruit initial. $\eta=1$ ajoute de l'aléa à chaque pas, ce qui donne des images différentes pour un même $x_T$ (partie B.1), sans forcément plus de diversité *entre classes*.

**3. Pourquoi l'inversion DDIM n'est-elle pas exacte ?**
DDIM avec $\eta=0$ est une discrétisation d'Euler de l'ODE de probabilité, et la reconstruction n'est exacte que si l'on refait exactement le chemin inverse :
- **approximation locale** : pour aller de $x_u$ à $x_v$, il faudrait $\epsilon_\theta(x_v,v)$, inconnu puisque $x_v$ est ce qu'on calcule. On utilise $\epsilon_\theta(x_u,\cdot)$, ce qui revient à supposer $\epsilon$ constant sur le pas. L'erreur commise est de l'ordre de la taille du pas, et elle diminue quand le nombre de pas augmente (tableau B.3) ;
- **erreurs du réseau**, qui s'accumulent au fil des pas, à l'aller comme au retour ;
- **premiers pas** : près de $t=0$, $\bar\alpha_u\approx1$ et le réseau est évalué sur des images presque propres, où la prédiction de $\epsilon$ est la moins précise ;
- **écrêtage** final à $[-1,1]$.

**4. Démontrer la relation entre $s_\theta$ et $\epsilon_\theta$.**
$q(x_t\mid x_0)=\mathcal N(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I)$, donc
$$\log q(x_t\mid x_0)=-\frac{\|x_t-\sqrt{\bar\alpha_t}x_0\|^2}{2(1-\bar\alpha_t)}+C
\;\Rightarrow\;
\nabla_{x_t}\log q(x_t\mid x_0)=-\frac{x_t-\sqrt{\bar\alpha_t}x_0}{1-\bar\alpha_t}=-\frac{\sqrt{1-\bar\alpha_t}\,\epsilon}{1-\bar\alpha_t}=-\frac{\epsilon}{\sqrt{1-\bar\alpha_t}}.$$
Le **denoising score matching** (Vincent, 2011) montre que minimiser $\mathbb E\|s_\theta(x_t)-\nabla\log q(x_t\mid x_0)\|^2$ revient, à une constante près, à minimiser $\mathbb E\|s_\theta(x_t)-\nabla\log p_t(x_t)\|^2$ : l'optimum est le score **marginal**
$$\nabla\log p_t(x_t)=\mathbb E[\nabla\log q(x_t\mid x_0)\mid x_t]=-\frac{\mathbb E[\epsilon\mid x_t]}{\sqrt{1-\bar\alpha_t}}.$$
Or le DDPM, en minimisant la MSE, apprend $\epsilon_\theta(x_t,t)\approx\mathbb E[\epsilon\mid x_t]$. D'où $s_\theta(x_t,t)=-\epsilon_\theta(x_t,t)/\sqrt{1-\bar\alpha_t}$. Prédire le bruit, c'est donc apprendre le score, au facteur $-1/\sqrt{1-\bar\alpha_t}$ près.

**5. Pourquoi pondérer la perte DSM par $\sigma^2(t)$ ? Que se passe-t-il sans ?**
La cible du score à un niveau donné vaut $-\epsilon/\sigma$, de norme environ $\sqrt d/\sigma$. Sans pondération, le terme $\|s_\theta+\epsilon/\sigma\|^2$ est d'ordre $1/\sigma^2$, soit un facteur jusqu'à $(\sigma_{\max}/\sigma_{\min})^2=(5000)^2$ entre les niveaux. Les petits $\sigma$ **dominent** alors complètement la perte et ses gradients : la variance est énorme et l'apprentissage est instable, tandis que les grands $\sigma$, qui guident le début du sampling, sont pratiquement ignorés. Avec $\lambda=\sigma^2$, on obtient $\|\sigma s_\theta+\epsilon\|^2$, d'ordre 1 à tous les niveaux. C'est le choix $\lambda(\sigma)\propto1/\mathbb E\|\nabla\log q\|^2$ de Song & Ermon, équivalent à la prédiction du bruit du DDPM : c'est le même réseau « $-\sigma s_\theta\approx\epsilon$ ».

**6. Différences entre VP-SDE et VE-SDE.**

| | VP-SDE (DDPM) | VE-SDE (NCSN / SMLD) |
|---|---|---|
| Dérive $f$ | $-\frac12\beta(t)x$ : le signal est atténué | $0$ : le signal n'est pas atténué |
| Diffusion $g$ | $\sqrt{\beta(t)}$ | $\sqrt{d\sigma^2/dt}$ |
| Marginale | $\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon$, variance bornée (≈1) | $x_0+\sigma(t)\epsilon$, variance qui **explose** jusqu'à $\sigma_{\max}^2$ |
| Loi finale | $\mathcal N(0,I)$ | $\mathcal N(0,\sigma_{\max}^2I)$, avec $\sigma_{\max}$ de l'ordre de la distance maximale entre données |
| Entrées du réseau | à échelle constante | d'échelle très variable (de 0.01 à 50) : plus dur à apprendre |
| Pendant discret | DDPM | NCSN / recuit de Langevin |

Les deux partagent le même cadre : même apprentissage du score, même SDE inverse et même ODE de probabilité. DDIM correspond à l'ODE de la VP-SDE.

**7. Comparer SDE inverse, ODE de probabilité et prédicteur–correcteur (coût et qualité).**
Voir le tableau E et la synthèse ci-dessous. Attendu :
- **ODE** : déterministe, la plus efficace **à petit budget de NFE**. Elle n'injecte pas de bruit, donc l'erreur de discrétisation n'est pas amplifiée ; elle permet aussi l'encodage et l'inversion. En revanche elle ne corrige pas les erreurs du score, et ses images sont parfois moins nettes ;
- **SDE inverse** : nécessite plus de pas. Le bruit injecté aide à corriger les erreurs accumulées, mais avec des pas grossiers la discrétisation d'Euler–Maruyama est mauvaise ;
- **PC** : 2 évaluations par niveau. À NFE égal, elle a deux fois moins de niveaux, donc elle n'est intéressante qu'à budget élevé, où le correcteur de Langevin rapproche $x$ de la bonne marginale à chaque niveau.
''')

code(r'''
def fd(method, steps, eta):
    return dfA[(dfA["méthode"] == method) & (dfA["étapes"] == steps) & (dfA["η"] == eta)]["FD"].iloc[0]

print("=== Synthèse automatique de VOS mesures ===\n")
print(f"Référence FD réel vs réel : {FD_REAL:.2f} | DDPM {diff.T} étapes : {fd_ddpm:.2f}\n")
print("Question 2, effet de η :")
for steps in (10, 100):
    f0, f1 = fd("DDIM", steps, 0.0), fd("DDIM", steps, 1.0)
    better = "η=0" if f0 < f1 else "η=1"
    print(f"  {steps:3d} étapes : FD η=0 = {f0:.2f} | FD η=1 = {f1:.2f} -> meilleur : {better} (écart {abs(f0 - f1) / max(f0, f1) * 100:.0f} %)")
d0 = dfA[(dfA["méthode"] == "DDIM") & (dfA["η"] == 0.0)].set_index("étapes")["diversité"]
d1 = dfA[(dfA["méthode"] == "DDIM") & (dfA["η"] == 1.0)].set_index("étapes")["diversité"]
print(f"  diversité (entropie des classes) η=0 : {d0.round(3).to_dict()}")
print(f"  diversité (entropie des classes) η=1 : {d1.round(3).to_dict()}\n")

t_ddpm = tab.loc[0, "Temps (s)"]
t50 = tab[(tab["Étapes"] == 50) & (tab["η"] == "0")]["Temps (s)"].iloc[0]
print(f"Accélération DDIM 50 étapes vs DDPM : {t_ddpm / t50:.1f}x (temps proportionnel au nombre d'appels du réseau)\n")

print("Question 3, inversion : la MSE diminue-t-elle avec le nombre de pas ?")
for name in dfB["modèle"].unique():
    sub = dfB[dfB["modèle"] == name]
    print(f"  {name}: " + " | ".join(f"{int(s)} pas -> MSE {m:.4f}" for s, m in zip(sub['étapes'], sub['MSE (pixels dans [-1,1])'])))
print()
print("Question 7, samplers VE-SDE (FD, plus bas = mieux) :")
piv = dfE.pivot(index="sampler", columns="NFE", values="FD")
print(piv.round(2).to_string())
for nfe in piv.columns:
    print(f"  NFE={nfe}: meilleur = {piv[nfe].idxmin()}")
''')

md(r'''
## Discussion : choisir un échantillonneur quand le calcul est limité

Le coût d'un échantillonneur de diffusion est **proportionnel au nombre d'évaluations du réseau** (NFE). Les mesures de la partie A le confirment : le temps de génération évolue presque linéairement avec le nombre d'étapes.

- **Si un modèle DDPM est déjà entraîné**, DDIM avec $\eta=0$ et 20 à 50 étapes est le meilleur compromis : aucun réentraînement, un gain de temps égal au rapport $T/\text{étapes}$, et une qualité proche du DDPM complet (voir A.4 et A.5 pour l'écart mesuré). En dessous d'environ 10 étapes, la qualité se dégrade nettement, et l'aléa ($\eta>0$) aggrave cette dégradation.
- **Le déterminisme** ($\eta=0$ ou ODE) apporte aussi des fonctionnalités : reproductibilité, interpolation dans l'espace latent $x_T$, inversion et édition d'images réelles.
- **Pour un modèle à base de score**, à petit budget il faut privilégier l'ODE de probabilité (ou un solveur d'ordre supérieur). Le prédicteur–correcteur ne se justifie que si l'on peut payer 2 NFE par niveau et beaucoup de niveaux.
- **Sur CPU**, comme ici, le budget de NFE est le facteur limitant. Dans ce TP, 50 pas DDIM prennent quelques secondes pour 64 images, contre des dizaines de minutes pour un entraînement. L'accélération du sampling est donc ce qui rend les modèles de diffusion utilisables sur une machine modeste.

*Limites* : les modèles ont été entraînés peu de temps (quelques milliers d'itérations sur CPU), et la FD est calculée avec un petit classifieur et peu d'images. Les valeurs absolues sont donc indicatives : seules les **comparaisons relatives** entre méthodes sont interprétables.
''')

code(r'''
r0 = []
if device.type == "mps":
    r0.append("Exécution sur Mac Apple Silicon (mps).")
else:
    r0.append(f"Exécution sous {platform.system()} sur « {device.type} » "
              f"({torch.get_num_threads()} threads) : le backend mps n'est pas disponible sur cette machine, "
              "le code le sélectionnerait automatiquement sur un Mac.")
r0.append(f"DDPM {diff.T} étapes, 64 images : {t_ddpm:.1f} s ; DDIM 50 étapes : {t50:.1f} s.")
print("\n".join("- " + l for l in r0))
log_progress("Notebook terminé.")
''')

nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "ddpm-venv", "display_name": "Python (TP DDPM .venv)", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
out = sys.argv[1] if len(sys.argv) > 1 else "ddim_score_tp.ipynb"
nbformat.write(nb, out)
print("Notebook écrit :", out)