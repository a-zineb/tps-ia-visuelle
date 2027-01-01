# Génère le notebook du TP Diffusion 3D contre GAN 3D (diffusion3d_vs_gan3d_tp.ipynb).
import sys
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

cells = []
def md(s): cells.append(new_markdown_cell(s.strip("\n")))
def code(s): cells.append(new_code_cell(s.strip("\n")))

md(r'''
# TP – Diffusion 3D contre GAN 3D sous contraintes de calcul
### Génération de formes voxelisées avec PyTorch : qualité, diversité et coût

On compare, **à budget d'entraînement égal sur la même machine**, deux modèles génératifs de chaises voxelisées (ModelNet10, classe *chair*) :
- un **GAN 3D** (convolutions 3D, perte hinge, normalisation spectrale), qui génère une forme en **1 passage** ;
- une **diffusion 3D** (U-Net 3D, entraînement DDPM, sampling DDIM), qui demande **10 à 100 passages**.

Évaluation : **MMD** (fidélité), **COV** (diversité) et **1-NNA** (indiscernabilité, idéal 50 %), à partir de la distance de Chamfer, plus un tableau de coût complet.

**Plan** : 0. Configuration et machine · 1. Protocole · 2. Rappels · A. Voxels · B. GAN 3D · C. Diffusion 3D · D. Évaluation · E. Coût et frugalité · Questions · Conclusion.
''')

md(r'''
## 0. Configuration et description de la machine
`PYTORCH_ENABLE_MPS_FALLBACK=1` est défini **avant** l'import de torch, comme le demande la fiche pour mps. Les paramètres principaux viennent de variables d'environnement, renseignées par le script de lancement :
- la résolution `R` : 32 par défaut, 16 pour la mise au point ;
- le **budget d'entraînement par modèle**, en minutes ;
- le nombre de graines.
''')

code(r'''
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import math, time, json, copy, platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import psutil

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

OUT = Path(os.environ.get("V3D_OUT", "outputs_3d")); OUT.mkdir(parents=True, exist_ok=True)
R = int(os.environ.get("V3D_RES", "32"))
BUDGET_MIN = float(os.environ.get("V3D_BUDGET_MIN", "30"))       # minutes d'entraînement PAR modèle
N_SEEDS = int(os.environ.get("V3D_SEEDS", "1"))
FAKE = os.environ.get("V3D_FAKE", "0") == "1"                   # tests uniquement : formes synthétiques
_phys = psutil.cpu_count(logical=False) or os.cpu_count()
N_THREADS = int(os.environ.get("DDPM_THREADS", "0") or 0) or max(1, min(6, _phys))
if device.type == "cpu":
    torch.set_num_threads(N_THREADS)
GPU = device.type in ("cuda", "mps")
BATCH_GAN = 32
BATCH_DIFF = 16 if GPU else 8
CHECKPOINTS = [0.25, 0.5, 1.0]                                  # fractions du budget évaluées
SEED = 0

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


def cpu_name():
    try:
        if platform.system() == "Windows":
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        if platform.system() == "Linux":
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "inconnu"


MACHINE = {
    "Système": f"{platform.system()} {platform.release()}",
    "Processeur": cpu_name(),
    "Cœurs physiques / logiques": f"{psutil.cpu_count(logical=False)} / {psutil.cpu_count()}",
    "Threads PyTorch": torch.get_num_threads(),
    "RAM": f"{psutil.virtual_memory().total / 2**30:.1f} Go",
    "Device de calcul": str(device) + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""),
    "PyTorch": torch.__version__,
    "Python": platform.python_version(),
}
display(pd.DataFrame(MACHINE, index=["machine"]).T)
print(f"Résolution {R}^3 = {R**3} voxels | budget {BUDGET_MIN:g} min par modèle | {N_SEEDS} graine(s)")
log_progress(f"Démarrage | R={R} | budget {BUDGET_MIN:g} min/modèle | device={device}")
''')

md(r'''
## 1. Protocole de comparaison équitable

| Élément | Condition commune (ce notebook) |
|---|---|
| Données | ModelNet10, classe *chair*, partitions officielles train/test |
| Résolution | $R^3$, avec $R$ donné par la configuration (32 ; 16 pour la mise au point) |
| Taille des réseaux | générateur et débruiteur de même ordre de grandeur (paramètres comptés en B et C) |
| Budget d'entraînement | **même durée** pour les deux modèles, sur la même machine (temps de calcul pur, évaluations exclues) |
| Évaluation | même nombre de formes (= nombre de chaises de test), mêmes métriques, mêmes graines |

Le discriminateur ne sert qu'à l'entraînement, mais ses paramètres et sa mémoire sont **comptés** dans le coût d'entraînement du GAN.

## 2. Rappels
- **GAN hinge** : $L_D=\mathbb E_x[\max(0,1-D(x))]+\mathbb E_z[\max(0,1+D(G(z)))]$, $L_G=-\mathbb E_z[D(G(z))]$. La normalisation spectrale borne la constante de Lipschitz de $D$.
- **Diffusion 3D** : $x_0\in[-1,1]^{1\times R^3}$, $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon$, $L=\mathbb E\|\epsilon-\epsilon_\theta(x_t,t)\|^2$. Génération DDIM, puis seuillage $\hat x_0>0$.
- **Chamfer** entre les ensembles $P,Q$ de centres de voxels occupés : $d(P,Q)=\frac1{|P|}\sum_p\min_q\|p-q\|^2+\frac1{|Q|}\sum_q\min_p\|q-p\|^2$.
- **MMD** $=\frac1{|S_r|}\sum_{y\in S_r}\min_{x\in S_g}d(x,y)$ (à minimiser) ; **COV** = part des formes réelles qui sont le plus proche voisin d'au moins une forme générée (à maximiser) ; **1-NNA** = précision d'un 1-NN en leave-one-out séparant $S_g$ et $S_r$ (idéal ≈ 50 %).
''')

md(r'''
## Partie A – Préparation des voxels
Les chaises sont chargées avec `torch_geometric`. On échantillonne 20 000 points sur chaque maillage (`SamplePoints`), puis on les voxelise avec la fonction de la fiche : centrage, mise à l'échelle dans un cube, marge de 5 %. Les tenseurs sont enregistrés sur disque : le téléchargement (≈ 450 Mo) et le prétraitement ne sont faits qu'une fois.
''')

code(r'''
def voxelize(points, R=32):
    mins, maxs = points.min(0).values, points.max(0).values
    p = (points - (mins + maxs) / 2) / (maxs - mins).max()        # [-0.5, 0.5]
    idx = ((p * 0.95 + 0.5) * R).long().clamp(0, R - 1)
    v = -torch.ones(1, R, R, R)
    v[0, idx[:, 0], idx[:, 1], idx[:, 2]] = 1.0
    return v


def fake_chairs(n, R, seed):
    """Mode test uniquement : chaises synthétiques (assise, dossier, 4 pieds)."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        v = -torch.ones(1, R, R, R)
        u = lambda a, b: a + (b - a) * torch.rand(1, generator=g).item()
        w, d, h = int(u(0.5, 0.8) * R), int(u(0.5, 0.8) * R), int(u(0.35, 0.5) * R)
        x0, y0 = (R - w) // 2, (R - d) // 2
        th = max(1, R // 16)
        v[0, x0:x0 + w, y0:y0 + d, h:h + th] = 1                                   # assise
        v[0, x0:x0 + w, y0:y0 + th, h:min(R, h + int(u(0.3, 0.5) * R))] = 1       # dossier
        for xx in (x0, x0 + w - th):
            for yy in (y0, y0 + d - th):
                v[0, xx:xx + th, yy:yy + th, 0:h] = 1                              # pieds
        out.append(v)
    return torch.stack(out)


cache_tr, cache_te = OUT / f"chairs_train_{R}.pt", OUT / f"chairs_test_{R}.pt"
t0 = time.time()
if FAKE:
    vox_train, vox_test = fake_chairs(120, R, 0), fake_chairs(24, R, 1)
elif cache_tr.exists() and cache_te.exists():
    vox_train, vox_test = torch.load(cache_tr), torch.load(cache_te)
    print("Voxels rechargés depuis le cache.")
else:
    import torch_geometric.transforms as T
    from torch_geometric.datasets import ModelNet
    root = str(OUT / "data" / "ModelNet10")
    log_progress("[A] Téléchargement / prétraitement de ModelNet10 (une seule fois)...")
    sets = {}
    for train in (True, False):
        torch.manual_seed(SEED)
        ds = ModelNet(root=root, name="10", train=train, transform=T.SamplePoints(20000))
        chairs = [i for i in range(len(ds)) if int(ds.get(i).y) == 2]
        sets[train] = torch.stack([voxelize(ds[i].pos, R) for i in chairs])     # [N, 1, R, R, R]
    vox_train, vox_test = sets[True], sets[False]
    torch.save(vox_train, cache_tr); torch.save(vox_test, cache_te)
print(f"Chaises : {len(vox_train)} train | {len(vox_test)} test | tenseur {tuple(vox_train.shape[1:])} "
      f"| préparation {time.time() - t0:.0f} s")
occ_train = (vox_train > 0).float().mean().item()
print(f"Taux moyen d'occupation : {occ_train * 100:.2f} % des voxels (donc {100 - occ_train * 100:.1f} % de voxels vides)")
log_progress(f"[A] {len(vox_train)} chaises train, {len(vox_test)} test, occupation {occ_train * 100:.2f} %")
''')

code(r'''
def show_voxels(vox, titles, fname, ncol=4, size=2.6, title=""):
    n = len(vox)
    nrow = math.ceil(n / ncol)
    fig = plt.figure(figsize=(ncol * size, nrow * size + 0.4))
    for i, (v, t) in enumerate(zip(vox, titles)):
        ax = fig.add_subplot(nrow, ncol, i + 1, projection="3d")
        occ = (v[0] > 0)
        if occ.sum() > 3000:                                     # forme très pleine : affichage allégé
            occ = F.max_pool3d(occ[None, None].float(), 2)[0, 0] > 0
            t = t + " (affichage 1/2)"
        if occ.any():
            ax.voxels(occ.cpu().numpy(), facecolors="#4c72b0", edgecolor=None)
        ax.set_title(t, fontsize=8); ax.set_axis_off(); ax.view_init(elev=20, azim=-60)
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    fig.savefig(OUT / fname, dpi=100)
    plt.show()


show_voxels([vox_train[i] for i in range(8)],
            [f"train #{i} ({(vox_train[i] > 0).float().mean() * 100:.1f} %)" for i in range(8)],
            "A_chaises_reelles.png", title=f"Chaises voxelisées {R}³ (taux d'occupation)")
''')

md(r'''
### Outils communs : budget de temps et mesure de la mémoire
Les deux modèles s'entraînent dans la **même boucle à budget de temps**. Seul le temps de calcul des itérations est compté : les sauvegardes et les évaluations intermédiaires sont exclues. Les poids sont sauvegardés à 25 %, 50 % et 100 % du budget pour tracer la qualité en fonction du temps d'entraînement. La mémoire maximale correspond au pic de mémoire résidente du processus (ou au pic d'allocation GPU sur CUDA). On la donne aussi relativement à la mémoire mesurée avant l'entraînement.
''')

code(r'''
proc = psutil.Process()

def train_for_budget(step_fn, budget_s, label, snapshot_fn):
    """Appelle step_fn() jusqu'à épuisement du budget de calcul ; snapshot_fn(frac) aux points de contrôle."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    base_rss = proc.memory_info().rss
    peak_rss = base_rss
    train_time, steps = 0.0, 0
    pending = list(CHECKPOINTS)
    last_log = 0.0
    while pending:
        t0 = time.time()
        logs = step_fn()
        sync()
        train_time += time.time() - t0
        steps += 1
        if steps % 5 == 0:
            peak_rss = max(peak_rss, proc.memory_info().rss)
        while pending and train_time >= pending[0] * budget_s:
            snapshot_fn(pending.pop(0), steps, train_time)
        if train_time - last_log > 20 or steps == 1:
            last_log = train_time
            log_progress(f"[{label}] {train_time / 60:5.1f}/{budget_s / 60:g} min  it {steps}  "
                         + "  ".join(f"{k} {v:.4f}" for k, v in logs.items()))
    peak = torch.cuda.max_memory_allocated() if device.type == "cuda" else peak_rss
    return {"itérations": steps, "temps (min)": train_time / 60,
            "mémoire max (Go)": peak / 2**30, "mémoire max - base (Go)": (peak - (0 if device.type == "cuda" else base_rss)) / 2**30}


def n_params(m):
    return sum(p.numel() for p in m.parameters())

X_train_dev = vox_train.to(device)
''')

md(r'''
## Partie B – GAN 3D
Architecture de la fiche, généralisée à $R$ : le générateur part de $(R/8)^3$ (4³ pour $R=32$) et double la résolution trois fois. Le discriminateur divise la résolution par 2 trois fois, avec normalisation spectrale. Perte **hinge**, Adam ($\beta_1=0$, $\beta_2=0{,}9$, lr $2\cdot10^{-4}$), batch de 32.
''')

code(r'''
from torch.nn.utils.parametrizations import spectral_norm as SN

S0 = R // 8

def up(i, o):
    return nn.Sequential(nn.ConvTranspose3d(i, o, 4, 2, 1), nn.BatchNorm3d(o), nn.ReLU())

def down(i, o):
    return nn.Sequential(SN(nn.Conv3d(i, o, 4, 2, 1)), nn.LeakyReLU(0.2))

def make_G():
    return nn.Sequential(
        nn.Linear(128, 128 * S0 ** 3), nn.Unflatten(1, (128, S0, S0, S0)),
        nn.BatchNorm3d(128), nn.ReLU(),
        up(128, 64), up(64, 32),
        nn.ConvTranspose3d(32, 1, 4, 2, 1), nn.Tanh())

def make_D():
    return nn.Sequential(
        down(1, 32), down(32, 64), down(64, 128),
        nn.Flatten(), SN(nn.Linear(128 * S0 ** 3, 1)))

_G, _D = make_G(), make_D()
print(f"G : {n_params(_G):,} paramètres | D : {n_params(_D):,} paramètres | sortie G : {tuple(_G(torch.randn(2, 128)).shape)}")
del _G, _D


def train_gan(seed, budget_s, tag=""):
    torch.manual_seed(seed)
    G, D = make_G().to(device), make_D().to(device)
    optG = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.0, 0.9))
    optD = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.0, 0.9))
    hist, snaps = [], {}
    z_fixed = torch.randn(4, 128, generator=torch.Generator().manual_seed(123)).to(device)

    def step():
        x = X_train_dev[torch.randint(0, X_train_dev.size(0), (BATCH_GAN,), device=device)]
        z = torch.randn(BATCH_GAN, 128, device=device)
        fake = G(z)
        loss_d = F.relu(1 - D(x)).mean() + F.relu(1 + D(fake.detach())).mean()
        optD.zero_grad(set_to_none=True); loss_d.backward(); optD.step()
        loss_g = -D(fake).mean()
        optG.zero_grad(set_to_none=True); loss_g.backward(); optG.step()
        hist.append((loss_d.item(), loss_g.item()))
        return {"L_D": loss_d.item(), "L_G": loss_g.item()}

    def snapshot(frac, steps, ttime):
        snaps[frac] = {"state": copy.deepcopy(G.state_dict()), "minutes": ttime / 60, "itérations": steps}
        torch.save(snaps[frac]["state"], OUT / f"G{tag}_{int(frac * 100)}.pt")
        G.eval()
        with torch.no_grad():
            snaps[frac]["fixed"] = G(z_fixed).cpu()
        G.train()

    stats = train_for_budget(step, budget_s, f"B GAN{tag}", snapshot)
    stats["paramètres (entraînement, G + D)"] = n_params(G) + n_params(D)
    stats["paramètres (génération)"] = n_params(G)
    return G, hist, snaps, stats


budget_s = BUDGET_MIN * 60
G, gan_hist, gan_snaps, gan_stats = train_gan(SEED, budget_s)
print(gan_stats)
''')

code(r'''
h = np.array(gan_hist)
w = min(100, len(h))
plt.figure(figsize=(8, 3.8))
for k, name in ((0, "L_D"), (1, "L_G")):
    plt.plot(h[:, k], alpha=.15)
    plt.plot(np.arange(w - 1, len(h)), np.convolve(h[:, k], np.ones(w) / w, mode="valid"), label=name)
plt.xlabel("itération"); plt.title("GAN 3D : pertes hinge (moyenne glissante)"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "B_pertes_gan.png", dpi=110); plt.show()

vox, titles = [], []
for frac in CHECKPOINTS:
    for j in range(4):
        vox.append(gan_snaps[frac]["fixed"][j]); titles.append(f"{gan_snaps[frac]['minutes']:.0f} min, z{j}")
show_voxels(vox, titles, "B_bruit_fixe.png", ncol=4, title="GAN : mêmes 4 bruits z aux points de contrôle")
''')

md(r'''
**Signes d'effondrement de modes à surveiller** :
- $L_D$ qui tombe à 0 pendant que $L_G$ explose : D gagne, G ne reçoit plus de gradient utile ;
- des formes générées presque identiques pour des $z$ différents ;
- une **COV** faible, ou une **diversité** (distance moyenne entre formes générées) bien inférieure à celle des formes réelles.

Ces indicateurs sont mesurés en partie D.
''')

md(r'''
## Partie C – Diffusion 3D
U-Net 3D à trois résolutions ($R^3$, $(R/2)^3$, $(R/4)^3$, soit 32³, 16³, 8³) avec 32, 64 et 128 canaux, GroupNorm, SiLU, embedding temporel sinusoïdal et connexions de saut. $T=1000$, $\beta$ linéaire de $10^{-4}$ à $0.02$, AdamW, batch de 8 (16 sur GPU), **EMA** des poids (avec montée progressive du taux, utile quand le nombre d'itérations est faible).
''')

code(r'''
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half - 1))
        args = t.float()[:, None] * freqs[None, :]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ResBlock3D(nn.Module):
    def __init__(self, i, o, t_dim):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, i), nn.Conv3d(i, o, 3, padding=1)
        self.tp = nn.Linear(t_dim, o)
        self.n2, self.c2 = nn.GroupNorm(8, o), nn.Conv3d(o, o, 3, padding=1)
        self.skip = nn.Conv3d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x, te):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.tp(F.silu(te))[:, :, None, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class UNet3D(nn.Module):
    def __init__(self, ch=(32, 64, 128), t_dim=128):
        super().__init__()
        c1, c2, c3 = ch
        self.time_mlp = nn.Sequential(SinusoidalPosEmb(c1), nn.Linear(c1, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.inc = nn.Conv3d(1, c1, 3, padding=1)
        self.d1 = ResBlock3D(c1, c1, t_dim)                     # R^3
        self.ds1 = nn.Conv3d(c1, c1, 4, 2, 1)                   # -> (R/2)^3
        self.d2 = ResBlock3D(c1, c2, t_dim)
        self.ds2 = nn.Conv3d(c2, c2, 4, 2, 1)                   # -> (R/4)^3
        self.m1, self.m2 = ResBlock3D(c2, c3, t_dim), ResBlock3D(c3, c3, t_dim)
        self.us2 = nn.ConvTranspose3d(c3, c2, 4, 2, 1)          # -> (R/2)^3
        self.u2 = ResBlock3D(c2 + c2, c2, t_dim)
        self.us1 = nn.ConvTranspose3d(c2, c1, 4, 2, 1)          # -> R^3
        self.u1 = ResBlock3D(c1 + c1, c1, t_dim)
        self.out = nn.Sequential(nn.GroupNorm(8, c1), nn.SiLU(), nn.Conv3d(c1, 1, 3, padding=1))

    def forward(self, x, t):
        te = self.time_mlp(t)
        h1 = self.d1(self.inc(x), te)
        h2 = self.d2(self.ds1(h1), te)
        m = self.m2(self.m1(self.ds2(h2), te), te)
        u2 = self.u2(torch.cat([self.us2(m), h2], 1), te)
        u1 = self.u1(torch.cat([self.us1(u2), h1], 1), te)
        return self.out(u1)


T = 1000
alpha_bar = torch.cumprod(1 - torch.linspace(1e-4, 0.02, T), 0).to(device)


def diffusion_loss(model, x0, alpha_bar):
    t = torch.randint(0, len(alpha_bar), (x0.size(0),), device=x0.device)
    a = alpha_bar[t].view(-1, 1, 1, 1, 1)
    noise = torch.randn_like(x0)
    xt = a.sqrt() * x0 + (1 - a).sqrt() * noise                 # construire x_t
    return F.mse_loss(model(xt, t), noise)                      # prédire le bruit, MSE


_u = UNet3D()
print(f"U-Net 3D : {n_params(_u):,} paramètres | sortie {tuple(_u(torch.randn(1, 1, R, R, R), torch.tensor([5])).shape)}")
del _u


def train_diffusion(seed, budget_s, tag=""):
    torch.manual_seed(seed)
    net = UNet3D().to(device)
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4)
    hist, snaps, n = [], {}, [0]

    def step():
        x0 = X_train_dev[torch.randint(0, X_train_dev.size(0), (BATCH_DIFF,), device=device)]
        loss = diffusion_loss(net, x0, alpha_bar)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        n[0] += 1
        dec = min(0.999, (1 + n[0]) / (10 + n[0]))
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.mul_(dec).add_(p, alpha=1 - dec)
        hist.append(loss.item())
        return {"loss": loss.item()}

    def snapshot(frac, steps, ttime):
        snaps[frac] = {"state": copy.deepcopy(ema.state_dict()), "minutes": ttime / 60, "itérations": steps}
        torch.save(snaps[frac]["state"], OUT / f"unet3d{tag}_{int(frac * 100)}.pt")

    stats = train_for_budget(step, budget_s, f"C diffusion{tag}", snapshot)
    stats["paramètres (entraînement)"] = n_params(net)
    stats["paramètres (génération)"] = n_params(net)
    return ema, hist, snaps, stats


ema3d, diff_hist, diff_snaps, diff_stats = train_diffusion(SEED, budget_s)
print(diff_stats)
w = min(100, len(diff_hist))
plt.figure(figsize=(8, 3.8))
plt.plot(diff_hist, alpha=.2)
plt.plot(np.arange(w - 1, len(diff_hist)), np.convolve(diff_hist, np.ones(w) / w, mode="valid"))
plt.yscale("log"); plt.xlabel("itération"); plt.ylabel("MSE sur le bruit")
plt.title("Diffusion 3D : perte d'entraînement"); plt.grid(alpha=.3, which="both")
plt.tight_layout(); plt.savefig(OUT / "C_perte_diffusion.png", dpi=110); plt.show()
''')

md(r'''
### C.3 / C.4 – DDIM adapté aux tenseurs 5D, génération avec 10, 25, 50 et 100 étapes
''')

code(r'''
@torch.no_grad()
def sample_ddim3d(net, x_T, steps=50, eta=0.0):
    times = torch.linspace(len(alpha_bar) - 1, 0, steps).long().tolist()
    x = x_T
    for t, s in zip(times, times[1:] + [-1]):
        a_t = alpha_bar[t]
        a_s = alpha_bar[s] if s >= 0 else torch.ones_like(a_t)
        eps = net(x, torch.full((x.size(0),), t, device=x.device, dtype=torch.long))
        x0_hat = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
        sigma = eta * ((1 - a_s) / (1 - a_t)).sqrt() * (1 - a_t / a_s).sqrt()
        x = a_s.sqrt() * x0_hat + (1 - a_s - sigma ** 2).clamp(min=0).sqrt() * eps
        if eta > 0 and s >= 0:
            x = x + sigma * torch.randn_like(x)
    return x                                                     # au dernier pas, x = x0_hat


def binarize(x):
    return torch.where(x > 0, 1.0, -1.0)                          # seuillage x0_hat > 0


@torch.no_grad()
def gen_diffusion(net, n, steps, seed=0, batch=10):
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(0, n, batch):
        b = min(batch, n - i)
        out.append(binarize(sample_ddim3d(net, torch.randn(b, 1, R, R, R, generator=g).to(device), steps)).cpu())
    return torch.cat(out)


@torch.no_grad()
def gen_gan(G_, n, seed=0, batch=50):
    G_.eval()
    g = torch.Generator().manual_seed(seed)
    out = [binarize(G_(torch.randn(min(batch, n - i), 128, generator=g).to(device))).cpu() for i in range(0, n, batch)]
    return torch.cat(out)


vis = []
for steps in (10, 25, 50, 100):
    t0 = time.time()
    xs = gen_diffusion(ema3d, 4, steps, seed=5)
    log_progress(f"[C] DDIM {steps} étapes : 4 formes en {time.time() - t0:.0f}s")
    vis += [(xs[j], f"DDIM {steps}, graine {j}") for j in range(4)]
show_voxels([v for v, _ in vis], [t for _, t in vis], "C_ddim_etapes.png", ncol=4,
            title="Diffusion 3D : mêmes bruits initiaux, 10 / 25 / 50 / 100 étapes")
''')

md(r'''
## Partie D – Évaluation
On génère **autant de formes qu'il y a de chaises de test**, avec chaque modèle. Les formes sont converties en nuages de points (au plus 512 centres de voxels occupés, fonction de la fiche), puis comparées par distance de Chamfer. Les distances sont exprimées en unités de la grille normalisée $[0,1]^3$. Une forme vide est envoyée très loin, ce qui la pénalise fortement.
''')

code(r'''
def to_points(v, n=512):
    p = (v[0] > 0).nonzero().float() / v.shape[-1]
    if len(p) == 0:                                              # forme vide
        return torch.full((1, 3), 10.0)
    g = torch.Generator().manual_seed(0)
    return p[torch.randperm(len(p), generator=g)[:n]]


def chamfer(p, q):
    d = torch.cdist(p, q) ** 2
    return d.min(1).values.mean() + d.min(0).values.mean()


@torch.no_grad()
def pairwise(A, B, symmetric=False):
    M = torch.zeros(len(A), len(B))
    for i, a in enumerate(A):
        for j in range(i + 1 if symmetric else 0, len(B)):
            M[i, j] = chamfer(a, B[j])
            if symmetric:
                M[j, i] = M[i, j]
    return M


real_pts = [to_points(v) for v in vox_test]
NR = len(real_pts)
D_rr = pairwise(real_pts, real_pts, symmetric=True)


def evaluate(gen_vox):
    gp = [to_points(v) for v in gen_vox]
    D_gr = pairwise(gp, real_pts)
    D_gg = pairwise(gp, gp, symmetric=True)
    mmd = D_gr.min(0).values.mean().item()
    cov = len(set(D_gr.argmin(1).tolist())) / NR
    full = torch.cat([torch.cat([D_gg, D_gr], 1), torch.cat([D_gr.T, D_rr], 1)], 0)
    full.fill_diagonal_(float("inf"))
    lab = torch.cat([torch.zeros(len(gp)), torch.ones(NR)])
    nna = (lab[full.argmin(1)] == lab).float().mean().item()
    iu = torch.triu_indices(len(gp), len(gp), 1)
    occ = (gen_vox > 0).float().mean().item()
    empty = ((gen_vox > 0).flatten(1).sum(1) == 0).float().mean().item()
    return {"MMD (x1e-3)": mmd * 1e3, "COV (%)": cov * 100, "1-NNA (%)": nna * 100,
            "diversité (Chamfer moyen entre formes générées, x1e-3)": D_gg[iu[0], iu[1]].mean().item() * 1e3,
            "occupation (%)": occ * 100, "formes vides (%)": empty * 100}


iu_r = torch.triu_indices(NR, NR, 1)
DIV_REAL = D_rr[iu_r[0], iu_r[1]].mean().item() * 1e3
g = torch.Generator().manual_seed(SEED)
ref_vox = vox_train[torch.randperm(len(vox_train), generator=g)[:NR]]
ref_scores = evaluate(ref_vox)
print(f"{NR} formes de test | diversité des formes réelles (Chamfer moyen) : {DIV_REAL:.2f} x1e-3")
print("Référence (sous-ensemble réel d'entraînement à la place de S_g) :", {k: round(v, 2) for k, v in ref_scores.items()})
log_progress("[D] référence calculée")
''')

code(r'''
results, gen_final, gen_time = [], {}, {}

def run_eval(name, gen_fn, nfe, minutes):
    t0 = time.time()
    vox = gen_fn()
    sync(); dt = time.time() - t0
    sc = evaluate(vox)
    results.append({"modèle": name, "minutes d'entraînement": minutes, "NFE / forme": nfe,
                    "temps / forme (s)": dt / len(vox), **sc})
    log_progress(f"[D] {name} ({minutes:.0f} min) : MMD {sc['MMD (x1e-3)']:.2f}, COV {sc['COV (%)']:.0f} %, 1-NNA {sc['1-NNA (%)']:.0f} %")
    return vox, dt / len(vox)

# Qualité en fonction du temps d'entraînement (points de contrôle) : GAN et DDIM 10
for frac in CHECKPOINTS:
    Gk = make_G().to(device); Gk.load_state_dict(gan_snaps[frac]["state"])
    v, tg = run_eval("GAN 3D", lambda: gen_gan(Gk, NR, seed=1), 1, gan_snaps[frac]["minutes"])
    Uk = UNet3D().to(device); Uk.load_state_dict(diff_snaps[frac]["state"]); Uk.eval()
    vd, td = run_eval("Diffusion DDIM 10", lambda: gen_diffusion(Uk, NR, 10, seed=1), 10, diff_snaps[frac]["minutes"])
    if frac == 1.0:
        gen_final["GAN 3D"], gen_time["GAN 3D"] = v, tg
        gen_final["DDIM 10"], gen_time["DDIM 10"] = vd, td

# Modèle final : DDIM 50
vd50, td50 = run_eval("Diffusion DDIM 50", lambda: gen_diffusion(ema3d, NR, 50, seed=1), 50, diff_snaps[1.0]["minutes"])
gen_final["DDIM 50"], gen_time["DDIM 50"] = vd50, td50
dfR = pd.DataFrame(results)
dfR.to_csv(OUT / "D_resultats.csv", index=False)
display(dfR.style.format(precision=2))
''')

code(r'''
show_voxels([gen_final[k][j] for k in ("GAN 3D", "DDIM 10", "DDIM 50") for j in range(4)],
            [f"{k} #{j}" for k in ("GAN 3D", "DDIM 10", "DDIM 50") for j in range(4)],
            "D_formes_generees.png", ncol=4, title="Formes générées par les modèles finaux")
''')

md(r'''
### D.4 Mémorisation : plus proche voisin dans l'entraînement
Pour quelques formes générées, on cherche la chaise d'entraînement la plus proche (Chamfer). On compare cette distance à la distance typique entre une chaise de **test** réelle et son plus proche voisin d'entraînement. Si les formes générées sont nettement **plus proches** de l'entraînement que de vraies formes nouvelles, le modèle recopie.
''')

code(r'''
train_pts = [to_points(v) for v in vox_train]
nn_test = pairwise(real_pts[:min(30, NR)], train_pts).min(1).values
med_test = nn_test.median().item()
rows, vox_pairs, titles = [], [], []
for k in ("GAN 3D", "DDIM 50"):
    for j in range(3):
        gpj = to_points(gen_final[k][j])
        d = pairwise([gpj], train_pts)[0]
        jn = d.argmin().item()
        rows.append({"modèle": k, "forme": j, "distance au plus proche voisin d'entraînement (x1e-3)": d[jn].item() * 1e3,
                     "rapport à la médiane test→train": d[jn].item() / med_test})
        vox_pairs += [gen_final[k][j], vox_train[jn]]
        titles += [f"{k} #{j}", f"voisin train #{jn} (d={d[jn] * 1e3:.2f})"]
print(f"Médiane des distances test réel → plus proche voisin d'entraînement : {med_test * 1e3:.2f} x1e-3")
display(pd.DataFrame(rows).style.format(precision=2))
show_voxels(vox_pairs, titles, "D_memorisation.png", ncol=4, title="Forme générée et son plus proche voisin d'entraînement")
log_progress("[D] évaluation terminée")
''')

md(r'''
### Graines supplémentaires (question 2)
Si `N_SEEDS > 1`, les deux modèles sont réentraînés avec d'autres graines, avec le même budget. Seul le modèle final est évalué (DDIM 10 pour la diffusion), pour mesurer la variabilité.
''')

code(r'''
seed_rows = []
if N_SEEDS > 1:
    for sd in range(1, N_SEEDS):
        Gs, _, _, _ = train_gan(sd, budget_s, tag=f"_s{sd}")
        sc = evaluate(gen_gan(Gs, NR, seed=1)); seed_rows.append({"modèle": "GAN 3D", "graine": sd, **sc})
        Us, _, _, _ = train_diffusion(sd, budget_s, tag=f"_s{sd}")
        sc = evaluate(gen_diffusion(Us, NR, 10, seed=1)); seed_rows.append({"modèle": "DDIM 10", "graine": sd, **sc})
    for k, name in (("GAN 3D", "GAN 3D"), ("DDIM 10", "Diffusion DDIM 10")):
        r0 = dfR[(dfR["modèle"] == name)].iloc[-1]
        seed_rows.append({"modèle": k, "graine": 0, **{c: r0[c] for c in ref_scores}})
    dfSeeds = pd.DataFrame(seed_rows).sort_values(["modèle", "graine"])
    display(dfSeeds.style.format(precision=2))
    display(dfSeeds.groupby("modèle")[["MMD (x1e-3)", "COV (%)", "1-NNA (%)"]].agg(["mean", "std"]).round(2))
else:
    print("Une seule graine (V3D_SEEDS=1) : variabilité entre graines non mesurée, faute de budget.")
''')

md(r'''
## Partie E – Coût et frugalité
''')

code(r'''
final = {r["modèle"]: r for r in results if r["minutes d'entraînement"] == max(x["minutes d'entraînement"] for x in results if x["modèle"] == r["modèle"])}
fg, f10, f50 = final["GAN 3D"], final["Diffusion DDIM 10"], final["Diffusion DDIM 50"]
cost = pd.DataFrame({
    "GAN 3D": [f"{gan_stats['paramètres (génération)']:,} (G) ; {gan_stats['paramètres (entraînement, G + D)']:,} avec D",
               f"{gan_stats['mémoire max (Go)']:.2f} Go (+{gan_stats['mémoire max - base (Go)']:.2f})",
               f"{gan_stats['temps (min)']:.1f} min ({gan_stats['itérations']} it.)",
               f"{fg['temps / forme (s)']:.4f} s", "1",
               f"{fg['MMD (x1e-3)']:.2f}", f"{fg['COV (%)']:.0f}", f"{fg['1-NNA (%)']:.0f}"],
    "DDIM 10": [f"{diff_stats['paramètres (génération)']:,}",
                f"{diff_stats['mémoire max (Go)']:.2f} Go (+{diff_stats['mémoire max - base (Go)']:.2f})",
                f"{diff_stats['temps (min)']:.1f} min ({diff_stats['itérations']} it.)",
                f"{f10['temps / forme (s)']:.3f} s", "10",
                f"{f10['MMD (x1e-3)']:.2f}", f"{f10['COV (%)']:.0f}", f"{f10['1-NNA (%)']:.0f}"],
    "DDIM 50": [f"{diff_stats['paramètres (génération)']:,}",
                f"{diff_stats['mémoire max (Go)']:.2f} Go (+{diff_stats['mémoire max - base (Go)']:.2f})",
                f"{diff_stats['temps (min)']:.1f} min (même modèle)",
                f"{f50['temps / forme (s)']:.3f} s", "50",
                f"{f50['MMD (x1e-3)']:.2f}", f"{f50['COV (%)']:.0f}", f"{f50['1-NNA (%)']:.0f}"],
}, index=["Paramètres utilisés à la génération", "Mémoire maximale à l'entraînement (RSS ; + au-dessus de la base)",
          "Durée d'entraînement", "Temps par forme générée", "Évaluations du réseau par forme",
          "MMD (x1e-3, ↓)", "COV (%, ↑)", "1-NNA (%, idéal 50)"])
ref_row = pd.Series([ "–", "–", "–", "–", "–", f"{ref_scores['MMD (x1e-3)']:.2f}", f"{ref_scores['COV (%)']:.0f}",
                      f"{ref_scores['1-NNA (%)']:.0f}"], index=cost.index, name="Référence réelle")
cost["Référence (réel train)"] = ref_row
cost.to_csv(OUT / "E_tableau_cout.csv")
print("Machine :", MACHINE["Processeur"], "|", MACHINE["RAM"], "|", MACHINE["Device de calcul"], "|", MACHINE["Système"])
display(cost)
''')

code(r'''
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for k, ax in zip(["MMD (x1e-3)", "COV (%)", "1-NNA (%)"], axes):
    for name, mk in (("GAN 3D", "o"), ("Diffusion DDIM 10", "s")):
        sub = dfR[dfR["modèle"] == name]
        ax.plot(sub["minutes d'entraînement"], sub[k], marker=mk, label=name)
    sub = dfR[dfR["modèle"] == "Diffusion DDIM 50"]
    ax.scatter(sub["minutes d'entraînement"], sub[k], marker="*", s=120, color="tab:red", label="Diffusion DDIM 50", zorder=3)
    ax.axhline(ref_scores[k], ls=":", color="gray", label="référence réelle")
    if k == "1-NNA (%)":
        ax.axhline(50, ls="--", color="k", lw=.8, label="idéal 50 %")
    ax.set_xlabel("minutes d'entraînement"); ax.set_title(k); ax.grid(alpha=.3); ax.legend(fontsize=8)
fig.suptitle(f"Qualité en fonction de la durée d'entraînement ({R}³, {MACHINE['Device de calcul']})")
plt.tight_layout(); plt.savefig(OUT / "E_qualite_vs_temps.png", dpi=110); plt.show()
log_progress("Partie E terminée")
''')

md(r'''
## Questions d'analyse
Les réponses s'appuient sur le tableau E et les courbes. La cellule suivante résume automatiquement **vos** mesures : relisez-la avec ces réponses.

**1. Quel modèle donne les meilleurs résultats avec un budget court ? Le classement change-t-il avec plus de temps ?**
Avec un budget court, le **GAN** fait souvent un nombre d'itérations bien plus grand (une itération coûte moins cher qu'une itération du U-Net 3D sur des $R^3$ voxels). Il produit vite des formes grossières mais « pleines ». La diffusion apprend plus lentement, mais régulièrement, sans instabilité : sa perte décroît de façon monotone. Avec plus de temps, la diffusion rattrape et dépasse généralement le GAN en **couverture** (COV) et en **1-NNA**, parce qu'elle modélise toute la distribution au lieu de quelques modes. Le classement à **votre** budget est donné par la courbe « qualité en fonction du temps » : il faut regarder la pente de chaque courbe, pas seulement le dernier point.

**2. Lequel est le plus stable vis-à-vis de la graine et des hyperparamètres ?**
La diffusion : son objectif est une **régression** (MSE) sans jeu à deux joueurs, donc sans oscillation ni effondrement brutal, et peu sensible au taux d'apprentissage. Le GAN dépend fortement de l'équilibre entre G et D (lr, $\beta$, normalisation spectrale, batch) ainsi que de la graine. Ce notebook l'a mesuré seulement si plusieurs graines ont été demandées (section « Graines supplémentaires ») ; sinon il faut le signaler comme une limite.

**3. Pourquoi la diffusion coûte-t-elle plus cher à la génération ?**
Une forme demande **un passage du U-Net par pas de sampling** (10 à 100 NFE), contre **un seul** passage du générateur pour le GAN. En plus, le U-Net 3D travaille à pleine résolution $R^3$ avec des connexions de saut, alors que le générateur part de $4^3$. Le temps par forme du tableau E le montre : il est proportionnel au nombre d'étapes DDIM.

**4. Observez-vous un effondrement de modes ? Quelle métrique le révèle ?**
La **COV** est la métrique clé : un modèle qui ne produit que quelques modes ne couvre qu'une petite partie des chaises réelles. La **diversité** (distance moyenne entre formes générées) le confirme si elle est très inférieure à celle des formes réelles. Le **1-NNA** élevé (proche de 100 %) le confirme aussi, car les formes générées sont alors toutes regroupées au même endroit. Le **MMD** seul ne le voit pas : quelques bonnes formes suffisent à obtenir un MMD correct. À regarder aussi : la grille « bruit fixe » du GAN (formes identiques pour des $z$ différents).

**5. Effet de la forte proportion de voxels vides.**
Plus de 95 % des voxels sont vides (taux d'occupation en partie A) :
- **Diffusion** : la MSE est dominée par les voxels vides, faciles à prédire. Le signal utile, la surface de la chaise, pèse peu dans la perte, et le seuillage $\hat x_0>0$ peut donner des formes trouées ou bruitées.
- **GAN** : il existe une solution triviale proche de « tout vide », et le discriminateur doit apprendre à la rejeter. Le GAN peut aussi produire des **formes vides ou dégénérées** (colonne « formes vides »).
- **Calcul** : c'est surtout un gaspillage, puisque 95 % des calculs portent sur de l'espace vide, et ce coût croît en $R^3$.

**6. Quelles économies apporteraient une diffusion latente 3D, des nuages de points ou des convolutions creuses ?**
- **Diffusion latente 3D** : un autoencodeur $32^3\to4\times8^3$ divise par 16 le nombre de valeurs à débruiter, donc à peu près le coût par pas et la mémoire.
- **Nuages de points** : on ne représente que la surface, avec quelques milliers de points au lieu de $R^3$ cases. Le coût croît avec la surface ($\sim R^2$) et non plus avec le volume.
- **Convolutions creuses** (MinkowskiEngine, spconv) : on ne calcule que sur les voxels occupés (≈ 5 %), ce qui permet des résolutions de $64^3$ ou $128^3$ inaccessibles en dense.

**7. Quel modèle choisir pour générer des milliers de formes ? Et avec une seule nuit d'entraînement ?**
- **Des milliers de formes** : si la qualité du GAN est acceptable, il est imbattable en coût de génération (1 NFE, des millisecondes par forme). Sinon, une diffusion avec **peu de pas DDIM** (10–25), voire distillée, si sa couverture est nettement meilleure.
- **Une seule nuit d'entraînement** (≈ 8 h, soit plus que notre budget) : la diffusion est le choix le plus sûr. Elle est stable, sans réglage fin d'hyperparamètres, et sa qualité continue de progresser avec le temps, alors qu'un GAN peut diverger ou s'effondrer sans surveillance. On la sauvegarde régulièrement, et on choisit le nombre d'étapes DDIM au moment de la génération.
''')

code(r'''
print("=== Synthèse automatique de VOS mesures ===\n")
print(f"Machine : {MACHINE['Processeur']} | {MACHINE['RAM']} | {MACHINE['Device de calcul']} | {MACHINE['Système']}")
print(f"Budget : {BUDGET_MIN:g} min par modèle, résolution {R}^3, {NR} formes évaluées\n")
print(f"GAN : {gan_stats['itérations']} itérations | diffusion : {diff_stats['itérations']} itérations "
      f"(rapport {gan_stats['itérations'] / max(1, diff_stats['itérations']):.1f}x en faveur du GAN)")
for name in ("GAN 3D", "Diffusion DDIM 10"):
    sub = dfR[dfR["modèle"] == name]
    print(f"\n{name} - évolution avec le temps d'entraînement :")
    for _, r in sub.iterrows():
        mins = r["minutes d'entraînement"]
        print(f"  {mins:5.1f} min : MMD {r['MMD (x1e-3)']:.2f} | COV {r['COV (%)']:.0f} % | 1-NNA {r['1-NNA (%)']:.0f} % "
              f"| vides {r['formes vides (%)']:.0f} %")
print(f"\nDiffusion DDIM 50 (final) : MMD {f50['MMD (x1e-3)']:.2f} | COV {f50['COV (%)']:.0f} % | 1-NNA {f50['1-NNA (%)']:.0f} %")
print(f"Référence réelle         : MMD {ref_scores['MMD (x1e-3)']:.2f} | COV {ref_scores['COV (%)']:.0f} % | 1-NNA {ref_scores['1-NNA (%)']:.0f} %")
best_cov = max((fg, "GAN 3D"), (f10, "DDIM 10"), (f50, "DDIM 50"), key=lambda r: r[0]["COV (%)"])[1]
best_mmd = min((fg, "GAN 3D"), (f10, "DDIM 10"), (f50, "DDIM 50"), key=lambda r: r[0]["MMD (x1e-3)"])[1]
best_nna = min((fg, "GAN 3D"), (f10, "DDIM 10"), (f50, "DDIM 50"), key=lambda r: abs(r[0]["1-NNA (%)"] - 50))[1]
print(f"\nMeilleur MMD : {best_mmd} | meilleure COV : {best_cov} | 1-NNA le plus proche de 50 % : {best_nna}")
print(f"Temps par forme : GAN {fg['temps / forme (s)'] * 1000:.1f} ms | DDIM 10 {f10['temps / forme (s)']:.2f} s | DDIM 50 {f50['temps / forme (s)']:.2f} s "
      f"-> diffusion DDIM 50 = {f50['temps / forme (s)'] / max(fg['temps / forme (s)'], 1e-9):.0f}x plus lente")
print(f"Diversité réelle {DIV_REAL:.2f} | GAN {fg['diversité (Chamfer moyen entre formes générées, x1e-3)']:.2f} | "
      f"DDIM 50 {f50['diversité (Chamfer moyen entre formes générées, x1e-3)']:.2f}  (x1e-3)")
log_progress("Notebook terminé.")
''')

md(r'''
## Conclusion : quel modèle choisir, dans quelles conditions, et limites

**Choix.**
- Si le **coût de génération** domine (générer des milliers de formes, de l'interactif, de l'embarqué), le **GAN 3D** l'emporte : 1 passage par forme, des millisecondes. Cela suppose que sa couverture (COV) soit acceptable et qu'on puisse surveiller son entraînement.
- Si la **qualité de la distribution** (couverture, absence d'effondrement) et la **robustesse de l'entraînement** comptent davantage, ou si l'entraînement peut durer sans surveillance (une nuit), la **diffusion 3D** est préférable. Son coût de génération se règle ensuite par le nombre d'étapes DDIM : 10 pas offrent déjà un bon compromis, 50 pas améliorent la fidélité si le budget le permet.
- Avec un budget **court** et une machine modeste (comme ici), la comparaison doit se faire sur la **courbe qualité en fonction du temps**, et pas seulement sur le dernier point. Le modèle qui progresse le plus vite n'est pas forcément celui qui va le plus loin.

**Limites de cette comparaison.**
- Le budget est **très court** devant les 2 h par modèle de la fiche, a fortiori devant les références de la littérature. Les deux modèles sont loin de la convergence, et les conclusions peuvent s'inverser avec plus de temps.
- **Une seule graine** par défaut : la variabilité, surtout celle du GAN, n'est pas quantifiée.
- Il n'y a que ≈ 100 chaises de test : MMD, COV et 1-NNA sont bruités. Avec une seule classe et une résolution faible, les détails fins (barreaux, accoudoirs) disparaissent dès la voxelisation.
- La mémoire est le pic de mémoire résidente du **processus** sur CPU (données comprises) : c'est une mesure approximative.
- Les métriques reposent sur la distance de Chamfer entre centres de voxels, sous-échantillonnés à 512 points : elle est sensible au bruit et aux points isolés, et ne mesure ni la cohérence structurelle ni la plausibilité physique d'une chaise.
''')

nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "ddpm-venv", "display_name": "Python (TP DDPM .venv)", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
out = sys.argv[1] if len(sys.argv) > 1 else "diffusion3d_vs_gan3d_tp.ipynb"
nbformat.write(nb, out)
print("Notebook écrit :", out)