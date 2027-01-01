<#
=====================================================================
  TP DDPM - Modeles de diffusion (installation + execution complete)
=====================================================================
  Ce script fait tout, dans l'ordre :
    1. Verifie Python (3.10 a 3.13). S'il manque : installation de Python 3.12
       (winget, sinon installeur officiel python.org), pour l'utilisateur courant.
    2. Verifie le runtime Visual C++ (requis par PyTorch). S'il manque : installation.
    3. Cree un environnement virtuel isole (.venv) dans le dossier du projet.
    4. Installe PyTorch (version CUDA si une carte NVIDIA est detectee, sinon CPU)
       + numpy, pandas, openpyxl, matplotlib, jupyter.
    5. Genere le notebook du TP (ddpm_tp.ipynb) : rappels, parties A a E,
       courbes, images generees, reponses aux questions, discussion.
    6. Execute le notebook en entier, l'exporte en HTML et ouvre le resultat.

  Utilisation (PowerShell ISE) :
    - Ouvrir ce fichier dans PowerShell ISE, puis F5.
    - Si l'execution de scripts est bloquee, lancer d'abord dans la console :
        Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
    - Dataset : Fashion-MNIST est telecharge automatiquement (rien a fournir).
      Pour utiliser un fichier .xlsx a la place : -DatasetPath chemin\du\fichier.xlsx

  Parametres optionnels (en console : .\TP_DDPM_setup_and_run.ps1 -TrainSteps 4000) :
    -DatasetPath   chemin d'un fichier .xlsx (optionnel)
    -ProjectDir    dossier du projet (defaut : Documents\TP_DDPM)
    -TrainSteps    iterations d'entrainement par modele (0 = auto : 2000 CPU / 8000 GPU)
    -SkipScaledRun ne pas entrainer le 3e modele (experience complementaire)
=====================================================================
#>

param(
    [string]$DatasetPath = "",
    [string]$ProjectDir  = (Join-Path ([Environment]::GetFolderPath("MyDocuments")) "TP_DDPM"),
    [int]$TrainSteps     = 0,
    [switch]$SkipScaledRun
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
try { Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force } catch {}

# --------------------------------------------------------------------
# Fonctions utilitaires
# --------------------------------------------------------------------
function Write-Step($n, $msg) {
    Write-Host ""
    Write-Host "===== [$n] $msg =====" -ForegroundColor Cyan
}
function Write-Ok($msg)   { Write-Host "  [OK] $msg" -ForegroundColor Green }
function Write-Info($msg) { Write-Host "  $msg" -ForegroundColor Gray }
function Write-Warn2($msg){ Write-Host "  [!] $msg" -ForegroundColor Yellow }

# Lance un programme externe. PowerShell ISE transforme tout texte ecrit sur
# stderr (ex. avertissements de pip) en erreur : on le neutralise ici et on
# ne juge la reussite que sur le code de sortie.
function Invoke-Native {
    param([string]$Exe, [string[]]$Arguments, [string]$StepName)
    Write-Host "  > $Exe $($Arguments -join ' ')" -ForegroundColor DarkGray
    $old = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $Exe @Arguments 2>&1 | ForEach-Object {
            $line = if ($_ -is [System.Management.Automation.ErrorRecord]) { $_.Exception.Message } else { "$_" }
            if ($line -eq "System.Management.Automation.RemoteException") { $line = "" }
            Write-Host "    $line"
        }
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $old
    }
    if ($code -ne 0) { throw "L'etape '$StepName' a echoue (code de sortie $code)." }
}

function Update-SessionPath {
    $machine = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $user    = [Environment]::GetEnvironmentVariable("Path", "User")
    $env:Path = "$machine;$user"
}

# Renvoie le chemin de python.exe s'il est en version 3.10-3.13, sinon $null
function Test-PythonExe([string]$exe) {
    if (-not $exe -or -not (Test-Path $exe)) { return $null }
    if ($exe -like "*WindowsApps*") { return $null }   # alias Microsoft Store (pas un vrai Python)
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    try { $v = & $exe -c "import sys;print('%d.%d' % sys.version_info[:2])" 2>$null } catch { $v = $null }
    finally { $ErrorActionPreference = $old }
    if ($v -match '^3\.(1[0-3])$') { return $exe }
    return $null
}

function Find-Python {
    $versions = @("312", "311", "310", "313")
    foreach ($v in $versions) {
        $cands = @(
            (Join-Path $env:LOCALAPPDATA "Programs\Python\Python$v\python.exe"),
            (Join-Path $env:ProgramFiles "Python$v\python.exe")
        )
        foreach ($c in $cands) { $ok = Test-PythonExe $c; if ($ok) { return $ok } }
    }
    # Lanceur py.exe
    $py = Get-Command py -ErrorAction SilentlyContinue
    if ($py) {
        foreach ($v in @("3.12", "3.11", "3.10", "3.13")) {
            $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
            try { $p = & py "-$v" -c "import sys;print(sys.executable)" 2>$null } catch { $p = $null }
            finally { $ErrorActionPreference = $old }
            if ($p) { $ok = Test-PythonExe ($p | Select-Object -First 1); if ($ok) { return $ok } }
        }
    }
    # python sur le PATH
    foreach ($cmd in (Get-Command python -All -ErrorAction SilentlyContinue)) {
        $ok = Test-PythonExe $cmd.Source; if ($ok) { return $ok }
    }
    return $null
}

# --------------------------------------------------------------------
# 0. Dossier projet, journal, dataset
# --------------------------------------------------------------------
Write-Step 0 "Preparation du dossier projet"
New-Item -ItemType Directory -Force -Path $ProjectDir | Out-Null
$logFile = Join-Path $ProjectDir "installation_log.txt"
try { Start-Transcript -Path $logFile -Force | Out-Null } catch {}
Write-Ok "Dossier projet : $ProjectDir"

$scriptDir = $PSScriptRoot
if (-not $scriptDir -and $psISE -and $psISE.CurrentFile.FullPath) {
    $scriptDir = Split-Path $psISE.CurrentFile.FullPath
}

if ($DatasetPath) {
    if (-not (Test-Path $DatasetPath)) { throw "Dataset introuvable : $DatasetPath" }
    $DatasetPath = (Resolve-Path $DatasetPath).Path
    Write-Ok "Dataset Excel : $DatasetPath"
} else {
    Write-Ok "Aucun .xlsx fourni : Fashion-MNIST sera telecharge automatiquement (~30 Mo)."
}

# --------------------------------------------------------------------
# 1. Python
# --------------------------------------------------------------------
Write-Step 1 "Verification de Python (3.10 a 3.13)"
$python = Find-Python
if ($python) {
    Write-Ok "Python trouve : $python"
} else {
    Write-Warn2 "Python absent : installation de Python 3.12 pour l'utilisateur courant..."
    $installed = $false
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        try {
            Invoke-Native "winget" @("install", "-e", "--id", "Python.Python.3.12", "--scope", "user",
                                     "--silent", "--accept-package-agreements", "--accept-source-agreements") "winget Python"
            $installed = $true
        } catch { Write-Warn2 "winget a echoue, passage a l'installeur officiel python.org." }
    }
    if (-not $installed) {
        $pyUrl = "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe"
        $pyExe = Join-Path $env:TEMP "python-3.12.10-amd64.exe"
        Write-Info "Telechargement : $pyUrl"
        Invoke-WebRequest -Uri $pyUrl -OutFile $pyExe -UseBasicParsing
        $p = Start-Process -FilePath $pyExe -Wait -PassThru -ArgumentList @(
            "/quiet", "InstallAllUsers=0", "PrependPath=1", "Include_test=0", "Include_launcher=1")
        if ($p.ExitCode -ne 0) { throw "L'installation de Python a echoue (code $($p.ExitCode))." }
    }
    Update-SessionPath
    $python = Find-Python
    if (-not $python) { throw "Python installe mais introuvable. Fermez ISE, rouvrez-le et relancez le script." }
    Write-Ok "Python installe : $python"
}

# --------------------------------------------------------------------
# 2. Runtime Visual C++ (DLL requises par PyTorch sous Windows)
# --------------------------------------------------------------------
Write-Step 2 "Verification du runtime Microsoft Visual C++"
$vcDll = Join-Path $env:SystemRoot "System32\vcruntime140_1.dll"
if (Test-Path $vcDll) {
    Write-Ok "Runtime Visual C++ present."
} else {
    Write-Warn2 "Runtime absent : installation (une fenetre d'autorisation administrateur peut s'ouvrir)..."
    $vcExe = Join-Path $env:TEMP "vc_redist.x64.exe"
    Invoke-WebRequest -Uri "https://aka.ms/vs/17/release/vc_redist.x64.exe" -OutFile $vcExe -UseBasicParsing
    $p = Start-Process -FilePath $vcExe -ArgumentList "/install", "/quiet", "/norestart" -Wait -PassThru -Verb RunAs
    if ($p.ExitCode -notin @(0, 1638, 3010)) { Write-Warn2 "Code de sortie vc_redist : $($p.ExitCode). On continue." }
    else { Write-Ok "Runtime Visual C++ installe." }
}

# --------------------------------------------------------------------
# 3. Environnement virtuel
# --------------------------------------------------------------------
Write-Step 3 "Environnement virtuel (.venv)"
$venvDir = Join-Path $ProjectDir ".venv"
$venvPy  = Join-Path $venvDir "Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    Invoke-Native $python @("-m", "venv", $venvDir) "creation du venv"
}
Write-Ok "venv : $venvDir"
Invoke-Native $venvPy @("-m", "pip", "install", "--upgrade", "pip", "--disable-pip-version-check", "-q") "mise a jour de pip"

# --------------------------------------------------------------------
# 4. Bibliotheques
# --------------------------------------------------------------------
Write-Step 4 "Installation de PyTorch et des bibliotheques"
$old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
$hasTorch = $false
try { & $venvPy -s -c "import torch, torchvision" 2>$null; $hasTorch = ($LASTEXITCODE -eq 0) } catch {}
$ErrorActionPreference = $old

if ($hasTorch) {
    Write-Ok "PyTorch deja installe dans le venv."
} else {
    $hasNvidia = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
    if ($hasNvidia) {
        Write-Info "Carte NVIDIA detectee : installation de PyTorch avec CUDA (~2,5 Go)."
        $cudaOk = $false
        foreach ($cu in @("cu128", "cu126")) {
            try {
                Invoke-Native $venvPy @("-m", "pip", "install", "torch", "torchvision",
                                        "--index-url", "https://download.pytorch.org/whl/$cu", "--disable-pip-version-check") "PyTorch $cu"
                $cudaOk = $true; break
            } catch { Write-Warn2 "Build $cu indisponible, essai suivant..." }
        }
        if (-not $cudaOk) {
            Write-Warn2 "Echec de la version CUDA, installation de la version CPU."
            $hasNvidia = $false
        }
    }
    if (-not $hasNvidia) {
        Write-Info "Pas de GPU NVIDIA : installation de PyTorch CPU (~200 Mo)."
        Invoke-Native $venvPy @("-m", "pip", "install", "torch", "torchvision",
                                "--index-url", "https://download.pytorch.org/whl/cpu", "--disable-pip-version-check") "PyTorch CPU"
    }
}
Invoke-Native $venvPy @("-m", "pip", "install", "numpy", "pandas", "openpyxl", "matplotlib",
                        "jupyter", "nbconvert", "nbformat", "ipykernel", "--disable-pip-version-check") "bibliotheques"

$old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
& $venvPy -s -c "import torch, torchvision, pandas, openpyxl, matplotlib, nbformat, nbconvert; print('  torch', torch.__version__, '| cuda:', torch.cuda.is_available())"
$ErrorActionPreference = $old
if ($LASTEXITCODE -ne 0) { throw "Les bibliotheques ne s'importent pas correctement (voir le journal)." }
Write-Ok "Toutes les bibliotheques sont installees."

# --------------------------------------------------------------------
# 5. Generation du notebook
# --------------------------------------------------------------------
Write-Step 5 "Generation du notebook du TP"
$builder = Join-Path $ProjectDir "build_notebook.py"
$notebook = Join-Path $ProjectDir "ddpm_tp.ipynb"
$builderCode = @'
# Génère le notebook du TP DDPM (ddpm_tp.ipynb) avec nbformat.
import sys
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

cells = []
def md(s): cells.append(new_markdown_cell(s.strip("\n")))
def code(s): cells.append(new_code_cell(s.strip("\n")))

md(r'''
# TP – Modèles de diffusion débruiteurs probabilistes (DDPM)
### De la diffusion directe au sampling inverse avec PyTorch

**Objectifs du TP**
- formaliser le processus direct $q(x_t \mid x_{t-1})$ qui ajoute progressivement du bruit gaussien ;
- exploiter la forme fermée de $q(x_t \mid x_0)$ pour entraîner efficacement le modèle ;
- entraîner un réseau $\epsilon_\theta(x_t, t)$ à prédire le bruit ajouté ;
- implémenter le processus inverse $p_\theta(x_{t-1} \mid x_t)$ ;
- générer des images à partir d'un bruit pur $x_T \sim \mathcal{N}(0, I)$ ;
- rendre le code portable : backend `mps` (Mac Apple Silicon), `cuda` (GPU NVIDIA) ou `cpu`.

**Plan du notebook** : 0. Configuration · 1. Rappels mathématiques · A. Schedules de bruit · B. Diffusion directe · C. U-Net conditionné par le temps · D. Entraînement · E. Sampling · Comparaison T=100 / T=300 · Questions d'analyse · Discussion et remarque sur le backend.
''')

md(r'''
## 0. Configuration

La fiche propose `device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")`.
Ce notebook a été exécuté sous **Windows**, où le backend `mps` n'existe pas. On garde donc la même logique en ajoutant `cuda` : le même code tourne sans modification sur Mac (mps), sur un PC avec GPU NVIDIA (cuda) ou sur CPU.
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

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# Logique de la fiche (mps) étendue à CUDA
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

DATASET_PATH = os.environ.get("DDPM_DATASET", "")
OUT_DIR = Path(os.environ.get("DDPM_OUT", "outputs"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

_default_steps = 8000 if device.type in ("cuda", "mps") else 2000
TRAIN_STEPS = int(os.environ.get("DDPM_STEPS", "0") or 0) or _default_steps
RUN_SCALED = os.environ.get("DDPM_SCALED_RUN", "1") == "1"
BATCH_SIZE = 128
LR = 2e-4

print(f"Système      : {platform.system()} {platform.release()} | Python {platform.python_version()}")
print(f"PyTorch      : {torch.__version__}")
print(f"mps dispo    : {torch.backends.mps.is_available()} | cuda dispo : {torch.cuda.is_available()}")
print(f"Device       : {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
print(f"Threads CPU  : {torch.get_num_threads()}")
print(f"Dataset      : {DATASET_PATH or 'Fashion-MNIST (téléchargement automatique)'}")
print(f"Itérations   : {TRAIN_STEPS} par modèle | batch {BATCH_SIZE} | lr {LR}")
''')

md(r'''
## 1. Rappels mathématiques

### 1.1 Gaussienne multivariée
$x \sim \mathcal{N}(\mu, \Sigma)$. Dans ce TP la covariance est **isotrope** : $\Sigma = \sigma^2 I$ (même variance dans toutes les directions, composantes indépendantes).

### 1.2 Processus direct
On fixe des variances $0 < \beta_1 < \dots < \beta_T < 1$ et on pose $\alpha_t = 1 - \beta_t$, $\bar\alpha_t = \prod_{s=1}^{t} \alpha_s$.

$$q(x_t \mid x_{t-1}) = \mathcal{N}\big(x_t;\ \sqrt{\alpha_t}\,x_{t-1},\ \beta_t I\big)
\quad\Longleftrightarrow\quad
x_t = \sqrt{\alpha_t}\,x_{t-1} + \sqrt{\beta_t}\,\epsilon,\ \ \epsilon\sim\mathcal{N}(0,I).$$

### 1.3 Propriété clé : forme fermée
Une somme de gaussiennes indépendantes reste gaussienne, donc on peut sauter directement de $x_0$ à $x_t$ :
$$q(x_t \mid x_0) = \mathcal{N}\big(x_t;\ \sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t) I\big)
\quad\Longleftrightarrow\quad
x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon.$$
C'est ce qui rend l'entraînement efficace : on tire un $t$ au hasard et on bruite $x_0$ en **une seule** opération.

### 1.4 Processus inverse appris
$$p_\theta(x_{t-1} \mid x_t) = \mathcal{N}\big(x_{t-1};\ \mu_\theta(x_t,t),\ \sigma_t^2 I\big),\qquad
\mu_\theta(x_t,t) = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t,t)\Big).$$
On fixe la variance ($\sigma_t^2 = \beta_t$) et le réseau prédit seulement le bruit : $\epsilon_\theta(x_t,t)\approx\epsilon$.

### 1.5 Fonction de perte
$$L_{\text{simple}}(\theta) = \mathbb{E}_{x_0,t,\epsilon}\Big[\big\|\epsilon - \epsilon_\theta\big(\sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\ t\big)\big\|_2^2\Big]$$
On utilise la MSE.

*Convention d'indices dans le code* : les tableaux sont indexés de $0$ à $T-1$ (l'indice `t` du code correspond au pas $t+1$ des formules), et on tire $t \sim \mathcal{U}\{0,\dots,T-1\}$ comme dans la fiche.
''')

md(r'''
## Partie A – Schedules de bruit

Calendrier **linéaire** $\beta_t$ de $10^{-4}$ à $0.02$, puis calcul de $\alpha_t$, $\bar\alpha_t$, $\sqrt{\bar\alpha_t}$ et $\sqrt{1-\bar\alpha_t}$.
Toutes les quantités sont précalculées une fois dans une classe `Diffusion`, qui contient aussi `q_sample` (partie B) et le sampling (partie E).
''')

code(r'''
def linear_beta_schedule(T, beta_start=1e-4, beta_end=0.02):
    return torch.linspace(beta_start, beta_end, T, dtype=torch.float32)


class Diffusion:
    """Quantités du calendrier de bruit + processus direct et inverse."""

    def __init__(self, T, beta_start=1e-4, beta_end=0.02, device="cpu"):
        self.T = T
        self.beta_start, self.beta_end = beta_start, beta_end
        self.betas = linear_beta_schedule(T, beta_start, beta_end).to(device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)
        self.sqrt_recip_alphas = 1.0 / torch.sqrt(self.alphas)
        self.sigmas = torch.sqrt(self.betas)          # choix sigma_t^2 = beta_t

    @staticmethod
    def extract(a, t, shape):
        # récupère a[t] pour chaque élément du batch, mis en forme (B,1,1,1)
        return a.gather(0, t).reshape(-1, *([1] * (len(shape) - 1)))

    # ---------- Partie B : processus direct ----------
    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        return (self.extract(self.sqrt_alpha_bars, t, x_start.shape) * x_start
                + self.extract(self.sqrt_one_minus_alpha_bars, t, x_start.shape) * noise)

    # ---------- Partie E : processus inverse ----------
    @torch.no_grad()
    def p_sample(self, model, x, t_int):
        t = torch.full((x.size(0),), t_int, device=x.device, dtype=torch.long)
        eps = model(x, t)
        mean = self.sqrt_recip_alphas[t_int] * (
            x - self.betas[t_int] / self.sqrt_one_minus_alpha_bars[t_int] * eps)
        if t_int == 0:                                # z = 0 au dernier pas
            return mean
        return mean + self.sigmas[t_int] * torch.randn_like(x)

    @torch.no_grad()
    def sample(self, model, n, shape=(1, 28, 28), snapshots=0):
        model.eval()
        x = torch.randn(n, *shape, device=self.betas.device)   # x_T ~ N(0, I)
        keep = set(np.linspace(self.T - 1, 0, snapshots).round().astype(int).tolist()) if snapshots else set()
        traj = [(self.T, x.clamp(-1, 1).cpu())] if snapshots else []
        for t_int in range(self.T - 1, -1, -1):
            x = self.p_sample(model, x, t_int)
            if t_int in keep:
                traj.append((t_int, x.clamp(-1, 1).cpu()))
        model.train()
        return x.clamp(-1, 1), traj
''')

code(r'''
rows = []
schedules = {
    "T=100 (fiche)": Diffusion(100),
    "T=300 (fiche)": Diffusion(300),
    "T=1000 (DDPM original)": Diffusion(1000),
    "T=100, beta x10 (mis à l'échelle)": Diffusion(100, 1e-3, 0.2),
}
for name, d in schedules.items():
    rows.append({
        "schedule": name,
        "beta_1": d.betas[0].item(), "beta_T": d.betas[-1].item(),
        "alpha_bar_T": d.alpha_bars[-1].item(),
        "sqrt(alpha_bar_T) (part de signal)": d.sqrt_alpha_bars[-1].item(),
        "sqrt(1-alpha_bar_T) (part de bruit)": d.sqrt_one_minus_alpha_bars[-1].item(),
    })
sched_table = pd.DataFrame(rows).set_index("schedule")
sched_table.to_csv(OUT_DIR / "schedules.csv")
sched_table.style.format("{:.4g}")
''')

code(r'''
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for name, d in schedules.items():
    t = np.arange(d.T)
    axes[0].plot(t, d.betas.cpu(), label=name)
    axes[1].plot(t, d.alpha_bars.cpu(), label=name)
    axes[2].plot(t / (d.T - 1), d.alpha_bars.cpu(), label=name)
axes[0].set_title(r"$\beta_t$"); axes[0].set_xlabel("t")
axes[1].set_title(r"$\bar\alpha_t$"); axes[1].set_xlabel("t")
axes[2].set_title(r"$\bar\alpha_t$ en fonction de $t/T$"); axes[2].set_xlabel("t / T")
for ax in axes:
    ax.grid(alpha=.3)
axes[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT_DIR / "A_schedules.png", dpi=120); plt.show()

d = schedules["T=300 (fiche)"]
plt.figure(figsize=(6, 4))
plt.plot(d.sqrt_alpha_bars.cpu(), label=r"$\sqrt{\bar\alpha_t}$ (coef. du signal)")
plt.plot(d.sqrt_one_minus_alpha_bars.cpu(), label=r"$\sqrt{1-\bar\alpha_t}$ (coef. du bruit)")
plt.title("T=300 : poids du signal et du bruit dans $x_t$"); plt.xlabel("t"); plt.grid(alpha=.3); plt.legend()
plt.tight_layout(); plt.savefig(OUT_DIR / "A_signal_bruit_T300.png", dpi=120); plt.show()
''')

md(r'''
**Observation importante.** Avec le calendrier linéaire de la fiche ($10^{-4}\to0.02$), $\bar\alpha_T$ dépend fortement de $T$ :
- $T=1000$ (valeur de l'article DDPM) : $\bar\alpha_T \approx 4\cdot10^{-5}$, donc $x_T$ est bien un bruit pur ;
- $T=300$ : $\sqrt{\bar\alpha_T}\approx 0.22$, il reste encore un peu de signal ;
- $T=100$ : $\sqrt{\bar\alpha_T}\approx 0.60$, $x_T$ contient encore **beaucoup** de l'image.

Or le sampling démarre d'un bruit pur $\mathcal{N}(0,I)$. Avec $T=100$ il y a donc un décalage entre ce que le réseau a vu à l'entraînement et le point de départ du sampling. On mesure cet effet en partie D/E en ajoutant un troisième modèle, $T=100$ avec $\beta$ multiplié par 10 ($10^{-3}\to0.2$, soit l'échelle $1000/T$), pour lequel $\bar\alpha_T\approx0$.
''')

md(r'''
## Partie B – Diffusion directe

### B.1 Chargement du dataset
Par défaut, on utilise **Fashion-MNIST** (60 000 images 28×28 en niveaux de gris, 10 classes de vêtements), téléchargé automatiquement avec `torchvision`, comme le propose la fiche.
Si un fichier `.xlsx` est fourni (variable `DDPM_DATASET` : une image par ligne, 784 colonnes de pixels et éventuellement une colonne de label), il est utilisé à la place.
Dans les deux cas, les pixels sont ramenés dans $[0,1]$, puis dans $[-1,1]$.
''')

code(r'''
LABEL_NAMES = {"label", "labels", "class", "classe", "target", "y", "digit"}


def _looks_like_label(col):
    col = col.dropna()
    if len(col) == 0:
        return False
    integer = np.allclose(col, np.round(col))
    top_share = col.value_counts(normalize=True).iloc[0]
    return integer and col.nunique() <= 100 and top_share < 0.5


def load_xlsx_dataset(path, cache_dir=OUT_DIR):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset introuvable : {path}")
    cache = Path(cache_dir) / (path.stem + "_cache.npz")
    if cache.exists() and cache.stat().st_mtime > path.stat().st_mtime:
        data = np.load(cache)
        print(f"Cache chargé : {cache.name}")
        return data["X"], (data["y"] if "y" in data.files else None)

    t0 = time.time()
    print("Lecture du fichier Excel (peut prendre quelques minutes pour 60 000 lignes)...")
    sheets = pd.read_excel(path, sheet_name=None, engine="openpyxl")
    # Si la première ligne n'est pas un en-tête (noms de colonnes numériques), on relit sans en-tête
    first = next(iter(sheets.values()))
    if all(str(c).replace(".", "", 1).lstrip("-").isdigit() for c in first.columns):
        sheets = pd.read_excel(path, sheet_name=None, engine="openpyxl", header=None)
    frames = [df.dropna(how="all") for df in sheets.values()]
    frames = [f for f in frames if f.shape[0] > 0 and f.shape[1] > 1]
    df = pd.concat(frames, ignore_index=True)

    num = df.apply(pd.to_numeric, errors="coerce")
    num = num.loc[:, num.notna().any()]                     # retire les colonnes texte

    label_col = next((c for c in num.columns if str(c).strip().lower() in LABEL_NAMES), None)
    n_cols = num.shape[1]
    if label_col is None and int(round(math.sqrt(n_cols))) ** 2 != n_cols \
            and int(round(math.sqrt(n_cols - 1))) ** 2 == n_cols - 1:
        for cand in (num.columns[0], num.columns[-1]):
            if _looks_like_label(num[cand]):
                label_col = cand
                break
        if label_col is None:
            label_col = num.columns[0]

    y = num[label_col].to_numpy().astype(np.int64) if label_col is not None else None
    X = (num.drop(columns=[label_col]) if label_col is not None else num).fillna(0).to_numpy(np.float32)

    n_pix = X.shape[1]
    side = int(round(math.sqrt(n_pix)))
    if side * side != n_pix:
        raise ValueError(f"{n_pix} colonnes de pixels : ce n'est pas une image carrée. "
                         "Le fichier doit contenir une image en niveaux de gris par ligne.")
    if X.max() > 1.5:
        X = X / 255.0
    X = X.reshape(-1, 1, side, side)
    np.savez_compressed(cache, X=X, **({"y": y} if y is not None else {}))
    print(f"Lu en {time.time() - t0:.0f}s, colonne label = {label_col!r}, cache -> {cache.name}")
    return X, y


def load_fashion_mnist(root=OUT_DIR / "data"):
    from torchvision import datasets
    ds = datasets.FashionMNIST(root=str(root), train=True, download=True)
    X = ds.data.numpy().astype(np.float32)[:, None] / 255.0          # (60000, 1, 28, 28) dans [0,1]
    y = ds.targets.numpy()
    print("Classes :", ds.classes)
    return X, y


if DATASET_PATH:
    X_np, y_np = load_xlsx_dataset(DATASET_PATH)
else:
    X_np, y_np = load_fashion_mnist()
X_all = torch.from_numpy(X_np).float()
if X_all.shape[-1] != 28:     # la fiche conseille 28x28
    print(f"Redimensionnement {X_all.shape[-1]}x{X_all.shape[-1]} -> 28x28")
    X_all = F.interpolate(X_all, size=(28, 28), mode="bilinear", align_corners=False)
X_all = X_all * 2.0 - 1.0     # [0,1] -> [-1,1]

print(f"Images : {tuple(X_all.shape)} | min {X_all.min():.2f} | max {X_all.max():.2f} | moyenne {X_all.mean():.3f}")
if y_np is not None:
    print("Répartition des labels :", dict(zip(*np.unique(y_np, return_counts=True))))
X_train = X_all.to(device)
''')

code(r'''
def to_img(x):
    return ((x.detach().float().clamp(-1, 1) + 1) / 2).cpu()


def show_grid(x, ncol=8, title="", fname=None, size=1.1):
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
        fig.savefig(OUT_DIR / fname, dpi=120)
    plt.show()


idx = torch.randperm(X_all.size(0))[:32]
show_grid(X_all[idx], title="Exemples d'images réelles", fname="B_reelles.png")
''')

md(r'''
### B.2 `q_sample` et visualisation du bruitage
`q_sample(x_start, t, noise=None)` est la méthode de la classe `Diffusion` définie plus haut : elle applique directement $x_t = \sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\epsilon$.
''')

code(r'''
x0 = X_all[idx[:1]].to(device)
for T_vis in (100, 300):
    d = Diffusion(T_vis, device=device)
    ts = np.linspace(0, T_vis - 1, 8).round().astype(int)
    torch.manual_seed(0)
    noise = torch.randn_like(x0)
    imgs = torch.cat([d.q_sample(x0, torch.tensor([t], device=device), noise) for t in ts])
    fig, axes = plt.subplots(1, len(ts) + 1, figsize=(1.4 * (len(ts) + 1), 1.9))
    axes[0].imshow(to_img(x0)[0, 0], cmap="gray", vmin=0, vmax=1); axes[0].set_title("x0"); axes[0].axis("off")
    for ax, t, im in zip(axes[1:], ts, imgs):
        ax.imshow(to_img(im)[0], cmap="gray", vmin=0, vmax=1); ax.set_title(f"t={t}", fontsize=9); ax.axis("off")
    fig.suptitle(f"Processus direct, T={T_vis} (calendrier de la fiche)")
    plt.tight_layout(); plt.savefig(OUT_DIR / f"B_bruitage_T{T_vis}.png", dpi=120); plt.show()
''')

md(r'''
### B.3 Vérification : forme fermée = application répétée de $q(x_t\mid x_{t-1})$
On bruite la même image $t$ fois pas à pas, sur 4 000 tirages, et on compare la moyenne et l'écart-type empiriques aux valeurs théoriques $\sqrt{\bar\alpha_t}\,x_0$ et $\sqrt{1-\bar\alpha_t}$.
''')

code(r'''
d = Diffusion(300)
x0c = X_all[idx[:1]].cpu().repeat(4000, 1, 1, 1)
for t_check in (10, 100, 299):
    x = x0c.clone()
    for s in range(t_check + 1):                       # pas 0..t (indices du code)
        x = torch.sqrt(d.alphas[s]) * x + torch.sqrt(d.betas[s]) * torch.randn_like(x)
    mean_err = (x.mean(0) - d.sqrt_alpha_bars[t_check] * x0c[0]).abs().mean().item()
    print(f"t={t_check:3d} | écart moyen sur la moyenne : {mean_err:.4f} | "
          f"std empirique {x.std(0).mean():.4f} vs théorique {d.sqrt_one_minus_alpha_bars[t_check]:.4f}")
''')

md(r'''
## Partie C – Réseau de débruitage : petit U-Net conditionné par le temps

- **Embedding sinusoïdal** du temps $t$ (comme les encodages de position des Transformers), suivi d'un MLP ;
- **blocs résiduels** : GroupNorm → SiLU → Conv, avec l'embedding du temps **ajouté** dans chaque bloc ;
- **chemin descendant** 28→14→7 et **chemin montant** 7→14→28, avec **connexions de saut** (concaténation).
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
        h = h + self.t_proj(F.silu(t_emb))[:, :, None, None]     # injection du temps
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    def __init__(self, in_ch=1, base=32, t_dim=128):
        super().__init__()
        c1, c2, c3 = base, base * 2, base * 4
        self.time_mlp = nn.Sequential(SinusoidalPosEmb(base), nn.Linear(base, t_dim),
                                      nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.inc = nn.Conv2d(in_ch, c1, 3, padding=1)
        # chemin descendant
        self.down1 = ResBlock(c1, c1, t_dim)                 # 28x28
        self.ds1 = nn.Conv2d(c1, c1, 4, stride=2, padding=1) # -> 14x14
        self.down2 = ResBlock(c1, c2, t_dim)                 # 14x14
        self.ds2 = nn.Conv2d(c2, c2, 4, stride=2, padding=1) # -> 7x7
        # goulot
        self.mid1 = ResBlock(c2, c3, t_dim)
        self.mid2 = ResBlock(c3, c3, t_dim)
        # chemin montant
        self.us2 = nn.ConvTranspose2d(c3, c2, 4, stride=2, padding=1)  # 7 -> 14
        self.up2 = ResBlock(c2 + c2, c2, t_dim)
        self.us1 = nn.ConvTranspose2d(c2, c1, 4, stride=2, padding=1)  # 14 -> 28
        self.up1 = ResBlock(c1 + c1, c1, t_dim)
        self.out = nn.Sequential(nn.GroupNorm(8, c1), nn.SiLU(), nn.Conv2d(c1, in_ch, 3, padding=1))

    def forward(self, x, t):
        te = self.time_mlp(t)
        x = self.inc(x)
        h1 = self.down1(x, te)
        h2 = self.down2(self.ds1(h1), te)
        m = self.mid2(self.mid1(self.ds2(h2), te), te)
        u2 = self.up2(torch.cat([self.us2(m), h2], dim=1), te)    # connexion de saut
        u1 = self.up1(torch.cat([self.us1(u2), h1], dim=1), te)   # connexion de saut
        return self.out(u1)


_m = UNet().to(device)
_x = torch.randn(4, 1, 28, 28, device=device)
_t = torch.randint(0, 100, (4,), device=device)
print("Sortie :", tuple(_m(_x, _t).shape), "(doit être identique à l'entrée)")
print(f"Paramètres : {sum(p.numel() for p in _m.parameters()):,}")
del _m, _x, _t
''')

md(r'''
## Partie D – Entraînement

À chaque itération : mini-batch $x_0$ → $t\sim\mathcal{U}\{0,\dots,T-1\}$ → $\epsilon\sim\mathcal{N}(0,I)$ → $x_t$ par `q_sample` → prédiction $\epsilon_\theta(x_t,t)$ → minimisation de la MSE $\|\epsilon-\epsilon_\theta(x_t,t)\|^2$ (optimiseur AdamW).

On entraîne, avec **exactement le même réseau et le même nombre d'itérations** :
1. `T100` : $T=100$, calendrier de la fiche ;
2. `T300` : $T=300$, calendrier de la fiche ;
3. `T100_scaled` : $T=100$ avec $\beta$ ×10 (expérience complémentaire, voir partie A).
''')

code(r'''
def train_ddpm(T, label, steps=TRAIN_STEPS, beta_start=1e-4, beta_end=0.02,
               lr=LR, batch_size=BATCH_SIZE, log_every=250):
    torch.manual_seed(SEED)
    diff = Diffusion(T, beta_start, beta_end, device=device)
    model = UNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    losses, N = [], X_train.size(0)
    t0 = time.time()
    for step in range(1, steps + 1):
        x0 = X_train[torch.randint(0, N, (batch_size,), device=X_train.device)]   # 1. mini-batch
        t = torch.randint(0, T, (batch_size,), device=device)                    # 2. t ~ U{0..T-1}
        noise = torch.randn_like(x0)                                             # 3. epsilon
        xt = diff.q_sample(x0, t, noise)                                         # 4. x_t
        loss = F.mse_loss(model(xt, t), noise)                                   # 5-6. prédiction + MSE
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if step == 1 or step % log_every == 0:
            el = time.time() - t0
            print(f"[{label}] {step:5d}/{steps}  loss {np.mean(losses[-log_every:]):.4f}  "
                  f"{el / step * 1000:.0f} ms/it  (reste ~{el / step * (steps - step) / 60:.1f} min)")
    elapsed = time.time() - t0
    torch.save(model.state_dict(), OUT_DIR / f"unet_{label}.pt")
    return {"label": label, "T": T, "beta_start": beta_start, "beta_end": beta_end,
            "model": model, "diff": diff, "losses": losses,
            "train_time_s": elapsed, "ms_per_step": elapsed / steps * 1000}


runs = {}
runs["T100"] = train_ddpm(100, "T100")
''')

code(r'''
runs["T300"] = train_ddpm(300, "T300")
''')

code(r'''
if RUN_SCALED:
    runs["T100_scaled"] = train_ddpm(100, "T100_scaled", beta_start=1e-3, beta_end=0.2)
else:
    print("Expérience complémentaire désactivée (DDPM_SCALED_RUN=0).")
''')

code(r'''
def smooth(v, w=100):
    v = np.asarray(v)
    if len(v) < w:
        return v
    return np.convolve(v, np.ones(w) / w, mode="valid")


plt.figure(figsize=(8, 4.5))
for r in runs.values():
    plt.plot(r["losses"], alpha=0.15)
    plt.plot(np.arange(len(smooth(r["losses"]))) + 99, smooth(r["losses"]), label=r["label"])
plt.yscale("log"); plt.xlabel("itération"); plt.ylabel("MSE (échelle log)")
plt.title("Évolution de la loss (brute en transparence, moyenne glissante sur 100 itérations)")
plt.grid(alpha=.3, which="both"); plt.legend()
plt.tight_layout(); plt.savefig(OUT_DIR / "D_loss.png", dpi=120); plt.show()

with open(OUT_DIR / "losses.json", "w") as f:
    json.dump({k: r["losses"] for k, r in runs.items()}, f)
''')

md(r'''
**Loss selon le niveau de bruit.** La loss globale mélange tous les $t$. On l'évalue séparément sur 10 tranches de $t/T$ (même batch d'images, même bruit pour tous les modèles) pour voir quels niveaux de bruit sont faciles ou difficiles.
''')

code(r'''
@torch.no_grad()
def loss_by_t(run, n_bins=10, n_img=512):
    model, diff = run["model"], run["diff"]
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(123)
    x0 = X_train[torch.randint(0, X_train.size(0), (n_img,), generator=g).to(X_train.device)]
    noise = torch.randn(x0.shape, generator=g).to(device)
    out = []
    for b in range(n_bins):
        t_val = int(round((b + 0.5) / n_bins * (diff.T - 1)))
        t = torch.full((n_img,), t_val, device=device, dtype=torch.long)
        out.append(F.mse_loss(model(diff.q_sample(x0, t, noise), t), noise).item())
    model.train()
    return out


plt.figure(figsize=(7, 4))
centers = (np.arange(10) + 0.5) / 10
for r in runs.values():
    r["loss_by_t"] = loss_by_t(r)
    plt.plot(centers, r["loss_by_t"], marker="o", label=r["label"])
plt.yscale("log"); plt.xlabel("t / T"); plt.ylabel("MSE")
plt.title("Loss selon le niveau de bruit"); plt.grid(alpha=.3, which="both"); plt.legend()
plt.tight_layout(); plt.savefig(OUT_DIR / "D_loss_par_t.png", dpi=120); plt.show()
''')

md(r'''
## Partie E – Sampling

On part de $x_T\sim\mathcal{N}(0,I)$ puis, pour $t=T-1,\dots,0$ :
$$x_{t-1} = \mu_\theta(x_t,t) + \sigma_t z,\qquad z\sim\mathcal{N}(0,I),\qquad z=0 \text{ pour } t=0,$$
avec $\sigma_t^2=\beta_t$. C'est la méthode `Diffusion.sample` (partie A). Les images finales sont ramenées à $[-1,1]$ puis affichées dans $[0,1]$.
''')

code(r'''
N_SAMPLES = 64
samples = {}
for k, r in runs.items():
    torch.manual_seed(SEED)
    t0 = time.time()
    x, _ = r["diff"].sample(r["model"], N_SAMPLES)
    if device.type == "cuda":
        torch.cuda.synchronize()
    r["sample_time_s"] = time.time() - t0
    samples[k] = x.cpu()
    torch.save(samples[k], OUT_DIR / f"samples_{k}.pt")
    show_grid(x, title=f"{k} : {N_SAMPLES} échantillons générés ({r['sample_time_s']:.1f}s)",
              fname=f"E_samples_{k}.png", size=0.9)
''')

code(r'''
best_key = "T300"
torch.manual_seed(7)
_, traj = runs[best_key]["diff"].sample(runs[best_key]["model"], 8, snapshots=8)
fig, axes = plt.subplots(8, len(traj), figsize=(1.2 * len(traj), 9.8))
for j, (t_int, xs) in enumerate(traj):
    for i in range(8):
        axes[i, j].imshow(to_img(xs[i:i + 1])[0, 0], cmap="gray", vmin=0, vmax=1)
        axes[i, j].axis("off")
    axes[0, j].set_title("x_T" if t_int == runs[best_key]["T"] else f"t={t_int}", fontsize=9)
fig.suptitle(f"Processus inverse ({best_key}) : du bruit pur à l'image")
plt.tight_layout(); plt.savefig(OUT_DIR / "E_trajectoire.png", dpi=120); plt.show()
''')

md(r'''
## Comparaison T=100 / T=300

Tableau récapitulatif, et comparaison de la distribution des intensités de pixels : une image MNIST/Fashion-MNIST réelle a beaucoup de pixels au fond (proches de −1) et un pic de pixels clairs. Des échantillons « délavés » ont un histogramme plus étalé vers les gris intermédiaires.
''')

code(r'''
summary = pd.DataFrame([{
    "modèle": k, "T": r["T"], "beta": f"{r['beta_start']:g} -> {r['beta_end']:g}",
    "alpha_bar_T": r["diff"].alpha_bars[-1].item(),
    "loss finale (moy. 200 dern.)": float(np.mean(r["losses"][-200:])),
    "temps entraînement (min)": r["train_time_s"] / 60,
    "ms / itération": r["ms_per_step"],
    f"temps sampling {N_SAMPLES} img (s)": r["sample_time_s"],
} for k, r in runs.items()]).set_index("modèle")
summary.to_csv(OUT_DIR / "resume.csv")
display(summary.style.format(precision=4))

real = to_img(X_all[torch.randperm(X_all.size(0))[:2000]]).flatten().numpy()
plt.figure(figsize=(7, 4))
bins = np.linspace(0, 1, 41)
plt.hist(real, bins=bins, density=True, histtype="step", lw=2, color="k", label="réelles")
for k, x in samples.items():
    plt.hist(to_img(x).flatten().numpy(), bins=bins, density=True, histtype="step", lw=1.5, label=k)
plt.yscale("log"); plt.xlabel("intensité du pixel"); plt.ylabel("densité (log)")
plt.title("Distribution des intensités : réelles vs générées"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT_DIR / "comparaison_histogrammes.png", dpi=120); plt.show()

fig, axes = plt.subplots(1, len(samples) + 1, figsize=(3.2 * (len(samples) + 1), 3.4))
grid = lambda x: to_img(x[:16]).reshape(4, 4, 28, 28).permute(0, 2, 1, 3).reshape(112, 112)
axes[0].imshow(grid(X_all[idx[:16]]), cmap="gray"); axes[0].set_title("réelles")
for ax, (k, x) in zip(axes[1:], samples.items()):
    ax.imshow(grid(x), cmap="gray"); ax.set_title(k)
for ax in axes:
    ax.axis("off")
plt.tight_layout(); plt.savefig(OUT_DIR / "comparaison_cote_a_cote.png", dpi=120); plt.show()
''')

md(r'''
## Questions d'analyse

**1. Pourquoi prédit-on le bruit $\epsilon$ plutôt que directement $x_0$ ou $\mu_\theta$ ?**
Les trois paramétrisations sont mathématiquement équivalentes, car $\mu_\theta$ et $\hat x_0$ se déduisent de $\epsilon_\theta$ par une formule fermée. La différence est dans la **difficulté de la régression** :
- la cible $\epsilon\sim\mathcal{N}(0,I)$ a **la même échelle (variance 1) pour tous les $t$**. Un seul réseau peut donc traiter tous les niveaux de bruit avec une perte bien équilibrée ;
- prédire $x_0$ à grand $t$ (image presque entièrement bruitée) est très ambigu : la solution MSE optimale est une moyenne floue de toutes les images plausibles, et les erreurs sont amplifiées ;
- prédire $\mu_\theta$ revient surtout à recopier $x_t$ (car $\mu \approx x_t$ à petit $\beta_t$). L'information utile, la petite correction, est noyée dans une cible dont l'échelle varie avec $t$ ;
- Ho et al. (2020) montrent que $L_{\text{simple}}$ en $\epsilon$ correspond à une version repondérée de l'ELBO qui donne de meilleurs échantillons. $\epsilon_\theta$ est aussi proportionnel au score $-\nabla_x\log q(x_t)$, ce qui relie DDPM au *score matching* débruiteur.

**2. Quel est le rôle du calendrier $\beta_t$ ?**
Il fixe **la vitesse à laquelle l'information est détruite** :
- chaque $\beta_t$ doit rester **petit**, pour que chaque pas inverse soit bien approché par une gaussienne (c'est ce qui justifie la forme de $p_\theta$) ;
- leur effet cumulé doit être **assez fort** pour que $\bar\alpha_T\approx0$, c'est-à-dire $x_T\approx\mathcal{N}(0,I)$. C'est la cohérence entre l'entraînement et le point de départ du sampling ;
- la forme du calendrier (linéaire, cosinus…) répartit les pas, donc l'effort du réseau, entre les niveaux de bruit élevés (structure globale) et faibles (détails). Le calendrier linéaire détruit l'image assez vite, et les derniers pas apportent peu sur des images 28×28.

**3. Que se passe-t-il si $T$ est trop petit ? trop grand ?**
- **Trop petit, avec les $\beta$ de la fiche** : $\bar\alpha_T$ reste loin de 0 (partie A : $\sqrt{\bar\alpha_T}\approx0.60$ pour $T=100$). Le réseau n'a jamais vu de bruit pur, mais le sampling part d'un bruit pur. Ce décalage donne des échantillons délavés, peu contrastés ou incohérents.
- **Trop petit, en augmentant les $\beta$ pour compenser** : chaque pas devient grand, l'approximation gaussienne du pas inverse se dégrade, et la qualité baisse aussi (moins de pas pour corriger les erreurs).
- **Trop grand** : le sampling coûte $T$ passes du réseau (coût linéaire en $T$). À l'entraînement, chaque niveau de bruit est vu moins souvent pour un même budget d'itérations. Au-delà d'un certain point, le gain de qualité devient négligeable.

**4. Pourquoi normalise-t-on les images dans $[-1,1]$ ?**
- Les données sont **centrées en 0**, à la même échelle que le bruit $\mathcal{N}(0,I)$. Le mélange $\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon$ est alors équilibré, et le processus garde une variance d'ordre 1 (*variance preserving*) ;
- en fin de diffusion, $x_T$ doit ressembler à $\mathcal{N}(0,I)$. Des données dans $[0,255]$ ou $[0,1]$ décentrées rendraient le signal soit dominant, soit décalé en moyenne ;
- l'intervalle est symétrique, ce qui permet de **clipper** proprement à $[-1,1]$ à la fin du sampling, puis de revenir à $[0,1]$ pour l'affichage.

**5. Pourquoi le réseau doit-il recevoir le temps $t$ en entrée ?**
Le **même** réseau est utilisé pour tous les pas, mais la tâche change avec $t$ : à grand $t$ il faut deviner la structure globale dans un quasi-bruit, à petit $t$ il ne faut retirer qu'un léger bruit sur les détails. $t$ donne aussi l'échelle exacte du bruit présent ($\sqrt{1-\bar\alpha_t}$). Sans $t$, le réseau devrait estimer ce niveau à partir de l'image seule, ce qui est ambigu et moins précis. L'embedding sinusoïdal, injecté dans chaque bloc, donne une représentation continue et riche de $t$.

**6. Comparer qualitativement les résultats avec $T=100$ et $T=300$.**
Voir le tableau, les grilles d'échantillons, les histogrammes et l'analyse automatique ci-dessous. Attendu : avec le calendrier de la fiche, $T=300$ donne des images nettement plus nettes, contrastées et reconnaissables que $T=100$, dont les échantillons sont souvent délavés à cause du décalage $\bar\alpha_T\neq0$. Le modèle `T100_scaled` montre que c'est surtout **$\bar\alpha_T\approx0$** qui compte, plus que $T$ lui-même. En contrepartie, $T=300$ coûte environ 3× plus cher au sampling.
''')

code(r'''
def frac_mid(x):
    v = to_img(x).flatten()
    return ((v > 0.2) & (v < 0.8)).float().mean().item()

print("Indicateur simple : part de pixels « gris intermédiaires » (0.2 < p < 0.8)")
print(f"  réelles      : {frac_mid(X_all[:2000]):.3f}")
for k, x in samples.items():
    print(f"  {k:12s} : {frac_mid(x):.3f}")
print()
s = summary
print("Mesures :")
for k in s.index:
    print(f"  {k:12s} alpha_bar_T={s.loc[k, 'alpha_bar_T']:.3g} | loss finale={s.loc[k, 'loss finale (moy. 200 dern.)']:.4f} "
          f"| sampling={s.loc[k, f'temps sampling {N_SAMPLES} img (s)']:.1f}s")
if "T100" in s.index and "T300" in s.index:
    ratio = s.loc["T300", f"temps sampling {N_SAMPLES} img (s)"] / s.loc["T100", f"temps sampling {N_SAMPLES} img (s)"]
    print(f"\nLe sampling T=300 a coûté {ratio:.1f}x le temps du sampling T=100 (attendu ≈ 3x : une passe du réseau par pas).")
print("Note : la loss n'est pas directement comparable entre deux T différents (les niveaux de bruit vus ne sont pas les mêmes) ;"
      " la qualité se juge sur les échantillons.")
''')

md(r'''
## Discussion

**Évolution de la loss.** La MSE chute très vite pendant les premières centaines d'itérations (le réseau apprend d'abord la structure grossière du bruit), puis décroît lentement. La courbe reste bruitée, car chaque mini-batch tire des $t$ différents et la difficulté varie beaucoup avec $t$. La figure « loss selon le niveau de bruit » montre que les **petits $t$** sont les plus difficiles en MSE : il faut séparer un bruit très faible des détails fins de l'image. À grand $t$, $x_t$ est presque égal à $\epsilon$, donc prédire $\epsilon$ est facile. Une loss basse ne garantit donc pas de bons échantillons, et la comparaison entre modèles doit se faire sur les images.

**Qualité des échantillons.** Avec un nombre d'itérations limité (quelques milliers), on s'attend à des formes reconnaissables mais encore imparfaites (traits irréguliers, quelques artefacts) : à confirmer sur les grilles de la partie E. Plus d'itérations, un réseau plus large, une EMA des poids ou un calendrier cosinus amélioreraient la netteté. La comparaison des trois modèles confirme l'importance de $\bar\alpha_T\approx0$ (questions 3 et 6).

**Remarque sur le backend** : générée ci-dessous à partir des mesures réelles de cette exécution.
''')

code(r'''
r0 = next(iter(runs.values()))
lines = []
if device.type == "mps":
    lines.append("Exécution sur Mac Apple Silicon avec le backend mps.")
else:
    lines.append(f"Exécution sous {platform.system()} : le backend mps (Metal, Apple Silicon) n'est pas disponible "
                 f"sur cette machine, le code a donc utilisé « {device.type} » "
                 + (f"({torch.cuda.get_device_name(0)})." if device.type == "cuda" else f"({torch.get_num_threads()} threads)."))
    lines.append("Le code reste compatible mps sans modification : la sélection du device suit la logique de la fiche "
                 "(mps si disponible), étendue à cuda.")
lines.append(f"Vitesse mesurée : {r0['ms_per_step']:.0f} ms par itération (batch {BATCH_SIZE}, U-Net de "
             f"{sum(p.numel() for p in r0['model'].parameters())/1e6:.2f} M paramètres, images 28×28).")
lines.append("Points d'attention connus avec mps : certaines opérations sont moins rapides ou moins stables que sur CUDA "
             "(repli éventuel sur CPU, d'où PYTORCH_ENABLE_MPS_FALLBACK=1). Pour un petit modèle 28×28, le gain d'un GPU "
             "peut être modeste car le coût est dominé par le surcoût de lancement des opérations. C'est pourquoi la fiche "
             "conseille une petite architecture et T entre 100 et 300.")
remark = "\n".join("- " + l for l in lines)
print(remark)
with open(OUT_DIR / "remarque_backend.txt", "w", encoding="utf-8") as f:
    f.write(remark)
''')

md(r'''
## Conclusion
Ce TP a implémenté un DDPM complet : calendrier de bruit, processus direct en forme fermée (vérifié empiriquement), U-Net conditionné par le temps, entraînement par prédiction du bruit et sampling inverse depuis un bruit pur. L'expérience $T=100$ / $T=300$ montre que le nombre de pas et le calendrier $\beta_t$ doivent être choisis **ensemble**, de sorte que $x_T$ soit réellement un bruit gaussien. Toutes les figures, les poids et les mesures sont enregistrés dans le dossier `outputs/`.
''')

nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "ddpm-venv", "display_name": "Python (TP DDPM .venv)", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
out = sys.argv[1] if len(sys.argv) > 1 else "ddpm_tp.ipynb"
nbformat.write(nb, out)
print("Notebook écrit :", out)
'@
[System.IO.File]::WriteAllText($builder, $builderCode, (New-Object System.Text.UTF8Encoding($false)))
Invoke-Native $venvPy @($builder, $notebook) "generation du notebook"
Write-Ok "Notebook : $notebook"

# --------------------------------------------------------------------
# 6. Execution complete du notebook + export HTML
# --------------------------------------------------------------------
Write-Step 6 "Execution du notebook (entrainement de 2 ou 3 modeles)"
$outDir = Join-Path $ProjectDir "outputs"
$env:DDPM_DATASET    = $DatasetPath
$env:DDPM_OUT        = $outDir
$env:DDPM_STEPS      = "$TrainSteps"
$env:DDPM_SCALED_RUN = $(if ($SkipScaledRun) { "0" } else { "1" })
$env:PYTORCH_ENABLE_MPS_FALLBACK = "1"
$env:PYTHONIOENCODING = "utf-8"
# Isoler completement le .venv : ses scripts en tete du PATH, et pas de paquets
# "utilisateur" (AppData\Roaming\Python) d'une autre installation de Python.
$env:Path = (Join-Path $venvDir "Scripts") + ";" + $env:Path
$env:PYTHONNOUSERSITE = "1"
$env:VIRTUAL_ENV = $venvDir
# Noyau Jupyter dedie, qui pointe explicitement vers le python du .venv
Invoke-Native $venvPy @("-m", "ipykernel", "install", "--user", "--name", "ddpm-venv",
                        "--display-name", "Python (TP DDPM .venv)") "enregistrement du noyau Jupyter"
Write-Info "Duree indicative sur CPU : 15 a 45 min selon le processeur (telechargement du dataset inclus)."
Write-Info "La progression detaillee (loss, ms/iteration) sera visible dans le notebook final."
$sw = [Diagnostics.Stopwatch]::StartNew()
Push-Location $ProjectDir
try {
    Invoke-Native $venvPy @("-m", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                            "--ExecutePreprocessor.timeout=-1", "--ExecutePreprocessor.kernel_name=ddpm-venv",
                            $notebook) "execution du notebook"
    Invoke-Native $venvPy @("-m", "nbconvert", "--to", "html", $notebook) "export HTML"
} finally { Pop-Location }
$sw.Stop()
Write-Ok ("Notebook execute en {0:N1} min." -f $sw.Elapsed.TotalMinutes)

# --------------------------------------------------------------------
# Fin
# --------------------------------------------------------------------
$html = [IO.Path]::ChangeExtension($notebook, ".html")
Write-Host ""
Write-Host "================ TERMINE ================" -ForegroundColor Green
Write-Host "  Notebook execute : $notebook"
Write-Host "  Version HTML     : $html"
Write-Host "  Figures, poids   : $outDir"
Write-Host "  Journal          : $logFile"
Write-Host ""
Write-Host "  Pour rouvrir le notebook dans Jupyter :" -ForegroundColor Cyan
Write-Host "    & '$venvPy' -m jupyter notebook '$notebook'"
try { Stop-Transcript | Out-Null } catch {}
if (Test-Path $html) { Invoke-Item $html }
