# TP IA visuelle – Modèles génératifs

Travaux pratiques du module **IA visuelle / modèles génératifs** (EMSI Rabat, 5IIR-IADATA, 2026–2027).
Chaque dossier contient le notebook **exécuté** (`.ipynb`) et sa version **HTML** lisible dans un navigateur.

| TP | Sujet | Contenu principal |
|---|---|---|
| [TP 1](TP1_introduction_modeles_generatifs) | Introduction aux modèles génératifs | Premiers modèles et visualisations |
| [TP 2](TP2_AE_VAE_CVAE_PixelCNN) | Autoencodeurs, VAE, CVAE, PixelCNN | Reconstruction, débruitage, espace latent, génération conditionnelle, modèle autorégressif |
| [TP 3](TP3_GAN_StyleGAN) | GAN et StyleGAN | GAN 2D, cGAN, DCGAN, mini-StyleGAN (AdaIN, style mixing, interpolation dans W) |
| [TP 4](TP4_DDPM) | DDPM | Processus direct / inverse, U-Net conditionné par le temps, comparaison T = 100 / 300 |
| [TP 5](TP5_DDIM_score) | DDIM et modèles à base de score | Sampling accéléré, inversion, score matching, VE-SDE, ODE, prédicteur–correcteur |
| [TP 6](TP6_diffusion3d_vs_gan3d) | Diffusion 3D vs GAN 3D | Chaises ModelNet10 voxelisées, MMD / COV / 1-NNA, coût et qualité à budget égal |
| [TP 7](TP7_diffusion_latente) | Diffusion latente texte-image | VAE, CLIP, U-Net à cross-attention, classifier-free guidance, Stable Diffusion |

## Environnement
- Windows, **CPU uniquement** (pas de GPU), Python 3.12, PyTorch.
- Les TP 4 à 7 se relancent avec le script PowerShell fourni dans leur dossier, qui installe l'environnement et exécute le notebook.

## Limites
Les entraînements ont été **raccourcis pour tenir sur CPU** (moins d'epochs ou d'itérations que dans les énoncés). Chaque notebook le précise. Les résultats sont donc moins aboutis qu'avec un GPU, mais les comparaisons entre méthodes restent interprétables.

## Autrice
Zineb Azoulay – [github.com/a-zineb](https://github.com/a-zineb)
