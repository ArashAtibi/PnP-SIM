# PnP-SIM: Plug-and-Play Reconstruction for Structured Illumination Microscopy

[![Paper](https://img.shields.io/badge/Optics%20Express-Paper-blue)](https://doi.org/10.1364/OE.596955) [![Python](https://img.shields.io/badge/Python-SCICO-blue)](https://scico.readthedocs.io/) [![Notebook](https://img.shields.io/badge/Jupyter-Example-orange)](PnP_SIM_2D.ipynb)

**Enhanced 2D image reconstruction for 3D structured illumination microscopy using the plug-and-play priors framework**  
Arash Atibi, Abdulaziz Alqahtani, and Chrysanthe Preza  
*Optics Express* **34**(15), 28058–28080 (2026).  
**Paper:** [https://doi.org/10.1364/OE.596955](https://doi.org/10.1364/OE.596955) | [Python example](PnP_SIM_2D.ipynb)
## Overview

PnP-SIM combines a physics-based imaging model with a pretrained DnCNN denoiser within a proximal alternating direction method of multipliers (ADMM) framework. Thick-slice processing accounts for out-of-focus contributions using multiple axial sections of the 3D point spread function (PSF), allowing reconstruction of a selected focal plane without full volumetric processing.

The framework separates the imaging model from the learned prior and can be adapted to other SIM configurations by incorporating their corresponding forward models. The published study evaluates simulated and experimental three-wave 3D-SIM data.

## Imaging model and reconstruction

The thick-slice approximation predicts each raw SIM image at the target focal plane using $Q$ axial object and PSF slices (Equation 3 in the paper):

```math
\widehat{g}_{\ell,p}(x,y)=
\sum_{q=1}^{Q}\sum_{n=1}^{3}
[f_q(x,y)j_{\ell,n}(x,y)]
\otimes_2
[h_q(x,y)i_{\ell,n}(z=z_q)],
\quad \ell=1,\ldots,L.
```

Here, $f_q$ and $h_q$ are object and PSF slices, $j_{\ell,n}$ and $i_{\ell,n}$ are the lateral and axial illumination components, and $\otimes_2$ denotes 2D convolution. For three-wave SIM, $L=15$ measurements are acquired at the target plane. Neighboring slices are estimated internally to account for out-of-focus light; only the focal-plane component is retained.

The reconstruction combines measurement consistency, a learned denoising prior, and non-negativity (Equation 4 in the paper):

```math
\arg\min_{\mathbf{f}}
\left(
\sum_{\ell=1}^{L}\frac{1}{2}
\lVert g_{\ell,p}-\widehat{g}_{\ell,p}\rVert_2^2
+\mathcal{D}(\mathbf{f})
+\iota_{\mathrm{NN}}(\mathbf{f})
\right)
```

The functional $\mathcal{D}$ represents the plug-and-play DnCNN prior, while $\iota_{\mathrm{NN}}$ enforces non-negativity. The denoiser operates within the iterative solver rather than as an end-to-end SIM reconstruction network.

<p align="center"><img src="figures/algorithm1.png" width="850" alt="Algorithm 1: PnP-based proximal ADMM"></p>

**Algorithm 1.** Proximal ADMM alternates image, auxiliary-variable, and dual-variable updates. The focal-plane estimate is returned after the final iteration.

## Reconstruction results

The simulated star-like object was evaluated at four noise levels using 10 axial PSF slices spaced 200 nm apart.

### Lateral resolution and noise robustness

<p align="center"><img src="figures/figure6.png" width="900" alt="Figure 6: Lateral reconstruction under varying noise levels"></p>

**Figure 6.** Simulated star-like object reconstructed using 2D-FairSIM, 2D-PnP-SIM, and 3D generalized Wiener filtering (3D-GWF). PnP-SIM reaches the theoretical lateral resolution limit for noiseless and 22 dB data and maintains improved contrast as noise increases. At 17 dB, its lateral resolution is within 10% of the theoretical limit.

**Table 2(a). SSIM (%) across noise levels.**

| Method | INF | 22 dB | 17 dB | 12 dB |
|---|---:|---:|---:|---:|
| 2D-FairSIM | 87.88 | 86.61 | 84.52 | 67.43 |
| 2D-PnP-SIM | **97.85** | 92.50 | 85.02 | 73.55 |
| 3D-GWF | 95.51 | **95.43** | **94.55** | **93.62** |

**Table 2(b). PSNR (dB) across noise levels.**

| Method | INF | 22 dB | 17 dB | 12 dB |
|---|---:|---:|---:|---:|
| 2D-FairSIM | 21.26 | 21.20 | 21.11 | 20.67 |
| 2D-PnP-SIM | **25.93** | **26.31** | **25.16** | 23.35 |
| 3D-GWF | 25.89 | 25.09 | 24.77 | **24.12** |

INF denotes noiseless data. Bold values indicate the best result in each column. PnP-SIM improves both metrics over 2D-FairSIM at every tested noise level and achieves higher PSNR than 3D-GWF in three of the four conditions.

### Optical sectioning at different depths

<p align="center"><img src="figures/figure8.png" width="850" alt="Figure 8: Reconstruction at three axial depths"></p>

**Figure 8.** Lateral sections reconstructed from 17 dB simulated data at three axial locations. PnP-SIM improves contrast and structural fidelity relative to 2D-FairSIM, approaching the quality of 3D-GWF without full 3D processing. It does not, however, achieve the full axial resolution of the 3D methods.

### Experimental 3D-SIM data

<p align="center"><img src="figures/figure10a.png" width="900" alt="Figure 10(A): Experimental LSEC actin reconstruction"></p>

**Figure 10(A).** Experimental LSEC actin data acquired with a DeltaVision OMX v4 microscope. The comparison includes 2D-FairSIM, 2D-PnP-SIM, 3D-OMX, 3D-GWF, and 3D-MBPC. PnP-SIM improves contrast and rejection of out-of-focus signal relative to 2D-FairSIM. Three consecutive planes, spaced 125 nm apart, and a zoomed region illustrate local contrast and changes in structures across depth.

*Algorithm 1 and Figures 6, 8, and 10(A) are reproduced from the [published article](https://doi.org/10.1364/OE.596955), © 2026 Optica Publishing Group under the terms of the Optica Open Access Publishing Agreement.*

## Python implementation: 2D-SIM reconstruction example

A self-contained **2D-SIM reconstruction example** implemented with [SCICO](https://scico.readthedocs.io/) is provided in [`PnP_SIM_2D.ipynb`](PnP_SIM_2D.ipynb). This demonstration uses synthetic volumetric data with three illumination orientations and three phase shifts per orientation. It is a separate example, not a reproduction of the paper's three-wave experimental results.

The notebook includes object and PSF generation, SIM data simulation, construction of the forward operator, and proximal ADMM reconstruction with a DnCNN prior. The saved example reconstructs a 128 × 128 focal plane using 10 axial PSF sections and 50 iterations.

<p align="center"><img src="figures/example_reconstruction.png" width="900" alt="True object, widefield and PnP reconstruction"></p>

The saved example improves peak-normalized PSNR from **11.92 dB** (widefield) to **14.82 dB** (PnP reconstruction).

<p align="center"><img src="figures/example_convergence.png" width="550" alt="Proximal ADMM primal and dual residuals"></p>

The primal and dual residuals illustrate the solver's behavior over 50 iterations; they decrease substantially overall, although the primal residual is not monotonic.

**[View the complete executable notebook](PnP_SIM_2D.ipynb)**

## Citation

If you use this work, please cite:

```bibtex
@article{Atibi2026PnPSIM,
  author  = {Atibi, Arash and Alqahtani, Abdulaziz and Preza, Chrysanthe},
  title   = {Enhanced 2D image reconstruction for 3D structured illumination microscopy using the plug-and-play priors framework},
  journal = {Optics Express},
  year    = {2026},
  volume  = {34},
  number  = {15},
  pages   = {28058--28080},
  doi     = {10.1364/OE.596955}
}
```
