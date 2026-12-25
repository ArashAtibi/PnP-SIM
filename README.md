<h1 align="center">PnP-SIM</h1>

<p align="center">
  <strong>Enhanced 2D image reconstruction for 3D structured illumination microscopy using the plug-and-play priors framework</strong>
</p>

<p align="center">
  <a href="https://doi.org/10.1364/OE.596955"><img src="https://img.shields.io/badge/Optics%20Express-Vol.%2034%2C%20No.%2015-blue" alt="Optics Express"></a>
  <a href="https://scico.readthedocs.io/"><img src="https://img.shields.io/badge/Python-SCICO-blue" alt="Python SCICO"></a>
  <a href="PnP_SIM_2D.ipynb"><img src="https://img.shields.io/badge/Jupyter-PnP__SIM__2D.ipynb-orange" alt="Jupyter Notebook"></a>
</p>

<p align="center">
  <strong>Arash Atibi</strong>, <strong>Abdulaziz Alqahtani</strong>, and <strong>Chrysanthe Preza*</strong><br>
  Computational Imaging Research Laboratory, Department of Electrical and Computer Engineering<br>
  The University of Memphis, Memphis, Tennessee 38152, USA<br>
  <em>*Corresponding author: cpreza@memphis.edu</em>
</p>

<p align="center">
  <a href="https://opg.optica.org/oe/fulltext.cfm?uri=oe-34-15-28058"><strong>[Paper]</strong></a> &nbsp;&bull;&nbsp;
  <a href="https://doi.org/10.1364/OE.596955"><strong>[DOI: 10.1364/OE.596955]</strong></a> &nbsp;&bull;&nbsp;
  <a href="PnP_SIM_2D.ipynb"><strong>[Python Example]</strong></a>
</p>

<p align="center">
  <em>Optics Express</em> <strong>34</strong>(15), 28058&ndash;28080 (2026)
</p>

---

## Overview

**PnP-SIM** integrates a pretrained denoising neural network (DnCNN) as a plug-and-play (PnP) prior within a physics-based proximal alternating direction method of multipliers (Proximal ADMM) framework. By using a thick-slice 2D forward model that incorporates multiple axial slices of the 3D point spread function (PSF), the method reconstructs selected focal planes while suppressing out-of-focus light without full volumetric computation.

Because the imaging model is decoupled from the learned prior, the framework can be adapted to other SIM configurations by substituting their respective forward models. The published paper demonstrates simulated and experimental evaluation specifically on three-wave 3D-SIM (**3D-SIM by 3WSIM**) data; alternative SIM configurations have not all been experimentally validated in this study.

---

## Imaging Model and Reconstruction

The thick-slice approximation predicts each measured 2D SIM image at the target focal plane $z_p$ using $Q$ discrete axial object and PSF slices $\{z_q\}_{q=1}^{Q}$ (with $z_1 = 0$ at the focal plane):

$$\hat{g}_{\ell,p}(x,y) := \sum_{q=1}^{Q} \sum_{n=1}^{3} \left[ f_q(x,y) j_{\ell,n}(x,y) \right] \otimes_2 \left[ h_q(x,y) i_{\ell,n}(z = z_q) \right], \quad \text{for } \ell = 1, \dots, L, \tag{3}$$

where $f_q(x,y) := f(x,y,z=z_q)$ and $h_q(x,y) := h(x,y,z=z_q)$ are 2D slices of the object and PSF, $j_{\ell,n}(x,y)$ and $i_{\ell,n}(z)$ are the lateral and axial illumination components, and $\otimes_2$ denotes 2D convolution. For 3D-SIM by 3WSIM, $L = 15$ raw images (three orientations and five phase shifts) are acquired at $z_p$. Neighboring slices are estimated internally to account for out-of-focus contributions; only the focal-plane component is retained.

Using Eq. (3), the joint estimate $\mathbf{f} := \{f_q\}_{q=1}^{Q}$ minimizes a composite objective combining measurement consistency, a learned denoising prior, and non-negativity:

$$\arg\min_{\mathbf{f}} \left\{ \sum_{\ell=1}^{L} \frac{1}{2} \left\| g_{\ell,p} - \hat{g}_{\ell,p} \right\|_2^2 + \mathcal{D}(\mathbf{f}) + \iota_{NN}(\mathbf{f}) \right\}, \tag{4}$$

where $g_{\ell,p}$ is the $\ell$-th measured 2D raw image at $z_p$, $\mathcal{D}(\mathbf{f})$ denotes the pretrained DnCNN denoiser used as a plug-and-play prior, and $\iota_{NN}(\cdot)$ is the indicator functional enforcing non-negativity. The denoiser operates inside the iterative solver rather than as an end-to-end SIM reconstruction network.

<p align="center">
  <img src="figures/algorithm1.png" alt="Algorithm 1: PnP-based Proximal ADMM" width="82%">
</p>

**Algorithm 1.** Proximal ADMM alternates updates of the image variable $\mathbf{f}$, auxiliary variable $\mathbf{z}$, and scaled dual variable $\mathbf{u}$, with step parameters $\mu > \|A\|_2^2$, $\nu > \|B\|_2^2$, and penalty parameter $\rho$. After $K$ iterations, the focal-plane slice $f_p := (\mathbf{f}^K)_1$ is returned.

---

## Reconstruction Results

Simulation evaluations use a 3D star-like object ($256 \times 256 \times 256$ down-sampled grid, 40 nm voxel size) reconstructed with $Q = 10$ PSF slices at $\Delta z = 200\text{ nm}$ axial spacing.

### Lateral Resolution and Noise Robustness

<p align="center">
  <img src="figures/figure6.png" alt="Figure 6: Lateral reconstruction under varying noise levels" width="95%">
</p>

**Figure 6.** Lateral reconstructions (top) and normalized intensity profiles along the red arc (bottom, a&ndash;d) for 2D-FairSIM, 2D-PnP-SIM, and 3D generalized Wiener filtering (3D-GWF) across noiseless (INF), 22 dB, 17 dB, and 12 dB SNR data. 2D-PnP-SIM resolves spokes at the theoretical lateral limit for noiseless and 22 dB data, stays within 10% of the limit at 17 dB, and maintains higher contrast than both baselines at 12 dB (30% reduced resolution).

**Table 2(a). SSIM (%) across noise levels.**

| Method | INF | 22 dB | 17 dB | 12 dB |
| :--- | ---: | ---: | ---: | ---: |
| 2D-FairSIM | 87.88 | 86.61 | 84.52 | 67.43 |
| 2D-PnP-SIM | **97.85** | 92.50 | 85.02 | 73.55 |
| 3D-GWF | 95.51 | **95.43** | **94.55** | **93.62** |

**Table 2(b). PSNR (dB) across noise levels.**

| Method | INF | 22 dB | 17 dB | 12 dB |
| :--- | ---: | ---: | ---: | ---: |
| 2D-FairSIM | 21.26 | 21.20 | 21.11 | 20.67 |
| 2D-PnP-SIM | **25.93** | **26.31** | **25.16** | 23.35 |
| 3D-GWF | 25.89 | 25.09 | 24.77 | **24.12** |

*INF denotes noiseless data. Bold values indicate the best result in each column. 2D-PnP-SIM improves both metrics over 2D-FairSIM at every tested noise level and achieves higher PSNR than 3D-GWF in three of the four conditions (INF, 22 dB, and 17 dB), while 3D-GWF retains higher SSIM under noise and higher PSNR at 12 dB.*

### Optical Sectioning at Different Depths

<p align="center">
  <img src="figures/figure8.png" alt="Figure 8: Reconstruction at three axial depths" width="90%">
</p>

**Figure 8.** Lateral (XY) sections reconstructed from 17 dB simulated data at $d_0$ ($0.28\ \mu\text{m}$ from the object center), $d_0 + 0.64\ \mu\text{m}$, and $d_0 + 1.8\ \mu\text{m}$. Across all three depths, 2D-PnP-SIM improves contrast, SSIM, and PSNR relative to 2D-FairSIM and approaches 3D-GWF without full 3D processing, though it does not achieve the full axial resolution of 3D methods.

### Experimental 3D-SIM Data

<p align="center">
  <img src="figures/figure10a.png" alt="Figure 10(A): Experimental LSEC actin reconstruction" width="94%">
</p>

**Figure 10(A).** Experimental LSEC actin dataset (FairSIM collection, DeltaVision OMX v4, $60\times$/1.42 NA objective) shown at depths $d_0$ (500 nm from the beginning of the sample), $d_0 + 125\text{ nm}$, and $d_0 + 250\text{ nm}$, with zoomed lateral crops at $d_0$ (row d). Columns compare 2D-FairSIM, 2D-PnP-SIM, 3D-OMX, 3D-GWF, and 3D-MBPC (normalized to $[0, 1]$). 2D-PnP-SIM improves local contrast and out-of-focus suppression (orange arrows) and tracks axial changes more consistently (white arrows, green overlays) than 2D-FairSIM.

*Algorithm 1 and Figures 6, 8, and 10(A) are reproduced from the [published article](https://doi.org/10.1364/OE.596955), &copy; 2026 Optica Publishing Group under the terms of the Optica Open Access Publishing Agreement.*

---

## Python Implementation and Demonstration

A self-contained **2D PnP-SIM reconstruction example** implemented with [SCICO](https://scico.readthedocs.io/) is provided in [`PnP_SIM_2D.ipynb`](PnP_SIM_2D.ipynb). This notebook demonstrates synthetic volumetric data with three illumination orientations and three phase shifts per orientation (a separate 2D-SIM example, not a reproduction of the paper's three-wave $3 \times 5$ experimental results).

The notebook covers phantom and PSF generation, SIM data simulation, forward operator construction, and Proximal ADMM reconstruction with a DnCNN prior. The saved run reconstructs the central $128 \times 128$ focal plane (`reconstruction_slice = 16`) using `Q = 10` PSF sections (`delta_z = 1` pixel, `rho = 0.5`, `maxiter = 50`).

<p align="center">
  <img src="figures/example_reconstruction.png" alt="Notebook reconstruction comparison: True Object, Widefield, and PnP Reconstruction" width="94%">
</p>

*Saved example from `PnP_SIM_2D.ipynb` (peak-normalized grayscale images, displayed over $[0, 1]$). Peak-normalized PSNR improves from **11.92 dB** (widefield) to **14.82 dB** (PnP reconstruction, +2.90 dB).*

<p align="center">
  <img src="figures/example_convergence.png" alt="Notebook convergence plot: Proximal ADMM Residuals" width="65%">
</p>

*Primal and dual residual norms over 50 Proximal ADMM iterations from `PnP_SIM_2D.ipynb`. Both residuals drop substantially overall (ending at `1.026e+00` primal and `1.734e-01` dual at iteration 49 in `3.99 s`), though the primal residual is not strictly monotonic.*

**[View the complete executable notebook (`PnP_SIM_2D.ipynb`)](PnP_SIM_2D.ipynb)**

---

## Citation

If you use this work or repository in your research, please cite:

```bibtex
@article{Atibi2026PnPSIM,
  author  = {Atibi, Arash and Alqahtani, Abdulaziz and Preza, Chrysanthe},
  title   = {Enhanced 2D image reconstruction for 3D structured illumination microscopy using the plug-and-play priors framework},
  journal = {Optics Express},
  volume  = {34},
  number  = {15},
  pages   = {28058--28080},
  year    = {2026},
  month   = jul,
  doi     = {10.1364/OE.596955},
  url     = {https://opg.optica.org/oe/fulltext.cfm?uri=oe-34-15-28058}
}
```
