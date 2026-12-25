<h1 align="center">PnP-SIM: Enhanced 2D Image Reconstruction for 3D Structured Illumination Microscopy</h1>

<p align="center">
  <strong>Arash Atibi</strong>, <strong>Abdulaziz Alqahtani</strong>, and <strong>Chrysanthe Preza*</strong><br>
  Computational Imaging Research Laboratory, Department of Electrical and Computer Engineering<br>
  The University of Memphis, Memphis, Tennessee 38152, USA<br>
  <em>*Corresponding author: cpreza@memphis.edu</em>
</p>

<p align="center">
  <a href="https://opg.optica.org/oe/fulltext.cfm?uri=oe-34-15-28058"><strong>[Optics Express]</strong></a> &nbsp;&bull;&nbsp;
  <a href="https://doi.org/10.1364/OE.596955"><strong>[DOI: 10.1364/OE.596955]</strong></a> &nbsp;&bull;&nbsp;
  <a href="https://github.com/ArashAtibi/PnP-SIM/blob/main/PnP_SIM_2D.ipynb"><strong>[Jupyter Notebook]</strong></a>
</p>

<p align="center">
  <em>Optics Express</em>, Vol. 34, No. 15, pp. 28058&ndash;28080 (2026) &middot; Published 21 July 2026 (Corrected 28 July 2026)
</p>

---

## Overview

**PnP-SIM** is a reconstruction framework that integrates a pretrained denoising neural network (DnCNN) as a plug-and-play (PnP) prior within a physics-based Proximal Alternating Direction Method of Multipliers (Proximal ADMM) solver for three-dimensional structured illumination microscopy (3D-SIM). By combining a **thick-slice 2D forward model**—which incorporates multiple axial slices of the 3D point spread function (PSF)—with a learned denoising prior, the method reconstructs individual focal planes while suppressing out-of-focus light without requiring full 3D volumetric computation.

Although this paper demonstrates 2D slice-based reconstruction using three-wave 3D-SIM (**3D-SIM by 3WSIM**) data (simulated and experimental DeltaVision OMX v4 datasets), the underlying plug-and-play optimization framework is modular and can be adapted to other SIM configurations by substituting their respective imaging forward models. Not all alternative SIM configurations have been experimentally validated within this study.

---

## Methodology

### Thick-Slice Forward Model

Full 3D model-based reconstruction accounts for out-of-focus contributions across a volume, but incurs substantial computational cost. To retain computational efficiency while capturing key axial behavior, PnP-SIM uses a thick-slice 2D approximation based on $Q$ discrete 2D slices of the 3D PSF at axial positions $\{z_q\}_{q=1}^{Q}$ (with $z_1 = 0$ at the focal plane). The predicted 2D measurement at focal plane $z_p$ is given by Equation (3):

$$\hat{g}_{\ell,p}(x,y) := \sum_{q=1}^{Q} \sum_{n=1}^{3} \left[ f_q(x,y) j_{\ell,n}(x,y) \right] \otimes_2 \left[ h_q(x,y) i_{\ell,n}(z = z_q) \right], \quad \text{for } \ell = 1, \dots, L, \tag{3}$$

where $f_q(x,y) := f(x,y,z=z_q)$ are 2D slices of the underlying object $f$, $h_q(x,y) := h(x,y,z=z_q)$ are the corresponding 2D slices of the PSF $h$, and $j_{\ell,n}(x,y)$ and $i_{\ell,n}(z)$ denote the lateral and axial components of the separable 3D structured illumination pattern across $L = 15$ raw acquisitions (three orientations and five phase shifts). The operator $\otimes_2$ denotes 2D convolution. Including neighboring axial slices allows the inverse problem to account for out-of-focus light rather than assigning all measured intensity to the target focal plane.

### PnP-SIM Optimization Formulation

Using the thick-slice forward model in Eq. (3), the joint estimate $\mathbf{f} := \{f_q\}_{q=1}^{Q}$ is obtained by solving the optimization problem in Equation (4):

$$\arg\min_{\mathbf{f}} \left\{ \sum_{\ell=1}^{L} \frac{1}{2} \left\| g_{\ell,p} - \hat{g}_{\ell,p} \right\|_2^2 + \mathcal{D}(\mathbf{f}) + \iota_{NN}(\mathbf{f}) \right\}, \tag{4}$$

where $g_{\ell,p}(x,y) := g_\ell(x,y,z=z_p)$ is the $\ell$-th measured 2D raw SIM image at the focal plane $z_p$, $\mathcal{D}(\mathbf{f})$ represents the pretrained DnCNN denoiser incorporated as a plug-and-play prior, and $\iota_{NN}(\cdot)$ is the indicator functional enforcing non-negativity. The measured input consists solely of the raw SIM images acquired at $z_p$; after optimization, only the first component $f_p := (\mathbf{f}^K)_1$ corresponding to the focal plane is retained as the final reconstructed output.

### Proximal ADMM Algorithm

Problem (4) is solved in the **SCICO** framework using Proximal ADMM with operator splitting ($\mathbf{f}$ as the primary variable, $\mathbf{z}$ as the auxiliary variable, and $\mathbf{u}$ as the scaled dual variable). The proximal step associated with the prior is replaced by the pretrained DnCNN denoiser followed by projection onto the non-negative orthant. The full procedure is summarized in **Algorithm 1**:

<p align="center">
  <img src="figures/algorithm1.png" alt="Algorithm 1: PnP-SIM Proximal ADMM" width="82%">
</p>

*Algorithm 1 from the published paper. Parameters $\mu$ and $\nu$ are determined from the operator norms of $A$ and $B$ ($\mu > \|A\|_2^2$, $\nu > \|B\|_2^2$), $\rho$ is the ADMM penalty parameter, and $K$ is the number of iterations.*

---

## Simulation Results

Evaluations were performed on a simulated 3D star-like object (down-sampled to $256 \times 256 \times 256$ with 40 nm voxel size) across noiseless data (INF) and Poisson noise levels of 22 dB, 17 dB, and 12 dB SNR, using $Q = 10$ PSF slices with $\Delta z = 200\text{ nm}$ axial spacing.

### Lateral Super-Resolution Under Varying Noise Levels

Figure 6 compares normalized lateral reconstructions and intensity profiles along the red arc for **2D-FairSIM**, **2D-PnP-SIM**, and **3D-GWF** across all four noise conditions. In both the noiseless and 22 dB cases, 2D-PnP-SIM resolves spokes at the theoretical SIM resolution limit. At 17 dB, it stays within 10% of the theoretical limit, and at 12 dB (30% reduced resolution for all three methods), it maintains higher contrast than both 2D-FairSIM and 3D-GWF.

<p align="center">
  <img src="figures/figure6.png" alt="Figure 6: Lateral reconstruction results under varying noise levels" width="96%">
</p>

*Figure 6. Lateral reconstruction results (top row) and normalized lateral intensity profiles along the red arc (bottom row, a&ndash;d) from simulated star-like object data at noiseless, 22 dB, 17 dB, and 12 dB SNR using 2D-FairSIM, 2D-PnP-SIM, and 3D-GWF.*

### Quantitative Comparison

Table 2 reports SSIM (%) and PSNR (dB) across the tested noise levels. 2D-PnP-SIM consistently outperforms 2D-FairSIM in both metrics under every noise condition. In the noiseless case (INF), 2D-PnP-SIM exceeds 3D-GWF in both SSIM and PSNR, and at moderate noise levels (22 dB and 17 dB) it maintains higher PSNR than 3D-GWF. At higher noise (12 dB), full 3D-GWF retains higher overall SSIM and PSNR due to volumetric data usage.

**Table 2. Comparison of SSIM (%) and PSNR (dB) values for different noise levels and reconstruction methods (INF denotes the noiseless case).**

**(a) SSIM (%) across noise levels**

| Method | INF | 22 dB | 17 dB | 12 dB |
| :--- | :---: | :---: | :---: | :---: |
| 2D-FairSIM | 87.88 | 86.61 | 84.52 | 67.43 |
| 2D-PnP-SIM | 97.85 | 92.50 | 85.02 | 73.55 |
| 3D-GWF | 95.51 | 95.43 | 94.55 | 93.62 |

**(b) PSNR (dB) across noise levels**

| Method | INF | 22 dB | 17 dB | 12 dB |
| :--- | :---: | :---: | :---: | :---: |
| 2D-FairSIM | 21.26 | 21.20 | 21.11 | 20.67 |
| 2D-PnP-SIM | 25.93 | 26.31 | 25.16 | 23.35 |
| 3D-GWF | 25.89 | 25.09 | 24.77 | 24.12 |

### Optical Sectioning Across Axial Depths

To evaluate optical sectioning at 17 dB SNR, Figure 8 compares lateral (XY) sections reconstructed at three axial depths: $d_0$ (located $0.28\ \mu\text{m}$ from the object center), $d_0 + 0.64\ \mu\text{m}$, and $d_0 + 1.8\ \mu\text{m}$. Across all three depths, 2D-PnP-SIM improves contrast, out-of-focus blur suppression, SSIM, and PSNR relative to 2D-FairSIM, tracking closer to full 3D-GWF while processing each plane independently from a single axial slice of raw data.

<p align="center">
  <img src="figures/figure8.png" alt="Figure 8: Lateral sections at three axial depths" width="90%">
</p>

*Figure 8. Lateral (XY) sections of the star-like object at three axial locations (17 dB SNR): $d_0$, $d_0 + 0.64\ \mu\text{m}$, and $d_0 + 1.8\ \mu\text{m}$. Columns show Truth, 2D-FairSIM, 2D-PnP-SIM, and 3D-GWF along with the SSIM and PSNR values reported for each depth.*

---

## Experimental Results

Figure 10(A) shows reconstructions of the publicly available **OMX LSEC Actin (525 nm)** experimental 3D-SIM dataset from the FairSIM project (DeltaVision OMX v4, $60\times$/1.42 NA oil-immersion objective, 15 raw images per axial plane). Three consecutive axial planes are displayed at $d_0$ ($500\text{ nm}$ from the beginning of the sample), $d_0 + 125\text{ nm}$, and $d_0 + 250\text{ nm}$ alongside a lateral zoomed crop at $d_0$ (row d).

Compared with 2D-FairSIM, 2D-PnP-SIM produces sharper actin filament features and stronger background rejection (orange arrows and row d). In the green-outlined overlays, depth-dependent structures change consistently across planes (white arrows), showing optical sectioning behavior closer to the 3D baselines (3D-OMX, 3D-GWF, and 3D-MBPC) while operating within a slice-based 2D reconstruction pipeline.

<p align="center">
  <img src="figures/figure10a.png" alt="Figure 10(A): Experimental LSEC Actin reconstruction results" width="94%">
</p>

*Figure 10(A). Experimental reconstruction results for the LSEC Actin dataset at depths (a) $d_0$, (b) $d_0 + 125\text{ nm}$, and (c) $d_0 + 250\text{ nm}$, with (d) showing the orange-outlined zoomed lateral crop at $d_0$. Columns compare 2D-FairSIM, 2D-PnP-SIM, 3D-OMX, 3D-GWF, and 3D-MBPC, normalized to $[0, 1]$.*

---

## Python Implementation and Demonstration

This repository includes a self-contained 2D PnP-SIM reconstruction example implemented with **SCICO** (Scientific Computational Imaging Code) in the Jupyter notebook:

- **Notebook:** [`PnP_SIM_2D.ipynb`](https://github.com/ArashAtibi/PnP-SIM/blob/main/PnP_SIM_2D.ipynb)

The notebook simulates a 3D Siemens star phantom (`(128, 128, 32)` after down-sampling), generates synthetic 3D-SIM data with Poisson noise (`(128, 128, 32, 3, 3)`), and reconstructs the central axial plane (`reconstruction_slice = 16`) using `Q = 10` PSF sections (`delta_z = 1` pixel, `rho = 0.5`, `maxiter = 50`).

<p align="center">
  <img src="figures/example_reconstruction.png" alt="Notebook reconstruction comparison: True Object, Widefield, and PnP Reconstruction" width="94%">
</p>

*Comparison from `PnP_SIM_2D.ipynb` (peak-normalized grayscale images, displayed over $[0, 1]$). Quantitative PSNR values reported by the notebook: **Widefield: 11.92 dB**; **PnP Reconstruction: 14.82 dB** (+2.90 dB).*

<p align="center">
  <img src="figures/example_convergence.png" alt="Notebook convergence plot: Proximal ADMM Residuals" width="66%">
</p>

*Primal and dual residual norms over 50 iterations of Proximal ADMM from `PnP_SIM_2D.ipynb`. Final values at iteration 49: primal residual `1.026e+00`, dual residual `1.734e-01` (total runtime `3.99 s`).*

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
