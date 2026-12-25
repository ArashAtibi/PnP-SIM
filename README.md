# Plug-and-Play Image Reconstruction for Structured Illumination Microscopy

Structured illumination microscopy (SIM) is a fluorescence microscopy technique that improves spatial resolution by illuminating a specimen with spatially varying patterns. Multiple images acquired under different illumination orientations and phase shifts are combined computationally to reconstruct a higher-resolution image.

This example demonstrates a plug-and-play (PnP) reconstruction framework for SIM using the proximal alternating direction method of multipliers (ADMM) implemented in SCICO. The reconstruction incorporates a DnCNN denoiser as an implicit image prior and a nonnegativity constraint.

A three-dimensional fluorescent object is simulated and imaged using two-dimensional structured illumination and a three-dimensional point spread function (PSF). The reconstruction is performed at a selected axial plane while accounting for contributions from out-of-focus structures.

This example adapts the PnP-SIM reconstruction framework described in [1] to two-dimensional structured illumination microscopy, following the imaging configuration investigated in [6].

The example consists of the following steps:

1. Simulate a three-dimensional fluorescent object and microscope PSF.
2. Generate structured illumination patterns.
3. Simulate noisy SIM measurements.
4. Downsample the simulated data.
5. Define the SIM reconstruction operator.
6. Define the PnP proximal ADMM solver.
7. Perform PnP reconstruction.
8. Evaluate the reconstruction quality and convergence behavior.


```python
# %pip install "scico==0.0.7" "xdesign==0.5.5" "setuptools==80.9.0"
```


```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import rotate
from scipy.special import j0, roots_legendre
from scipy.fft import fftn, ifftn, fftshift, ifftshift
import jax
import jax.numpy as jnp
import scico.numpy as snp
from scico import functional, linop, loss
from scico.linop import operator_norm
from scico.optimize import ProximalADMM
from scico.examples import downsample_volume
from xdesign import SiemensStar, discrete_phantom
import scico.random
from scico import plot, metric
from scipy.ndimage import uniform_filter

```

## 1. Simulation of the fluorescent object and microscope PSF

### Microscope and simulation parameters

The simulated fluorescence microscope uses a high-numerical-aperture oil-immersion objective. The optical system is modeled under homogeneous, aberration-free imaging conditions.

The simulation parameters are summarized below.

| Parameter | Value |
|---|---:|
| Numerical aperture (NA) | 1.42 |
| Fluorescence emission wavelength | 525 nm |
| Refractive index | 1.515 |
| Initial lateral sampling interval | 20 nm |
| Initial axial sampling interval | 20 nm |
| Initial volume dimensions | 256 × 256 × 64 |
| Incoherent lateral cutoff frequency | 5.410 cycles/µm |
| Illumination spatial frequency | 2.705 cycles/µm |
| Illumination pattern period | 369.7 nm |
| Illumination orientations | 0°, 60°, 120° |
| Illumination phase shifts | 0°, 120°, 240° |
| Raw measurements per axial plane | 9 |

The illumination spatial frequency is selected as half the incoherent lateral cutoff frequency of the microscope. The initial sampling interval of 20 nm provides fine spatial sampling for simulating image formation before downsampling.


```python
# Simulation volume dimensions
N = 256  # Lateral image size (X and Y)
nz = 64  # Number of axial slices (Z)

dx = 0.020  # Voxel spacing (µm)
na = 1.42           # Numerical aperture
wavelength = 0.525  # Emission wavelength (µm)
n_medium = 1.515    # Refractive index

uc = 2 * na / wavelength  # Incoherent cutoff frequency
um = 0.5 * uc             # Illumination spatial frequency

theta = np.array([0, 60, 120])
phi = np.array([0, 120, 240])
offs = np.zeros(len(theta))
```

### Three-dimensional Siemens star phantom

A three-dimensional fluorescent phantom is constructed from a two-dimensional Siemens star. The lateral extent and orientation of the star vary along the axial direction, producing a volumetric object with spatially varying structures.

The Siemens star contains features at different spatial frequencies, making it suitable for visually evaluating resolution enhancement. The object intensity is normalized to the range [0, 1].


```python
border = N // 16
star = np.pad(discrete_phantom(SiemensStar(16), N - 2 * border), border)
q = np.arange(N) - (N - 1) / 2
r2 = (q[:, None] ** 2 + q[None, :] ** 2) / (N / 2 - border) ** 2
x_gt = np.zeros((N, N, nz), dtype=np.float32)
for j in range(nz):
    t = (j - (nz - 1) / 2) / (7 * nz / 16)
    section = rotate(star, 10 * t, reshape=False, order=1)
    x_gt[:, :, j] = (section >= 0.5) & (r2 + t**2 <= 1)
True_object = x_gt
```

### Visualization of the simulated object

Eight representative axial sections are displayed to illustrate the three-dimensional structure of the simulated fluorescent object.


```python
slices = np.linspace(nz // 8, nz - 1 - nz // 8, 8).round().astype(int)
fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for ax, z in zip(axes.flat, slices):
    ax.imshow(
        True_object[:, :, z],
        cmap="gray", vmin=0, vmax=1,
        interpolation="nearest"
    )
    ax.set_title(f"Z = {z}")
    ax.axis("off")
fig.suptitle("Simulated 3D Siemens Star")
plt.tight_layout()
plt.show()
```


    
![png](PnP_SIM_2D_files/PnP_SIM_2D_8_0.png)
    


### Three-dimensional point spread function

The three-dimensional point spread function (PSF) describes the spatial response of the fluorescence microscope to a point emitter.

A scalar diffraction model with a circular pupil is used to simulate the PSF under homogeneous, aberration-free imaging conditions. The model incorporates the numerical aperture, fluorescence emission wavelength, refractive index, and spatial sampling interval.

The diffraction integral is evaluated numerically using Gauss–Legendre quadrature. The resulting intensity PSF is normalized to unit sum to preserve the total intensity during convolution.

For additional background on three-dimensional PSF modeling in fluorescence microscopy, see [3, 4] and the [EPFL PSF Generator](https://bigwww.epfl.ch/algorithms/psfgenerator/).


```python
def scalar_psf_3d(shape, pitch, na, wavelength, n_medium):
    """Generate a normalized 3D PSF using scalar diffraction theory."""
    ny, nx, nz = shape
    y = np.arange(ny)[:, None] - ny // 2
    x = np.arange(nx)[None, :] - nx // 2

    r2, index = np.unique(x**2 + y**2, return_inverse=True)
    r = pitch * np.sqrt(r2)
    z = pitch * (np.arange(nz) - nz // 2)

    k = 2 * np.pi / wavelength

    nodes, weights = roots_legendre(160)
    rho = (nodes + 1) / 2

    defocus = np.sqrt(n_medium**2 - (na * rho)**2) - n_medium
    pupil = np.exp(1j * k * np.outer(z, defocus)) * (rho * weights / 2)
    bessel = j0(k * na * np.outer(rho, r))

    intensity = (pupil.real @ bessel)**2 + (pupil.imag @ bessel)**2
    h = intensity[:, index.reshape(ny, nx)].transpose(1, 2, 0)

    return (h / h.sum()).astype(np.float32)


PSF = scalar_psf_3d(True_object.shape, dx, na, wavelength, n_medium)
fig, axes = plt.subplots(1, 2, figsize=(8, 4))

axes[0].imshow(PSF[:, :, nz // 2], cmap="gray")
axes[0].set_title("Lateral PSF (XY)")

axes[1].imshow(PSF[N // 2, :, :].T, cmap="gray")
axes[1].set_title("Axial PSF (XZ)")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()
```


    
![png](PnP_SIM_2D_files/PnP_SIM_2D_10_0.png)
    


## 2. Generate structured illumination patterns

The SIM illumination model is expressed in terms of separable axial (`im`) and lateral (`jm`) components, following the forward modeling framework described in [1].

For two-dimensional structured illumination, the lateral illumination consists of a constant component and a sinusoidal modulation component, while the axial components are set to unity.

The illumination intensity is expressed as

$$
I_{\theta,\phi}(x,y)
=1+\cos\left[2\pi u_m(x\cos\theta+y\sin\theta)+\phi\right].
$$

Here, $u_m$ is the illumination spatial frequency, $\theta$ is the illumination orientation, and $\phi$ is the phase shift.

Three illumination orientations and three phase shifts are used, yielding nine raw SIM measurements per axial plane. This acquisition configuration follows conventional linear 2D SIM principles [2].


```python
def Pattern2D(X, Y, Z, omegaXY, dXY, phiDeg, offsDeg, thetaDeg):
    yy, xx = np.meshgrid(np.arange(X), np.arange(Y))
    Nthe, Nphi, Nm = len(thetaDeg), len(phiDeg), 2
    im = np.ones((1, 1, 1, Nthe, Nphi, Nm), dtype=np.float32)
    jm = np.ones((Y, X, 1, Nthe, Nphi, Nm), dtype=np.float32)
    for l, theta in enumerate(np.deg2rad(thetaDeg)):
        xy = 2 * np.pi * omegaXY[l] * (np.cos(theta)*yy + np.sin(theta)*xx) * dXY
        for k, phi in enumerate(np.deg2rad(phiDeg)):
            jm[:, :, 0, l, k, 1] = np.cos(xy + phi + np.deg2rad(offsDeg[l]))
    return im, jm, Nm

im, jm, Nm = Pattern2D(N, N, nz, np.full(len(theta), um), dx, phi, offs, theta)
```

## 3. Simulate raw SIM measurements

The raw SIM measurements are generated by applying the structured illumination patterns to the three-dimensional fluorescent object and convolving the resulting illuminated object with the microscope PSF.

Using the separable illumination representation in [1], the forward model is expressed as

$$
g_{\theta,\phi}
=\sum_{m=0}^{M-1}
(o\,j_{\theta,\phi,m})*
(h\,i_{\theta,\phi,m}),
$$

where $o$ is the fluorescent object, $h$ is the microscope PSF, and $i$ and $j$ are the axial and lateral illumination components, respectively. The symbol $*$ denotes three-dimensional convolution.

The convolution operations are implemented using centered Fourier transforms under periodic boundary conditions.

The resulting dataset contains nine simulated three-dimensional image stacks corresponding to the different illumination orientations and phase shifts.


```python
def ForwardModel(ob, h, im, jm):
    X, Y, Z = ob.shape
    Nthe, Nphi, Nm = jm.shape[3:]
    g = np.zeros((X, Y, Z, Nthe, Nphi), dtype=np.float32)
    for l in range(Nthe):
        for k in range(Nphi):
            G = np.zeros(ob.shape, dtype=np.complex64)
            for m in range(Nm):
                G += (
                    fftn(ifftshift(ob * jm[:, :, :, l, k, m])) *
                    fftn(ifftshift(h * im[:, :, :, l, k, m]))
                )
            g[:, :, :, l, k] = fftshift(ifftn(G)).real

    return g
g = ForwardModel(True_object, PSF, im, jm)

print("Raw data:", g.shape)
```

    Raw data: (256, 256, 64, 3, 3)


### Simulate photon noise and generate the widefield image

Photon-counting noise is simulated using a Poisson distribution. The raw SIM measurements are scaled to a peak expected photon count of 500 before noise is introduced.

A conventional widefield image is obtained by averaging the noisy SIM measurements over all illumination orientations and phase shifts. This image provides a baseline for evaluating the resolution enhancement achieved by the PnP reconstruction.


```python

# --- Add Poisson noise ---
photons = 500
g = snp.maximum(g, 0)
scale = photons / g.max()
g, key = scico.random.poisson(g * scale, seed=0)
g = g.astype(snp.float32) / scale

# --- Generate widefield image ---
widefield = g.mean(axis=(3, 4))
print("Raw data:", g.shape)

```

    Raw data: (256, 256, 64, 3, 3)


### Visualization of the raw SIM measurements


```python
mid_slice = g.shape[2] // 2

fig, axes = plt.subplots(3, 3, figsize=(10, 10))

vmax = float(g[:, :, mid_slice, :, :].max())

for i in range(3):
    for j in range(3):
        axes[i, j].imshow(
            g[:, :, mid_slice, i, j],
            cmap="gray", vmin=0, vmax=vmax
        )
        axes[i, j].set_title(
            f"Angle = {theta[i]}°, Phase = {phi[j]}°"
        )
        axes[i, j].axis("off")

fig.suptitle(f"Raw SIM Measurements — Z = {mid_slice}")
plt.tight_layout()
plt.show()
```


    
![png](PnP_SIM_2D_files/PnP_SIM_2D_18_0.png)
    


## 4. Downsample the simulated data

The simulated data are downsampled by a factor of two to reduce computational cost and memory requirements. The resulting voxel spacing is 40 nm, and the volume dimensions are reduced from 256 × 256 × 64 to 128 × 128 × 32.

If computational or memory limitations are encountered, a higher downsampling factor can be used at the expense of spatial sampling resolution.


```python
downsampling_rate = 2
r = downsampling_rate

def downsample_sim(g, r):
    return np.stack([np.stack([np.asarray(downsample_volume(g[..., l, k], r))
                               for k in range(g.shape[4])], axis=-1)
                     for l in range(g.shape[3])], axis=-2)

True_object_ds = downsample_volume(True_object, r)
h = uniform_filter(PSF, size=r, mode="wrap", origin=(r - 1) // 2)
psf = downsample_volume(h, r)
psf = psf / psf.sum()
sim_data = downsample_sim(g, r)
widefield_3d_data = downsample_volume(widefield, r)
jm_ds = jm.reshape(N//r, r, N//r, r, *jm.shape[2:]).mean(axis=(1, 3))
im_ds = im

# Use one intensity scale for all exposures and widefield.
scale = float(sim_data.max())
sim_data = sim_data / scale
widefield_3d_data = widefield_3d_data / scale
print('Object:', True_object_ds.shape, 'PSF:', psf.shape)
print('Data:', sim_data.shape, 'Widefield:', widefield_3d_data.shape)
print('im:', im_ds.shape, 'jm:', jm_ds.shape)
```

    Object: (128, 128, 32) PSF: (128, 128, 32)
    Data: (128, 128, 32, 3, 3) Widefield: (128, 128, 32)
    im: (1, 1, 1, 3, 3, 2) jm: (128, 128, 1, 3, 3, 2)


## 5. Define the SIM reconstruction operator

Following the thick-slice approximation described in [1],
the predicted SIM measurement at a selected focal plane
$p$ is expressed as

$$
\hat{g}_{\theta,\phi,p}
=
\sum_{q=0}^{Q-1}
\sum_{m=0}^{M-1}
(x_q\,j_{\theta,\phi,m})
\ast_2
(h_q\,i_{\theta,\phi,m}(z_q)),
$$

where $x_q$ denotes the unknown object component associated
with the axial PSF section $h_q$, $Q$ is the number of
selected axial PSF sections, $M$ is the number of illumination
components, and $\ast_2$ denotes two-dimensional convolution.

The first component, $x_0$, represents the reconstructed
in-focus image, while the remaining components account
for out-of-focus contributions.

For each illumination orientation and phase shift, the
contributions from all selected PSF sections and illumination
components are summed to predict the measured SIM image.

The convolution operations are implemented using SCICO's
`CircularConvolve` linear operators. The individual measurement
operators are combined using `VerticalStack` to construct
the complete SIM forward operator $\mathbf{F}$.


```python
def forward_model(conv0, conv1, components, jm,
                  angle_idx, phase_idx, psf_indices):
    predicted_image = jnp.zeros(components.shape[:2])
    for idx, _ in enumerate(psf_indices):
        predicted_image += (
            conv0[idx] @ (
                components[:, :, idx] * jm[:, :, 0, angle_idx, phase_idx, 0]
            )
            + conv1[idx] @ (
                components[:, :, idx] * jm[:, :, 0, angle_idx, phase_idx, 1]
            )
        )
    return predicted_image

def build_sim_operator(psf_indices, psf, im, jm,
                       angle_idx, phase_idx, sim_data):
    ny, nx = sim_data.shape[:2]
    conv0, conv1 = [], []
    # Modulate the PSF with the axial illumination components
    psf0 = psf * im[0, 0, :, angle_idx, phase_idx, 0]
    psf1 = psf * im[0, 0, :, angle_idx, phase_idx, 1]
    # Construct convolution operators for each axial PSF section
    for q in psf_indices:
        h0 = jnp.asarray(psf0[:, :, q])
        h1 = jnp.asarray(psf1[:, :, q])
        h_center = jnp.array(h0.shape) / 2
        conv0.append(
            linop.CircularConvolve(
                h=h0, input_shape=(ny, nx), h_center=h_center
            )
        )
        conv1.append(
            linop.CircularConvolve(
                h=h1, input_shape=(ny, nx), h_center=h_center
            )
        )
    eval_fn = jax.jit(
        lambda x: forward_model(
            conv0, conv1, x, jm,
            angle_idx, phase_idx, psf_indices
        )
    )
    return linop.LinearOperator(
        input_shape=(ny, nx, len(psf_indices)),
        output_shape=(ny, nx),
        eval_fn=eval_fn,
    )
```

## 6. Define the Plug-and-Play Proximal ADMM solver

The reconstruction follows the plug-and-play (PnP) framework described in [1]. The method combines a physics-based SIM forward operator with a learned image prior to reconstruct an in-focus image while accounting for out-of-focus contributions.

The data fidelity term is defined using a squared $\ell_2$ loss,

$$
\mathcal{D}(\mathbf{x})
=\frac{1}{2}\|\mathbf{F}\mathbf{x}-\mathbf{g}_p\|_2^2,
$$

where $\mathbf{F}$ is the SIM forward operator, $\mathbf{x}$ contains the unknown component images, and $\mathbf{g}$ contains the measured SIM images.

The reconstruction incorporates three components:

- A squared $\ell_2$ data fidelity term.
- A pretrained DnCNN denoiser [5] as an implicit image prior.
- A nonnegativity constraint consistent with fluorescence intensity.

The reconstruction is performed using SCICO's `ProximalADMM` solver. The ADMM operator is constructed by stacking the SIM forward operator with scaled identity operators, and the proximal ADMM parameters are estimated using SCICO's built-in parameter estimation method.

The component images are initialized using an intensity-adjusted widefield image. The first reconstructed component corresponds to the in-focus image.


```python
def solve_sim(
    sim_data, psf, im, jm,
    reconstruction_slice, Q=7, delta_z=1, rho=10,
    maxiter=100, display=True
):
    ny, nx, nz, n_angles, n_phases = sim_data.shape

    # Select axial PSF sections
    psf_center = psf.shape[2] // 2
    psf_indices = psf_center + delta_z * np.arange(Q)

    assert psf_indices.min() >= 0
    assert psf_indices.max() < psf.shape[2]

    # Extract SIM measurements at the reconstruction plane
    measured = snp.asarray(
        sim_data[:, :, reconstruction_slice]
        .transpose(2, 3, 0, 1)
        .reshape(n_angles * n_phases, ny, nx)
    )

    widefield = measured.mean(axis=0)

    # Construct the SIM forward operator
    sim_operators = [
        build_sim_operator(
            psf_indices, psf, im, jm,
            angle_idx, phase_idx, sim_data
        )
        for angle_idx in range(n_angles)
        for phase_idx in range(n_phases)
    ]

    F = linop.VerticalStack(sim_operators)

    # Initialize the component images
    gain = snp.maximum(
        snp.mean(F(snp.ones(F.input_shape))), 1e-12
    )

    x0 = snp.repeat(
        (widefield / gain)[:, :, None], Q, axis=2
    )

    # Construct the ADMM operator
    C0 = linop.Identity(input_shape=(ny, nx, Q))
    alpha = operator_norm(F, 10) / 100

    A = linop.VerticalStack(
        (F, alpha * C0, alpha * C0),
        collapse_output=False,
    )

    mu, nu = ProximalADMM.estimate_parameters(A)

    # Define data fidelity and regularization terms
    terms = functional.SeparableFunctional(
        (
            loss.SquaredL2Loss(y=measured),
            functional.DnCNN("17M"),
            functional.NonNegativeIndicator(),
        )
    )

    # Perform PnP reconstruction
    solver = ProximalADMM(
        f=functional.ZeroFunctional(),
        g=terms,
        A=A,
        B=None,
        rho=rho,
        mu=mu,
        nu=nu,
        x0=x0,
        z0=A(x0),
        maxiter=maxiter,
        itstat_options={"display": display, "period": 10},
    )

    x = snp.maximum(solver.solve(), 0.0)
    history = solver.itstat_object.history(transpose=True)

    return dict(
        x_pnp=x[:, :, 0],
        components=x,
        history=history,
        widefield=widefield,
        measured=measured,
        data_shape=sim_data.shape,
        psf_indices=psf_indices,
        reconstruction_slice=reconstruction_slice,
    )
```

## 7. Perform PnP reconstruction

The reconstruction is performed at the central axial plane of the downsampled SIM dataset.

The reconstruction parameters are defined as follows:

| Parameter | Description | Value |
|---|---|---:|
| `reconstruction_slice` | Axial plane to reconstruct | 16 |
| `Q` | Number of selected axial PSF sections | 10 |
| `delta_z` | Spacing between PSF sections in axial pixels | 1 |
| `rho` | ADMM penalty parameter | 0.5 |
| `maxiter` | Maximum number of iterations | 50 |

The selected PSF sections represent the in-focus contribution and contributions associated with increasing defocus distances.

The solver returns the reconstructed in-focus image, estimated component images, and convergence statistics.


```python
# --- Reconstruction parameters ---

reconstruction_slice = sim_data.shape[2] // 2
Q = 10          # Number of axial PSF sections
delta_z = 1     # Spacing between PSF sections in axial pixels
rho = 0.5         # ADMM penalty parameter
maxiter = 50    # Maximum number of iterations

# --- Perform PnP reconstruction ---

result = solve_sim(
    sim_data,
    psf,
    im_ds,
    jm_ds,
    reconstruction_slice=reconstruction_slice,
    Q=Q,
    delta_z=delta_z,
    rho=rho,
    maxiter=maxiter,
    display=True,
)

x_pnp = result["x_pnp"]
hist = result["history"]

print("SIM data shape:", result["data_shape"])
print("Reconstructed axial plane:", reconstruction_slice)
print("PSF section indices:", result["psf_indices"])
print("Reconstruction shape:", x_pnp.shape)
```

    Iter  Time      Prml Rsdl  Dual Rsdl
    ------------------------------------
       0  6.84e-01  1.547e+01  1.547e+01
      10  1.33e+00  1.122e+00  3.900e-01
      20  1.99e+00  7.928e-01  1.775e-01
      30  2.68e+00  9.265e-01  1.912e-01
      40  3.38e+00  9.364e-01  1.717e-01
      49  3.99e+00  1.026e+00  1.734e-01
    SIM data shape: (128, 128, 32, 3, 3)
    Reconstructed axial plane: 16
    PSF section indices: [16 17 18 19 20 21 22 23 24 25]
    Reconstruction shape: (128, 128)


## 8. Evaluate the reconstruction

The reconstructed in-focus image is compared with the
corresponding ground-truth image and the conventional
widefield image.

Reconstruction quality is evaluated using the peak
signal-to-noise ratio (PSNR) after peak intensity
normalization.

The primal and dual residuals illustrate the convergence
behavior of the proximal ADMM algorithm.


```python
reference = np.asarray(True_object_ds[:, :, reconstruction_slice])
widefield = np.asarray(widefield_3d_data[:, :, reconstruction_slice])
x_pnp = np.asarray(result["x_pnp"])

# Peak-normalize images for comparison
reference = reference / reference.max()
wf_norm = widefield / widefield.max()
pnp_norm = x_pnp / x_pnp.max()

fig, axes = plot.subplots(1, 3, figsize=(15, 5))

panels = [
    ("True Object", reference),
    ("Widefield", wf_norm),
    ("PnP Reconstruction", pnp_norm),
]

for ax, (title, image) in zip(axes, panels):
    if title != "True Object":
        title += f"\nPSNR: {metric.psnr(reference, image):.2f} dB"

    ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    ax.set_title(title)
    ax.axis("off")

fig.tight_layout()
fig.show()
```

    /tmp/ipykernel_2548224/476680183.py:27: UserWarning: FigureCanvasAgg is non-interactive, and thus cannot be shown
      fig.show()



    
![png](PnP_SIM_2D_files/PnP_SIM_2D_28_1.png)
    



```python
fig, ax = plot.subplots(figsize=(7, 4))

ax.semilogy(hist.Iter, hist.Prml_Rsdl, label="Primal")
ax.semilogy(hist.Iter, hist.Dual_Rsdl, label="Dual")

ax.set(
    xlabel="Iteration",
    ylabel="Residual norm",
    title="Proximal ADMM Residuals",
)

ax.legend()
fig.show()
```

    /tmp/ipykernel_2548224/406767351.py:13: UserWarning: FigureCanvasAgg is non-interactive, and thus cannot be shown
      fig.show()



    
![png](PnP_SIM_2D_files/PnP_SIM_2D_29_1.png)
    


## References

[1] A. Atibi, A. Alqahtani, and C. Preza, “Enhanced 2D image reconstruction for 3D structured illumination microscopy using the plug-and-play priors framework,” *Optics Express*, vol. 34, no. 15, pp. 28058–28080, 2026. [https://doi.org/10.1364/OE.596955](https://doi.org/10.1364/OE.596955).

[2] M. G. L. Gustafsson, “Surpassing the lateral resolution limit by a factor of two using structured illumination microscopy,” *Journal of Microscopy*, vol. 198, no. 2, pp. 82–87, 2000. [https://doi.org/10.1046/j.1365-2818.2000.00710.x](https://doi.org/10.1046/j.1365-2818.2000.00710.x).

[3] S. F. Gibson and F. Lanni, “Experimental test of an analytical model of aberration in an oil-immersion objective lens used in three-dimensional light microscopy,” *Journal of the Optical Society of America A*, vol. 9, no. 1, pp. 154–166, 1992.

[4] H. Kirshner, F. Aguet, D. Sage, and M. Unser, “3-D PSF fitting for fluorescence microscopy: implementation and localization application,” *Journal of Microscopy*, vol. 249, no. 1, pp. 13–25, 2013.

[5] K. Zhang, W. Zuo, Y. Chen, D. Meng, and L. Zhang, “Beyond a Gaussian denoiser: Residual learning of deep CNN for image denoising,” *IEEE Transactions on Image Processing*, vol. 26, no. 7, pp. 3142–3155, 2017.

[6] A. Atibi, A. Alqahtani, and C. Preza, “Image Reconstruction in Structured Illumination Microscopy Using The Plug-and-Play Methods,” in *Optica Imaging Congress*, paper CTh5A.2, 2024. https://doi.org/10.1364/COSI.2024.CTh5A.2.

## Additional resources

- [Original research article](https://doi.org/10.1364/OE.596955)
- [Arash Atibi — GitHub](https://github.com/ArashAtibi)
- [SCICO documentation](https://scico.readthedocs.io/)
- [EPFL PSF Generator](https://bigwww.epfl.ch/algorithms/psfgenerator/)
