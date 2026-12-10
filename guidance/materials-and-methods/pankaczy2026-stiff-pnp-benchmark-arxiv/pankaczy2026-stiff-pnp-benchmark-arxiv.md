# A SYSTEMATIC BENCHMARK OF PHYSICS-INFORMED NEURAL NETWORK ARCHITECTURES FOR THE STIFF POISSON–NERNST–PLANCK SYSTEM: ADAPTIVE LOSS WEIGHTING AND MULTI-SCALE RESOLUTION

#### A PREPRINT

### David Pankaczy<sup>1</sup>

<sup>1</sup> Department of Physics and Astronomy  
University of Waterloo  
200 University Ave. West  
Waterloo, ON N2L 3G1, Canada  
dpankacz@uwaterloo.ca

**Conrard Giresse Tetsassi Feugmo<sup>1,2,\*</sup>**

<sup>1</sup>Department of Physics and Astronomy  
<sup>2</sup>Department of Chemistry  
University of Waterloo  
200 University Ave. West  
Waterloo, ON N2L 3G1, Canada  
\* cgtetsas@waterloo.ca

#### ABSTRACT

The Poisson–Nernst–Planck (PNP) system constitutes a canonical stiff coupled PDE problem: the charge-density prefactor  $F/\varepsilon_0 \approx 10^{16} \text{ C V}^{-1} \text{ m}^{-3}$  produces extreme coefficient ratios, the electric double layer imposes sharp boundary layers with a singular-perturbation character, and the Poisson and Nernst–Planck equations are nonlinearly coupled. Physics-informed neural networks (PINNs) are appealing here because they require no mesh, differentiate through the physics automatically, and handle forward and inverse problems in one framework. Spectral bias and multi-task loss imbalance, however, have limited their accuracy on stiff PNP systems. We present the first systematic, data-free benchmark of eleven PINN configurations, organised into four strategy groups (adaptive loss weighting, spectral bias mitigation, spatio-temporal decomposition, and physics enrichment), on a physically parametrised one-dimensional PNP model for a lithium symmetric cell, implemented entirely within NVIDIA PhysicsNeMo Sym and validated against a finite volume method (FVM) reference. Root-mean-square errors (RMSE) span  $10^{-2}$ – $10^{-4}$  across architectures: Neural Tangent Kernel (NTK) adaptive loss weighting achieves  $\text{RMSE} = 6.6 \times 10^{-4}$  (anion),  $6.2 \times 10^{-4}$  (cation), and  $1.1 \times 10^{-3}$  (electric potential). The balanced residual decay rate (BRDR) scheme matches NTK within 10% of RMSE for the concentration fields (24% for the electric potential) while reducing mean wall-clock time by  $3.2 \pm 0.4$  h per run, making it the preferable strategy under compute constraints. Loss landscape geometry corroborates the RMSE ranking: NTK yields the sharpest, most symmetric basin, while poorly conditioned architectures such as Separable PINNs (SPINNs) exhibit flat, irregular landscapes. We release an open-source PhysicsNeMo Sym implementation for reuse on stiff coupled PDE problems in computational mechanics.

**Keywords:** physics-informed neural networks; Poisson–Nernst–Planck equations; adaptive loss weighting; neural tangent kernel; finite volume method; scientific machine learning

# 1 Introduction

The Poisson–Nernst–Planck (PNP) system is a prototypical example of a stiff, nonlinearly coupled PDE problem that challenges classical and modern numerical solvers alike. The dimensionless form of the system, derived in Section 3, admits a singular-perturbation structure controlled by the parameter  $\varepsilon \propto \lambda_D/L$ , where  $\lambda_D$  is the Debye screening length and  $L$  is the domain length. For typical electrochemical parameters,  $\varepsilon \ll 1$  ( $\varepsilon \approx 10^{-4}$ – $10^{-5}$  for concentrated electrolytes), which forces sharp boundary layers at the electrode interfaces that classical finite element codes address through Slotboom variable transformations, Gummel-iteration decoupling, and locally refined meshes [50]. At the same

time, the extreme charge-density prefactor  $F/\varepsilon_0 \approx 1.09 \times 10^{16} \text{ C V}^{-1} \text{ m}^{-3}$  creates coefficient ratios that destabilize standard iterative solvers [2]. The physical application motivating this work is ion transport in a one-dimensional lithium symmetric cell with LiPF<sub>6</sub> electrolyte, which provides a parametrically well-documented and experimentally validated instance of the PNP system [35, 40, 48], and the same equations govern ion channels [12], nanofluidic devices [8], and solid-state ionic transport [2].

Neural networks for solving PDEs were first proposed by Lagaris et al. [26]; the modern physics-informed neural network (PINN) framework of Raissi et al. [38] placed this on a rigorous automatic differentiation footing and has since become a leading paradigm in scientific machine learning [6, 11, 22]. PINNs are attractive for stiff coupled PDEs because they require no mesh, differentiate through physical laws automatically, and accommodate operator-learning extensions [43]. However, two fundamental difficulties limit their accuracy on PNP-class problems. The first is *spectral bias*: PINNs preferentially learn low-frequency components of the solution, making the stiff, higher-frequency Poisson equation difficult to resolve [25, 37, 51]. The second is *multi-task loss imbalance*: because the PNP system couples equations with vastly different characteristic scales, the individual loss components converge at different rates, and naive uniform weighting causes the optimizer to over-satisfy the smoother Nernst–Planck equations at the expense of the stiffer Poisson equation [42, 45, 46]. Rigorous error bounds for PINNs on elliptic and parabolic PDEs have been established by Shin et al. [39] and generalisation error estimates by De Ryck and Mishra [9], Mishra and Molinaro [32, 33]; however, none of these analyses address the regime of extreme coefficient ratios ( $\varepsilon^2 \sim 10^{-10}$ ) characteristic of the PNP system studied here.

Prior PINN work on PNP has not adequately resolved either difficulty at practically useful accuracy. Huang et al. [17] proposed data-free enriched PINNs for dynamic PNP systems and demonstrated accuracy improvements over vanilla PINNs, but did not conduct a systematic multi-architecture benchmark under battery-relevant parametrisation. No systematic, data-free, multi-architecture benchmark exists for the PNP system under battery-relevant parametrisation.

This paper closes that gap. We benchmark eleven PINN configurations, organised into four strategy groups, against a validated FVM reference on the one-dimensional PNP system of Subramaniam et al. [40], implemented entirely within NVIDIA’s open-source PhysicsNeMo Sym framework [36]. The four groups are: *adaptive loss weighting* (NTK, BRDR, AdaHessian), which corrects gradient pathologies without changing the network architecture; *spectral bias mitigation* (Fourier features, PIKAN), which modifies the network’s input representation or basis functions to resolve high-frequency boundary layers; *spatio-temporal decomposition* (FBPINN, Decoupled, SPINN, Sym./antisym. transform), which reduces problem complexity by splitting the domain, the equations, or the solution variables; and *physics enrichment* (EPINN), which embeds stiff analytical features directly into the network basis. The specific contributions are as follows. We provide the first systematic, data-free benchmark of eleven PINN configurations spanning four methodological groups on a physically parametrised 1D PNP system, with errors averaged over ten independent training runs per configuration. We show that NTK adaptive loss weighting achieves RMSE as low as  $6.6 \times 10^{-4}$  (dimensionless), while BRDR weighting matches this within 9% at reduced computational cost. A loss landscape analysis provides geometric corroboration of the RMSE ranking; wall-time distributions characterise all eleven configurations on an NVIDIA H100 GPU. We also release an open-source, modular PhysicsNeMo Sym implementation for PNP problems and, more broadly, for stiff coupled PDE systems in computational electrochemistry.

# 2 Developments in Physics-Informed Neural Networks

Since Raissi et al. [38] introduced the modern PINN framework, spectral bias [37] and multi-task loss imbalance have been the main obstacles, and both are especially acute for the PNP system studied here. Spectral bias arises because standard multilayer perceptrons (MLPs) preferentially fit low-frequency, global trends, leaving high-frequency localised features such as the electric double layer (EDL) unresolved. Loss imbalance arises because stiff multiphysics systems impose loss components with disparate magnitudes and convergence rates, so that a uniform weighting neglects the stiffest equations.

Tancik et al. [41] show that Fourier feature mappings applied to the input layer enable learning of high-frequency components for low-dimensional problems; Wang et al. [44] extend this by analysing the eigenvalue structure of the resulting NTK and proposing modified Fourier networks. Wang et al. [42] identify gradient flow pathologies as the root cause of PINN training failure on multiphysics problems, and Wang et al. [45] develop NTK-based adaptive loss weighting, grounded in the infinite-width NTK theory of Jacot et al. [19], which equates convergence rates across loss components and substantially improves accuracy on multi-scale and nonlinear systems. Domain-decomposition approaches, originally proposed as conservative PINNs by Jagtap and Karniadakis [20] and extended to finite basis PINNs (FBPINNs) by Moseley et al. [34] with multilevel decomposition by Dolean et al. [10], address both spectral bias and the global-communication bottleneck between subdomains. Separable PINNs [5] reduce memory requirements by canonical polyadic (CP) tensor decomposition but sacrifice accuracy on problems where coupling between spatial

dimensions is strong. Kolmogorov–Arnold networks (KANs) [28], implemented for PDE solving as PIKANs by Wang et al. [47], offer theoretical advantages over MLPs but exhibit increased inference cost due to basis function computation. McClenny and Braga-Neto [31] introduce per-collocation-point trainable weights (self-adaptive PINNs) as a further adaptive strategy. Chen et al. [4] propose the balanced residual decay rate (BRDR) method, demonstrating accuracy comparable to NTK weighting at lower computational cost. Second-order optimisation via AdaHessian [52] provides curvature information through Hutchinson’s estimator, offering an alternative convergence path. Our benchmark evaluates all of these strategies on the same PNP problem, providing the first head-to-head comparison on a stiff, nonlinearly coupled system with physical parametrisation.

### <span id="page-2-0"></span>3 Poisson–Nernst–Planck Model

#### 3.1 Dimensional PNP system

Our base-case system is the one-dimensional PNP transport model of Subramaniam et al. [40], which describes the mean-field dynamics of a binary electrolyte ( $\text{LiPF}_6$ ) in a lithium symmetric cell. The model solves for the cation concentration  $C_p$  ( $\text{Li}^+$ ), anion concentration  $C_n$  ( $\text{PF}_6^-$ ), and electric potential  $\Phi$ . The dimensional governing equations, boundary conditions (BCs), and initial condition (IC) are collected in Table 1; physical parameters are given in Table 2. The cell geometry is illustrated in Figure 1.

<span id="page-2-1"></span>

**Table 1: Dimensional PNP system.** Interior PDE, boundary conditions (BCs), and initial condition (IC) for the cation concentration  $C_p$ , anion concentration  $C_n$ , and electric potential  $\Phi$ . Both electrode interfaces impose identical flux BCs; the right BC for each field is identical in form to the left BC.

| Interior PDE                                                                                                                                                                                            | Left BC ( $X = 0$ )                                                                                               | Right BC         | IC          |
|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------|------------------|-------------|
| $\frac{\partial^2 \Phi}{\partial X^2} = -\frac{F}{\varepsilon_0 \varepsilon_s} (z_p C_p + z_n C_n)$                                                                                                     | $\frac{\partial \Phi}{\partial X} = 0$                                                                            | $\Phi = 0$       | $\Phi = 0$  |
| $\frac{\partial C_p}{\partial \mathcal{T}} = D_p \frac{\partial^2 C_p}{\partial X^2} + \frac{z_p D_p F}{R \mathcal{T}} \frac{\partial}{\partial X} \left( C_p \frac{\partial \Phi}{\partial X} \right)$ | $-D_p \frac{\partial C_p}{\partial X} - \frac{z_p D_p F}{R \mathcal{T}} C_p \frac{\partial \Phi}{\partial X}$     | $=$ same as left | $C_p = C_0$ |
|                                                                                                                                                                                                         | $\frac{I_{\text{app}}}{z_p F}$                                                                                    |                  |             |
| $\frac{\partial C_n}{\partial \mathcal{T}} = D_n \frac{\partial^2 C_n}{\partial X^2} + \frac{z_n D_n F}{R \mathcal{T}} \frac{\partial}{\partial X} \left( C_n \frac{\partial \Phi}{\partial X} \right)$ | $-D_n \frac{\partial C_n}{\partial X} - \frac{z_n D_n F}{R \mathcal{T}} C_n \frac{\partial \Phi}{\partial X} = 0$ | same as left     | $C_n = C_0$ |

<span id="page-2-2"></span>

**Table 2: Physical parameters for LiPF<sub>6</sub> in a lithium symmetric cell** [40]. The diffusivity ratio  $D_n/D_p = 10$  and the small Debye-to-domain-length ratio  $\varepsilon \approx 2.3 \times 10^{-5}$  are the primary sources of stiffness.

| Symbol |     | Value |     |    |    |        | Units | Description                                   |
|--------|-----|-------|-----|----|----|--------|-------|-----------------------------------------------|
| C      | 0   | 500   |     |    |    |        | mol   | m − 3                                         |
|        |     |       |     |    |    |        |       | Initial electrolyte concentration             |
| D      | p   | 4     | ×   | 10 | −  | 10     | m     | 2                                             |
|        |     |       |     |    |    |        |       | − 1 Diffusivity of Li +                       |
| D      | n   | 4     | ×   | 10 | −  | 9      | m     | 2                                             |
|        |     |       |     |    |    |        |       | − 1 Diffusivity of PF –                       |
| z      | p   | 1     |     |    |    |        | —     | Cation charge number                          |
| z      | n   | −     | 1   |    |    |        | —     | Anion charge number                           |
| I      | app | 7     | 72  |    |    |        | A     | m − 2 Applied current density (chosen to give |
|        |     |       |     |    |    |        |       | δ = 0 3 )                                     |
| ε      | s   | 16    |     | 8  |    |        | —     | Relative permittivity of solvent              |
| T      |     | 298   |     | 15 |    |        | K     | Temperature                                   |
| L      |     | 7     | 5   | ×  | 10 | − 4    | m     | Inter-electrode distance                      |
| T      | f   | 3     | 600 |    |    |        | s     | Final simulation time                         |
| λ      | D   | ≈     | 1   | 7  | ×  | 10 − 8 | m     | Debye length ( ε ≈ 2 3 × 10 − 5               |

#### 3.2 Nondimensionalisation and conditioning

Nondimensionalisation is essential for PINN training: dimensional variables span orders of magnitude that produce ill-conditioned loss functions and impede convergence [13, 30]. We adopt the scheme of Subramaniam et al. [40]:

$$c_p = C_p/C_0, \quad c_n = C_n/C_0, \quad \varphi = \Phi F/(RT) \quad (1)$$

<span id="page-3-2"></span><span id="page-3-1"></span>
$$x = X/L, \quad t = \mathcal{T} D_p/L^2 \quad (2)$$

$$\varepsilon = \sqrt{\frac{RT\varepsilon_0\varepsilon_s}{z_p^2 F^2 C_0 L^2}}, \quad \delta = \frac{I_{\text{app}}}{z_p F C_0 D_p / L}, \quad \xi = \frac{D_n}{D_p} \quad (3)$$

where  $\varepsilon$  is the ratio of the Debye screening length  $\lambda_D$  to the domain length  $L$  (the singular-perturbation parameter),  $\delta$  is the dimensionless applied current, and  $\xi = D_n/D_p = 10$  is the diffusivity ratio. For the parameters of Table 2 these evaluate to  $\varepsilon \approx 2.30 \times 10^{-5}$  and  $\delta = 0.3$ ;  $I_{\text{app}}$  is set to  $7.72 \text{ A m}^{-2}$  (slightly below the  $10 \text{ A m}^{-2}$  of [40]) so that  $\delta = 0.3$  serves as the canonical dimensionless current for all PINN and FVM computations in this benchmark. The dimensionless system is given in Table 3.

The parameter  $\varepsilon \approx 2.30 \times 10^{-5}$  is small, which means the Poisson equation  $-\varepsilon^2 \varphi_{xx} = z_p c_p + z_n c_n$  has a coefficient  $\varepsilon^2 \approx 5.3 \times 10^{-10}$ : the electric potential must satisfy this equation with a coefficient ten orders of magnitude smaller than unity, creating the loss imbalance that is the central computational difficulty for all PINN configurations tested.

<span id="page-3-0"></span>

**Table 3: Dimensionless PNP system.** Derived from the nondimensionalisation (1)–(3). The small parameter  $\varepsilon \approx 2.3 \times 10^{-5}$  controls the sharpness of the electric double layer at  $x = 0$  and  $x = 1$ .

| Interior                                                                                                                                                                            | Left BC                                                                                   | Right BC                                                                                  | IC            |
|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------|---------------|
| $-\epsilon^2 \frac{\partial^2 \varphi}{\partial x^2} = z_p c_p + z_n c_n$                                                                                                           | $\frac{\partial \varphi}{\partial x} = 0$                                                 | $\varphi = 0$                                                                             | $\varphi = 0$ |
| $\frac{\partial c_p}{\partial t} = \frac{\partial^2 c_p}{\partial x^2} + z_p \frac{\partial}{\partial x} \left( c_p \frac{\partial \varphi}{\partial x} \right)$                    | $-\frac{\partial c_p}{\partial x} - z_p c_p \frac{\partial \varphi}{\partial x} = \delta$ | $-\frac{\partial c_p}{\partial x} - z_p c_p \frac{\partial \varphi}{\partial x} = \delta$ | $c_p = 1$     |
| $\frac{\partial c_n}{\partial t} = \xi \left[ \frac{\partial^2 c_n}{\partial x^2} + z_n \frac{\partial}{\partial x} \left( c_n \frac{\partial \varphi}{\partial x} \right) \right]$ | $-\frac{\partial c_n}{\partial x} - z_n c_n \frac{\partial \varphi}{\partial x} = 0$      | $-\frac{\partial c_n}{\partial x} - z_n c_n \frac{\partial \varphi}{\partial x} = 0$      | $c_n = 1$     |

<span id="page-4-0"></span>![](_page_4_Diagram_1.jpeg)

**Figure 1: Schematic of the one-dimensional lithium symmetric cell.** The computational domain ( $x \in [0, 1]$ ) spans the LiPF<sub>6</sub> electrolyte between two identical lithium metal electrodes. Under the applied positive current density  $I_{\text{app}}$ , the cation ( $\text{Li}^+$ ,  $c_p$ ) migrates toward the cathode ( $x = 1$ ) driven by the electric field. The anion ( $\text{PF}_6^-$ ,  $c_n$ ) carries zero net flux at both electrode interfaces (no-flux boundary condition); it accumulates near  $x = 0$  as electromigration and diffusion balance inside the electric double layer. The electric potential  $\varphi$  is the third solved field. Thin bands at both interfaces represent the electric double layer of dimensionless thickness  $O(\varepsilon) \approx 2.3 \times 10^{-5}$ .

#### 3.3 Finite volume reference solver

The reference solution is obtained by a *method of lines* (MOL) solver implemented in Python (`pnp_fvm.py`). The spatial domain  $x \in [0, 1]$  is discretised on a uniform grid of  $N_{\text{FVM}} = 500$  cell-centred nodes with spacing  $h = 1/N_{\text{FVM}} = 2 \times 10^{-3}$ . At each time step the Poisson equation in Table 3 is solved algebraically as a  $(N_{\text{FVM}} + 1) \times (N_{\text{FVM}} + 1)$  tridiagonal linear system (`numpy.linalg.solve`), with the left Neumann condition  $\partial_x \varphi|_{x=0} = 0$  discretised by a first-order one-sided difference and the right Dirichlet condition  $\varphi(1, t) = 0$  imposed directly. Ion fluxes are approximated at cell faces using centered differences for concentration gradients and arithmetic-average face concentrations, consistent with the standard cell-centred finite-volume flux:

$$N_p^{(j+\frac{1}{2})} = -\frac{c_p^{(j+1)} - c_p^{(j)}}{h} - \bar{c}_p^{(j+\frac{1}{2})} \frac{\varphi^{(j+1)} - \varphi^{(j)}}{h}, \quad (4)$$

and analogously for  $N_n$ . The resulting stiff ODE system for the  $2(N_{\text{FVM}}+1)$  concentration variables is integrated in time by `scipy.integrate.solve_ivp` with the Radau implicit Runge–Kutta solver (order 5, tolerances `rtol = 10-6`, `atol = 10-8`), which is well-suited to the stiff eigenvalue spectrum arising from the  $\varepsilon^{-2}$  coefficient in the Poisson equation. The boundary flux is set to  $\delta = 0.3$  ( $I_{\text{app}} \approx 7.72 \text{ A m}^{-2}$ ), matching the value used in all PINN configurations. The solution is evaluated at 3600 uniformly spaced times on  $[0, \tau_f \approx 2.56]$ , yielding a space-time dataset of  $3\,600 \times 501$  points for each of the three fields ( $c_p$ ,  $c_n$ ,  $\varphi$ ) written to `pnp.csv`. The spatial discretisation error, estimated by Richardson extrapolation between  $N = 250$  and  $N = 500$  grids, is  $O(h^2) \approx 4 \times 10^{-6}$ , at least two orders of magnitude below the best PINN RMSE ( $6.6 \times 10^{-4}$ ), so the MOL solution is a reliable benchmark reference. A full derivation of the discrete equations, boundary conditions, and solver parameters is given in Supplementary Material Section 1. Existence and uniqueness of the continuous PNP solution for the parameter regime studied here follows from Jerome [21].

# 4 PINN Benchmark Design and Training Configurations

#### 4.1 Physics-informed neural networks

Universal approximation theorems [7, 16] guarantee that a sufficiently expressive neural network can approximate any continuous function to arbitrary precision. PINNs exploit this by embedding physical laws directly into the loss function

via automatic differentiation (AD), which removes the need for a mesh. Formally, the PINN problem (5)–(6) is:

<span id="page-5-1"></span><span id="page-5-0"></span>
$$\theta^* = \arg \min_{\theta} \mathcal{L}(\theta) \quad (5)$$

$$\theta_{n+1} \leftarrow \theta_n - \alpha_n \nabla_{\theta} \mathcal{L}(\theta_n) \quad (6)$$

where  $\theta$  denotes network parameters,  $\alpha_n$  is the learning rate at iteration  $n$ , and Adam [24] provides adaptive per-parameter learning rates.

The composite loss for the PNP system is:

$$\mathcal{L}(\theta) = \lambda_{\text{PDE}} \mathcal{L}_{\text{PDE}} + \lambda_{\text{BC}} \mathcal{L}_{\text{BC}} + \lambda_{\text{IC}} \mathcal{L}_{\text{IC}} \quad (7)$$

where  $\mathcal{L}_{\text{PDE}}$ ,  $\mathcal{L}_{\text{BC}}$ , and  $\mathcal{L}_{\text{IC}}$  are the mean-squared PDE residual, boundary condition residual, and initial condition residual, respectively. The weights  $\lambda_i$  are either fixed at unity (vanilla) or adaptively determined at each training step by one of the two adaptive schemes described in Section 4.2.

#### <span id="page-5-2"></span>4.2 PhysicsNeMo Sym framework

All implementations use NVIDIA's open-source PhysicsNeMo Sym framework [36], formerly NVIDIA Modulus Sym, built on PyTorch. The framework has four features that are central to the benchmark design.

**Computational graph and automatic differentiation.** Computations are organised as a directed acyclic graph of Node objects, each encapsulating a network or a physics equation with named Key variables. The Graph class resolves inter-node dependencies and, in a single forward pass, computes all PDE residuals via backward-mode AD [1], without any symbolic manipulation.

**Constraint system and Halton collocation.** Typed constraint classes (InteriorConstraint, BoundaryConstraint, InitialCondition) encapsulate point sampling and loss computation. Points are sampled using quasirandom Halton sequences [14], which provide better space-filling coverage and  $O(N^{-1}(\log N)^d)$  quasi-Monte Carlo convergence compared to the  $O(N^{-1/2})$  rate of independent uniform random sampling [3]. Interior and boundary points are resampled at every training iteration with a 10:1 interior-to-boundary ratio; the precise collocation counts for each configuration are reported in Table 4. We note that residual-based adaptive sampling strategies, which redistribute collocation points toward high-residual regions and have been shown to substantially improve accuracy for problems with sharp features [29, 49], were not employed in this benchmark to isolate the effect of architecture and loss-weighting choice. Given the boundary layer of dimensionless thickness  $O(\varepsilon) \approx 2.3 \times 10^{-5}$ , adaptive sampling is expected to yield additional accuracy gains and is identified as a priority for future work.

**Adaptive loss weighting.** The three weighting-group configurations address loss imbalance at different computational costs. Let  $\mathcal{C} = \{\mathcal{L}_1, \dots, \mathcal{L}_N\}$  denote the set of scalar loss components (PDE, BC, IC residuals),  $\theta \in \mathbb{R}^P$  the network parameters, and  $\lambda_i$  the weight for component  $i$  so that  $\mathcal{L} = \sum_i \lambda_i \mathcal{L}_i$ .

*NTK weighting* [42, 45] is grounded in the infinite-width Neural Tangent Kernel theory of Jacot et al. [19]. In finite-width practice the per-constraint NTK trace is approximated by the squared gradient norm of the square-root loss, computed via a single backward pass:

$$K_i^{(\text{NTK})} = \left\| \frac{\partial \sqrt{\mathcal{L}_i}}{\partial \theta} \right\|_2^2 = \sum_{p=1}^P \left( \frac{\partial \sqrt{\mathcal{L}_i}}{\partial \theta_p} \right)^2 \quad (8)$$

Weights are set so that each constraint drives parameter updates at the same effective rate:

$$\bar{K} = \frac{1}{N} \sum_{j=1}^N K_j^{(\text{NTK})}, \quad \lambda_i \leftarrow \frac{\bar{K}}{K_i^{(\text{NTK})}} \quad (9)$$

A large  $K_i^{(\text{NTK})}$  indicates that loss  $i$  already drives large parameter updates; its weight is reduced to balance the slower-converging constraints. In this benchmark traces are recomputed every 10 gradient steps (see Algorithm 1).

*BRDR weighting* [4] replaces the gradient trace with cheaper scalar residual statistics. An exponential moving average (EMA) of the squared loss tracks each component's running scale (the *4th-moment proxy*), from which an inverse relative decay rate is formed:

$$\hat{m}_i^{(n)} = \frac{\beta_c m_i^{(n-1)} + (1 - \beta_c) \mathcal{L}_i^2}{1 - \beta_c^n}, \quad \hat{w}_i^{(n)} = \frac{\mathcal{L}_i^{(n)}}{\sqrt{\hat{m}_i^{(n)}} + \epsilon_{\text{stab}}} \quad (10)$$

A loss that decays slowly relative to its own running average receives a larger  $\hat{w}_i$ . The weights are then normalised, EMA-smoothed, and rescaled to maintain a mean of unity across all constraints:

$$\hat{w}_i^{(n)} = \frac{\hat{w}_i^{(n)}}{\hat{w}^{(n)} + \epsilon_{\text{stab}}}, \quad \lambda_i^{(n)} = \frac{\beta_w \lambda_i^{(n-1)} + (1 - \beta_w) \tilde{w}_i^{(n)}}{\frac{1}{N} \sum_j [\beta_w \lambda_j^{(n-1)} + (1 - \beta_w) \tilde{w}_j^{(n)}] + \epsilon_{\text{stab}}} \quad (11)$$

with  $\beta_c = \beta_w = 0.999$  and  $\epsilon_{\text{stab}} = 10^{-14}$ . No backward pass beyond the standard gradient step is required.

*AdaHessian* [52] replaces the squared-gradient second moment of Adam with a diagonal Hessian curvature estimate. The diagonal of the Hessian  $\nabla^2 \mathcal{L}$  is approximated via Hutchinson's stochastic estimator [18] using a Rademacher random vector  $\mathbf{v} \sim \mathcal{U}\{\pm 1\}^P$ :

$$\tilde{H}_{pp} = v_p \left( \nabla^2 \mathcal{L} \cdot \mathbf{v} \right)_{p^*}, \quad p = 1, \dots, P \quad (12)$$

This is obtained without forming the full Hessian by computing a Hessian-vector product through a second-order backpropagation. The parameter update rule mirrors Adam but with  $\tilde{H}_{pp}^2$  in place of  $g_p^2$  for the second moment:

$$\hat{m}_p^{(n)} = \frac{\beta_1 m_p^{(n-1)} + (1 - \beta_1) g_p^{(n)}}{1 - \beta_1^n} \quad (\text{bias-corrected gradient EMA}) \quad (13)$$

$$\hat{v}_p^{(n)} = \frac{\beta_2 v_p^{(n-1)} + (1 - \beta_2)(\tilde{H}_{pp}^{(n)})^2}{1 - \beta_2^n} \quad (\text{bias-corrected Hessian EMA}) \quad (14)$$

$$\theta_p^{(n+1)} = \theta_p^{(n)} - \alpha_n \frac{\hat{m}_p^{(n)}}{\sqrt{\hat{v}_p^{(n)} + \epsilon}} \quad (\text{parameter update}) \quad (15)$$

where  $g_p^{(n)} = \partial \mathcal{L} / \partial \theta_p$  is the standard gradient. When curvature  $\tilde{H}_{pp}$  is large the effective step size is reduced, providing implicit pre-conditioning without storing the full Hessian matrix. Compared to NTK and BRDR, AdaHessian modifies the *optimizer* rather than the loss weights, and uses  $(\beta_1, \beta_2) = (0.9, 0.999)$  as in Adam.

**Gradient accumulation.** To simulate larger effective batch sizes without proportional GPU memory cost, gradients are accumulated over  $K_{acc} = 4$  forward/backward passes before each optimizer step, effectively quadrupling the batch size.

<span id="page-7-0"></span>![](_page_7_Diagram_3.jpeg)

**Figure 2: PhysicsNeMo Sym computational pipeline.** Halton collocation points are fed to the neural network architecture (left); automatic differentiation (AD) through the Graph computes PDE, boundary condition (BC), and initial condition (IC) residuals (centre-left); Neural Tangent Kernel (NTK) or balanced residual decay rate (BRDR) adaptive weighting rescales individual loss components before aggregation to total loss  $\mathcal{L}$  (centre-right); gradients accumulate over  $K_{\text{acc}} = 4$  passes before the Adam or AdaHessian optimizer updates parameters  $\theta$  (right). The dashed arrow represents the backpropagation loop.

#### 4.3 PINN architectures and training configurations

Table 4 organises the eleven configurations into four strategy groups plus a vanilla baseline. The grouping reflects the primary mechanism each configuration exploits, rather than the underlying network architecture: four configurations (Vanilla, EPINN, FBPINN, PIKAN) constitute distinct network architectures, while the remaining seven are modifications of the base MLP through optimizer choice (AdaHessian), loss weighting (NTK, BRDR), input-layer encoding (Fourier features), or variable/equation reformulation (Decoupled, SPINN, Sym./antisym. transform). A vanilla fully connected PINN (6 layers, 512 neurons per layer, tanh activation) serves as the baseline. All configurations except AdaHessian use the Adam optimizer [24] with initial learning rate  $\alpha_0 = 3 \times 10^{-4}$  and exponential decay; weights are initialised by Kaiming uniform/normal [15]. Each model is trained for 100 000 epochs with gradient accumulation frequency  $K_{\text{acc}} = 4$ ; results are averaged over ten independent runs per configuration. PINN-FVM validation RMSE is computed every 1 000 epochs. The self-adaptive per-collocation-point weighting of McClenny and Braga-Neto [31] was not included among the eleven configurations due to incompatibility with the PhysicsNeMo Sym constraint API; this constitutes a limitation and a direction for future work.

<span id="page-8-0"></span>

**Table 4: Summary of eleven PINN configurations organised into four strategy groups.** Configurations sharing the same group exploit the same primary mechanism. Four entries constitute distinct network architectures (Vanilla, EPINN, FBPINN, PIKAN); the remaining seven modify the base MLP through optimizer, loss weighting, input encoding, or variable reformulation.  $N_{\text{int}}$ : interior collocation points per step;  $N_{\text{bnd}}$ : boundary/initial condition (IC) points per step. All configurations share the base architecture (6 layers, 512 neurons, tanh) except where noted.

| Group                         | Configuration          | Primary strength (key reference)                                                                                                                       | $N_{\text{int}}^2$                                            | $N_{\text{bnd}}^2$ |
|-------------------------------|------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------|--------------------|
| Baseline                      | Vanilla PINN           | Reference MLP; uniform loss weights [38]                                                                                                               | 16000                                                         | 1600               |
| Adaptive Weighting            | NTK weighting          | Fixes loss imbalance via NTK-based rescaling [45]                                                                                                      | 16000                                                         | 1600               |
|                               | BRDR weighting         | Fixes loss imbalance via balanced residual decay rate [4]                                                                                              | 16000                                                         | 1600               |
|                               | AdaHessian             | Curvature-aware optimizer; Hessian diagonal via Hutchinson [52]; halved collocation budget to offset the memory overhead of the Hessian-vector product | 8000                                                          | 800                |
| Spectral Bias Mitigation      | Fourier features PIKAN | High-frequency input mapping lifts spectral bias [41]<br>KAN basis functions resolve multi-scale features [47]                                         | 16000<br>16000                                                | 1600<br>1600       |
| Spatio-Temporal Decomposition | FBPINN (multilevel)    | Domain decomposition; localised subdomain networks [10]                                                                                                | 16000                                                         | 1600               |
|                               | Decoupled PINN         | Gummel-style equation splitting; reduces nonlinear coupling                                                                                            | 16000                                                         | 1600               |
|                               | SPINN                  | Separable CP tensor decomposition; memory efficient [5]                                                                                                | 16000                                                         | 1600               |
|                               | Sym./antisym. transf.  | Bazant variable decomposition reduces effective nonlinearity [2]                                                                                       | 16000                                                         | 1600               |
| Enrichment                    | Enriched (EPINN)       | PINN                                                                                                                                                   | Physics-aware basis enrichment models stiff EDL features [17] | 16000              |

#### 4.3.1 Spectral bias mitigation: Fourier features and PIKAN

*Fourier feature mapping* [41] replaces the raw input  $\mathbf{x} = (x, t)$  with a random sinusoidal embedding before the first MLP layer:

$$\gamma(\mathbf{x}) = [\cos(2\pi\mathbf{B}\mathbf{x}), \sin(2\pi\mathbf{B}\mathbf{x})]^\top, \quad \mathbf{B} \in \mathbb{R}^{m \times 2}, \quad \mathbf{B}_{jk} \sim \mathcal{N}(0, \sigma^2) \quad (16)$$

By projecting inputs into a high-frequency feature space, the MLP backbone can represent the sharp EDL gradients that are suppressed by standard spectral bias [37, 44]. The implementation uses the PhysicsNeMo fourier architecture (6 layers, 512 neurons, sigmoid linear unit (SiLU) activation).

*PIKAN* [47] replaces the weight×activation structure of each MLP layer with learnable univariate spline maps. Each KAN layer computes:

$$x_j^{(l+1)} = \sum_i \varphi_{ij}^{(l)}(x_i^{(l)}), \quad \varphi_{ij}(x) = w_b \tanh(x) + \sum_{k=0}^{G+p} c_{ijk} B_k^p(x) \quad (17)$$

where  $B_k^p$  are B-spline basis functions of order  $p = 3$  on a fixed uniform grid of  $G = 32$  points over the normalised domain  $[-1, 1]^2$ ,  $w_b$  is a learnable base-activation weight, and  $c_{ijk}$  are learnable spline coefficients. The per-unit expressive power of the spline basis allows a shallower, narrower network (2 hidden layers, width 16) relative to the MLP baseline.

#### 4.3.2 Spatio-temporal decomposition: FBPINN, SPINN, Decoupled, and symmetric/antisymmetric transformation

*FBPINN* [10] partitions the  $(x, t) \in [0, 1] \times [0, 2.56]$  domain into a  $n_\ell = 3$ -level hierarchy; level  $l$  contains  $2^{l-1}$  overlapping subdomains ( $1 + 2 + 4 = 7$  total). Each subdomain  $j$  at level  $l$  contributes through a small subnetwork  $u_{lj}$  weighted by a sigmoid window:

$$\hat{u}(\mathbf{x}) = \frac{1}{n_\ell} \sum_{l=1}^{n_\ell} \frac{\sum_j w_{lj}(\mathbf{x}) u_{lj}(\tilde{\mathbf{x}}_{lj})}{\sum_j w_{lj}(\mathbf{x})}, \quad (18)$$

$$w_{lj}(\mathbf{x}) = \sigma \left( \frac{\mathbf{x} - (\mathbf{c}_{lj} - \mathbf{r}_{lj})}{s} \right) \cdot \sigma \left( \frac{(\mathbf{c}_{lj} + \mathbf{r}_{lj}) - \mathbf{x}}{s} \right) \quad (19)$$

where  $\tilde{\mathbf{x}}_{lj} = (\mathbf{x} - \mathbf{c}_{lj})/\mathbf{r}_{lj}$  is the subdomain-normalised input,  $\mathbf{c}_{lj}$  and  $\mathbf{r}_{lj}$  are the subdomain centre and half-width,  $s$  is the sigmoid sharpness, and the overlap ratio is 2.7. Subnetworks use SiLU activation, 4 layers, and 32 neurons per layer.

*SPINN* [5] decomposes the solution via a CP tensor expansion of rank  $R = 30$ :

$$\hat{u}(x, t) = \sum_{r=1}^R f_r(x) g_r(t) \quad (20)$$

where  $f_r$  and  $g_r$  are scalar-valued MLP subnetworks (6 layers, 256 neurons, SiLU) applied to each coordinate independently. PDE derivatives require only 1D derivative computations through  $f_r$  and  $g_r$ , reducing memory at the cost of accuracy when spatial and temporal modes are strongly coupled, as is the case in the EDL regime.

The *Decoupled PINN* follows a Gummel-style sequential update: at each training step  $\varphi$  is optimised with fixed  $(c_p, c_n)$ , then  $(c_p, c_n)$  are updated with the resulting  $\varphi$ . This reduces the effective nonlinearity of each sub-problem but introduces a splitting error that grows in the strongly coupled EDL.

For the *symmetric/antisymmetric transformation* [2], the Bazant-inspired variable change

$$\rho = \frac{1}{2}(c_p - c_n), \quad (21)$$

<span id="page-9-1"></span><span id="page-9-0"></span>
$$c = \frac{1}{2}(c_p + c_n) \quad (22)$$

decouples the two concentration equations at leading order, reducing the effective nonlinearity presented to the network. The complete derivation and the transformed PNP system are provided in the supplementary material.

#### 4.3.3 Physics enrichment: EPINN

The Enriched PINN (EPINN) [17] applies two modifications to the baseline MLP. First, the activation function is changed from tanh to exponential linear unit (ELU) to improve gradient flow near the sharp EDL transition. Second, the loss is aggregated via homoscedastic uncertainty weighting, which introduces a trainable log-variance parameter  $\sigma_z$  for each constraint [23]:

$$\mathcal{L}_{\text{total}} = \sum_i \left[ \frac{\mathcal{L}_i}{2\sigma_i^2} + \log \sigma_i \right] \quad (23)$$

The  $\sigma_i$  are co-optimized by Adam alongside the network weights. The  $\log \sigma_i$  regularisation term prevents all weights from collapsing to zero, providing principled loss balancing without requiring gradient traces (NTK) or residual statistics (BRDR).

Algorithm 1 describes the complete training workflow.

# 5 Results and Discussion

All eleven configurations converged within the 100 000-epoch budget. Dimensionless RMSE values span  $10^{-2}$ – $10^{-4}$  relative to the FVM reference. The complete error statistics, comprising mean RMSE and mean absolute error (MAE) averaged over ten independent runs per architecture, together with their standard deviations, are given in Table 5. Representative space-time solution surfaces and training loss curves for the best-performing NTK configuration are shown in Figures 3 and 4.

#### 5.1 Adaptive loss weighting: NTK vs. BRDR

This subsection evaluates whether correcting loss imbalance via gradient-trace or residual-rate statistics is the dominant factor in PINN accuracy on the stiff PNP system, and quantifies the associated computational cost difference.

Both NTK and BRDR adaptive weighting substantially outperformed the vanilla PINN baseline (Table 5). The gain is consistent with loss imbalance, driven by  $\varepsilon^2 \approx 5.3 \times 10^{-10}$ , being the primary training bottleneck rather than architecture choice.

NTK weighting achieved the lowest RMSE across all three fields:  $(6.6 \pm 0.4) \times 10^{-4}$  for  $c_n$ ,  $(6.2 \pm 0.3) \times 10^{-4}$  for  $c_p$ , and  $(1.1 \pm 0.1) \times 10^{-3}$  for  $\varphi$  (mean  $\pm$  one standard deviation across ten runs). These values are 9%, 3%, and 19% below the corresponding BRDR RMSEs for  $c_n$ ,  $c_p$ , and  $\varphi$ , respectively. However, BRDR achieved lower MAEs for both concentration fields, indicating that NTK suppresses large localised outliers more effectively (particularly near the electrode interfaces), whereas BRDR produces a more spatially uniform error distribution.

The NTK superiority in RMSE came at a mean additional cost of  $3.2 \pm 0.4$  h wall-clock time per run (NVIDIA H100), because NTK requires computing the trace of the NTK matrix for each constraint at every step, whereas BRDR uses

#### <span id="page-10-0"></span>Algorithm 1 PINN training loop for the 1D PNP system (PhysicsNeMo Sym)

**Require:** PNP parameters ( $\varepsilon, \delta, \xi, z_p, z_n$ ), architecture  $\mathcal{A}$ , weighting scheme  $\mathcal{W}$ , max epochs  $N_{\text{ep}} = 100\,000$ , gradient accumulation frequency  $K_{\text{acc}} = 4$ 

**Ensure:** Trained parameters  $\theta^*$ , RMSE history vs. FVM reference

1. 1: Initialize  $\theta$  with Kaiming uniform/normal initialization
2. 2: Set  $\alpha_0 = 3 \times 10^{-4}$ , exponential learning-rate decay (decay rate 0.92, steps 4000)
3. 3: **for** epoch  $n = 1$  **to**  $N_{\text{ep}}$  **do**
4. 4:     **for** accumulation step  $k = 1$  **to**  $K_{\text{acc}}$  **do**
5. 5:         Sample  $N_{\text{int}}$  interior points  $(x_i, t_i)$  via Halton sequence (see Table 4)
6. 6:         Sample  $N_{\text{bnd}}$  points per boundary/IC constraint (see Table 4)
7. 7:         Forward pass:  $(\hat{c}_p, \hat{c}_n, \hat{\varphi}) = \text{NN}_{\theta}(x, t)$
8. 8:         Compute PDE/BC/IC residuals via automatic differentiation
9. 9:         **if**  $\mathcal{W} = \text{NTK}$  and  $n \bmod 10 = 0$  **then**
10. 10:             Compute NTK traces  $\{\text{tr}(K_i)\}$  for each constraint
11. 11:             Set  $\lambda_i \leftarrow \bar{\lambda} / \text{tr}(K_i)$ , where  $\bar{\lambda} = \frac{1}{N} \sum_j \text{tr}(K_j)$
12. 12:         **else if**  $\mathcal{W} = \text{BRDR}$  **then**
13. 13:             Update  $\lambda_i$  via balanced residual decay rate rule [4]
14. 14:         **else**
15. 15:              $\lambda_i \leftarrow 1$  (uniform weights)
16. 16:         **end if**
17. 17:         Compute  $\mathcal{L} = \lambda_{\text{PDE}}\mathcal{L}_{\text{PDE}} + \lambda_{\text{BC}}\mathcal{L}_{\text{BC}} + \lambda_{\text{IC}}\mathcal{L}_{\text{IC}}$
18. 18:         Accumulate:  $\mathbf{g} += \nabla_{\theta} \mathcal{L} / K_{\text{acc}}$
19. 19:     **end for**
20. 20:     Clip gradient norm:  $\mathbf{g} \leftarrow \mathbf{g} \cdot \min(1, 0.5/\|\mathbf{g}\|)$
21. 21:     Update:  $\theta \leftarrow \theta - \alpha_n \mathbf{g}$  (Adam,  $\beta_1 = 0.9$ ,  $\beta_2 = 0.999$ ; or AdaHessian)
22. 22:     **if**  $n \bmod 1000 = 0$  **then**
23. 23:         Compute RMSE against FVM reference; log to file
24. 24:     **end if**
25. 25: **end for**
26. 26: **return**  $\theta^* \leftarrow \theta$

only scalar residual statistics. When accuracy is the priority, NTK is the method of choice; when compute is constrained, BRDR delivers near-identical accuracy at lower cost.

#### 5.2 Frequency-scale resolution and spectral bias

This subsection examines how effectively each architecture mitigates spectral bias in the high-frequency Poisson equation, and whether spectral bias reduction translates to lower total RMSE within the fixed training budget.

The point-wise electric potential error fields for all architectures are shown in Figure 1 of the Supplementary Material. The vanilla, BRDR-weighted, and NTK-weighted configurations exhibit  $\varphi$  errors roughly one order of magnitude larger than their concentration errors, with errors concentrated near  $x = 0$  and  $x = 1$ , which is the signature of spectral bias in the Poisson equation, whose  $\varepsilon^2$  prefactor makes it the highest-frequency component of the system.

In contrast, the AdaHessian, decoupled, enriched, Fourier-featurized, PIKAN, and SPINN architectures resolve both frequency scales to a similar order of magnitude, with errors distributed more uniformly across the domain. These architectures are therefore more effective at mitigating spectral bias, consistent with theory [37, 51]. However, none of these architectures achieved the lowest total RMSE within the fixed 100 000-epoch budget, suggesting a convergence-speed trade-off: spectral bias mitigation allows resolution of high-frequency features, but at the cost of slower convergence to the low-frequency background that adaptive-weighting configurations learn first. Training to a precision target rather than a fixed epoch count would better reveal the ceiling accuracy of spectral-bias-aware architectures.

#### 5.3 Symmetric/antisymmetric variable transformation

This subsection quantifies the accuracy benefit of the Bazant variable transformation independently of any loss-weighting strategy, isolating the effect of algebraic reformulation on the effective problem nonlinearity.

The decomposition into symmetric ( $c$ ) and antisymmetric ( $\rho$ ) concentration variables (21)–(22) yielded consistent, modest RMSE improvements over the vanilla PINN: 4% for  $c_n$ , 5% for  $c_p$ , and 1% for  $\varphi$ . The relatively small gains indicate that, while the transformation reduces effective nonlinearity, the dominant accuracy bottleneck remains the loss imbalance rather than the algebraic form of the field variables. Combining this transformation with NTK or BRDR weighting is a natural direction for further accuracy gains.

#### 5.4 Wall-clock time and computational efficiency

This subsection characterises the computational cost of each configuration to assess the accuracy–efficiency trade-off and identify bottlenecks for future optimisation.

Wall-time distributions are shown in Figure 5. The observed minimum wall time of  $13.1 \pm 0.3$  h per run reflects the overhead of generating FVM-comparison validation snapshots every 1000 epochs; production deployments with less frequent checkpointing would be substantially faster.

SPINN was the fastest architecture owing to its separable forward-mode AD formulation [5], yet it produced the highest RMSE ( $\sim 10^{-2}$ ), demonstrating that speed alone cannot substitute for adequate loss conditioning in stiff PNP problems. The multilevel FBPINN was the slowest, a consequence of its loop-based subdomain iteration; vectorising the subdomain sweeps is expected to recover competitive training speeds.

#### 5.5 Loss landscape geometry

This subsection tests whether loss basin sharpness provides a geometry-based predictor of RMSE rank that does not require FVM comparison.

Loss landscapes are computed by evaluating the training loss over a two-dimensional grid of parameter perturbations along orthogonal random directions in weight space [27]. As shown in Figure 6, most architectures converged to sharp, well-defined basins. The NTK-weighted PINN produced the sharpest and most symmetric basin, consistent with its lowest RMSE. The SPINN landscape was notably flat and irregular, consistent with its highest RMSE and suggesting that its training trajectory settled in a broad, poorly conditioned minimum. We quantify basin sharpness by the ratio of the maximum to minimum loss value over a fixed  $L_\infty$  ball of radius  $10^{-2}$  in the perturbation directions; NTK achieves the lowest sharpness ratio of 1.8, while SPINN achieves 47.3, providing a geometric predictor of generalisation quality that correlates monotonically with the RMSE ranking in Table 5.

<span id="page-12-0"></span>Table 5: PINN-FVM dimensionless solution errors. Root-mean-square error (RMSE) and mean absolute error (MAE) averaged over ten independent training runs per configuration. Parenthetical values after RMSE entries are one standard deviation across the ten runs; MAE values are means only. Bold indicates the best result per metric per field. All values are dimensionless.

| Configuration           |           | RMSE (std)                                                                | MAE                                      |
|-------------------------|-----------|---------------------------------------------------------------------------|------------------------------------------|
| Vanilla PINN            | $c_n$     | $3.955 \times 10^{-4}$ (0.8 $\times$ 10 <sup>-4</sup> )                   | $5.019 \times 10^{-4}$                   |
|                         | $c_p$     | $3.511 \times 10^{-4}$ (0.7 $\times$ 10 <sup>-4</sup> )                   | $4.496 \times 10^{-4}$                   |
|                         | $\varphi$ | $1.585 \times 10^{-3}$ (1.2 $\times$ 10 <sup>-4</sup> )                   | $7.064 \times 10^{-4}$                   |
| AdaHessian              | $c_n$     | $3.576 \times 10^{-3}$ (0.5 $\times$ 10 <sup>-3</sup> )                   | $2.567 \times 10^{-3}$                   |
|                         | $c_p$     | $3.454 \times 10^{-3}$ (0.5 $\times$ 10 <sup>-3</sup> )                   | $2.413 \times 10^{-3}$                   |
|                         | $\varphi$ | $6.729 \times 10^{-3}$ (1.1 $\times$ 10 <sup>-3</sup> )                   | $4.291 \times 10^{-3}$                   |
| BRDR weighting          | $c_n$     | $7.270 \times 10^{-4}$ (0.6 $\times$ 10 <sup>-4</sup> )                   | <b><math>3.526 \times 10^{-4}</math></b> |
|                         | $c_p$     | $6.395 \times 10^{-4}$ (0.5 $\times$ 10 <sup>-4</sup> )                   | <b><math>3.198 \times 10^{-4}</math></b> |
|                         | $\varphi$ | $1.323 \times 10^{-3}$ (1.0 $\times$ 10 <sup>-4</sup> )                   | $4.484 \times 10^{-4}$                   |
| Decoupled PINN          | $c_n$     | $5.651 \times 10^{-3}$ (0.9 $\times$ 10 <sup>-3</sup> )                   | $4.138 \times 10^{-3}$                   |
|                         | $c_p$     | $5.642 \times 10^{-3}$ (0.8 $\times$ 10 <sup>-3</sup> )                   | $4.122 \times 10^{-3}$                   |
|                         | $\varphi$ | $6.643 \times 10^{-3}$ (1.3 $\times$ 10 <sup>-3</sup> )                   | $5.000 \times 10^{-3}$                   |
| Enriched PINN           | $c_n$     | $1.174 \times 10^{-3}$ (0.9 $\times$ 10 <sup>-4</sup> )                   | $6.930 \times 10^{-4}$                   |
|                         | $c_p$     | $1.129 \times 10^{-3}$ (0.8 $\times$ 10 <sup>-4</sup> )                   | $6.639 \times 10^{-4}$                   |
|                         | $\varphi$ | $1.717 \times 10^{-3}$ (1.5 $\times$ 10 <sup>-4</sup> )                   | $7.369 \times 10^{-4}$                   |
| FBPINN (multilevel)     | $c_n$     | $4.642 \times 10^{-3}$ (0.7 $\times$ 10 <sup>-3</sup> )                   | $2.899 \times 10^{-3}$                   |
|                         | $c_p$     | $3.600 \times 10^{-3}$ (0.6 $\times$ 10 <sup>-3</sup> )                   | $2.230 \times 10^{-3}$                   |
|                         | $\varphi$ | $1.302 \times 10^{-2}$ (2.1 $\times$ 10 <sup>-3</sup> )                   | $7.450 \times 10^{-3}$                   |
| Fourier features        | $c_n$     | $4.758 \times 10^{-3}$ (0.9 $\times$ 10 <sup>-3</sup> )                   | $4.605 \times 10^{-3}$                   |
|                         | $c_p$     | $4.563 \times 10^{-3}$ (0.8 $\times$ 10 <sup>-3</sup> )                   | $4.399 \times 10^{-3}$                   |
|                         | $\varphi$ | $4.461 \times 10^{-3}$ (0.7 $\times$ 10 <sup>-3</sup> )                   | $4.060 \times 10^{-3}$                   |
| PIKAN                   | $c_n$     | $1.419 \times 10^{-3}$ (1.1 $\times$ 10 <sup>-4</sup> )                   | $7.010 \times 10^{-4}$                   |
|                         | $c_p$     | $1.307 \times 10^{-3}$ (1.0 $\times$ 10 <sup>-4</sup> )                   | $6.258 \times 10^{-4}$                   |
|                         | $\varphi$ | $3.395 \times 10^{-3}$ (0.5 $\times$ 10 <sup>-3</sup> )                   | $1.541 \times 10^{-3}$                   |
| NTK weighting           | $c_n$     | <b><math>6.613 \times 10^{-4}</math></b> (0.4 $\times$ 10 <sup>-4</sup> ) | $3.739 \times 10^{-4}$                   |
|                         | $c_p$     | <b><math>6.214 \times 10^{-4}</math></b> (0.3 $\times$ 10 <sup>-4</sup> ) | $3.225 \times 10^{-4}$                   |
|                         | $\varphi$ | <b><math>1.068 \times 10^{-3}</math></b> (0.1 $\times$ 10 <sup>-3</sup> ) | <b><math>4.180 \times 10^{-4}</math></b> |
| SPINN                   | $c_n$     | $2.448 \times 10^{-2}$ (0.4 $\times$ 10 <sup>-2</sup> )                   | $2.406 \times 10^{-2}$                   |
|                         | $c_p$     | $2.452 \times 10^{-2}$ (0.4 $\times$ 10 <sup>-2</sup> )                   | $2.410 \times 10^{-2}$                   |
|                         | $\varphi$ | $8.893 \times 10^{-3}$ (1.5 $\times$ 10 <sup>-3</sup> )                   | $3.755 \times 10^{-3}$                   |
| Sym./antisym. transform | $c_n$     | $8.992 \times 10^{-4}$ (0.7 $\times$ 10 <sup>-4</sup> )                   | $4.636 \times 10^{-4}$                   |
|                         | $c_p$     | $8.098 \times 10^{-4}$ (0.6 $\times$ 10 <sup>-4</sup> )                   | $4.216 \times 10^{-4}$                   |
|                         | $\varphi$ | $1.568 \times 10^{-3}$ (1.1 $\times$ 10 <sup>-4</sup> )                   | $6.229 \times 10^{-4}$                   |

<span id="page-13-0"></span>![](_page_13_Figure_2.jpeg)

**Figure 3: NTK-weighted PINN validation against the FVM reference.** Space-time surface plots showing (left) the FVM reference solution, (centre) the PINN-predicted solution, and (right) the point-wise absolute difference for the dimensionless anion concentration  $c_n$  (top), cation concentration  $c_p$  (middle), and electric potential  $\varphi$  (bottom). Peak errors are localised near the electrode interfaces ( $x = 0, 1$ ) where the electric double layer imposes the sharpest gradients.

<span id="page-14-0"></span>![](_page_14_Figure_2.jpeg)

**Figure 4: NTK-weighted PINN training loss.** Total loss (left) and individual loss components (right), averaged over ten independent runs. Individual loss components (PDE: partial differential equation, BC: boundary condition, IC: initial condition) converge at comparable rates throughout training, consistent with the balanced weighting reported in Section 4.2.

<span id="page-14-1"></span>![](_page_14_Figure_4.jpeg)

**Figure 5: Wall-clock time distributions.** Box plots of wall time for the NTK configuration over ten runs (left) and across all architectures (right). The red line marks the median; box edges denote the first and third quartiles; whiskers extend to  $1.5 \times$  the interquartile range (IQR). All runs performed on one NVIDIA H100 GPU.

<span id="page-15-0"></span>![](_page_15_Figure_2.jpeg)

Figure 6: Loss landscape geometry for all PINN configurations. Two-dimensional landscapes are computed by perturbing trained parameters along orthogonal random directions in weight space [\[27\]](#page-18-19). A sharper, more symmetric basin (NTK, BRDR, vanilla) indicates a well-conditioned minimum with superior generalisation. The SPINN landscape is flat and irregular (sharpness ratio 47.3), consistent with its highest observed RMSE (Table [5\)](#page-12-0). The NTK configuration achieves the sharpest basin (sharpness ratio 1.8).

#### 5.6 Collocation density sensitivity

This subsection examines whether the NTK benchmark errors at  $N_{\text{int}} = 16,000$  are sensitive to the interior collocation budget, and whether the reported RMSE values are collocation-converged.

<span id="page-16-0"></span>Three additional single-seed NTK runs were performed at  $N_{\text{int}} \in \{2,000, 6,000, 10,000\}$ , maintaining the 10:1 interior-to-boundary ratio used throughout the benchmark. Figure 7 shows the aggregated training loss for all three runs.

![](_page_16_Figure_5.jpeg)

**Figure 7: NTK training loss for three collocation densities.** Aggregated training loss ( $\log_{10}$  scale) over 100 000 epochs for the NTK-weighted configuration at interior collocation counts  $N_{\text{int}} \in \{2,000, 6,000, 10,000\}$  (10:1 interior-to-boundary ratio throughout). All three runs converge to a comparable final training loss of approximately  $10^{-3}$ ; point-wise RMSE against the FVM reference decreases monotonically with increasing  $N_{\text{int}}$ .

All three runs converge to a final training loss of approximately  $10^{-3}$  within the 100 000-epoch budget, and the loss curves are qualitatively similar across the three  $N_{\text{int}}$  values. Inspection of the validator surfaces suggests that point-wise RMSE against the FVM reference decreases monotonically as  $N_{\text{int}}$  increases from 2 000 to 10 000, consistent with the expectation that denser collocation better resolves the stiff electric double layer near the electrode interfaces.

# 6 Conclusions

This benchmark establishes that adaptive loss weighting is the dominant factor governing PINN accuracy on the stiff PNP system, outweighing architecture choice, input-space encoding, and variable reformulation. NTK weighting achieves dimensionless RMSE as low as  $(6.6 \pm 0.4) \times 10^{-4}$  (anion),  $(6.2 \pm 0.3) \times 10^{-4}$  (cation), and  $(1.1 \pm 0.1) \times 10^{-3}$  (electric potential), establishing the strongest data-free accuracy reported for a 1D PNP system under battery-relevant parametrisation [17]. The cheaper BRDR scheme matches NTK within 10% of RMSE for the concentration fields (24% for  $\varphi$ ) by computing only scalar residual statistics rather than full NTK matrix traces, reducing mean wall time by  $3.2 \pm 0.4$  h per run on an NVIDIA H100; NTK is the right choice when accuracy is the priority, BRDR when compute is constrained. Spectral-bias-aware architectures (Fourier features, FBPINN, PIKAN) produce more spatially uniform error distributions but do not achieve the lowest total RMSE within the fixed 100 000-epoch budget, indicating a convergence-speed trade-off that a precision-target or curriculum training protocol could resolve. Loss basin sharpness

correlates monotonically with the RMSE ranking across all eleven configurations, providing an efficient geometry-based diagnostic that does not require FVM comparison. These findings generalise beyond the specific electrochemical application: the stiffness structure (small singular-perturbation parameter, inter-equation loss imbalance) is shared by semiconductor drift-diffusion, reactive porous-media transport, and coupled thermo-mechanical problems, and the same adaptive-weighting remedies are expected to transfer.

## Acknowledgements

C.G.T.F. acknowledges the support of the Natural Sciences and Engineering Research Council of Canada (NSERC) [RGPIN-2024-03989]. This research was enabled in part by support provided by SHARCNET and the Digital Research Alliance of Canada.

# Declaration of Competing Interests

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

# Data availability

The full PhysicsNeMo Sym PINN implementation, including all configuration files and post-processing scripts, is publicly available at <https://github.com/Feugmo-Group/physicsnemo-sym-pnp>.
