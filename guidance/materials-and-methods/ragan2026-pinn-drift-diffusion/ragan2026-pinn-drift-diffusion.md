# PHYSICS INFORMED NEURAL NETWORKS FOR SOLVING THE DRIFT-DIFFUSION EQUATIONS

Luke Ragan

Department of Electrical & Computer Engineering, Boston University Boston, MA, USA

Matteo G.C. Alasio

Dipartimento di Elettronica e Telecomunicazioni, Politecnico di Torino, Torino, TO, Italy

Enrico Bellotti

Department of Electrical & Computer Engineering, Division of Materials Science & Engineering, Boston University, Boston, MA, USA

Luca Dal Negro\*

Department of Electrical & Computer Engineering, Division of Materials Science & Engineering, Physics Department, and Photonics Center Boston University, Boston, MA, USA \*dalnegro@bu.edu

## ABSTRACT

The drift-diffusion equations are the fundamental building block for the modeling, design, and optimization of modern semiconductor devices. Solutions of the drift-diffusion equations rarely give way to analytical forms, and exhibit strong nonlinearity, with the solutions ranging over several orders of magnitude. These attributes have led to research into numerical solvers, and while many commercial Technology Computer Aided Design (TCAD) packages now exist, they may require long simulation times, exhibit sensitivity to initial guesses, and rely on mesh generation. Further, these solvers are not well suited for inverse problems where the design parameters of a device are retrieved from its desired functional characteristics. To address all these challenges, this work demonstrates the usage of Physics Informed Neural Networks (PINNs) for the solution of the drift-diffusion equations with errors comparable to traditional simulation software using advanced training techniques to solve problems beyond the well-behaved equilibrium regime. For this study, we specifically choose an abrupt PN-junction in both one and two dimensions that features extreme gradients of the carrier concentrations at the Ohmic contacts and an abrupt discontinuity in the doping profile. Using the proposed PINN architecture, we are able to retrieve accurate results for all observables under all bias conditions. Additionally, we apply the PINN solver towards the inverse problem of retrieving doping profiles directly from desired electric field distributions or electrostatic potentials under non-zero applied biases. Our work establishes a powerful PINNs-based approach for semiconductor device modeling with the ability to solve inverse problems under non-equilibrium conditions for microelectronics research and discovery.

**Keywords** Neural Networks · Drift-Diffusion · Semiconductor Modeling · Inverse Problems

# 1 Introduction

The use of semiconductor materials is ubiquitous throughout modern life, where they are essential for integrated circuits, optoelectronic systems, power management technologies, and many other areas in the field of microelectronics [\[1\]](#page-14-0). Accurately modeling the transport of charge carriers in semiconductors on the microscale is essential for predicting device performance, energy efficiency, and noise parameters [\[2\]](#page-14-1). Such modeling is used in computing, communications, sensing technologies, and more. [\[3](#page-15-0)[–5\]](#page-15-1)

The semiconductor device industry only continues to scale and push towards more complex device geometries [\[6\]](#page-15-2). As a result, modeling of semiconductors is essential, both for incorporating microscale effects and also to reduce prototyping and development costs. The governing set of equations for a large number of device geometries and scales are the drift-diffusion equations [\[7\]](#page-15-3). These equations are a set of coupled elliptic partial differential equations (PDEs) that describe the electrostatic potential and carrier transport throughout a device. The drift-diffusion model is utilized by the majority of commercial Technology Computer Aided Design (TCAD) software. The model consists of Poisson and continuity equations. Together with boundary conditions, they are able to determine a physical solution and predict both microscopic quantities, like the electrostatic potential and carrier densities, as well as macroscopic quantities, like the current at the terminals. Due to the inherent nonlinearity of these equations, analytical solutions are rarely possible and numerical methods are required [\[7](#page-15-3)[–9\]](#page-15-4).

Several large TCAD software packages, such as Synopsys TCAD Sentaurus [\[10\]](#page-15-5), Silvaco Atlas [\[11\]](#page-15-6), and COMSOL Multiphysics [\[12\]](#page-15-7) rely on Finite Element Method (FEM) or Finite Volume Method (FVM) solvers. These tools are able to solve the drift-diffusion equations accurately for a large number of geometries and materials, represent the current state-of-the-art, and are used extensively in industry and academia for the design and optimization of semiconductor devices.

However, FEM and FVM methods are known to be dependent on initial guesses [\[9\]](#page-15-4), mesh generation [\[13\]](#page-15-8), and long run times. These problems are particularly clear when considering complex device geometries in higher dimensions. Importantly, these solvers are also not well-suited for inverse design problems, where device parameters are retrieved from desired performance characteristics, such as the spatial distribution of the electric field inside the device.

These challenges motivate the introduction of an alternative Physics Informed Neural Networks (PINNs) [\[14\]](#page-15-9) computational approach that is capable of accurately solving both forward and inverse problems in the strongly coupled nonlinear problems that arise beyond the well-characterized equilibrium condition [\[15\]](#page-15-10). The PINN methodology utilizes neural networks and automatic differentiation to solve complex partial differential equations that arise in many engineering contexts [\[16](#page-15-11)[–22\]](#page-16-0). By identifying the output of the neural network as the surrogate solution of the PDE, PINNs leverage automatic differentiation techniques to accurately calculate the residuals of the equations up to machine precision at collocation points distributed throughout the solution domain. The residuals of the PDE and its boundary conditions are incorporated into loss functions with suitable error norms and minimized using standard gradient-based optimization techniques [\[14\]](#page-15-9). By training the neural network to minimize these losses, PINNs retrieve solutions that accurately satisfy the differential constraints of the physical problem while minimizing the error norms of the residuals, effectively solving the original PDE subject to the boundary conditions. This method has been demonstrated in a variety of different fields ranging from fluid mechanics to nanophotonics to phonon transport [\[17,](#page-15-12) [19,](#page-15-13) [20,](#page-15-14) [22](#page-16-0)[–24\]](#page-16-1).

PINNs have several characteristics that set them apart from traditional TCAD solvers. To begin, PINN is a mesh-free method. While recent works have shown that PINN benefits from more regularly spaced samples, the solver is not restricted to keeping the same points throughout training or ensuring that a specific feature has a higher density of points. In fact, methods such as residual-based adaptive sampling (RAD) can be used to allow the solver itself to pick the points of the most interest instead of assigning them beforehand [\[25\]](#page-16-2). Second, PINNs are not sensitive to parameter shifts, noisy data, or initial guesses. The networks in PINNs are randomly initialized and then the expressivity of the network is able to find the correct solution through optimization. Third, PINNs feature unique advantages when scaling to higher

dimensions. Lastly, by training on available data, PINNs can minimize additional loss terms embedding unknown PDE parameters, thus efficiently solving inverse problems on the same footing of forward problems. Importantly, PINNs have been shown to be effective at solving inverse problems under noisy conditions [\[19,](#page-15-13) [26,](#page-16-3) [27\]](#page-16-4). For the drift-diffusion equations, these unique features of PINNs open the way to efficient design of complex device structures and time-dependent problems beyond the reach of traditional simulation methods.

There have been several attempts to apply PINNs towards semiconductor device modeling in previous works. Petrosyan and Yepiskoposyan created a hybrid technique to couple PINN with traditional solvers to drastically speed up the convergence time [\[28\]](#page-16-5). Chankla et al. utilized PINNs with an additional training dataset for modeling SiC MOSFETs [\[29\]](#page-16-6). Cai et al. produced a one-dimensional PINN solver for a pn-junction [\[30\]](#page-16-7), and Riganti et al. solved the drift-diffusion equations for an abrupt doping profile with extensions in 2D and inverse problems but was limited to equilibrium conditions [\[15\]](#page-15-10).

In this paper, we demonstrate accurate solutions to both forward and inverse problems that arise far from the equilibrium condition and report marked advances in using PINNs for semiconductor device modeling. Through advances to the training process and PINNs architecture, we are able to solve the drift-diffusion equations for a pn-junction with an abrupt doping profile under any bias condition. Further, we show that our PINNs methodology can be extended to model two dimensional geometries and inverse problems.

This work is a significant step forward towards developing a general PINN-based solver that can be used for the automatic design of semiconductor devices and the discovery of new and more effective geometries in desired material platforms. Our solver overcomes limitations that plague both previous PINN frameworks and traditional solver methods.

## 2 Methods

#### 2.1 The Poisson Drift-Diffusion Equations

We consider the steady-state drift-diffusion equations

$$\varepsilon\nabla^2\phi = q(n-p-C), \quad (1)$$

$$\nabla \cdot \mathbf{J}_n = qR, \quad (2)$$

$$\nabla \cdot \mathbf{J}_p = -qR, \quad (3)$$

<span id="page-2-3"></span><span id="page-2-2"></span><span id="page-2-1"></span><span id="page-2-0"></span>
$$\mathbf{J}_n = q\mu_n(U_n \nabla n - n \nabla \phi), \quad (4)$$

<span id="page-2-4"></span>
$$\mathbf{J}_{\mathbf{P}} = -q\mu_p(U_t\nabla p + p\nabla\phi) \quad (5)$$

Here Eq. 1 is the Poisson equation, Eqs. 2 and 3 are the continuity equations, and Eqs. 4 and 5 relate the current densities to the carrier concentrations and electrostatic potential. Here  $n$  and  $p$  are the electron and hole carrier densities respectively.  $R$  represents the recombination term. For the purposes of our results, the Shockley-Read-Hall recombination term will be used,  $\phi$  is the electrostatic potential, and  $\mathbf{J}_n$  and  $\mathbf{J}_p$  are the electron and hole current densities.

From [7], the variables are rescaled by defining  $s = \frac{x}{L}$ , where  $L$  is the characteristic length of the device,  $V_T = \frac{k_B T}{q}$  is the thermal voltage, and the normalized quasi-Fermi levels are  $\psi = \frac{\phi}{V_T}$ ,  $\phi_n = \frac{E_{F_n}/q}{V_T}$ ,  $\phi_p = \frac{E_{F_p}/q}{V_T}$ , we rewrite the

equations for a one-dimensional (1D) case as follows:

$$\frac{1}{\Xi^2} \frac{d^2\psi}{ds^2} + (\hat{p} - \hat{n} + C) = 0, \quad (6)$$

$$\frac{dJ_n}{ds} = \Omega_n R_n, \quad \frac{dJ_p}{ds} = -\Omega_p R_p \quad (7)$$

$$J_n = -\hat{n} \frac{d\phi_n}{dx}, \quad J_p = -\hat{p} \frac{d\phi_p}{dx} \quad (8)$$

The normalized quantities used here are summarized in Table 1. The use of the variables  $\psi$ ,  $\phi_n$ , and  $\phi_p$  as the outputs

<span id="page-3-0"></span>

Table 1: Normalized quantities in the drift-diffusion equations.

| Quantity                           | Definition                                                                                                   |
|------------------------------------|--------------------------------------------------------------------------------------------------------------|
| Thermal voltage                    | $V_T = k_B T / q$                                                                                            |
| Reference density                  | $N_{ref} = \max(N_A, N_D)$                                                                                   |
| Intrinsic density                  | $\hat{n}_i = n_i / N_{ref}$                                                                                  |
| Electron density                   | $\hat{n} = \hat{n}_i e^{\psi - \phi_n}$                                                                      |
| Hole density                       | $\hat{p} = \hat{n}_i e^{\phi_p - \psi}$                                                                      |
| Electron current density           | $\mathbf{J}_n = -\hat{n} \nabla \phi_n$                                                                      |
| Hole current density               | $\mathbf{J}_p = -\hat{p} \nabla \phi_p$                                                                      |
| Debye length                       | $L_D = \sqrt{\varepsilon V_T / (q N_{ref})}$                                                                 |
| Poisson coefficient                | $\Xi^2 = (L / L_D)^2$                                                                                        |
| Electron recombination coefficient | $\Omega_n = L^2 / (\mu_n V_T \tau_n)$                                                                        |
| Hole recombination coefficient     | $\Omega_p = L^2 / (\mu_p V_T \tau_p)$                                                                        |
| Electron SRH rate                  | $R_n = \frac{\hat{n} \hat{p} - \hat{n}_i^2}{(\tau_p / \tau_n)(\hat{n} + \hat{n}_i) + (\hat{p} + \hat{n}_i)}$ |
| Hole SRH rate                      | $R_p = \frac{\hat{n} \hat{p} - \hat{n}_i^2}{(\hat{n} + \hat{n}_i) + (\tau_n / \tau_p)(\hat{p} + \hat{n}_i)}$ |

of the neural network is referred to as the quasi-Fermi level formulation. In contrast with formulations with the log scaled carrier densities, the quasi-Fermi levels are bound within a smaller range and have a simpler functional shape, making the approximation through neural networks more accurate and efficient. However, while the quasi-Fermi level formulation offers significant advantages over log scaled carrier formulations, our network architecture additionally utilizes the Slotboom variables to improve the overall accuracy under forward bias. The Slotboom variables, which are designed to eliminate the nonlinearities and nearly diverging gradients in the quasi-Fermi levels, are defined from [31] as  $u$  and  $v$  in Eqn. 9.

<span id="page-3-2"></span><span id="page-3-1"></span>
$$u = e^{-\phi_n}, \quad v = e^{\phi_p} \quad (9)$$

In order to scale the Slotboom variables in the optimal range for PINN, we normalize them normalized by their boundary values to ensure they always range between in the  $(0, 1)$  interval. The normalized variables  $\tilde{u}$  and  $\tilde{v}$  are specified in Eq. 10

$$u = 1 + (e^{V/V_T} - 1)\tilde{u}, \quad v = e^{-V/V_T} + (1 - e^{-V/V_T})\tilde{v} \quad (10)$$

By utilizing the Slotboom variables, the charge carrier densities and current densities are able to be calculated with the following relations:

$$n = \hat{n}_i e^{\psi} u \implies \mathbf{J}_{\mathbf{n}} = -\hat{n}_i e^{\psi} (e^{V/V_T} - 1) \nabla \cdot \tilde{u} \quad (11)$$

$$p = \hat{n}_i e^{-\psi} v \implies \mathbf{j}_{\mathbf{p}} = \hat{n}_i e^{-\psi} (1 - e^{-V/T}) \nabla \cdot \tilde{v} \quad (12)$$

The normalized Slotboom variables  $\tilde{u}, \tilde{v} \in [0, 1]$  take the values 0 and 1 at the two Ohmic contacts for any bias, which removes the bias-dependent scale of  $u$  and  $v$  (which span the range  $[1, E_V]$ ) from the network outputs. Because the currents are linear in  $\nabla \tilde{u}$  and  $\nabla \tilde{v}$ , the continuity equations become linear second-order equations in the Slotboom variables for a given potential.

#### 2.2 Boundary Conditions

Two types of boundaries appear in the devices considered here. At an Ohmic contact the semiconductor is assumed to be in local thermal equilibrium and electrically neutral. With  $V_c$  the voltage applied to the contact, this fixes the potential and both quasi-Fermi levels,

$$\psi_L = \frac{V}{V_T} - \frac{V_{bi}}{2}, \quad \psi_R = \frac{V_{bi}}{2},$$

$$\phi_{n,L} = \phi_{p,L} = \frac{V}{V_T}, \quad \phi_{n,R} = \phi_{p,R} = 0 \quad (13)$$

where  $L$  denotes the value at  $s = 0$  on the p-type region and  $R$  denotes the value at  $s = 1$  on the n-type region. Here

<span id="page-4-3"></span><span id="page-4-0"></span>
$$V_{bi} = \ln \left( \frac{N_A N_D}{n_i^2} \right) \quad (14)$$

is the built-in potential in units of  $V_T$  (for the symmetric junctions considered here,  $N_A = N_D$ ). In terms of the normalized Slotboom variables, Eq. (13) means  $\tilde{u} = \tilde{v} = 0$  at one contact and  $\tilde{u} = \tilde{v} = 1$  at the other. In higher dimensions, additional boundary conditions must be added on the other edges of the device. Insulating (Neumann) boundary conditions are imposed on every boundary that is not an Ohmic contact. These conditions force no current to leave the device (Eq. (15)) and the normal component of the electric field to vanish at the boundary (Eq. (16)),

$$\hat{\mathbf{n}} \cdot \mathbf{J}_{\mathbf{n}} = \hat{\mathbf{n}} \cdot \mathbf{J}_{\mathbf{p}} = 0 \quad \hat{\mathbf{n}} \cdot \nabla \phi_{\mathbf{n}} = \hat{\mathbf{n}} \cdot \nabla \phi_{\mathbf{p}} = 0, \quad (15)$$

<span id="page-4-2"></span><span id="page-4-1"></span>
$$\hat{\mathbf{n}} \cdot \nabla \psi = 0, \quad (16)$$

where  $\hat{n}$  is the outward normal. In one dimension both ends of the device are Ohmic contacts and no Neumann (isolating) boundaries exist. The Ohmic conditions are imposed exactly by the construction of the network outputs (hard boundary conditions, Sec. 2.3.1), so they require no loss terms. The Neumann conditions in two dimensions are imposed as an additional penalty term within the total loss function by evaluating the boundary condition at points along the geometrical edge of the device (Sec. 2.4).

#### 2.3 Network Architecture

Figure 1 shows the structure of the developed PINN solver. Each unknown ( $\psi$  and the two carrier variables,  $\tilde{u}$ ,  $\tilde{v}$  or  $\phi_n$ ,  $\phi_p$ ) is represented by its own fully connected network. Each network has 5 hidden layers of 32 units with sigmoid activations and a linear output, and takes the normalized position as input ( $s$  in 1D problems,  $x$  and  $y$  in 2D). The networks are coupled only through the residuals of the governing equations. A systematic study of 2–6 hidden layers and 8–128 units per layer showed that the  $5 \times 32$  networks are the smallest architecture that is accurate for all observables at all biases tested; shallow networks (2–3 layers) frequently failed to converge. All networks are trained with the Adam optimizer [32] ( $\epsilon = 10^{-12}$ ) in double precision, with a learning rate that decays from  $10^{-3}$  to  $5 \times 10^{-5}$  on a cosine schedule over the full training. The baseline training uses 30 000 epochs; the errors saturate after 20 000–30 000 epochs and any training beyond this point produced diminishing returns.

![](_page_5_Diagram_1.jpeg)

<span id="page-5-1"></span>

Figure 1: Structure of the PINN solver. Three fully connected networks predict the electrostatic potential  $\psi$  and the two carrier variables (the quasi-Fermi levels  $\phi_n, \phi_p$  or the normalized Slotboom variables  $\tilde{u}, \tilde{v}$ ) from the position; the Ohmic contact values are built into the outputs exactly (Sec. 2.3.1), so the loss contains no contact terms. Automatic differentiation of the outputs gives the residuals of the Poisson and continuity equations and, in two dimensions only, of the insulating (Neumann) boundary conditions, which form the loss terms  $\mathcal{L}_p$ ,  $\mathcal{L}_{c,n}$ ,  $\mathcal{L}_{c,p}$  and  $\mathcal{L}_{bc}$ . In Stage 1 all networks minimize the total loss jointly; in Stage 2 (Gummel split) each network is updated only with the loss of its own equation and the boundary loss (Sec. 2.4.1).

## <span id="page-5-0"></span>2.3.1 Hard boundary conditions

In one dimension the Ohmic conditions are built into the outputs,

$$f(s) = f_L(1-s) + f_R s + s(1-s)N_\varphi(s) \quad (17)$$

where  $f$  is a stand-in for each of the unknowns,  $\mathcal{N}$  denotes the raw network output, and  $\varphi_L, \varphi_R$  are the contact values of Eq. (13). By adding this extra step to the output of the network, the boundary values are then satisfied to machine precision for any network weights. Besides removing the boundary losses and their weights, this construction provides a physically reasonable starting point: the initial potential already spans the full range between the contacts, so the carrier densities, which depend exponentially on  $\psi$ , are of the correct order of magnitude from the first epoch.

In 2D the contacts are segments of the boundary, and the linear interpolation is replaced by a distance-function construction,

$$f(x, y) = f_A w_A(x, y) + f_C [1 - w_A(x, y)] + D(x, y) \mathcal{N}_f(x, y), \quad w_A = \frac{d_C}{d_A + d_C}, \quad D = \frac{d_A d_C}{d_A + d_C}, \quad (18)$$

where  $f$  is any of the three unknowns,  $f_A$  and  $f_C$  its values at the Anode and Cathode, and  $d_A, d_C$  smooth approximate distances to the two contact segments, constructed with R-functions [33]. The blending function  $w_A$  is one on the Anode and zero on the Cathode, and  $D$  vanishes on both contacts, so the contact values are again exact.

#### <span id="page-6-0"></span>2.4 Training Procedure

The total loss is the sum of the mean square residuals of the governing equations at the collocation points  $\{\mathbf{x}_i\}_{i=1}^{N_c}$  ( $s$  is used in 1D,  $x$  and  $y$  in 2D) and of the insulating boundary conditions at the boundary points  $\{\mathbf{x}_j\}_{j=1}^{N_b}$ ,

<span id="page-6-2"></span>
$$\mathcal{L}_{total} = \mathcal{L}_p + \mathcal{L}_{c,n} + \mathcal{L}_{c,p} + \mathcal{L}_{bc}, \quad (19)$$

with

$$\mathcal{L}_p = \frac{1}{N_c} \sum_{i=1}^{N_c} \left[ \frac{1}{\Xi^2} \nabla^2 \psi + \hat{p} - \hat{n} + C \right]_{\mathbf{x}_i}^2, \quad \mathcal{L}_{c,n} = \frac{1}{N_c} \sum_{i=1}^{N_c} r_n^2(\mathbf{x}_i), \quad \mathcal{L}_{c,p} = \frac{1}{N_c} \sum_{i=1}^{N_c} r_p^2(\mathbf{x}_i), \quad (20)$$

$$\mathcal{L}_{bc} = \frac{1}{N_b} \sum_{j=1}^{N_b} \left[ (\hat{\mathbf{n}} \cdot \nabla \psi)^2 + (\hat{\mathbf{n}} \cdot \nabla \phi_n)^2 + (\hat{\mathbf{n}} \cdot \nabla \phi_p)^2 \right]_{\mathbf{x}_j}, \quad (21)$$

Note that  $\tilde{u}$ ,  $\tilde{v}$  will take the place of  $\phi_n$ ,  $\phi_p$  in (15) when the Slotboom formulation is used, and in 1D there are no insulating boundaries so  $\mathcal{L}_{bc} = 0$ . All derivatives are computed via automatic differentiation, and the resulting loss functions are scaled to ensure that none of the equations are neglected. In particular, two forms of the continuity residual are used. The unscaled form uses the continuity equation as written:

$$r_n = \nabla \cdot \mathbf{J}_{\mathbf{n}} - \Omega_n R_n, \quad r_p = \nabla \cdot \mathbf{J}_{\mathbf{p}} + \Omega_p R_p, \quad (22)$$

Through the definition of  $\mathbf{J}_n$  and  $\mathbf{J}_p$ , the residuals in this form are effectively weighted by the carrier densities at each location. This means that the residuals considering the current density when that carrier is the majority receive much higher attention. To address this issue, the prefactor form divides each continuity residual by the local carrier density,  $\hat{n}$  for electrons and  $\hat{p}$  for holes (in the Slotboom formulation, by the current prefactors  $\hat{n}_i e^{\psi} (E_V - 1)$  and  $\hat{n}_i e^{-\psi} (1 - E_V^{-1})$ , which are proportional to  $\hat{n}$  and  $\hat{p}$  up to the bounded factors  $u$  and  $v$ ). The purpose of this operation is to enhance the residuals where electrons and holes are minority carriers. In the unscaled form, the residual of each continuity equation scales with the density of its own carrier, which in the minority region is smaller than in the majority region by up to  $e^{V_{bi}}$ , about 12 orders of magnitude in the 1D device. The minority-carrier residuals are then so tiny that they are effectively ignored by the loss, even though the minority-carrier currents determine the current through the junction. Dividing by  $\hat{n}$  or  $\hat{p}$  removes this disparity and weights all positions evenly, so that the minority-carrier regions contribute to the loss on an equal footing with the majority-carrier regions.

#### <span id="page-6-1"></span>2.4.1 Two-stage training with the Gummel split

We consider two alternatives for training the networks. The first, which we use here for the forward-bias simulations, trains the networks with Adam in two stages. The motivation comes from the structure of the problem: the carrier densities depend exponentially on  $\psi$ , so the continuity equations are only meaningful once the potential, and with it the depletion region and the carrier landscape, is approximately correct. In the first, *joint* stage (Stage 1 in Fig. 1) all three networks are trained on the total loss  $\mathcal{L}_{total}$  of Eq. (19). In this stage the Poisson residual dominates, and the training predominantly establishes the electrostatics; the continuity residual is used in whichever of its two forms is smaller at initialization (in practice the unscaled form for  $V \geq 0.15$  V), so that it does not overwhelm the Poisson term. Once the potential is close to its final shape, continuing to train all networks on the summed loss becomes inefficient: the three residuals differ by orders of magnitude, and the gradient of the total loss with respect to each network is dominated by whichever equation is currently largest.

After 10 000 epochs, training therefore switches to a *Gummel split*, named after the decoupled iteration of Gummel [34] that is standard in TCAD solvers, where Poisson’s equation is solved for the potential with the carrier densities held fixed and each continuity equation is then solved for its carrier with the potential held fixed. In the PINN analogue

(Stage 2 in Fig. 1), each network is updated only by the gradient of its own equation and the boundary loss,

$$\theta_\psi \leftarrow \nabla_{\theta_\psi} (\mathcal{L}_p + \mathcal{L}_{bc}), \quad \theta_n \leftarrow \nabla_{\theta_n} (\mathcal{L}_{c,n} + \mathcal{L}_{bc}), \quad \theta_p \leftarrow \nabla_{\theta_p} (\mathcal{L}_{c,p} + \mathcal{L}_{bc}), \quad (23)$$

where  $\theta_\psi$ ,  $\theta_n$  and  $\theta_p$  are the parameters of the  $\psi$ , electron and hole networks, with the continuity residuals now in the prefactor form, while all networks are still updated simultaneously at every step. Because each network sees only its own equation after the split, and Adam is invariant to a constant rescaling of the loss, the relative weighting of the loss terms no longer affects the updates; no loss weights need to be tuned. The split also prevents the electron and hole networks from being pulled by the Poisson residual, which they influence only through the carrier densities. We found this two-stage procedure essential: with joint training throughout, the continuity residuals stagnate, while after the split they decrease by several orders of magnitude.

#### <span id="page-7-0"></span>2.4.2 Second-order preconditioning with SOAP

The Adam optimizer scales the update of each parameter by a running estimate of the magnitude of its own gradient. This diagonal scaling treats every weight independently, while the curvature of the PINN loss couples the weights within each layer. When the loss is a sum of terms whose gradients point in competing directions, as is the case for the Poisson and continuity residuals, a diagonal preconditioner cannot resolve the conflict, and progress on one equation comes at the expense of the others [35]. With Adam, this is the reason the training is split into two stages (Sec. 2.4.1).

Another approach to addressing the conflicting gradients in the optimizer is to account for the correlations in the parameters when updating the weights. In its most expensive form, a full second-order preconditioner could be used to rescale the gradient with the inverse square root of the full matrix of gradient correlations. In our application (as well as many others), however, this simply requires too much storage to be practical. The authors of [36] introduced Shampoo for this very reason. As a play on the preconditioner name, Shampoo works by keeping one small preconditioner for each dimension of the weight matrix. With  $G$  the gradient of a weight matrix  $W \in \mathbb{R}^{m \times n}$ , it accumulates the two factors

$$L = \mathbb{E} [GG^T] \in \mathbb{R}^{m \times n}, \quad R = \mathbb{E} [G^T G] \in \mathbb{R}^{n \times n}, \quad (24)$$

whose Kronecker product approximates the full correlation matrix, and updates the weights as

$$W \leftarrow W - \eta L^{-1/4}G R^{-1/4}. \quad (25)$$

Shampoo was shown to improve convergence [36], but it is also very sensitive to hyperparameters and requires more calculation. As a more well-conditioned alternative, SOAP (ShampoO with Adam in the Preconditioner's eigenbasis) [37] was proposed to account for competing gradient directions while not significantly impacting convergence.

SOAP keeps  $L$  and  $R$  as exponential moving averages, together with their eigenvector matrices  $Q_L$  and  $Q_R$ . The gradient is rotated into this basis,  $G' = Q_L^T G Q_R$ , the Adam moments are accumulated there, and the update is rotated back,

$$\Delta W = -\eta Q_L \left( \frac{\hat{m}'}{\sqrt{\hat{v}' + \epsilon}} \right) Q_R^T, \quad (26)$$

where  $\eta$  is the learning rate and  $\hat{m}'$  and  $\hat{v}'$  are the bias-corrected first and second moments in the rotated basis. In this basis the curvature is close to axis-aligned, so the diagonal scaling of Adam approximates a full-matrix, Newton-like preconditioner. The bases are refreshed every 10 steps with one power iteration and a QR decomposition, and bias vectors are updated with standard Adam ( $\beta_1 = 0.9$ ,  $\beta_2 = 0.999$ ). Since the hidden layers are only  $32 \times 32$ , the additional cost of the eigendecompositions is negligible.

With SOAP, the three networks are trained jointly on the total loss for the entire training, without the Gummel split. The continuity and Poisson residuals are used in an *equilibrated* form, in which the sum of the terms of each residual,

![](_page_8_Figure_1.jpeg)

<span id="page-8-0"></span>

Figure 2: One-dimensional pn-junction ( $L = 2 \mu\text{m}$ ,  $N_A = N_D = 10^{16} \text{ cm}^{-3}$ ) at a forward bias of 0.8 V, solved with the normalized Slotboom variables and the two-stage training with the Gummel split (Sec. 2.4.1). (a) Band diagram with the conduction and valence band edges and the electron and hole quasi-Fermi levels, (b) electron and hole densities, (c) electric field and (d) electron, hole and total current densities. Solid lines: PINN; dashed lines: FEM. The relative  $L_2$  errors, given in the boxes, are 0.26% for  $\psi$ , 0.02% and 0.01% for  $\log_{10} n$  and  $\log_{10} p$ , 0.03% and 0.28% for the quasi-Fermi levels and 0.45% for the total current density. The steep minority-carrier boundary layers at both contacts (b) and the bend of the quasi-Fermi levels at the contacts (a) are resolved. The electric-field error (5.1%) is concentrated at the junction peak, where the smooth doping step of the PINN differs from the abrupt profile of the refer $\sum_k t_k$ , is divided by the gradient-stopped sum of their magnitudes,

$$\tilde{r} = \frac{\sum_k t_k}{\text{sg}[\sum_k |t_k|] + \delta \langle \sum_k |t_k| \rangle}, \quad (27)$$

where  $\text{sg}[\cdot]$  denotes a stopped gradient,  $\langle \cdot \rangle$  the mean over the collocation points and  $\delta = 10^{-3}$  a floor. Each residual is then bounded by one in magnitude, so that the three equations enter the joint loss on an equal footing.

In our testing, we saw the best results with the split training under forward bias and with the SOAP training under reverse bias. The forward- and reverse-bias results in Sec. 3 are therefore obtained with these two procedures, respectively.

#### <span id="page-9-0"></span>3 Results

#### 3.1 One-dimensional pn-junction

The first test case is an abrupt silicon pn-junction of length  $L = 2 \mu\text{m}$  with  $N_A = N_D = 10^{16} \text{ cm}^{-3}$  and the metallurgical junction at  $x = 1 \mu\text{m}$ , at  $T = 300 \text{ K}$  ( $n_i = 1.075 \times 10^{10} \text{ cm}^{-3}$ ,  $\varepsilon_r = 11.7$ ,  $\mu_n = 1417 \text{ cm}^2/\text{Vs}$  and  $\mu_p = 470.5 \text{ cm}^2/\text{Vs}$ , SRH lifetimes  $\tau_n = 10 \mu\text{s}$  and  $\tau_p = 3 \mu\text{s}$ ). In the PINN solver the abrupt doping is represented by a smooth step,

$$C(s) = N_D g(s) - N_A [1 - g(s)], \quad g(s) = \frac{1}{2} [1 + \tanh(k(s - \frac{1}{2}))], \quad (28)$$

with  $k = 400$  (transition width of  $\sim 5$  nm). The p-contact at  $s = 0$  is grounded and the bias  $V$  is applied to the n-contact at  $s = 1$ , so that Eq. (13) gives the contact potentials  $\psi_L = -V_{bi}/2$  and  $\psi_R = V_{bi}/2 - V/V_T$ , with  $V_{bi} \approx 27.5$  (0.711 V) from Eq. (14). Reference solutions were computed with both an in-house Finite Element Method (FEM) solver and Sentaurus TCAD for identical parameters with an abrupt junction. This problem is a demanding test for a PINN. Across the device the carrier densities vary by more than 12 orders of magnitude, and they do so in narrow regions: at the junction, the depletion region is a few tenths of a micrometer wide, and at the Ohmic contacts the minority densities collapse to their equilibrium values in boundary layers of a few nanometers. In addition, the doping changes sign over  $\sim 5$  nm. A standard PINN such as that used in [15] and [30], with soft boundary conditions, the physical form of the residuals and a single summed loss, does not converge to the correct solution for this problem under forward bias: the loss is dominated by a few regions, and the steep gradients are either smeared or missed entirely.

We begin with the forward-bias regime, which has been the most difficult case for PINN solverse due to the extreme gradients at the boundaries. In particular, DDNet [15] was not able to solve the abrupt pn-junction under forward bias. Here, using the normalized Slotboom variables in conjunction with the two-stage training with the Gummel split (Sec. 2.4.1), the PINN converges to the correct solution: Figure 2 shows the solution at a forward bias of 0.8 V obtained with this procedure. The band diagram, the carrier densities, the electric field and the current densities all agree closely with the FEM reference. The relative  $L_2$  errors with respect to the in-house FEM solver are 0.26% for  $\psi$ , 0.02% and 0.01% for  $\log_{10} n$  and  $\log_{10} p$ , 0.03% and 0.28% for the quasi-Fermi levels, and 0.45% for the total current density. The steep boundary layers of the minority carriers at both contacts are resolved [Fig. 2(b)], as is the abrupt bend of the quasi-Fermi levels at the contacts [Fig. 2(a)]. The electric-field error (5.1%) is concentrated at the junction peak, where the smooth doping step differs from the abrupt profile of the reference; with a softer step ( $k = 80$ ) this error grows to 18%, while the other observables are essentially unchanged.

Under reverse bias, we demonstrate results at  $-0.6$  V in Fig. 3(a) and (b). In this regime the depletion region widens, the minority-carrier densities near the junction fall far below their equilibrium values, and about two-thirds of the current at  $-0.6$  V is carried by thermal generation in the depletion region rather than by the diffusion of minority carriers. The solver must therefore resolve both the depletion region and the splitting of the quasi-Fermi levels across it. For these results we use the quasi-Fermi level formulation and the SOAP training method (Sec. 2.4.2), with all three networks trained jointly on the equilibrated residuals for 30 000 epochs. The relative  $L_2$  errors with respect to FEM are 0.66% for  $\psi$ , 2.4% for the electric field, 0.50% and 0.68% for  $\log_{10} n$  and  $\log_{10} p$ , 0.80% and 0.50% for the quasi-Fermi levels, and 0.73% and 0.35% for the electron and hole minority-carrier current densities, and the terminal current agrees with the FEM reference to within 0.9%.

For the I-V characteristic, the terminal current must be extracted from the solution. Where a carrier is the majority carrier, its current density is the product of a large density and a very small quasi-Fermi level gradient, so the pointwise majority current is poorly conditioned. We therefore evaluate  $J_n$  in the quasi-neutral p-region and  $J_p$  in the quasi-neutral n-region, where each is the minority carrier, and account for the net recombination between the two regions,

$$J = \langle J_n \rangle_p + \langle J_p \rangle_n + q \int_{s_p}^{s_n} R \, ds, \quad (29)$$

![](_page_10_Figure_1.jpeg)

<span id="page-10-0"></span>

Figure 3: (a) Band diagram, with the conduction and valence band edges and the electron and hole quasi-Fermi levels, and (b) electron and hole densities of the one-dimensional pn-junction at a reverse bias of  $-0.6$  V, solved with the quasi-Fermi level variables and the SOAP training (Sec. 2.4.2). Solid lines: PINN; dashed lines: FEM; the relative  $L_2$  errors are given in the boxes. (c) Reverse-bias I-V characteristic between  $-1.0$  and  $-0.1$  V on a linear scale and (d) forward-bias I-V characteristic between  $0.1$  and  $1.0$  V on a logarithmic scale, with the same data on a linear scale in the inset; PINN terminal currents (circles) and FEM (squares and line), with the relative  $L_2$  error of the terminal current over each curve given in the boxes. The reverse-bias currents are obtained with the SOAP training, where the runs at  $-0.8$  to  $-1.0$  V are initialized from the solution at the neighbouring bias, and the forward-bias currents with the two-stage training (Sec. 2.4.1). The FEM currents at  $-0.9$  and  $-1.0$  V are the median over the device, since the FEM solutions at these biases contain numerical current spikes.

which follows from integrating the continuity equations and holds for any doping profile. Figure 3(d) shows the resulting forward-bias I-V characteristic between 0.1 and 1.0 V. Between 0.2 and 0.8 V the terminal current agrees with the FEM reference to within 1%, over 9 orders of magnitude of current; the deviations are larger at 0.1 V (5.0%) and in high injection at 1.0 V (6.3%). The relative  $L_2$  error over the whole forward-bias curve is 5.5%, dominated by the largest currents at 0.9 and 1.0 V. At reverse-bias [Fig. 3(c)], the terminal current agrees with the FEM reference to within 1.5% between -0.3 and -1.0 V, and to within 2.8% and 1.8% at -0.1 and -0.2 V. The relative  $L_2$  error over the whole reverse-bias curve is 1.1%.

Being able to solve the same device under both forward and reverse bias is an important step for PINN-based device simulation. The two regimes pose very different challenges. Under forward bias, carriers are injected across the junction and the minority-carrier densities in the neutral regions rise by many orders of magnitude, while under reverse bias the carriers are swept out of an ever wider depletion region and the current is set by thermal generation rather than by injection. The character of the solution therefore changes across the bias range, and with it the balance between the

Poisson and continuity residuals in the loss. Importantly, a training procedure that converges in one regime does not necessarily converge in the other, which is why two training alternatives are used here. This strong dependence of the solution on the operating condition has been a major obstacle to applying PINNs to semiconductor devices, where the response to the applied bias is often the quantity of interest. Overcoming it opens the door to computing complete I-V characteristics with a single PINN solver, as shown below. Further, since the PINN is differentiable with respect to its inputs and parameters, it enables parametric and inverse studies across operating conditions, such as extracting device parameters from measured characteristics or designing doping profiles for a target response in both forward and reverse bias.

### 3.2 Two-dimensional pn-junction

Having demonstrated the accuracy of the PINN solver in the 1D case, we here extend the methodology to 2D device geometries. This is an important step since in realistic semiconductor devices the contacts often occupy only part of the surface, the junction has corners, and the current spreads laterally through the substrate. Therefore, a practical device solver must be able to handle multidimensional and complex geometries with mixed Ohmic and insulating boundaries. The mesh-free nature of PINNs makes this extension conceptually direct, since the networks simply take an additional input coordinate and the same losses are evaluated at collocation points distributed in the 2D plane.

The 2D silicon device considered here is a  $10 \times 5 \mu\text{m}$  p-type substrate ( $N_A = 10^{17} \text{ cm}^{-3}$ ) with an embedded n-type region ( $N_D = 10^{17} \text{ cm}^{-3}$ ) of  $4 \times 1 \mu\text{m}$  at the top surface,  $5 \leq x \leq 9 \mu\text{m}$  (Fig. 4). The Anode covers  $0 \leq x \leq 1 \mu\text{m}$  on the p-type surface and the cathode  $6.5 \leq x \leq 8.5 \mu\text{m}$  on the n-type surface and all other boundaries are insulating. Current therefore does not flow along a single axis. Under an applied bias it leaves the anode, crosses the substrate and enters the n-region through its bottom and side walls. The doping is a smooth version of the abrupt profile,  $C(x, y) = (N_D + N_A) g(x - 5) g(9 - x) g(1 - y) - N_A$ , with  $g(z) = [1 + \tanh(z/\sigma)]/2$  and  $\sigma = 5 \text{ nm}$ . The reference solutions were computed using an in-house FEM solver and compared with Sentaurus TCAD.

Compared with the 1D case, the 2D problem introduces mixed boundary conditions. The Debye length is 13 nm in a  $10 \mu\text{m}$  domain, the built-in potential is  $\approx 32 V_T$ , and the depletion region is a thin shell of  $\sim 0.1 \mu\text{m}$  around the n-region, with field crowding at its two corners. The contact conditions are imposed with the distance-function construction of Sec. 2.3.1 and the Neumann conditions as additional penalty terms. At equilibrium the quasi-Fermi level variables are used, since the normalized Slotboom variables are undefined at  $V = 0$ . For this problem, we leverage the extensive FEM resources for mesh generation to choose our collocation points [38]. By carefully selecting points in this way, the PINN solver is able to converge faster and satisfy sharp features in the domain.

Figure 4 compares the PINN solution at equilibrium with the FEM reference. The potential and both carrier densities are reproduced across the device, including the depletion shell around the n-region and its corners, with relative  $L_2$  errors of 3.9% for  $\psi$ , 2.6% for  $\log_{10} n$  and 1.9% for  $\log_{10} p$ , and quasi-Fermi levels that are flat to within  $10^{-5}$  V, as required at equilibrium. The remaining error is concentrated at the right edge of the n-region near the surface ( $x \approx 9 \mu\text{m}$ ,  $y < 0.5 \mu\text{m}$ ), where the PINN places the junction slightly off; elsewhere the absolute error is negligible. The exact imposition of the contact conditions proved decisive: with the same networks and soft contact losses, the error in  $\psi$  was 18–41%, because the initial potential is far from the contact values and the carrier densities start out at  $n_i$  throughout the device, where the continuity equations are trivially satisfied.

These results demonstrate that our new training method can be naturally extended to higher dimensional problems, a variety of length scales, and more complex device geometries. The demonstrated ability to accurately model 2D geometries is a stepping stone towards applying the PINN methodology towards the complex heterostructures that currently utilized in the semiconductor industry.

![](_page_12_Figure_1.jpeg)

<span id="page-12-0"></span>

Figure 4: Two-dimensional pn-junction at equilibrium: a  $10 \times 5 \mu\text{m}$  p-type substrate ( $N_A = 10^{17} \text{ cm}^{-3}$ ) with an embedded  $4 \times 1 \mu\text{m}$  n-type region ( $N_D = 10^{17} \text{ cm}^{-3}$ , dashed outline) at the top surface, contacted by the Anode ( $0 \leq x \leq 1 \mu\text{m}$ ) and the Cathode ( $6.5 \leq x \leq 8.5 \mu\text{m}$ ) with all other boundaries insulating. The PINN uses the quasi-Fermi level variables, the distance-function construction for the Ohmic contacts (Sec. 2.3.1), the Neumann conditions as penalty terms, and collocation points taken from the FEM mesh. Columns: electrostatic potential  $\psi$  (left),  $\log_{10} n$  (center) and  $\log_{10} p$  (right); rows: PINN (top) and FEM reference (bottom), on a common color scale per column. The relative  $L_2$  errors, given in the boxes, are 3.9% for  $\psi$ , 2.6% for  $\log_{10} n$  and 1.9% for  $\log_{10} p$ ; the depletion shell around the n-region and its corners are reproduced, and the remaining error is concentrated at the right edge of the n-region near the surface.

#### 3.3 Inverse problems

In many situations a designer may be interested in finding a doping profile that gives a desired electric field or electrostatic potential that is chosen purely based on design requirements. With current FEM methods, however, this can be a very time consuming and error-prone task. PINN, on the other hand, excels at solving inverse problems such as this one. Within the PINN framework, the unknown doping profile is simply added as an extra network output and a loss term is added on the given data to guide the optimization towards retrieving the correct doping profile, i.e., the one that minimizes, in a suitable norm, the error of the surrogate solution with respect to the training dataset. For the sake of demonstration, in what follows we consider two inverse problems for the 1D junction case: recovering the doping profile from the electric field  $E(x)$ , and from the electrostatic potential  $\psi(x)$ , each given under forward biased conditions.

In the introduced inverse problems, the doping profile is no longer a prescribed input but an additional output of the PINN. A fourth network  $\mathcal{N}_C(s)$  (3 hidden layers of 32 tanh units, linear output) represents the doping  $C(s)$ , which replaces the prescribed profile in the Poisson residual. Since the Ohmic boundary conditions depend on the doping at the contacts, they are written in terms of this output.

$$\psi(0) = \text{asinh}\left(\frac{C(0)}{2\hat{n}_i}\right), \quad \psi(1) = \text{asinh}\left(\frac{C(1)}{2\hat{n}_i}\right) - \frac{V}{V_T}, \quad (30)$$

This calculation reduces to Eq. (13) for the true doping. The hard boundary construction of Sec. 2.3.1 uses these learned contact values, so that no information about the true doping enters the model. The data enter through an additional loss term, evaluated at  $N_d = 2048$  points  $\{s_k\}$  uniformly spaced in  $s$  and interpolated from the FEM reference. For electric-field data and for potential data, respectively,

$$\mathcal{L}_{data} = \frac{\frac{1}{N_d} \sum_k [\psi'(s_k) - \psi'_{data}(s_k)]^2}{\langle \psi'_{data}^2 \rangle}, \quad \mathcal{L}_{data} = \frac{\frac{1}{N_d} \sum_k [\psi(s_k) - \psi_{data}(s_k)]^2}{\text{Var}(\psi_{data})}, \quad (31)$$

where  $\psi' = d\psi/ds$  and  $\psi'_{data} = -E_{data}L/V_T$  is the measured field in normalized units. The normalization by the mean square of the field, or by the variance of the potential, makes the data term of order one for either data type. The total loss of Eq. (19) then becomes  $\mathcal{L}_{total} = w_d \mathcal{L}_{data} + \mathcal{L}_p + \mathcal{L}_{c,n} + \mathcal{L}_{c,p}$ , with a data weight  $w_d = 10$ .

The continuity residuals are used in the prefactor form, and the Poisson residual is pointwise equilibrated, i.e. divided by the gradient-stopped sum of the magnitudes of its terms, so that it does not reward an underestimated doping. Both inverse problems are solved with the normalized Slotboom variables and, importantly, outside of equilibrium: the data are taken under forward bias, at 0.5 V for the electric field and at 0.4 V for the potential. Training under bias is considerably harder than at equilibrium, since the doping must then be recovered together with the injected carrier densities and the current through the device, which couples the data, Poisson and continuity terms through the unknown doping.

Figure 5 shows the recovered doping profiles, together with the training data from which they are obtained. With Adam, the relative  $L_2$  error of the doping is 5.4% from the electric field at 0.5 V and 9.6% from the potential at 0.4 V. Both reconstructions are further improved by refining the training. For the electric-field data, the networks are polished with L-BFGS [39] on the same loss, with the loss weights held fixed, until convergence (about 13 500 iterations), which reduces the error to 3.9%. For the potential data, the networks are trained with SOAP (Sec. 2.4.2) and then for a further 60 000 epochs at a lower learning rate ( $10^{-4}$  to  $5 \times 10^{-6}$ ), which reduces the error to 8.0%. From the electric field, the PINN recovers flat plateaus at  $\mp 10^{16} \text{ cm}^{-3}$  to within 0.4% and a sharp step at the junction [Fig. 5(a)]. From the potential, the remaining error comes mostly from an offset of the plateaus of about 4% [Fig. 5(b)]. In both cases the position of the junction is recovered to within 0.4 nm.

# 4 Conclusions

In this work we introduced a novel and powerful PINN architecture that accurately solves the drift-diffusion equations in the context of both forward and inverse problems. This is a problem that has been notoriously difficult to tackle using traditional neural networks, as it involves an abrupt pn-junction under both forward and reverse bias, with carrier densities spanning more than 12 orders of magnitude and boundary layers only a few nanometer-thick at the contacts. Our results demonstrate that the main obstacle is not the expressivity of the neural networks but the conditioning of the optimization. The carrier densities and current prefactors depend exponentially on the potential, so residuals written in their physical form weight different regions of the device by many orders of magnitude, and the total loss of the coupled equations is dominated by whichever equation is currently largest. Exactly imposed Ohmic contacts, normalized residuals, and a training procedure that resolves the competition between the equations, either by decoupling them through a Gummel split or by preconditioning the joint optimization with SOAP, remove most of this disparity. Using small networks of only  $\sim 5\,000$  parameters each, our developed PINN the solver is capable of reproducing the FEM reference results with excellent accuracy, i.e., sub-percent errors in the potential, the carrier densities and the terminal current at both 0.8 V and  $-0.6$  V, and follows the I-V characteristic over 9 orders of magnitude in forward bias and from  $-0.1$  to  $-1.0$  V in reverse bias, in under 20The developed PINN framework was also extended to include 2D junction geometries with mixed contact and insulating boundaries. Finally, we demonstrated the solution of inverse problems for retrieving the doping profiles based on desired field distributions at the junctions. Since the unknowns of the problem enter only through the PDE and boundary residuals, the doping profiles can be recovered efficiently from the electric field or the electrostatic potential simply by making it a trainable function at the network output. Following this established procedure [15], we were able to achieve errors of 3.9% and 8.0% under non-equilibrium bias conditions, a task for which conventional PINNs and TCAD solvers are not designed.

This work establishes PINN as a powerful simulation tool in the field of semiconductor modeling and inverse design. Our advanced architecture and collocation strategy address several of the limitations of previous attempts and pave the way to numerous applications of PINNs for the solution of forward and inverse simulations in heterostructure devices.

![](_page_14_Figure_1.jpeg)

<span id="page-14-2"></span>

Figure 5: Doping profiles  $N_D - N_A$  recovered by the inverse PINN (solid) compared with the true abrupt profile used in the FEM reference (dashed), (a) The electric field training data at a bias voltage of 0.5 V. (b) The electrostatic potential training data at a bias voltage of 0.4 V. (c) doping profile inversely retrieved from the electric field at 0.5 V and (d) doping profile inversely retrieved from the electrostatic potential at 0.4 V. The doping profiles have a relative  $L_2$  errors of 3.89% and 8.02% for the electric field and electrostatic potential training respectively. For training on the electric field, Adam training refined with L-BFGS was used. Both plateaus are recovered to within 0.4% and the junction to within 0.2 nm. With the electrostatic potential, SOAP training followed by a continuation at a lower learning rate was used, and the junction was recovered to within 0.4 nm, and the remaining error comes from an offset of the plateaus of about 4%.

under realistic operation conditions far from equilibrium, which are essential to next generation microelectronics research and automated discovery.

## 5 Acknowledgments

L. D. N. acknowledges the support from the U.S. Army Research Office, RF-Center managed by Dr. T. Oder (Grant #W911NF-22-2-0158). The authors thank Anusha Krishnan and Roberto Riganti for insightful discussions. Numerical simulations were performed on the Shared Computing Cluster (SCC) at Boston University.
