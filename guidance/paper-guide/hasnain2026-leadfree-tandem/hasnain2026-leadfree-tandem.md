![](_page_0_Picture_2.jpeg)

# **OPEN Experimentally informed driftdiffusion assessment of a leadfree four-terminal BaZr0.85Ti0.15S3/ CZTSSe tandem solar cell**

**Syed M. Hasnai[n](https://orcid.org/0000-0002-5102-3101) <sup>1</sup> , M. Amin Mir1, Muhammad WaqarAshraf1, Abid Iqbal2 , Ali S.Alzahrani2 & Syed Hashim Raza Bukhari2**

**A lead-free four-terminal tandem architecture is assessed by optically coupling a semi-transparent BaZr0.85Ti0.15S3 chalcogenide-perovskite top sub-cell to a Cu2ZnSn(S0.25Se0.75) <sup>4</sup> (CZTSSe) bottom sub-cell. The assessment includes a 33.93% idealized design target only as an upper bound because the assumed p-type, low-defect top absorber has not been demonstrated in a photovoltaic device. The device physics are evaluated with a one-dimensional drift-diffusion framework based on the coupled Poisson and electron/hole continuity equations. A finite-volume Python implementation using Scharfetter-Gummel fluxes was benchmarked against a fresh SCAPS 3.3.08 single-junction calculation, giving differences of 0.842 mV in open-circuit voltage, 0.049 mA cm−2 in short-circuit current density, and 0.056% point in fill factor; the J-V root-mean-square error was 0.169 mA cm−2. The tandem parameter set was anchored to measured BaZrS3 thin-film transport and defect ranges and to a recent high-performance CZTSSe device. Under the favorable n-type top-absorber boundary, optical/electrical co-optimization moves the BaZr0.85Ti0.15S3 thickness from 0.90 μm to 0.05 μm and gives 3.30% from the top cell plus 13.56% from the filtered bottom cell, for a 16.86% four-terminal efficiency. A 1200-sample material/contact uncertainty analysis at this thickness gives P5, median, and P95 efficiencies of 8.07%, 10.73%, and 15.49%, respectively. An additional 55-case direct SCAPS sweep over donor density, bulk defect density, minority-hole mobility, and trap capture cross section, together with maximum-power-point depth profiles, identifies defect-mediated recombination and minority-hole collection as the controlling top-cell constraints. The results show that the proposed absorber pair remains scientifically interesting, but its performance is controlled by minority-hole transport, sulfur-vacancy-related n-type doping, top-cell thickness, bottom-cell material quality, and contact resistance. Accordingly, 33.93% should be interpreted as a long-term material-quality ceiling rather than an experimentally credible near-term prediction.**

**Keywords** Lead-free tandem solar cell, Chalcogenide perovskite, BaZrS3 , Ti alloying, CZTSSe, SCAPS, Driftdiffusion, Uncertainty analysis

Photovoltaic efficiency is constrained by both thermodynamics and materials quality. For a single p-n junction, the detailed-balance framework links the usable voltage-current product to the absorber band gap and to unavoidable radiative losse[s1](#page-13-0),[2](#page-13-1) . Tandem cells reduce thermalization and transmission losses by dividing the solar spectrum between absorbers with complementary band gaps. The rapid progress of certified multijunction devices confirms the value of this approach, although many leading demonstrations still depend on silicon or lead-containing halide perovskites[3](#page-13-2) . A four-terminal (4T) stack is especially useful for emerging absorbers because the two sub-cells operate at independent maximum-power points and therefore do not require current matching[4](#page-13-3) .

Due to its thermal and chemical stability that is superior to many halide counterparts, chalcogenide perovskites have been considered as a viable lead-free absorber based on the ABX3 structure of the perovskite[5,](#page-13-4)[6](#page-13-5) One of the more conspicuous species is BaZrS3 . It is reported to be tolerant of ambient exposure, has a strong

.

<sup>1</sup>Department of Mathematics and Natural Sciences, Prince Mohammad Bin Fahd University, P. O. Box 1664, Al Khobar 31952, Saudi Arabia. 2Department of Computer Engineering, College of Computer Sciences and Information Technology, King Faisal University, Al-Ahsa 31982, Saudi Arabia. email: [shasnain@pmu.edu.sa;](mailto:shasnain@pmu.edu.sa) [aaiqbal@kfu.edu.sa](mailto:aaiqbal@kfu.edu.sa)

absorption near the visible band edge and an appropriate gap for the upper junction of a tandem, but not stand-alone cell<sup>7,8</sup>. The characteristics have made BaZrS<sub>3</sub> a chemically interesting material, although the maturity of the devices is still limited. Quality thin film samples have been produced and characterized optoelectronically, but not for full photovoltaic devices<sup>9</sup>. This distinction is a principal one of the current revision. The most pertinent experimental evidence also calls for a challenging transport scenario. The majority of the reported BaZrS<sub>3</sub> films are n-type with carrier densities of approximately  $10^{19}$ – $10^{20}$  cm<sup>-3</sup> and a Hall mobility of  $2.1$ – $13.7$  cm<sup>2</sup> V<sup>-1</sup> s<sup>-1</sup> and have an absorption coefficient  $> 10^5$  cm<sup>-1</sup> for photon energies  $> 1.97$  eV<sup>9</sup>. The low-temperature processing has led to ambipolar behavior in the field-effect device with calculated values for the electron and hole mobilities at 16.8 and  $2.6$  cm<sup>2</sup> V<sup>-1</sup> s<sup>-1</sup>, respectively, and the free-carrier density has been strongly modified by the sulfur-vacancy control<sup>10</sup>. The more recent measurements on sulfur deficient films correlate a change in behavior toward highly conductive n-type behavior with the defect density associated with sulfur-vacancies that ranges around  $10^{17}$ – $10^{21}$  cm<sup>-3</sup><sup>11</sup>. A p-type film, based on BaZrS<sub>3</sub> and has been reported<sup>12</sup>, but this do not imply a basic working BaZr<sub>0.85</sub>Ti<sub>0.15</sub>S<sub>3</sub> photovoltaic junction. Epitaxial-film investigations also emphasize defect sensitivity and growth sensitivity of the mobility and doping<sup>13</sup>.

The appeal of the introduction of Ti onto the Zr site is that one path is available to reduce the BaZrS<sub>3</sub> gap without changing the chalcogenide-perovskite chemistry<sup>14</sup>. Ti alloyed BaZrS<sub>3</sub>, band gap engineering and contact-layer selection have thus been studied by simulation of this device<sup>15–19</sup>. While these calculations prove useful for determining trends, the values for the headline efficiencies are sensitive to assumed conductivity type, bulk defect density, interface quality, and minority-carrier mobility. The design hypothesis for the present study is the material BaZr<sub>0.85</sub>Ti<sub>0.15</sub>S<sub>3</sub> which represents a material that has not been experimentally determined as an absorber in this study. Measured ranges of parent-BaZrS<sub>3</sub> are utilized directly as anchor data if there is no direct alloy data, and an uncertainty range is propagated, not masked or concealed.

Using earth abundant components, CZTSSe is a natural bottom-cell partner, due to its sulfur-selenium ratio, as it provides an adequate sulfur content for a low band gap and strong near-infrared absorption. There are also reasons why a baseline of a more-than-ideal fill factor (higher than 85%) is not defensible, however, from the kesterite literature. There are significant losses in open circuit-voltage and the fill-factor due to band tails, cation disorder, secondary phases, non-radiative recombination, and poor contacts<sup>20–22</sup>. The near 13% efficiency with interface reconstruction (interface passivation), efficiencies above 14% with certified multinary alloying, as well as detailed loss analysis revealing non-radiative recombination as a dominant loss mechanism, have also been demonstrated<sup>23–25</sup>. A thermal-decoupled selenization route recently yielded a 15.7% champion device (15.3% certified) with  $V_{oc} = 0.5821$  V,  $J_{oc} = 37.1$  mA cm<sup>-2</sup>, FF = 72.9%, and a reported bulk defect density of  $2.0 \times 10^{15}$  cm<sup>-3</sup><sup>26</sup>. These are the values used here as experimental anchoring for the filtered bottom sub-cell.

Numerical tandem studies have shown that kesterite can be paired with other thin-film absorbers in both two- and four-terminal arrangements<sup>27–31</sup>. The 4T geometry is advantageous at this stage because top-cell transparency and bottom-cell current can be optimized without imposing electrical current matching. It does not, however, eliminate the need for realistic optical loss, selective contacts, and resistance. A high top-cell voltage obtained from an ideal low-defect p-type absorber can coexist mathematically with a strong bottom-cell contribution, yet the result may remain physically remote from measured n-type films. A useful model must therefore show ideal and experimentally informed cases side by side.

The present study addresses that need through an experimentally informed modeling hierarchy. The tandem calculation is formulated with the one-dimensional Poisson-continuity equations used by established thin-film solar-cell simulators, and the independent Python implementation is benchmarked against SCAPS for a standard single-junction case. The exact FTO/ZnO/BaZr<sub>0.85</sub>Ti<sub>0.15</sub>S<sub>3</sub>/CuI/ITO // ITO/Zn(O, S)/CZTSSe/Mo stack is then evaluated using measured transport and defect anchors, explicit series and shunt resistance, thickness-dependent spectral filtering, and uncertainty analysis. This structure preserves the scientific value of the ideal 33.93% design target while testing how much of that target survives when current material evidence is imposed.

## Numerical methodology Governing equations

The device as a whole is rendered as a one dimensional problem of semiconductors in the normal direction. Poisson's equation is used to find the electrostatic potential and the steady-state continuity equations are used to evaluate the electron and hole populations. This is the equation family that is implemented in SCAPS and that has been used in existing thin-film device modelling<sup>32</sup>.

$$\frac{d}{dx} \left( \varepsilon \frac{d\psi}{dx} \right) = -q[p - n + N_D^+ - N_A^- + \frac{\rho_t}{q}]$$

$$\frac{dJ_n}{dx} = q(G - R), \quad \frac{dJ_p}{dx} = -q(G - R)$$

$$J_n = q\mu_n nE + qD_n \frac{dn}{dx}, \quad J_p = q\mu_p pE - qD_p \frac{dp}{dx}$$

In this equation,  $\psi$  is the electrostatic potential,  $\varepsilon$  is the permittivity,  $n$  and  $p$  are the densities of carriers,  $N_D^+$  and  $N_A^-$  are the densities of ionized dopants,  $\rho_t$  is the trapped charge density and  $G$  is the wavelength integrated photogeneration rate, and  $R$  is the net recombination rate. The independent Python solver uses a finite-volume method to discretize the equations and uses the Scharfetter-Gummel scheme<sup>33</sup> to calculate the fluxes of the carriers. The Shockley-Read-Hall recombination is taken into account by incorporating the trap occupancy and shockley read hall capture terms<sup>34</sup>. The radiative recombination is kept as specified, and the Auger recombination is omitted as it is not a high injection calculation, but a comparative thin film film screening calculation.

### Device architecture and band inputs

Figure 1 shows the exact 4T stack used throughout the revision. The semi-transparent top device is FTO/ZnO/BaZr<sub>0.85</sub>Ti<sub>0.15</sub>S<sub>3</sub>/CuI/ITO. It is separated optically from an ITO/Zn(O, S)/CZTSSe/Mo bottom device. The two terminal pairs are independent, so the total power is the sum of the top and bottom maximum-power densities divided by the original AM1.5G incident power. The architecture therefore couples the cells optically but not electrically.

Figure 2 gives the vacuum-referenced band-edge inputs used for contact selection. It is a parameter schematic, not an experimental ultraviolet-photoelectron-spectroscopy measurement and not a density-functional-theory result. The top panel shows the conduction- and valence-band offsets among FTO, ZnO, BaZr<sub>0.85</sub>Ti<sub>0.15</sub>S<sub>3</sub>, CuI, and ITO. The bottom panel shows the corresponding ITO/Zn(O, S)/CZTSSe/Mo alignment. These offsets define selective extraction in the transport calculation; the conductivity type and bulk defect scenarios are imposed separately in Table 2.

### Parameter hierarchy and material scenarios

Table 1 lists the fixed stack properties used in the calculations. The BaZr<sub>0.85</sub>Ti<sub>0.15</sub>S<sub>3</sub> thickness is varied from 0.03 to 0.90  $\mu\text{m}$  so that optical gain can be assessed against the minority-carrier transport penalty, while the bottom absorber remains 2.10  $\mu\text{m}$ . Transparent contacts and transport layers retain the band and dielectric inputs needed to reproduce the device definitions. These values are held constant when the absorber defect/contact scenarios are compared.

The absorber assumptions are separated into idealized, favorable experimentally informed, and defect-rich cases in Table 2. For the top absorber, the idealized p-type target uses  $N_A = 3 \times 10^{16} \text{ cm}^{-3}$  and  $N_t = 1 \times 10^{14} \text{ cm}^{-3}$  and defines only the theoretical upper-bound scenario. The favorable n-type boundary uses  $N_D = 4 \times 10^{18} \text{ cm}^{-3}$ ,  $N_t = 1 \times 10^{17} \text{ cm}^{-3}$ ,  $\mu_n = 13.7 \text{ cm}^2 \text{ V}^{-1} \text{ s}^{-1}$ , and  $\mu_p = 2.6 \text{ cm}^2 \text{ V}^{-1} \text{ s}^{-1}$ . The loss case increases  $N_D$  to  $1 \times 10^{19} \text{ cm}^{-3}$  and  $N_t$  to  $1 \times 10^{18} \text{ cm}^{-3}$ . These ranges are anchored to parent BaZrS<sub>3</sub> measurements<sup>9-11</sup> because equivalent transport data for the exact Ti-alloyed composition are not available. For CZTSSe, the champion-anchored case uses  $N_t = 2 \times 10^{15} \text{ cm}^{-3}$  and external resistance values selected to reproduce measured-like FF rather than an ideal 85% FF<sup>26</sup>.

### Optical coupling and four-terminal power

The incident spectrum is the ASTM G173 AM1.5G global-tilt spectrum normalized to 1000 W m<sup>-2</sup><sup>235</sup>. Top-cell transmission is evaluated wavelength by wavelength as  $T(\lambda) = 0.90 \exp[-\alpha(\lambda)d]$ , where  $d$  is the BaZr<sub>0.85</sub>Ti<sub>0.15</sub>S<sub>3</sub> thickness and  $\alpha$  follows a square-root absorption onset above the 1.66 eV model gap. The factor 0.90 represents transparent-contact/parasitic loss. The transmitted spectrum is not renormalized. Consequently, every bottom-cell power contribution is normalized to the same original 1000 W m<sup>-2</sup> incident power as the top cell.

For the converged 0.90  $\mu\text{m}$  filter, the bottom sub-cell is solved directly in SCAPS. Very thin top absorbers transmit a harder blue-rich spectrum that caused illumination-step convergence failure in the bottom-cell SCAPS calculation even after adaptive meshing and a finer illumination ramp. Those thin-filter bottom points

<span id="page-2-0"></span>![](_page_2_Diagram_26.jpeg)

Four-terminal configuration: the two sub-cells are optically coupled and electrically independent.

**Fig. 1.** Three-dimensional schematic of the revised four-terminal BaZr<sub>0.85</sub>Ti<sub>0.15</sub>S<sub>3</sub>/CZTSSe tandem architecture. The top and bottom sub-cells are optically coupled through the transparent rear contact and spacer but are connected to independent electrical terminals.

<span id="page-3-0"></span>![](_page_3_Figure_1.jpeg)

are therefore not presented as direct SCAPS solutions. They are obtained by wavelength-resolved absorbedphotocurrent and maximum-power scaling from the converged champion-anchored 0.90 μm bottom baseline while holding its *V*oc and FF fixed. This conservative hybrid treatment is stated in Fig. [5](#page-6-0) and in the Supplementary Information.

<span id="page-3-1"></span>

| Case                      | Doping (cm−3) |            | N t    |            |                             |                |                                           |
|---------------------------|---------------|------------|--------|------------|-----------------------------|----------------|-------------------------------------------|
|                           |               |            | (cm−3) | µ n / µ p  | Capture cross section (cm2) | R s            |                                           |
|                           |               |            |        |            |                             | / R sh (Ω cm2) | Interpretation                            |
| Top: ideal p-type         | N             | A = 3×1016 | 1×1014 | 8 / 6      | 1×10−17                     | 0.2 / 10,000   | Idealized upper-bound material state      |
| Top: favorable n-type     | N             | D = 4×1018 | 1×1017 | 13.7 / 2.6 | 1×10−15                     | 1.0 / 1000     | Generous parent-BaZrS3                    |
| Top: defect-rich n-type   | N             | D = 1×1019 | 1×1018 | 10 / 2.6   | 1×10−15                     | 1.5 / 500      | Conductive sulfur-vacancy loss boundary   |
| Bottom: ideal             | N             | A = 8×1015 | 5×1014 | 40 / 12    | 1×10−17                     | 0.5 / 5000     | Optimistic filtered-CZTSSe target         |
| Bottom: champion-anchored | N             | A = 1×1016 | 2×1015 | 40 / 12    | 3×10−16                     | 1.8 / 662      | Defect and FF anchor from recent champion |
| Bottom: defect-rich       | N             | A = 1×1016 | 1×1017 | 20 / 5     | 1×10−15                     | 2.5 / 300      | Upper requested defect-density boundary   |

**Table 2**. Absorber, defect, mobility, and lumped-resistance scenarios used to separate ideal targets from experimentally informed boundaries.

<span id="page-3-2"></span>

| Sub-cell | Layer            | Role                      | Thickness (µm) | Eg        |               |                    |                 |
|----------|------------------|---------------------------|----------------|-----------|---------------|--------------------|-----------------|
|          |                  |                           |                | / WF (eV) | Affinity (eV) | Baseline doping    |                 |
| Top      | FTO              | Front TCO                 | 0.05           | 3.50      | 4.00          | N                  | D = 1×1019 cm−3 |
| Top      | ZnO              | Electron-selective layer  | 0.04           | 3.30      | 4.25          | N                  | D = 5×1017 cm−3 |
| Top      | BaZr0.85Ti0.15S3 | Absorber                  | 0.03–0.90      | 1.66      | 4.05          | Scenario dependent |                 |
| Top      | CuI              | Hole-selective layer      | 0.04           | 3.10      | 2.15          | N                  | A = 1×1018 cm−3 |
| Top      | ITO              | Transparent rear contact  | 0.08           | 3.60      | 4.70          | N                  | D = 1×1019 cm−3 |
| Bottom   | ITO              | Transparent front contact | 0.08           | 3.60      | 4.70          | N                  | D = 1×1019 cm−3 |
| Bottom   | Zn(O, S)         | Electron-selective buffer | 0.05           | 3.40      | 4.15          | N                  | D = 1×1017 cm−3 |
| Bottom   | CZTSSe           | Absorber                  | 2.10           | 1.08      | 4.20          | N                  | A = 1×1016 cm−3 |
| Bottom   | Mo               | Rear contact              | 0.50           | WF=5.00   |               | Metal contact      |                 |

**Table 1**. Fixed layer and band-input parameters used in the revised four-terminal stack.

**Fig. 2**. Vacuum-referenced band-edge inputs for (**a**) the top and (**b**) the bottom sub-cell. Blue and red lines denote conduction- and valence-band edges, respectively; the Mo line is its work function. Values are literature-calibrated model inputs rather than newly measured or first-principles-derived quantities.

### Solver implementation and benchmark

The revised tandem cases were run in SCAPS 3.3.08 using the layer definitions and spectra described above. In parallel, the in-house Python code was rebuilt as a self-consistent finite-volume Poisson/electron-continuity/hole-continuity solver. Rather than claiming correctness from equation similarity alone, the Python solver was tested against a fresh SCAPS calculation of the distributed simple p-n reference device under its supplied AM1.5G generation profile. The comparison uses the same geometry, material constants, contacts, and illumination.

Table 3 summarizes the numerical implementation and validation checks. The benchmark gives  $V_{oc} = 0.73958 \text{ V}$ ,  $J_{sc} = 35.863 \text{ mA cm}^{-2}$ , and  $FF = 82.182\%$  in SCAPS, compared with  $0.74042 \text{ V}$ ,  $35.913 \text{ mA cm}^{-2}$ , and  $82.238\%$  in Python. Across  $0-V_{oc}$ , the J-V RMSE is  $0.169 \text{ mA cm}^{-2}$ , or  $0.472\%$  of the SCAPS  $J_{sc}$ . The interior current-conservation error remains  $0.340\%$  through the final common grid point below the SCAPS open-circuit voltage ( $0.72 \text{ V}$ ) and rises to  $3.57\%$  at  $0.78 \text{ V}$ , above both extracted  $V_{oc}$  values, as documented in Supplementary Figure S4. The full overlay, residual, and setup are provided as Supplementary Figure S1 and Supplementary Table S1.

### Resistance sensitivity and uncertainty

External lumped resistance is applied to the intrinsic current-voltage curve as  $V_{term} = V_{int} - J_{term} R_s$  and  $J_{term} = J_{int} - V_{int}/R_{sh}$ , with consistent area-normalized units. The favorable  $50 \text{ nm}$  case uses top  $R_s = 1.0 \text{ } \Omega \text{ cm}^2$  and  $R_{sh} = 1000 \text{ } \Omega \text{ cm}^2$  and bottom  $R_s = 1.8 \text{ } \Omega \text{ cm}^2$  and  $R_{sh} = 662 \text{ } \Omega \text{ cm}^2$ . Sensitivity grids vary top  $R_s$  from  $0.3$  to  $2.0 \text{ } \Omega \text{ cm}^2$ , top  $R_{sh}$  from  $500$  to  $5000 \text{ } \Omega \text{ cm}^2$ , bottom  $R_s$  from  $1.0$  to  $3.0 \text{ } \Omega \text{ cm}^2$ , and bottom  $R_{sh}$  from  $300$  to  $1500 \text{ } \Omega \text{ cm}^2$ .

Two deterministic 1200-sample uncertainty analyses were performed. The fixed-thickness analysis holds  $d=0.05 \text{ } \mu\text{m}$  and samples continuously between the favorable and defect-rich top/bottom J-V boundaries while sampling the resistance ranges above. The broader design-space analysis also samples  $d$  from  $0.03$  to  $0.20 \text{ } \mu\text{m}$ . A fixed random seed is used for reproducibility. Percentiles are reported rather than a symmetric standard deviation because the efficiency distribution is non-Gaussian and bounded by strongly nonlinear recombination and shunt losses.

### Direct SCAPS robustness sweeps and depth profiles

To test whether the favorable  $50 \text{ nm}$  operating point is an isolated parameter choice, 55 additional top-cell cases were solved directly in SCAPS 3.3.08. Forty-two cases form a  $7 \times 6$  grid spanning donor density  $N_p = 1 \times 10^{17} - 1 \times 10^{20} \text{ cm}^{-3}$  and bulk defect density  $N_l = 1 \times 10^{14} - 1 \times 10^{19} \text{ cm}^{-3}$ . Seven further cases vary the minority-hole mobility from  $0.2$  to  $20 \text{ cm}^2 \text{ V}^{-1} \text{ s}^{-1}$ , and six cases vary the electron/hole trap-capture cross section from  $1 \times 10^{-18}$  to  $1 \times 10^{-13} \text{ cm}^2$ . The layer geometry, filtered optical generation, band inputs, and all parameters not named in a sweep are held fixed. Each displayed metric is extracted from an independently converged SCAPS J-V curve and then corrected with the same top-cell  $R_s = 1.0 \text{ } \Omega \text{ cm}^2$  and  $R_{sh} = 1000 \text{ } \Omega \text{ cm}^2$  used for the favorable boundary; no hand-shaped response curve is used<sup>9-11,32,34</sup>.

Position-resolved SCAPS outputs were also exported at the maximum-power point for the favorable  $50 \text{ nm}$  n-type top cell and for the champion-anchored bottom cell under the directly converged  $900 \text{ nm}$  filtered spectrum. The exports contain the conduction and valence bands, electron and hole quasi-Fermi levels, photogeneration, net recombination, carrier densities, and total current density at every mesh position. The top and bottom maximum-power voltages are  $1.148$  and  $0.499 \text{ V}$ , respectively. The total-current spreads across the mesh are  $0.0187$  and  $0.0374 \text{ mA cm}^{-2}$ , providing an internal current-continuity check on the converged profiles. These depth data diagnose the simulated transport physics; they are not presented as experimental band-profile measurements.

### Results Spectral partitioning

Optical trade-off is set in Fig. 3, which is in control of the entire tandem. With the assumed  $10\%$  loss of the transparent contact,  $752.95 \text{ W m}^{-2}$  of this original spectrum passes through a  $50 \text{ nm}$  top absorber compared with  $432.68 \text{ W m}^{-2}$  through a  $900 \text{ nm}$  absorber. The thicker film is more efficient for absorbing short-wavelength power, but this is only beneficial if the minority carriers are able to get close to the contacts. The quantity that is limiting under n-type transport (measured transport) is the electrical collection length and so, where the n-type transport is measured, absorption in a thick layer is not effectively useful for top cell current.

<span id="page-4-0"></span>

| Control                | Implementation                                                     | Reported check                                                                                             |
|------------------------|--------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------|
| Device equations       | 1D Poisson plus steady electron/hole continuity; SRH recombination | Same equation family in SCAPS and Python                                                                   |
| Spatial discretization | Finite volume with Scharfetter-Gummel carrier fluxes               | Interior current error $0.340\%$ through $0.72 \text{ V}$ ; $3.57\%$ at $0.78 \text{ V}$ above $V_{oc}$    |
| Illumination           | ASTM G173 AM1.5G, $1000 \text{ W m}^{-2}$                          | No spectrum renormalization after top filtering                                                            |
| 4T output              | Independent top and bottom maximum-power points                    | $PCE_{4T} = (P_{\max, top} + P_{\max, bottom})/100 \text{ mW cm}^{-2}$                                     |
| Python-SCAPS benchmark | Distributed SCAPS simple p-n reference case                        | $\Delta V_{oc} 0.842 \text{ mV}$ ; $\Delta J_{sc} 0.049 \text{ mA cm}^{-2}$ ; $\Delta FF 0.056 \text{ pp}$ |
| J-V benchmark error    | $0-V_{oc}$ curve comparison                                        | RMSE $0.169 \text{ mA cm}^{-2}$ ( $0.472\%$ of $J_{sc}$ )                                                  |
| Uncertainty            | 1200 deterministic samples; fixed and variable thickness           | $P_5/\text{median}/P_{95}$ reported                                                                        |

**Table 3.** Numerical, optical, and validation controls used in the analysis.

<span id="page-5-0"></span>![](_page_5_Figure_12.jpeg)

**Fig. 3.** Thickness-dependent spectral partitioning. (a) Modeled top-cell transmittance for 50 and 900 nm BaZr<sub>0.85</sub>Ti<sub>0.15</sub>S<sub>3</sub> absorbers; the dashed line marks the 1.66 eV absorption edge. (b) ASTM G173 AM1.5G incident spectrum and spectra transmitted to the bottom cell. Total transmitted powers are 752.95 and 432.68 W m<sup>-2</sup>, respectively; the plotted range is 280–1350 nm, while the power integration uses the full spectrum.

<span id="page-5-1"></span>![](_page_5_Figure_14.jpeg)

**Fig. 4.** Resistance-corrected SCAPS J-V comparisons. (a) Idealized p-type, favorable n-type, and defect-rich n-type BaZr<sub>0.85</sub>Ti<sub>0.15</sub>S<sub>3</sub> top-cell cases. The n-type curves use a 50 nm absorber. (b) Optimistic, champion-anchored, and defect-rich CZTSSe bottom-cell cases under the converged spectrum transmitted through a 900 nm top absorber. Legends are outside the data regions.

### Current-voltage comparison

The direct current-voltage comparisons in Fig. 4 explain why the idealized 33.93% result cannot serve as the sole performance forecast. The ideal p-type top target retains a high current density and voltage because its low trap density, favorable minority transport, and large shunt resistance suppress recombination and leakage. By contrast, the 50 nm favorable n-type boundary produces only 3.30% and the defect-rich 50 nm top produces 0.63%. At 0.90 µm, the favorable n-type top falls to 0.016% after resistance loss, confirming that simply making the top absorber optically thick is counterproductive when minority holes must cross a heavily n-type, defect-rich film.

In the filtered bottom cell, the ideal case gives 9.94% under the 900 nm top-filter spectrum, while the champion-anchored case gives 7.66% with  $V_{oc}^c = 0.620$  V,  $J_{oc}^c = 18.27$  mA cm<sup>-2</sup>, and FF = 67.67%. The defect-rich bottom case falls to about 3.1%. The champion-anchored FF remains slightly below the reported stand-alone

champion value because the external resistance is applied to a different, spectrally filtered operating condition. This comparison demonstrates how an 85.7% ideal bottom-cell fill factor narrows under a measured-device anchor and a filtered operating spectrum.

### Thickness optimization and coupled power balance

Figure 5a shows that the favorable n-type top-cell efficiency rises from 2.00% at 30 nm to 4.54% at 100 nm and then falls rapidly as recombination and shunt loss dominate. The defect-rich top remains below 0.7% across the useful thin-film range. Simultaneously, transmitted optical power decreases monotonically with thickness. The top-only optimum is therefore not the tandem optimum: the 4T stack benefits when a small sacrifice in top-cell output releases substantially more power to CZTSSe.

The coupled balance in Fig. 5b has its maximum at 50 nm. With this thickness the favorable n-type top will be responsible for 3.304%, the champion-anchored bottom will be responsible for 13.559% and the total for 16.863%. There is little difference between the total at 50 and 75 nm indicating that the optimum is wide, rather than being a distinct numerical range. The electrical output at the top, optical output at the bottom and total output decreasing above 0.10  $\mu\text{m}$  and taking the value of 7.68% at 0.90  $\mu\text{m}$ . These two effects are directly cross-over with each other: Optically thick top film is preferred, while the transport, based on the experiments, is proposed for the thin collecting junction.

### Series and shunt resistance sensitivity

The resistance assumptions become easily seen in Fig. 6 as opposed to being unreported fitting terms. At a given shunt resistance, variations in series resistance are moderately (but knowingly) significant as the favorable top current is small and the series shunt device valleys most of the tandem power. The shunt resistance dominates with regard to increasing the total, especially for the top sub-cell: when the top  $R_{sh}$  is increased from 500 to 5000  $\Omega\text{ cm}^2$ , the total increases by  $>2\%$  for some of the bottom-cell resistances. The entire range of resistance is from 14.48% to 18.62% (including every combination of the resistance) and the favorably designed 50 nm range is from 14.97% to 18.22% (based on the two slices plotted).

### Uncertainty and revised performance claim

The 1200-sample fixed-thickness distribution shown in Fig. 7a is broad and to the right.  $P_5$ , median, and  $P_{95}$  are 8.07%, 10.73%, and 15.49%, respectively. The broader design-space analysis, which also varies thickness from 0.03 to 0.20  $\mu\text{m}$ , gives 6.63%, 10.04%, and 14.63%. These ranges are not confidence intervals on an experiment, they are set up sensitivity intervals within the material/contact assumptions referred to above. The aim of these are to illustrate the strong dependence of the result on unresolved alloy transport, the top-cell defect density, the bulk quality and resistance of CZTSSe. In Fig. 7b the key claims have been put on a one-dimensional scale. The original 33.93% value is illustrated with an idealized upper bound target value. The Best Case (based on experiment) is n-type 16.86%, and the Uncertainty Median is 10.73%. The revision lies in the middle (central), value of this gap. Though the meaning of the absorber pairing remains unchanged, it does alter the accompanying science statement from a near-term prediction of 34% to a materials-development goal with numbers.

<span id="page-6-0"></span>![](_page_6_Figure_23.jpeg)

**Fig. 5.** Top-absorber thickness effects. (a) Favorable and defect-rich n-type top-cell PCE together with power transmitted to the bottom cell. (b) Favorable top, champion-anchored bottom, and total 4T PCE. The bottom values for thin filters use wavelength-resolved absorbed-photocurrent/ $P_{\max}$  scaling from the converged 900 nm SCAPS baseline while holding bottom  $V_{oc}$  and FF fixed; they are not labeled as direct thin-spectrum SCAPS solutions.

<span id="page-7-0"></span>![](_page_7_Figure_13.jpeg)

**Fig. 6.** Four-terminal PCE sensitivity to explicit lumped resistance at the 50 nm favorable n-type optimum. (a) Series-resistance grid at fixed top/bottom  $R_{sh} = 1000/662 \Omega \text{ cm}^2$ . (b) Shunt-resistance grid at fixed top/bottom  $R_s = 1.0/1.8 \Omega \text{ cm}^2$ . Cell values and color-bar limits are data-driven.

<span id="page-7-1"></span>![](_page_7_Figure_15.jpeg)

**Fig. 7.** Uncertainty and scenario comparison. (a) Distribution of 1200 fixed-thickness material/contact samples with  $P_5$ , median, and  $P_{95}$  markers. (b) Original idealized 33.93% upper-bound target, favorable n-type case, and uncertainty median with the  $P_5$ - $P_{95}$  interval.

### Direct material-quality response maps

The 42-case direct SCAPS grid in Fig. 8 resolves the favorable top-cell point into a two-parameter material-quality landscape. Across  $N_D = 1 \times 10^{17} - 1 \times 10^{20} \text{ cm}^{-3}$  and  $N_t = 1 \times 10^{14} - 1 \times 10^{19} \text{ cm}^{-3}$ , the resistance-corrected  $V_{oc}$ ,  $J_{sc}$ , FF, and PCE span 0.79–1.30 V, 0.83–5.23 mA  $\text{cm}^{-2}$ , 19.5–74.1%, and 0.16–5.03%, respectively. The experimentally informed anchor at  $N_D = 4 \times 10^{18} \text{ cm}^{-3}$  and  $N_t = 1 \times 10^{17} \text{ cm}^{-3}$  gives  $V_{oc} = 1.24 \text{ V}$ ,  $J_{sc} = 4.26 \text{ mA cm}^{-2}$ , FF = 62.3%, and PCE = 3.30%, consistent with the favorable curve used in Figs. 4, 5, 6 and 7.

The map clarifies that donor density and defect density do not act interchangeably. At  $N_t \leq 1 \times 10^{15} \text{ cm}^{-3}$ , increased donor density can preserve voltage and fill factor, and the PCE approaches 5%. Once  $N_t$  reaches  $1 \times 10^{18} - 1 \times 10^{19} \text{ cm}^{-3}$ , however, the gain from stronger n-type doping is overwhelmed by trap-assisted recombination; the most defective row remains below 0.60% throughout the doping range. The dashed region marks the parent-film carrier/defect space represented by available  $\text{BaZrS}_3$  measurements<sup>9–13</sup>. Its width is a reminder that the exact Ti-alloyed absorber cannot yet be assigned a single experimentally verified point.

<span id="page-8-0"></span>![](_page_8_Figure_11.jpeg)

**Fig. 8.** Direct SCAPS material-quality maps for the resistance-corrected 50 nm n-type BaZr<sub>0.85</sub>Ti<sub>0.15</sub>S<sub>3</sub> top cell. **(a)** Open-circuit voltage, **(b)** short-circuit current density, **(c)** fill factor, and **(d)** top-cell PCE as functions of donor density and bulk defect density. The star identifies the favorable boundary ( $N_D = 4 \times 10^{18} \text{ cm}^{-3}$ ,  $N_t = 1 \times 10^{17} \text{ cm}^{-3}$ ); the dashed outline marks the parent-film measured/defect range represented in the grid ( $N_D = 1 \times 10^{19}$  to  $1 \times 10^{20} \text{ cm}^{-3}$  and  $N_t = 1 \times 10^{17}$  to  $1 \times 10^{19} \text{ cm}^{-3}$ ). Every displayed cell is an independent converged SCAPS J-V calculation; the numerical values are not interpolated.

### Ranked sensitivity and design-space distributions

Figure 9 breaks the variables into the two 1200-sample ensembles instead of assuming that all the uncertainty sources have the same influence. Bottom-cell material degradation is the most monotonic negative correlation with 4T PCE (Spearman  $\rho = -0.90$ ) of all the measured parameters; top shunt resistance ( $\rho = +0.28$ ) and top-cell material degradation ( $\rho = -0.25$ ) follow. If thickness variation is permitted, the quality of the bottom cell dominates ( $\rho = -0.79$ ), but the thickness of the top cell ( $\rho = -0.36$ ) and the degradation of the top material ( $\rho = -0.35$ ) are much more alike and are secondary parameters. The other resistance components remain not so strong over the sampled ranges due to the conditions because the bottom cell provides most of the favorable tandem power. The exceedance curves in Fig. 9c still display the complete skewed distribution and the box-plot distribution in Fig. 9d appears systematically shifted downward and narrowed to 200 nm. These rank coefficients do not necessarily reflect immutable properties of the materials, and they are not causal, they merely represent this explicitly defined model space<sup>31</sup>. They are only useful for diagnosis, but the good indication of 16.86% occurs only when top collection, bottom cell defect quality and shunt control are all close to their good end.

### Depth-resolved operation at maximum power

The direct SCAPS profiles in Fig. 10 connect the terminal J-V metrics to the internal device solution. At the favorable top-cell maximum-power voltage of 1.148 V, the ZnO/BaZr<sub>0.85</sub>Ti<sub>0.15</sub>S<sub>3</sub>/CuI band discontinuities preserve separate electron and hole quasi-Fermi levels across the 50 nm absorber. Photogeneration is concentrated in BaZr<sub>0.85</sub>Ti<sub>0.15</sub>S<sub>3</sub>, whereas net recombination rises sharply at the illuminated edge of the absorber

<span id="page-9-0"></span>![](_page_9_Figure_12.jpeg)

**Fig. 9.** Sensitivity structure of the uncertainty ensembles. Spearman rank correlations with 4T PCE for (a) the fixed 50 nm analysis and (b) the thickness-varying design space. (c) Probability-of-exceedance curves for the two 1200-sample efficiency distributions. (d) Thickness-resolved design-space PCE box plots. Correlations describe the stated sampling design and should not be interpreted as experimental causal coefficients.

and remains substantial through the active layer. This spatial behavior is consistent with the strong defect and capture-cross-section sensitivities rather than with a resistance-only explanation for the low top-cell current.

For the champion-anchored CZTSSe baseline under the directly converged 900 nm filtered spectrum, the maximum-power voltage is 0.499 V. The generation rate decays gradually through the 2.10  $\mu\text{m}$  absorber, while the broad recombination profile reflects collection through a much thicker junction. The total-current spreads of only  $0.0187 \text{ mA cm}^{-2}$  in the top cell and  $0.0374 \text{ mA cm}^{-2}$  in the bottom cell confirm that the displayed profiles correspond to converged, nearly current-continuous operating points. The energy ordinate is the internal SCAPS reference and must not be confused with the vacuum-referenced input diagram in Fig. 2.

### Minority mobility and trap-capture kinetics

The direct parameter sweeps in Fig. 11 separate minority-hole transport from trap-capture kinetics at the favorable 50 nm geometry. Increasing hole mobility from  $0.2$  to  $2.6 \text{ cm}^2 \text{ V}^{-1} \text{ s}^{-1}$  raises the resistance-corrected PCE from 0.96% to 3.30%, mainly through higher  $J_{\text{sc}}$  and FF; increasing mobility further to  $20 \text{ cm}^2 \text{ V}^{-1} \text{ s}^{-1}$  produces a smaller additional gain to 4.30%.  $V_{\text{oc}}$  changes by only about 16 mV over the full mobility range. The saturation indicates that mobility improvement alone cannot recover the ideal top-cell output once recombination and contact losses remain fixed.

The capture-cross-section sweep is more severe. At  $\sigma = 1 \times 10^{-18} \text{ cm}^2$ , the top-cell PCE is 4.99%, whereas the baseline  $1 \times 10^{-15} \text{ cm}^2$  case gives 3.30% and  $\sigma = 1 \times 10^{-13} \text{ cm}^2$  reduces the result to 0.21%. Over the same range,  $V_{\text{oc}}$  falls from about 1.30 to 0.84 V,  $J_{\text{sc}}$  from 5.23 to 0.97 mA  $\text{cm}^{-2}$ , and FF from 73.5 to 25.4%. This response follows the expected influence of capture kinetics on Shockley-Read-Hall recombination<sup>34</sup>, but the exact Ti-alloyed trap cross sections are not measured. The sweep therefore defines a measurement priority and a bounded design response, not a fitted experimental parameter.

<span id="page-10-0"></span>![](_page_10_Figure_10.jpeg)

**Fig. 10.** Direct SCAPS depth profiles at the maximum-power point. (a) Conduction band, valence band, and electron/hole quasi-Fermi levels for the favorable 50 nm top cell at 1.148 V; (b) corresponding generation and net recombination rates. (c) Energy and quasi-Fermi-level profiles for the champion-anchored bottom baseline under the converged 900 nm filtered spectrum at 0.499 V; (d) corresponding generation and recombination rates. Shaded regions identify the simulated layers. The energy ordinate uses the internal SCAPS reference.

## Discussion

The revised calculation changes the interpretation of the proposed tandem in a physically meaningful way. Figure 1 defines a sensible 4T optical architecture, and Fig. 2 shows that selective contacts can be chosen at the band-alignment level. Neither fact guarantees a high-efficiency device. Once the measured n-type character of  $\text{BaZrS}_3$  is introduced, the  $\text{CuI}/\text{BaZr}_{0.85}\text{Ti}_{0.15}\text{S}_3$  side acts as the hole-selective junction boundary and minority holes must be collected through a material whose measured hole mobility is much lower than its electron mobility. This is why the ideal p-type top-cell curve in Fig. 4 and the measured-boundary n-type curves differ by an order of magnitude in power.

This transport asymmetry has as an immediate consequence the thickness result. Thin films of the n-type  $\text{BaZrS}_3$  have a sufficiently high absorption coefficient to absorb a significant fraction of the high energy photons<sup>8,9</sup> and with a 0.90  $\mu\text{m}$  absorptive film, there is a long minority-carrier path that accentuates and increases the bulk/trap-assisted loss. The Fig. 3 thus cannot be considered an optical plot – it establishes the electrical compromising as quantified in the Fig. 5. The predicted tandem plateau at 50–75 nm presents a dilemma, since demanding thickness uniformity, suppression of pinholes and formation of conformal contact in this plateau range. If this absorber has shunting defects, it would tend to go toward low  $R_{\text{sh}}$  region of Fig. 6 and significantly reduce the benefit it gives. The bottom-cell behavior is more mature, but is not ideal. With a stand alone kesterite device,  $J_{\text{sc}}$  of more than  $37 \text{ mA cm}^{-2}$  and FF of almost 73% have been achieved in the recent result of 15.7%<sup>26</sup>. This means the spectral filtering necessarily decreases its current in the tandem. The sub-cells of the model under the top spectrum of 50 nm allocate the 13.56% to the champion-anchored bottom sub-cell which is near, but lower than the stand-alone champion. What this is reasonable about is that the voltage and FF measured must be maintained through the transparent coupling and the front ITO/Zn(O, S) stack. The bottom contribution would

<span id="page-11-0"></span>![](_page_11_Figure_10.jpeg)

**Fig. 11.** Direct SCAPS sensitivity of the favorable 50 nm n-type top cell. Hole-mobility dependence of (a)  $V_{oc}$  and  $J_{sc}$  and (b) FF and PCE. Trap-capture-cross-section dependence of (c)  $V_{oc}$  and  $J_{sc}$  and (d) FF and PCE. All other material, optical, and resistance inputs are held fixed at the favorable boundary. Legends are outside the data regions.

be reduced due to additional reflection, free-carrier absorption, or sputter damage - these are not explicitly included and are incorporated in the optimistic bias.

Resistance and/or uncertainty knits these figures together into one “credibility test. The favorable point indicated in the Fig. 5 is not a resistance free maximum, as it already includes a maximum of  $\text{top } R_s/R_{sh} = 1.0/1000 \Omega \text{ cm}^2$  and bottom  $R_s/R_{sh} = 1.8/662 \Omega \text{ cm}^2$ . Figure 6 then queries how much the result changes when those terms change. Figure 7 is more granular – it adjusts the depth of severity of materials being lost and brings them together. Many combinations come with a more shabby n-type top absorber and a champion-out-of-range bottom cell which pulls the median of 10.73% well below the favorable of 16.86%. Giving the percentile range dampens the positive point and avoids its being confused as a prediction. This interpretation is corroborated by the direct response surface shown in Fig. 8 that considers not three named scenarios, but a set of 42 solved material states. Only a large plateau at a low (near 5%) defect density is observed with the map so that the broad plateau around 5% top-cell PCE occurs at a defect density below  $\sim 10^{15}\text{-}10^{16} \text{ cm}^{-3}$ . This situation is much cleaner than the favorable parent-film boundary for which the tandem result was 16.86%. As measured sulfur deficient defect density, the more donors one puts in, the more recombination one sees and the less the donor concentration can compensate. Therefore, the most effective target is not only the level of doping but, also, control of the density of donors, of active traps and of minority-carrier collection<sup>9-13</sup>.

The bottom-cell anchor is still important, as most of the novelty is with the chalcogenide-perovskite top cell in Fig. 9 also shows. This is because the filtered CZTSSe junction provides approximately four-fifths of the beneficial overall power in both uncertainty ensembles and is most highly ranked in each. Thus, the tandem inherits the known problem of the large bulk and interface recombination velocities of kesterite<sup>20-26</sup>. Merely improvement of the top cell (without maintaining the champion-like CZTSSe voltage and fill factor) would not bring the complete device towards the ideal limit. The box plots, on the other hand, illustrate the inability to save a bad bottom cell by increasing top thickness; this increases minority-hole collection and decreases transmitted power. These statistical trends are taken up in the depth profiles and direct onefactor sweeps (Figs.

10 and 11), which provide a mechanistic interpretation. An analysis of the top-cell band and quasi-Fermi-level profiles suggests that selective extraction at the selected contacts is possible, but the corresponding generation/recombination profile indicates that it is not enough to have a favorable band alignment to ensure that losses in the absorber are suppressed. The Crops which control the hole mobility provide a very significant increase with the hole mobility and it saturates upon further increase of the hole mobility, and the trap-capture cross section makes a simultaneous decrease of voltage and current and fill factor. These signatures are similar to what is found in the coupled continuity equations and SRH kinetics<sup>32–34</sup>. They do not specify the specific microscopic defect, but provide some explanation as to the necessity of mobility, lifetime, and capture measurements prior to a tighter prediction that is viola-tile.

The potential is still there for the ideal value of 33.93% to exist but is limited in scope. It indicates what the architecture can approach once a low-defect p-type  $\text{BaZr}_{0.85}\text{Ti}_{0.15}\text{S}_3$  absorber with good minority carrier transport and highly-selective contacts is available and when the filtered CZTSSe device maintains almost ideal FF values. The ideal tandem efficiency of an independent SCAPS with a selected SCAPS gap is mathematically compatible with the selected gap, and there is a high sensitivity to ideal contact and material assumptions, since an ideal-material sensitivity point of 37.02% is reached. Both values demonstrate the fact that it is a measure that current films cannot achieve. That is, the revised abstract, Table 4; Fig. 7 and conclusion are all consistent using the phrase ‘idealized upper-bound target’. The solver benchmark solves another one: numbers are right or not? Results from the standard p-n case demonstrate that the finite-volume discretization, carrier flux formulation, nonlinear solution and current extraction are essentially equivalent to a peer-reviewed simulator and that they were used in an agreement. Does not verify correctness of all the uncertain parameters in the tandem. That’s a difference. Validation adds control in both the numbing (mathematical) implementation and on experimental anchoring and uncertainty adds control on credibility of the inputs. They are necessary both and neither of them can replace the other.

Several limitations remain. First, no complete  $\text{BaZr}_{0.85}\text{Ti}_{0.15}\text{S}_3$  photovoltaic device exists against which the top-cell model can be calibrated. Parent- $\text{BaZrS}_3$  measurements are therefore proxies, and Ti alloying may alter mobility, defect energetics, absorption, and interface chemistry. Second, interface defect distributions are represented through effective bulk/contact scenarios rather than independently measured energy-resolved interface states. Third, the thin-filter bottom-cell points use absorbed-photocurrent scaling from a converged SCAPS baseline because direct SCAPS convergence was not obtained for the hardest filtered spectra; they should be verified with an alternative robust optoelectronic solver. Fourth, the optical model does not include coherent thin-film interference, textured scattering, or angle dependence. Fifth, the rank correlations in Fig. 9 depend on the selected parameter bounds and should not be transferred unchanged to a fabricated device. Finally, temperature, degradation, and process-induced contact damage are outside the present scope.

These limitations define useful next experiments. The highest priority is not simply to fabricate a thick  $\text{BaZr}_{0.85}\text{Ti}_{0.15}\text{S}_3$  layer; it is to determine conductivity type, minority-hole mobility/lifetime, active defect density, capture kinetics, and junction selectivity in 30–100 nm films. Hall and field-effect measurements should be paired with time-resolved photoluminescence, transient photoconductivity, and temperature-dependent admittance or deep-level spectroscopy, while ultraviolet photoelectron spectroscopy can test the band-edge assumptions in Fig. 2. Figures 8 and 11 provide quantitative ranges against which those measurements can be compared. On the tandem side, direct measurement of the transmitted spectrum and a filtered CZTSSe J-V curve would test the optical scaling used in Fig. 5 and the bottom-cell sensitivity ranked in Fig. 9. Only after those data exist would it be reasonable to narrow the uncertainty interval or promote the ideal upper bound toward a predictive claim.

Table 4 consolidates the revised performance hierarchy. It prevents a high ideal-material point from being compared directly with experimentally informed and uncertainty-weighted results without qualification.

Table 5 places the performance hierarchy against the experimental and modeling literature. The study contributes a validated and uncertainty-aware device-design assessment with explicit separation between idealized and experimentally anchored cases.

## Conclusions

This study evaluates a lead-free  $\text{BaZr}_{0.85}\text{Ti}_{0.15}\text{S}_3$ /CZTSSe four-terminal tandem through a conservative and testable modeling hierarchy based on the coupled one-dimensional Poisson and electron/hole continuity equations. The

<span id="page-12-0"></span>

| Scenario                                  | Top PCE (%) | Bottom PCE (%) | 4T result (%)                               | Interpretation                                                          |
|-------------------------------------------|-------------|----------------|---------------------------------------------|-------------------------------------------------------------------------|
| Original idealized target                 | 22.05       | 11.88          | 33.93                                       | Retained only as an ideal upper bound                                   |
| Independent ideal SCAPS sensitivity point | 27.07       | 9.94           | 37.02                                       | Shows sensitivity to ideal p-type/contact assumptions; not a prediction |
| Favorable n-type, $d=0.05 \mu\text{m}$    | 3.30        | 13.56          | 16.86                                       | Experimentally informed favorable boundary                              |
| Fixed-thickness uncertainty               | -           | -              | $P_5$ 8.07; median 10.73;<br>$P_{95}$ 15.49 | 1200 material/contact samples                                           |
| Design-space uncertainty                  | -           | -              | $P_5$ 6.63; median 10.04;<br>$P_{95}$ 14.63 | Also varies top thickness from 0.03 to 0.20 $\mu\text{m}$               |

**Table 4.** Revised performance hierarchy. All bottom and total contributions are normalized to the original one-sun input; the independent ideal SCAPS point is a sensitivity result rather than the revised headline prediction.

<span id="page-13-7"></span>

| Evidence                                | What it establishes                                                           | Use in this study                                                | References |
|-----------------------------------------|-------------------------------------------------------------------------------|------------------------------------------------------------------|------------|
| Measured BaZrS <sub>3</sub> films       | Commonly n-type; mobility and defect ranges are process dependent             | Anchors favorable and defect-rich top cases                      | 9–13       |
| Ti-alloyed/numerical BaZrS <sub>3</sub> | Band-gap tunability and device sensitivity                                    | Supports composition choice, not experimental device performance | 14–19      |
| High-performance CZTSSe                 | Measured FF near 70–75% and $N_i$ near $10^{15}$ - $10^{17}$ cm <sup>-3</sup> | Anchors bottom defect and resistance cases                       | 20–26      |
| 4T tandem modeling                      | Independent maximum-power operation and spectral partitioning                 | Supports the 4T calculation convention                           | 27–31      |
| This work                               | Numerical validation plus experimental anchoring changes the main claim       | 33.93% upper bound; 16.86% favorable n-type; median 10.73%       | -          |

**Table 5.** Literature positioning and the specific role of each evidence class in the revised study.

independent Python finite-volume implementation was benchmarked against SCAPS 3.3.08 for a standard p-n device, with sub-millivolt  $V_{oc}$  agreement, a  $J_{sc}$  difference below  $0.05$  mA cm<sup>-2</sup>, a FF difference of 0.056% point, and a J-V RMSE of approximately  $0.17$  mA cm<sup>-2</sup>. This agreement validates the numerical implementation for the controlled benchmark, but it does not remove uncertainty in the emerging absorber properties. When measured parent-BaZrS<sub>3</sub> transport and defect ranges are used to represent a favorable n-type boundary, the top absorber must be much thinner than the original 0.90 μm idealized design. The coupled optimum occurs at 0.05 μm, where the top sub-cell contributes 3.30%, the champion-anchored filtered CZTSSe sub-cell contributes 13.56%, and the total 4T efficiency is 16.86%. Explicit series and shunt resistance and a 1200-sample material/contact analysis broaden the result substantially: the fixed-thickness  $P_5$ , median, and  $P_{95}$  values are 8.07%, 10.73%, and 15.49%. The expanded direct SCAPS calculations reinforce this revised interpretation. A 42-case donor-density/defect-density map confines near-5% top-cell performance to low-defect conditions, while the experimentally informed anchor remains at 3.30%. Separate minority-hole-mobility and trap-capture sweeps show that collection initially improves strongly with mobility but then saturates, whereas unfavorable capture kinetics reduce voltage, current, and fill factor simultaneously. Maximum-power depth profiles further connect these terminal trends to generation, recombination, band bending, and quasi-Fermi-level separation within the two sub-cells. The uncertainty ranking identifies bottom-cell material quality as the strongest control on total 4T output because CZTSSe supplies most of the favorable tandem power. Consequently, the 33.93% efficiency is retained only as an idealized upper-bound target that assumes a low-defect p-type BaZr<sub>0.85</sub>Ti<sub>0.15</sub>S<sub>3</sub> state and unusually favorable contacts, not as a prediction for currently demonstrated materials. The practical route forward is to fabricate uniform 30–100 nm alloy films, quantify conductivity type and minority-hole mobility/lifetime, suppress sulfur-vacancy-related doping and active traps, measure capture kinetics and interface selectivity, and verify CZTSSe voltage and fill factor under the transmitted spectrum. The absorber combination remains scientifically worth investigating, but its value lies in a quantified design window, transparent uncertainty, and falsifiable material requirements rather than in an unsupported near-34% headline.

### Data availability

The data generated and analyzed during this study are available within the article, its Supplementary Information, and the Zenodo repository at <https://doi.org/10.5281/zenodo.22875436>. The Zenodo record contains the SCAPS device definitions and filtered spectra, Python benchmark outputs, thickness and resistance sweeps, 55 direct material and transport sweep cases, maximum-power-point depth profiles, uncertainty samples, and the associated benchmark, analysis, and figure-generation code. The SCAPS executable is not redistributed and must be obtained separately under its own license. No experimental data were generated in this study.

### Code availability

The finite-volume benchmark implementation, SCAPS scripts, analysis code, and figure-generation scripts used to reproduce the reported validation metrics and figures are archived in the same DOI-assigned Zenodo record (<https://doi.org/10.5281/zenodo.22875436>). The SCAPS executable is not redistributed and must be obtained separately under its own license.

Received: 13 June 2026; Accepted: 30 September 2026

Published online: 05 October 2026

<span id="page-13-6"></span><span id="page-13-5"></span><span id="page-13-4"></span><span id="page-13-3"></span><span id="page-13-2"></span><span id="page-13-1"></span><span id="page-13-0"></span>

## Author contributions

All authors contributed to conceptualization, methodology, analysis, interpretation, and manuscript review. S.M.H. coordinated the revision and numerical validation.

## Funding

This work was supported by the Deanship of Scientific Research, Vice Presidency for Graduate Studies and Scientific Research, King Faisal University, Saudi Arabia, Grant No. KFU264936.

## Declarations

## Competing interests

The authors declare no competing interests.

## Ethics statement

This computational study did not involve human participants, animals, or biological materials.

**Reprints and permissions information** is available at [www.nature.com/reprints.](www.nature.com/reprints)

**Publisher's note** Springer Nature remains neutral with regard to jurisdictional claims in published maps and institutional affiliations.

**Open Access** This article is licensed under a Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License, which permits any non-commercial use, sharing, distribution and reproduction in any medium or format, as long as you give appropriate credit to the original author(s) and the source, provide a link to the Creative Commons licence, and indicate if you modified the licensed material. You do not have permission under this licence to share adapted material derived from this article or parts of it. The images or other third party material in this article are included in the article's Creative Commons licence, unless indicated otherwise in a credit line to the material. If material is not included in the article's Creative Commons licence and your intended use is not permitted by statutory regulation or exceeds the permitted use, you will need to obtain permission directly from the copyright holder. To view a copy of this licence, visit [http://creativecommo](http://creativecommons.org/licenses/by-nc-nd/4.0/) [ns.org/licenses/by-nc-nd/4.0/.](http://creativecommons.org/licenses/by-nc-nd/4.0/)

© The Author(s) 2026
