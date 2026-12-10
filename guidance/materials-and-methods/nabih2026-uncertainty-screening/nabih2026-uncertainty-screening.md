![](_page_0_Picture_27.jpeg)

![](_page_0_Picture_31.jpeg)

Research articleUncertainty-aware computational screening of planar perovskite solar-cell stacks using a validated TMM–drift-diffusion–WKB solver![](_page_0_Picture_34.jpeg)

Ahmed Nabih<sup>\*</sup>, Ahmed H. Zaki, Osama HelalMilitary Technical College, EgyptARTICLE INFOKeywords:Perovskite solar cells  
Uncertainty quantification  
Drift-diffusion  
Transfer matrix method  
Trap-assisted recombination  
Computational screening

ABSTRACTDeterministic device screening can create a misleadingly precise ranking when thin-film lifetime, trap capture, interface recombination, and parasitic resistance are treated as fixed material constants. We therefore separate an optimistic numerical ceiling from evidence-bounded uncertainty in a computational screen of 432 planar perovskite solar-cell stacks. The design space combines two architectures, two transparent electrodes, three electron-transport layers, four absorbers, three hole-transport layers, and three rear contacts. An adaptive architecture-aware voltage-bracketing and validity protocol yields 428 valid solutions and four solved low-collection designs. Under the archived optimistic library, the highest result is n-i-p FTO/TiO<sub>2</sub>/MAPbI<sub>3</sub>/NiO/Au at 25.882% power-conversion efficiency; this value is a ceiling, not an experimental prediction. In a first-stage uncertainty analysis of 12 compositionally and architecturally diverse fixed-geometry designs (32 Latin-hypercube samples per design), the same stack gives 22.451/24.013/24.541% at the 5th/50th/95th percentiles and leads 30 of 32 paired samples within the selected set. A separate FAPbI<sub>3</sub> explicit-trap diagnostic uses photovoltaic-film trap density, electron and hole capture coefficients, trap energy, two interface velocities, and area-normalized series and shunt resistance. Its leading TiO<sub>2</sub>/FAPbI<sub>3</sub>/NiO design gives 11.883/19.373/22.812%, with bulk trap density the dominant sensitivity (median absolute Spearman correlation 0.855). These calculations support conditional hypothesis prioritization, not experimental validation of a global ranking. A separate literature-constrained mobile-ion Stage-1 pilot screens scan-rate-dependent dynamic hysteresis for 12 fixed geometries: 258/288 cases pass the declared numerical gates, and the evidence-eligible n-i-p FTO/TiO<sub>2</sub>/MAPbBr<sub>3</sub>/NiO/Au design has worst-rate normalized HI  $1.33 \times 10^{-5}/3.28 \times 10^{-5}/6.00 \times 10^{-5}$  at p05/p50/p95. This is a conditional risk screen and does not predict electrochemical degradation, stabilized maximum-power operation, or operational stability.

1. IntroductionPlanar perovskite solar cells contain strongly coupled optical, transport, recombination, and contact design variables. Replacing one layer changes not only absorption and interference but also energetic alignment, extraction, defect formation, and interfacial chemistry. A small categorical library can therefore produce hundreds of complete stacks before continuous process variables are considered.

One-dimensional device models are established tools for exploring these interactions. SCAPS-1D, Driftfusion, Solcore, gpvdm, and related codes have enabled parameter sweeps, inverse analysis, and device optimization [1–4]. Accordingly, the scientific value of a new screen cannot rest on the existence of a drift-diffusion sweep alone. Its conclusions depend on whether the numerical protocol is reproducible, the

input parameters are applicable to the simulated morphology and interfaces, non-rankable rows are classified explicitly, and the ranking survives plausible parameter uncertainty.

The study therefore (i) distinguishes an optimistic numerical ceiling from evidence-bounded uncertainty; (ii) constructs versioned distributions for thin-film lifetime, traps, ordered interfaces, and parasitic resistances; (iii) compares non-double-counted effective-lifetime and explicit-trap recombination branches; and (iv) states the experimental and mobile-ion gates that remain before predictive use.

The solver itself combines transfer-matrix optics, Poisson-coupled drift diffusion, finite contact kinetics, WKB-assisted tunnelling, interface recombination, traps, and optional mobile ions, and has been separately documented and validated [5,6]. That numerical validation does not validate a newly screened material ranking. The question

<span id="page-0-0"></span>

<sup>\*</sup> Corresponding author.

E-mail address: [ahmed.nabih4hardware@gmail.com](mailto:ahmed.nabih4hardware@gmail.com) (A. Nabih).

addressed here is narrower: which stack hypotheses remain competitive under the present evidence bounds, and which measurements most strongly control that conclusion?

## 2. Methods

### 2.1. Predeclared material space and architecture-aware order

The Cartesian search space contains two architectures (n-i-p and p-i-n), two transparent conducting electrodes (FTO and ITO), three ETLs (TiO<sub>2</sub>, SnO<sub>2</sub>, and PCBM), four absorbers (CsPbI<sub>3</sub>, FAPbI<sub>3</sub>, MAPbBr<sub>3</sub>, and MAPbI<sub>3</sub>), three HTLs (NiO, PEDOT:PSS, and Spiro-OMeTAD), and three rear contacts (Ag, Al, and Au). Thus

$$N = 2 \times 2 \times 3 \times 4 \times 3 \times 3 = 432.$$

The canonical database fields are TCO/ETL/absorber/HTL/rear contact. Their physical deposition order is TCO/ETL/absorber/HTL/contact for n-i-p and TCO/HTL/absorber/ETL/contact for p-i-n. This distinction is retained in interface evidence and in reporting the p-i-n FTO/NiO/MAPbI<sub>3</sub>/SnO<sub>2</sub>/Al design.

### 2.2. Optical-electrical model and optimistic geometry optimization

The optical calculation uses coherent/hybrid transfer matrices, with thick glass treated incoherently, and maps cell-averaged photogeneration conservatively to the electrical mesh. The electrical calculation solves Poisson and electron/hole continuity equations with Scharfetter–Gummel fluxes, SRH/radiative/Auger recombination, finite work-function contacts, and automatically bounded WKB contact widths [7–9]. The publication spectrum is a tabulated AM1.5G file from 300 to 1200 nm at 5 nm spacing. Its supplied interval integrates to 833.752 W m<sup>-2</sup>, the efficiency denominator remains 1000 W m<sup>-2</sup>.

Only the five layer thicknesses are optimized. Bounds are 60–180 nm for the TCO, 10–90 nm for the ETL, 250–900 nm for the absorber, 10–160 nm for the HTL, and 70–180 nm for the rear reflector. Differential evolution uses maximum iteration index 12, population multiplier 8, tolerance 0.01, five dimensions, and recorded worker seeds. The nominal budget is  $(12 + 1) \times 8 \times 5 = 520$  objective evaluations per combination unless convergence stops earlier. Eight single-thread workers partition the 432 combinations; complete arguments, input hashes, source hashes, runtime versions, and seeds are recorded in worker manifests.

The optimistic screen uses the archived material-library lifetimes, disables explicit interface recombination and charged traps, sets  $R_sA = 0$  and  $R_{sh}A = \infty$ , and fixes mobile ions. It is therefore labelled a numerical ceiling throughout.

### 2.3. Adaptive voltage scan, validity gates, and sorting

The architecture-aware scan magnitude is

$$|V_{\text{stop}}| = \max(|V_{\text{user}}|, E_g/q + 0.05 \text{ V}),$$

with no more than 75 mV between adjacent points. The voltage sign is architecture-aware. A row is strictly valid when all voltage points converge, terminal metrics are finite,  $0 \leq \text{FF} \leq 1$ , a physical  $V_{\text{OC}}$  crossing is bracketed below the absorber bandgap, optical closure passes, and  $|J_{\text{scl}}/J_{\text{gen}}|$  passes the collection gate. Solved low-collection cases are retained as a separate physical-screen class rather than deleted. Valid rows are sorted by PCE without manual exclusions.

### 2.4. Parameter evidence hierarchy

Every uncertainty datum is stored with measurement method, sample type, processing condition, DOI, evidence tier, applicability, and notes. Tier A denotes composition- and morphology-compatible film/device evidence; Tier B denotes exact chemistry with exceptional processing or a geometry mismatch; Tier C denotes a chemical/device-family analogue; and Tier D denotes an unresolved gap or deliberate stress bound. Positive quantities are sampled from triangular distributions in  $\log_{10}$  space. Signed trap-energy offsets use a linear triangular distribution. These are screening priors, not universal material constants.

Thin-film lifetime is taken preferentially from composition-matched polycrystalline films. Single-crystal measurements do not define the prior centre. Multi-fluence TRPL together with PLQY or quasi-Fermi-level splitting is preferred; exceptional passivation results define upper tails. For interfaces, the required evidence is ordered-pair specific because transport-layer/absorber and absorber/transport-layer deposition are not interchangeable. Preferred extraction combines bare-film and exact-bilayer PLQY/QFLS, fluence-resolved transient PL, thickness, generation, and a coupled bulk/interface fit.

Series resistance is accepted preferentially as area-normalized  $R_sA$  from the difference between illuminated JV and Suns- $V_{\text{OC}}$  or pseudo-JV curves. Shunt resistance is accepted from stabilized light-JV or low-voltage dark-JV slopes with active area and device statistics. The current parasitic priors remain device-family evidence and are not exact-stack measurements. The principal uncertainty distributions are summarized in Table 1

The complete FAPbI<sub>3</sub> trap package is derived from carrier-and-trap-resolved photo-Hall measurements on a 700 nm photovoltaic film processed identically to a 25.4% cell absorber [10]. The study reports  $N_t = 3.7 \times 10^{12} \text{ cm}^{-3}$  and a similar-batch repeat of  $9.6 \times 10^{12} \text{ cm}^{-3}$ , electron and hole cross sections of 0.35 and 0.64 nm<sup>2</sup>, and an estimated  $E_C - E_t = 0.3\text{--}0.7$  eV. With the reported effective masses and  $v_{th} = \sqrt{8k_B T/(\pi m^*)}$ , the capture coefficients at 300 K are  $C_n = 8.78 \times 10^{-14}$  and  $C_p = 1.492 \times 10^{-13} \text{ m}^3 \text{ s}^{-1}$ . Conservative distribution tails are retained because this is one high-performance process.

<span id="page-1-0"></span>

**Table 1**

Principal uncertainty distributions. Triples are lower/mode/upper. Positive parameters are triangular in  $\log_{10}$  space; trap energy is triangular in linear space. Values are evidence-bounded screening inputs, not universal constants.

| Input and scope                               | Lower/mode/upper                                                 | Unit                           | Evidence status                               |
|-----------------------------------------------|------------------------------------------------------------------|--------------------------------|-----------------------------------------------|
| MAPbI <sub>3</sub> effective lifetime         | $2.78 \times 10^{-8}/2.70 \times 10^{-7}/8.82 \times 10^{-6}$    | s                              | exact thin films; exceptional upper tail      |
| FAPbI <sub>3</sub> effective lifetime         | $2.06 \times 10^{-8}/4.39 \times 10^{-7}/1.614 \times 10^{-6}$   | s                              | exact thin films                              |
| CsPbI <sub>3</sub> effective lifetime         | $4.9 \times 10^{-9}/4.06 \times 10^{-8}/3.387 \times 10^{-7}$    | s                              | exact thin films                              |
| MAPbBr <sub>3</sub> effective lifetime        | $6.094 \times 10^{-8}/1.245 \times 10^{-7}/2.544 \times 10^{-7}$ | s                              | exact polycrystalline films                   |
| Generic ordered-interface velocity            | 0.1/2.0/10.0                                                     | m s <sup>-1</sup>              | Tier-C fallback                               |
| NiO/MAPbI <sub>3</sub> velocity               | 0.012/0.8/4.11                                                   | m s <sup>-1</sup>              | exact-family lower tail plus planar analogues |
| TiO <sub>2</sub> /CsPbI <sub>3</sub> velocity | $9.8 \times 10^{-4}/0.17/3.2$                                    | m s <sup>-1</sup>              | exact chemistry, process variants             |
| $R_sA$                                        | $5.0 \times 10^{-5}/1.2 \times 10^{-4}/3.0 \times 10^{-4}$       | $\Omega$ m <sup>2</sup>        | device-family evidence                        |
| $R_{sh}A$                                     | 0.1/2.23/67.11                                                   | $\Omega$ m <sup>2</sup>        | device-family evidence                        |
| FAPbI <sub>3</sub> bulk $N_t$                 | $3.7 \times 10^{18}/5.78 \times 10^{21}/1.87 \times 10^{22}$     | m <sup>-3</sup>                | photo-Hall lower tail plus SCLC films         |
| FAPbI <sub>3</sub> $C_n$                      | $10^{-15}/8.78 \times 10^{-14}/10^{-12}$                         | m <sup>3</sup> s <sup>-1</sup> | exact-film mode; stress tails                 |
| FAPbI <sub>3</sub> $C_p$                      | $10^{-15}/1.492 \times 10^{-13}/10^{-12}$                        | m <sup>3</sup> s <sup>-1</sup> | exact-film mode; stress tails                 |
| FAPbI <sub>3</sub> $E_t - E_t$                | 0.073/0.273/0.473                                                | eV                             | exact-film estimated range                    |

## 2.5. Non-double-counted uncertainty branches

Two branches are evaluated separately. In the effective-lifetime branch, measured effective lifetime is active and explicit traps are disabled. In the explicit-trap branch,  $N_b$ ,  $C_m$ ,  $C_p$ , and  $E_t - E_i$  are active while the background absorber SRH lifetime is set to  $10^{12}$  s as a numerical switch-off. This separation follows

$$\tau_n = (C_n N_t)^{-1}, \quad \tau_p = (C_p N_t)^{-1},$$

and prevents the same SRH loss from being sampled twice.

Stage 1 selects 12 top-diverse designs spanning ranks, absorbers, architectures, and transport layers from the ceiling screen. Geometry is fixed at the selected ceiling optimum. Each design receives 32 Latin-hypercube samples with seed 20260829, varying bulk lifetime, the two ordered-interface velocities,  $R_sA$ , and  $R_{sh}A$ . The FAPbl<sub>3</sub> matched diagnostic selects six diverse designs and evaluates both branches with the same sample count, seed, geometry, and v5 evidence snapshot. The explicit branch adds  $N_b$ ,  $C_m$ ,  $C_p$ , and trap energy. Spearman correlations are calculated per design and summarized across designs. Top-rank frequencies refer only to the selected set and specified priors; they are neither confidence levels nor probabilities over all 428 designs.

## 2.6. Literature-constrained mobile-ion pilot

A separate pilot activates the monolithic ion–electron transient path for the same 12 fixed geometries. Every literature-derived ion density, diffusion coefficient, charge-sign scenario, and scan-protocol datum is stored with its reported unit, SI conversion, method, sample context, evidence tier, and DOI in `ion_parameter_evidence.csv`. MAPbl<sub>3</sub> and MAPbBr<sub>3</sub> use exact-composition transient-ion and ion-current evidence [11–13]; FAPbl<sub>3</sub> combines exact diffusion evidence with a family-analogue density range [14–16]; and CsPbl<sub>3</sub> is restricted to sensitivity-only interpretation because its diffusion anchors are atomistic and its density prior is a family analogue [17,18]. Positive quantities are sampled triangularly in  $\log_{10}$  space. The present solver represents one effective mobile species with an immobile compensating background; when experiments resolve both positive and negative processes, charge sign is treated as a paired model-form scenario rather than collapsed into a unique fitted defect.

Eight paired Latin-hypercube samples per design jointly vary the existing lifetime, two ordered-interface velocities,  $R_sA$ ,  $R_{sh}A$ , mobile-ion density, and ion diffusion coefficient. At each trial voltage the preconditioner solves zero-flux ion/electronic equilibrium; it then brackets and bisects current to find the ion-equilibrated  $V_{oc}$ . The source-design fixed-ion  $V_{oc}$  is only an initial bracket candidate, because ion redistribution can shift open circuit. The independently recomputed relative equilibrium residual must not exceed  $10^{-5}$  and  $|J(V_{oc})|$  must not exceed  $0.1 \text{ mA cm}^{-2}$ . Without resetting state, the protocol then applies

OC  $\rightarrow$  SC followed immediately by SC  $\rightarrow$  OC at 0.1, 10, and  $1000 \text{ V s}^{-1}$ , following the literature scan-rate envelope and correlated-scan principle [15,19]. For each connected blocking mobile-ion region, one algebraically redundant local ion-continuity row is replaced by the global ion-number balance; both maximum stepwise and maximum cumulative ion-number errors are audited. A case is rankable only when the preconditioner and all transient points converge, the transient residual does not exceed  $10^{-9}$ , and the larger audited relative mobile-ion mass error is at most  $10^{-6}$ . The selected discretization uses 61 spatial nodes, a 0.025-V maximum voltage step, and two ion substeps per voltage step. In the representative two-sample, three-rate convergence study, the coarse-to-selected maximum absolute change in normalized HI was 0.009974 and failed the predeclared 0.005 criterion. The corresponding changes were 0.003679 between 61 and 81 nodes at the selected time step and 0.002131 between the 81-node result and a 101-node, 0.0125-V/four-substep reference; both passed. All 24 cases across the four convergence levels passed convergence and mass gates, with a maximum audited mass error of  $1.34 \times 10^{-7}$ . The residual/current gates, discretization, and selected three rates within the cited envelope are declared numerical/design choices; they are not empirical material constants.

At every transient point the code records

$$J_{\text{tot}} = J_n + J_p + J_{\text{ion}} + J_{\text{disp}}.$$

The total-current normalized absolute forward/reverse area is the operational scan metric. The electronic-conduction area is reported separately as a mechanistic companion, and the direct ionic and displacement areas are archived. A case is flagged as displacement dominated when the displacement-current area is at least 50% of the total device-plane area; this 50% flag and the screening threshold HI  $< 0.05$  are predeclared internal criteria, not literature constants.  $R_{sh}A$  is applied to current and  $R_sA$  maps device-plane to terminal voltage after the dynamic solve; this is a transparent external-parasitic approximation, not a monolithically coupled circuit transient. Neither a low simulated hysteresis index nor a fast scan substitutes for stabilized maximum-power tracking [20].

## 3. Results

### 3.1. Optimistic ceiling screen

The screen evaluates all 432 designs. All eight workers exit normally. There are 428 strictly valid rows and four solved rows classified as low-collection/contact-or-transport-limited. Valid rows are ranked by PCE after applying the declared convergence, physical-metric, optical-closure, and collection gates. The resulting distribution and leading designs are shown in Fig. 1, with the five highest designs listed in Table 2.

<span id="page-2-0"></span>![](_page_2_Figure_39.jpeg)

Fig. 1. Optimistic-ceiling screen. (a) PCE distribution for 428 valid designs; the dashed line is the valid-set upper quartile (19.308%). (b) Leading designs under archived idealized inputs. Bar values are numerical ceilings, not experimental point predictions.

<span id="page-3-0"></span>

**Table 2**  
Highest designs under the optimistic-ceiling assumptions. Stack order is physical deposition order.

| Rank | Arch. | Physical stack                                         | PCE (%) | $ J_{scl} $ (mA cm <sup>-2</sup> ) | $ V_{ocl} $ (V) | FF    |
|------|-------|--------------------------------------------------------|---------|------------------------------------|-----------------|-------|
| 1    | n-i-p | FTO/TiO <sub>2</sub> /MAPbl <sub>3</sub> /NiO/Au       | 25.882  | 24.405                             | 1.172           | 0.905 |
| 2    | n-i-p | ITO/TiO <sub>2</sub> /MAPbl <sub>3</sub> /NiO/Au       | 25.781  | 24.344                             | 1.172           | 0.904 |
| 3    | n-i-p | FTO/TiO <sub>2</sub> /MAPbl <sub>3</sub> /PEDOT:PSS/Au | 25.695  | 24.323                             | 1.172           | 0.901 |
| 4    | n-i-p | ITO/TiO <sub>2</sub> /MAPbl <sub>3</sub> /PEDOT:PSS/Au | 25.630  | 24.571                             | 1.169           | 0.893 |
| 5    | p-i-n | FTO/NiO/MAPbl <sub>3</sub> /SnO <sub>2</sub> /Al       | 25.195  | 24.144                             | 1.169           | 0.893 |

<span id="page-3-1"></span>![](_page_3_Figure_24.jpeg)

**Fig. 2.** Maximum optimistic-ceiling PCE within each ETL/HTL pair. TiO<sub>2</sub>/NiO is explicitly shown at 25.9%. Each cell is a maximum after optimizing the other categorical choices and thicknesses; it is not an experimental prediction or an uncertainty-aware pair average.

The FTO and ITO versions of the leading stack differ by only 0.101 absolute PCE percentage point under the ceiling assumptions. This numerical separation is too small to establish a process preference without TCO/NiO or TCO/TiO<sub>2</sub> process-specific uncertainty.

### 3.2. ETL/HTL pairs and the TiO<sub>2</sub>/NiO combination

TiO<sub>2</sub>/NiO is the strongest ceiling pair, followed closely by TiO<sub>2</sub>/PEDOT:PSS and SnO<sub>2</sub>/NiO. The Fig. 2 cannot by itself establish experimental superiority because it takes a maximum across different absorbers, contacts, and architectures and uses the optimistic library. Its purpose is to show which combinations merit uncertainty analysis, not to rank fabrication recipes.

### 3.3. Evidence-bounded lifetime/interface/parasitic uncertainty

The effective-lifetime Stage-1 branch produces 384 evaluations. All have finite usable performance, 381 are strictly valid, and three low-collection samples remain in the lower tail. The n-i-p FTO/TiO<sub>2</sub>/MAPbl<sub>3</sub>/NiO/Au design remains the selected-set leader with PCE 22.451/24.013/24.541% at p05/p50/p95 and leads 30 of 32 paired samples. The next medians are 23.496% for p-i-n FTO/NiO/MAPbl<sub>3</sub>/SnO<sub>2</sub>/Al and 23.325% for p-i-n FTO/NiO/MAPbl<sub>3</sub>/SnO<sub>2</sub>/Al.

For the p-i-n FTO/NiO/MAPbl<sub>3</sub>/SnO<sub>2</sub>/Al stack, 25.195% is only the ceiling; its evidence-bounded effective-lifetime interval is 21.541/23.325/24.116%. Even this interval is conditional on device-family parasitic priors and a fixed geometry. In addition, the SnO<sub>2</sub>/Al boundary is sensitive to oxide formation and interlayers, so the stack remains a high-risk fabrication hypothesis rather than a predicted 25% device. These evidence-bounded intervals are summarized in Fig. 3.

Across the 12 effective-lifetime designs, the median absolute Spearman correlations with PCE are 0.802 for bulk lifetime, 0.170 for right-interface velocity, 0.152 for shunt resistance, 0.072 for series resistance, and 0.062 for left-interface velocity. The aggregate ordering hides strong design dependence: an interface can dominate a particular stack even when its median importance is small.

### 3.4. FAPbl<sub>3</sub> matched recombination branches

The six-design FAPbl<sub>3</sub> effective-lifetime branch has 192/192 strict-valid samples. The explicit-trap branch has 192/192 performance-usable and 182/192 strict-valid samples; ten low-collection cases are retained. Both branches identify n-i-p FTO/TiO<sub>2</sub>/FAPbl<sub>3</sub>/NiO/Au as the selected-set leader. Its effective-lifetime interval is 19.583/20.913/22.800%, whereas the explicit-trap interval is 11.883/19.373/22.812%. The similar upper endpoints but much lower explicit-trap

<span id="page-3-2"></span>![](_page_3_Figure_35.jpeg)

**Fig. 3.** Evidence-bounded PCE intervals at fixed optimized geometry. Points show medians and bars show 5th–95th percentiles. (a) Eight of the 12 effective-lifetime Stage-1 designs. (b) Six FAPbl<sub>3</sub> designs in the explicit-trap branch. The panels use different design sets and x-axis ranges.

<span id="page-4-0"></span>![](_page_4_Figure_15.jpeg)

**Fig. 4.** Median absolute within-design Spearman correlation between sampled inputs and PCE. Bulk lifetime dominates the effective branch; bulk trap density and electron capture dominate the FAPbl<sub>3</sub> explicit branch. Correlations identify priorities within the sampled distributions and do not establish causal universality.

lower tail show that a deterministic or median-only comparison conceals model-form sensitivity.

The leader is top in 28/32 explicit-trap samples. This higher frequency than the 20/32 effective-lifetime frequency does not imply a more certain absolute efficiency; competing designs degrade more strongly in the explicit model. The n-i-p PCBM design rises from sixth to fourth, while p-i-n oxide designs develop the broadest lower tails and the corresponding branch-level sensitivity priorities are summarized in Fig. 4.

For the explicit branch, median absolute correlations are 0.855 for  $N_p$ , 0.604 for  $C_{np}$ , 0.183 for trap energy, 0.173 for  $R_{sh}A$ , 0.172 for  $R_sA$ , 0.148 for  $C_{pp}$ , 0.053 for the left interface, and 0.026 for the right

interface. The first experimental priority for narrowing the FAPbl<sub>3</sub> lower tail is therefore replication of trap density and carrier capture measurements across multiple photovoltaic-film processes.

### 3.5. Leader diagnostics and performance drivers

The selected ceiling leader is internally consistent across the optical, electrical, and spatial diagnostics in Fig. 5. Its generated current is  $24.4165 \text{ mA cm}^{-2}$  and the extracted-to-generated current ratio is  $0.99952$ ; the corresponding MPP is at  $1.091 \text{ V}$  and  $23.725 \text{ mA cm}^{-2}$ . The spectral panel shows that the active absorber region is predominantly absorptive over the useful band, while the spatial profiles

<span id="page-4-1"></span>![](_page_4_Figure_23.jpeg)

**Fig. 5.** Diagnostics for the selected n-i-p FTO/TiO<sub>2</sub>/MAPbl<sub>3</sub>/NiO/Au ceiling leader at fixed optimized geometry. (a) Illuminated JV and maximum-power point in the solver's signed-current convention; (b) hybrid-TMM spectral reflectance, transmittance, and absorptance; (c) spatial generation and total recombination; (d) internal electron and hole densities. Positive-rate curves in (c,d) are displayed on logarithmic axes.

<span id="page-5-0"></span>![](_page_5_Figure_15.jpeg)

**Fig. 6.** Performance-driver analysis over the 428 valid deterministic rows. (a) PCE versus fill factor, (b) PCE versus voltage deficit, and (c) PCE versus generated current with point color denoting collection efficiency; titles report rank correlations. (d) Dimensionless mechanism profiles for the ceiling leader, a median-PCE row, and a 10th-percentile row. Correlations are conditional on the sampled library and do not establish causal universality.

show a continuous carrier-density solution and a recombination profile localized at the transport boundaries. These are solver diagnostics for one fixed ceiling case, not independent measurements.

Across the 428 valid deterministic rows, PCE is most strongly associated with fill factor (Spearman  $\rho = 0.785$ ) and voltage deficit ( $\rho = -0.658$ ). The associations with generated current ( $\rho = 0.414$ ) and collection efficiency ( $\rho = 0.594$ ) are weaker but still material. Relative to the full valid set, the top-quartile medians move from FF 0.626–0.808, voltage deficit 0.392–0.360 eV, generated current  $18.276\text{--}24.102\text{ mA cm}^{-2}$ , collection efficiency 0.99946–0.99977, and absorber thickness 286–413 nm. The normalized mechanism profiles in Fig. 6 summarize these contrasts for representative rows; they are descriptive ratios and must not be added as independent loss terms. The absorber bars in the supplementary categorical view are likewise conditional on the joint stack library and do not establish a composition-only ranking.

### 3.6. Mobile-ion hysteresis Stage 1

The final conservative mobile-ion run requests 288 cases (12 fixed geometries, eight paired Latin-hypercube samples per geometry, and three scan rates). A case enters the ranking only when the ion-equilibrated open-circuit preconditioner, every transient point, the  $10^{-9}$  residual gate, and the  $10^{-6}$  relative ion-mass gate pass. Thus 258/288 cases (89.6%) are rankable. The 24 residual-gate exclusions are near-converged but remain outside the declared tolerance, with finite maximum transient residuals of  $5.50 \times 10^{-9}\text{--}7.58 \times 10^{-9}$ ; three additional cases fail the open-circuit current gate and three have no positive ion-equilibrated open-circuit bracket, so no transient residual exists for those six cases.

The lowest-risk evidence-eligible design is n-i-p FTO/TiO<sub>2</sub>/MAPbBr<sub>3</sub>/NiO/Au. Across its eight complete samples, worst-rate normalized HI is  $1.33 \times 10^{-5}/3.28 \times 10^{-5}/6.00 \times 10^{-5}$  at p05/p50/p95, and all samples remain below the predeclared HI = 0.05 threshold at all three rates. The modal worst rate is  $0.1\text{ V s}^{-1}$  (75% of samples); the displacement-dominated fraction is zero. The corresponding conduction HI p95 is  $5.86 \times 10^{-5}$ , and the median absolute PCE difference between scan directions is 0.000504 percentage point. The next eligible MAPbBr<sub>3</sub> p-i-n stack has a p50 HI of  $2.35 \times 10^{-4}$ , whereas the best MAPbI<sub>3</sub> eligible stack has p50/p95 values of 0.00731/0.0504. These values are conditional dynamic-hysteresis risk indicators, not evidence of stabilized operation or electrochemical lifetime.

Among evidence-eligible rows, exploratory worst-rate Spearman sensitivities are highest for mobile-ion density (median  $|\rho| = 0.75$ ), the right interface velocity (0.56), series resistance area (0.274), left interface velocity (0.25), shunt resistance area (0.179), ion diffusivity (0.143), and bulk lifetime (0.0952). The complete ranking, scan-rate decomposition, exclusions, convergence comparison, and DOI audit are archived in `hysteresis_stage1_v4_conservative` file. The 12-geometry mobile-ion ranking is shown in Fig. 7.

## 4. Experimental feasibility and measurement plan

Interface-family precedent and predicted performance are kept separate. ITO/NiO<sub>x</sub> is an established inverted-cell front-contact family, but cleaning, NiO<sub>x</sub> stoichiometry, deposition, and buried-interface redox reactions materially change band alignment and recombination [21,22]. Demonstration of ITO/NiO<sub>x</sub> therefore supports fabricability, not the simulated PCE. Similarly, TiO<sub>2</sub>/perovskite and NiO<sub>x</sub>/perovskite

<span id="page-6-0"></span>![](_page_6_Figure_17.jpeg)

**Fig. 7.** Stage-1 mobile-ion ranking for the 12 fixed geometries. Points are p50 worst-scan-rate normalized hysteresis index, horizontal bars are p05–p95 across the eight paired samples, and the dashed line is the predeclared HI=0.05 screening threshold. Blue markers are evidence-eligible rows; gray squares denote analogue/theory-only rows. The ranking is a conditional dynamic-risk screen, not a prediction of stabilized operation or degradation.

contacts are experimentally established, while the exact FTO/TiO<sub>2</sub>/MAPbI<sub>3</sub>/NiO/Au process represented by the leading simulation has not been validated here.

The minimum process-matched validation package is:

1. 1. measure absorber lifetime and injection dependence on the actual substrate using multi-fluence TRPL plus PLQY/QFLS or transient photoconductivity;
2. 2. measure each ordered transport-layer/absorber interface using matched bare-film and bilayer samples and a coupled bulk/interface fit;
3. 3. measure trap density, energy, and electron/hole capture using a method with a defined energetic window, rather than transferring an SCLC density alone into SRH kinetics;
4. 4. extract  $R_sA$  from illuminated JV versus pseudo-JV/Suns- $V_{oc}$  and  $R_{sh}A$  from stabilized light or dark low-voltage slopes, reporting area and device statistics;
5. 5. quantify stack-specific mobile-ion density and diffusivity using transient ion drift/capacitance together with an independent charge-extraction or ion-current method [11,13,15]; then measure correlated forward/reverse scans across rate and dwell and stabilized maximum-power output before making operational or hysteresis claims;
6. 6. fabricate at least the leading stack, its ITO/FTO TCO pair, the p-i-n SnO<sub>2</sub>/Al stack, and a lower-ranked control with replicated devices.

These measurements should update priors before a larger uncertainty run. Only stacks that remain competitive should then undergo thickness re-optimization under uncertainty.

## 5. Limitations

First, no new device fabrication is reported. The ranking is not experimentally validated. Second, the principal uncertainty analysis is Stage 1: 12 selected designs with 32 samples each, not a posterior or exhaustive uncertainty analysis of all 428 valid designs. Third,

explicit-trap analysis is restricted to FAPbI<sub>3</sub> because composition-specific electron/hole capture coefficients and trap-energy distributions remain insufficient for the other absorbers. Fourth, exact process-matched ordered-pair interface distributions are absent; the present matrix contains two Tier-B, ten Tier-C, and 12 Tier-D chemical pairs. Fifth,  $R_sA$  and  $R_{sh}A$  are device-family priors not yet stratified by architecture, active area, TCO, and rear contact. Sixth, geometries are fixed during uncertainty propagation, so thickness/parameter interactions are not re-optimized. Seventh, the global 432-design ceiling and the 32-sample electronic uncertainty branches remain fixed-ion. The mobile-ion pilot covers only 12 geometries with eight paired samples each, represents one effective mobile species, uses analogue density evidence for FAPbI<sub>3</sub> and CsPbI<sub>3</sub>, and excludes electrochemical reactions and degradation. It therefore supports conditional dynamic-hysteresis risk screening, not operational-stability prediction. Finally, the material audit finds 97 cited and 113 uncited/proxy entries among 210 electrical entries; the library is transparent and auditable but not fully measurement-complete.

## 6. Conclusions

The deterministic leader is n-i-p FTO/TiO<sub>2</sub>/MAPbI<sub>3</sub>/NiO/Au at a 25.882% optimistic ceiling. Evidence-bounded Stage-1 sampling gives this stack a median of 24.013% with a 22.451–24.541% 5th–95th percentile interval and preserves the selected-set lead in 30 of 32 samples. A separate FAPbI<sub>3</sub> explicit-trap diagnostic gives a much broader 11.883–22.812% interval for its leading design and identifies trap density and electron capture as the dominant evidence priorities.

The outcome is a reproducible ceiling screen, a preliminary conditional rank-stability result, and a measurement-priority map. The mobile-ion pilot adds a reproducible dynamic-hysteresis risk ranking under DOI-audited priors, while process-matched interfaces, composition-specific trap kinetics, parasitic stratification, expanded sampling, thickness re-optimization, multi-species ion measurements, and stabilized maximum-power tracking remain required before predictive operational use.

## CRediT authorship contribution statement

<span id="page-7-10"></span><span id="page-7-1"></span>**Osama Helal:** Supervision, Project administration. **Ahmed H. Zaki:** Writing – review & editing, Validation, Supervision. **Ahmed Nabih:** Software, Methodology, Investigation, Data curation.

<span id="page-7-2"></span>

## Data and code availability

<span id="page-7-3"></span>The public AN-Solver-01 repository contains the solver release [6]. The accompanying reproducibility archive supplies the 432-row CSV, worker manifests, source and input hashes, all Stage-1 samples, per-design quantiles, sensitivity tables, evidence CSV, prior snapshots, and the script used to regenerate the figures. The complete outputs are retained in versioned directories.

<span id="page-7-4"></span>

## Declaration of Competing Interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

<span id="page-7-7"></span><span id="page-7-5"></span>This placeholder declaration should be replaced by the official Elsevier Declaration of Interest form output before submission if required by Editorial Manager.

## Appendix A. Supporting information

<span id="page-7-6"></span>Supplementary data associated with this article can be found in the online version at [doi:10.1016/j.nxener.2026.101032](https://doi.org/10.1016/j.nxener.2026.101032).

<span id="page-7-9"></span><span id="page-7-8"></span><span id="page-7-0"></span>
