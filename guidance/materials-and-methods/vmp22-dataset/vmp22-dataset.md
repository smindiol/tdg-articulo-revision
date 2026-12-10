# VMP22 synthetic reference data

## Device corpus and reference

VMP22 concerns forward modeling of illuminated p–n solar cells. Base B uses DeltaPV synthetic references for CdTe, InP, Si and E1gen. Each device contributes a complete current–voltage trace and internal state profiles. The terminal and internal observables describe different aspects of the same simulated response.

## Historical partition and independent panel

Eligible historical devices had successful simulation status, a finite positive power conversion efficiency, an initial current deficit κ₀ = (Jgen − Jsc)/Jsc no greater than 0.15, and nodal convergence at the retained voltages. The 1,566/195/196 train/validation/test split was stratified by material, efficiency quintile and a principal-component tercile, using device rather than voltage as the unit and seed 42. The historical test split was reserved in VMP22. Each device has 500 nodes for potentials and 499 intervening faces for currents.

A frozen Sobol design, seed 262511, specified 200 independent DeltaPV simulations at 50 mV voltage spacing: 48 interiors, 40 near the diffusion-length ratio limit and 112 single-parameter perturbations of an anchor. The 112 perturbations covered lifetime, mobility, doping, thickness and E1gen bandgap. The retained comparison used 179 converged reference traces. Applying the historical admission rules to the retained panel yielded 168. The models were evaluated at frozen weights and training scales.

## Scope of the data

The study used synthetic reference profiles and current–voltage curves from historical validation and from an independently simulated panel of illuminated p–n devices. Both sets represent DeltaPV simulations. The measurements characterize agreement with the simulator for eligible references.

Source: [experimental record, §§2 and 6](../../../analysis/nightlab/VMP22/analisis/registro_experimental.md) and its linked split manifest and panel catalog.
