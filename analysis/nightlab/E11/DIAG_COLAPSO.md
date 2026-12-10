# E11 — diagnostic of the control's terminal-current sign collapse (2026-11-30)

Offline inference only (no training). Script `VMP23_estructura/diag_colapso.py`, launcher `launch_diag_colapso.sh`,
output `E11/diag_colapso.json` (ws `<almacenamiento-workstation>/TDG/E11_desde_cero/diag_colapso`). 195 val + 179 panel.
T = sum ave_dx (G - R) / Jgen from the predicted state (pilot.context), exactly as eval_e11_374.

## Findings
1. Where: the sign flips sit at V = 0-0.15 V, far below the MPP training window (window starts at 0.55-0.70 V on the
   collapsed devices). Inside the window the control's T is accurate even on the collapsed devices (median relative
   error 3.1e-4 at last epoch; all 2.3e-4). Outside it, 7.7e-2 on the collapsed devices.
2. Mechanism: at V ~ 0 the predicted recombination integral explodes on the collapsed devices (median IR_pred 1.63 vs
   IR_true 0.105, IG 0.995), so T = IG - IR < 0. The quasi-Fermi split extrapolates with errors of up to ~28 kT.
   The Robin correction does not cause it (T0 = T).
3. `all` also extrapolates wrongly at V ~ 0, but on the safe side: IR_pred ~ 6e-5 vs IR_true ~ 2e-2, so T ~ IG,
   about 2 % high. That is its Jsc MAE 0.67 mA/cm2 and FF MAE 2.4 pp on 374.
4. The PCE collapse is the full-curve reader: J(0) < 0 makes the first zero crossing near 0.06-0.09 V, so Voc and Pmax
   collapse. Pmax read only inside the MPP window: control last mean relative error 0.078 % (5 devices > 1 %),
   all last 0.079 % (4 devices > 1 %). Full-curve reader: control 4.55 % (21 > 1 %), all 0.077 % (4 > 1 %).
   Caveat: the window is centred on the TRUE Vmp, so the window-only reading uses oracle information.

## Consequence for E11
At equal training (epoch 500) the physics arm does not predict the MPP better; its advantage is how the network
extrapolates to voltages it was never trained on (V < window). Physics and data both live only on window states.
