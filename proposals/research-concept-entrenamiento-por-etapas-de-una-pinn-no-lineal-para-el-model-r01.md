<!-- proposal-workspace:artifact:v1 -->
# Entrenamiento por etapas de una PINN no lineal para el modelado directo de celdas solares de película delgada con el sistema acoplado de Poisson y deriva-difusión

## Desbalance inicial de las pérdidas y fase previa de ajuste solo con datos

Entrenamiento por etapas de una PINN no lineal para el modelado directo de celdas solares de película delgada con el sistema acoplado de Poisson y deriva-difusión. Desbalance inicial de las pérdidas y fase previa de ajuste solo con datos. En el sistema acoplado las pérdidas físicas parten con magnitudes de hasta $10^{10}$, de modo que un solo término domina el gradiente y la red no ajusta las tres salidas, que son los potenciales $(\phi, \phi_n, \phi_p)$, y se concentra en una parte que no puede resolver. La hipótesis, apoyada en experimentación propia previa que debe volver a probarse, es que ajustar primero con datos de ∂PV, con las pérdidas físicas apagadas, deja los errores iniciales de las pérdidas físicas en rangos comparables antes de activarlas. La receta normaliza entradas, salidas y residuos con la escala de Debye de ∂PV, equilibra las pérdidas por término, optimiza los pesos $\lambda$ con un estudio persistente y reanudable de Optuna, y refina con L-BFGS como método de segundo orden. Se comparan siempre dos arquitecturas: una MLP base con activación no lineal, porque las curvas son complejas, y una segunda arquitectura distinta a la MLP y recomendada por la literatura. El alcance de esta revisión es solo el problema directo, y el problema inverso queda fuera.

## Paper Guide Reference

### guidance/paper-guide/chen2024-brdr-self-adaptive-weights/chen2024-brdr-self-adaptive-weights.md

# Self-adaptive weights based on balanced residual decay rate for physics-informed neural networks and deep operator networks

Wenqian Chen<sup>a</sup>, Amanda A. Howard<sup>a</sup>, Panos Stinis<sup>a,\*</sup>

<sup>a</sup> *Advanced Computing, Mathematics and Data Division*  
*Pacific Northwest National Laboratory*  
*Richland, WA 99354, USA*

# Abstract

Physics-informed deep learning has emerged as a promising alternative for solving partial differential equations. However, for complex problems, training these networks can still be challenging, often resulting in unsatisfactory accuracy and efficiency. In this work, we demonstrate that the failure of plain physics-informed neural networks arises from the significant discrepancy in the convergence rate of residuals at different training points, where the slowest convergence rate dominates the overall solution convergence. Based on these observations, we propose a pointwise adaptive weighting method that balances the residual decay rate across different training points. The performance of our proposed adaptive weighting method is compared with current state-of-the-art adaptive weighting methods on benchmark problems for both physics-informed neural networks and physics-informed deep operator networks. Through extensive numerical results we demonstrate that our proposed approach of balanced residual decay rates offers several advantages, including bounded weights,

\*Corresponding author

*Email addresses:* wenqian.chen@pnnl
