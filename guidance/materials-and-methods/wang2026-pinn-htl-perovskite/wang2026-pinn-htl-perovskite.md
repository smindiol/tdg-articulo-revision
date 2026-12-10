# Physics Informed Neural Network Modeling for Hole Transport Layer Design in Perovskite Solar Cells

Jiazheng Wang<sup>1</sup> , Qing Han<sup>1</sup> , Qiang Lou<sup>1</sup> , Xinxin Xu<sup>1</sup> , Hao Zhang<sup>1</sup> , Haibiao Chen<sup>2</sup> , Gehan Amaratunga<sup>2</sup> , Yufeng Jin1\*, Hang Zhou1\*

<sup>1</sup>Guangdong Provincial Key Laboratory of In-Memory Computing Chips, School of Electronic and

Computer Engineering, Peking University, Shenzhen 518055, China 2 Institute of Critical Materials for Integrated Circuits, Shenzhen Polytechnic University, Shenzhen 518055, China.

E-mail: Hang Zhou (zhouh81@pkusz.edu.cn)

*Abstract***—A physics informed neural network (PINN) machine learning framework for designing the hole transport layer of perovskite solar cells is developed in this work. The PINN framework incorporates three classical semiconductor partial differential equations, the drift-diffusion, Shockley diode, and Shockley-Read-Hall recombination models, into the machine learning process. With a dataset of over 4,000 data points generated via detailed 1-D simulator solar cell simulator (SCAPS), the PINN refined model accurately predicts critical device parameters including Voc, short-circuit current density (Jsc), fill factor (FF), and PCE. This refinement enables physically consistent prediction and optimization of device performance, providing an interpretable, efficient pathway to develop high-efficiency and stable planar n-i-p perovskite photovoltaics.**

*Keywords—physics informed neural network, perovskite solar cells, hole transport layer, SCAPS simulations, inverse design* 

## I. INTRODUCTION

Perovskite solar cells (PSCs) have rapidly advanced in recent years, achieving a power conversion efficiency (PCE) of over 26.9% [1]. However, the efficiency of n-i-p PSCs slightly lag behind their inverted p-i-n counterparts, primarily due to the interface defects and mismatched energy band alignment at the interface between the perovskite absorber and the hole transport layer (HTL). These interface imperfections induce severe recombination losses, reduce open-circuit voltage (VOC), degrade fill factor (FF), and ultimately diminish device lifetime [2].

Traditional methods for optimizing the HTL/perovskite interface predominantly involve iterative experimentation and empirical parameter tuning. These trial-and-error approaches are inherently costly, labor-intensive, and often fail to adequately balance device efficiency and long-term stability [3]. Consequently, there is an urgent need for a predictive and physically consistent optimization strategy that can efficiently navigate the complex parameter space at this critical interface.

Recently, physics-informed neural networks (PINNs) have gained substantial traction in semiconductor device research due to their unique capability to seamlessly integrate fundamental physical principles into machine learning (ML) frameworks [4]. Unlike conventional ML models, PINNs explicitly embed governing equations such as Shockley diode equations, and Shockley-Read-Hall (SRH) recombination models, and drift-diffusion carrier transport equations. This explicit integration significantly enhances predictive accuracy, interpretability, and reliability in device design tasks.

Motivated by these advantages, we firstly propose a comprehensive PINN framework specifically designed for the optimization of the HTL/perovskite interface in PSCs. Utilizing a robust dataset comprising over 4,000 data points generated through detailed simulations with the widely used 1-D simulator SCAPS (Solar Cell Capacitance Simulator), our PINN model accurately predicts critical device parameters including Voc, short-circuit current density (Jsc), FF, and PCE, enabling highly efficient inverse interface design and significant improvements in both device efficiency and stability.

# II. METHODOLOGY, RESULTS AND DISCUSSION

Fig. 1a shows the detailed structure of the PSCs utilized in this study, composed of indium tin oxide (ITO), tin oxide (SnO2) as the ETL, formamidinium lead iodide (FAPbI3) as the absorber layer, a variable hole transport layer (HTL), and gold (Au) electrode. The SCAPS, a well-established onedimensional numerical solar cell simulator, was employed to model device performance [5]. Essential simulation parameters presented in Table I include interface defect density (Nt), HTL thickness (THTL), bandgap (Eg), electron affinity (χ), hole mobility (μe), and HTL doping density (NHTL). A comprehensive parameter space covering more than 4,000 distinct simulations was generated, providing a robust dataset for training the PINN.

TABLE I. PARAMETERS OF THE HTL USED FOR SIMULATION

| Variable T HTL (nm) | Minimum 100 | Maximum 300 | Steps 4 | Scale Linear |
|---------------------|-------------|-------------|---------|--------------|
| Eg (eV)             | 2.8         | 3.2         | 4       | Linear       |
| χ (eV)              | 2           | 2.4         | 4       | Linear       |
| μe (cm 2            |             |             |         |              |
| /v)                 | 1×10 -4     | 1×10 -2     | 4       | Linear       |
| N HTL (cm -3 )      | 1×10 15     | 1×10 19     | 4       | Linear       |
| N t (cm -3 )        | 1×10 12     | 1×10 14     | 4       | Linear       |

![](_page_1_Diagram_0.jpeg)

Fig. 1. (a) Schematic of the PSC structure simulated by SCAPS. (b) PINN architecture incorporating physical constraints.

The dedicated PINN architecture (Fig. 1b) uniquely integrates explicit physical constraints into the machine learning model through its custom-designed loss function. Specifically, three governing partial differential equations (PDEs) were embedded to enforce physical consistency of the predictions:

![](_page_1_Figure_5.jpeg)

dictions:
$$\nabla J = q(G - R_{SRH}), J = J_0 \left[ \exp \left( \frac{q\Phi}{kT} \right) - 1 \right] - J_{SC} \quad (1)$$

 !  " !  2

$$\frac{dn}{dttt} === \frac{\frac{\frac{11}}{q} \nabla\nabla J_nn ++G - R_{SRHHH} J_n}}{{{\frac{1}{{qq}}}}} === q\mu___nnEE + qqDD_D \nabla n \quad\quad (3)$$

In these equations, denotes total current density; represents electronic charge; is the generation rate of carriers; refers to Shockley-Read-Hall recombination, modeling recombination loss due to interface defects; - indicates dark saturation current density; is the electric potential; is thermal energy; - is the short-circuit current density; n and p denote electron and hole concentrations, respectively; is the intrinsic carrier concentration; " and are electron and hole lifetimes; &" and (" are electron mobility and diffusion coefficients; and ' is the electric field within the device.

To embed these physical constraints during model training, a composite loss function was constructed as:

ℒ-.-/0 ℒ1.230 4!ℒ<sup>567</sup> 8.9 4ℒ<sup>567</sup> :79 4;ℒ<sup>567</sup> << 4 where ℒ1.230 denotes mean squared error (MSE) between predicted and SCAPS-simulated values for device-level metrics such as VOC, JSC, FF, and PCE. The terms ℒ<sup>567</sup> 8.9 , ℒ<sup>567</sup> :79 , ℒ<sup>567</sup> << represent physics-based loss components for each output, calculated as the squared difference between the neural network's prediction and the value expected from the corresponding physical equation. Specifically, these constraints enforce the consistency of Voc with the Shockley diode equation, JSC with photogenerated current under shortcircuit conditions, and FF with maximum power point characteristics. The coefficients 4! , 4 , and 4; are tunable weights that balance empirical accuracy and physical compliance. This formulation enables the model to learn representations that are both data-driven and physically

![](_page_1_Figure_14.jpeg)

plausible, improving prediction robustness under extrapolation.

 Embedding these PDEs within the PINN significantly enhances the physical interpretability, accuracy, and reliability of the model predictions compared to conventional neural networks, which, as reported in recent studies, typically achieve lower accuracy for such task [6]. The trained PINN demonstrates excellent predictive capability on the test dataset, as illustrated in Fig. 2a-d. Specifically, the model achieves Coefficient of Determination (R<sup>2</sup> ) values of 0.9966, 0.9682, 0.9932, and 0.9965, with corresponding mean absolute errors (MAE) of 0.0027 V, 0.0581 mA/cm<sup>2</sup> , 0.2931%, and 0.1191% for Voc, Jsc, FF, and PCE, respectively. Such accurate performance validates the PINN as a robust and reliable predictive framework. The slightly lower R<sup>2</sup> value for JSC prediction may be attributed to its higher sensitivity to input parameter fluctuations and intrinsic simulation noise in the dataset.

Fig. 2. PINN regression performance on test data for (a) Voc, (b) Jsc, (c) FF, and (d) PCE.

To quantitatively elucidate the physical drivers of device performance, a Pearson correlation coefficient heatmap was constructed (shown in Fig. 3a), where the color scale directly indicates the strength and direction of correlation between each input and output feature—green for negative, blue for positive, and the numerical value shown in each cell. It clearly reveals that the VOC is most strongly correlated with the Eg and the χ, supporting the mechanism that energy level alignment and interface chemistry are critical for suppressing recombination and enhancing built-in potential. The Jsc exhibits its strongest association with THTL and μe, while FF is primarily governed by NHTL and Nt, highlighting how charge transport and recombination dictate these parameters.

Fig. 3. (a) Pearson correlation heatmap between input and output features. (b) SHAP summary plot showing input feature contributions to PCE.

 To move beyond linear effects, SHapley Additive exPlanations (SHAP) analysis was employed, as shown in Fig. 3b, where each point represents a sample, the horizontal axis shows the SHAP value (feature contribution to PCE), and the color denotes the actual feature value [7]. This figure principle enables interpretation of both the magnitude and direction of each feature's effect. The plot demonstrates that moderate values of Eg and χ yield the highest positive SHAP contributions to PCE, in agreement with the heatmap; excessively low or high values introduce recombination or transport barriers, thereby reducing performance.

 Secondary effects from THTL, μe, and Nt are also evident, corresponding to their physical influence on current extraction and loss mechanisms. By integrating correlation and SHAP analyses, and by explicitly referencing and explaining each figure's legend and axes, a comprehensive, physics-grounded understanding is established regarding how each parameter governs photovoltaic output, providing a rational foundation for targeted device optimization.

Fig. 4. Two-dimensional performance landscapes for (a) Voc, (b) Jsc, (c) FF, and (d) PCE, with optimal regions highlighted.

 To evaluate the impact of multi-parameter on the device performance parameters, coupling analyses were conducted for the four key photovoltaic outputs (Voc, JSC, FF, and PCE) using the trained PINN, with the two-dimensional heat map results plotted in Fig. 4a-d. Each of these figures presents a two-dimensional performance landscape, where the axes correspond to pairs of the most influential input features for the respective output, and the color gradient represents the predicted output value. The red lines denote the global optimum within the parameter space, providing a visual guide to the best device configurations. For Voc, the analysis identifies a pronounced synergy between the HTL bandgap and interfacial composition, with the optimum occurring at intermediate values, consistent with the need for balanced energetic alignment. Specifically, in Fig. 4a, the two red ridges at high χ and Eg indicate a near-degenerate optimum: increasing Eg and χ deepens the HTL valence band, which helps suppress interfacial recombination, but if it becomes too deep a hole-injection barrier emerges—hence two trade-off paths

 In the case of Jsc, the highest current is achieved through simultaneous optimization of thickness and mobility, but only within a window that avoids excessive recombination associated with extreme thickness values. The FF landscape highlights the importance of minimizing defect density and fine-tuning HTL doping, as both factors directly impact series resistance and recombination losses. The PCE landscape exhibits a sharp optimum that closely mirrors the combined Voc and Jsc trends, underscoring the narrow parameter window required for true efficiency maximization.

![](_page_2_Figure_2.jpeg)

Fig. 5. Simulated J-V curves before and after parameter optimization.

 Based on the optimal parameters indicated by the coupling analysis, device simulations were performed in SCAPS, and the resulting J-V curves (Fig. 5) demonstrate a notable increase in PCE from 23.19% to a PINN-optimization maximum of 26.05%. This efficiency improvement can be attributed to enhanced band alignment, optimal carrier extraction, and minimized non-radiative losses at the interface, validating the effectiveness of the PINN-guided, physicsinformed design strategy for advancing perovskite solar cells performance.

![](_page_2_Figure_6.jpeg)

#### III. CONCLUSION

 We demonstrate that PINN incorporating PDEs enables accurate, physically grounded optimization of HTL/perovskite interfaces in PSCs. This approach ensures model predictions adhere to device physics, accelerates inverse design, and delivers substantial efficiency gains. Our results establish a robust, interpretable tool for advancing next-generation perovskite photovoltaic device engineering.

### ACKNOWLEDGMENT

J.W. and Q.H. contributed equally to this work. This work is supported by Guangdong Provincial Key Laboratory of In-Memory Computing Chips (2024B1212020002), and by Shenzhen Science and Technology Innovation Committee (GJHZ20240218113959009, KJZD20230923115005009).
