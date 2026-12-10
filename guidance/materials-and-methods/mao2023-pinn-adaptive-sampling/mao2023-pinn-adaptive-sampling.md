# Physics-informed neural networks with residual/gradient-based adaptive sampling methods for solving partial differential equations with sharp solutions<sup>∗</sup>

Zhiping MAO<sup>1</sup>, Xuhui MENG<sup>2,†</sup>

- School of Mathematical Sciences, Fujian Provincial Key Laboratory of Mathematical Modeling and High-Performance Scientific Computing, Xiamen University, Xiamen 361005, Fujian Province, China;

Mathematics and Statistics, Huazhong University of Science and Technology, Wuhan 430074, China

(Received Jan. 25, 2023 / Revised Mar. 10, 2023)

**Abstract** We consider solving the forward and inverse partial differential equations (PDEs) which have sharp solutions with physics-informed neural networks (PINNs) in this work. In particular, to better capture the sharpness of the solution, we propose the adaptive sampling methods (ASMs) based on the residual and the gradient of the solution. We first present a residual only-based ASM denoted by ASM I. In this approach, we first train the neural network using a small number of residual points and divide the computational domain into a certain number of sub-domains, then we add new residual points in the sub-domain which has the largest mean absolute value of the residual, and those points which have the largest absolute values of the residual in this sub-domain as new residual points. We further develop a second type of ASM (denoted by ASM II) based on both the residual and the gradient of the solution due to the fact that only the residual may not be able to efficiently capture the sharpness of the solution. The procedure of ASM II is almost the same as that of ASM I, and we add new residual points which have not only large residuals but also large gradients. To demonstrate the effectiveness of the present methods, we use both ASM I and ASM II to solve a number of PDEs, including the Burger equation, the compressible Euler equation, the Poisson equation over an L-shape domain as well as the high-dimensional Poisson equation. It has been shown from the numerical results that the sharp solutions can be well approximated by using either ASM I or ASM II, and both methods deliver much more accurate solutions than the original PINNs with the same number of residual points. Moreover, the ASM II algorithm has better performance in terms of accuracy, efficiency, and stability compared with the ASM I algorithm. This means that the gr\* Citation: MAO, Z. P. and MENG, X. H. Physics-informed neural networks with residual/gradient based adaptive sampling methods for solving partial differential equations with sharp solutions. *Applied Mathematics and Mechanics (English Edition)*, **44**(7), 1069–1084 (2023) <https://doi.org/10.1007/s10483-023-2994-7>

† Corresponding author, E-mail: xuhui\_meng@hust.edu.cn

Project supported by the National Key R&D Program of China (No. 2022YFA1004504), the National Natural Science Foundation of China (Nos. 12171404 and 12201229), and the Fundamental Research Funds for Central Universities of China (No. 20720210037)

©The Author(s) 2023

and efficiency of the adaptive sampling procedure as well as the accuracy of the solution. Furthermore, we also employ the similar adaptive sampling technique for the data points of boundary conditions (BCs) if the sharpness of the solution is near the boundary. The result of the L-shape Poisson problem indicates that the present method can significantly improve the efficiency, stability, and accuracy.

Key words physics-informed neural network (PINN), adaptive sampling, highdimension, L-shape Poisson equation, accuracy

Chinese Library Classification O343

2010 Mathematics Subject Classification 74J05, 74J25

## 1 Introduction

Deep learning methods (e.g., deep neural network (DNN)) have recently achieved great progress in extensive fields including speech recognition, natural language processing, and image recognition analysis[1–6]. Most recently, the DNN has also been extended to encode physical laws (e.g., mass/momentum/energy conservation law) in the form of partial differential equations (PDEs), which yields the physics-informed neural networks (PINNs)[7], to solve PDEs; see Refs. [7]–[16] and references therein. The PINN can solve the forward problems of PDEs and discover the unknown parameters (mathematical modeling). And it has become a powerful tool in various applications, such as fluid mechanics[17–19], hydrogeophysics[14], transport phenomena in porous media[13], and compressible Euler equations[20–21], since the PINN algorithm has several advantages compared with the classical numerical methods: (i) the algorithm of PINN is easy coding with the help of auto-differentiation[22]; (ii) it is a meshless method which can easily deal with complex geometric problems; (iii) PINNs can also solve high-dimensional problems without suffering curse of dimensionality; (iv) it is efficient to solve inverse problems (e.g., learning the model parameters).

An important step and a frequently asked question for PINNs are about the sampling of the residual points. The distribution of the residual points has a significant influence on the efficiency and accuracy of the PINN algorithm. For instance, it has been shown in Ref. [20] that a cluster distribution by using more residual points around the discontinuity results in more accurate solutions. However, the cluster distributions of the residual points used in Ref. [20] are based on a prior knowledge of the solution which is usually not available. To resolve this issue, several effects have been made by using adaptive methods similar to the adaptive mesh refinement methods used in the conventional numerical methods for problems with discontinuous solutions[23–26]. A basic idea of the adaptive mesh refinement methods is to refine the grids near the discontinuities based on the gradient of the numerical solutions, which can significantly enhance the accuracy as well as reduce the computational cost. To this end, a residual-based adaptive refinement method was proposed in Ref. [16], and later a similar refinement method[27] is proposed based on both the residual and the gradient of the residual. Recently, a kind of sampling method by using the probability density function related to the residual was developed in Ref. [28]. Similarly, from the point view of probability, Gao et al.[29] developed a failure-informed self-adaptive sampling method (ASM) using failure probability based indicator. We can also refer the adaptive causal sampling method and the weighted ASM[30–31] .

The aforementioned ASMs are all residual based, namely, these adaptive methods only use the information of the residual. However, the gradient of the (predicted) solution is also an important and potential estimator in detecting the discontinuity and then determining the new residual points. Motivated by this reason, we propose the ASMs based on the residual and/or the gradient of the solution for problems which have sharp solutions. More precisely, we develop a residual only-based ASM and an ASM based on both the residual and the gradient of the solution. We point out here that the difference between the proposed method and the one

proposed in Ref. [27] is that the gradient of the predicted solution is used, while the gradient of the residual (i.e., the gradient of the equation) is used in Ref. [27]. However, it is computationally expansive to calculate the gradient of the residual in deep learning. We use both ASMs to several linear and nonlinear equations including the Burgers equation, the compressible Euler Equation, the Poisson equation over an L-shape domain as well as the high-dimensional Poisson equation. All numerical results indicate that the residual/gradient-based method has better performance than the residual only-based method in terms of stability, efficiency, and accuracy. Moreover, for problems whose solutions have sharpness near the boundary, we also employ similar adaptive techniques for the boundary data points resulting in more accurate and stable solutions.

The rest of the paper is organized as follows. The adaptive sampling algorithms are presented in Section 2, with several examples in Section 3 to demonstrate its effectiveness. Finally, a summary with some discussion is displayed in Section 4.

## 2 Methodology

We present in this section the basic idea of ASM and consequently two ASM algorithms. We begin by introducing the algorithm of PINNs. In PINNs, the loss consists of two parts, namely, the loss of the residual and the loss of data,

$$L = \omega_R L_R + \omega_D L_{\text{data}},$$

where  $L_R$  is the mean square of the residuals for PDEs defined by

$$L_R = \frac{1}{N_R} \sum_i R_i^2,$$

and  $L_{\text{data}}$  corresponds to the data defined by

$$L_{\text{data}} = \frac{1}{N_{\text{D}}} \sum_i^{N_{\text{D}}} (u_i^{\text{data}} - u_i^N)^2,$$

where the data can be the initial/boundary conditions (ICs/BCs) or any other available data,  $N_\psi$  and  $\omega_\psi$  ( $\psi = R, D$ ) are the number and weight for each component, respectively. A schematic of the PINNs is shown in Fig. 1.

We then introduce how to adaptively add residual points based on the residual and the gradient of the solution. We first introduce the residual only-based ASM denoted by ASM I, which is similar to the residual-based adaptive refinement method proposed in Ref. [16] except that in ASM I, we use domain decomposition and compute the mean value of the residual for each sub-domain, i.e.,  $E_i$ ,  $i = 1, 2, \dots, S$ , and then obtain the new residual points in the sub-domain which has the largest absolute value of the residuals. The details of the algorithm are given in Algorithm 1. We point out here that the use of the mean value of the residual for each sub-domain can eliminate the occasionality of bad residual points and make the iteration procedure of the adaptive sampling step more stable.

Algorithm 1 Residual only-based ASM I

Step 1 Train the PINNs based on the residual point set  $\mathcal{T}$ .

Step 2 Divide the computational domain into  $S$  sub-domains  $\Omega_i$ ,  $i = 1, 2, \dots, S$ , and then compute the mean value  $(E_i, i = 1, 2, \dots, S)$  of the absolute value of the residual  $(R)$ , namely,

$$E_i = \int_{\Omega_i} |R| dx,$$

by using the Gaussian quadrature method for each sub-domain (see Fig. 2 for a one-dimensional (1D) representative case).

![](_page_3_Diagram_2.jpeg)

**Fig. 1** Schematic of PINNs. Yellow dots: inputs of the neural network; blue dots: activation function; green dots  $\tilde{w}$ : outputs of the neural network (which is used to approximate the solution of the PDE); orange dots: differential operator;  $R$  represents the residual of the PDE, and  $L_{\text{data}}$  represents the mismatch of data, where the data can be BCs/ICs or any other available data (color online)

**Step 3** Let  $\mathcal{E}_{\max}$  denote the largest mean value of the PDE residuals for all sub-domains, i.e.,  $E_{\max} = \max_{i=1,2,\dots,S}\{E_i\}$ . If  $\mathcal{E}_{\max} < \mathcal{E}_c$ , iteration stops ( $\mathcal{E}_c$  is a user-defined convergence criterion). Otherwise, randomly sample  $\mathcal{M}$  data in the sub-domain which has the largest  $\mathcal{E}$ , and then compute the residuals for the selected points. Add  $m_R$  points which have the largest absolute value of the residuals in the residual point set  $\mathcal{T}$ .

Step 4 Repeat Steps 1–3.

![](_page_3_Figure_6.jpeg)

**Fig. 2** Schematic for the computation of mean value of the absolute value ( $\mathcal{E}$ ) in a sub-domain. Based on the Gaussian quadrature,  $\mathcal{E}$  is calculated as  $\mathcal{E} = \frac{1}{x_c - x_b} \int_{x_b}^{x_c} |R(x)| dx \approx \frac{1}{x_c - x_b} \sum_i^N \omega_i |R(x_i)|$ , where  $x_i$  are the Gauss quadrature points (blue dots), and  $\omega_i$  ( $i = 1, 2, \dots, N$ ) are the Gauss quadrature weights with  $N$  being the number of the quadrature points (color online)

As mentioned previously, only the residual may be not good enough to find good new added residual points, especially for problems that have steep solutions. As we know, the gradient of the solution can be used to measure the sharpness of the solution. Therefore, we propose a new adaptive sampling based on both the residual and the gradient of the solution. The procedure

is similar to that proposed in Algorithm 1 except that we add new  $m_R$  and  $m_{\nabla u}$  residual points where the residual and the gradients of the solution are large. See the detail in Algorithm 2. If  $m_{\nabla u} = 0$ , it degenerates to the ASM I algorithm.

Algorithm 2 Residual/gradient-based ASM (ASM II)Step 1 Train the PINNs based on the residual point  $\mathcal{T}$ .

Step 2 Divide the computational domain into  $S$  sub-domains  $\Omega_i$ ,  $i = 1, 2, \dots, S$ , and then compute the mean value  $(E_i, i = 1, 2, \dots, S)$  of the absolute value of the residual  $(R)$  and the mean value  $(E_i, i = 1, 2, \dots, S)$  of the absolute value of the gradient of the solution  $(\nabla u)$ , namely,

$$E_i = \int_{\Omega_i} |R| \, dx, \quad E_i = \int_{\Omega_i} |\nabla u| \, dx,$$

by using the Gaussian quadrature method for each sub-domain.

**Step 3** Let  $\mathcal{E}_{\max} = \max_{i=1,2,\dots,S}\{\mathcal{E}_i\}$  and  $E_{\max} = \max_{i=1,2,\dots,S}\{E_i\}$ . If  $\mathcal{E}_{\max} < \mathcal{E}_c$ , iteration stops. Otherwise, randomly sample  $\mathcal{M}$  data in the sub-domain which has the largest  $\mathcal{E}$  and the largest  $E$ , and then compute the residuals and gradients for selected points. Add  $m_R$  points which have the largest  $|R|$  and  $m_{\nabla u}$  points which have the largest  $|\nabla u|$  in the residual point set  $\mathcal{T}$ .

Step 4 Repeat Steps 1–3.

## 3 Results and discussion

To demonstrate the effectiveness of the present methods, we present in this section several numerical examples for the problems which have sharp solutions. In particular, we consider the forward and inverse problems of the Burgers equation in Subsection 3.1 and Subsection 3.2, respectively. We then solve the compressible Euler equation in Subsection 3.3, and the Poisson equation over an L-shape domain and the high-dimensional Poisson equation in Subsection 3.4 and Subsection 3.5, respectively.

### 3.1 Burgers equation

We begin by considering the forward problem of the Burgers equation, namely, we shall solve the following equation:

$$\begin{cases} \partial_t u + u \partial_x u = \nu \partial_x^2 u, & x \in (-1, 1), & t \in [0, 1], \\ u(x, 0) = -\sin(\pi x), & & (1) \\ u(-1, t) = u(1, t) = 0 \end{cases}$$

using the present methods, where  $u$  is the fluid velocity, and  $\nu$  ( $= 0.01/\pi$ ) corresponds to the kinematic viscosity. It is well known that though the IC is smooth, the solution to the Burgers equation becomes sharp at  $x = 0$  as time evolves.

We first use 2 000 randomly sampled residual points and 100 randomly sampled initial points and 200 randomly sampled boundary points for the initial training, and add the training points according to the present ASM algorithms. The architecture of the neural networks is  $4 \times 40$  ( $w \times l$ ,  $w$  and  $l$  denote the depth and width of the DNN, respectively). At each iteration, we first train the neural network using the Adam optimizer and then transfer to the limited-Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) optimizer if the loss is less than  $2 \times 10^{-3}$  or the number of epoches of Adam optimizer reaches 10 000. The learning rate for the Adam optimizer is  $8 \times 10^{-4}$ . The computational domain is divided into  $x \times t = 40 \times 20$  uniform sub-domains, and the number of the Gaussian quadrature points in each domain is set as  $4 \times 4$ . In addition,  $\mathcal{M} = 80$ ,  $\mathcal{E}_c = 0.5\%$ , and we set  $m_R = 2$  for ASM I while set  $m_R = 1$ ,  $m_{\nabla u} = 1$  for ASM II.

We find that the distributions of the added points by using ASM I and ASM II are quite similar, and then we only show the distribution of the added points for the case of ASM I in Fig. 3(a). It is interesting to find that almost of all the added residual points are located around  $x = 0$  (green cross in Fig. 3(a)), and it clearly enhances the predictive accuracy for the PINNs. The predictions of  $u$  at  $t = 0.9$  are shown in Fig. 3(b) for both the cases of ASM I and ASM II. For the purpose of comparison, we also randomly select 2 140 residual points and train the PINNs without using the ASM; see the blue dotted line in Fig. 3(b). Clearly, we observe that the solutions obtained by using ASM I and ASM II agree quite well with the reference solution while there is a big gap between the solution obtained without ASM and the reference solution. In addition, the convergence of the relative  $L^2$  error for  $u$  shows that the relative  $L^2$  error decreases asymptotically as the number of added residual points increases.

![](_page_5_Figure_3.jpeg)

**Fig. 3** Results for the forward problem of Burgers equation. For ASM I,  $m_R = 2$ , while for ASM II,  $m_R = 1$ , and  $m_{\nabla u} = 1$ . (a) A representative distribution of the residual points for solving the Burgers equation. Black dots: initial residual points; green cross: added residual points. (b) Comparison between the solutions from the present method and the reference solution. Dotted line: PINN solution using 2140 random residual points without using the ASM; dash-dotted line: PINN solution using ASM I. (c) Convergence of the relative  $L^2$  error using ASM I (blue solid line with circles) or ASM II (red dashed line with squares). The results are the mean values of the relative  $L^2$  errors obtained from 10 runs (color online)

We further proceed to investigate the effect of the number of sub-domains and the quadrature points on the predictive accuracy. We found that larger numbers of the sub-domains and quadrature points give better prediction. We present one case with ASM I (here we set  $m_R = 1$ ) to demonstrate the effect of the number of sub-domains and the quadrature points. We test a

set of randomly sampled initial residual points with two different setups for the sub-domain and quadrature points: (1)  $x \times t = 20 \times 10$  uniform sub-domains with  $x \times t = 4 \times 4$  quadrature points in each sub-domain, (2)  $x \times t = 20 \times 10$  uniform sub-domains with  $x \times t = 5 \times 5$  quadrature points in each sub-domain. The result shown in Table 1 indicates that increasing the number of the sub-domains and quadrature points would improve the predictive accuracy.

**Table 1** Results for the forward problem of Burgers equation using ASM I ( $m_R = 1$ ): relative  $L^2$  errors for  $u$  by using different numbers of sub-domains and quadrature points. The numbers in the first parenthesis of the brace represent the numbers of sub-domains in the form of  $x \times t$ , and those of the second parenthesis are the numbers of quadrature points in each sub-domain ( $x \times t$ )

|                      | $\{(20 \times 10), (4 \times 4)\}$ | $\{(20 \times 10), (5 \times 5)\}$ | $\{(40 \times 20), (4 \times 4)\}$ |
|----------------------|------------------------------------|------------------------------------|------------------------------------|
| Added points         | 14                                 | 64                                 | 44                                 |
| Relative $L^2$ error | 2.02%                              | 1.29%                              | 0.68%                              |

### 3.2 Inverse problem of Burgers equation

In the previous example, we find that the results obtained by using ASM I and ASM II are quite similar to each other from the point view of stability, accuracy, and efficiency. To investigate how the gradient of the solution affects the adaptive sampling, we now consider the inverse problem of Burgers equation, i.e., we would like to learn the value of the viscosity  $\nu$  with data of  $u$  comparing the ASM II with ASM I.

Initially, we use 1000 randomly distributed residual points and 1000 randomly distributed data as well as 100 randomly sampled points for the IC and 200 randomly sampled points for both BCs. The architecture of the neural networks is the same as the forward problem of Burgers equation, i.e.,  $4 \times 40$ . At each iteration, we first train the neural network using Adam optimizer with max epoch 8000. The Adam optimizer stops if the loss is less than  $10^{-3}$ . If the number of epochs using Adam is less than 1000, the L-BFGS optimizer is then activated. The learning rate for the Adam is  $10^{-3}$ . The computational domain is divided into  $x \times t = 40 \times 20$  uniform sub-domains, and the number of the Gaussian quadrature points in each domain is set as  $4 \times 4$ ,  $\mathcal{M} = 80$ ,  $\mathcal{E}_c = 0.9\%$ , and we set  $m_R = 2$  for ASM I, while set  $m_R = 1$ ,  $m_{\nabla u} = 1$  for ASM II. The initial value of  $\nu$  is set to be  $0.02/\pi$ .

We point out here that in the implementation, we set  $\nu = \hat{\nu} \times 0.01/\pi$ , and learn the value of  $\hat{\nu}$  in practice. We show representative cases for the convergence of the learned values of  $\nu$  by using ASM I and ASM II in Fig. 4. We observe that it is more efficient and stable by using ASM II compared with ASM I. Furthermore, we run the code 10 times and present the average number of added points and the relative error for the value of  $\nu$  in Table 2 showing that it is more accurate by using ASM II. We conclude in this subsection that the ASM based on both residual and the gradient of the solution improves the stability and efficiency of the training procedure and the accuracy of the prediction.

#### 3.3 Euler equation

To demonstrate the present ASM for discontinuous problems, we now consider a multi-physics problem, i.e., the following 1D Euler equation:

$$\partial_t U + \partial_x f = 0, \quad x \in [0, 1], \quad t \in [0, 2], \quad (2)$$

where

$$U = \begin{cases} \rho, & f = \begin{cases} \rho u, \\ p + \rho u, \\ u(p + E), \end{cases}$$

![](_page_7_Figure_2.jpeg)

**Fig. 4** Results for the inverse problem of Burgers equation. For ASM I,  $m_R = 2$ , while for ASM II,  $m_R = 1$ , and  $m_{\nabla u} = 1$ . A representative comparison of the convergence of the learned  $\nu$  between the cases of ASM I and ASM II, showing that the learned value of  $\nu$  obtained by using ASM I converges to the reference  $\nu$  much fast than that of ASM II (color online)

**Table 2** Results for the inverse problem of Burgers equation. For ASM I,  $m_R = 2$ , while for ASM II,  $m_R = 1$ ,  $m_{\nabla u} = 1$ . Average numbers of added points and relative errors for the coefficient  $\nu$  using ASM I and ASM II run 10 times for each case

|                                | ASM I               | ASM II              |
|--------------------------------|---------------------|---------------------|
| Average number of added points | 36                  | 31                  |
| Relative error for $\nu$       | $(8.95 \pm 4.95)\%$ | $(5.60 \pm 2.20)\%$ |

in which  $\rho$  is the fluid density,  $u$  is the velocity, and  $p$  is the pressure. In the present study, we consider the ideal poly-tropic gas as

$$p = (\gamma - 1) \left( E_t - \frac{1}{2}\rho u^2 \right),$$

where  $\gamma = 1.4$  is the adiabatic index, and  $E_t$  is the total energy. We consider the Riemann problem with an initial shock at  $x = 0.5$ , i.e., the ICs are given by

$$(\rho_1, u_1, p_1) = (1.4, 0.1, 1.0), \quad (\rho_r, u_r, p_r) = (1.0, 0.1, 1.0), \quad (3)$$

where  $l$  and  $r$  denote the left and right parts divided by the shock, respectively. In addition, the Dirichlet BCs are imposed on the left and right boundaries. The exact solutions for this problem read as follows:

$$u(x, t) = 0.1, \quad p(x, t) = 1.0, \quad \rho(x, t) = \begin{cases} 1.4, & x < 0.5 + 0.1t, \\ 1.0, & x > 0.5 + 0.1t. \end{cases}$$

We first employ 200 random initial residual points to train the PINNs, which have 6 layers with 20 neurons per layer. In addition, the learning rate for the Adam is set as  $10^{-3}$ . The whole domain is divided into  $x \times t = 10 \times 10$  sub-domains, and we use  $x \times t = 10 \times 10$  Gaussian

quadrature points in each sub-domain. We use ASM II and set

$$\mathcal{M} = 40, \quad m_R = 1, \quad m_{\nabla u} = 1, \quad \mathcal{E}_c = 10^{-3}.$$

The total number of added residual points is 236. As we can see in Fig. 5(a), all the added points are near the discontinuity, which means that the ASM II can not only roughly detect the location of the discontinuity but also resolve the issue of the discontinuity automatically, resulting in an accurate prediction for the density  $\rho$  (see Fig. 5(d)). To further demonstrate the effectiveness of the gradient of the solution for detecting the discontinuity, here we conduct a comparison case in which we do not take the advantage of the gradient, i.e., we use ASM I with parameters

$$\mathcal{M} = 40, \quad m_R = 1, \quad \mathcal{E}_c = 10^{-3}.$$

The numbers of sub-domains as well as the quadrature points are kept the same as the previous case. The number of added points is 71 (see Fig.5(b)), which is about twice the case

![](_page_8_Figure_6.jpeg)

**Fig. 5** Results for the Euler equation, where  $m_R = 1$  with ASM I while  $m_R = m_{\nabla u} = 1$  with ASM II. (a) Distribution of the residual points for solving the Euler equation using ASM II (the total number of the residual points is 236). Black dots: initial residual points; green cross: added residual points. (b) Distribution of the residual points using ASM I (the total number of the residual points is 271). (c) Comparison between the solutions for  $\rho$  obtained by using ASM I and ASM II at  $t = 2$ . (d) Comparison between the solutions for  $\rho$  obtained by using ASM II and the analytic solution at  $t = 2$ . Blue dashed line: average value for 10 runs with 236 random residual points without the ASM (color online)

with ASM II. We observe that most of the added points are not near the shock, leading to the slow convergence in this case. In addition, when we compare the predicted density obtained by using ASM I with the analytic solution, small fluctuations can be observed on the right side of the shock, which does not exist in the case when using ASM II (see Fig. 5(c)). Furthermore, we also show the results for different  $\mathcal{E}_c$  (i.e., 5% and 1% in Fig. 5(d)). We see that the location of the predicted discontinuity for  $\mathcal{E}_c = 5\%$  differs from the analytic result. As we decrease  $\mathcal{E}_c$  to 1%, the discontinuity is well captured although small oscillations are observed near the left part of the discontinuity. If we further use a smaller  $\mathcal{E}_c = 10^{-3}$ , the discontinuity becomes perfectly captured. Moreover, the oscillations near the discontinuity are also eliminated.

We also investigate how the number of sub-domains affects the performance of ASM I by increasing the number of sub-domains to  $x \times t = 20 \times 10$  while fixing the number of quadrature points. Almost all the added points (the total number is 223) are very close to the shock, which helps resolve the sharp interface (see Fig. 6(a)) issue. In addition, the predicted density profile is in good agreement with the analytic solution (see Fig. 6(b)), which is reasonable because the computational error for the mean residual becomes smaller in smaller sub-domains with the same quadrature points, which aids to detect the discontinuity. The above results indicate that the gradient of solution is capable of detecting the discontinuity efficiently.

![](_page_9_Figure_4.jpeg)

**Fig. 6** Results for the Euler equation using sub-domains  $x \times t = 20 \times 10$ , where  $m_R = 1$  with ASM I while  $m_R = m_{\nabla u} = 1$  with ASM II. (a) Distribution of the residual points for the Euler equation using the PINN. Black dots: initial residual points; green cross: added residual points. (b) Comparison between the solutions for  $\rho$  obtained by using ASM and the analytic solution at  $t = 2$  (color online)

#### 3.4 Poisson equation over an L-shape domain

Consider the following Poisson equation over an  $L$ -shaped domain  $\Omega = [-1, 1]^2 \setminus [0, 1]^2$ :

$$-\Delta u(x, y) = 1, \quad (x, y) \in \Omega, \quad u(x, y) = 0, \quad (x, y) \in \partial\Omega.$$

We initially sample 400 randomly distributed residual points for all cases. For the BCs, we sample 120 randomly distributed points for either ASM I or ASM II. The architecture of the neural networks is again  $4 \times 40$ . Similar to the case of the forward problem of Burgers equation, at each iteration, we first train the neural network using the Adam optimizer with max epoch  $10\,000$  and learning rate  $10^{-3}$ , then apply the L-BFGS optimizer if the loss is less than  $10^{-3}$ . For the division of the sub-domains, we initially divide a square domain  $[-1, 1]^2$  into  $x \times y = 25 \times 25$  uniform sub-domains, and then delete the sub-domains that are in the domain  $[0, 1]^2$ . The number of the Gaussian quadrature points in each domain is set as  $12 \times 12$ .

The other parameters are set to be  $\mathcal{M} = 80$ ,  $\mathcal{E}_c = 3\%$ , and  $m_R = 2$  for ASM I while  $m_R = 1$ ,  $m_{\nabla u} = 1$  for ASM II.

To investigate the stability and predictive accuracy of the proposed ASM I and ASM II, we implement the simulation 10 times for each method. We show the reference solution as well as the mean values of the point-wise absolute errors for ASM I and ASM II in Figs. 7(a)–7(c). There is not too much difference between the results obtained by using ASM I and ASM II. We also show the results including the average number of added residual points, relative  $L^2$  and  $L^\infty$  errors by using ASM I and ASM II in Table 3 (see the second and third rows). We observe that the number of added residual points and the relative  $L^2$  errors for the cases of ASM I and ASM II are very close to each other, and only a weak advantage of ASM II is observed in the sense of accuracy and stability. The reason is that both the mean value of the point-wise error and the  $L^2$  error are in the average sense. However, we observe from the  $L^\infty$  error that the ASM II algorithm delivers much better predictive accuracy and stability compared with the ASM I algorithm. This means that the gradient of the solution helps a lot in the adaptive sampling procedure.

![](_page_10_Figure_3.jpeg)

**Fig. 7** Results for the Poisson equation over the L-shape domain, where  $m_R = 2$  for ASM I,  $m_R = m_{\nabla u} = 1$  for ASM II, and  $m_R = m_{\nabla u} = 1$ , and  $m_{BC} = 2$  for ASM III. (a) Reference solution obtained by using spectral element method. (b) Mean absolute error from 10 runs using ASM I. (c) Mean absolute error from 10 runs using ASM II. (d) Mean absolute error from 10 runs using ASM III, i.e., the adaptive sample technique is also applied for the BCs (color online)

**Table 3** Results for the Poisson problem over the L-shape domain.  $m_R = 2$  for ASM I,  $m_R = m_{\nabla u} = 1$  for ASM II, and  $m_R = m_{\nabla u} = 1$  and  $m_{BC} = 2$  for ASM III. Average numbers of added points and relative  $L^2$  and  $L^\infty$  errors using ASM I, ASM II, and ASM III run 10 times for each case

|                                | ASM I I             | ASM II I            | ASM III I for BEC) |
|--------------------------------|---------------------|---------------------|--------------------|
| Average number of added points | 57                  | 60                  | 20                 |
| Relative $L^2$ error           | (10.57 $\pm$ 1.92)% | (10.39 $\pm$ 1.12)% | (8.60 $\pm$ 0.91)% |
| Relative $L^\infty$ error      | (25.38 $\pm$ 14.4)% | (14.48 $\pm$ 3.08)% | (9.80 $\pm$ 1.01)% |

For the L-shape Poisson problem, we see that the sharpness is near the corner. Moreover, unlike the Burgers equation whose solution sharpness is far away from boundaries, in the case of the L-shape Poisson problem, the sharpness of the solution is near boundaries. It is found that this is one of the main reasons resulting in the instability of the proposed methods. Two representative cases for ASM I and ASM II are shown in Fig. 8. Observe that large errors are present near boundaries.

![](_page_11_Figure_5.jpeg)

**Fig. 8** Results for the Poisson equation defined on the L-shape domain. (a) A representative absolute error by using ASM I. (b) A representative absolute error by using ASM II (color online)

Therefore, we further use the ASM for data points for the BCs. The details of the algorithm are given in Algorithm 3. We point out here that for the sake of fair comparison, we initially sample 80 points for BCs and set  $m_{BC} = 2$ . Also, we set a minimum number of iterations to be 9 in order to sufficiently train the network. The result of the mean value of the point-wise absolute error is shown in Fig. 7(d) while the relative  $L^2$  and  $L^\infty$  errors are shown in the fourth row in Table 3, showing that the ASM III algorithm has the supreme accuracy and stability.

Algorithm 3      Residual/gradient/BC-based ASM (ASM III)

Step 1 Train the PINNs based on the residual point set  $\mathcal{T}$  and the boundary point set  $\mathcal{B}$ .

Step 2 Divide the computational domain into  $S$  sub-domains  $\Omega_i, i = 1, 2, \dots, S$ , and compute

$$\mathcal{E}_i = \int_{\Omega_i} |R| \, dx, \quad E_i = \int_{\Omega_i} |\nabla u| \, dx$$

using the Gaussian quadrature method for each sub-domain.

**Step 3** Let  $\mathcal{E}_{\max} = \max_{i=1,2,\dots,S}\{\mathcal{E}_i\}$  and  $E_{\max} = \max_{i=1,2,\dots,S}\{E_i\}$ . If  $\mathcal{E}_{\max} < \mathcal{E}_c$ , iteration stops. Otherwise, randomly sample  $\mathcal{M}$  data in the sub-domain which has the largest  $\mathcal{E}$  and  $\mathcal{M}$  data in the sub-domain which has the largest  $E$ , and then compute the corresponding residuals and gradients for selected points. Add  $m_R$  points which have the largest  $|R|$  and  $m_{\nabla u}$  points which have the largest  $|\nabla u|$  in the residual point set.

Step 4 Randomly sample  $\mathcal{M}_{\text{BC}}$  boundary points and compute the absolute value of  $u$  at these boundary points. Then, add  $m_{\text{BC}}$  points which have the largest  $|u|$  in the boundary point set  $\mathcal{B}$ .

Step 5 Repeat Steps 1–4.

#### 3.5 High-dimensional Poisson equation

Consider the following high-dimensional Poisson equation:

$$-\Delta u(x) = f(x), \quad x \in \Omega := [-1, 1]^d, \quad u(x) = 0, \quad x \in \partial\Omega.$$

Same as that used in Ref. [29], we let the exact solution be  $u(x) = e^{-10\|x\|^2}$  and set  $d = 9$ . 20 000 residual points and 7 200 BC points are initially sampled, and then we add the residual points adaptively by using ASM I or ASM II. The architecture of the neural networks is  $6 \times 40$ . Again, at each iteration, we first train the neural network using the Adam optimizer with max epoch 10 000 and learning rate  $8 \times 10^{-4}$ , then apply the L-BFGS optimizer if the loss is less than  $10^{-4}$ . In this case, we do not use the domain decomposition, and the ASM I is equivalent to the residual adaptive refinement method proposed in Ref. [16]. For both ASM I and ASM II, at each iteration, we randomly sample 300 000 points and determine the new added residual points accordingly. Also, we set  $m_R = 500$  for ASM I while  $m_R = 300$ ,  $m_{\nabla u} = 200$  for ASM II. In this case, instead of training the network to a given  $\mathcal{E}_c$ , we train the network with a maximum iteration number 12.

The comparison of the  $L^\infty$  error between ASM I and ASM II is shown in Fig. 9, showing again that the error obtained by using ASM II converges fast than that obtained by using ASM I.

![](_page_12_Figure_9.jpeg)

**Fig. 9** Convergence of the  $L^\infty$  error for the high dimensional Poisson problem using ASM I and ASM II.  $m_R = 500$  for ASM I while  $m_R = 300$  and  $m_{\nabla u} = 200$  for ASM II (color online)

## 4 Concluding remarks

ASMs for solving the forward and inverse PDE problems, which have sharp solutions, using the PINNs are presented in the present study. The key point of the ASM is to add more residual points based the PDE residual and/or the gradient of the predicted solution. To be

more specific, we propose two types of ASM algorithms, the first one is residual only-based denoted by ASM I, while the other one is based on both the residual and the gradient of the solution denoted by ASM II. The ASMs are then used to solve several PDEs as follows.

- (I) The forward and inverse problems of the Burgers equation.
- (II) A Riemann problem of the compressible Euler equation.
- (III) Poisson equations defined on an L-shape domain and a high-dimensional hypercube domain.

In all test cases, the ASM delivers more accurate results than PINNs with the same number of residual points. Moreover, by utilizing the gradient of the predicted solution, the ASM is more stable and capable of detecting and refining the discontinuities efficiently as well as delivers better accuracy compared with the residual only-based ASM, namely, the proposed method is much better in dealing with problems with sharp solutions than the adaptive method used in Ref. [16] in terms of stability and accuracy. We point out here that the computational costs are almost the same for all these ASMs, and are more expensive than the original PINNs. We also numerically find that it is not a good idea to add too many residual points at each iteration, which would render that the training process is not stable. Finally, we also extend the adaptive refinement strategy to the BCs for the problem whose solution has sharpness near the boundary, giving a more stable training process and more accurate solutions. The success of the adaptive technique for the boundary points implies that we can use a similar procedure for some other types of data, and further for the active learning.

Conflict of interest The authors declare no conflict of interest.

Open access This article is licensed under a Creative Commons Attribution 4.0 International License, which permits use, sharing, adaptation, distribution and reproduction in any medium or format, as long as you give appropriate credit to the original author(s) and the source, provide a link to the Creative Commons licence, and indicate if changes were made. To view a copy of this licence, visit http://creativecommons.org/licenses/by/4.0/.

Acknowledgements The authors also would like to acknowledge the Xiaomi Young Talents Program.
