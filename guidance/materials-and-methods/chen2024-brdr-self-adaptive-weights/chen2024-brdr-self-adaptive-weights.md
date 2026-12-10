# Self-adaptive weights based on balanced residual decay rate for physics-informed neural networks and deep operator networks

Wenqian Chen<sup>a</sup>, Amanda A. Howard<sup>a</sup>, Panos Stinis<sup>a,\*</sup>

<sup>a</sup> *Advanced Computing, Mathematics and Data Division*  
*Pacific Northwest National Laboratory*  
*Richland, WA 99354, USA*

# Abstract

Physics-informed deep learning has emerged as a promising alternative for solving partial differential equations. However, for complex problems, training these networks can still be challenging, often resulting in unsatisfactory accuracy and efficiency. In this work, we demonstrate that the failure of plain physics-informed neural networks arises from the significant discrepancy in the convergence rate of residuals at different training points, where the slowest convergence rate dominates the overall solution convergence. Based on these observations, we propose a pointwise adaptive weighting method that balances the residual decay rate across different training points. The performance of our proposed adaptive weighting method is compared with current state-of-the-art adaptive weighting methods on benchmark problems for both physics-informed neural networks and physics-informed deep operator networks. Through extensive numerical results we demonstrate that our proposed approach of balanced residual decay rates offers several advantages, including bounded weights,

\*Corresponding author

*Email addresses:* wenqian.chen@pnnl.gov (Wenqian Chen), amanda.howard@pnnl.gov (Amanda A. Howard), panos.stinis@pnnl.gov (Panos Stinis )

high prediction accuracy, fast convergence rate, low training uncertainty, low computational cost, and ease of hyperparameter tuning.

Keywords: Self-adaptive weights, Balanced convergence rate, Physics-informed neural networks, Physics-informed deep operator networks

#### 1. Introduction

Benefiting from the rapid advancements in computational capabilities, optimization algorithms, and automatic differentiation technologies [\[1,](#page-58-0) [2\]](#page-58-1), physics-informed neural networks (PINNs)[\[3\]](#page-58-2) have emerged as a powerful tool for addressing both forward and inverse problems associated with partial differential equations (PDEs). Integrating physical laws directly into their framework, PINNs optimize a loss function that includes data and equation residuals to assist models in adhering to the underlying physical principles. Building upon the foundational concepts of PINNs, and the deep operator network (DeepONet) architecture [\[4\]](#page-58-3), physics-informed deep operator networks (PIDeepONets) extend these methodologies to the solution operators of PDEs[\[5,](#page-58-4) [6,](#page-58-5) [7\]](#page-58-6). Both PINNs and PIDeepONets have enjoyed success in various settings, but they can still face convergence/accuracy issues [\[8,](#page-59-0) [9,](#page-59-1) [10\]](#page-59-2). To mitigate these issues, various enhancements to the plain PINN/PIDeepONet or approach have been proposed e.g., improved network model [\[8,](#page-59-0) [11\]](#page-59-3), adaptive sampling [\[12,](#page-59-4) [13,](#page-59-5) [14\]](#page-59-6), domain decomposition [\[15,](#page-60-0) [16\]](#page-60-1), multi-fidelity learning [\[17,](#page-60-2) [18,](#page-60-3) [19\]](#page-60-4), continual learning [\[20\]](#page-60-5), adaptive activation [\[21\]](#page-60-6), and Fourier feature embedding [\[22,](#page-60-7) [23\]](#page-61-0). In the current work, we focus on a self-adaptive weighting method designed to dynamically balance the training process of PINNs and PIDeepONets, aiming to improve their performance.

Adaptive weighting in PINNs and PIDeepONets has revolutionized the way these models handle the training process by dynamically adjusting the weights assigned to different terms in the loss function. This method effectively balances the loss contributions from various parts of the domain, thereby addressing one of the fundamental challenges: ensuring that all physical laws are learned equally well without bias towards simpler or more dominant features. As a result, improvement in convergence rates and increase in the accuracy and stability of the solutions has been obtained.

There are numerous adaptive weighting approaches, with the strategies for tuning weights varying considerably among approaches. For instance, Wang et al. [\[8\]](#page-59-0) introduced a learning rate annealing algorithm that updates weights inversely proportional to the back-propagated gradients. Wang et al. [\[24\]](#page-61-1) also defined a causal training for time-dependent problems that assigns larger weight to the loss functions contributions in a time-ordered fashion. Mattey and Ghosh [\[25\]](#page-61-2) solve sequentially in temporal subdomains with a plain PINN, using weights to penalize the departure from the already obtained solutions from previous training. Another popular strategy is to update weights positively proportional to (normalized) residuals. For instance, Liu and Wang [\[26\]](#page-61-3) proposed a mimimax method to update weights, using gradient descent for the network parameters and gradient ascent for the weights (the gradient is proportional to residuals). McClenny and Braga-Neto [\[10\]](#page-59-2) proposed a general variant of the mimimax method by employing pointwise weights instead of component-wise weights. Taking this mimimax strategy further, Song et al. [\[27\]](#page-61-4) and Zhang et al. [\[28\]](#page-61-5) employed auxiliary networks to represent the pointwise weights. Anagnostopoulos et al. [\[29\]](#page-61-6) proposed to update weights according to normalized residuals. A Lagrange multiplier-based method has also been employed for designing adaptive weights, where the weights, namely the Lagrange multipliers applied to the constraint terms, are updated based on the residuals of constraint terms. Basir et al. [\[30\]](#page-62-0) proposed using the augmented Lagrangian method (ALM) to constrain the solution of PDE with boundary conditions or any available data. They then introduced

an adaptive ALM [\[31\]](#page-62-1) to enhance this approach, and further improved its capability with adaptive pointwise multipliers and the design of a dual problem [\[32\]](#page-62-2). Son et al. [\[33\]](#page-62-3) proposed an augmented Lagrangian relaxation method for PINN training using pointwise multipliers. Neural tangent kernel (NTK)-based weighting is another strategy which updates the weights inversely proportionally to the eigenvalues of the NTK matrix. Wang et al. [\[34\]](#page-62-4) first proposed the NTK weighting method for PINN training, and then extended it to PIDeepONet training [\[11\]](#page-59-3). The conjugate kernel (CK) has recently emerged as a faster alternative to NTK weights for PIDeepONet training, with similar accuracy [\[35\]](#page-62-5).

In this work, we use a novel strategy to design self-adaptive weights. We begin with a toy problem to identify the failure mechanisms of plain physics-informed neural networks. Our testing uncovers two key observations: first, the convergence rates of residuals at various points differ significantly, spanning several orders of magnitude; second, the slowest convergence rate among all residuals predominantly dictates the overall solution convergence to the true values. Building on these insights, we propose a self-adaptive weighting method aimed at balancing the convergence rates of residuals by assigning greater weights to those with slower convergence rates. We also enforce that the average of all weights is 1, ensuring that the adaptive weights are bounded. Our numerical experiments with both PINNs and PIDeepONets indicate that our self-adaptive weighting method achieves high prediction accuracy, high training efficiency, and low training uncertainty.

The rest of the paper is structured as follows. Section [2](#page-4-0) introduces the notion of "inverse residual decay rate" to describe the convergence rate of residuals and uncover the failure mechanism of plain PINNs. Based on the observations in Section [2,](#page-4-0) a self adaptive weighing method based on the balanced residual decay ratio (BRDR) for physics-informed machine learning is proposed and extended to mini-batch training

in Section 3. The proposed self-adaptive weighting method is tested on physics-informed neural networks and physics-informed deep operator networks in Sections 4 and 5, respectively. To promote reproducibility and further research, the code and all accompanying data are available on [github.com/pnnl/ET-PINN](https://github.com/pnnl/ET-PINN).

## <span id="page-4-0"></span>2. Understanding the plain PINN failure mechanism

# 2.1. Physics-informed neural networks

Physics-informed neural networks (PINNs) aim at inferring a function  $\mathbf{u}(\mathbf{x})$  of a system with (partially) known physics, typically defined in the form of partial differential equations (PDEs):

$$\begin{aligned}\mathcal{R}(\mathbf{u}(\mathbf{x})) &= 0, & \mathbf{x} &\in \Omega & (1) \\ \mathcal{B}(\mathbf{x}) &= 0, & \mathbf{x} &\in \partial\Omega\end{aligned}$$

where  $\mathbf{x} \in \mathbb{R}^{n_p}$  are  $n_p$ -dimensional spatial/temporal coordinates,  $\mathcal{R}$  is a general partial differential operator defined on the domain  $\Omega$  and  $\mathcal{B}$  is a general boundary condition operator defined on the boundary  $\partial\Omega$ . For time-dependent problems, time  $t$  is considered as a component of  $\mathbf{x}$ ,  $\Omega$  is a space-time domain, and the initial condition will be assumed as a special boundary condition of the space-time domain. In PINNs, the solution  $u(\mathbf{x})$  is first approximated as  $u_{NN}(\mathbf{x}; \boldsymbol{\theta})$  by a neural network model built with a set of parameters  $\boldsymbol{\theta}$ . The partial derivatives of  $u_{NN}(\mathbf{x}; \boldsymbol{\theta})$  required for the estimation of the action of the operators  $\mathcal{N}$  and  $\mathcal{B}$  are readily computed by automatic differentiation. The training of the PINN is a multi-objective optimization problem aiming to minimize the residuals of the PDE and the boundary conditions, which are usually evaluated on a set of collocation points. In the plain PINNs, the optimizing objective, namely the loss function, is defined as a linear combination of

the square of the following residuals:

<span id="page-5-0"></span>
$$\mathcal{L}(\boldsymbol{\theta}) = \frac{1}{N_R} \sum_{i=1}^{N_R} \mathcal{R}^2(\mathbf{x}_R^i) + \frac{1}{N_B} \sum_{i=1}^{N_B} \mathcal{B}^2(\mathbf{x}_B^i) \quad (2)$$

where  $\mathbf{x}_R = \{\mathbf{x}_R^i\}_{i=1}^{N_R} \subset \Omega$  are collocation points within the domain, and  $\mathbf{x}_B = \{\mathbf{x}_B^i\}_{i=1}^{N_B} \subset \partial\Omega$  are boundary points.

Usually, the loss function in Eq. (2) is minimized by gradient-based optimization algorithms, such as Adam [36]. Ideally, in the case of infinite residual/boundary points, if the loss function drops down to zero, all the residuals drop to zeros too and thus the system is solved exactly. However, limited by the number of residual/boundary points, the network approximating capability and the optimization error, the loss function cannot drop down to zero, and we can only try to minimize it as close to zero as possible.

# <span id="page-5-2"></span>2.2. Training dynamic of unweighted PINNs

Let us first consider an unweighted loss function

$$\mathcal{L}(\boldsymbol{\theta}) = \sum_{i=1}^{N_R} \mathcal{R}^2(\mathbf{x}_R^i; \boldsymbol{\theta}) + \sum_{i=1}^{N_B} \mathcal{B}^2(\mathbf{x}_B^i; \boldsymbol{\theta}) \quad (3)$$

The training process of physics-informed neural networks can be described using the Neural Tangent Kernel (NTK) theory [34]:

<span id="page-5-1"></span>
$$\begin{bmatrix} \frac{d\mathcal{R}(\mathbf{x}_R;\boldsymbol{\theta}(t))}{dt} \\ \frac{d\mathcal{B}(\mathbf{x}_B;\boldsymbol{\theta}(t))}{dt} \end{bmatrix} = -2K(t) \begin{bmatrix} \mathcal{R}(\mathbf{x}_R;\boldsymbol{\theta}(t)) \\ \mathcal{B}(\mathbf{x}_B;\boldsymbol{\theta}(t)) \end{bmatrix} \quad (4)$$

where  $K(t)$  is the NTK matrix at training time  $t$  defined as

$$K(t) = \begin{bmatrix} K_{RR}(t) & K_{RB}(t) \\ K_{BR}(t) & K_{BB}(t) \end{bmatrix} \quad (5)$$

The entries of the NTK matrix are defined as follows:

$$\begin{aligned} [K_{RR}(t)]_{ij} &= \frac{d\mathcal{R}(\mathbf{x}_R^i; \boldsymbol{\theta}(t))}{d\boldsymbol{\theta}} \cdot \frac{d\mathcal{R}(\mathbf{x}_R^j; \boldsymbol{\theta}(t))}{d\boldsymbol{\theta}}, & 1 \leq i, j \leq N_R \\ [K_{RB}(t)]_{ij} &= \frac{d\mathcal{R}(\mathbf{x}_R^i; \boldsymbol{\theta}(t))}{d\boldsymbol{\theta}} \cdot \frac{d\mathcal{B}(\mathbf{x}_B^j; \boldsymbol{\theta}(t))}{d\boldsymbol{\theta}}, & 1 \leq i \leq N_R, 1 \leq j \leq N_B, & (6) \\ [K_{BB}(t)]_{ij} &= \frac{d\mathcal{B}(\mathbf{x}_B^i; \boldsymbol{\theta}(t))}{d\boldsymbol{\theta}} \cdot \frac{d\mathcal{B}(\mathbf{x}_B^j; \boldsymbol{\theta}(t))}{d\boldsymbol{\theta}}, & 1 \leq i, j \leq N_B \end{aligned}$$

As demonstrated in [37, 34], when the network width tends to infinity and the learning rate tends to zero, the NTK matrix converges to a deterministic constant kernel, namely  $K(t) \rightarrow K^*$ . Substituting the eigendecomposition  $K^* = Q\Lambda Q^T$  into Eq. (4), we have

$$Q^T \begin{bmatrix} \mathcal{R}(\mathbf{x}_{\text{B}}; \boldsymbol{\theta}(t)) \\ \mathcal{B}(\mathbf{x}_{\text{B}}; \boldsymbol{\theta}(t)) \end{bmatrix} \approx \exp(-2\Lambda t) Q^T \begin{bmatrix} \mathcal{R}(\mathbf{x}_{\text{B}}; \boldsymbol{\theta}(0)) \\ \mathcal{B}(\mathbf{x}_{\text{B}}; \boldsymbol{\theta}(0)) \end{bmatrix} \quad (7)$$

$$\begin{bmatrix} \mathcal{R}(\mathbf{x}_{\text{R}}; \boldsymbol{\theta}(t)) \\ \mathcal{B}(\mathbf{x}_{\text{B}}; \boldsymbol{\theta}(t)) \end{bmatrix} \approx Q \exp(-2\Lambda t) Q^T \begin{bmatrix} \mathcal{R}(\mathbf{x}_{\text{R}}; \boldsymbol{\theta}(0)) \\ \mathcal{B}(\mathbf{x}_{\text{B}}; \boldsymbol{\theta}(0)) \end{bmatrix} \quad (8)$$

Since  $K^*$  is a positive semi-definite matrix, the eigenvalues of  $K^*$  are all non-negative real numbers. This means that the  $i$ th entry of  $Q^T [\mathcal{R}(\mathbf{x}_R; \boldsymbol{\theta}(t)), \mathcal{B}(\mathbf{x}_B; \boldsymbol{\theta}(t))]^T$  decays approximately exponentially at a constant convergence rate  $2\Lambda_i$ . Therefore, the evolution of the  $i$ th residual in  $[\mathcal{R}(\mathbf{x}_R; \boldsymbol{\theta}(t)), \mathcal{B}(\mathbf{x}_B; \boldsymbol{\theta}(t))]^T$  is a linear combination of those decaying exponentials. It is reasonable to assume that the  $i$ th residual also decays exponentially in a short period, and its convergence rate falls between the  $2 \min(\Lambda)$  and  $2 \max(\Lambda)$ . Note that this conclusion also applies to PIDeepONet. For details on the NTK theory of PIDeepONet, we refer the reader to [11]. Figure 1 provides an example illustrating the residual decay process during training.

It is not trivial to calculate the convergence rate of the residual at a training point, since it is always iteration-dependent. To describe the dynamic of residuals,

![](_page_7_Figure_0.jpeg)

Figure 1: The residual decay process for four training points in a 1-dimensional Poisson equation, as described in Section 2.3.

we introduce a notion called “inverse residual decay rate”, which is used to indicate the convergence/decay rate of a residual. The inverse residual decay rate *irdr* is defined as the ratio of the residual’s square to its exponential moving average, namely

<span id="page-7-1"></span><span id="page-7-0"></span>
$$irdr = R^2/\sqrt{R^4 + eps} \quad (9)$$

where  $eps$  is a tiny positive real number used to avoid division by zero, and it is opted as  $eps = 1E - 14$ . The exponential moving average  $\overline{R^4}$  at training iteration  $n$  is updated according to the following equation:

$$\overline{R_n^4} = \beta_c \overline{R_{n-1}^4} + (1 - \beta_c) R_n^4 \quad (10)$$

where  $\beta_c$  is the smoothing factor. A larger value of  $\beta_c$  corresponds to a longer-period average, thereby placing more weight on past observations and less on the most recent observation.

We note that the employment of the fourth-order residual, namely the 4th moment, in Eq. (9)—inside the squared root—is intended to make the instantaneous *irdr* more responsive to large residuals. Intuitively, higher-order moments (such as the 4th moment) place greater emphasis on larger deviations from the mean, thereby

highlighting scenarios where residuals are particularly problematic or persistent. Although we experimented with the 2nd moment as well, we found no decisive empirical advantage of one over the other. Both the 2nd and 4th moments can serve as approximations of the *irdr*. Given these considerations, we opted to use the 4th moment to enhance sensitivity to large residuals, while acknowledging that this choice may not universally yield a significant improvement over the 2nd moment.

It is worth noting that the residual does not always strictly decrease during the training process, as shown in Fig. 1. However, changes in the residual are reflected in the magnitude of  $irdr$ . In particular, if the residual decreases, we have  $irdr < 1$ ; if the residual increases, then  $irdr > 1$ ; and if the residual remains roughly unchanged,  $irdr \approx 1$ . Consequently,  $irdr$  serves as a useful indicator of how the residual evolves and its convergence behavior.

To intuitively visualize the relationship between the inverse residual decay rate  $irdr$  and the convergence rate  $\lambda$ , we assume that the residual at a given training point decays exponentially with respect to the iteration index  $n$  as  $R = R_0 \exp(-\lambda n)$ , where  $\lambda > 0$  is the convergence rate. The relationship between the inverse residual decay rate  $irdr$  and the convergence rate  $\lambda$  can be calculated numerically.

The relationship between  $\lambda$  and *irdr* at  $n = 10000$  is depicted in Fig. 2(left). It is observed that *irdr* is negatively proportional to  $\lambda$  when  $\lambda$  is large. Conversely, *irdr* quickly increases to 1 when  $\lambda$  is small. Additionally, for larger values of  $\beta_c$ , *irdr* increases to 1 at smaller  $\lambda$ . Hence, a larger  $\beta_c$  can be utilized to sense a broader range of  $\lambda$ . However, it is not necessarily true that a larger  $\lambda$  is preferable. Consider another decay process for the residual:

$$R = \begin{cases} R_0 \exp(-\lambda n) & n \leq 100000 \\ R_0 \exp(-100000\lambda) \exp(-0.5\lambda(n - 100000)) & n > 100000 \end{cases} \quad (11)$$

where  $\lambda = 1 \times 10^{-5}$ . In this scenario, the convergence rate is higher during the initial stage and then transitions to a lower convergence rate. This pattern mimics the actual training process, where the convergence rate typically decreases with an increasing number of epochs. The calculated *irdr* for this process is shown in Fig. 2(right). When  $\beta_c$  is small, *irdr* can rapidly respond to changes in convergence.

From these observations, we conclude that  $\beta_c$  should neither be too small nor too large so that we can use *irdr* to accurately identify the convergence rate and adapt to its variations.

<span id="page-9-0"></span>![](_page_9_Figure_2.jpeg)

Figure 2: The relationship between the convergence rate  $\lambda$  and the inverse residual decay rate ( $irdr$ ) calculated with different smoothing factor  $\beta_c$ . The left panel shows  $irdr$  for a time-decaying residual with a fixed convergence rate,  $R = R_0 \exp(-\lambda n)$ . The right panel illustrates  $irdr$  for a time-decaying residual where the convergence rate is initially  $\lambda = 1e - 5$  and is reduced by half at  $n = 100,000$ .

#### <span id="page-10-0"></span>2.3. Vast convergence disparities can lead to failure of plain PINNs

Plain PINNs have been observed to have convergence issues for problems with sharp space/time transitions [17]. As an example, consider the 1D Poisson equation:

$$\frac{\partial^2 u}{\partial x^2} = f(x), \quad x \in [0, 1] \qquad (12)$$

$$u(0) = u(1) = 0$$

with the artificial solution  $u(x) = \sin(2k\pi x^2)$ . The oscillating frequency of the solution is 0 at  $x = 0$ , and increases to  $k$  at  $x = 1$ . The frequency discrepancy is more apparent with increasing  $k$ . With increasing  $k$ , resolving the high-frequency oscillation as well as the vast frequency discrepancy present challenges for the plain PINN.

To approximate the solution, we use  $u(x; \boldsymbol{\theta})$  which is a 6-layer fully connected neural network with 50 neurons per layer and the hyperbolic tangent activation function. The loss function is defined as

$$\mathcal{L}(\boldsymbol{\theta}) = \frac{1}{2} \left( u^2(0; \boldsymbol{\theta}) + u^2(1; \boldsymbol{\theta}) \right) + \frac{1}{N_R} \sum_{i=1}^{N_R} \left( \frac{\partial^2 u(x_i; \boldsymbol{\theta})}{\partial x^2} - f(x_i) \right)^2. \quad (13)$$

where  $N_R = 1000$  uniform residual points are sampled in the domain  $[0, 1]$ . The loss function is minimized by Adam optimizer with 100000 full-batch training steps using a constant learning rate 0.001. The prediction errors of the plain PINN for  $k = 2, 4, 8$  are given in Table 1. The reported prediction error is the relative  $L_2$  error defined as follows

$$\epsilon_{L_2} = \frac{\|u - u_E\|_2}{\|u_E\|_2} \quad (14)$$

where  $u$  and  $u_E$  are vectors of predicted solutions and the exact solutions evaluated on 10000 uniform sampled points, respectively. It is shown that the performance of the plain PINN degrades with the increase of  $k$ .

<span id="page-11-0"></span>

Table 1: Prediction errors of the plain PINN and the balanced-residual-decay-rate (BRDR) PINN for the Poisson equation. Note that the BRDR method will be detailed in Section 3

| Method | $k = 2$                          | $k = 4$                          | $k = 8$                          |
|--------|----------------------------------|----------------------------------|----------------------------------|
| Plain  | $(9.70 \pm 4.61) \times 10^{-3}$ | $(9.21 \pm 9.31) \times 10^{-2}$ | $(1.27 \pm 1.03) \times 10^0$    |
| BRDR   | $(7.91 \pm 4.70) \times 10^{-4}$ | $(2.59 \pm 1.24) \times 10^{-3}$ | $(1.07 \pm 0.70) \times 10^{-2}$ |

To uncover the reason behind the failure, let us take a look at the inverse residual decay rate  $irdr$  at all the training points. For iteration  $n$ , we calculate the average of  $irdr$  from the first iteration to the current iteration for each training point. The average inverse residual decay rate  $\overline{irdr}$  for the plain PINN is illustrated in Fig. 3(b)(left). It is shown that  $\overline{irdr}$  can fluctuate by about two orders of magnitude over all the training points. Within the domain, the training points which correspond to larger values of  $x$  have smaller average inverse residual decay rates, implying that the network tries to capture high-frequency oscillation first.<sup>1</sup> This is demonstrated by the evolution history of the predicted solution in Fig. 3(a)(left), where the left part of the solution is nearly flat at the early training stage, specifically for  $k = 4$  and  $k = 8$ . Meanwhile,  $\overline{irdr}$  at  $x = 0$  is close to 1 for  $k = 4$  and  $k = 8$ , implying that the residual has almost no change during the training process, and thus the plain PINN fails to converge. For  $k = 4$  and  $epoch = 90000$ ,  $\overline{irdr}$  is close to 1 but a little smaller than 1, so we can still observe in Fig. 3(a)(left) that the solution converges to the exact solution although at a very low rate. For  $k = 8$  and  $epoch = 90000$ ,

<span id="page-11-1"></span>

<sup>1</sup>We observe that this behavior represents an exception to the common spectral bias. This deviation is driven by the properties of the source term  $f(x) = -16k^2\pi^2x^2 \sin(2k\pi x^2) + 4k\pi \cos(2k\pi x^2)$ , characterized by oscillations that not only increase in frequency but also in amplitude from left to right across the domain. These unique characteristics necessitate a shift in the learning focus of the network towards more extensively addressing these higher frequency components.

*irdr* is much closer to 1, thus it converges to the exact solution at a much lower rate.

1. 1 During the network training process, the residuals at different points may exhibit varying decay rates, with fluctuations in these rates spanning several orders of magnitude.
2. 2 The convergence rate of the predicted solution to the exact solution is primarily determined by the largest inverse residual decay rate. A higher maximum inverse residual decay rate results in a slower convergence rate.

In the next section, we introduce an adaptive weighting method aimed at balancing the residual decay rate (BRDR). The results from implementing the BRDR PINN are depicted in Fig. 3(b)(right). The results indicate that the distribution of inverse residual decay rates becomes significantly more uniform, and the maximum inverse residual decay rate observed in the plain PINN is markedly reduced with the adaptive weighting method. As a consequence, the prediction converges to the exact solution more rapidly, and the final achieved error and uncertainty are considerably lower, as listed in Table 1.

<span id="page-13-1"></span>![](_page_13_Figure_0.jpeg)

(a) Solution  $u$ 

<span id="page-13-0"></span>![](_page_13_Figure_2.jpeg)

(b) Average inverse residual decay rate  $\overline{irdr}$ 

Figure 3: The history of solution and average inverse residual decay rate during training process from plain PINN (left) and BRDR PINN (right) for the 1D Poisson equation. Note that both the plain PINN and BRDR PINN share the same network initialization for the same  $k$ .

## <span id="page-14-0"></span>3. Physics-informed machine learning with balanced residual decay rate

#### 3.1. Physical insights of weighed PINNs

To build a general weighted PINN framework, we use a scaling factor and a set of normalized weights with each weight assigned to a residual term, namely

$$\mathcal{L}(\boldsymbol{\theta}; \mathbf{w}, s) = s \left( \frac{1}{N_R} \sum_{i=1}^{N_R} w_R^i \mathcal{R}^2(\mathbf{x}_R^i) + \frac{1}{N_B} \sum_{i=1}^{N_B} w_B^i \mathcal{B}^2(\mathbf{x}_B^i) \right) \quad (15)$$

<span id="page-14-2"></span><span id="page-14-1"></span>
$$s.t. \quad \text{mean}(w) := \frac{\sum_{i=1}^{N_R} w_R^i + \sum_{i=1}^{N_B} w_B^i}{N_R + N_B} = 1 \quad (16)$$

where  $w_R^i > 0$  is the weight assigned to each residual term,  $w_B^i > 0$  is the weight assigned to each boundary point, and  $\mathbf{w}$  is the collection of these weights. The scaling factor  $s$  is employed to scale all the weights, so that the formulation could cover all kinds of possible weight distribution.

The training process of physics-informed neural networks with weights can be approximated as follows:

$$\begin{bmatrix} \frac{d\mathcal{R}(\mathbf{x}_{\mathbf{B}};\boldsymbol{\theta}(t))}{dt} \\ \frac{d\mathcal{B}(\mathbf{x}_{\mathbf{B}};\boldsymbol{\theta}(t))}{dt} \end{bmatrix} = -2sK(t)\text{diag}(\mathbf{w})\text{diag}(1/\mathbf{N}) \begin{bmatrix} \mathcal{R}(\mathbf{x}_{\mathbf{B}};\boldsymbol{\theta}(t)) \\ \mathcal{B}(\mathbf{x}_{\mathbf{B}};\boldsymbol{\theta}(t)) \end{bmatrix} \quad (17)$$

where  $\mathbf{N} = [N_R, \dots, N_R, N_B, \dots, N_B]$  and the definition of  $K(t)$  is the same as in Section 2.2. The terms  $1/N_R$  and  $1/N_B$  can be considered user-defined weight constants. The introduction of  $\mathbf{w}$  and  $s$  modifies the training dynamics. Empirical observations indicate that increasing the weight at a specific training point enhances its convergence rate. Regarding the scaling factor,  $s$  scales the eigenvalues of the matrix  $K(t)\text{diag}(\mathbf{w})\text{diag}(1/\mathbf{N})$ , thereby influencing the overall convergence velocity. In the following sections, we will elucidate the procedure for updating  $\mathbf{w}$  and  $s$  during the network training process.

#### <span id="page-15-1"></span>3.2. Balanced residual decay rate (BRDR)

As demonstrated in Section 2.3, the largest inverse residual decay rate dominates the convergence rate of the training process. To address this issue, we assign a larger weight to the training term with a larger inverse residual decay rate, namely,

**w** 
$$\propto$$
 **irdr** (18)

where **irdr** is the collections of inverse residual decay rate *irdr* for all the training terms. At training iteration  $n$ , to meet the normalization constraint on **w** in Eq. (16), we set

$$\mathbf{w}_n^{ref} = \frac{\text{irdr}_n}{\text{mean}(\text{irdr}_n)} \quad (19)$$

To filter out noise during network training, we employ an exponential moving average method to update the weights, namely,

$$\mathbf{w}_n = \beta_w \mathbf{w}_{n-1} + (1 - \beta_w) \mathbf{w}_n^{ref} \quad (20)$$

where  $\beta_w$  is a smoothing factor. This idea of using a normalized quantity and an exponential moving average for updating weights is also employed in the recently proposed residual-based attention (RBA) method, [29, 38], which helps ensure that the weights remain bounded and vary smoothly.

#### <span id="page-15-2"></span>3.3. Adaptive scaling factor

For the loss function defined in Eq. (15), the loss without scaling  $\mathcal{L}_{-s} = \mathcal{L}/s$  satisfies the following ordinary differential equation

<span id="page-15-0"></span>
$$\begin{aligned} \frac{d\mathcal{L}_{-s}}{dt} &= \nabla_{\boldsymbol{\theta}} \mathcal{L}_{-s}^T \cdot \frac{d\boldsymbol{\theta}}{dt} + \nabla_{\mathbf{w}} \mathcal{L}_{-s} \cdot \frac{d\mathbf{w}}{dt} \\ &= -\nabla_{\boldsymbol{\theta}} \mathcal{L}_{-s}^T \cdot \nabla_{\boldsymbol{\theta}} \mathcal{L} + \left[ \frac{1}{N_R} \mathcal{R}^2(\mathbf{x}_R), \frac{1}{N_B} \mathcal{B}^2(\mathbf{x}_B) \right]^T \cdot \frac{d\mathbf{w}}{dt} \end{aligned} \quad (21)$$

For the first term of Eq. (21), we replace  $d\boldsymbol{\theta}/dt$  with the total-loss gradient  $\nabla_{\boldsymbol{\theta}} \mathcal{L}$  in accordance with the gradient-flow formulation. According to the constraint mean( $\mathbf{w}$ ) = 1 in Eq. (16), we have  $\text{mean}(d\mathbf{w}/dt) = 0$ . Therefore, we assume the second term in Eq. (21) as zero. Note that this assumption primarily simplifies the formula, since in practice the second term can fluctuate and may not strictly vanish.

<span id="page-16-0"></span>
$$\frac{d\mathcal{L}_{-s}}{dt} \approx -\nabla_{\boldsymbol{\theta}} \mathcal{L}_{-s}^T \cdot \nabla_{\boldsymbol{\theta}} \mathcal{L} = -1/s \|\nabla_{\boldsymbol{\theta}} \mathcal{L}\|_2^2 = -\frac{\|\nabla_{\boldsymbol{\theta}} \mathcal{L}\|_2^2}{\mathcal{L}} \mathcal{L}_{-s} \quad (22)$$

For the stable numerical simulation of the ODE  $y_t = -\lambda y$  with the Euler forward method, the time step  $\Delta t$  should satisfy  $\Delta t \leq 2/\lambda$ . Applying the stability constraint to Eq. (22), we find

<span id="page-16-1"></span>
$$\eta = \Delta t \leq \frac{2\mathcal{L}}{\|\nabla_{\theta}\mathcal{L}\|_2^2} \quad (23)$$

where  $\eta$  is the learning rate. Since  $\mathcal{L}$  is proportional to the scaling factor  $s$ , tuning  $s$  during the network training process can make  $\eta$  stay close to its maximum limit, thus accelerating the training process. Based on this idea, given the training status at iteration  $n - 1$ , namely the loss  $\mathcal{L}_{n-1}$  and its gradient  $\nabla_{\theta} \mathcal{L}_{n-1}$ , we can derive the maximum scaling factor  $s_{n-1}^{max}$  as follows:

$$\eta = \frac{2\mathcal{L}_{n-1}^*}{\|\nabla_{\boldsymbol{\theta}}\mathcal{L}_{n-1}^*\|_2^2} = \frac{2\frac{s_{n-1}^{max}}{s_{n-1}}\mathcal{L}_{n-1}}{\frac{(s_{n-1}^{max})^2}{(s_{n-1})^2}\|\nabla_{\boldsymbol{\theta}}\mathcal{L}_{n-1}\|_2^2} = \frac{s_{n-1}}{s_{n-1}^{max}} \frac{2\mathcal{L}_{n-1}}{\|\nabla_{\boldsymbol{\theta}}\mathcal{L}_{n-1}\|_2^2} \quad (24)$$

where  $\mathcal{L}_{n-1}^*$  denotes the loss obtained by tuning the scaling factor  $s$  to precisely satisfy the equality in inequality (23) above. So, we have

<span id="page-16-2"></span>
$$s_{n-1}^{max} = \frac{s_{n-1}}{\eta} \frac{2\mathcal{L}_{n-1}}{\|\nabla_{\boldsymbol{\theta}} \mathcal{L}_{n-1}\|_2^2} \quad (25)$$

Then we use the derived  $s_{n-1}^{max}$  to update the scaling factor  $s$  based on the exponential moving average method, namely

<span id="page-16-3"></span>
$$s_n = \beta_s s_{n-1} + (1 - \beta_s) s_{n-1}^{max} \quad (26)$$

where  $\beta_s$  is a smoothing factor. Since the scaling factor  $s$  functions similarly to the learning rate  $\eta$ , we propose updating  $s$  synchronously with  $\eta$ . For example, when the learning rate  $\eta$  decreases, the update velocity of the scaling factor  $s$  is also expected to decrease. In the following tests, unless otherwise specified, we set  $\beta_s = 1 - \eta$ .

We note that updating the scaling factor via Eqs. (25) and (26) adds almost no extra cost—since  $\mathcal{L}_{n-1}$  and its gradient  $\nabla_{\theta}\mathcal{L}_{n-1}$  are already computed during backpropagation. Multiplying the loss by this factor makes each gradient step larger when the factor is above 1 and smaller when it’s below 1. This produces a similar effect to Adam’s per-parameter step-size adaptation, though by a different mechanism. We have not yet fully understood how these two adjustments interact, but our ablation study (see Appendix B) shows that the scaling factor generally reduces prediction error across most test cases—especially when paired with pointwise weights (Section 3.2). We therefore recommend using the scaling factor as a complementary component alongside pointwise weights, rather than applying it in isolation, since standalone use can sometimes cause slight performance degradation (see Appendix B). Throughout this paper, the scaling factor is applied by default unless otherwise noted.

# <span id="page-17-0"></span>3.4. Mini-batch training

Mini-batch training is commonly employed in physics-informed machine learning for several reasons: it helps manage computational resources by fitting training within memory constraints and enhances computational efficiency. It facilitates the use of stochastic gradient descent and its variants [39, 40], enabling more frequent model updates which can lead to faster convergence and better handling of complex loss landscapes inherent in physics.

In this work, we restrict ourselves only to the scenario where all the training

points are pre-selected before training and a subset of training points is randomly chosen at each training step. The proposed method in Sections 3.2 and 3.3 can be extended to mini-batch training straightforwardly, except for the calculation of the exponential moving average of quantities. Since a specific training point cannot be chosen at every training step, it is too expensive to update the weights for all the points at each iteration. It is efficient to only update the weights associated to the chosen points at each training step. We assume  $\Delta n_i$  is the training iteration interval for the  $i$ th training point, which is the difference of current step and the last previous step that the training point was chosen. The weights are then updated as

$$\mathbf{w}_{n,i} = \beta_w^{\Delta n_i} \mathbf{w}_{n-\Delta n_i} + (1 - \beta_w^{\Delta n_i}) \mathbf{w}_{n,i}^{ref} \quad (27)$$

Similarly, the exponential moving average  $\overline{R_{n,i}^4}$  for the residual at the  $i$ th training point is calculated as follows:

$$\overline{R_{n,i}^4} = \beta_c^{\Delta n_i} \overline{R_{n-\Delta n_i,i}^4} + (1 - \beta_c^{\Delta n_i}) R_{n,i}^4 \quad (28)$$

For updating of the scaling factor in Eq. (26), it is also calculated with exponential moving average. However, the scaling factor can be updated in Eq. (26) directly at each training step without any modifications, since it is accessible at each training step.

When the number of batches is very large (e.g., 1000), it is advisable to use a larger smoothing factor, such as setting it to 0.9999 instead of 0.999. This ensures that the effective smoothing factors  $\beta_c^{\Delta n_i}$  and  $\beta_w^{\Delta n_i}$  remain sufficiently large, allowing past quantities to continue exerting a meaningful influence.

#### 3.5. Summary

Consider a physics-informed neural network  $\mathbf{u}_{NN}(\mathbf{x}; \boldsymbol{\theta})$  with training parameters  $\boldsymbol{\theta}$ , and a weighted loss function

$$\mathcal{L}(\boldsymbol{\theta}; \mathbf{w}, s, \boldsymbol{\alpha}) = s \left( \frac{\alpha_R}{N_R} \sum_{i=1}^{N_R} w_R^i \mathcal{R}^2(\mathbf{x}_R^i) + \frac{\alpha_B}{N_R} \sum_{i=1}^{N_B} w_B^i \mathcal{B}^2(\mathbf{x}_R^i) \right) \quad (29)$$

where  $\mathbf{w}$  represents pointwise adaptive weights allocated to collocation points  $\{\mathbf{x}_R^i\}_{i=1}^{N_R}$  and  $\{\mathbf{x}_B^i\}_{i=1}^{N_B}$ ,  $s$  is an adaptive scaling factor, and  $\boldsymbol{\alpha} = \{\alpha_R, \alpha_B\}$  are user-defined weight constants to normalize the residuals. According to our tests in Section 4, although simply setting  $\boldsymbol{\alpha} = 1$  could be enough to achieve rather accurate results, setting a specific  $\boldsymbol{\alpha}$  can significantly improve prediction accuracy. In the following, we refer to training with  $\boldsymbol{\alpha} = 1$  as BRDR training, and training with specifically defined  $\boldsymbol{\alpha}$  as BRDR+ training. To avoid any confusion, we clarify that we use the term "BRDR" as the name of our weighting method to highlight our primary contribution: balancing the residual decay rate. By default, the BRDR method incorporates both the adaptive pointwise weights (see Section 3.2) and the adaptive scaling factor (see Section 3.3), unless otherwise specified.

In summary, after the specification of the user-defined hyperparameters which include the learning rate  $\eta$ , the smoothing factors  $\beta_c$  and  $\beta_w$ , the batch sizes  $N_{Rb}$  and  $N_{Bb}$ , and the weight constants  $\alpha_R$  and  $\alpha_B$ , the training process can proceed as detailed in Algorithm 1. Note that the weights and scaling factor are all initialized at 1, namely  $\mathbf{w} = s = 1$ . Although Algorithm 1 is specifically employed for problems with two loss components (PDE loss and BC loss), its extension to multiple components is straightforward.

# <span id="page-20-0"></span>Algorithm 1 Self-adaptive weighting based on balanced residual decay rates.

▷ Initialization

$$\mathbf{w} \leftarrow 1; \quad s \leftarrow 1; \quad \hat{\mathcal{R}} \leftarrow 0; \quad \hat{\mathcal{B}} \leftarrow 0; \quad \mathbf{n}_{last} \leftarrow 0$$
for  $n \leftarrow 1$  to  $n_{max}$  do

▷ Sample batch indices

$$\{i_k\}_{k=1}^{N_{Rb}} \subset \{i\}_{i=1}^{N_R}; \quad \{i_k\}_{k=1}^{N_{Bb}} \subset \{i\}_{i=1}^{N_B}$$
▷ Forward propagation

$$\mathcal{R}_{i_k} \leftarrow \mathcal{R}(\mathbf{x}_R^{i_k}; \boldsymbol{\theta}) ; \quad \mathcal{B}_{i_k} \leftarrow \mathcal{B}(\mathbf{x}_B^{i_k}; \boldsymbol{\theta})$$
▷ Calculate effective smoothing factors

$$\beta_{c,eff} \leftarrow \beta_c^{n-n_{ik},last}; \quad \beta_{w,eff} \leftarrow \beta_w^{n-n_{ik},last}; \quad n_{ik,last} \leftarrow n$$
▷ Calculate the inverse residual decay rate *irdr*, denoted as *c* for simplicity

$$\hat{\mathcal{R}}_{i_k} \leftarrow \beta_{c,eff} \hat{\mathcal{R}}_{i_k} + (1 - \beta_{c,eff}) \mathcal{R}_{i_k}^4 ; \quad \hat{\mathcal{B}}_{i_k} \leftarrow \beta_{c,eff} \hat{\mathcal{B}}_{i_k} + (1 - \beta_{c,eff}) \mathcal{B}_{i_k}^4$$
$$\begin{aligned} c_{R,i_k} &\leftarrow \frac{\mathcal{R}_{i_k}^2}{\sqrt{\hat{\mathcal{R}}_{i_k}/(1-\beta_c^n)} + eps} ; & c_{B,i_k} &\leftarrow \frac{\mathcal{B}_{i_k}^2}{\sqrt{\hat{\mathcal{B}}_{i_k}/(1-\beta_c^n)} + eps} \\ \bar{c} &\leftarrow \frac{\sum_{k=1}^{N_{Rb}} c_{R,i_k} + \sum_{k=1}^{N_{Bb}} c_{B,i_k}}{N_{Rb} + N_{Bb}} \end{aligned}$$

▷ Update weights

$$w_R^{ik} \leftarrow \beta_{w,eff} w_R^{ik} + (1 - \beta_{w,eff}) \frac{C_{R,ik}}{\bar{c}} ; \quad w_B^{ik} \leftarrow \beta_{w,eff} w_B^{ik} + (1 - \beta_{w,eff}) \frac{C_{B,ik}}{\bar{c}}.$$
▷ Assemble the loss function

$$\mathcal{L}(\boldsymbol{\theta}; \mathbf{w}, s, \boldsymbol{\alpha}) = s \left( \frac{\alpha_R}{N_R} \sum_{k=1}^{N_R b} w_R^{i_k} \mathcal{R}^2(\mathbf{x}_R^{i_k}) + \frac{\alpha_B}{N_B} \sum_{k=1}^{N_B b} w_B^{i_k} \mathcal{B}^2(\mathbf{x}_R^{i_k}) \right)$$

▷ Backward propagation

 $\nabla_{\theta}\mathcal{L} \leftarrow$  Backward propagation

- ▷ Update the scaling factor with the smoothing factor  $\beta_s = 1 - \eta \frac{2s\ell}{2s\ell}$ .

$$s_0 \leftarrow s ; \quad s \leftarrow (1 - \eta)s + \frac{2s\mathcal{L}}{\|\nabla_{\theta}\mathcal{L}\|_2^2}$$

▷ Correct the gradients

$$\nabla_{\theta} \mathcal{L} \leftarrow \frac{s}{s_0} \nabla_{\theta} \mathcal{L}$$

▷ Update the parameters with gradient descent

$$\theta \leftarrow \theta - \eta \nabla_{\theta} \mathcal{L}$$

end for 21

## <span id="page-21-0"></span>4. Numerical results for physics-informed neural networks

To validate the performance of the BRDR weighting method in training PINNs, we tested it on three benchmark problems: the 2D Helmholtz equation, the 1D Allen-Cahn equation, and the 1D Burgers equation. For comparison, we also report the error from training with fixed weights, the soft-attention (SA) weighting method [10], and the residual-based attention (RBA) method [29]. The reported error is defined as the  $L_2$  relative error:

$$\epsilon_{L_2} = \frac{\|u - u_E\|_2}{\|u_E\|_2} \quad (30)$$

where  $u$  and  $u_E$  are vectors of the predicted solutions and the reference solutions on the test set, respectively.

In this section, we use the mFCN network architecture (see Appendix A) with 6 hidden layers, each containing 128 neurons. The hyperbolic tangent function is employed as the activation function. The network parameters are initialized using the Kaiming Uniform initialization [41]. Specifically, for a module of shape  $(\text{out\_features}, \text{in\_features})$ , the learnable weights and biases are initialized from  $\mathcal{U}(-\sqrt{k}, \sqrt{k})$ , where  $k = 1/\text{in\_features}$ . We use only the Adam optimizer [36] for updating the training parameters. Although the L-BFGS optimizer [42] can fine-tune network parameters further, it is known for its significant drawbacks, including high computational cost and instability, particularly in large-scale problems. Therefore, we have chosen not to use the L-BFGS optimizer. All training procedures described in this section are implemented using PyTorch [1]. Training computations were performed on a GPU cluster, with each individual training run utilizing a single NVIDIA<sup>®</sup> Tesla P100 GPU. All computations were conducted using 32-bit single-precision floating-point format.

## 4.1. 2D Helmholtz equation

The 2D Helmholtz equation is defined as follows:

$$\begin{aligned} \frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2} + k^2 u - q(x, y) &= 0, & (x, y) \in [-1, 1]^2 \\ u(x, \pm 1) &= 0, & x \in [-1, 1] \\ u(\pm 1, y) &= 0, & y \in [-1, 1] \end{aligned} \tag{31}$$

with the manufactured solution  $u_E(x, y) = \sin(a_1\pi x)\sin(a_2\pi y)$ , where  $k = 1$ ,  $a_1=1$  and  $a_2 = 4$  is considered.  $q(x, y)$  is the source term defined by

$$q(x, y) = (k^2 - (a_1\pi)^2 - (a_2\pi)^2) \sin(a_1\pi x) \sin(a_2\pi y). \quad (32)$$

The loss function is defined as follows:

$$\mathcal{L}(\boldsymbol{\theta}; \mathbf{w}, s, \boldsymbol{\alpha}) = s \left( \frac{\alpha_R}{N_R} \sum_{i=1}^{N_R} w_i^i \mathcal{R}^2(\mathbf{x}_R^i) + \frac{\alpha_B}{N_B} \sum_{i=1}^{N_B} w_i^i \mathcal{B}^2(\mathbf{x}_B^i) \right), \quad (33)$$

where  $\mathcal{R}$  and  $\mathcal{B}$  represent the PDE operator and the boundary condition (BC) operator, respectively.

The choice of location of the training points and the BRDR training setup are provided in Table 2. For fixed-weight training, the weights for both the boundary conditions (BC) and partial differential equations (PDE) are set to 1. For the soft-attention (SA) training setup, we follow the configuration given in reference [10] for Adam training. The pointwise self-adaptive weights for BC and PDE are all initialized using uniform sampling  $\mathcal{U}(0, 1)$ , and the weights are updated with a fixed learning rate of 0.005. For the residual-based attention (RBA) training setup, we use the configuration provided in reference [29]. In this setup, the weights for BC are fixed at 100, and the pointwise self-adaptive weights for PDE are initialized at 0. These weights are then updated with a decay rate of 0.9999, an offset of 0, and a learning rate of 0.001.

<span id="page-23-0"></span>Table 2: The choice of location of the training points and the BRDR training setup for solving different problems with PINNs.

| Problems                     | Allen-Cahn                  | Helmholtz                   | Burgers                     |
|------------------------------|-----------------------------|-----------------------------|-----------------------------|
| PDE points                   | Latin Hypercube             | Uniform                     | Latin Hypercube             |
|                              | 25600                       | $101 \times 101$            | 10000                       |
| IC points                    | Uniform                     | —                           | Uniform                     |
|                              | 512                         |                             | 100                         |
| BC points                    | —                           | Uniform                     | Random                      |
|                              |                             | 200                         | 200                         |
| Network                      | $[21]+[128] \times 6+[1]$   | $[2]+[128] \times 6+[1]$    | $[2]+[128] \times 6+[1]$    |
|                              | mFCN                        | mFCN                        | mFCN                        |
|                              | tanh                        | tanh                        | tanh                        |
| Adam steps                   | 3e5                         | 1e5                         | 4e4                         |
| Adam Learning rate           | $0.001 \times 0.99^{n/750}$ | $0.005 \times 0.99^{n/250}$ | $0.001 \times 0.99^{n/100}$ |
| $(\beta_c, \beta_w)$ in BRDR | (0.999, 0.999)              | (0.999, 0.999)              | (0.999, 0.999)              |

The evolution history of error, loss and the weight ratio of BC to PDE is illustrated in Fig. 4, where the weight ratio of BC to PDE is defined as follows:

$$\frac{\overline{w}_B}{\overline{w}_R} = \frac{\alpha_B \text{mean}(\mathbf{w}_B)}{\alpha_R \text{mean}(\mathbf{w}_R)} \quad (34)$$

The error for all the adaptive methods (RBA, SA and BRDR, BRDR+) drops faster than that for fixed weights, highlighting the advantages of adaptive weights. In the first 20,000 epochs, the error for Fixed, SA, and BRDR weights shows a very similar decay rate, all of which are slower than that for RBA weights. This is because RBA manually sets the weights of BC to 100, causing the BC residuals to decay faster initially. This also demonstrates that prediction accuracy is dominated by the BC residual rather than the PDE residuals for this problem. Despite this, the BRDR method gradually catches up with and surpasses the error of RBA as the number of epochs increases, because the average BC weight is rapidly and adaptively increased at the beginning. Additionally, we can manually set the BC weight constant to  $\lambda_B = 100$ , referred to as BRDR+. With this modification, the error for BRDR+ drops the fastest among all the weighting methods. For example, BRDR+ takes less than half the number of epochs to achieve the final error of RBA. As for the SA weighting method, the weight ratio of BC to PDE converges to about 2 in SA, making the error and BC residuals relatively larger than those of RBA, BRDR, and BRDR+. Since the weights of the SA method are increased proportionally to the square of the residuals and no predefined weight constant is applied to the BC loss, it is difficult for the SA method to achieve a large weight ratio of BC to PDE. This is due to the fact that the BC residuals are much smaller than the PDE residuals. The statistical errors and computational cost are given in Table 3. The computational costs of the adaptive weighting methods (RBA, SA, and BRDR) are very similar, with each being less than 10% slower than the fixed weighting method. The prediction error of

BRDR is almost identical to that of RBA, although no predefined weight constant is used in BRDR. With the predefined weight constant, BRDR+ achieves a much lower prediction error with smaller uncertainty.

<span id="page-25-0"></span>

Table 3:  $L_2$  relative error and relative computational time cost of PINNs for different weighting methods. The mean and standard deviation are calculated over 5 independent runs. Note that different weighting methods share the same random seed for each run.

| Weighting | 2D Helmholtz                |      | 1D Allen-Cahn               |      | 1D Burgers                  |      |
|-----------|-----------------------------|------|-----------------------------|------|-----------------------------|------|
|           | Error                       | Time | Error                       | Time | Error                       | Time |
| Fixed     | $(2.95 \pm 0.61)\text{e-3}$ | 100% | $(7.15 \pm 5.40)\text{e-4}$ | 100% | $(7.36 \pm 4.90)\text{e-4}$ | 100% |
| SA [10]   | $(4.40 \pm 0.61)\text{e-4}$ | 102% | $(1.51 \pm 2.76)\text{e-4}$ | 101% | $(4.80 \pm 1.01)\text{e-4}$ | 103% |
| RBA [29]  | $(1.95 \pm 0.20)\text{e-4}$ | 101% | $(2.92 \pm 0.78)\text{e-5}$ | 101% | $(8.22 \pm 2.33)\text{e-4}$ | 101% |
| BRDR      | $(1.73 \pm 0.28)\text{e-4}$ | 104% | $(2.51 \pm 0.44)\text{e-5}$ | 104% | $(1.38 \pm 0.85)\text{e-4}$ | 107% |
| BRDR+     | $(4.86 \pm 0.18)\text{e-5}$ | 104% | $(1.45 \pm 0.46)\text{e-5}$ | 104% | -                           | -    |

![](_page_26_Figure_0.jpeg)

<span id="page-26-0"></span>

Figure 4: PINN for the 2D Helmholtz equation: The history of  $L_2$  relative error, unweighted loss of each component and the average weight ratio of BC to PDE from fixed-weight training, and adaptive-weight training(“SA”, “RBA”, “BRDR”, “BRDR+”). Note that all the cases share the same network architecture and the same random seed for initialization of network parameters.

## <span id="page-27-0"></span>4.2. 1D Allen-Cahn equation

The 1D Allen-Cahn equation is defined as follows:

<span id="page-27-1"></span>
$$\begin{aligned} \frac{\partial u}{\partial t} - 5(u - u^3) - D \frac{\partial^2 u}{\partial x^2} &= 0, \quad (x, t) \in [-1, 1] \times [0, 1] \\ u(x, 0) &= x^2 \cos(\pi x), \quad x \in [-1, 1] \\ u(-1, t) &= u(1, t), \quad t \in [0, 1] \end{aligned} \tag{35}$$

and we consider the case of viscosity  $D = 1E - 4$ .

As adopted in reference [29], we use Fourier feature transformation on  $x$  to make the network model automatically satisfy the periodic boundary condition. With 10 Fourier modes, the two-element input  $\mathbf{x} = (x, t)$  is lifted to a 21-element input  $\hat{\mathbf{x}}$  before feeding it to the network with the following mapping:

$$\hat{\mathbf{x}} = \gamma(\mathbf{x}) = [\sin(\pi\mathbf{B}x), \cos(\pi\mathbf{B}x), t]^T, \quad (36)$$

where  $\mathbf{B} = [1, \dots, 10]^T$ .

The loss function is defined as follows:

$$\mathcal{L}(\boldsymbol{\theta}; \mathbf{w}, s, \boldsymbol{\alpha}) = s \left( \frac{\alpha_R}{N_R} \sum_{i=1}^{N_R} w_R^i \mathcal{R}^2(\mathbf{x}_R^i) + \frac{\alpha_I}{N_I} \sum_{i=1}^{N_I} w_I^i \mathcal{I}^2(\mathbf{x}_I^i) \right) \quad (37)$$

where  $\mathcal{R}$  and  $\mathcal{I}$  represent the PDE operator and the initial condition (IC) operator, respectively.

The choice of location of the training points and the BRDR training setup are provided in Table 2. For fixed-weight training, the weights for both the IC and PDE are set to 1. For the soft-attention (SA) training setup, we use the configuration for Burgers equation from reference [10], which lacks tests for the Allen-Cahn equation but is similar. The pointwise self-adaptive weights for IC and PDE are all initialized using uniform sampling  $\mathcal{U}(0, 1)$ , and the weights are updated with a fixed learning

rate of 0.005. For the residual-based attention (RBA) training setup, we use the configuration provided in reference [\[29\]](#page-61-6). In this setup, the weights for IC are fixed at 100, and the pointwise self-adaptive weights for PDE are initialized at 0. These weights are then updated with a decay rate of 0.999, an offset of 0 and a learning rate of 0.01. For BRDR+, the weight constant for IC is set as 100.

The evolution history of error, loss, and the weight ratio of initial condition (IC) to partial differential equation (PDE) is illustrated in Fig. [5.](#page-30-0) The results demonstrate that the error for all adaptive methods decreases more rapidly than for the fixed weight methods, underscoring the advantages of employing adaptive weights. Notably, the error reduction for both BRDR and BRDR+ is significantly faster than that for SA and RBA, particularly in the initial stages of training. Specifically, BRDR achieves the final error level of RBA in less than half the number of epochs, while BRDR+ achieves the same error level in less than one third of the epochs. In terms of weight allocation, BRDR+ assigns more weight to the IC, resulting in the smallest IC loss among all the weighting methods at the end of training. In contrast to BRDR+, BRDR assigns more weight to the PDE, leading to the smallest PDE loss at the end of training. The fact that the prediction error of BRDR+ is smaller than that of BRDR suggests that, for this particular problem, prediction accuracy is more heavily influenced by the residuals of the IC rather than those of the PDE. Without a predefined weight constant, the weight ratio of IC to PDE in SA falls below 1, thereby failing to adequately recognize the importance of the IC. Furthermore, the statistical errors associated with each method are provided in Table [3.](#page-25-0) Both BRDR and BRDR+ exhibit significant improvements over SA and RBA in terms of both the magnitude and uncertainty of the prediction error. This highlights the efficacy of the BRDR and BRDR+ methods in enhancing the accuracy and reliability of the predictions in the context of adaptive weighting schemes.

Given the numerous components employed in the test cases, we isolated each component to evaluate its individual impact. Accordingly, an ablation study was conducted on the Allen-Cahn equation to analyze the contributions of the modified fully-connected network, Fourier feature embedding, the scaling factor in the BRDR method, and the pointwise weights in the BRDR method. The results, presented in Section [Appendix B,](#page-53-0) demonstrate that each component individually contributes to error reduction, with the extent of that reduction varying by component.

![](_page_30_Figure_0.jpeg)

<span id="page-30-0"></span>

Figure 5: PINN for 1D Allen-Cahn equation: The history of  $L_2$  relative error, unweighted loss of each component and the average weight ratio of IC to PDE from fixed-weight training, and adaptive-weight training(“SA”, “RBA”, “BRDR”, “BRDR+”). Note that all the cases share the same network architecture and the same random seed for initialization of network parameters.

## 4.3. 1D Burgers equation

The 1D Burgers equation is defined as follows:

$$\begin{aligned} \frac{\partial u}{\partial t} + u \frac{\partial u}{\partial x} - \nu \frac{\partial^2 u}{\partial x^2} &= 0, \quad (x, t) \in [-1, 1] \times [0, 1] \\ u(x, 0) &= -\sin(\pi x), \quad x \in [-1, 1] \\ u(\pm 1, t) &= 0, \quad t \in [0, 1] \end{aligned} \tag{38}$$

where  $u$  is the flow velocity, and we consider the case with viscosity  $\nu = 0.01/\pi$ .

The loss function is defined as follows:

$$\mathcal{L}(\boldsymbol{\theta}; \mathbf{w}, s, \boldsymbol{\alpha}) = s \left( \frac{\alpha_R}{N_R} \sum_{i=1}^{N_R} w_R^i \mathcal{R}^2(\mathbf{x}_R^i) + \frac{\alpha_B}{N_B} \sum_{i=1}^{N_B} w_B^i \mathcal{B}^2(\mathbf{x}_B^i) + \frac{\alpha_I}{N_I} \sum_{i=1}^{N_I} w_I^i \mathcal{I}^2(\mathbf{x}_I^i) \right) \quad (39)$$

where  $\mathcal{R}$ ,  $\mathcal{B}$  and  $\mathcal{I}$  represent the PDE operator, the BC operator and the IC operator, respectively.

The choice of location of the training points and the BRDR training setup are provided in Table 2. For fixed-weight training, the weights for the IC, BC and PDE points are set to 1. For the soft-attention (SA) training setup, we follow the configuration given in reference [10] for Adam training of Burgers equation. The pointwise self-adaptive weights for the IC, BC and PDE points are all initialized using uniform sampling  $\mathcal{U}(0, 1)$ , and the weights are updated with a fixed learning rate of 0.005. Since Burgers equation is not tested with RBA weights in reference [29], we set the weights for BC and IC to 1, and the pointwise self-adaptive weights for PDE are initialized at 0. These weights are then updated with a decay rate of 0.999, an offset of 0, and a learning rate of 0.01. As we have not found specific weight constants for BRDR+ to surpass BRDR, we only provide a comparison only for the fixed weight, SA, RBA, and BRDR setups.

The evolution history of error, loss, and weight ratios is illustrated in Fig. 6. The results demonstrate that the error for all adaptive methods (RBA, SA, and

BRDR) decreases more rapidly compared to the fixed weight methods, highlighting the advantages of adaptive weighting methods. Notably, the error reduction for BRDR is significantly faster than that for SA and RBA, and this trend is similarly observed in the IC loss, BC loss, and PDE loss. Specifically, BRDR achieves the final error level of RBA and SA in less than half the number of epochs. The plots of weight ratios reveal that both SA and RBA assign more weight to the IC and BC, whereas BRDR allocates more weight to the PDE. Despite this, the IC, BC, and PDE losses for BRDR are smaller than those for SA and RBA, underscoring the high convergence rate of the BRDR method. The statistical errors associated with each method are provided in Table [3.](#page-25-0) The average error of RBA is slightly larger than that of fixed weights, as its adaptive weights focus on the large gradient part of the domain, which has not been resolved. This observation is also reported in [\[43\]](#page-63-5). BRDR significantly outperforms SA and RBA in terms of both the magnitude and uncertainty of the prediction error.

![](_page_33_Figure_0.jpeg)

<span id="page-33-0"></span>

Figure 6: PINN for 1D Burgers equation: The history of  $L_2$  relative error, unweighted loss of each component, the average weight ratio of IC to PDE, the average weight ratio of BC to PDE from fixed-weight training, and adaptive-weight training(“SA”, “RBA”, “BRDR”). Note that all the cases share the same network architecture and the same random seed for initialization of network parameters.

## 4.4. Summary

As demonstrated in the three benchmarks, BRDR exhibits higher accuracy, convergence rate and lower uncertainty. Additionally, compared to the RBA method, BRDR weights can be applied to all training points within a unified framework (similar to the SA method), eliminating the need to manually set weights for IC or BC components. Manually choosing weights often requires extensive hyperparameter tuning, which is labor-intensive. However, if a suitable set of weight constants is available, the performance of BRDR can be further improved. Compared to the SA method, BRDR weights are bounded (similar to the RBA method), which prevents issues with weight explosion during updates. In the three benchmarks, we consistently used the same BRDR hyperparameters,  $(\beta_c, \beta_w) = (0.999, 0.999)$ . Based on our testing experience, setting  $\beta_c$  or  $\beta_w$  to 0.999 or 0.9999 is sufficient for fast training. Consequently, BRDR could significantly reduce the labor involved in hyperparameter tuning.

Additionally, the evolution history of adaptive weights at PDE training points is illustrated in Figs. 7, 8, and 9. For most test cases, the adaptive weights initially exhibit low-frequency, large-scaling features that correspond to the overall structure of the solutions. As the number of epochs increases, the weight distribution transitions to higher frequencies and becomes more homogeneous. This phenomenon is also reported in [29]. This evolution aligns with the dynamics of the training process, wherein the training initially resolves low-frequency, large-scale modes, and subsequently addresses high-frequency, smaller-scale structures. We suspect that if adaptive weights exhibit a distinctive structure, it indicates that the training with adaptive weights is focusing on resolving the corresponding scale structure in the solution. As the corresponding scale structure is resolved, the weight distribution will transition to smaller-scale structures to address finer details. Therefore, a more

homogeneous distribution of weights suggests that the solution has been better resolved. However, obvious non-homogeneity is observed in some cases, such as the SA weight distribution for the Allen-Cahn equation in Fig. [8,](#page-37-0) the SA weight distribution for the Burgers equation in Fig. [9,](#page-38-0) and the RBA weight distribution for the Burgers equation in Fig. [9.](#page-38-0) As a result, the corresponding error is relatively larger.

By conducting a more detailed analysis of the Burgers equation, we observe that both the SA and RBA methods assign larger weights near the viscous shock region. This may explain their inferior performance compared to the BRDR method. The key challenge in solving the Burgers equation with small viscosity is that we are essentially attempting to handle a discontinuous solution using a differential formulation. A recent study [\[44\]](#page-63-6) has shown that assigning lower weights to regions characterized by steep gradients or discontinuities can yield impressive results for shock problems. This insight runs counter to the RBA and SA weighting strategies, which naturally allocate more weight to points with larger residuals. As a result, these methods may overemphasize the challenging, discontinuous regions, thereby hindering their overall convergence efficiency. In contrast, our approach adapts the weights based on the residual decay rate rather than the residual magnitude. Consequently, even if the residual is large near the shock, its decay rate may not be significantly lower than in other regions. This prevents our method from disproportionately focusing on the discontinuity. As illustrated in Fig. [9,](#page-38-0) our weight distribution remains more uniform, suggesting a more balanced training process. This provides a possible explanation for the improved performance of our method, as it avoids the pitfall of over-allocating computational effort to the most challenging parts of the domain.

![](_page_36_Figure_0.jpeg)

<span id="page-36-0"></span>

Figure 7: PINN for 2D Helmholtz equation: the exact solution (top middle) and the evolution history of the distribution of adaptive weights ( $\log_{10} w$ ) for adaptive-weight training(“SA”, “RBA”, “BRDR”, “BRDR+”). Note that all the cases share the same network architecture and the same random seed for initialization of network parameters.

![](_page_37_Figure_0.jpeg)

<span id="page-37-0"></span>

Figure 8: PINN for 1D Allen-Cahn equation: the evolution history of the distribution of adaptive weights ( $\log_{10} w$ ) at PDE training points for adaptive-weight training(“SA”, “RBA”, “BRDR”, “BRDR+”). Note that all the cases share the same network architecture and the same random seed for initialization of network parameters.

![](_page_38_Figure_0.jpeg)

<span id="page-38-0"></span>

Figure 9: PINN for 1D Burgers equation: the exact solution (top middle) and the exact solution (top middle) and the evolution history of the distribution of adaptive weights ( $\log_{10} w$ ) at PDE training points for adaptive-weight training(“SA”, “RBA”, “BRDR”). Note that all the cases share the same network architecture and the same random seed for initialization of network parameters.

#### <span id="page-39-0"></span>5. Numerical results for physics-informed operator learning

To further validate the performance of the BRDR weighting method, we applied it to training physics-informed deep operator networks (PIDeepONets) [5, 6, 7]. We have studied its performance for for two operator learning problems, for the 1D wave equation and the 1D Burgers equation. In this setup, PIDeepONets are employed to learn the solution  $G_{\theta}(\mathbf{u}_0)(\mathbf{x})$  with respect to coordinates  $\mathbf{x} = (x, t)$  corresponding to the initial condition  $\mathbf{u}_0 = u_0(\mathbf{x})$ . In the previous section on PINN training, we compared our method with soft-attention (SA) [10], residual-based attention (RBA) [29], and fixed weights methods. However, since SA and RBA are not specifically designed for PIDeepONets, in this section, we compare our method with two specific weighting methods tailored for PIDeepONet: the Neural Tangent Kernel (NTK) weighting method [11], the Conjugate Kernel (CK) weighting method [35], as well as the fixed weights method. The reported error is defined as the average  $L_2$  relative error:

$$\epsilon_{L_2} = \frac{1}{N} \sum_{i=1}^N \frac{\|u(\mathbf{x}; \mathbf{u}_0^i) - u_E(\mathbf{x}; \mathbf{u}_0^i)\|_2}{\|u_E(\mathbf{x}; \mathbf{u}_0^i)\|_2} \quad (40)$$

where  $N$  is the number of test instances, and  $u(\mathbf{x}; \mathbf{u}_0^i)$  and  $u_E(\mathbf{x}; \mathbf{u}_0^i)$  are vectors of the predicted solutions and the exact solutions given the initial condition  $\mathbf{u}_0^i$ , respectively.

In this section, we use the mDeepONet network architecture (see Appendix A), where both the trunk and branch networks are built with 7 hidden layers, each containing 100 neurons. The hyperbolic tangent function is employed as the activation function. The network parameters are initialized using the Kaiming Uniform initialization [41]. Specifically, for a module of shape (out\_features, in\_features), the learnable weights and biases are initialized from  $\mathcal{U}(-\sqrt{k}, \sqrt{k})$ , where  $k = 1/\text{in\_features}$ . We use only the Adam optimizer [36] for updating the training parameters with a mini-batch training strategy. The batch size is set to 10,000, and the learning rate

is initialized at 0.001, decaying by 0.99 every 500 steps. The hyperparameters in the BRDR weighting method are set to  $(\beta_c, \beta_w) = (0.9999, 0.999)$ . All training procedures described in this section are implemented using PyTorch [1]. Training computations were performed on a GPU cluster, with each individual training run utilizing a single NVIDIA<sup>®</sup> Tesla P100 GPU. All computations were conducted using 32-bit single-precision floating-point format.

## <span id="page-40-0"></span>5.1. 1D Wave equation

The 1D wave equation is defined as:

$$\frac{\partial^2 u}{\partial t^2} - C^2 \frac{\partial^2 u}{\partial x^2} = 0, \quad (x, t) \in [0, 1]^2 \quad (41)$$

$$u(x, 0) = u_0(x), \quad x \in [0, 1] \quad (42)$$

$$\frac{\partial u}{\partial t}(x, 0) = 0, \quad x \in [0, 1] \quad (43)$$

$$u(0, t) = u(1, t) = 0, \quad t \in [0, 1] \quad (44)$$

and we consider the case where the wave velocity is  $C = \sqrt{2}$ . The initial condition is set to  $u_0(x) = \sum_{n=1}^5 b_n \sin(n\pi x)$ . The exact solution is given by  $u(x, t; u_0) = \sum_{n=1}^5 b_n \sin(n\pi x) \cos(n\pi Ct)$ . For training the PIDeepONet, 1000 random initial conditions, each represented by 101 uniform  $x$  points, are generated by randomly sampling  $\{b_n\}_{n=1}^5$  from the normalized Gaussian distribution. For each initial condition, 100 boundary points are randomly sampled on the boundaries  $x = 0$  and  $x = 1$ , and 2500 residual points are randomly sampled in the domain  $(x, t) \in [0, 1]^2$ . For testing, 500 random initial conditions are sampled, each represented by 101 uniform  $x$  points. For these initial conditions, the solution values at  $101 \times 101$  uniformly sampled spatiotemporal points are computed using the exact solution.

The loss function is defined as follows:

$$\mathcal{L}(\boldsymbol{\theta}; \mathbf{w}, s) = s \left( \frac{1}{N_R} \sum_{k=1}^{N_{Rb}} w_R^{i_k} \mathcal{R}^2(\mathbf{x}_R^{i_k}) + \frac{1}{N_B} \sum_{k=1}^{N_{Bb}} w_I^{i_k} \mathcal{B}^2(\mathbf{x}_B^{i_k}) \right. \\ \left. + \frac{1}{N_I} \sum_{k=1}^{N_{Ib}} w_I^{i_k} \mathcal{T}^2(\mathbf{x}_I^{i_k}) + \frac{1}{N_I} \sum_{k=1}^{N_{Ib}} w_{It}^{i_k} \mathcal{T}_t^2(\mathbf{x}_I^{i_k}) \right) \quad (45)$$

where  $\mathcal{R}$ ,  $\mathcal{B}$ ,  $\mathcal{I}$  and  $\mathcal{I}_t$  represent the PDE operator, the boundary condition, the zero-order initial condition (IC) and the first-order initial condition (IC\_\_t) operator, respectively.  $\{i_k\}_{k=1}^{N_{Rb}}$ ,  $\{i_k\}_{k=1}^{N_{Ib}}$  and  $\{i_k\}_{k=1}^{N_{Bb}}$  are batch indexes of training points, where  $N_{Rb} = N_{Bb} = N_{Ib} = 10000$ .

The loss history of each component is illustrated in Fig. 10. Among all the loss components, the PDE loss exhibits the slowest decay, creating a bottleneck in the training process. Fig. 11 presents the best and worst predictions in the test set. The error distribution clearly follows the two characteristic directions  $x \pm Ct = 0$ , indicating that the BRDR training method is effectively capturing the characteristic structure. However, the non-homogeneous error distribution suggests that BRDR training has not yet fully resolved the PDE, and more epochs are required for further training. The prediction errors are detailed in Table 4. The errors associated with all adaptive methods (NTK, CK, and BRDR) are smaller than those with fixed weights, underscoring the benefits of adaptive weighting. The prediction error of BRDR method is comparable with those of NTK and CK methods. To further examine the distribution of prediction errors across different initial conditions, we also present box plots of the prediction errors from various runs in Fig. 14(a). These plots demonstrate that the BRDR method consistently achieves superior uniformity in prediction errors compared to both NTK and CK methods. Although the mean prediction error of CK is lower than that of BRDR, the extent of outliers is less pronounced with the BRDR method. We believe this increased uniformity is at-

tributed to the inherent uniformity in the convergence rate of the BRDR method. Furthermore, BRDR training demonstrates considerable advantages in terms of computational time cost, as shown in Table [4.](#page-43-1) The NTK weighting method, for instance, involves the evaluation of the NTK matrix, which is highly computationally expensive, requiring approximately 3-4 times more computational time than fixed weight training. The CK method uses an inexpensive approximation of the NTK matrix with little sacrifice in accuracy, though it still incurs a higher extra cost compared to BRDR. In contrast, BRDR training incurs less than a 10% additional cost, making it a more efficient method.

![](_page_42_Figure_1.jpeg)

<span id="page-42-0"></span>Figure 10: PIDeepONet for the 1D wave equation: the history of unweighted loss of each component from BRDR training.

<span id="page-43-0"></span>![](_page_43_Figure_0.jpeg)

Figure 11: PIDeepONet for the 1D wave equation: the worst and best predicting cases in the test set from BRDR training method.

<span id="page-43-1"></span>Table 4: Relative error and relative consumed time for operator learning of the 1D wave equation and 1D Burgers equation. The mean and standard deviation are calculated over 5 independent runs.

|            | Burgers            |                    |                     | Wave |                    |      |
|------------|--------------------|--------------------|---------------------|------|--------------------|------|
|            | Error              |                    |                     | Time | Error              | Time |
| $\nu=1e-2$ | $\nu=1e-3$         | $\nu=1e-4$         |                     |      |                    |      |
| Fixed      | $3.18\%\pm 0.49\%$ | $8.43\%\pm 0.87\%$ | $23.39\%\pm 1.14\%$ | 100% | $2.84\%\pm 0.63\%$ | 100% |
| NTK [11]   | $1.04\%\pm 0.25\%$ | $3.15\%\pm 0.39\%$ | $11.18\%\pm 1.08\%$ | 385% | $1.43\%\pm 0.42\%$ | 456% |
| CK [35]    | $0.74\%\pm 0.10\%$ | $3.42\%\pm 0.47\%$ | $16.85\%\pm 2.86\%$ | 142% | $0.72\%\pm 0.04\%$ | 144% |
| BRDR       | $0.26\%\pm 0.01\%$ | $3.40\%\pm 0.07\%$ | $17.61\%\pm 0.67\%$ | 106% | $0.92\%\pm 0.21\%$ | 106% |

#### 5.2. 1D Burgers equation

The Burgers equation is defined as:

$$\frac{\partial}{\partial t} + u \frac{\partial u}{\partial x} - \nu \frac{\partial^2 u}{\partial x^2} = 0, \quad (x, t) \in [0, 1]^2, \quad (46)$$

$$u(x, 0) = u_0(x), \quad x \in [0, 1], \quad (47)$$

$$u(0, t) = u(1, t), \quad t \in [0, 1], \quad (48)$$

$$\frac{\partial u}{\partial x}(0, t) = \frac{\partial u}{\partial x}(1, t), \quad t \in [0, 1], \quad (49)$$

where  $\nu$  is the viscosity.  $u(x, t; u_0)$  is the solution at the point  $\mathbf{x} = (x, t)$  given the initial condition  $u_0(x)$ . According to reference [11], the initial condition,  $u_0(x)$ , is sampled from the Gaussian random field  $\mathcal{N}(0, 25^2(-\Delta + 5^2I)^{-4})$ . For training, 1000 random initial conditions are sampled, each represented by 101 random  $x$  points. For each initial condition, 100 boundary points are randomly sampled on the boundaries  $x = 0$  and  $x = 1$ , and 2500 residual points are randomly sampled in the domain  $(x, t) \in [0, 1]^2$ . For testing, 500 random initial conditions are sampled, each represented by 101 uniform  $x$  points. For these initial conditions, the solutions at  $101 \times 101$  uniformly sampled spatiotemporal points are computed using the Chebfun package [45], with the Fourier method for spatial discretization and a fourth-order stiff time-stepping scheme for marching in time.

The loss function is defined as follows:

$$\mathcal{L}(\boldsymbol{\theta}; \mathbf{w}, s) = s \left( \frac{1}{N_R} \sum_{k=1}^{N_{Rb}} w_R^{i_k} \mathcal{R}^2(\mathbf{x}_R^{i_k}) + \frac{1}{N_I} \sum_{k=1}^{N_I} w_I^{i_k} \mathcal{I}^2(\mathbf{x}_I^{i_k}) \right. \\ \left. + \frac{1}{N_B} \sum_{k=1}^{N_{Bb}} w_B^{i_k} \mathcal{B}^2(\mathbf{x}_B^{i_k}) + \frac{1}{N_B} \sum_{k=1}^{N_{Bb}} w_{B_x}^{i_k} \mathcal{B}_x^2(\mathbf{x}_B^{i_k}) \right) \quad (50)$$

where  $\mathcal{R}$ ,  $\mathcal{I}$ ,  $\mathcal{B}$  and  $\mathcal{B}_x$  represent the PDE operator, the initial condition (IC), zero-order boundary condition (BC) and first-order boundary condition (BC\_x) operator,

respectively.  $\{i_k\}_{k=1}^{N_{Rb}}$ ,  $\{i_k\}_{k=1}^{N_{Ib}}$  and  $\{i_k\}_{k=1}^{N_{Bb}}$  are batch indexes of training points, where  $N_{Rb} = N_{Bb} = N_{Ib} = 10000$ .

The loss history of each component is illustrated in Fig. 12. As the viscosity  $\nu$  decreases, the training becomes increasingly difficult, as evidenced by the progressively slower convergence rate of all loss components. Among these, the PDE loss exhibits the slowest decay, creating a bottleneck in the training process. Fig. 13 displays the best and worst predictions in the test set. For  $\nu = 0.01$ , the largest error is primarily located at the initial boundary, and the steep gradient is not particularly pronounced, making the training relatively straightforward. For  $\nu = 0.001$  and  $\nu = 0.0001$ , the steep gradient becomes more pronounced, posing a more significant challenge. In the worst cases for  $\nu = 0.001$  and  $\nu = 0.0001$ , the predictions closely align with the ground truth, but there is a slight shift in the steep gradient location prediction, resulting in large errors around it and relatively smaller errors in the smoother areas of the solution. This suggests that adaptive sampling is necessary to further refine the steep gradient area.

The prediction errors are presented in Table 4. The errors for all adaptive methods (NTK, CK, and BRDR) are smaller than those for fixed weights, underscoring the advantages of adaptive weighting. Compared to NTK and CK training, BRDR achieves significantly smaller prediction errors for  $\nu = 0.01$ . For  $\nu = 0.001$ , the prediction errors are comparable to those of NTK and CK training. For  $\nu = 0.0001$ , the prediction errors are larger than those of NTK and CK training. A possible reason for the differences in prediction errors especially at smaller viscosity is that different adaptive weighting methods emphasize different components of the loss function during training. When the training loss is large especially at smaller viscosity, the predictions tend to stay far from the ground truth. It is difficult to determine which aspect of the loss function to focus on to achieve smaller errors, as the effectiveness of

each method can vary. Beyond prediction error, the significant advantages of BRDR training include much lower uncertainty, as discussed in Section [5.1.](#page-40-0) Similarly, to examine the distribution of prediction errors across different initial conditions, we present box plots of the prediction errors from various runs in Fig. [14\(](#page-49-0)b). These plots also show that the BRDR method consistently achieves better uniformity of prediction errors compared to both NTK and CK methods, with only slight deviations. This increased uniformity is likewise attributed to the built-in uniformity of convergence rate in the BRDR method. Furthermore, as shown in Table [4,](#page-43-1) BRDR training demonstrates considerable advantages in terms of computational time cost, similar to the results observed for the wave equation in Section [5.1.](#page-40-0)

![](_page_47_Figure_0.jpeg)

<span id="page-47-0"></span>Figure 12: PIDeepONets for 1D Burgers equation: the history of unweighted loss of each component from BRDR training.

![](_page_48_Figure_0.jpeg)

<span id="page-48-0"></span>Figure 13: PIDeepONets for 1D Burgers equation: the worst and best predicting cases from BRDR weighting method for different viscosity.

![](_page_49_Figure_0.jpeg)

(a) Wave equation

![](_page_49_Figure_2.jpeg)

![](_page_49_Figure_3.jpeg)

<span id="page-49-0"></span>

(b) Burgers equation

Figure 14: PIDeepONets for the 1D wave equation and 1D Burgers equation: box-plots of prediction errors over different initial conditions from various runs. The points denoted as red crosses are outliers, positioned beyond the whiskers which extend to 1.5 times the inter-quartile range from the quartiles.

# 6. Conclusion

In conventional physics-informed machine learning, specifically in the area of physics-informed neural networks (PINNs) and physics-informed deep operator networks (PIDeepONets), the loss function is a linear combination of the squared residuals for the PDE, the BC, and the IC, each weighted with fixed coefficients. Training with fixed weights can sometimes result in significant discrepancies in the convergence rate of residuals at different training points. In this work, we introduce the concept of the "inverse residual decay rate" to describe the convergence rate of residuals. Based on this concept, we design an adaptive weighting method aimed at balancing the residual decay rate throughout the training process. In this method, the mean of all pointwise weights (positive) is constrained to be 1, ensuring that the weights remain bounded. Additionally, we use a scaling factor to keep the learning rate close to its maximum, thereby accelerating the training process.

The performance of our proposed adaptive weighting method is compared with state-of-the-art adaptive weighting methods on benchmark problems for both PINNs and PIDeepONets. For PINNs, we compare the proposed adaptive weighting method with the recently proposed soft-attention weighting method and the residual-based attention weighting method. The test results show that the proposed method is characterized by high prediction accuracy and fast convergence rate, achieving not only a lower final prediction error but also a faster convergence rate. Moreover, we consistently use the same hyperparameters across different benchmarks, indicating an easy configuration for the proposed adaptive weighting method. For PIDeepONets, we compare the proposed adaptive weighting method with the recently proposed neural tangent kernel-based weighting method and the conjugate kernel-based weighting method. Except for the case of Burgers equation with the smallest viscosity tested, our method achieves a lower or comparable prediction error. The proposed method is particularly notable for its significantly lower uncertainty and much lower computational cost.

Our adaptive weighting method is formulated to balance the convergence rate of residuals, leveraging the fact that residuals decay exponentially during the training process of neural networks. This approach can be extended to other deep learning frameworks, provided that the residuals also exhibit exponential decay. Furthermore, our tests on the Burgers equation with PIDeepONet indicate that incorporating adaptive sampling is essential for further enhancing the effectiveness of adaptive weighting during training.

# Acknowledgments

The work is supported by the U.S. Department of Energy, Advanced Scientific Computing Research program, under the Scalable, Efficient and Accelerated Causal Reasoning Operators, Graphs and Spikes for Earth and Embedded Systems (SEA-CROGS) project (Project No. 80278). Pacific Northwest National Laboratory (PNNL) is a multi-program national laboratory operated for the U.S. Department of Energy (DOE) by Battelle Memorial Institute under Contract No. DE-AC05- 76RL01830.

# <span id="page-51-0"></span>Appendix A. Network architectures

The modified fully-connected network (mFCN) introduced in [8], which has demonstrated to be more effective than the standard fully-connected neural network. A mFCN maps the input  $\mathbf{x}$  to the output  $\mathbf{y}$ . Generally, a mFCN consists of an input layer,  $L$  hidden layers and an output layer. The  $l$ -th layer has  $n_l$  neurons, where

 $l = 0, 1, \dots, L, L + 1$  denotes the input layer, first hidden layer, ...,  $L$ -th hidden layer and the output layer, respectively. Note that the number of neurons of each hidden layer is the same, i.e.,  $n_1 = n_2 = \dots = n_L$ . The forward propagation, i.e. the function  $\mathbf{y} = f_{\boldsymbol{\theta}}(\mathbf{x})$ , is defined as follows

$$\begin{aligned} \mathbf{U} &= \phi(\mathbf{W}^U \mathbf{x} + \mathbf{b}^U) \\ \mathbf{V} &= \phi(\mathbf{W}^V \mathbf{x} + \mathbf{b}^V) \\ \mathbf{H}^1 &= \phi(\mathbf{W}^1 \mathbf{x} + \mathbf{b}^1) \end{aligned} \quad (\text{A.1})$$

$$\mathbf{Z}^l = \phi(\mathbf{W}^l \mathbf{H}^{l-1} + \mathbf{b}^l), \quad 2 \leq l \leq L$$

$$\mathbf{H}^l = (1 - \mathbf{Z}^l) \odot \mathbf{U} + \mathbf{Z}^l \odot \mathbf{V}, \quad 2 \leq l \leq L$$

$$f_{\boldsymbol{\theta}}(\mathbf{x}) = \mathbf{W}^{L+1}\mathbf{H}^L + \mathbf{b}^{L+1}$$

where  $\phi(\bullet)$  is a pointwise activation and  $\odot$  denotes pointwise multiplication. The training parameter in the network is  $\boldsymbol{\theta} = \{\mathbf{W}^U, \mathbf{W}^V, \mathbf{b}^U, \mathbf{b}^V, \mathbf{W}^{1:L+1}, \mathbf{b}^{1:L+1}\}$ .

The modified deep operator network (mDeepONet), inspired by the modified Fully Connected Network (mFCN) [8], is introduced in [11]. It has been shown to uniformly outperform the standard DeepONet architecture [4]. A DeepONet consists of two sub-networks: the trunk network and the branch network. The trunk network takes coordinates  $\mathbf{x}$  as input, while the branch network takes a function (represented as  $\mathbf{u}$ ) as input. The output of DeepONet is the inner product of the outputs of the trunk and branch networks. Considering the trunk and branch networks both have  $L$  hidden layers, the forward propagation, i.e., the function  $\mathbf{y} = G_{\boldsymbol{\theta}}(\mathbf{u})(\mathbf{x})$ , is defined

as follows:

| $\mathbf{U} = \phi(\mathbf{W}_u \mathbf{u} + \mathbf{b}_u)$                                |  | $\mathbf{V} = \phi(\mathbf{W}_x \mathbf{x} + \mathbf{b}_y)$                                |  |  |                   |
|--------------------------------------------------------------------------------------------|--|--------------------------------------------------------------------------------------------|--|--|-------------------|
| $\mathbf{H}_u^1 = \phi(\mathbf{W}_u^1 \mathbf{x} + \mathbf{b}_u^1)$                        |  | $\mathbf{H}_x^1 = \phi(\mathbf{W}_x^1 \mathbf{x} + \mathbf{b}_x^1)$                        |  |  |                   |
| $\mathbf{Z}_u^l = \phi(\mathbf{W}_u^l \mathbf{H}_u^{l-1} + \mathbf{b}_u^l)$                |  | $\mathbf{Z}_x^l = \phi(\mathbf{W}_x^l \mathbf{H}_x^{l-1} + \mathbf{b}_x^l)$                |  |  | $2 \leq l \leq L$ |
| $\mathbf{H}_u^l = (1 - \mathbf{Z}_u^l) \odot \mathbf{U} + \mathbf{Z}_u^l \odot \mathbf{V}$ |  | $\mathbf{H}_x^l = (1 - \mathbf{Z}_x^l) \odot \mathbf{U} + \mathbf{Z}_x^l \odot \mathbf{V}$ |  |  | $2 \leq l \leq L$ |
| $\mathbf{H}_u^{L+1} = \mathbf{W}_u^{L+1} \mathbf{H}_u^L + \mathbf{b}_u^{L+1}$              |  | $\mathbf{H}_x^{L+1} = \mathbf{W}_x^{L+1} \mathbf{H}_x^L + \mathbf{b}_x^{L+1}$              |  |  |                   |

$$G_{\boldsymbol{\theta}}(\mathbf{u})(\mathbf{x}) = \mathbf{H}_{\mathbf{u}}^{L+1} \cdot \mathbf{H}_{\mathbf{x}}^{L+1} \quad (\text{A.2})$$

where the training parameter is  $\boldsymbol{\theta} = \{\mathbf{W}_u, \mathbf{b}_u, \mathbf{Wu}^{1:L+1}, \mathbf{b}_u^{1:L+1}, \mathbf{W}_x, \mathbf{b}_x, \mathbf{W}_x^{1:L+1}, \mathbf{b}_x^{1:L+1}\}$ .

#### <span id="page-53-0"></span>Appendix B. Ablation study

The proposed BRDR method comprises three distinct components: pointwise weights in Section 3.2, scaling factor in Section 3.3, and mini-batch training in Section 3.4, implemented in specific sections of our framework. Additionally, in our test cases, we integrate components from existing literature, including a modified fully-connected network (mFCN) and Fourier feature embedding. To evaluate the contributions of each component, we conduct an ablation study by selectively omitting one or more components during each trial on the Allen-Cahn equation described in Section 4.2. As mini-batch training is not employed for the Allen-Cahn equation, we excluded it from the ablation study. For the ablation study, in the absence of mFCN, a standard FCN with an equivalent number of layers and neurons serves as the baseline for comparison. Including the Fourier feature automatically satisfies the periodic boundary conditions, thus eliminating the need for its component loss in the total loss function. Conversely, when the Fourier feature is excluded, we enforce the periodic boundary conditions by incorporating the component loss into the total loss

function. For this purpose, we uniformly sample  $N_B = 200$  boundary points across  $(x, t) \in \{0, 1\} \times [0, 1]$  to calculate the periodic boundary condition loss, subsequently reformulating the total loss function as follows:

$$\mathcal{L}(\boldsymbol{\theta}; \mathbf{w}, s, \boldsymbol{\alpha}) = s \left( \frac{\alpha_R}{N_R} \sum_{i=1}^{N_R} w_R^i \mathcal{R}^2(\mathbf{x}_R^i) + \frac{\alpha_R}{N_B} \sum_{i=1}^{N_B} w_B^i \mathcal{B}^2(\mathbf{x}_B^i) + \frac{\alpha_I}{N_I} \sum_{i=1}^{N_I} w_I^i \mathcal{I}^2(\mathbf{x}_I^i) \right) \quad (\text{B.1})$$

where the weight constants  $\alpha = 1$  is employed. To ensure a fair comparison, the best-performing seed of the BRDR method, as shown in Table 3, is selected for all test cases in the ablation study. The prediction errors for all test cases are listed in Table B.5. Compared to the baseline standard FCN, which lacks advanced components, the addition of mFCN reduces the error by a factor of 3 to 50, as evidenced by the comparison of case pairs 1–9, 2–10, 3–11, 4–12, and 8–16. Similarly, the incorporation of Fourier feature embedding decreases the error by a factor of 3 to 100, as shown by the comparison of case pairs 4–8, 9–13, 10–14, 11–15, and 12–16. The application of the BRDR method reduces the error by a factor of 5 to 15, as demonstrated by the comparison of case pairs 1–4, 9–12, and 13–16. Implementing only the scaling factor reduces the error by a factor of 1 to 3, as indicated by case pairs 1–2, 3–4, 9–10, 11–12, 13–14, and 15–16. Likewise, implementing only pointwise weights reduces the error by a factor of 2 to 10, as shown by case pairs 1–3, 2–4, 9–11, 10–12, and 13–15, 14–16. Figure B.15 illustrates the history of testing error when mFCN and Fourier feature embedding are active, demonstrating that the inclusion of BRDR components also speeds up convergence.

Besides, in our experiments (cases 5, 6, and 7), we observed that when the Fourier feature embedding is used without mFCN, the network fails to converge. We suspect this issue arises from the improper application of the Fourier feature embedding. Specifically, the initial condition,  $u(x, 0) = x^2 \cos(\pi x)$  in Eq. (35), is not strictly

periodic on the interval  $[-1, 1]$  because the first-order derivatives at  $x = -1$  and  $x = 1$  do not match. As a result, the network get trapped into a solution that is significantly different from the exact solution, with the training loss remaining high. In contrast, the inclusion of mFCN can successfully overcome this issue. The BRDR method—with its combination of scaling factor and pointwise weights—also helps alleviate the issue. While our empirical results demonstrate that both mFCN and the BRDR method improve convergence, the mechanisms behind their effectiveness remain unclear and warrant further investigation.

Overall, integrating both mFCN and Fourier feature embedding is essential for significantly reducing the prediction error, and further inclusion of the BRDR method can push the error down to a minimal level.

Regarding training time, incorporating mFCN results in a significant increase in training time. In contrast, integrating Fourier feature embedding reduces training time by approximately 10% by eliminating the need to calculate the boundary loss. Meanwhile, the addition of BRDR components incurs an increase of less than 10% in training time.

<span id="page-56-0"></span>

Table B.5: Relative  $L_2$  prediction error and relative training time cost for each case of the ablation study for the 1D Allen–Cahn Equation. The symbol  $\checkmark$  indicates that the corresponding component is included in the case, whereas  $\times$  denotes that the component is excluded.

|      |    |      |         | Components |           |         |      |
|------|----|------|---------|------------|-----------|---------|------|
|      |    |      |         | Scaling    | Pointwise | Error   | Time |
|      |    | mFCN | Fourier | factor     | weights   |         |      |
| Case | 1  | ✗    | ✗       | ✗          | ✗         | 1.35e-2 | 100% |
| Case | 2  | ✗    | ✗       | ✓          | ✗         | 1.38e-2 | 105% |
| Case | 3  | ✗    | ✗       | ✗          | ✓         | 6.00e-3 | 105% |
| Case | 4  | ✗    | ✗       | ✓          | ✓         | 2.14e-3 | 106% |
| Case | 5  | ✗    | ✓       | ✗          | ✗         | 9.80e-1 | 89%  |
| Case | 6  | ✗    | ✓       | ✓          | ✗         | 9.94e-1 | 97%  |
| Case | 7  | ✗    | ✓       | ✗          | ✓         | 9.97e-1 | 95%  |
| Case | 8  | ✗    | ✓       | ✓          | ✓         | 8.87e-4 | 102% |
| Case | 9  | ✓    | ✗       | ✗          | ✗         | 3.48e-3 | 176% |
| Case | 10 | ✓    | ✗       | ✓          | ✗         | 3.19e-3 | 182% |
| Case | 11 | ✓    | ✗       | ✗          | ✓         | 2.36e-4 | 179% |
| Case | 12 | ✓    | ✗       | ✓          | ✓         | 1.92e-4 | 185% |
| Case | 13 | ✓    | ✓       | ✗          | ✗         | 6.72e-5 | 165% |
| Case | 14 | ✓    | ✓       | ✓          | ✗         | 3.39e-5 | 171% |
| Case | 15 | ✓    | ✓       | ✗          | ✓         | 2.38e-5 | 165% |
| Case | 16 | ✓    | ✓       | ✓          | ✓         | 1.60e-5 | 171% |

![](_page_57_Figure_0.jpeg)

<span id="page-57-0"></span>Figure B.15: Error history of PINN predictions for Allen-Cahn equation. For brevity, the legend abbreviates "scaling factor" as "scaling" and "pointwise weights" as "weights". Note that Fourier feature and the modified fully-connected network is included in the network architecture.
