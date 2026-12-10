## Highlights

### BO-SA-PINNs: Self-adaptive physics-informed neural networks based on Bayesian optimization for automatically designing PDE solvers

Rui Zhang, Liang Li, St´ephane Lanteri, Hao Kang, Jiaqi Li

- We propose a general multi-stage framework—BO-SA-PINNs—which uses BO (based on our proposed hyperparameters search space) to automatically determine the optimal network architecture, learning rate, sampling points distribution and loss function weights for the PDE solvers based on pre-training.
- We introduce a new global self-adaptive mechanism. We use EMA to optimize the loss function weights and employ RAR-D to optimize the distribution of sampling points based on the pre-trained model and the loss information of the second stage;
- We propose a new activation function suitable for PINNs;
- We have verified the effectiveness of BO-SA-PINNs on 2D Helmholtz equation, 2D Maxwell equation in heterogeneous media, 1D viscous Burgers equation and highdimensional Poisson equation, achieving a lower L2 relative error and fewer iterations compared to existing methods.

# BO-SA-PINNs: Self-adaptive physics-informed neural networks based on Bayesian optimization for automatically designing PDE solvers

## Rui Zhang<sup>a</sup>, Liang Li<sup>a\*</sup>, Stéphane Lanteri<sup>b</sup>, Hao Kang<sup>a</sup>, Jiaqi Li<sup>a</sup>

<sup>a</sup>School of Mathematical Sciences, University of Electronic Science and Technology of China, 611731, Chengdu, P.R. China

<sup>b</sup>Universit´e Cˆote d'Azur, Inria, CNRS, LJAD, Sophia Antipolis, France

### Abstract

Physics-informed neural networks (PINNs) is becoming a popular alternative method for solving partial differential equations (PDEs). However, they require dedicated manual modifications to the hyperparameters of the network, the sampling methods and loss function weights for different PDEs, which reduces the efficiency of the solvers. In this paper, we propose a general multi-stage framework, i.e. BO-SA-PINNs to alleviate this issue. In the first stage, Bayesian optimization (BO) is used to select hyperparameters for the training process, and based on the results of the pre-training, the network architecture, learning rate, sampling points distribution and loss function weights suitable for the PDEs are automatically determined. The proposed hyperparameters search space based on experimental results can enhance the efficiency of BO in identifying optimal hyperparameters. After selecting the appropriate hyperparameters, we incorporate a global self-adaptive (SA) mechanism the second stage. Using the pre-trained model and loss information in the second-stage training, the exponential moving average (EMA) method is employed to optimize the loss function weights, and residual-based adaptive refinement with distribution (RAR-D) is used to optimize the sampling points distribution. In the third stage, L-BFGS is used for stable training. In addition, we introduce a new activation function that enables BO-SA-PINNs to achieve higher accuracy. In numerical experiments, we conduct comparative and ablation experiments to verify the performance of the model on Helmholtz, Maxwell, Burgers and high-dimensional Poisson equations. The comparative experiment results show that our model can achieve higher accuracy and fewer iterations in test cases, and the ablation experiments demonstrate the positive impact of every improvement.

Keywords: Physics-informed neural networks, Bayesian optimization, Scientific machine learning, Partial differential equations, Deepxde

\*Corresponding author

Email addresses: uestczr2021@163.com (Rui Zhang), plum\_liliang@uestc.edu.cn, plum.liliang@gmail.com (Liang Li), stephane.lanteri@inria.fr (St´ephane Lanteri), kanghao2022@gmail.com (Hao Kang), 15079492558@163.com (Jiaqi Li)

#### 1. Introduction

PDEs play an important role in mathematical modeling [\[1\]](#page-20-0) in fields such as electromagnetics, acoustics, and fluid mechanics. The core idea is to represent the process through a function that describes its behavior in space and time [\[2\]](#page-20-1). In many practical cases, due to their complexity, PDEs are difficult to obtain analytical solutions, so numerical solutions are needed. One common strategy for solving PDEs is discretization, in which the continuous problem is transformed into a system of algebraic equations to solve. Common methods include the finite element method [\[3\]](#page-20-2), the finite difference method, and the spectral element method. However, traditional numerical methods struggle to solve high-dimensional, nonlinear, and non-smooth PDEs [\[4\]](#page-20-3).

With the booming development of scientific machine learning [\[5\]](#page-20-4), PINNs [\[6\]](#page-20-5) are proposed in 2019, which use neural networks with physical prior information to solve PDEs. PINNs can handle complex problem domains and boundary conditions, and have the potential to solve high-dimensional problems [\[7\]](#page-20-6), but their accuracy is unexpectedly low when solving stiff PDEs or handling complex problem definitions [\[8\]](#page-20-7). In addition, in PINNs training process, the network architecture, loss function weights, sampling points distribution and activation function have a great influence on the accuracy [\[9\]](#page-21-0). If the hyperparameters are not well selected, overfitting or underfitting is likely to occur. Many existing studies select hyperparameters through extensive experiments, empiricism, or random search when PINNs lack strict theoretical convergence guarantees [\[10\]](#page-21-1), but in fact they do not maximize the fitting ability of the network. There are also a few studies that use automatic machine learning to select the hyperparameters of PINNs. For example, a study proposed using Bayesian optimization to select neural network hyperparameters suitable for the Helmholtz equation, but ignored the sampling points distribution and loss function weights [\[11\]](#page-21-2). There are also studies using neural architecture search [\[12\]](#page-21-3) and genetic algorithms [\[13\]](#page-21-4) to select hyperparameters. For the influence of activation functions [\[14\]](#page-21-5), some studies have proposed self-adaptive activation functions to mitigate these challenges and improve performance [\[15\]](#page-21-6).

Additionally, PINNs have been improved through integration with other technologies. For example, some methods combined PINNs with domain decomposition techniques [\[16\]](#page-21-7)[\[17\]](#page-21-8)[\[18\]](#page-21-9), using multiple sub-networks to capture specific regional features, thereby improving training speed and accuracy. Some research used meta-learning methods to pre-train PINNs to build lightweight meta-networks [\[19\]](#page-21-10), enabling the fast and low-cost generation of numerical solutions for PDEs. Other studies have proposed improvements to optimization algorithms. PINNs commonly use the ADAM optimizer and the L-BFGS optimizer, but ADAM is prone to getting stuck in the local optimal solution [\[20\]](#page-21-11). One study combined genetic algorithms with L-BFGS for optimization [\[21\]](#page-21-12). Some papers also improve the performance of PINNs by changing the basic network types, such as RNN [\[22\]](#page-21-13) and ResNet [\[23\]](#page-22-0).

The integration of self-adaptive mechanisms with PINNs has also become a research hotspot. In addition to the adaptive activation function, some introduced a series of adaptive PINN schemes, including non-adaptive weighting of the training loss function, adaptive resampling of sampled points, and time-adaptive methods [\[24\]](#page-22-1). At the same time, one article [\[25\]](#page-22-2) discussed improved self-adaptive weight loss, called SA-PINNs. This method uses a soft attention mechanism to adjust the loss function weights of every sampling point, enhancing the performance of PINNs in difficult regions when approximating the solution.

---

However, computational cost required for existing self-adaptive PINNs is too high, and we plan to further reduce it.

---

---

This paper introduces BO-SA-PINNs, a novel multi-stage self-adaptive PINNs framework that addresses the issues mentioned earlier with higher accuracy and lower computational cost. We briefly summarize the innovations and contributions of this study as follows.

---

- BO-SA-PINNs use BO to automatically determine the optimal network architecture, learning rate, sampling points distribution and loss function weights for PDE solvers based on pre-training. Our proposed hyperparameter search space, derived from experimental findings, enhances the efficiency of BO in identifying optimal hyperparameters.
- A new global self-adaptive mechanism is proposed. We use EMA to optimize the loss function weights and employ RAR-D to optimize the distribution of sampling points based on the pre-trained model and the loss information in the second stage.
- We propose a new activation function suitable for PINNs.
- • We have verified the feasibility of the method on various benchmarks including the 2D Helmholtz equation, the 2D Maxwell equation in heterogeneous media (a complex numbers problem), the 1D viscous Burgers equation and high-dimensional Poisson equation, achieving a lower L2 relative error and fewer number of iterations compared to existing methods.

The remainder of the paper is organized as follows. In Section 2, we provide a brief review of neural network, PINNs and BO. The proposed framework and detailed algorithms are introduced in Section 3. Moreover, the results of the numerical experiments including comparative and ablation experiments are presented in Section 4. In Section 5, we draw some conclusion remarks and provide future plans.

### <span id="page-3-0"></span>2. Methodology

### 2.1. Neural network

## 2.1.1. Fully-connected neural network

Fully-connected neural network (FCNN) is one of the fundamental architectures in deep learning and is widely used due to its ability to approximate any continuous function as stated by the universal approximation theorem [26]. It consists of multiple layers of interconnected neurons, where every neuron in a layer is connected to all neurons in the subsequent layer. Formally, a FCNN with  $L$  layers can be described as a composition of affine transformations followed by nonlinear activation functions.

Let the input be denoted as  $x \in \mathbb{R}^d$ . Each layer  $l$  of the network performs the transformation:

$$h^{(l)} = \sigma(W^{(l)} h^{(l-1)} + b^{(l)}), \quad (1)$$

where,  $h^{(l)}$  represents the activation values of layer  $l$ , with  $h^{(0)} = x$  as the input,  $W^{(l)} \in \mathbb{R}^{d_l \times d_{l-1}}$  is the weight matrix for layer  $l$ ,  $b^{(l)} \in \mathbb{R}^{d_l}$  is the bias vector,  $\sigma(\cdot)$  is a activation function.

---

To update the network parameters  $\theta$ , the gradient of loss function  $\mathcal{L}(\theta)$  is computed via backpropagation and optimized using gradient-based methods such as gradient descent:

---

$$\theta^{t+1} = \theta^t - \eta \nabla_\theta \mathcal{L}(\theta), \quad (2)$$

---

where  $\eta$  is the learning rate,  $\theta^t$  represents the model parameters at iteration  $t$ ,  $\theta^{t+1}$  is the updated parameter after the current iteration.

---

#### 2.1.2. Residual network

Residual network (ResNet) [27] is an advanced architecture designed to ease the training of deep neural networks by mitigating the vanishing gradient problem. The key idea behind ResNet is the introduction of *skip connections*, which enables the network to learn residual mappings relative to the input variations, rather than directly approximating the complete underlying transformations. This architecture effectively resolves gradient vanishing in deep networks through the establishment of gradient highways, significantly enhancing the trainability of deep models. A typical residual block is formulated as:

$$y = \mathcal{F}(x, W_i) + x \quad (3)$$

---

where  $x$  is the input to the block,  $\mathcal{F}(x, W_i)$  represents the residual mapping to be learned, and the addition of  $x$  acts as a shortcut connection.

---

### 2.2. Physics-informed neural networks

Consider the PDE with initial-boundary value as an example: find  $u(x,t)$  such that

$$\mathcal{N}[u(x, t)] = s(x, t), \quad x \in \Omega, \quad t \in [0, T] \quad (4)$$

| $\mathcal{B}[u(x, t)] = g(x, t), \quad x \in \partial\Omega, \quad t \in [0, T]$ | (5) |
|----------------------------------------------------------------------------------|-----|
|----------------------------------------------------------------------------------|-----|

$$\mathcal{I}[u(x, 0)] = h(x), \quad x \in \Omega. \quad (6)$$

where the domain  $\Omega \subset \mathbb{R}^d$  is a close set and  $t \in [0, T]$ . The operators  $\mathcal{N}$ ,  $\mathcal{B}$  and  $\mathcal{I}$  are spatial-temporal differential operators. The unknown true solution  $u(x, t)$  is approximated by the output  $\hat{u}(x, t; \theta)$  of a PINN with inputs  $x$  and  $t$  and network parameters  $\theta$ .

Then, we construct the loss function by incorporating the PDE residual, boundary conditions, initial conditions and numerical data of the solution as follows:

$$\mathcal{L}_R(\theta) = \frac{1}{N_R} \sum_{k=1}^{N_R} \left| \hat{u}(x_R^k, t_R^k; \theta) - s(x_R^k, t_R^k) \right|^2 \quad (7)$$

$$\mathcal{L}_B(\theta) = \frac{1}{N_B} \sum_{k=1}^{N_B} \left| \hat{u}(x_0^k, t_B^k; \theta) - g(x_0^k, t_B^k) \right|^2 \quad (8)$$

$$\mathcal{L}_I(\theta) = \frac{1}{N_I} \sum_{k=1}^{N_I} \left| \hat{u}(x_I^k, t_0^k; \theta) - h(x_I^k, t_0^k) \right|^2 \quad (9)$$

$$\mathcal{L}_D(\theta) = \frac{1}{2N_D} \sum_{k=1}^{N_D} \left| \hat{u}(x_D^k, t_D^k; \theta) - u_D^k \right|^2. \quad (10)$$

where  $\mathcal{L}_R(\theta)$ ,  $\mathcal{L}_B(\theta)$ ,  $\mathcal{L}_I(\theta)$  and  $\mathcal{L}_D(\theta)$  are the PDE residual loss, boundary loss, initial loss of sampling points and MSE of numerical data, respectively. Moreover,  $\{(x_R^k, t_R^k)\}_{k=1}^{N_R}$  is the set of  $N_R$  residual training points in the domain  $\Omega \times (0, T)$ ,  $\{(x_B^k, t_B^k)\}_{k=1}^{N_B}$  is the set of  $N_B$  boundary points,  $\{(x_I^k, t_I^k)\}_{k=1}^{N_I}$  is the set of  $N_I$  initial points and  $\{(x_D^k, u_D^k)\}_{k=1}^{N_D}$  is the set of numerical data of the solution. The total loss function for the PINN is then defined as:

$$\mathcal{L}(\theta) = \omega_R \mathcal{L}_R(\theta) + \omega_B \mathcal{L}_B(\theta) + \omega_I \mathcal{L}_I(\theta) + \omega_D \mathcal{L}_D(\theta) \quad (11)$$

---

where  $\omega_R$ ,  $\omega_B$ ,  $\omega_I$  and  $\omega_D$  are weights corresponding to the four losses. The value of these four weights will affect the learning effect of PINNs [28], but there is no exploration of initialization of loss weights in existing research as far as we know.

---

---

The next step is to use the neural network to optimize the loss function  $\mathcal{L}(\theta)$  and then get the final prediction solution. For some problems, the PDEs only have boundary values which can be handled similarly to the above.

---

#### 2.3. Bayesian optimization

BO [29] is a class of machine-learning-based optimization methods focused on solving the problem:

$$\max_{h \in \mathcal{H}} f(h) \qquad (12)$$

where  $\mathcal{H} \subset \mathbb{R}^D$  is the hyperparameter search space with  $D \leq 10$  according to [29]. Evaluating the objective function  $f(h)$  tends to be computationally expensive and  $f(h)$  is often treated as a black-box, meaning it lacks known convex or linear structure and derivatives are unavailable. The primary goal of BO is to identify the global optimum, rather than being confined to local optima.

The BO framework primarily consists of two key components: surrogate model and acquisition function. Surrogate model is used to model the objective function in  $\mathcal{H}$ . In other words, it is a learning model whose inputs are the observed function values  $(h_i, f(h_i))$  and it provides an estimate of  $f(h)$  over the space  $\mathcal{H}$  once trained.

A popular surrogate model in BO is the Gaussian process regression(GPR) [30]. Given a set of observed data points  $\{(h_i, y_i)\}_{i=1}^n$  with  $y_i = f(h_i)$ , the GPR provides predictions at a new input  $h$  with mean and variance given by:

$$\mu(h) = k(h, H) \left[ K(H, H) + \sigma_n^2 I \right]^{-1} y \quad (13)$$

$$\sigma^2(h) = k(h, h) - k(h, H) \left[ K(H, H) + \sigma_n^2 I \right]^{-1} k(H, h) \quad (14)$$

where,  $H = [h_1, h_2, \dots, h_n]^T$  denotes the matrix of observed inputs and  $y = [y_1, y_2, \dots, y_n]^T$  is the corresponding vector of outputs. The function  $k(\cdot, \cdot)$  represents the kernel function, with  $K(H, H)$  being the associated kernel matrix. Additionally,  $\sigma_n^2$  stands for the observation noise variance, and  $I$  is the identity matrix. After the initial surrogate model is constructed, the acquisition function can be derived to select the next evaluation point. This function is a heuristic evaluation function derived from the surrogate model. For example, the expected improvement (EI) is defined as follows. Let  $f(h^+)$  denote the best function value observed so far. Then, the expected improvement function at the candidate point  $h$  is defined as:

$$EI(h) = (\mu(h) - f(h^+)) \Phi\left(\frac{\mu(h) - f(h^+)}{\sigma(h)}\right) + \sigma(h) \phi\left(\frac{\mu(h) - f(h^+)}{\sigma(h)}\right) \quad (15)$$

where,  $\mu(h)$  and  $\sigma(h)$  are the predictive mean and standard deviation at  $h$ ,  $\Phi(\cdot)$  and  $\phi(\cdot)$  are the cumulative distribution function and probability density function of the standard normal distribution, respectively.

#### <span id="page-6-0"></span>3. BO-SA-PINNs: specific implementation process

Our training process is divided into three stages. The first stage employs BO to determine hyperparameters of network, sampling point distribution and loss function weights. In the second stage, we use global self-adaptive mechanisms to refine sampling point distribution and loss function weights based on real-time training feedback. The third stage is stable optimization. Moreover, the first two stages utilize the ADAM optimizer, while the third stage employs the L-BFGS optimizer. In training process, ADAM uses momentum mechanism and adaptive learning rate to quickly complete loss reduction and preliminary exploration of parameter space at a low computational cost; while L-BFGS achieves superlinear convergence in the smooth region of the loss function by approximating the second-order curvature information of the Hessian matrix, and finally reaches a high-precision numerical solution under physical constraints. In this part, we take the PDE with initial-boundary conditions as an example, other situations can be solved similarly.

### 3.1. Stage 1: select optimal hyperparameters based on BO

### 3.1.1. Hyperparameters search space

There have been studies that apply BO to select hyperparameters in machine learning algorithms including neural networks [31], but for PINNs, the hyperparameters involved are not only related to neural networks. As mentioned above, the determination of PINNs hyperparameters is time-consuming, so we use BO to determine the hyperparameters based on pre-training. Taking the FCNN and ResNet as examples, we only need to determine the input and output of the network, the fundamental network architecture, problem domain,  $\mathcal{L}_R$ ,  $\mathcal{L}_B$  and  $\mathcal{L}_I$  based on the PDEs characteristics. Next, we can execute the first stage. The optional hyperparameter search spaces are shown in Table 1.

Table 1: Hyperparameter Settings<span id="page-6-1"></span>

| Type                 | Hyperparameter |              |                 |              | Range         |
|----------------------|----------------|--------------|-----------------|--------------|---------------|
| Network architecture | Hidden         | layers(FCNN) | /               | Residual     |               |
|                      |                |              |                 | [2,8]        | / [1,4]       |
|                      | Hidden         | neurons      |                 |              | [20,80]       |
| Optimizer            | Learning rate  | for          | ADAM            |              | [0.001, 0.01] |
| Sampling points      |                |              |                 |              |               |
|                      | Domain         | sampling     | points          | [500,        | 5000]         |
|                      | Boundary       | condition    | sampling        | points [100, | 3000]         |
| Initial              | condition      |              | sampling points | [100,        | 1200]         |
| Loss function        |                |              |                 |              |               |
| PDE                  | residual       | loss         | weight          | [0.01,       | 0.10]         |
|                      | Boundary       | condition    | loss weight     | [0.01,       | 0.25]         |
| Initial              | condition      | loss         | weight          | [0.01,       | 0.10]         |

---

Since BO may fall into a local optimal solution and then affect the overall performance [29], the selection of the types and ranges of hyperparameters is very important in order

---

<span id="page-7-0"></span>![](_page_7_Diagram_0.jpeg)

Figure 1: Automated machine learning process

to ensure the performance of BO. The hyperparameter search spaces shown in Table 1 are summarized from rough experiments. If you need to select more than 10 hyperparameters, we recommend you use REMBO [32] and HeSBO [33] because they can better guarantee BO performance in high-dimensional search space. If you have prior knowledge about the optimal hyperparameters, then we recommend that you use prior-BO [34] to explore the search spaces because it can save a lot of time and further explore new hyperparameter groups. If the PDEs are high-dimensional, we recommend increasing the range of sampling points appropriately.

#### 3.1.2. Determine hyperparameters based on pre-training

The objective function of BO is defined as minimizing the L2 relative error:

$$\max_{x \in A} -f(x, t; h) = -\frac{\|\hat{u}(x, t; \theta, h) - u(x, t)\|_2}{\|u(x, t)\|_2} \quad (16)$$

where  $h$  is a set of hyperparameters selected by EL.

Essentially, BO for selecting hyperparameters is a kind of automated machine learning process that simulates manual hyperparameter tuning while reducing the number of hyperparameter configurations to try, enabling the discovery of suitable hyperparameter configuration with lower computational cost. The tuning process is an iterative procedure, as illustrated in Figure 1. The knowledge base consists of configuration-performance tuples. The configuration optimizer selects new configurations, while the controller emulates manual experimentation. In the process, the configuration optimizer uses the current knowledge base to propose a configuration expected to improve performance. A PINN is then generated according to this configuration. After optimizing the PINN for fixed iterations, the L2 relative error is recorded and added as new data to the knowledge base, which subsequently updates based on the observations. This process repeats iteratively until the preset maximum number of iterations is reached.

In BO, we choose GRP as the surrogate model ( $f(x, t; h)$  can be proven to be continuous), EI as the acquisition function. The initial point is set to 10, and the optimization will run for 20 iterations to determine the optimal hyperparameters. In each evaluation, a specific group of hyperparameters is used to form a PINN to train for 500 iterations using the ADAM

optimizer, and the L2 relative error is calculated. The hyperparameter group that yields the smallest L2 relative error will be selected for subsequent training. Additionally, the pre-trained model corresponding to the optimal hyperparameters after training 500 iterations will be saved as the initial model for subsequent training. The BO algorithm for selecting hyperparameters is outlined in Algorithm 1.

#### Algorithm 1 BO for Selecting PINN Hyperparameters

| 1:  | <b>Input:</b> $\mathcal{H}$ : hyperparameter search space, $n_{\text{init}}$ : initial sampling points in $\mathcal{H}$ , $n_{\text{iter}}$ : number of BO iterations |
|-----|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 2:  | <b>Output:</b> $h_{\text{best}}$ : optimal hyperparameters, $N(\cdot; \theta_{\text{best}}, h_{\text{best}})$ : optimal pre-trained network                           |
| 3:  | <b>Step 1: Initialize surrogate model</b>                                                                                                                             |
| 4:  | Generate $n_{\text{init}}$ initial points $h_i$ in $\mathcal{H}$ using Latin Hypercube Sampling (LHS)                                                                 |
| 5:  | <b>for</b> $i = 1, \dots, n_{\text{init}}$ <b>do</b>                                                                                                                  |
| 6:  | Train $\mathcal{N}(x, t; \theta, h_i)$ using ADAM optimizer, record L2 relative error $f(h_i)$ after 500 iterations                                                   |
| 7:  | <b>end for</b>                                                                                                                                                        |
| 8:  | Fit data $D_0 = \{(h_i, f(h_i))\}_{i=1}^{n_{\text{init}}}$ into a Gaussian process regression model                                                                   |
| 9:  | <b>Step 2: Update surrogate model based on acquisition function</b>                                                                                                   |
| 10: | <b>for</b> $j = 1, \dots, n_{\text{iter}}$ <b>do</b>                                                                                                                  |
| 11: | Obtain the acquisition function $a(h)$ defined by the current surrogate model                                                                                         |
| 12: | Find new point $h_j$ maximizing expected improvement: $h_j = \arg \max_{h \in \mathcal{H}} a(h)$                                                                      |
| 13: | Train $\mathcal{N}(x, t; \theta, h_j)$ with ADAM optimizer for 500 iterations and record $f(h_j)$                                                                     |
| 14: | Update Gaussian process regression model with $D_j = D_{j-1} \cup \{(h_j, f(h_j))\}$                                                                                  |
| 15: | <b>end for</b>                                                                                                                                                        |
| 16: | <b>Step 3: Return result</b>                                                                                                                                          |
| 17: | $h_{\text{best}} = \arg \max_{h \in \mathcal{H}} f(h)$ , $\theta_{\text{best}}$ is the network parameter corresponding to the best hyperparameter $h_{\text{best}}$   |
| 18: | Return optimal hyperparameters $h_{\text{best}}$ and optimal network $N(\cdot; \theta_{\text{best}}, h_{\text{best}})$                                                |

### <span id="page-8-0"></span>3.2. Stage 2: global self-adaptive mechanisms

BO efficiently searches for optimal hyperparameters within a limited number of evaluations. However, due to issues such as insufficient evaluations, restrictive model assumptions, and susceptibility to local optima, BO cannot guarantee finding the global optimum. Heuristic self-adaptive mechanisms can help mitigate these limitations to some extent. The global self-adaptive mechanisms introduced in the second stage leverage loss information during training and residual error information from pre-trained model to further explore and adjust hyperparameters.

### 3.2.1. EMA for adjusting loss function weights

This method is designed to enable the optimal loss function weights to be heuristically updated according to the values of the residual loss, boundary loss or initial loss. For example, if the  $\mathcal{L}_R$  is larger, we hope that the network can pay more attention to this part, so we can increase the proportion of  $\omega_R$ . Thus, this method allows the weights to dynamically adjust, with a bias towards the parts of the training that perform poorly.

---

Specifically, the weights for the residual, boundary and initial loss  $(w_R, w_B, w_I)$  are adaptively adjusted based on their recent historical values captured via EMA [35]. Given the

---

current iteration's  $\mathcal{L}_R$ ,  $\mathcal{L}_B$  and  $\mathcal{L}_I$ , respectively, we compute their moving averages  $m_R$ ,  $m_B$  and  $m_I$ . Using these averages, new provisional weights are computed proportionally. To avoid abrupt fluctuations and improve stability, these provisional weights are smoothly updated with the previous weights via another EMA controlled by a factor  $\gamma \in (0, 1)$ . The algorithm of EMA for updating loss function weights is summarized in Algorithm 2.

#### Algorithm 2 EMA for updating loss function weights

| 1: <b>Input:</b> Initial values $\omega_{R0}, \omega_{B0}, \omega_{I0}$ determined by BO, EMA parameter $\beta \in (0, 1)$ for computing moving averages, EMA decay parameter $\gamma \in (0, 1)$ for updating weights |
|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 2: <b>Output:</b> Updated weights $\omega_R, \omega_B, \omega_I$                                                                                                                                                       |
| 3: <b>for</b> 0:1000:5000 iterations in training the optimal model from stage 1 <b>do</b>                                                                                                                              |
| 4:     Compute $\mathcal{L}_R, \mathcal{L}_B$ and $\mathcal{L}_I$ .                                                                                                                                                    |
| 5:     Update moving averages and compute provisional weights:                                                                                                                                                         |

$$m_R^{(t)} = \beta \cdot m_R^{(t-1)} + (1-\beta) \cdot \mathcal{L}_R^{(t)}, \quad m_B^{(t)} = \beta \cdot m_B^{(t-1)} + (1-\beta) \cdot \mathcal{L}_B^{(t)}, \quad m_I^{(t)} = \beta \cdot m_I^{(t-1)} + (1-\beta) \cdot \mathcal{L}_I^{(t)},$$

$$\omega_R'^{(t)} = \frac{m_R^{(t)}}{m_R^{(t)} + m_B^{(t)} + m_I^{(t)}}, \quad \omega_B'^{(t)} = \frac{m_B^{(t)}}{m_R^{(t)} + m_B^{(t)} + m_I^{(t)}}, \quad \omega_I'^{(t)} = \frac{m_I^{(t)}}{m_R^{(t)} + m_B^{(t)} + m_I^{(t)}},$$

## 6: Update weights:

$$\omega_R^{(t)} = \gamma \cdot \omega_R^{(t-1)} + (1-\gamma) \cdot \omega_R^{(t)}, \quad \omega_B^{(t)} = \gamma \cdot \omega_B^{(t-1)} + (1-\gamma) \cdot \omega_B^{(t)}, \quad \omega_I^{(t)} = \gamma \cdot \omega_I^{(t-1)} + (1-\gamma) \cdot \omega_I^{(t)},$$

<span id="page-9-0"></span>

| 7: | Clamp updated weights within predefined ranges to ensure numerical stability |
|----|------------------------------------------------------------------------------|
| 8: | <b>end for</b>                                                               |
| 9: | <b>Return:</b> $\omega_R, \omega_B, \omega_I$                                |

## 3.2.2. RAR-D for adjusting sampling points distribution

In the BO process, we obtain a pre-training model and the number of domain sample points. BO is a greedy algorithm that tends to seek globally optimal sample solution and employs the Hammersley sequence [36] for sampling after determining the number of sampling points for each section. Consequently, high-error regions may not receive sufficient sampling points to learn local features, leading to inadequate training in those areas. Therefore, an adaptive sampling strategy can be introduced: by analyzing the residual error of the pre-training model, we dynamically add new training points in high-error regions, thereby improving the overall approximation accuracy of the network.

However, relying solely on residual maximization to select new points may overlook other potential high-error regions or cause an excessive focus on a small subset of points. To address this, RAR-D [37] proposes a hybrid approach that combines residual-driven refinement with random distribution sampling, aiming to balance the precise localization of high-error regions with comprehensive coverage of the problem domain. The core idea of RAR-D is to first construct a probability distribution based on the residual and then randomly sample new training points from that distribution. The algorithm is summarized in Algorithm 3.

#### Algorithm 3 RAR-D Algorithm

| 1: <b>Input:</b> Optimal pre-trained model $N^*$ , domain sampling points, $n_{\text{iter}}$                                               |
|--------------------------------------------------------------------------------------------------------------------------------------------|
| 2: <b>Output:</b> New domain sampling points distribution                                                                                  |
| 3: <b>for</b> $i = 1$ to $n_{\text{iter}}$ <b>do</b>                                                                                       |
| 4:   Randomly generate 1000 candidate points $\{x_j\}_{j=1,\dots,1000}$ ;                                                                  |
| 5:   Use the optimal pre-trained model to calculate PDE residuals of the candidate points                                                  |
| $x_j: r(x_j) =  [\mathcal{N}^*(x_j)] - f(x_j) ^2$                                                                                          |
| 6:   Normalize the PDE residuals at each point $\hat{r}(x_j) = \frac{r(x_j)}{\max(r(x_j))}$                                                |
| 7:   Form a probability distribution function $P(x_j) = \frac{\hat{r}(x_j)}{\sum_{j=1}^{1000} \hat{r}(x_j)}$                               |
| 8:   Use the constructed PDF to randomly sample 50 new training points based on the probability distribution: $x_{\text{new}} \sim P(x_j)$ |
| 9:   Add the new training points                                                                                                           |
| 10: <b>end for</b>                                                                                                                         |
| 11: <b>Return:</b> New domain sampling points distribution.                                                                                |

<span id="page-10-1"></span><span id="page-10-0"></span>![](_page_10_Figure_2.jpeg)

Figure 2: TG activation function

## 3.3. New activation function—TG activation function

Currently, PINNs typically achieve the best accuracy using  $\tanh(x)$  [38]. For problems with highly oscillatory solutions,  $\sin(x)$  is sometimes considered. However, in practice, we have discovered a new activation function — a tanh function with a Gaussian window — that can further improve the accuracy of PINNs. The function is defined as:

$$\phi(x) = \tanh(x) e^{-\frac{x^2}{2}}. \quad (17)$$

We call it the TG activation function shown in Figure 2 and have proved its effectiveness in Appendix A. By combining the nonlinear mapping capability of tanh with the localized, smoothly decaying characteristic of the Gaussian function, this activation function provides PINNs with enhanced ability to capture local features. As a result, it is well suited for solving a wide variety of PDE problems, enabling stable training and improving accuracy .

#### 3.4. Whole process of BO-SA-PINNs

Our BO-SA-PINNs only require the experimenter to determine the input and output of the network, the fundamental network architecture, problem domain,  $\mathcal{L}_R$ ,  $\mathcal{L}_B$  and  $\mathcal{L}_I$  based on the PDE characteristics. Then our framework can automatically form a high-accuracy PINN. For the combination of ADAM and L-BFGS optimizer, this phased strategy of exploration followed by refinement significantly balances the training efficiency and the accuracy of the solution in solving complex PDEs through ADAM’s global rough adjustment and L-BFGS’s local refinement. The algorithm of BO-SA-PINNs is summarized in Algorithm 4.

#### Algorithm 4 Complete Process of BO-SA-PINNs

1. 1: **Input:** Network input and output, problem domain,  $\mathcal{L}_R, \mathcal{L}_B$  and  $\mathcal{L}_I$
2. 2: **Output:** Prediction solution  $\hat{u}(x, t; \theta)$
3. 3: **Stage 1: BO for Best Hyperparameters**
4. 4: Use Algorithm 1 to select the optimal hyperparameters
5. 5: **Return:** Optimal pre-trained model and hyperparameters
6. 6: **Stage 2: Self-Adaptive Mechanisms**
7. 7: Based on the optimal pre-trained model from Stage 1, perform the Algorithm 3
8. 8: **for** 0:1000:5000 iterations **do**
9. 9:     Perform ADAM optimization on the optimal pre-trained model
10. 10:     Use Algorithm 2 to update the loss function weights
11. 11: **end for**
12. 12: **Return:** New SA-model and sampling points distribution
13. 13: **Stage 3: Training PINN**
14. 14: Train the new SA-model using L-BFGS for 5000-10000 iterations
15. 15: **Return:** Prediction solution  $\hat{u}(x, t; \theta)$

<span id="page-11-1"></span>The overall process framework is shown in Figure 3.

#### <span id="page-11-0"></span>4. Numerical examples

In this section, numerical experiments will be conducted to demonstrate the performance of BO-SA-PINNs on various benchmarks. BO-SA-PINNs not only achieve higher accuracy and solution efficiency compared to the baseline PINNs, but also outperform improved PINNs like SA-PINNs in terms of both accuracy and solution efficiency in some test cases. To improve the efficiency of BO, we vary discrete hyperparameters using different step sizes. The number of neural network layers and hidden neurons increase by a step size of 1, while sampling points change in units of 50. For continuous hyperparameters, the loss function weights are adjusted with a step size of 0.0001, and the learning rate varies with a step size of 0.001. EMA decay parameter  $\beta \in (0, 1)$  and  $\gamma \in (0, 1)$  are both set to 0.999.

All experiments are conducted on an Nvidia RTX 4090D, with evaluation metrics being L2 relative error and the number of iterations. In addition, we also need to compare the number of sampling points and the complexity of the neural network of different methods, because the number of sampling points and the complexity of the neural network affect the

<span id="page-12-0"></span>![](_page_12_Diagram_0.jpeg)

Figure 3: Entire process of BO-SA-PINNs; Stage 1 is selecting suitable hyperparameters, stage 2 is using self-adaptive mechanisms to adjust loss function weights and sampling points distribution, stage 3 is stable optimization.

computational cost of each iteration. We conduct 5 random experiments for each case and record the optimal L2 relative error. Our code is based on DeepXde [39] and can be obtained on our github<sup>1</sup>. We also present the optimal relevant hyperparameters for each numerical experiment in Appendix B.

## 4.1. 2D Helmholtz equation

The Helmholtz equation is typically used to describe the behavior of wave and diffusion processes, and can be employed to model evolution in a spatial domain or combined spatial-temporal domain. Here we study a particular Helmholtz PDE existing only in the spatial  $(x, y)$  domain, described as:

$$u_{xx} + u_{yy} + k^2 u - s(x, y) = 0 \quad (18)$$

| $u(-1, y) = u(1, y) = u(x, -1) = u(x, 1) = 0$ | (19) |
|-----------------------------------------------|------|
|-----------------------------------------------|------|

where  $x \in [-1, 1]$ ,  $y \in [-1, 1]$ ,  $u(x, y)$  denotes the field variable and the forcing term is defined as:

| $s(x, y) = -(a_1\pi)^2 \sin(a_1\pi x) \sin(a_2\pi y) - (a_2\pi)^2 \sin(a_1\pi x) \sin(a_2\pi y) + k^2 \sin(a_1\pi x) \sin(a_2\pi y)$ | (20) |
|--------------------------------------------------------------------------------------------------------------------------------------|------|
|--------------------------------------------------------------------------------------------------------------------------------------|------|

<span id="page-12-1"></span>

<sup>1</sup>The code is available at <https://github.com/zr77777777777/B0-SA-PINNs.git>

The source term results in a closed-form analytical solution:

$$u(x, y) = \sin(a_1\pi x) \sin(a_2\pi y). \quad (21)$$

#### 4.1.1. Comparative experiments and ablation experiments

In this experiment, the total number of iterations is 15,500 (500, 5000, 10000 iterations for three stages respectively). We conducted comparative experiments with the baseline PINN and SA-PINN, whose experimental results are taken from [20] and [25]. We found that the L2 relative error of BO-SA-PINN was  $3.21 \times 10^{-4}$ , which is much smaller than the  $1.40 \times 10^{-1}$  of the baseline PINN and the  $3.20 \times 10^{-3}$  of SA-PINN, demonstrating the effectiveness of our method. In addition, we also performed ablation experiments on this problem to validate the importance of each improvement and the TG activation function has the greatest impact. Removing the TG activation function causes the performance to drop by about 3.7 times; after removing the EMA or SA mechanism, the performance drops by about 1.3 times and 1.4 times. The experimental results are shown in Table 2.

<span id="page-13-0"></span>

Table 2: Comparison of L2 Error for different methods and ablation experiment results of BO-SA-PINN; No TG means that the TG activation function is not used, and  $tanh(x)$  is used; No EMA means that there is no adjustment of the loss function weights; No SA mechanism means that there is no self-adaptive adjustment in stage2.

| Category      | Method    | L2 |    | relative | error | Iterations |
|---------------|-----------|----|----|----------|-------|------------|
| Baseline PINN |           | 1  | 40 | × 10     | − 1   | 40000      |
| SA-PINN       |           | 3  | 20 | × 10     | − 3   | 20000      |
| BO-SA-PINN    |           | 3  | 21 | × 10     | − 4   | 15500      |
| No            | TG        | 1  | 52 | × 10     | − 3   | 15500      |
| No            | EMA       | 7  | 34 | × 10     | − 4   | 15500      |
| No SA         | mechanism | 7  | 75 | × 10     | − 4   | 15500      |

Regarding the number of sampling points, BO-SA-PINN uses 3,000 initial sampling points and 500 sampling points selected by RAR-D, while SA-PINN uses 100,400. Therefore, BO-SA-PINN uses approximately 96.5% fewer sampling points compared to SA-PINN and reduces the cost of each iteration. Another interesting phenomenon in this case is that SA-PINN selects a large number of domain sampling points, while BO-SA-PINN selects more boundary sampling points. From the perspective of the cost of neural network training, the network architecture of BO-SA-PINN is [2,74,74,1], with a total number of parameters of 5847, and the network architecture of SA-PINN is [2,50,50,50,50,1], with a total number of parameters of 7851. The number of neural network parameters of BO-SA-PINN is significantly lower, 25.5% less. In this case, the total training time is 614.5 seconds. From this we can see that BO-SA-PINN can indeed improve training efficiency, both in terms of memory overhead and training time.

## 4.1.2. Comparative experiments to verify the advantages of TG activation function

In order to more intuitively demonstrate the optimization of the training process brought by the TG activation function, we show the loss function value during the training process.

<span id="page-14-0"></span>![](_page_14_Figure_0.jpeg)

Figure 4: Train loss and test loss of TG activation function (TG),  $\tanh(x)$  (Tanh),  $\sin(x)$  (Sin) and  $e^{-\frac{x^2}{2}}$  (Gaus); R denotes residual loss and B denotes boundary loss

We can clearly see that the training loss and test loss of TG activation function are both smaller than those of  $\tanh(x), \sin(x)$  and  $e^{-\frac{x^2}{2}}$  during training process in Figure 4, which indicates that the TG activation function has better optimization effect and generalization ability. Judging from the final L2 relative error in Table 3, the TG activation function is better than  $\tanh(x)$ ,  $\sin(x)$  and  $e^{-\frac{x^2}{2}}$  in this case.

<span id="page-14-1"></span>

Table 3: Comparison of L2 Error for different activation functions of BO-SA-PINN

| Activation               | L2 relative error             |
|--------------------------|-------------------------------|
| TG                       | <b>3.21 × 10<sup>−4</sup></b> |
| <i>tanh</i> ( <i>x</i> ) | 1.52 × 10 <sup>−3</sup>       |
| <i>sin</i> ( <i>x</i> )  | 6.91 × 10 <sup>−4</sup>       |
| <i>e<sup>−x</sup></i> /2 | 8.18 × 10 <sup>−4</sup>       |

## 4.2. 2D Maxwell equations for disk scattering— a complex number solver

The 3D Maxwell equations can be simplified by making certain assumptions [40]. We consider a model that is infinitely extended along the  $z$ -direction, with a constant cross-sectional shape and dimensions throughout. Furthermore, we assume a uniformly incident wave along the  $x$ -direction, causing all partial derivatives with respect to  $z$  to vanish. Our study is conducted in accordance with the  $TM_z$  mode in frequency domain mode, which is described by the equations below:

$$\begin{cases} \frac{\partial^2 E_{rz}}{\partial x^2} + \frac{\partial^2 E_{rz}}{\partial y^2} + w_r^2 \mu \varepsilon_r E_{rz} = 0 \\ \frac{\partial^2 E_{iz}}{\partial x^2} + \frac{\partial^2 E_{iz}}{\partial y^2} + w_r^2 \mu \varepsilon_r E_{iz} = 0 \end{cases} \quad (22)$$

where  $E_{r_z}$  and  $E_{iz}$  denote the real and imaginary parts of the electric field intensity  $E$  in the  $z$ -direction, respectively,  $\varepsilon_r$  and  $\mu$  are the permittivity and permeability of the material.

In this problem, we solve Maxwell equations for  $E_{rz}$  and  $E_{iz}$  in a square region with a dielectric disk of different materials. The square geometry is assigned the electric and magnetic properties of vacuum. A monochromatic plane wave ( $E_{inc}, H_{inc}$ ) is incident in the vacuum, propagating parallel to the  $z$ -axis. The considered geometry is a square with a side length of 2, on which a dielectric disk with a radius  $R = 0.25$  and a relative permittivity of  $\epsilon_c = 1.0, 1.5, 4.0$  is placed at the center. The addition of this disk introduces a possible discontinuity in the permittivity.

We consider absorbing boundary conditions, which are characterized by absorbing all electromagnetic waves at the boundary, making the problem in the truncated region equivalent to the original open-domain problem:

$$\begin{cases} \mathbf{n} \times \mathbf{E}_r - \sqrt{\frac{\mu}{\epsilon}} \mathbf{n} \times (\mathbf{H}_r \times \mathbf{n}) = \mathbf{n} \times \mathbf{E}_{r,inc} - \sqrt{\frac{\mu}{\epsilon}} \mathbf{n} \times (\mathbf{H}_{r,inc} \times \mathbf{n}) \\ \mathbf{n} \times \mathbf{E}_i - \sqrt{\frac{\mu}{\epsilon}} \mathbf{n} \times (\mathbf{H}_i \times \mathbf{n}) = \mathbf{n} \times \mathbf{E}_{i,inc} - \sqrt{\frac{\mu}{\epsilon}} \mathbf{n} \times (\mathbf{H}_{i,inc} \times \mathbf{n}) \end{cases}, \quad (23)$$

where, **n** is the unit outward normal vector on the truncated boundary, **H**<sub>r</sub> and **H**<sub>i</sub> represent the real and imaginary parts of the magnetic field **H**, **E**<sup>*inc*</sup> and **H**<sup>*inc*</sup> represent the incident electric and magnetic fields, respectively.

The analytical solution is:

$$\begin{cases} u(r, \theta) = \sum_{n=-\infty}^{+\infty} i^n [J_n(Kr) + \alpha_n H_n^{(1)}(Kr)] e^{in\theta} & \text{for } r \leq R \\ u(r, \theta) = \sum_{n=-\infty}^{+\infty} i^n \beta_n J_n(Kr) e^{in\theta} & \text{for } r \geq R \end{cases} \quad (24)$$

where,  $\alpha_n$  and  $\beta_n$  have the following forms:

$$\alpha_n = \frac{\mu K_i J'_n(K_i R) J_n(K R) - K J_n(K_i R) J'_n(K R)}{K H_n^{(1)}(K R) J_n(K_i R) - \mu K_i J'_n(K_i R) H_n^{(1)}(K R)}, \quad (25)$$

$$\beta_n = \frac{K H_n^{(1)'}(KR) J_n(KR) - K H_n^{(1)}(KR) J_n'(KR)}{K H_n^{(1)'}(KR) J_n(K_i R) - \mu K_i J_n'(K_i R) H_n^{(1)}(KR)}, \quad (26)$$

where  $R$  is the radius of the disk,  $H_n^{(1)}$  and  $H_n^{(1)'}$  are the first-kind Hankel function and its derivative,  $J_n$  and  $J'_n$  are the first-kind Bessel function and its derivative.

## 4.2.1. Comparative experiments and ablation experiments

Possible factors affecting the solution accuracy in this problem include high frequency, discontinuous derivatives caused by non-homogeneous media, and the complex numbers. Therefore, the baseline PINN struggles to solve the problem accurately. The baseline PINN was tested with multiple experiments, with the hidden layers set to  $50 \times 3$ , the learning rate of the ADAM optimizer set to 0.01, 5,000 sampling points within the region, and 2,500

---

boundary sampling points. Additionally, the residual loss and boundary loss weights were set to 0.0125 and 0.15, respectively (This is a set of hyperparameters that others have chosen to solve this problem.).

---

We selected a frequency of 300 MHz, with the dielectric constant in the disk region set to 1.0, 1.5 or 4.0, and the dielectric constant in the square region set to 1.0. The real and imaginary parts of  $E_z$  were solved under high-frequency and different dielectric contrast conditions to test the performance of BO-SA-PINN. We performed comparative experiments with baseline PINN, and we found that when the dielectric constant in the disk region was 1.0 which is not a scattering problem, the L2 relative error of BO-SA-PINN are  $7.98 \times 10^{-5}$  and  $1.11 \times 10^{-4}$ , respectively, which are smaller than the baseline PINN's  $4.66 \times 10^{-4}$  and  $4.38 \times 10^{-4}$ . When the dielectric constant in the disk region is 1.5 and 4.0, the L2 relative error of BO-SA-PINN are  $1.74 \times 10^{-2}$  and  $1.17 \times 10^{-2}$ ,  $2.84 \times 10^{-2}$  and  $6.28 \times 10^{-2}$ , respectively, which are also smaller than the baseline PINN's L2 relative error. We also conducted ablation experiments in this case to further verify the positive role of each improvement and the complete results are recorded in Table 4.

<span id="page-16-0"></span>

| <b>Table 4: L2 Relative Error of PINN, SA-PINN, BO-SA-PINN for 2D Maxwell equation and ablation experiment results</b> |
|------------------------------------------------------------------------------------------------------------------------|
|                                                                                                                        |

|                     |   | Real | L2   | Part | relative |    | error | Part |       |
|---------------------|---|------|------|------|----------|----|-------|------|-------|
| ε s = 1 , ε c = 1 0 |   |      |      |      |          |    |       |      |       |
| PINN                | 4 | 66   | × 10 | − 4  | 4        | 38 | × 10  | − 4  | 20000 |
| BO-SA-PINN          | 7 | 98   | × 10 | − 5  | 1        | 11 | × 10  | − 4  | 10500 |
| No TG               | 3 | 09   | × 10 | − 4  | 2        | 66 | × 10  | − 4  | 10500 |
| ε s = 1 , ε c = 1 5 |   |      |      |      |          |    |       |      |       |
| PINN                | 2 | 06   | × 10 | − 2  | 2        | 30 | × 10  | − 2  | 20000 |
| BO-SA-PINN          | 1 | 74   | × 10 | − 2  | 1        | 17 | × 10  | − 2  | 15500 |
| No TG               | 1 | 73   | × 10 | − 2  | 1        | 21 | × 10  | − 2  | 15500 |
| No EMA              | 1 | 85   | × 10 | − 2  | 1        | 24 | × 10  | − 2  | 15500 |
| No SA Mechanism     | 2 | 03   | × 10 | − 2  | 1        | 58 | × 10  | − 2  | 15500 |
| ε s = 1 , ε c = 4   |   |      |      |      |          |    |       |      |       |
| PINN                | 2 | 07   | × 10 | − 1  | 1        | 59 | × 10  | − 1  | 20000 |
| BO-SA-PINN          | 2 | 84   | × 10 | − 2  | 6        | 28 | × 10  | − 2  | 15500 |
| No TG               | 2 | 88   | × 10 | − 2  | 6        | 32 | × 10  | − 2  | 15500 |
| No EMA              | 2 | 94   | × 10 | − 2  | 6        | 68 | × 10  | − 2  | 15500 |
| No SA Mechanism     | 3 | 91   | × 10 | − 2  | 8        | 03 | × 10  | − 2  | 15500 |

## 4.2.2. Experiments to verify the effectiveness of BO-SA-PINNs on ResNet

In order to verify that this framework is not only effective for the hyperparameter selection of FCNN, but also has similar effects on other network types, we chose to use ResNet for verification. The problem parameters are set to  $f = 300\text{MHz}$ ,  $\varepsilon_s = 1, \varepsilon_c = 4$ . The experimental results are shown in Table 5. From the experimental results, we can see that the BO-SA-PINN framework can be applied to ResNet, and ResNet may be able to achieve an approximately accurate solution faster than FCNN. Thus, in complex problem situations, perhaps ResNet would be a better choice.

![](_page_17_Figure_0.jpeg)

Figure 5: Predicted solution, true solution, and error of 2D Maxwell problem of BO-SA-PINN in  $f = 300\text{MHz}$ ,  $\epsilon_s = 1, \epsilon_c = 1.5$ , including real part and imaginary part

### 4.3. Viscous Burgers equation

We define a Burgers equation:

$$\frac{\partial u}{\partial t} + u \frac{\partial u}{\partial x} = \nu \frac{\partial^2 u}{\partial x^2}, \quad x \in [-1, 1], \quad t \in [0, 1] \quad (27)$$

with the Dirichlet boundary conditions and initial conditions:

| $u(-1, t) = u(1, t) = 0, \quad u(x, 0) = -\sin(\pi x).$ | (28) |
|---------------------------------------------------------|------|
|---------------------------------------------------------|------|

The inputs of 1D viscous Burgers equation are  $x$  and  $t$ , and the output is  $\hat{u}(x, t; \theta)$ . The reference solution data for this problem comes from DeepXDE [39]. To solve this problem, the required number of iterations was 5500 (with 500, 2000, and 3000 iterations in three stages, respectively). The final output L2 relative error is  $\mathbf{3.56} \times \mathbf{10^{-4}}$ , and if we choose to use  $\tanh(x)$ , the L2 relative error is  $3.59 \times 10^{-4}$ , which are both better than the  $4.80 \times 10^{-4}$  from SA-PINN[25] and the  $6.70 \times 10^{-4}$  from the baseline PINN[6]. In this case, BO-SA-PINN uses 7250 sampling points and 500 sampling points selected by RAR-D, while SA-PINN uses 10400 sampling points, thus using 25.5% fewer sampling points. However, the number of parameters of the neural network will be larger in this case.

## 4.4. nD Poisson equation

Compared to traditional numerical methods, PINN has the significant advantage of solving high-dimensional problems. Therefore, we validate the performance of BO-SA-PINN on

Table 5: L2 Relative Error of different network types for 2D Maxwell equation

<span id="page-18-0"></span>

| Network type | Method     | L2 relative error     |                       | Iterations |
|--------------|------------|-----------------------|-----------------------|------------|
|              |            | Real Part             | Imaginary Part        |            |
| FCNN         | PINN       | $2.07 \times 10^{-1}$ | $1.59 \times 10^{-2}$ | 20000      |
|              | BO-SA-PINN | $2.84 \times 10^{-2}$ | $6.28 \times 10^{-2}$ | 15500      |
| ResNet       | PINN       | $4.24 \times 10^{-2}$ | $8.16 \times 10^{-2}$ | 15000      |
|              | BO-SA-PINN | $3.00 \times 10^{-2}$ | $6.29 \times 10^{-2}$ | 8500       |

the 3D, 4D, and 5D Poisson equation and compare it with the baseline PINN. We are studying the following n-dimensional Poisson equation defined on the spatial domain  $x \in \Omega = [-1, 1]^n$ .

$$\Delta u(x) = \sum_{i=1}^n \exp(x_i) \quad (29)$$

| $u(x) = 0$ | on | $\partial\Omega$ | (30) |
|------------|----|------------------|------|
|            |    |                  |      |

This source term leads to a closed-form analytical solution for the Poisson equation, which is:

$$u(x) = \sum_{i=1}^n \exp(x_i) \quad (31)$$

The total number of iterations is set to 5500. To solve this problem, the required number of iterations was 5500 (with 500, 2000, and 3000 iterations in three stages, respectively). Since we do not know the hyperparameters chosen by others, we select the hyperparameters of the baseline PINN according to our own experience in this experiment, which is also in line with the actual experimental scenario. For the baseline PINN, there are 2500 ADAM iterations and 3000 L-BFGS iterations. For the baseline PINN, we use a 50×3 hidden layer, set the learning rate of the ADAM optimizer to 0.001, use 5000 interior sampling points, and 3500 boundary sampling points. Additionally, both the residual loss and boundary loss weights are set to 1. The experiment results are shown in Table [6.](#page-18-1)

<span id="page-18-1"></span>Table 6: Comparison of BO-SA-PINN and PINN for different dimensions Poisson equation

| Method     | L2 |    | relative | error |
|------------|----|----|----------|-------|
| BO-SA-PINN | 4  | 52 | × 10     | − 5   |
| PINN       | 3  | 13 | × 10     | − 1   |
| BO-SA-PINN | 6  | 57 | × 10     | − 5   |
| PINN       | 2  | 48 | × 10     | − 1   |
| BO-SA-PINN | 9  | 00 | × 10     | − 5   |
| PINN       | 2  | 52 | × 10     | − 1   |

#### <span id="page-19-0"></span>5. Conclusion

In this paper, we propose BO-SA-PINNs, a novel multi-stage PINN framework that can automatically design suitable PDE solvers and adaptively optimize the sampling point distribution and loss function weights based on training information, which can greedily maximize the performance of the PDE solvers. And a new activation function TG is proposed and has been illustrated to be effective. Comparative experiments for solving the 2D Helmholtz, 2D Maxwell and 1D Burgers equations show that BO-SA-PINNs outperform baseline PINNs and perform better than SA-PINNs in some cases. The ablation experiments verify the positive effect of each improvement including the TG activation function and self-adaptive mechanisms. Experimental results for solving the nD Poisson equation demonstrate that BO-SA-PINNs have the potential for efficiently solving high-dimensional problems. In total, BO-SA-PINNs can achieve higher accuracy and efficiency in many cases.

We believe that BO-SA-PINNs open up new possibilities for the application of deep neural networks in both forward and inverse modeling in engineering and science. However, there are still many improvements needed in PINNs. For example, since using the TG activation function in this problem will cause possible overfitting in the third stage in some extreme cases but the TG activation function performs much better than  $\tanh(x)$  in the early stage of training, we hope to find a way to prevent the overfitting problem in the future study. We can also develop optimization algorithms better suited for PINNs. Furthermore, ensuring that BO can find the global optimum and improving the generalization ability of PINNs through uncertainty metrics are also meaningful research directions.

### <span id="page-19-1"></span>Appendix A. Justification of TG activation function

Universal Approximation Theorem states that a feedforward neural network with a single hidden layer and sufficient hidden units can approximate any continuous function to an arbitrary degree of precision, given that the activation function satisfies certain conditions. For the TG activation function  $\phi(x) = \tanh(x)e^{-x^2/2}$ , it satisfies the conditions of the theorem, and the specific proof is as follows:

 $\phi(x)$  is the product of two continuous functions  $\tanh(x)$  and  $e^{-x^2/2}$ . Since the product of continuous functions is also continuous,  $\phi(x)$  is continuous on  $\mathbb{R}$ .

Suppose  $\phi(x)$  is a polynomial function, then its Taylor expansion should have a finite number of terms. However:

$$\tanh(x) = x - \frac{x^3}{3} + \frac{2x^5}{15} - \dots \text{ an infinite series}$$

$$e^{-x^2/2} = 1 - \frac{x^2}{2} + \frac{x^4}{8} - \dots \text{ an infinite series}$$

Thus,  $\phi(x)$ , has an infinite number of terms in its Taylor expansion, and as  $|x| \rightarrow \infty$ ,  $\phi(x) \rightarrow 0$ . Any non-zero polynomial, however, will not tend to zero as  $x$  goes to infinity. Therefore,  $\phi(x)$  cannot be a polynomial function.

According to the conclusion that any continuous and non-polynomial activation function satisfies the conditions for the Universal Approximation Theorem[41], TG is qualified to be an activation function. Specifically, for any continuous function  $f : K \rightarrow \mathbb{R}$  defined on a

---

compact set  $K \subset \mathbb{R}^n$ , there exists a single hidden-layer neural network that can approximate  $f$  to any desired degree of precision by adjusting weights and biases.

---

#### <span id="page-20-8"></span>Appendix B. Specific selecting hyperparameters in numerical experiments

We share the optimal hyperparameters selected in numerical experiments. If you want to solve similar PDEs, you may choose them directly from the Table B.7.

Table B.7: Selected hyperparameters in numerical experiments

| PDEs |              | ω R    | ω B    | ω I    | lr    | n d   | n b  | n i  | layer | neurons |
|------|--------------|--------|--------|--------|-------|-------|------|------|-------|---------|
| 2D   | Helmholtz    | 0.0144 | 0.2406 |        | 0.005 | 1350  | 1650 |      | 2     | 74      |
| 2D   | Maxwell(1.0) | 0.0848 | 0.1215 |        | 0.007 | 1550  | 1200 |      | 6     | 48      |
| 2D   | Maxwell(1.5) | 0.0225 | 0.1081 |        | 0.008 | 3150  | 2500 |      | 5     | 37      |
| 2D   | Maxwell(4.0) | 0.0327 | 0.1810 |        | 0.007 | 4700  | 1500 |      | 5     | 21      |
| 1D   | Burgers      | 0.0410 | 0.0593 | 0.0815 | 0.006 | 4250  | 1900 | 1100 | 7     | 35      |
| 3D   | Poisson      | 0.0767 | 0.1142 |        | 0.007 | 13600 | 1050 |      | 3     | 74      |
| 4D   | Poisson      | 0.0328 | 0.2335 |        | 0.009 | 12150 | 6500 |      | 6     | 59      |
| 5D   | Poisson      | 0.0377 | 0.1565 |        | 0.009 | 9550  | 2700 |      | 3     | 58      |
