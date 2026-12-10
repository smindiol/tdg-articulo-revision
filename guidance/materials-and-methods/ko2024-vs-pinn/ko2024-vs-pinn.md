# VS-PINN: A fast and efficient training of physics-informed neural networks using variable-scaling methods for solving PDEs with stiff behavior

Seungchan Ko\* and Sang Hyeon Park†

#### Abstract

Physics-informed neural networks (PINNs) have recently emerged as a promising way to compute the solutions of partial differential equations (PDEs) using deep neural networks. However, despite their significant success in various fields, it remains unclear in many aspects how to effectively train PINNs if the solutions of PDEs exhibit stiff behaviors or high frequencies. In this paper, we propose a new method for training PINNs using variable-scaling techniques. This method is simple and it can be applied to a wide range of problems including PDEs with rapidly-varying solutions. Throughout various numerical experiments, we will demonstrate the effectiveness of the proposed method for these problems and confirm that it can significantly improve the training efficiency and performance of PINNs. Furthermore, based on the analysis of the neural tangent kernel (NTK), we will provide theoretical evidence for this phenomenon and show that our methods can indeed improve the performance of PINNs.

Keywords: Physics-informed neural networks, variable scaling, stiff behavior, high frequency, spectral bias, neural tangent kernel

### 1 Introduction

Bridging the gap between classical scientific computing and machine learning, the emerging field called scientific machine learning has introduced a completely different framework to compute the solutions of partial differential equations (PDEs). The forefront of this evolution lies within the area of physicsinformed neural networks (PINNs) [\[18,](#page-21-0) [10\]](#page-21-1). Based on the universal approximation property of deep neural networks, the PINNs approximate the solutions of PDEs by incorporating underlying physics into deep neural networks. Due to their simplicity and flexibility in handling a wide range of physical problems involving PDEs, PINNs have recently gained great attention and have been applied to various fields in computational science: bio-medical science [\[22,](#page-21-2) [11\]](#page-21-3), fluids mechanics [\[20,](#page-21-4) [19,](#page-21-5) [9,](#page-20-0) [4,](#page-20-1) [21\]](#page-21-6), uncertainty quantification [\[30,](#page-22-0) [32,](#page-22-1) [29\]](#page-22-2) and meta-material design [\[12,](#page-21-7) [3\]](#page-20-2). Moreover, since the PINNs utilize randomlyselected collocation points as training samples in the spatio-temporal domain, the PINNs are available for high-dimensional PDEs [\[24,](#page-21-8) [6\]](#page-20-3), on the domains with complex geometries [\[13,](#page-21-9) [23,](#page-21-10) [26,](#page-22-3) [14\]](#page-21-11).

However, despite the significant empirical success of PINNs, we only have limited knowledge about the behavior of these constrained neural networks during their training process, and the training of PINNs often fails. In particular, since neural networks typically assume a smooth prior, it is often challenging to train PINNs to learn a solution with a sharp transition which poses significant obstacles for the model prediction. For example, some recent studies have illustrated that training PINNs with fully-connected neural networks usually suffers from so-called spectral bias or F-principle meaning that it is difficult for PINNs to learn functions with high frequencies [\[17,](#page-21-12) [2,](#page-20-4) [25\]](#page-21-13). Furthermore, it has recently been observed

<sup>∗</sup>Department of Mathematics, Inha University, Incheon, Republic of Korea. Email: scko@inha.ac.kr

<sup>†</sup>Department of Mathematics, Inha University, Incheon, Republic of Korea. Email: 12181868@inha.edu

that the PINNs have some problems regarding convergence and accuracy when the target functions have sharp spatial transitions or fast temporal evolution [27]. Some previous works investigated the ways to handle these issues. For example, [28] theoretically analyzed the training process of PINNs based on the recently developed neural tangent kernel (NTK) [8], which explores the connection between deep neural networks and the kernel regression, elucidating the training dynamics. From the intuition obtained in the analysis, the authors proposed an NTK-guided gradient-descent algorithm to efficiently train PINNs without spectral-bias pathology and achieved remarkable improvements on various benchmark problems. In order to handle stiff PDEs, the authors of [15] developed Self-Adaptive PINNs, a novel paradigm for training PINNs using trainable weights based on the attention mechanism. On the other hand, for the singular perturbation problem which is another area in stiff PDEs, [5] developed a semi-analytic PINN method, based on the so-called corrector functions obtained from the boundary layer analysis.

In contrast to these methods, the present paper aims to provide a completely different method for tackling the aforementioned problems. In particular, we will propose a novel training method for PINNs using variable-scaling, which we have named VS-PINNs (variable-scaling physics-informed neural networks). Scaling is a common technique in the analysis of PDEs, but to the best of our knowledge, the idea has never been applied to train PINNs. Throughout various numerical experiments, we will show that this method can greatly improve the performance of PINNs and it is very effective in solving stiff problems. As it will be made clear soon, our method is simple and no significant extra computational costs are incurred. Furthermore, it also offers computational flexibility, resulting in significant advancements in accuracy and learning efficiency for various computational problems.

The rest of the paper is organized as follows. In Section 2, we will collect some preliminary materials including brief descriptions of the PINNs and the NTK, which will be considered throughout the paper. In Section 3, we shall describe the method that we mainly propose in this paper. And then in Section 4, we will perform comprehensive experiments to evaluate the performance of the proposed method. Throughout the numerical simulation of a wide range of PDEs with stiff behavior, high frequency and even for nonlinear problems, we will illustrate the effectiveness of the method we propose. Once we empirically confirm the better performance of the new method, in Section 5, we will also rigorously investigate the proposed method by using the NTK. By examining the eigenvalues of the NTK of VS-PINNs, we will provide some theoretical evidence on why the proposed method can indeed improve the performance of PINNs. Finally in Section 6, we will make a concluding remark, addressing the limitation and further improvement of the method, as well as the future research direction regarding the VS-PINNs.

## <span id="page-1-0"></span>2 Preliminary

### 2.1 Physics-Informed Neural Networks

In this section, we will briefly review the concept of physics-informed neural networks (PINN) [18]. For the description of the method, let us consider the following problem on a bounded open domain  $\Omega \subset \mathbb{R}^d$ :

<span id="page-1-1"></span>
$$\begin{aligned}\mathcal{D}[u](\mathbf{x}) &= f(\mathbf{x}), & \mathbf{x} &\in \Omega, \\ u(\mathbf{x}) &= g(\mathbf{x}), & \mathbf{x} &\in \partial\Omega,\end{aligned}\tag{2.1}$$

where  $\mathcal{D}$  is a differential operator and  $u : \bar{\Omega} \rightarrow \mathbb{R}$  is the unknown function with the variable  $\mathbf{x} = (x_1, x_2, \dots, x_d) \in \Omega$ . For the sake of simplicity, for time-dependent problems, we regard the temporal variable  $t$  as an additional coordinate of  $\mathbf{x}$ . Hence  $\Omega$  may denote the spatio-temporal domain, and the initial condition can be regarded as a special type of boundary data on  $\partial\Omega$ . The main idea of the PINN is to approximate the solution  $u(\mathbf{x}, t)$  with a deep neural network  $u(\mathbf{x}, t; \boldsymbol{\theta})$ , where  $\boldsymbol{\theta}$  is a collection of all parameters of the neural network. To train the model, we minimize the so-called *physics-informed loss function* consisting of the residual of the given PDE in the domain and the differences of the neural network with the imposed conditions on the boundary. More precisely, the neural network is trained by

<span id="page-2-0"></span>![](_page_2_Diagram_0.jpeg)

Figure 1: Schematic illustration of the physics-informed neural network. The left part visualizes a standard feed-forward neural network parameterized by  $\theta$ , while the right part imposes the given physical laws to the neural network.

minimizing the total loss

<span id="page-2-3"></span><span id="page-2-2"></span><span id="page-2-1"></span>
$$\mathcal{L}_{\text{total}} = \lambda_r \mathcal{L}_{\text{res}} + \lambda_d \mathcal{L}_{\text{data}}, \quad (2.2)$$

where each loss function is defined as follows:

$$\mathcal{L}_{\text{res}} = \frac{1}{N_r} \sum_{i=1}^{N_r} |\mathcal{D}[u](\mathbf{x}_r^i; \boldsymbol{\theta}) - f(\mathbf{x}_r^i)|^2, \quad (2.3)$$

$$\mathcal{L}_{\text{data}} = \frac{1}{N_b} \sum_{j=1}^{N_b} \left| u(\mathbf{x}_b^j; \boldsymbol{\theta}) - g(\mathbf{x}_b^j) \right|^2. \quad (2.4)$$

Here  $N_r$ ,  $N_b$  denote the batch sizes,  $\lambda_r$ ,  $\lambda_b$  are the weights for the residual and boundary data respectively. Typically,  $\mathbf{x}_r^i$  and  $\mathbf{x}_b^j$  are randomly sampled from the uniform distributions  $\mathcal{U}(\Omega)$  and  $\mathcal{U}(\partial\Omega)$  respectively, and all the derivatives involved in the loss function can be computed accurately and quickly using reverse-mode *automatic differentiation* [1, 16]. This ensures that information on initial/boundary conditions propagates the interior domain while satisfying the physics laws represented as PDEs, and is the main reason why we call it a “physics-informed” neural network. If we have any sensor data for training, in other words, the ground-truth data  $(\mathbf{x}_s^i, y_s^j)$  with  $y_s^i = u(\mathbf{x}_s^i)$  for all  $i = 1, 2, \dots, N_s$ , we can further add the so-called supervised loss  $\mathcal{L}_{\text{sup}} = \sum_{i=1}^{N_s} |u(\mathbf{x}_s^i; \boldsymbol{\theta}) - y_s^i|^2$  to the total loss, which is known to improve the performance of the model. However, in this paper, we will not consider this type of loss function, and propose a novel method which can train the PINN efficiently without the use of the training data. The schematic illustration of the PINN is depicted in Figure

### 2.2 Neural Tangent Kernel

In the seminar work [8], the authors proposed a novel approach, the so-called neural tangent kernel (NTK), that opened up new avenues in the analysis of training neural networks. The authors showed that under a certain parameter initialization, as the width of the layer increases infinitely, the kernel becomes constant during training so that training neural networks is equivalent to performing a deterministic kernel regression. In other words, under appropriate conditions, analysis of training using gradient descent can

be regarded as a kernel regression analysis. In this section, we will briefly introduce the theory of NTK, which will be used in the later section to theoretically investigate the method proposed in this paper.

Let us consider the scenario where we need to minimize the square loss function on a dataset  $(\mathbf{x}_i, y_i)_{i=1}^m$ ,  $\frac{1}{2} \sum_{i=1}^m (y_i - u(\mathbf{x}_i; \boldsymbol{\theta}))^2$ , where  $u$  is parametrized by  $\boldsymbol{\theta}$ . A continuous version of gradient descent (gradient flow) can be written as

$$\frac{\mathrm{d}\boldsymbol{\theta}(t)}{\mathrm{d}t} = -\nabla_{\boldsymbol{\theta}}\mathcal{L}(\boldsymbol{\theta}(t)) = -\sum_{i=1}^m (y_i - u(\mathbf{x}_i; \boldsymbol{\theta}(t))) \nabla_{\boldsymbol{\theta}} u(\mathbf{x}_i; \boldsymbol{\theta}(t)). \quad (2.5)$$

Note further that

<span id="page-3-0"></span>
$$\frac{du(\mathbf{x}; \boldsymbol{\theta}(t))}{dt} = \left[ \frac{du(\mathbf{x}; \boldsymbol{\theta}(t))}{d\boldsymbol{\theta}} \right] \cdot \left[ \frac{d\boldsymbol{\theta}(t)}{dt} \right] = \sum_{i=1}^m (y_i - u(\mathbf{x}_i; \boldsymbol{\theta}(t))) [\nabla_{\boldsymbol{\theta}} u(\mathbf{x}_i; \boldsymbol{\theta}(t))]^T [\nabla_{\boldsymbol{\theta}} u(\mathbf{x}; \boldsymbol{\theta}(t))]. \quad (2.6)$$

This motivates us to define a component of NTK in the following way:

$$\hat{\Theta}(\mathbf{x}, \mathbf{x}')(t) = \left\langle \frac{\partial u(\mathbf{x}; \boldsymbol{\theta}(t))}{\partial \boldsymbol{\theta}}, \frac{\partial u(\mathbf{x}'; \boldsymbol{\theta}(t))}{\partial \boldsymbol{\theta}} \right\rangle.$$

Then over the dataset  $(\mathbf{x}_i, y_i)_{i=1}^m$ , (2.6) can be rewritten as

<span id="page-3-1"></span>
$$\frac{d}{dt} \begin{bmatrix} u(\mathbf{x}_1; \boldsymbol{\theta}(t)) \\ u(\mathbf{x}_2; \boldsymbol{\theta}(t)) \\ \vdots \\ u(\mathbf{x}_m; \boldsymbol{\theta}(t)) \end{bmatrix} = -\hat{\mathbf{\Theta}}(t) \begin{bmatrix} y_1 - u(\mathbf{x}_1; \boldsymbol{\theta}(t)) \\ y_2 - u(\mathbf{x}_2; \boldsymbol{\theta}(t)) \\ \vdots \\ y_3 - u(\mathbf{x}_m; \boldsymbol{\theta}(t)) \end{bmatrix}, \quad (2.7)$$

where  $\widehat{\Theta}(t) \in \mathbb{R}^{m \times m}$  and the  $(i, j)$ -th component of  $\widehat{\Theta}(t)$  is

$$\hat{\Theta}_{ij}(t) = \hat{\Theta}(x_i, x_j) = [\nabla_{\boldsymbol{\theta}} u(x_i; \boldsymbol{\theta}(t))]^T [\nabla_{\boldsymbol{\theta}} u(x_j; \boldsymbol{\theta}(t))].$$

If we write  $\mathbf{U}(t) = \{U_i(t)\}_{i=1}^m$  with  $U_i(t) = y_i - u(\mathbf{x}_i; \boldsymbol{\theta}(t))$ , and suppose the NTK remains constant and positive definite during training (i.e.  $\hat{\boldsymbol{\Theta}}(t) = \hat{\boldsymbol{\Theta}}(0)$  and all the eigenvalues of  $\hat{\boldsymbol{\Theta}}(0)$  are positive). Then from (2.7), we have

$$\frac{d}{dt} \left( \frac{1}{2} \|\mathbf{U}(t)\|_2^2 \right) = -\mathbf{U}^T(t) \widehat{\Theta}(0) \mathbf{U}(t) \leq -\frac{\lambda_0}{2} \|\mathbf{U}(t)\|_2^2,$$

where  $\lambda_0$  is the smallest eigenvalue of  $\hat{\Theta}(0)$ , which leads us to the convergence result

<span id="page-3-2"></span>
$$\|\mathbf{U}(t)\|_2^2 \leq e^{-\lambda_0 t} \|\mathbf{U}(0)\|_2^2. \quad (2.8)$$

Next, we shall discuss the assumption that the NTK remains constant during the training process, and we will briefly review the relevant theory. To do this, let us consider an  $L$ -layer fully-connected neural network  $f(\mathbf{x}) = g_L(\mathbf{x})$  defined recursively as

$$g_\ell(\mathbf{x}) = \frac{1}{\sqrt{n_{\ell-1}}} W_\ell \mathbf{x}_{\ell-1}(\mathbf{x}), \quad \mathbf{x}_{\ell-1}(\mathbf{x}) = \sigma(g_{\ell-1}(\mathbf{x})), \quad \mathbf{x}_0(\mathbf{x}) = \mathbf{x}$$

for  $\ell = 1, 2, \dots, L$  where  $n_\ell$  and  $W^\ell \in \mathbb{R}^{n_\ell \times n_{\ell-1}}$  are the number of neurons and the weight matrix in  $L$ -the layer respectively. We suppose that all weights are initialized with standard Gaussian distributions independently. Let us further assume the circumstance that we aim to minimize a generic differentiable loss function  $\mathcal{L}$ :

$$\frac{d\boldsymbol{\theta}(t)}{dt} = -\nabla_{\boldsymbol{\theta}} \mathcal{L}(\boldsymbol{\theta}(t)) = - \sum_{i=1}^m \frac{\partial \mathcal{L}(y_i, z)}{\partial z} \bigg|_{z=f(\mathbf{x}_i; \boldsymbol{\theta}(t))} \nabla_{\boldsymbol{\theta}} f(\mathbf{x}_i; \boldsymbol{\theta}(t)),$$

where  $\boldsymbol{\theta}$  is a collection of all weights  $\{W_\ell\}$ . One of the main results of the paper [8] is encapsulated in the following theorem.

**Theorem 2.1.** *Assume that the activation function  $\sigma$  is of class  $C^2$  and Lipschitz, and the loss function  $\mathcal{L}$  is Lipschitz. Then the neural tangent kernel  $\hat{\Theta}(t)$  converges in probability to a deterministic kernel independent of  $t > 0$  as  $n_1, n_2, \dots n_{L-1} \rightarrow \infty$ .*

The above theorem demonstrates that training a neural network under Gaussian parameterization is equivalent to conducting a certain kernel method as widths go to infinity.

#### <span id="page-4-0"></span>2.3 Neural Tangent Kernel for PINNs

In [28], the authors investigated the NTK theory for PINNs. They have shown that when the parameters are initialized by the Gaussian distribution and the number of neurons in each layer goes to infinity, the NTK for PINNs is determined by the initial state and it remains constant during the training. To illustrate the relevant theory in more detail, let us consider the problem (2.1), and the corresponding physics-informed loss function (2.2) with (2.3)-(2.4). Then it was proved in [28] that the evolution of  $u$  and  $\mathcal{D}[u]$  can be described by the gradient flow:

$$\begin{bmatrix} \frac{du(\mathbf{x}_b; \boldsymbol{\theta}(t))}{dt} \\ \frac{d\mathcal{D}[u](\mathbf{x}_r; \boldsymbol{\theta}(t))}{dt} \end{bmatrix} = - \begin{bmatrix} \mathbf{K}_{uu}(t) & \mathbf{K}_{ur}(t) \\ \mathbf{K}_{ru}(t) & \mathbf{K}_{rr}(t) \end{bmatrix} \begin{bmatrix} u(\mathbf{x}_b; \boldsymbol{\theta}(t)) - g(\mathbf{x}_b) \\ \mathcal{D}[u](\mathbf{x}_r; \boldsymbol{\theta}(t)) - f(\mathbf{x}_r) \end{bmatrix},$$

where  $\mathbf{K}_{uu}(t) \in \mathbb{R}^{N_b \times N_b}$ ,  $\mathbf{K}_{rr} \in \mathbb{R}^{N_r \times N_r}$  and  $\mathbf{K}_{ru}(t) = [\mathbf{K}_{ur}(t)]^T \in \mathbb{R}^{N_r \times N_b}$  whose  $(i, j)$ -th entries are

<span id="page-4-1"></span>
$$(\mathbf{K}_{uu})_{ij}(t) = \left\langle \frac{du(\mathbf{x}_b^i; \boldsymbol{\theta}(t))}{d\boldsymbol{\theta}}, \frac{du(\mathbf{x}_b^j; \boldsymbol{\theta}(t))}{d\boldsymbol{\theta}} \right\rangle,$$

$$(\mathbf{K}_{ru})_{ij}(t) = \left\langle \frac{d\mathcal{D}[u](\mathbf{x}_r^i; \boldsymbol{\theta}(t))}{d\boldsymbol{\theta}}, \frac{du(\mathbf{x}_b^j; \boldsymbol{\theta}(t))}{d\boldsymbol{\theta}} \right\rangle, \quad (2.9)$$

$$(\mathbf{K}_{rr})_{ij}(t) = \left\langle \frac{d\mathcal{D}[u](\mathbf{x}_r^i; \boldsymbol{\theta}(t))}{d\boldsymbol{\theta}}, \frac{d\mathcal{D}[u](\mathbf{x}_r^j; \boldsymbol{\theta}(t))}{d\boldsymbol{\theta}} \right\rangle.$$

### The matrix

$$K(t) = \begin{bmatrix} K_{uu}(t) & K_{ur}(t) \\ K_{ru}(t) & K_{rr}(t) \end{bmatrix}$$

is called the NTK of a PINN. Motivated by the fact that an infinitely-wide neural network becomes a Gaussian process and its NTK is constant during the training [8], [28] showed that, if the number of neurons of each layer goes to infinity, the NTK of a PINN  $\mathbf{K}(t)$  indeed converges in probability to a deterministic kernel  $\mathbf{K}^*$  and  $\sup_{t \in [0, T]} \|\mathbf{K}(t) - \mathbf{K}(0)\|_2 \rightarrow 0$  for any  $T > 0$ , under some appropriate assumptions.

Since the kernel  $\mathbf{K}(t)$  is positive semi-definite, by the spectral decomposition, we can see that the eigenvalues of the kernel  $\mathbf{K}(t)$  provide some information on the convergence rate for training as presented in (2.8) for given data points (see [28] for details). However, as the number of training data increases, it is not easy to explicitly compute all the eigenvalues individually. Therefore, based on the fact that the trace is equal to the sum of eigenvalues, motivated by [28], we shall used the following averaged quantity to measure the approximate rate of convergence for the training of PINNs

<span id="page-4-2"></span>
$$\frac{\text{Tr}(\mathbf{K}_{uu}(t))}{N_b} + \frac{\text{Tr}(\mathbf{K}_{rr}(t))}{N_r}. \quad (2.10)$$

In the later section, we will explicitly compute the above quantity when the variables are scaled to illustrate the faster convergence of the proposed method in this paper.

# <span id="page-5-0"></span>3 Variable-Scaling Physics-Informed Neural Networks

In this section, we will describe the method we mainly propose in this paper. The key idea of our method is to use a variable-scaling technique in the training process. More precisely, we exploit the change of variable  $\mathbf{x} \mapsto \bar{\mathbf{x}}/N$  to define a loss function, in order to relieve the potential stiff behavior of solutions. After the training is completed, we scale back to the original variable for the solution prediction.

To illustrate the methodology in more detail, let us consider the following PDE of the form:

<span id="page-5-2"></span>
$$F(\mathbf{x}; u, Du, D^2u, \dots, D^k u) = 0 \quad \mathbf{x} \in \Omega, \quad (3.1)$$

$$u(\mathbf{x}) = g(\mathbf{x}) \quad \mathbf{x} \in \partial\Omega,$$

where  $F(\mathbf{x}) = \mathcal{D}[u](\mathbf{x}) - f(\mathbf{x})$  in (2.1) and  $D^j$  denotes the mixed partial derivatives of degree  $j \in \mathbb{N}$ . Now the corresponding residual loss function for the PINN is then given by

<span id="page-5-4"></span>
$$\mathcal{L}_{\text{original}} = \frac{\lambda_r}{N_r} \sum_{i=1}^{N_r} \left| F(\mathbf{x}_r^i; u(\mathbf{x}_r^i), Du(\mathbf{x}_r^i), D^2u(\mathbf{x}_r^i), \dots, D^ku(\mathbf{x}_r^i)) \right|^2 + \frac{\lambda_b}{N_b} \sum_{j=1}^{N_b} \left| u(\mathbf{x}_b^j) - g(\mathbf{x}_b^j) \right|^2, \quad (3.2)$$

where the  $\mathbf{x}_r^i$  and  $\mathbf{x}_b^j$  are i.i.d. random samples chosen from the uniform distribution  $\mathbf{x}_r^i \sim \mathcal{U}(\Omega)$  and  $\mathbf{x}_b^j \sim \mathcal{U}(\partial\Omega)$  respectively. Next, let us introduce a new variable  $\bar{\mathbf{x}} = N\mathbf{x} \in N\Omega := \{N\mathbf{x} : \mathbf{x} \in \Omega\}$  with the notation  $u(\bar{\mathbf{x}}/N) = v(\bar{\mathbf{x}})$ . Intuitively, as we can see from Figure 2, the change of variable  $\mathbf{x} = \bar{\mathbf{x}}/N$  can be interpreted as an  $N$ -times “zoom-in” for the solution profile, and thus it has an effect of reducing any sharp transitions of solution dynamics on the designated domain.

<span id="page-5-1"></span>![](_page_5_Figure_7.jpeg)

Figure 2: An illustration of the effect of the variable scaling when the scaling factor  $N = 50$  is applied to the function  $\exp(-10000x^2)$ . The scaling has the effect of “zoom-in” and the resulting function exhibits relatively less stiff behavior on the designated domain.

By the chain rule, we know that

$$D_{\bar{x}}u(\mathbf{x}) = D_{\bar{x}}u\left(\frac{\bar{\mathbf{x}}}{N}\right) \frac{d\bar{\mathbf{x}}}{d\mathbf{x}} = N D_{\bar{\mathbf{x}}}v(\bar{\mathbf{x}}),$$

and this can be easily extended to  $D_{\vec{x}}^k u(\mathbf{x}) = N^k D_{\vec{x}} v(\vec{\mathbf{x}})$ . Therefore, the given PDE (3.1) can be rewritten as

<span id="page-5-3"></span>
$$F(\bar{\mathbf{x}}/N; v, NDv, N^2D^2v, \dots, N^kD^ku) = 0 \quad \bar{\mathbf{x}} \in N\Omega, \quad (3.3)$$

$$v(\bar{\mathbf{x}}) = g(\bar{\mathbf{x}}/N) \quad \mathbf{x} \in N\partial\Omega.$$

The associate loss function for the representation (3.3) is

<span id="page-6-1"></span>
$$\mathcal{L}_{\text{scaled}} = \frac{\lambda_r}{N_r} \sum_{i=1}^{N_r} \left| F(\bar{\mathbf{x}}_r^i/N; v(\bar{\mathbf{x}}_r^i), NDv(\bar{\mathbf{x}}_r^i), N^2D^2v(\bar{\mathbf{x}}_r^i), \dots, N^kD^kv(\bar{\mathbf{x}}_r^i)) \right|^2 + \frac{\lambda_b}{N_b} \sum_{j=1}^{N_b} \left| v(\bar{\mathbf{x}}_b^j) - g\left(\frac{\bar{\mathbf{x}}_b^j}{N}\right) \right|^2, \quad (3.4)$$

with  $\bar{\mathbf{x}}_r^i \sim \mathcal{U}(N\Omega)$  and  $\bar{\mathbf{x}}_b^j \sim \mathcal{U}(N\partial\Omega)$ . In this scaled loss function, the weight parameters  $\lambda_r$  and  $\lambda_b$  should be carefully chosen according to the result of the scaling. For example, they can be chosen to cancel a common factor or extreme coefficients (see Section 4 for details). The key novel part of our method is to minimize the loss function (3.4) instead of (3.2). Once the training is finished and we obtain the solution prediction  $v(\bar{\mathbf{x}})$ , we pull the variable back to the original scale by the formula

$$u(\mathbf{x}) = v(N\mathbf{x}), \quad (3.5)$$

which is the original solution we aimed to predict at the initial stage. Since the domain  $\Omega$  has become larger to  $N\Omega$  in the method, one may wonder whether we need more random samples for the training. However, as we will illustrate in the numerical experiments in the next section, this is not the case, and we can significantly improve the training efficiency even if we train the model with the same number of random samples from the scaled domain.

## <span id="page-6-0"></span>4 Numerical Experiments

In this section, we will perform a series of numerical experiments to evaluate the performance of the proposed training method against the standard PINNs. As mentioned earlier, the choice of parameters  $\lambda_r$  and  $\lambda_b$  in (3.4) as well as the scaling factor  $N$  is important for the overall performance and they should be carefully selected. As we will see in the numerical experiments in this section, as  $N$  increases, the parameters related to training become more sensitive, which tends to make the training somewhat unstable with more fluctuation in learning curves. Therefore, to leverage the advantages of the VS-PINN while ensuring adequate training stability, it is necessary to choose an appropriate  $N$ . We will also discuss this issue in more details in the later section of this paper, and here we shall demonstrate some basic strategies for choosing these parameters in the experiments.

Throughout the section, the model trained with the original PINN will be compared with the model trained by the proposed variable-scaling technique, and all the other settings including the model architecture, initialization, and the optimizer will be the same. And most importantly, even though the domain is  $N$ -times extended, the number of collocation points for the training is the same for both the original method and the variable-scaling method.

### 4.1 Wave Equation

As a starting point, we shall conduct some experiments solving the one-dimensional wave equation, where the initial data with a high-frequency part is imposed. Namely, we will solve the following problem:

<span id="page-6-2"></span>

| $u_{tt} - u_{xx} = 0$                                 | $(x, t) \in (0, 1) \times (0, 1),$ |       |
|-------------------------------------------------------|------------------------------------|-------|
| $u(0, t) = u(1, t) = 0$                               | $t \in [0, 1],$                    | (4.1) |
| $u(x, 0) = 0$                                         | $x \in [0, 1],$                    |       |
| $u_t(x, 0) = 2\pi \sin(2\pi x) + 10\pi \sin(10\pi x)$ | $x \in [0, 1].$                    |       |

The exact solution for the above problem can be represented as

$$u(x, t) = \sin(2\pi x) \sin(2\pi t) + \sin(10\pi x) \sin(10\pi t),$$

<span id="page-7-0"></span>![](_page_7_Figure_0.jpeg)

Figure 3: Learning curves for the VS-PINNs with the scales  $N = 1, 4, 10$ .

For the baseline model, we use a neural network with 4 hidden layers with 128 neurons for each, activated by the hyperbolic tangent function. By scaling the variables to expand the domain, we can relatively mitigate the high-frequency regions, which could potentially improve the training process. To demonstrate this, we conducted experiments with three different scaling factors  $N = 1, 4, 10$ , which leads us to compute the solutions in three different computational domains  $[0, 1]^2$ ,  $[0, 4]^2$  and  $[0, 10]^2$ . The scaled problem of (4.1) can be written as

$$\begin{aligned} N^2 u_{tt} - N^2 u_{xx} &= 0 & (x, t) &\in (0, N) \times (0, N), \\ u(0, t) = u(N, t) &= 0 & t &\in [0, N], \\ u(x, 0) &= 0 & x &\in [0, N], & (4.2) \\ u_t(x, 0) &= \frac{2\pi}{N} \sin\left(\frac{2\pi x}{N}\right) + \frac{10\pi}{N} \sin\left(\frac{10\pi x}{N}\right) & x &\in [0, N], \end{aligned}$$

and the corresponding scaled loss is

$$\mathcal{L}_{\text{scaled}} = 2\mathcal{L}_{\text{data}} + \frac{1}{N^4} \mathcal{L}_{\text{res}}. \quad (4.3)$$

As mentioned earlier, note that it is reasonable to choose  $\lambda_r = \frac{1}{N^4}$  to cancel the  $N^4$  factor in the residual loss function. For the training, we randomly sample 6400 collocation points for  $\mathcal{L}_{\text{res}}$  and 512 points for  $\mathcal{L}_{\text{data}}$ . The learning-curve comparison for the methods with different scales  $N = 1$  (standard PINN) and  $N = 4, 10$  (VS-PINN) is presented in Figure 3. For each epoch, we compute the relative  $L^2$  error between the true solution and the PINN to evaluate the training efficiency. As the scale increases, we can observe in the figure that the error decreases more quickly and rapidly, meaning that the VS-PINN can learn the target solution with high frequency more efficiently.

We train the model in a zoom-in state, followed by an evaluation in a zoom-out state with the process:  $u(x_{\text{test}}, t_{\text{test}}) = u_{\text{model}}(Nx_{\text{test}}, Nt_{\text{test}})$ . After the 60000 epochs of training, a comparison between the true solution and the predicted solution is illustrated in Figure 4. As we can see from Figure 4, the solution prediction with variable scaling is much more accurate for the high-frequency solution compared to the solution computed by the standard PINN.

<span id="page-8-0"></span>![](_page_8_Figure_0.jpeg)

Figure 4: One-dimensional wave equation: (a) The exact solution versus the predicted solution by training the standard PINN. The relative  $L^2$  error is 6.31e-1. (b) The exact solution versus the predicted solution by training the VS-PINN with the scale  $N = 10$ . The relative  $L^2$  error is 1.20e-2.

#### 4.2 Allen–Cahn Equation

We shall also apply the variable-scaling technique to the PINNs for other types of equations. In particular, it is noteworthy that the change of variable can be used to offset the effect of the extreme coefficient that appeared in the given equation. This idea will be examined through the numerical experiments for the Allen–Cahn equation in this subsection and the singular perturbation problem in the next subsection in order.

The Allen–Cahn equation arises in mathematical physics, which describes the process of phase separation in multi-component alloy systems. From a mathematical perspective, it is the reaction-diffusion-type equation with nonlinear terms, typically assumed to have a small diffusion parameter. We shall perform the experiment in the same setting adopted in [18], which is represented by the following formulation:

| $u_t - 0.0001u_{xx} + 5u^3 - 5u = 0$ | $x \in (-1, 1), \quad t \in (0, 1),$ |
|--------------------------------------|--------------------------------------|
| $u(x, 0) = x^2 \cos(\pi x)$          | $x \in [-1, 1],$                     |
| $u(-1, t) = u(1, t)$                 | $t \in [0, 1],$                      |
| $u_x(-1, t) = u_x(1, t)$             | $t \in [0, 1].$                      |

For the model architecture, we exploit the neural network consisting of 4 hidden layers with 64 neurons for each, and the corresponding parameters are initialized with random initialization using a fixed seed. For training, we first proceed with supervised learning and train the neural network with pre-computed training data as performed in [18]. In addition, in order to further highlight the effectiveness of our method, we will also train the VS-PINN in an unsupervised manner and confirm that we can obtain satisfactory results even for unsupervised learning.

For the supervised learning part, data points that are randomly chosen from the exact solution at  $t = 0.1$  as conducted in [18]. For the other collocation points (both for supervised and unsupervised learning) we select 128 random samples for the periodic boundary conditions, 200 points for the initial

<span id="page-9-1"></span>![](_page_9_Figure_0.jpeg)

Figure 5: Training dynamics for the Allen–Cahn equation using VS-PINN with the scales  $N = 1$  (standard PINN), 10, 100. (a) is for the model trained with the pre-computed training data at  $t = 0.1$  and (b) is for the model trained in an unsupervised manner.

condition and 10000 data points for the interior. For the scaling, we consider the change of variable only for the spatial variable  $x \mapsto \bar{x}/N$ . Through a derivative, we can cancel the diffusion coefficient which might cause a stiff behavior. More precisely, to define the scaled loss function, we shall consider the following scaled problem:

<span id="page-9-0"></span>
$$\begin{aligned} u_t - N^2 \cdot 0.0001u_{xx} + 5u^3 - 5u &= 0 & x \in (-N, N), & t \in (0, 1), \\ u(x, 0) &= (x/N)^2 \cos(\pi x/N) & x \in [-N, N], & \\ u(-N, t) &= u(N, t) & t \in [0, 1], & \\ u_x(-N, t) &= u_x(N, t) & t \in [0, 1]. & \end{aligned} \tag{4.5}$$

As we can see from the scaled problem (4.5), it would be reasonable to choose some large scaling factor  $N$  so that we can cancel the diffusion coefficient 0.0001, which mitigates the potential extreme behavior of solution caused by the biased coefficient. In the simulation, we shall examine the cases when  $N$  is 1 (the standard PINN), 10 and 100 (the VS-PINN). Finally, we use the training loss function with adjusted parameters  $\lambda_{\text{data}} = 2$  and  $\lambda_{\text{res}} = 0.3$ :

$$\mathcal{L}_{\text{scaled}} = 2\mathcal{L}_{\text{data}} + 0.3\mathcal{L}_{\text{res}}.$$

As before, the model is trained in a zoom-in state and the performance is evaluated in a zoom-out state which is the original scale:  $u(x_{\text{test}}, t_{\text{test}}) = u_{\text{model}}(Nx_{\text{test}}, t_{\text{test}})$ .

Figure 5 displays the relative  $L^2$  error for the standard PINN and the VS-PINN as a function of the training epoch. From the training curves, we can confirm that we can significantly improve the training efficiency and obtain higher accuracy both for supervised and unsupervised scenarios. In the case of unsupervised learning, as presented in Figure 5 (b), it was observed that as the domain expanded, the point at which the error began to decrease was delayed when  $N = 100$ . However, as the training proceeds further, we can finally obtain a faster convergence with higher accuracy. For both cases, the solution profiles trained in an unsupervised manner are presented in Figure 6. In particular, the snapshots at  $t = 0.5$  and  $t = 0.9$  are illustrated in the bottom line for both cases. The error was observed to be 2.05e-2 for the standard PINN ( $N = 1$ ) and 3.36e-3 for the VS-PINN ( $N = 100$ ). As we can see from these pictures, the solution prediction via the VS-PINN better captures the stiff behavior of the solution.

<span id="page-10-0"></span>![](_page_10_Figure_0.jpeg)

Figure 6: *Top left:* Plot of the prediction  $\hat{u}(x, t)$  by the standard PINN. *Top right:* Plot of the prediction  $\hat{u}(x, t)$  via the VS-PINN. *Bottom left:* Snapshots of the prediction  $\hat{u}(x, t)$  using the original PINN (blue solid curve) vs. the exact solution  $u(x, t)$  (red dashed curve) at  $t = 0.5$  and  $t = 0.9$ . *Bottom right:* Snapshots of the prediction  $\hat{u}(x, t)$  via the VS-PINN (blue solid curve) vs. the exact solution  $u(x, t)$  (red dashed curve) at  $t = 0.5$  and  $t = 0.9$ .

### 4.3 Boundary-Layer Problem

The next example focuses on the singularly perturbed boundary-layer problem, which is a well-known challenge in scientific computing. If the diffusion coefficient is small, the solution exhibits a steep increase in thin regions near boundaries which may lead to failures in overall prediction. Typically, in such a case, neural-network-based solution prediction often has difficulties in finding optimal solutions. This is also mainly due to the spectral bias phenomenon mentioned in the introduction of this paper [17]. We aimed to alleviate such sharp changes through a variable scaling. Specifically, as mentioned earlier, if we make a change of variable, a small diffusion coefficient can be canceled by the Jacobian factor. To illustrate this idea, we shall consider the following one-dimensional singular perturbation problem: for a small parameter  $0 < \varepsilon \ll 1$ ,

<span id="page-10-1"></span>
$$\begin{aligned} \varepsilon u_{xx} + u_x + 1 &= 0 & x \in [0, 1], \\ u(0) &= u(1) = 0. \end{aligned} \tag{4.6}$$

The exact solution can be computed analytically, and is presented as follows:

$$u(x) = \frac{1}{1 - e^{-1/\varepsilon}} - x - \frac{1}{1 - e^{-1/\varepsilon}} e^{-x/\varepsilon}.$$

When  $\varepsilon$  is sufficiently small, we can ignore the term  $e^{-1/\varepsilon}$  and the solution is reduced to

$$u(x) = 1 - x - e^{-x/\varepsilon}.$$

This solution has a slope of  $1/\varepsilon - 1$  at  $x = 0$  and it attains its maximum at  $x = -\varepsilon \ln(\varepsilon)$ , indicating there is an explosive change near the boundary. We set  $\varepsilon = 1e-6$  and perform the change of variable with the

![](_page_11_Figure_0.jpeg)

Figure 7: Left: Exact solution of [\(4.6\)](#page-10-1) compared with the solution prediction by the standard PINN and the VS-PINN. Right: Learning curves for both the original PINN and the VS-PINN.

scale  $N = 1000$  so that we can remove the effect of  $\varepsilon > 0$  by multiplying the Jacobian factor. Then, the original equation is transformed as follows:

$$\begin{aligned} u_{xx} + 1000u_x + 1 &= 0 & x \in [0, 1000], \\ u(0) &= u(1000) = 0, \end{aligned} \tag{4.7}$$

and we set the loss as

$$\mathcal{L}_{\text{scaled}} = 20\mathcal{L}_{\text{data}} + \mathcal{L}_{\text{res}}.$$

We shall use the model with 8 hidden layers, with 20 neurons per layer and the model is initialized with a fixed seed and is trained using 1000 interior collocation data. When the model is trained with a variable scaling, the highest accuracy achieved was 1.17e-2, while in the original case, there is almost no progress in training and the learning curve remains mostly unchanged. Therefore, we can conclude that the mitigation of stiff behavior through the variable scaling has a significant impact on training and can make a much more accurate solution prediction for the boundary-layer problem.

#### 4.4 The Navier–Stokes Equations

Another advantage of using the VS-PINN is that the neural network can learn the nonlinear structure more efficiently by alleviating the potentially complicated dynamics of solutions. As a last experiment, we will discuss the experimental results of the challenging Navier–Stokes equations. The numerical computation of solutions to fluid equations has a long and rich history, and it has seen significant advancements across various fields. Furthermore, in recent years, there has been a wide range of studies to predict fluid flow based on machine-learning methods, and this topic has become of independent interest. For example [\[21\]](#page-21-6) proposed a mixed-variable PINN to compute the solution of the incompressible Navier–Stokes equations, [\[4\]](#page-20-1) proposed the enhanced PINN to solve the three-dimensional Navier–Stokes equations and [\[9\]](#page-20-0) performed PINN computations by considering both the velocity-pressure formulation and the vorticity-velocity to simulate the flows from laminar to turbulent formulation.

As an extension of these prior research papers, in this paper, we shall conduct the experiments for the steady and transient laminar flows passing over a circular cylinder in the two-dimensional domain without any training data as investigated in [\[21\]](#page-21-6). More precisely, we shall consider the following incompressible

<span id="page-12-0"></span>![](_page_12_Diagram_0.jpeg)

Figure 8: An illustration of the computational domain where we compute the solution of the incompressible Navier–Stokes equations.

Newtonian fluid flow problem, described by the following Navier–Stokes equations:

<span id="page-12-1"></span>
$$\begin{aligned} u_x + v_y &= 0 & (x, y) &\in \Omega, \\ uu_x + vv_y &= -\frac{1}{\rho}p_x + \frac{\mu}{\rho}(u_{xx} + u_{yy}) & (x, y) &\in \Omega, \\ uv_x + vv_y &= -\frac{1}{\rho}p_y + \frac{\mu}{\rho}(v_{xx} + v_{yy}) & (x, y) &\in \Omega, \end{aligned} \tag{4.8}$$

where  $(u, v) \in \mathbb{R}^2$  is the velocity vector,  $p \in \mathbb{R}$  is the pressure and the viscosity and the density of the fluid are set to be  $\mu = 0.02$  and  $\rho = 1$  respectively. The computational domain  $\Omega$  is depicted in Figure 8 which will be expanded by a factor of  $N$  in the training for the VS-PINN.

A velocity profile is applied on the inlet while the condition of zero pressure is imposed on the outlet, as shown in Figure [8.](#page-12-0) No-slip boundary conditions are assumed on the wall and cylinder boundaries. Namely, we enforce the following conditions to the equations [\(4.8\)](#page-12-1):

<span id="page-12-2"></span>
$$\begin{aligned} u(x, y) &= v(x, y) = 0 & \text{on wall and cylinder boundaries,} \\ p(1.1, y) &= 0 & y \in [0, 0.41], \\ u(0, y) &= 4(0.41 - y) \frac{y}{0.412} & y \in [0, 0.41], \\ v(0, y) &= 0 & y \in [0, 0.41]. \end{aligned} \tag{4.9}$$

As before, the corresponding scaled boundary-value problem can be formulated as

$$\begin{aligned} Nu_x + Nv_y &= 0 & (x, y) &\in N\Omega, \\ uNu_x + vNu_y &= -\frac{1}{\rho}Np_x + \frac{\mu}{\rho}(N^2u_{xx} + N^2u_{yy}) & (x, y) &\in N\Omega, \\ uNv_x + vNv_y &= -\frac{1}{\rho}Np_y + \frac{\mu}{\rho}(N^2v_{xx} + N^2v_{yy}) & (x, y) &\in N\Omega, \\ u(x, y) &= v(x, y) = 0 & \text{on wall and cylinder boundaries,} & (4.10) \\ p(N \cdot 1.1, y) &= 0 & y &\in [0, N \times 0.41], \\ u(0, y) &= 4(0.41 - y/N)\frac{y/N}{0.41^2} & y &\in [0, N \times 0.41], \\ v(0, y) &= 0 & y &\in [0, N \times 0.41], \end{aligned}$$

and we define the associated scaled loss function by

$$\mathcal{L} = \frac{1}{N^2} \mathcal{L}_{\text{res}} + 2 \mathcal{L}_{\text{data}}.$$

<span id="page-13-0"></span>![](_page_13_Figure_0.jpeg)

Figure 9: The standard PINN vs. the VS-PINN trained by the Adam+L-BFGS optimizer.

![](_page_13_Figure_2.jpeg)

Figure 10: The standard PINN vs. the VS-PINN trained by the Adam optimizer only with a smaller number of collocation points.

We train the models both for the standard PINN and the VS-PINN with two different optimizing strategies to highlight the efficiency of the proposed training method. For the comparison, we first exploit the strategy used in [\[21\]](#page-21-6), that is, Adam optimizer with first 10000 epochs and followed by the extra 10000 epochs using the L-BFGS. For the Adam optimizer, we randomly sampled 1200 collocation points from the boundary and 6000 + 600 (near the cylinder) interior data points. For the L-BFGS optimizer, 1200 random samples were chosen from the boundary and 8000 + 1000 (near the cylinder) data points were used for the interior. The Adam optimizer randomly samples the points from the interior at each epoch, while L-BFGS samples are fixed throughout training. The test errors are 1.83e-2 for the velocity and 2.37e-2 for the pressure, and the training curves are presented in Figure [9.](#page-13-0)

Note that even though we utilized the smallest model (5 hidden layers with 40 neurons for each) among the ones used in [\[21\]](#page-21-6), the achieved accuracy is comparable to the accuracy obtained by using the larger model (7 hidden layers with 40 neurons each) in [\[21\]](#page-21-6), which trained on 50000 data points. Hence, we can confirm that the VS-PINN is effective in computing the approximate solutions for the Navier–Stokes equations.

On the other hand, the second strategy only utilizes the Adam optimizer with 1200 collocation points on the boundary and 6000 + 600 (near the cylinder) data points in the interior and proceeds 40000 iteration. The final test errors are 2.18e-2 for the velocity and 5.75e-2 for the pressure. It is noteworthy that even though we only use much smaller number of training samples compared with the previous option using the L-BFGS as done in [\[21\]](#page-21-6), we can still obtain the result with high accuracy, which was

<span id="page-14-1"></span>![](_page_14_Figure_0.jpeg)

Figure 11: Contour plots for the solution and the approximate solutions. *Left column*: Exact solutions for the problem (4.8)-(4.9). *Middle column*: Solution predictions using the standard PINN ( $N = 1$ ). *Right column*: Solution predictions using the VS-PINN ( $N = 10$ ).

not observed in other previous works.

The exact solutions and the predicted velocity and pressure computed by both the standard PINN and the VS-PINN are presented in Figure 11. From these contour plots, we can observe that the VS-PINN makes a much more accurate solution compared with the solution predicted by the original PINN. Moreover, since our method is universal, we can combine the proposed VS-PINN method with the previous ones to obtain better performance. For example, we can use various formulations proposed in the previous works [9, 4, 21] and apply the variable-scaling technique to these additional formulations.

# <span id="page-14-0"></span>5 Neural Tangent Kernel Analysis

In this section, we shall investigate the effect of the variable scaling on training from an NTK perspective. Let us first describe the relevant problem that we shall consider for the analysis. As we discussed in Section 2.3, the averaged convergence rate can be expressed in terms of the quantities  $\text{Tr}(\mathbf{K}_{uu}(0))$  and  $\text{Tr}(\mathbf{K}_{rr}(0))$ . In order to convey the idea clearly, we will focus on a simple computational setting and explicitly compute the values  $\text{Tr}(\mathbf{K}_{uu}(0))$  and  $\text{Tr}(\mathbf{K}_{rr}(0))$ . More precisely, we will consider the one-dimensional Poisson problem with a homogeneous Dirichlet boundary condition

$$\begin{aligned} -u_{xx} &= f(x) & x \in [0, 1], \\ u(0) &= u(1) = 0, \end{aligned} \tag{5.1}$$

whose scaled problem can be written as

<span id="page-14-2"></span>
$$\begin{aligned} -u_{xx} &= f(x/N)/N^2 & x \in [0, N], \\ u(0) &= u(N) = 0. \end{aligned} \tag{5.2}$$

We then define the corresponding scaled loss as

$$\mathcal{L}_{\text{scaled}} = \frac{1}{N_r} \sum_{i=1}^{N_r} |u_{xx}(x_r^i; \boldsymbol{\theta}) + f(x_r^i/N)/N^2|^2 + \frac{1}{N_b} \sum_{j=1}^{N_b} |u(x_b^j; \boldsymbol{\theta})|^2.$$

Regarding the model architecture, for the sake of simplicity, we consider a neural network  $u(x; \boldsymbol{\theta})$  with one hidden layer, activated by the function  $\sigma = \max\{0, x^3\}$ , which was considered in some previous literature

(see, e.g., [31]):

<span id="page-15-1"></span>
$$u(x; \boldsymbol{\theta}) = \frac{1}{\sqrt{d_1}} \sum_{k=1}^{d_1} W_2^k \sigma(W_1^k x + b_1^k) + b_2, \quad (5.3)$$

where  $d_1$  denotes the number of neurons in the hidden layer, and the parameters  $\{W_1^k\}_{k=1}^{d_1}$ ,  $\{W_2^k\}_{k=1}^{d_1}$ ,  $\{b_1^k\}_{k=1}^{d_1}$  and  $b_2$  are i.i.d. randomly chosen from the Gaussian distribution  $\mathcal{N}(0, 1)$ . Before proceeding further, we introduce the following lemma which will be used to compute the averaged eigenvalues (see, e.g., [7]).

<span id="page-15-0"></span>**Lemma 5.1.** *If  $X \sim \mathcal{N}(0, \delta^2)$ , then there holds*

$$\mathbb{E} [X^{2n}] = \frac{(2n)!}{2^n n!} \delta^{2n} \quad \text{and} \quad \mathbb{E} [X^{2n-1}] = 0 \quad \forall n \in \mathbb{N}.$$

#### 5.1 Averaged Convergence Rate

In this section, we will explicitly compute the quantities  $\text{Tr}(\mathbf{K}_{uu}(0))/N_b$  and  $\text{Tr}(\mathbf{K}_{rr}(0))/N_r$  for the scaled problem (5.2) on the given collocation points  $\{x_b^j\}_{j=1}^{N_b}$  and  $\{x_r^i\}_{i=1}^{N_r}$  with  $x_b^j \sim \text{i.i.d. } \mathcal{U}(\partial[0, N])$  and  $x_r^i \sim \text{i.i.d. } \mathcal{U}((0, N))$ . We first compute the convergence rate regarding the boundary collocation points. From the definition (2.9), we see that

$$\frac{\text{Tr}(\mathbf{K}_{uu}(0))}{N_b} = \frac{1}{N_b} \sum_{j=1}^{N_b} \left\langle \frac{du(x_b^j; \boldsymbol{\theta})}{d\boldsymbol{\theta}}, \frac{du(x_b^j; \boldsymbol{\theta})}{d\boldsymbol{\theta}} \right\rangle,$$

where each summand can be decomposed as

$$\left\langle \frac{du(x_b^j; \boldsymbol{\theta})}{d\boldsymbol{\theta}}, \frac{du(x_b^j; \boldsymbol{\theta})}{d\boldsymbol{\theta}} \right\rangle = \left\langle \frac{du(x_b^j; \boldsymbol{\theta})}{dW_1}, \frac{du(x_b^j; \boldsymbol{\theta})}{dW_1} \right\rangle + \left\langle \frac{du(x_b^j; \boldsymbol{\theta})}{dW_2}, \frac{du(x_b^j; \boldsymbol{\theta})}{dW_2} \right\rangle \\ + \left\langle \frac{du(x_b^j; \boldsymbol{\theta})}{db_1}, \frac{du(x_b^j; \boldsymbol{\theta})}{db_1} \right\rangle + \left\langle \frac{du(x_b^j; \boldsymbol{\theta})}{db_2}, \frac{du(x_b^j; \boldsymbol{\theta})}{db_2} \right\rangle.$$

Since the parameters  $W_1^k$ ,  $W_2^k$  and  $b_1^k$  are i.i.d. random samples from  $\mathcal{N}(0,1)$  for each  $k = 1, \dots, d_1$ , we may write them as random variables without the index  $k$ 

$$X_1 := W_1^k \sim \mathcal{N}(0, 1), \quad X_2 := W_2^k \sim \mathcal{N}(0, 1), \quad Z := b_1^k \sim \mathcal{N}(0, 1).$$

Furthermore, since the random variables  $X_1$  and  $Z$  are independent, it is easy to verify that

$$Y := X_1 x_b^j + Z \sim \mathcal{N}(0, |x_b^j|^2 + 1).$$

Then if the number of neurons in the hidden layer  $d_1$  goes to infinity, we have from the law of large numbers and Lemma 5.1 that

$$\begin{aligned} \left\langle \frac{du(x_b^j; \boldsymbol{\theta})}{dW_1}, \frac{du(x_b^j; \boldsymbol{\theta})}{dW_1} \right\rangle &= \frac{1}{d_1} \sum_{k=1}^{d_1} \left| W_2^k \sigma'(W_1^k x_b^j + b_1^k) x_b^j \right|^2 \xrightarrow{\mathcal{P}} |x_b^j|^2 \mathbb{E} [\sigma'(Y)^2] \\ \left\langle \frac{du(x_b^j; \boldsymbol{\theta})}{dW_2}, \frac{du(x_b^j; \boldsymbol{\theta})}{dW_2} \right\rangle &= \frac{1}{d_1} \sum_{k=1}^{d_1} \left| \sigma(W_1^k x_b^j + b_1^k) \right|^2 \xrightarrow{\mathcal{P}} \mathbb{E} [\sigma(Y)^2] , \\ \left\langle \frac{du(x_b^j; \boldsymbol{\theta})}{db_1}, \frac{du(x_b^j; \boldsymbol{\theta})}{db_1} \right\rangle &= \frac{1}{d_1} \sum_{k=1}^{d_1} \left| W_2^k \sigma'(W_1^k x_b^j + b_1^k) \right|^2 \xrightarrow{\mathcal{P}} \mathbb{E} [\sigma'(Y)^2] , \\ \left\langle \frac{du(x_b^j; \boldsymbol{\theta})}{db_2}, \frac{du(x_b^j; \boldsymbol{\theta})}{db_2} \right\rangle &= 1. \end{aligned}$$

By recalling the definition of the activation function  $\sigma = \max\{0, x^3\}$  and using Lemma 5.1, there holds

$$\mathbb{E} [Y^2] = \frac{9}{2\sqrt{2\pi(|x_b^j|^2 + 1)}} \int_{-\infty}^{\infty} y^4 \exp\left(-\frac{y^2}{2(|x_b^j|^2 + 1)}\right) dy = \frac{9}{2} \mathbb{E} [Y^4] = \frac{27}{2} (|x_b^j|^2 + 1)^2.$$

Next, by Lemma 5.1 again, the second term can be computed as

$$\mathbb{E} [\sigma(Y)^2] = \frac{1}{2\sqrt{2\pi(|x_b^j|^2 + 1)}} \int_{-\infty}^{\infty} y^6 \exp\left(-\frac{y^2}{2(|x_b^j|^2 + 1)}\right) dy = \frac{1}{2} \mathbb{E} [Y^6] = \frac{15}{2} (|x_b^j|^2 + 1)^3.$$

Altogether, we obtain as  $d_1 \rightarrow \infty$  that

$$\frac{1}{N_b} \sum_{j=1}^{N_b} \left\langle \frac{du(x_b^j; \boldsymbol{\theta})}{d\boldsymbol{\theta}}, \frac{du(x_b^j; \boldsymbol{\theta})}{d\boldsymbol{\theta}} \right\rangle \xrightarrow{\mathcal{P}} \frac{1}{N_b} \sum_{j=1}^{N_b} \left( 21|x_b^j|^6 + 63|x_b^j|^4 + 63|x_b^j|^2 + 21 \right). \quad (5.4)$$

Therefore, for sufficiently large  $N_b$ , by the law of large numbers and the fact  $x_b^j \sim \mathcal{U}(\partial[0, N])$ , we can conclude that

<span id="page-16-2"></span>
$$\frac{\text{Tr}(\mathbf{K}_{uu}(0))}{N_b} = \frac{1}{N_b} \sum_{j=1}^{N_b} \left\langle \frac{du(x_b^j; \boldsymbol{\theta})}{d\boldsymbol{\theta}}, \frac{du(x_b^j; \boldsymbol{\theta})}{d\boldsymbol{\theta}} \right\rangle \approx \mathcal{O}(N^6). \quad (5.5)$$

As a next step, we shall compute the value  $\text{Tr}(\mathbf{K}_{\text{rr}}(0))$  on the data set  $\{x_r^i\}_{i=1}^{N_r}$  with  $x_r^i \sim \text{i.i.d. } \mathcal{U}((0, N))$ . By recalling the definition (2.9) and (5.3), we see that

<span id="page-16-0"></span>
$$\frac{\text{Tr}(\mathbf{K}_{rr}(0))}{N_r} = \frac{1}{N_r} \sum_{i=1}^{N_r} \left\langle \frac{du_{xx}(x_r^i; \boldsymbol{\theta})}{d\boldsymbol{\theta}}, \frac{du_{xx}(x_r^i; \boldsymbol{\theta})}{d\boldsymbol{\theta}} \right\rangle \quad (5.6)$$

where we can verify that

<span id="page-16-1"></span>
$$u_{xx}(x_r^i; \boldsymbol{\theta}) = \frac{1}{\sqrt{d_1}} \sum_{k=1}^{d_1} W_2^k \sigma''(W_1^k x_r^i + b_1^k) |W_1^k|^2. \quad (5.7)$$

In (5.6), for each  $i = 1, \dots, N_r$ , the summand can be written as

$$\begin{aligned} \left\langle \frac{du_{xx}(x_r^i, \boldsymbol{\theta})}{d\boldsymbol{\theta}}, \frac{du_{xx}(x_r^i, \boldsymbol{\theta})}{d\boldsymbol{\theta}} \right\rangle &= \left\langle \frac{du_{xx}(x_r^i, \boldsymbol{\theta})}{dW_1}, \frac{du_{xx}(x_r^i, \boldsymbol{\theta})}{dW_1} \right\rangle + \left\langle \frac{du_{xx}(x_r^i, \boldsymbol{\theta})}{dW_2}, \frac{du_{xx}(x_r^i, \boldsymbol{\theta})}{dW_2} \right\rangle \\ &\quad + \left\langle \frac{du_{xx}(x_r^i, \boldsymbol{\theta})}{db_1}, \frac{du_{xx}(x_r^i, \boldsymbol{\theta})}{db_1} \right\rangle + \left\langle \frac{du_{xx}(x_r^i, \boldsymbol{\theta})}{db_2}, \frac{du_{xx}(x_r^i, \boldsymbol{\theta})}{db_2} \right\rangle \end{aligned}$$

For this case, we should be more careful since  $X_1$  and  $X_1 x_r^i + Z$  appear simultaneously in (5.7) and they

may not be independent. As  $d_1 \rightarrow \infty$ , by Lemma 5.1 and the law of large numbers, we obtain

$$\begin{aligned} \left\langle \frac{du_{xx}(x_r^i; \boldsymbol{\theta})}{dW_1}, \frac{du_{xx}(x_r^i; \boldsymbol{\theta})}{dW_1} \right\rangle &= \frac{1}{d_1} \sum_{k=1}^{d_1} \left| |W_1^k|^2 W_2^k \sigma^{(3)}(W_1^k x_r^i + b_1^k) x_r^i + 2W_1^k W_2^k \sigma''(W_1^k x_r^i + b_1^k) \right|^2 \\ &\xrightarrow{\mathcal{P}} |x_r^i|^2 \mathbb{E} \left[ X_1^4 \sigma^{(3)}(X_1 x_r^i + Z)^2 \right] + 4x_r^i \mathbb{E} \left[ X_1^3 \sigma^{(3)}(X_1 x_r^i + Z) \sigma''(X_1 x_r^i + Z) \right] \\ &\quad + 4\mathbb{E} \left[ X_1^2 \sigma''(X_1 x_r^i + Z)^2 \right], \\ \left\langle \frac{du_{xx}(x_r^i; \boldsymbol{\theta})}{dW_2}, \frac{du_{xx}(x_r^i; \boldsymbol{\theta})}{dW_2} \right\rangle &= \frac{1}{d_1} \sum_{k=1}^{d_1} \left| \sigma''(W_1^k x_r^i + b_1^k) |W_1^k|^2 \right|^2 \xrightarrow{\mathcal{P}} \mathbb{E} \left[ X_1^4 \sigma''(X_1 x_r^i + Z)^2 \right], \\ \left\langle \frac{du_{xx}(x_r^i; \boldsymbol{\theta})}{db_1}, \frac{du_{xx}(x_r^i; \boldsymbol{\theta})}{db_1} \right\rangle &= \frac{1}{d_1} \sum_{k=1}^{d_1} \left| W_2^k \sigma^{(3)}(W_1^k x_r^i + b_1^k) |W_1^k|^2 \right|^2 \xrightarrow{\mathcal{P}} \mathbb{E} \left[ X_1^4 \sigma^{(3)}(X_1 x_r^i + Z)^2 \right], \\ \left\langle \frac{du_{xx}(x_r^i; \boldsymbol{\theta})}{db_2}, \frac{du_{xx}(x_r^i; \boldsymbol{\theta})}{db_2} \right\rangle &= 0. \end{aligned}$$

Regarding the derivative of  $\sigma$  in the sense of distribution to define  $\sigma^{(3)}$ , we see by Lemma 5.1 and the fact  $|\sigma^{(3)}(X_1 x_r^i + Z)| \leq 6$  that

$$\mathbb{E} \left[ X_1^4 \sigma^{(3)}(X_1 x_r^i + Z)^2 \right] \leq \frac{36}{2\pi} \int_{-\infty}^{\infty} \int_{-\infty}^{\infty} x^4 \exp \left( -\frac{x^2 + z^2}{2} \right) dx dz = 36\mathbb{E} [X_1^4] = 108.$$

Next, by Lemma 5.1 and Fubini's theorem,

$$\begin{aligned} \mathbb{E} \left[ X_1^3 \sigma^{(3)}(X_1 x_r^i + Z) \sigma''(X_1 x_r^i + Z) \right] &\leq \frac{6}{2\pi} \int_{-\infty}^{\infty} \int_{-\infty}^{\infty} x^3 \sigma''(x x_r^i + z) \exp \left( -\frac{x^2 + z^2}{2} \right) dz dx \\ &\leq \frac{36}{2\pi} \int_{-\infty}^{\infty} \int_{-x_r^i x}^{\infty} (x_r^i x^4 + x^3 z) \exp \left( -\frac{x^2 + z^2}{2} \right) dz dx \\ &\leq \frac{36}{2\pi} \int_{-\infty}^{\infty} \int_{-\infty}^{\infty} x_r^i x^4 \exp \left( -\frac{x^2 + z^2}{2} \right) dz dx \\ &\quad + \frac{36}{2\pi} \int_{-\infty}^{\infty} x^3 \exp \left( -\frac{x^2}{2} \right) \int_{-x_r^i x}^{\infty} z \exp \left( -\frac{z^2}{2} \right) dz dx \\ &= 36x_r^i \mathbb{E} [X_1^4] + \frac{36}{2\pi} \int_{-\infty}^{\infty} x^3 \exp \left( -\frac{(|x_r^i|^2 + 1)x^2}{2} \right) = 108x_r^i. \end{aligned}$$

Moreover, by Lemma 5.1 again and the fact  $|\sigma''(X_1x_r^i + Z)|^2 \leq 36|X_1x_r^i + Z|^2$ , we have

$$\begin{aligned}\mathbb{E} [X_1^2 \sigma''(X_1 x_r^i + Z)^2] &\leq \frac{36}{2\pi} \int_{-\infty}^{\infty} \int_{-\infty}^{\infty} x^2 (x^2 |x_r^i|^2 + 2xzx_r^i + z^2) \exp\left(-\frac{x^2 + z^2}{2}\right) dz dz \\ &= 36 |x_r^i|^2 \mathbb{E} [X_1^4] + 36 \mathbb{E} [X_1^2] \mathbb{E} [Z^2] = 36 (3 |x_r^i|^2 + 1),\end{aligned}$$

and similarly we obtain

$$\mathbb{E} \left[ X_1^4 \sigma''(X_1 x_r^i + Z)^2 \right] \leq 36|x_r^i|^2 \mathbb{E} \left[ X_1^6 \right] + 36 \mathbb{E} \left[ X_1^4 \right] \mathbb{E} \left[ Z^2 \right] = 36 (15|x_r^i|^2 + 3) .$$

From above, by collecting all the terms, we have as  $d_1 \rightarrow \infty$  that

$$\frac{1}{N_r} \sum_{i=1}^{N_r} \left\langle \frac{du_{xx}(x_r^i; \boldsymbol{\theta})}{d\boldsymbol{\theta}}, \frac{du_{xx}(x_r^i; \boldsymbol{\theta})}{d\boldsymbol{\theta}} \right\rangle \lesssim \frac{1}{N_r} \sum_{i=1}^{N_r} (|x_r^i|^2 + 1).$$

<span id="page-18-1"></span>![](_page_18_Figure_0.jpeg)

Figure 12: Log-log plots of  $\frac{\text{Tr}(\mathbf{K}_{uu})}{N_b}$  and  $\frac{\text{Tr}(\mathbf{K}_{rr})}{N_r}$  against the input samples  $x_b^j$  and  $x_r^i$ . We can confirm that the experimental results align well with the theoretical results.

<span id="page-18-2"></span>![](_page_18_Figure_2.jpeg)

Figure 13: The averaged convergence rates  $\frac{\text{Tr}(\mathbf{K}_{uu})}{N_b}$  and  $\frac{\text{Tr}(\mathbf{K}_{rr})}{N_r}$  during training.

Finally, for sufficiently large  $N_r$ , from the law of large numbers and the fact  $x_r^i \sim \mathcal{U}((0, N))$ , we may conclude that

<span id="page-18-0"></span>
$$\frac{\text{Tr}(\mathbf{K}_{rr}(0))}{N_r} = \frac{1}{N_r} \sum_{j=1}^{N_r} \left\langle \frac{du_{xx}(x_r^i; \boldsymbol{\theta})}{d\boldsymbol{\theta}}, \frac{du_{xx}(x_r^i; \boldsymbol{\theta})}{d\boldsymbol{\theta}} \right\rangle \lesssim \mathcal{O}(N^2). \quad (5.8)$$

Therefore, from (5.5) and (5.8), we have shown that the averaged convergence rate (2.10) becomes larger when we apply the variable scaling. Figure 12 displays the averaged convergence rates  $\frac{\text{Tr}(\mathbf{K}_{uu})}{N_b}$  and  $\frac{\text{Tr}(\mathbf{K}_{rr})}{N_r}$  as functions of the input samples  $x_b^j$  and  $x_r^i$  respectively. From the figures, we can confirm that the experimental results go along with the theoretical findings. Furthermore, from Figure 13, we can observe that the convergence rates of the VS-PINN are maintained higher as  $N$  increases during the training process, which supports the faster convergence of the VS-PINN observed in the experiments. Note, however, that this result only deals with the theoretical convergence rates and holds for the ideal case. In practice, large scaling factor  $N$  does not always guarantee faster convergence, and the choice of suitable  $N$  is important. We will discuss this issue in the following section.

### 5.2 Proper choice of the scaling factor N

In the previous sections, we have seen that applying the variable scaling to PINNs significantly improves the performance, especially for PDE problems with stiff behavior and high frequency. Furthermore, throughout the NTK analysis, we have provided some theoretical evidence of why the VS-PINN

<span id="page-19-0"></span>![](_page_19_Figure_0.jpeg)

Figure 14: Learning curves of the VS-PINN with various scaling factors.

can achieve better performance as the scaling factor  $N$  increases. However, simply increasing  $N$  without careful consideration may deteriorate the performance of the VS-PINN in practice. We shall briefly discuss this issue in this section through a simple experiment.

Let us consider the one-dimensional Poisson problem

$$\begin{aligned} -u_{xx} &= \pi^2 \sin(\pi x) & x \in [0, 1], \\ u(0) &= u(1) = 0, \end{aligned}$$

and compute the approximate solution using the VS-PINN with various scaling factors. We shall use a two-layer neural network with 40000 neurons in the hidden layer, where the weight and bias parameters are initialized according to the normal distribution  $\mathcal{N}(0, 0.1^2)$ . The training proceeds with two boundary data points and 50 uniformly-distributed interior data points.

As we can see from Figure 14, when  $N = 2$ , the performance of the VS-PINN is better than the standard PINN. However, if we set  $N = 4$ , we can observe that the training becomes unstable and accuracy decreases after a certain point. Furthermore, if we choose a much larger scaling factor  $N = 1000$ , the performance deteriorates even further and the VS-PINN is no longer promising compared to the original PINN. In fact, when the scaling factor is excessively large, the training dynamic becomes very sensitive and we need to carefully adjust the parameters related to the training. For example, since the domain is getting extended as  $N$  increases, we need a larger number of collocation points to guarantee satisfactory performance. This observation aligns with the situations encountered when applying the law of large numbers in the theoretical analysis in the previous section. In other words, if the scaling factor is chosen appropriately, we can effectively train the model only with a reasonable number of sample points leveraging the advantages of the VS-PINN, while this is no longer the case for the extreme choice of  $N$ . Moreover, if  $N$  is too large, the corresponding scaled loss function might become excessively large. In this case, the change of parameters in a single step of gradient descent becomes larger, which hinders us from finding the global minima and makes the training unstable. Therefore, as  $N$  increases, we need to put in a lot of effort to find the proper settings for training and need to carefully adjust the factors related to training such as the weight parameters in the loss, variance of the initialization distribution and the learning rate. In conclusion, to effectively utilize VS-PINN without excessive effort to find a proper circumstance for training, it is important to choose a reasonable scaling factor  $N$ , which can indeed significantly improve the perfor

# <span id="page-20-7"></span>6 Conclusion

In this paper, we proposed a novel training method for PINNs based on the variable-scaling technique. This method is simple and it can be applied to a wide range of PDE problems with stiff behavior or high frequency. We applied this new strategy to various problems including the wave equation, the Allen-Cahn equation, the singular perturbation problem and the Navier-Stokes equations. Throughout these numerical experiments, we confirmed that the VS-PINN provides a significant performance improvement both in accuracy and training efficiency for stiff problems and even for nonlinear problem. Moreover, we performed the NTK analysis to provide theoretical evidence of why the VS-PINN works well. More precisely, we explicitly computed the eigenvalues of the NTK of VS-PINNs which concerns the rate of convergence for training, and showed that the eigenvalues corresponding to the VS-PINN are indeed larger when the variable is scaled.

An interesting future research direction is to theoretically analyze the convergence properties of the proposed method from the viewpoint of approximation and generalization. Furthermore, the systematic guidelines for choosing the scaling factor  $N$  and the parameters related to training should also be investigated. Since increasing  $N$  causes instability in training, establishing a general strategy that can address this issue while further enhancing the overall performance of the VS-PINN is an important research question. Since the choice of the parameters depends on the structure of the equation under consideration, we will provide a more detailed answer to this question with a general principle and theoretical intuition by examining a wider variety of PDE problems using the VS-PINN, which will be addressed in the forthcoming paper.
