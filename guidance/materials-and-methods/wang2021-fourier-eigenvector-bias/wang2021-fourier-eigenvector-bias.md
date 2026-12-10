![](_page_0_Picture_0.jpeg)

![](_page_0_Picture_1.jpeg)

# On the eigenvector bias of Fourier feature networks: From regression to solving multi-scale PDEs with physics-informed neural networks

Sifan Wang<sup>a</sup>, Hanwen Wang<sup>a</sup>, Paris Perdikaris<sup>b,\*</sup>

<span id="page-0-0"></span><sup>a</sup> *Graduate Group in Applied Mathematics and Computational Science, University of Pennsylvania, Philadelphia, PA 19104, United States of America*

<span id="page-0-1"></span><sup>b</sup> *Department of Mechanical Engineering and Applied Mechanics, University of Pennsylvania, Philadelphia, PA 19104, United States of America*

Received 18 December 2020; received in revised form 31 March 2021; accepted 14 May 2021

Available online 2 June 2021

#### Abstract

Physics-informed neural networks (PINNs) are demonstrating remarkable promise in integrating physical models with gappy and noisy observational data, but they still struggle in cases where the target functions to be approximated exhibit high-frequency or multi-scale features. In this work we investigate this limitation through the lens of Neural Tangent Kernel (NTK) theory and elucidate how PINNs are biased towards learning functions along the dominant eigen-directions of their limiting NTK. Using this observation, we construct novel architectures that employ spatio-temporal and multi-scale random Fourier features, and justify how such coordinate embedding layers can lead to robust and accurate PINN models. Numerical examples are presented for several challenging cases where conventional PINN models fail, including wave propagation and reaction–diffusion dynamics, illustrating how the proposed methods can be used to effectively tackle both forward and inverse problems involving partial differential equations with multi-scale behavior. All code an data accompanying this manuscript will be made publicly available at <https://github.com/PredictiveIntelligenceLab/MultiscalePINNs>.

⃝c 2021 Elsevier B.V. All rights reserved.

*Keywords:* Spectral bias; Deep learning; Neural Tangent Kernel; Partial differential equations; Scientific machine learning

# 1. Introduction

Leveraging advances in automatic differentiation [\[1](#page-25-0)], deep learning tools are introducing a new trend in tackling forward and inverse problems in computational mechanics. Under this emerging paradigm, unknown quantities of interest are typically parametrized by deep neural networks, and a multi-task learning problem is posed with the dual goal of fitting observational data and approximately satisfying a given physical law, mathematically expressed via systems of partial differential equations (PDEs). Since the early studies of Psichogios et al. [[2\]](#page-25-1) and Lagaris et al. [\[3](#page-25-2)], and their modern re-incarnation via the framework of physics-informed neural networks (PINNs) [\[4](#page-25-3)], the use of neural networks to represent PDE solutions has undergone rapid growth, both in terms of theory [\[5–](#page-25-4)[8\]](#page-25-5) and diverse applications in computational science and engineering [[9](#page-25-6)[–11](#page-25-7)]. PINNs in particular, have demonstrated remarkable power in applications including fluid dynamics [\[12](#page-25-8)[–14](#page-26-0)], biomedical engineering [\[15](#page-26-1)[–17](#page-26-2)], meta-material design [[18,](#page-26-3)[19\]](#page-26-4), free boundary problems [\[20](#page-26-5)], Bayesian networks and uncertainty quantification [\[21](#page-26-6),[22](#page-26-7)], high

\* Corresponding author.

<span id="page-0-2"></span>*E-mail addresses:* [sifanw@sas.upenn.edu](mailto:sifanw@sas.upenn.edu) (S. Wang), [wangh19@sas.upenn.edu](mailto:wangh19@sas.upenn.edu) (H. Wang), [pgp@seas.upenn.edu](mailto:pgp@seas.upenn.edu) (P. Perdikaris).

dimensional PDEs [[23–](#page-26-8)[25](#page-26-9)], stochastic differential equations [[26\]](#page-26-10), and beyond [[27](#page-26-11)[,28](#page-26-12)]. However, despite this early empirical success, we are still lacking a concrete mathematical understanding of the mechanisms that render such constrained neural network models effective, and, more importantly, the reasons these models can oftentimes fail. In fact, more often than not, PINNs are notoriously hard to train, especially for forward problems exhibiting high-frequency or multi-scale behavior.

Recent work by Wang et al. [\[6](#page-25-9),[29\]](#page-26-13) has identified two fundamental weaknesses in conventional PINN formulations. The first is related to a remarkable discrepancy of convergence rate between the different terms that define a PINN loss function. As demonstrated by Wang et al. [\[29](#page-26-13)], the gradient flow of PINN models becomes increasingly stiff for PDE solutions exhibiting high-frequency or multi-scale behavior, often leading to unbalanced gradients during back-propagation. A subsequent analysis using the recently developed neural tangent kernel (NTK) theory [\[6](#page-25-9)], has revealed how different terms in a PINNs loss may dominate one another, leading to models that cannot simultaneously fit the observed data and minimize the PDE residual. These findings have motivated the development of novel optimization schemes and adaptive learning rate annealing strategies that are demonstrated to be very effective in minimizing multi-task loss functions, such as the ones routinely encountered in PINNs [[6,](#page-25-9)[29](#page-26-13),[30\]](#page-26-14).

The second fundamental weakness of PINNs is related to spectral bias [[31–](#page-26-15)[33\]](#page-26-16); a commonly observed pathology of deep fully-connected networks that prevents them from learning high-frequency functions. As analyzed in [[6\]](#page-25-9) using NTK theory [\[34](#page-26-17)[–37\]](#page-26-18), spectral bias indeed exists in PINN models and is the leading reason that prevents them from accurately approximating high-frequency or multi-scale functions. To this end, recent work in [\[38](#page-26-19)[–40](#page-26-20)], attempts to empirically address this pathology by introducing appropriate input scaling factors to convert the problem of approximating high frequency components of the target function to one of approximating lower frequencies. In another line of work, Tancik et al. [\[41](#page-26-21)] introduced Fourier feature networks which use a simple Fourier feature mapping to enhance the ability of fully-connected networks to learn high-frequency functions. Although the effectiveness of introducing appropriate feature embeddings has been illustrated in some application of PINNs [[17,](#page-26-2)[42\]](#page-26-22), in general, they still lack a concrete mathematical justification in relation to how they potentially address spectral bias.

Building on the these recent findings, this work attempts to analyze and address the aforementioned shortcomings of PINNs, with a particular focus on designing effective models for multi-scale PDEs. To this end, we rigorously study fully-connected neural networks and PINNs through the lens of their limiting NTK, and produce novel insights into how these models fall short in presence of target functions with high-frequencies of multi-scale features. Using this analysis, we propose a family of novel architectures that can effectively mitigate spectral bias and enable the solution of problems for which current PINN approaches fail. Specifically, our main contributions can be summarized into the following points:

- We argue that spectral bias in deep neural networks in fact corresponds to "NTK eigenvector bias", and show that Fourier feature mappings can modulate the frequency of the NTK eigenvectors.
- By analyzing how the NTK eigenspace determines the type of functions a neural net can learn, we engineer new effective architectures for multi-scale problems.
- We propose a series of benchmarks for which conventional PINN models fail, and use them to demonstrate the effectiveness of the proposed methods.

The remaining of this paper is organized as follows. In Section [2,](#page-1-0) we present a brief overview of PINNs and emphasize their weakness in solving multi-scale problems. Next, we introduce the neural tangent kernel (NTK) as a theoretical tool to detect and analyze spectral bias in Section [3.1.](#page-3-0) Furthermore, we study the NTK eigensystem of Fourier feature networks and propose two novel network architectures that are efficient in handling multi-scale problems, see Sections [3.2](#page-4-0), [3.3](#page-8-0). We present a detailed evaluation of our proposed neural network architectures across a range of representative benchmark examples, see Section [4](#page-12-0). Finally, in Section [5,](#page-20-0) we summarize our findings and provide a discussion on lingering limitations and promising future directions.

# 2. Physics-informed neural networks

<span id="page-1-0"></span>In this section, we present a brief overview of physics-informed neural networks (PINNs) [\[4](#page-25-3)]. In general, we consider partial differential equations of the following form

<span id="page-1-1"></span>
$$\mathcal{N}[u](x) = f(x), \quad x \in \Omega, \quad (2.1)$$

<span id="page-1-2"></span>
$$\mathcal{B}[u](\mathbf{x}) = \mathbf{g}(\mathbf{x}), \quad \mathbf{x} \in \partial\Omega, \quad (2.2)$$

where  $\mathcal{N}[\cdot]$  is a differential operator and  $\mathcal{B}[\cdot]$  corresponds to Dirichlet, Neumann, Robin, or periodic boundary conditions. In addition,  $\mathbf{u} : \overline{\Omega} \rightarrow \mathbb{R}$  describes the unknown latent quantity of interest that is governed by the PDE system of Eq. (2.1). For time-dependent problems, we consider time  $t$  as a special component of  $\mathbf{x}$ , and  $\Omega$  then also contains the temporal domain. In that case, initial conditions can be simply treated as a special type of boundary condition on the spatio-temporal domain.

Following the original work of Raissi et al. [\[4](#page-25-3)], we proceed by approximating *u*(*x*) by a deep neural network *u*<sup>θ</sup> (*x*), where θ denotes all tunable parameters of the network (e.g., weights and biases). Then, a physics-informed model can be trained by minimizing the following composite loss function

$$\mathcal{L}(\boldsymbol{\theta}) = \lambda_r \mathcal{L}_r(\boldsymbol{\theta}) + \lambda_b \mathcal{L}_{u_b}(\boldsymbol{\theta}), \quad (2.3)$$

where

$$\mathcal{L}_r(\boldsymbol{\theta}) = \frac{1}{N_r} \sum_{i=1}^{N_r} |\mathcal{N}[\mathbf{u}_{\boldsymbol{\theta}}](\mathbf{x}_r^i) - \mathbf{f}(\mathbf{x}_r^i)|^2, \quad (2.4)$$

$$\mathcal{L}_b(\boldsymbol{\theta}) = \frac{1}{N_b} \sum_{i=1}^{N_b} |\mathcal{B}[\boldsymbol{u}_{\boldsymbol{\theta}}](\mathbf{x}_b^i) - \mathbf{g}(\mathbf{x}_b^i)|^2, \quad (2.5)$$

and *N<sup>r</sup>* and *N<sup>b</sup>* denote the batch-sizes of training data {*x i b* , *g*(*x i b* )} *Nb i*=1 and {*x i r* , *f* (*x i r* )} *Nr i*=1 , respectively, which are randomly sampled in the computational domain at each iteration of a gradient descent algorithm. Notice that all required gradients with respect to input variables *x* or parameters θ can be efficiently computed via automatic differentiation [\[1](#page-25-0)]. Moreover, the parameters {λ*r*, λ*b*} correspond to weight coefficients in the loss function that can effectively assign a different learning rate to each individual loss term. These weights may be user-specified or tuned automatically during network training [[6](#page-25-9)[,29](#page-26-13)].

Despite a series of early promising results [\[12](#page-25-8),[16,](#page-26-23)[20](#page-26-5)], the original formulation of Raissi et al. [[4\]](#page-25-3) often struggles to handle multi-scale problems. As an example, let us consider a simple 1D Poisson's equation

<span id="page-2-0"></span>
$$\Delta u(x) = f(x), \quad x \in (0, 1) \quad (2.6)$$

subject to the boundary condition

$$u(0) = u(1) = 0$$

Here the fabricated solution we consider is

$$u(x) = \sin(2\pi x) + 0.1 \sin(50\pi x)$$

and *f* (*x*) can be derived using Eq. [\(2.6\)](#page-2-0). Though this example is simple and pedagogical, it is worth noting that the solution exhibits low frequency in the macro-scale and high frequency in the micro-scale, which resembles many practical scenarios.

We represent the unknown solution *u*(*x*) by a 5-layer fully-connected neural network *u*θ(*x*) with 200 units per hidden layer. The parameters of the network can be learned by minimizing the following loss function

$$\mathcal{L}(\theta) = \mathcal{L}_b(\theta) + \mathcal{L}_r(\theta) \quad (2.7)$$

<span id="page-2-1"></span>
$$= \frac{1}{N_b} \sum_{i=1}^{N_b} |u_{\theta}(x_b^i) - u(x_b^i)|^2 + \frac{1}{N_r} \sum_{i=1}^{N_r} |\Delta u_{\theta}(x_r^i) - f(x_r^i)|^2 \quad (2.8)$$

where the batch sizes are set to *N<sup>b</sup>* = *N<sup>r</sup>* = 128 and all training points {*x i b* , *u*(*x i b* )} *Nb i*=1 , {*x i r* , *f* (*x i r* )} *Nr i*=1 are uniformly sampled for the boundary and residual collocation points at each iteration of gradient descent.

[Fig.](#page-3-1) [1](#page-3-1) summarized the results obtained by training the network for 10<sup>7</sup> iterations of gradient descent using the Adam optimizer [\[43](#page-26-24)] with default settings. We observe that the network is incapable of learning the correct solution, even after a million training iterations. In fact, it is not difficult for a conventional fully-connected neural network to approximate that function *u*, given sufficient data inside the computational domain. However, as shown in [Fig.](#page-3-1) [1,](#page-3-1) solving high-frequency or multi-scale problems presents great challenges to PINNs. Although there has been recent efforts to elucidate the reasons PINN models may fail to train [[6,](#page-25-9)[29](#page-26-13)], a complete understanding of how to quantify and resolve such pathologies is still lacking. In the following sections, we will obtain insights by studying Fourier feature networks through the lens of their neural tangent kernel (NTK), and present a novel methodology to tackle multi-scale problems with PINNs.

![](_page_3_Figure_2.jpeg)

<span id="page-3-1"></span>

**Fig. 1.** *1D Poisson equation:* Results obtained by training a conventional physics-informed neural network (5-layer, 200 hidden units, tanh activations) via  $10^7$  iterations of gradient descent. *Left:* Comparison of the predicted and exact solutions. *Middle:* Point-wise error between the predicted and the exact solution. *Right:* Evolution of the residual loss  $\mathcal{L}_r$ , the boundary loss  $\mathcal{L}_b$ , as well as the relative  $L^2$  error during training.

#### 3. Methodology

#### *3.1. Analyzing spectral bias through the lens of the neural tangent kernel*

<span id="page-3-0"></span>Before presenting our proposed methods in the context of PINNs, let us first start with a much simpler setting involving regression of functions using deep neural networks. To lay the foundations for our theoretical analysis, we first review the recently developed Neural Tangent Kernel (NTK) theory of Jacot et al. [34–36], and its connection to investigating spectral bias [31–33] in the training behavior of deep fully-connected networks. Let  $f(\mathbf{x}, \boldsymbol{\theta})$  be a scalar-valued fully-connected neural network (see [Appendix A](#)) with weights  $\boldsymbol{\theta}$  initialized by a Gaussian distribution  $\mathcal{N}(0, 1)$ . Given a data-set  $\{\mathbf{X}_{\text{train}}, \mathbf{Y}_{\text{train}}\}$ , where  $\mathbf{X}_{\text{train}} = (\mathbf{x}_i)_{i=1}^N$  are inputs and  $\mathbf{Y}_{\text{train}} = (y_i)_{i=1}^N$  are the corresponding outputs, we consider a network trained by minimizing the mean square loss  $\mathcal{L}(\boldsymbol{\theta}) = \frac{1}{N} \sum_{i=1}^N |f(\mathbf{x}_i, \boldsymbol{\theta}) - y_i|^2$  using a very small learning rate  $\eta$ . Then, following the derivation of Jacot et al. [34,35], we can define the neural tangent kernel operator  $\mathbf{K}$ , whose entries are given by

<span id="page-3-2"></span>
$$\mathbf{K}_{ij} = \mathbf{K}(\mathbf{x}_i, \mathbf{x}_j) = \left\langle \frac{\partial f(\mathbf{x}_i, \boldsymbol{\theta})}{\partial \boldsymbol{\theta}}, \frac{\partial f(\mathbf{x}_j, \boldsymbol{\theta})}{\partial \boldsymbol{\theta}} \right\rangle, \quad (3.1)$$

Strikingly, the NTK theory shows that, under gradient descent dynamics with an infinitesimally small learning rate (gradient flow), the kernel  $K$  converges to a deterministic kernel  $K^*$  and does not change during training as the width of the network grows to infinity.

Furthermore, under the asymptotic conditions stated in Lee et al. [36], we can derive that

$$\frac{df(X_{\text{train}}, \theta(t))}{dt} \approx -\mathbf{K} \cdot (f(X_{\text{train}}, \theta(t)) - Y_{\text{train}}), \quad (3.2)$$

where  $\boldsymbol{\theta}(t)$  denotes the parameters of the network at iteration  $t$  and  $f(\mathbf{X}_{\text{train}}, \boldsymbol{\theta}(t)) = f(\mathbf{x}_i, \boldsymbol{\theta}(t))_{i=1}^N$ . Then, it directly follows that

$$f(X_{\text{train}}, \theta(t)) \approx (I - e^{-Kt}) \cdot Y_{\text{train}}. \quad (3.3)$$

Since the kernel  $K$  is positive semi-definite, we can take its spectral decomposition  $K = Q^T \Lambda Q$ , where  $Q$  is an orthogonal matrix whose  $i$ th column is the eigenvector  $q_i$  of  $K$  and  $\Lambda$  is a diagonal matrix whose diagonal entries  $\lambda_i$  are the corresponding eigenvalues. Since  $e^{-Kt} = Q^T e^{-\Lambda t} Q$ , we have

$$\mathcal{Q}^T(f(X_{\text{train}}, \theta(t)) - Y_{\text{train}}) = -e^{At} \mathcal{Q}^T Y_{\text{train}}, \quad (3.4)$$

which implies

$$\begin{bmatrix} \mathbf{q}_1^T \\ \mathbf{q}_2^T \\ \vdots \\ \mathbf{q}_N^T \end{bmatrix} (f(\mathbf{X}_{\text{train}}, \boldsymbol{\theta}(t)) - \mathbf{Y}_{\text{train}}) = \begin{bmatrix} e^{-\lambda_1 t} & & & \\ & e^{-\lambda_2 t} & & \\ & & \ddots & \\ & & & e^{-\lambda_N t} \end{bmatrix} \begin{bmatrix} \mathbf{q}_1^T \\ \mathbf{q}_2^T \\ \vdots \\ \mathbf{q}_N^T \end{bmatrix} \mathbf{Y}_{\text{train}}. \quad (3.5)$$

The above equation shows that the convergence rate of *q T i* ( *f* (*X*train, θ(*t*))−*Y*train) is determined by the *i*th eigenvalue λ*i* . Moreover, we can decompose the training error into the eigenspace of the NTK as

$$f(\mathbf{X}_{\text{train}}, \boldsymbol{\theta}(t)) - \mathbf{Y}_{\text{train}} = \sum_{i=1}^N (f(\mathbf{X}_{\text{train}}, \boldsymbol{\theta}(t)) - \mathbf{Y}_{\text{train}}, \mathbf{q}_i) \mathbf{q}_i \quad (3.6)$$

$$= \sum_{i=1}^N \mathbf{q}_i^T (f(X_{\text{train}}, \boldsymbol{\theta}(t)) - Y_{\text{train}}) \mathbf{q}_i \quad (3.7)$$

$$= \sum_{i=1}^N (e^{-\lambda_i t} \mathbf{q}_i^T \mathbf{Y}_{\text{train}}) \mathbf{q}_i. \quad (3.8)$$

Clearly, the network is biased to first learn the target function along the eigendirections of neural tangent kernel with larger eigenvalues, and then the remaining components corresponding to smaller eigenvalues. A more detailed analysis on the convergence rate of different components is illustrated by Cao et al. [[32\]](#page-26-27). For conventional fullyconnected neural networks, the eigenvalues of the NTK shrink monotonically as the frequency of the corresponding eigenfunctions increases, yielding a significantly lower convergence rate for high frequency components of the target function [[31](#page-26-15)[,33](#page-26-16)]. This indeed reveals the so-called "spectral bias" [\[31](#page-26-15)] pathology of deep neural networks.

Since the learnability of a target function by a neural network can be characterized by the eigenspace of its neural tangent kernel, it is very natural to ask: can we engineer the eigenspace of the NTK to accelerate convergence? If this is possible, can we leverage it to help the network effectively learn different frequencies in the target function? In the next section, we will answer these questions by re-visiting the recently proposed random Fourier features embedding proposed by Tancik et al. [[41\]](#page-26-21).

#### *3.2. Fourier feature embeddings*

<span id="page-4-0"></span>Following the original formulation of Tancik et al. [[41\]](#page-26-21), a random Fourier mapping γ is defined as

$$\gamma(\mathbf{v}) = \begin{bmatrix} \cos(\mathbf{B}\mathbf{v}) \\ \sin(\mathbf{B}\mathbf{v}) \end{bmatrix}, \quad (3.9)$$

where each entry in  $\mathbf{B} \in \mathbb{R}^{m \times d}$  is sampled from a Gaussian distribution  $\mathcal{N}(0, \sigma^2)$  and  $\sigma > 0$  is a user-specified hyper-parameter. Then, a Fourier features network [41] can be simply constructed using a random Fourier features mapping  $\gamma$  as a coordinate embedding of the inputs, followed by a conventional fully-connected neural network [41]. The proposed Fourier features embedding can be thought of as a layer with no trainable parameters that can be included in any physics-informed neural network (PINN) architecture. It is worth emphasizing that this methodology can still accommodate arbitrary domain geometries (very much like conventional PINNs), and does not adversely affect the ability of neural networks to approximate functions in high-dimensions.

As shown in [\[41\]](#page-26-21), such a simple method can mitigate the pathology of spectral bias and enable networks to learn high frequencies more effectively, which can significantly improve the effectiveness of neural networks across many tasks including image regression, computed tomography, magnetic resonance imaging (MRI), etc.

In order to explore the deeper reasoning and understand the inner mechanisms behind this simple technique, we consider a two-layer bias-free neural network with Fourier features, i.e.

$$f(\mathbf{x}) = \frac{1}{\sqrt{m}} \mathbf{W} \cdot \begin{bmatrix} \cos(\mathbf{B}\mathbf{x}) \\ \sin(\mathbf{B}\mathbf{x}) \end{bmatrix}, \quad (3.10)$$

where  $x \in \mathbb{R}^d$  is the input,  $W \in \mathbb{R}^{1 \times 2^m}$  is the weight matrix and  $\mathbf{B} = [\mathbf{b}_1, \mathbf{b}_2, \dots, \mathbf{b}_m]^T \in \mathbb{R}^{m \times d}$  are sampled from Gaussian  $\mathcal{N}(0, \sigma^2)$ . Let  $\{\mathbf{x}_i\}_{i=1}^N$  be input points in a compact domain  $C$ . Then, according to Eq. (3.1), the neural

tangent kernel  $K$  is given as

$$\begin{aligned} \mathbf{K}_{ij} &= \mathbf{K}(\mathbf{x}_i, \mathbf{x}_j) = \frac{1}{m} \begin{bmatrix} \cos(\mathbf{B}\mathbf{x}_i) \\ \sin(\mathbf{B}\mathbf{x}_j) \end{bmatrix}^T \cdot \begin{bmatrix} \cos(\mathbf{B}\mathbf{x}_i) \\ \sin(\mathbf{B}\mathbf{x}_j) \end{bmatrix} \\ &= \frac{1}{m} \sum_{k=1}^m \cos(\mathbf{b}_k^T \mathbf{x}_i) \cos(\mathbf{b}_k^T \mathbf{x}_j) + \sin(\mathbf{b}_k^T \mathbf{x}_i) \sin(\mathbf{b}_k^T \mathbf{x}_j) \\ &= \frac{1}{m} \sum_{k=1}^m \cos(\mathbf{b}_k^T (\mathbf{x}_i - \mathbf{x}_j)). \end{aligned}$$

To study the eigen-system of the kernel  $K$ , we consider the limit of  $K$  as the number of points goes to infinity. In this limit the eigensystem of  $K$  approaches the eigen-system of the kernel function  $K(\mathbf{x}, \mathbf{x}')$  which satisfies the following equation [44]

<span id="page-5-2"></span>
$$\int_C K(\mathbf{x}, \mathbf{x}') g(\mathbf{x}') d\mathbf{x}' = \lambda g(\mathbf{x}), \quad (3.11)$$

where  $K(\mathbf{x}, \mathbf{x}') = \frac{1}{m} \sum_{k=1}^m \cos(\mathbf{b}_k^T (\mathbf{x} - \mathbf{x}'))$ . Note that the kernel  $K$  induces a Hilbert–Schmidt integral operator  $T_K : L^2(C) \rightarrow L^2(C)$ 

$$T_K(g)(\mathbf{x}) = \int_C K(\mathbf{x}, \mathbf{x}') g(\mathbf{x}') d\mathbf{x}'.$$

Also note that  $T_K$  is a compact and self-adjoint operator, which implies that the eigenfunctions exist and all eigenvalues are real. The following lemma reveals that eigenfunctions are indeed solutions to an eigenvalue problem.

**Lemma 3.1.** *For the kernel  $K(\mathbf{x}, \mathbf{x}') = \frac{1}{m} \sum_{k=1}^m \cos(\mathbf{b}_k^T (\mathbf{x} - \mathbf{x}'))$ , the eigenfunction  $g(\mathbf{x})$  corresponding to non-zero eigenvalues satisfies the following equation*

<span id="page-5-1"></span>
$$\Delta g(\mathbf{x}) = -\frac{1}{m} \|\mathbf{B}\|_F^2 g(\mathbf{x}) \quad (3.12)$$

**Proof.** The proof can be found in [Appendix B](#). □

If we consider the Laplacian on the sphere  $S^{d-1}$  and assume that  $\frac{1}{m} \|\mathbf{B}\|_2^2 = l(l+d-2)$  for some positive integer  $l$ , then  $g(\mathbf{x})$  are corresponding homogeneous harmonic polynomials of degree  $l$  [45]. However, in general, directly solving this eigenvalue problem on a complex domain is intractable.

To obtain a better understanding of the behavior of the eigenfunctions and the corresponding eigenvalues, let us consider a much simper case by setting  $d = 1$  and  $m = 1$ . Specifically, we take the input  $x \in \mathbb{R}$ , the compact domain  $C = [0, 1]$  and the Fourier features  $\mathbf{B} = b \in \mathbb{R}$  are sampled from a Gaussian distribution  $N(0, \sigma^2)$ . Then the kernel function is given by

$$K(x, x') = \cos(b(x - x')).$$

In this case, we can compute the exact expression of the eigenfunctions and their eigenvalues, as summarized in [Proposition 3.2](#).

<span id="page-5-0"></span>**Proposition 3.2.** *For the kernel function  $K(x, x') = \cos(b(x - x'))$ , the non-zero eigenvalues are given by*

$$\lambda = \frac{1 \pm \frac{\sin b}{b}}{2}. \quad (3.13)$$

*The corresponding eigenfunctions  $g(x)$  must have the form of*

$$g(x) = C_1 \cos(bx) + C_2 \sin(bx), \quad (3.14)$$

![](_page_6_Figure_2.jpeg)

<span id="page-6-0"></span>Fig. 2. *NTK eigen-decomposition of a fully-connected neural network (4 layer, 100 hidden units,* tanh *activations) with Fourier features initialized by* σ = 1 *on 100 equally spaced points in* [0, 1]*: (a)* The NTK eigenvalues in descending order. *(b)* The six leading eigenvectors of the NTK in descending order of corresponding eigenvalues.

From this proposition, we immediately observe that the frequency of the eigenfunctions is determined by  $b$  and the gap between the eigenvalues is  $\frac{\sin b}{b}$ . Besides, recall that  $b$  is sampled from a Gaussian distribution  $\mathcal{N}(0, \sigma^2)$ , which implies that the larger the  $\sigma$  we choose, the higher the probability that  $b$  takes greater magnitude. Therefore, we may conclude that, for this toy model, large  $\sigma$  would lead to high frequency eigenfunctions, as well as narrow eigenvalues gaps. As a result, Fourier features may resolve the issue of spectral bias and enable faster convergence to high-frequency components of a target function.

Intuitively, we would expect that general fully-connected neural networks with Fourier features exhibit similar behaviors as our toy example. However, it is extremely difficult to calculate the eigenvalues and eigenfunctions for generic cases. Therefore, here we attempt to empirically verify our analysis by numerical experiments.

To this end, we first initialize two Fourier feature embeddings with σ = 1, 10, respectively, and apply them to a one-dimensional input coordinate before passing them through a 4-layer fully-connected neural network with 100 units per hidden layer. Then, we study the NTK eigendecomposition of these two networks at initialization. [Figs.](#page-6-0) [2](#page-6-0) and [3](#page-7-0) show the visualizations of eigenfunctions and eigenvalues of the NTK computed using 100 equally spaced points in [0, 1] for σ = 1, 10, respectively. One can observe that the eigenvalues corresponding to the Fourier features with σ = 10 shrink much slower than the ones corresponding to σ = 1. Moreover, comparing the eigenvectors for different σ, it is easy to see that σ = 10 results in higher frequency eigenvectors than σ = 1. This conclusion is further clarified by [Fig.](#page-7-1) [4](#page-7-1), which depicts the frequency content of the eigenvector corresponding to the largest eigenvalue, for different σ ∈ [1, 50]. All these observations are consistent with [Proposition](#page-5-0) [3.2](#page-5-0) and the analysis presented for the toy network with Fourier features.

Next, let us consider a simple one-dimensional target function of the form

$$f(x) = \sin(20\pi x) + \sin(2\pi x), \quad x \in [0, 1], \quad (3.15)$$

and generate the training data {*xi*, *f* (*xi*)} 100 *<sup>i</sup>*=<sup>1</sup> where *x<sup>i</sup>* are evenly spaced in the unit interval. We proceed by training these two networks to fit the target function using the Adam optimizer [\[43\]](#page-26-24) with default settings for 1000 and 10,000 epochs respectively. The results for σ = 1, 10 are summarized in [Figs.](#page-8-1) [5](#page-8-1) and [6](#page-9-0), respectively. It can be observed that low frequencies are learned first for σ = 1, which is pretty similar to the behavior of conventional fully-connected neural networks, commonly referred to as "spectral bias" [[31\]](#page-26-15). Notice, however, that it is high frequencies that are learned first for σ = 10. As shown in [Figs.](#page-6-0) [2](#page-6-0) and [3](#page-7-0), we already know that the value of σ determines the frequency of eigenvectors of the NTK. Therefore, this observation highly suggests that "spectral bias" actually corresponds to "eigenvector bias", in the sense that the leading eigenvectors corresponding to large eigenvalues of the NTK determine the frequencies which the network is biased to learn first.

Furthermore, one may note that the distribution of the eigenvalues corresponding to σ = 1 moves "outward" during training. From our experience, the movement of the eigenvalue distribution results in the movement of its NTK, as well as the parameters of the network during training. As shown in [Fig. 5b\)](#page-8-2), the parameters of the network barely move after a rapid change in the first few hundred epochs. This indicates that the network

![](_page_7_Figure_2.jpeg)

<span id="page-7-0"></span>Fig. 3. *NTK eigen-decomposition of a fully-connected neural network (4 layer, 100 hidden units,* tanh *activations) with Fourier features initialized by* σ = 10 *on 100 equally spaced points in* [0, 1]*: (a)* The NTK eigenvalues in descending order. *(b)* The six leading eigenvectors of the NTK in descending order of corresponding eigenvalues.

![](_page_7_Figure_4.jpeg)

<span id="page-7-1"></span>Fig. 4. Frequency domain analysis of the first leading NTK eigenvector for a fully-connected neural network (4 layer, 100 hidden units, tanh activations) with Fourier features initialized by different σ ∈ [1, 50], evaluated on 100 equally spaced points in [0, 1].

initialization is not suitable to fit the given target function because the parameters of the network have to move very far from initialization in order to reach a reasonable local minimum. In contrast, the distribution of the eigenvalues corresponding to σ = 10 almost keeps the NTK spectrum fixed during training. Accordingly, in the middle panel of [Fig. 6b,](#page-9-1) similar behavior can be observed, but the relative change of the parameters for case of σ = 10 is much less than the case of σ = 1. This suggests that the initialization of the network is "good" and desirable local minima exist in the vicinity of the parameter initialization in the corresponding loss landscape. As shown in the top right panels of [Figs.](#page-8-1) [5](#page-8-1) and [6](#page-9-0), the relative *L* <sup>2</sup> prediction error corresponding to σ = 10 decreases much faster than the relative *L* 2 error corresponding to σ = 1.

Finally, it is worth emphasizing that Fourier feature mappings initialized by large σ do not always benefit the network, as too large value of σ may cause over-fitting. To demonstrate this point, we initialize a Fourier feature mapping with σ = 10 and pass it through the same fully-connected network. We now consider *f* (*x*) = sin π*x* + sin(2π*x*) as the ground truth target function, from which 20 points are uniformly sampled as training data. Then we train the network to fit the target function using the Adam optimizer with default settings for 1000 epochs. As shown in [Fig.](#page-10-0) [7](#page-10-0), although all training data pairs are perfectly approximated and the training error is very small, the network interpolates the training data with high frequency oscillations, and thus fails to correctly recover the target function. One possible explanation is that the neural network approximation tends to exhibit similar frequencies as the leading eigenvectors of its NTK. Therefore, choosing an appropriate σ such that the frequency of the leading NTK eigenvectors agrees with the frequency of the target function plays an important role in the network performance, which not only accelerates the convergence speed, but also increases the prediction accuracy.

![](_page_8_Figure_2.jpeg)

<span id="page-8-2"></span><span id="page-8-1"></span>Fig. 5. *Training a network with Fourier features initialized by* σ = 10 *to fit the target function f* (*x*) = sin(20π*x*) + sin(2π*x*) *for 10,000 epochs: (a)* Network prediction (dash red) against the ground truth (light blue). The network prediction exhibits high frequencies when fitting the data points during training. *(b) middle:* Relative change of the parameters θ ( ∥θ(*t*)−θ(0)∥2 ||θ(0)||2 ) of the network during training. *(b) right:* Relative *L* 2 training error and test error during training. (For interpretation of the references to color in this figure legend, the reader is referred to the web version of this article.)

#### *3.3. Multi-scale Fourier feature embeddings for physics-informed neural networks*

<span id="page-8-0"></span>In the previous section, we presented a detailed theoretical and numerical analysis of the NTK eigen-system of a neural network for classical ℓ<sup>2</sup> regression problems. Building on this insight, we now draw our attention back to physics-informed neural networks for solving forward and inverse problems involving partial differential equations, whose solutions may exhibit multi-scale behavior.

To begin, we first note that the NTK of PINNs [[6\]](#page-25-9) is slightly more complicated than the NTK of networks used for conventional regressions. To this end, we follow the setup presented in Wang et al. [[6\]](#page-25-9), and consider general PDEs with appropriate boundary conditions (see Eqs. [\(2.1\)](#page-1-1) and ([2.2](#page-1-2))) and corresponding "training data" {*x i b* , *g*(*x i b* )} *Nb i*=1 ,{*x i r* , *f* (*x i r* )} *Nr i*=1 , and define the NTK of PINNs as

$$K(t) = \begin{bmatrix} K_{uu}(t) & K_{ur}(t) \\ K_{ru}(t) & K_{rr}(t) \end{bmatrix},$$

where  $\mathbf{K}_{ru}(t) = \mathbf{K}_{ur}^T(t)$  and  $\mathbf{K}_{uu}(t) \in \mathbb{R}^{N_b \times N_b}$ ,  $\mathbf{K}_{ur}(t) \in \mathbb{R}^{N_b \times N_r}$ , and  $\mathbf{K}_{rr}(t) \in \mathbb{R}^{N_r \times N_r}$ , whose  $(i, j)$ th entry is given by

$$(\mathbf{K}_{uu})_{ij}(t) = \left\langle \frac{d\mathcal{B}[\mathbf{u}](\mathbf{x}_b^i, \boldsymbol{\theta}(t))}{d\boldsymbol{\theta}}, \frac{d\mathcal{B}[\mathbf{u}](\mathbf{x}_b^j, \boldsymbol{\theta}(t))}{d\boldsymbol{\theta}} \right\rangle \quad (3.16)$$

$$(\mathbf{K}_{ur})_{ij}(t) = \left\langle \frac{d\mathcal{B}[\mathbf{u}](\mathbf{x}_b^i, \boldsymbol{\theta}(t))}{d\boldsymbol{\theta}}, \frac{d\mathcal{N}[\mathbf{u}](\mathbf{x}_r^j, \boldsymbol{\theta}(t))}{d\boldsymbol{\theta}} \right\rangle \quad (3.17)$$

$$(\mathbf{K}_{rr})_{ij}(t) = \left\langle \frac{d\mathcal{N}[\mathbf{u}](\mathbf{x}_r^i, \boldsymbol{\theta}(t))}{d\boldsymbol{\theta}}, \frac{d\mathcal{N}[\mathbf{u}](\mathbf{x}_r^j, \boldsymbol{\theta}(t))}{d\boldsymbol{\theta}} \right\rangle. \quad (3.18)$$

![](_page_9_Figure_2.jpeg)

<span id="page-9-0"></span>Fig. 6. *Training a network with Fourier features initialized by* σ = 1 *to fit the target function f* (*x*) = sin(20π*x*)+sin(2π*x*) *for 1000 epochs: (a)* Network prediction (dash red) against the ground truth (light blue). The network prediction exhibits high frequencies when fitting the data points during training. *(b) left:* Evolution of NTK eigenvalues during training. *(b) middle:* Relative change of the parameters θ ( ∥θ(*t*)−θ(0)∥2 ||θ(0)||2 of the network during training. *(b) right:* Relative *L* 2 training error and test error during training. (For interpretation of the references to color in this figure legend, the reader is referred to the web version of this article.)

Then, the training dynamics of PINNs under gradient descent with an infinitesimally small learning rate can be characterized by the following ODE system

<span id="page-9-2"></span><span id="page-9-1"></span>
$$\begin{bmatrix} \frac{d\mathcal{B}[u](\mathbf{x}_b, \boldsymbol{\theta}(t))}{dt} \\ \frac{d\mathcal{N}[u](\mathbf{x}_r, \boldsymbol{\theta}(t))}{dt} \end{bmatrix} = - \begin{bmatrix} \mathbf{K}_{uu}(t) & \mathbf{K}_{ur}(t) \\ \mathbf{K}_{ru}(t) & \mathbf{K}_{rr}(t) \end{bmatrix} \cdot \begin{bmatrix} \mathcal{B}[u](\mathbf{x}_b, \boldsymbol{\theta}(t)) - \mathbf{g}(\mathbf{x}_b) \\ \mathcal{N}[u](\mathbf{x}_r, \boldsymbol{\theta}(t)) - \mathbf{f}(\mathbf{x}_r) \end{bmatrix}. \quad (3.19)$$

<span id="page-9-3"></span>Then, the NTK framework allows us to show the following Proposition.

Proposition 3.3. *Suppose that the training dynamics of PINNs satisfies Eq.* [\(3.19\)](#page-9-2) *and the spectral decompositions of Kuu*(0) *and Krr*(0) *are*

$$\mathbf{K}_{uu}(0) = \mathcal{Q}_u^T A_u \mathcal{Q}_u^T \quad (3.20)$$

$$\mathbf{K}_{rr}(0) = \boldsymbol{Q}_r^T A_r \boldsymbol{Q}_r^T, \quad (3.21)$$

*where Q<sup>u</sup> and Q<sup>r</sup> are orthogonal matrices consisting of eigenvectors of Kuu*(0) *and Krr*(0)*, respectively, and* Λ*<sup>u</sup> and* Λ*<sup>r</sup> are diagonal matrices whose entries are the eigenvalues of Kuu*(0) *and Krr*(0)*, respectively. Given the assumptions*

- (i)  $\mathbf{K}(t) \approx \mathbf{K}(0)$  for all  $t \geq 0$ .
- *(ii) Kuu*(0) *and Krr*(0) *are positive definite,*

*we can write B* = *Q T r* , *Kru*(0) *Q<sup>u</sup> , and obtain*

$$\mathcal{Q}^T \left( \begin{bmatrix} \mathcal{B}[u](\mathbf{x}_b, \boldsymbol{\theta}(t)) \\ \mathcal{N}[u](\mathbf{x}_r, \boldsymbol{\theta}(t)) \end{bmatrix} - \begin{bmatrix} \mathbf{g}(\mathbf{x}_b) \\ \mathbf{f}(\mathbf{x}_r) \end{bmatrix} \right) \approx e^{-P^T \tilde{\Lambda} P_t} \mathcal{Q}^T \begin{bmatrix} \mathbf{g}(\mathbf{x}_b) \\ \mathbf{f}(\mathbf{x}_r) \end{bmatrix}, \quad (3.22)$$

![](_page_10_Figure_2.jpeg)

<span id="page-10-0"></span>Fig. 7. *Training a network with Fourier features initialized by* σ = 10 *to fit the target function f* (*x*) = sin(π*x*) + sin(2π*x*) *for 1000 epochs: (a)* Network prediction (dash red) against the ground truth (light blue). The network prediction exhibits high frequencies when fitting the data points during training. *(b) middle:* Relative change of the parameters θ ( ∥θ(*t*)−θ(0)∥2 ||θ(0)||2 ) of the network during training. *(b) left:* Evolution of NTK eigenvalues during training. *(b) right:* Relative *L* 2 training error and test error during training. (For interpretation of the references to color in this figure legend, the reader is referred to the web version of this article.)

*where*

$$\mathcal{Q} = \begin{bmatrix} \mathcal{Q}_u & 0 \\ 0 & \mathcal{Q}_r \end{bmatrix}, \quad P = \begin{bmatrix} I & 0 \\ -B A_u^{-1} & I \end{bmatrix}, \quad A = \begin{bmatrix} A_u & 0 \\ 0 & A_r - B^T A_u^{-1} B \end{bmatrix}. \quad (3.23)$$

The above proposition reveals that, under some assumptions, the resulting NTK eigen-system of PINNs is determined by the eigenvectors of *Kuu* and *Krr*. Furthermore, as shown in [[6\]](#page-25-9), during training via gradient descent with an infinitesimally small learning rate, infinitely wide PINNs models effectively behave as a kernel method, with the NTK as their limiting kernel. This implies that, under the assumption that NTK matrix is invertible, an infinitely (or sufficiently) wide PINN is also equivalent to a kernel regression. However, from the authors' experience, the NTK of PINNs is always degenerate which means that we may not be able to casually perform kernel regression predictions in practice, unless additional regularization is introduced [[6\]](#page-25-9). Understanding the behavior of this eigen-system derived from the NTK of PINNs should be at the core of future extensions of this line of research.

As mentioned in Section [2](#page-1-0), PINNs often struggle in solving multi-scale problems. Unlike conventional regression tasks, there is generally no or just a handful data points provided for PINNs inside the computational domain. This is similar to the case illustrated in [Fig.](#page-10-0) [7](#page-10-0) where the network would fit the target function biases towards its preferred frequencies, which are determined by the eigenvectors of its NTK. Consequently, PINNs using fully-connected networks would learn the solutions and their PDE residuals with the lowest frequency first, due to "spectral bias". We believe that this may be one of the fundamental reasons that cause failure of PINNs in learning high-frequency or multi-scale solutions of PDEs.

Inspired by our analysis and observations of Fourier features in Section [3.2](#page-4-0), we present a novel network architecture to handle multi-scale problems. As illustrated in [Fig. 8a,](#page-11-0) we apply multiple Fourier feature embeddings initialized with different σ to input coordinates before passing these embedded inputs through the same fullyconnected neural network and finally concatenate the outputs with a linear layer. The detailed forward pass is

<span id="page-11-2"></span><span id="page-11-0"></span>![](_page_11_Diagram_2.jpeg)

Fig. 8. *(a) Multi-scale Fourier feature architecture:* multiple Fourier feature embeddings (initialized with different σ) are applied to input coordinates and then passed through the same fully-connected neural network, before the outputs are finally concatenated with a linear layer. *(b) Spatio-temporal multi-scale Fourier feature architecture:* Multi-scale Fourier feature architecture: multiple Fourier feature embeddings (initialized with different σ) are separately applied to spatial and temporal input coordinates and then passed through the same fully-connected neural network. Merging of the spatial and temporal outputs is performed using a point-wise multiplication layer, before obtaining the final outputs through a linear layer.

defined as follows:

$$\boldsymbol{\gamma}^{(i)}(\mathbf{x}) = \begin{bmatrix} \cos(2\pi \mathbf{B}^{(i)}\mathbf{x}) \\ \sin(2\pi \mathbf{B}^{(i)}\mathbf{x}) \end{bmatrix}, \quad \text{for } i = 1, 2, \dots, M \quad (3.24)$$

$$H_1^{(i)} = \phi(\mathbf{W}_1 \cdot \boldsymbol{\gamma}^{(i)}(\mathbf{x}) + \mathbf{b}_1), \quad \text{for } i = 1, 2, \dots, M \quad (3.25)$$

$$\mathbf{H}_\ell^{(i)} = \phi(\mathbf{W}_\ell \cdot \mathbf{H}_{\ell-1}^{(i)} + \mathbf{b}_\ell), \quad \text{for } \ell = 2, \dots, L, i = 1, 2, \dots, M \quad (3.26)$$

$$f_{\theta}(\mathbf{x}) = \mathbf{W}_{L+1} \cdot \left[ \mathbf{H}_L^{(1)}, \mathbf{H}_L^{(2)}, \dots, \mathbf{H}_L^{(M)} \right] + \mathbf{b}_{L+1}, \quad (3.27)$$

where  $\boldsymbol{y}^{(i)}$  and  $\phi$  denote Fourier feature mappings and activation functions, respectively, and each entry in  $\boldsymbol{B}^{(i)} \in \mathbb{R}^{m \times d}$  is sampled from  $\mathcal{N}(0, \sigma_i)$ , and is held fixed during model training (i.e.  $\boldsymbol{B}^{(i)}$  are not trainable parameters, as in [41]). Notice that the weights and the biases of this architecture are essentially the same as in a standard fully-connected neural network. Here, we underline that the choice of  $\sigma_i$  is problem-dependent and typical values can be 1, 20, 50, 100, etc.

To better understand the motivation behind this architecture, suppose that *f* <sup>θ</sup> is a approximation of a given target function *f* whose Fourier decomposition is

<span id="page-11-1"></span>
$$f(x) = \sum_{k=-\infty}^{\infty} \hat{f}_k e^{ikx}, \quad (3.28)$$

where <sup>ˆ</sup>*f<sup>k</sup>* is the Fourier coefficient corresponding to the wave-number *<sup>k</sup>* [\[46](#page-27-2)]. Note that *<sup>f</sup>* <sup>θ</sup> is simply a linear combination of {*H* (*i*) *L M i*=1 , which has some degree of consistency with Eq. [\(3.28](#page-11-1)). Moreover, we emphasize again that, for networks with Fourier features, σ determines the frequency that the networks prefer to learn. As a result, if we just employ networks with one Fourier feature embedding, then whatever the value of σ is used to initialize Fourier feature mappings, will yield slower convergence to the rest frequency components, except for the preferable frequencies determined by the choice of σ. Therefore, it is reasonable to embed inputs to several Fourier feature mappings with different σ and concatenate them through a linear layer after the forward propagation such that all frequency components can be learned with the same convergence rate.

For time-dependent problems, multi-scale behavior may exist not only across spatial directions but also across time. Thus, we present another novel multi-scale Fourier feature architecture to tackle multi-scale problems in spatio-temporal domains. Specifically, the feed-forward pass of the network is now defined as

$$\boldsymbol{\gamma}_x^{(i)}(\mathbf{x}) = \begin{bmatrix} \cos(2\pi \mathbf{B}_x^{(i)} \mathbf{x}) \\ \sin(2\pi \mathbf{B}_x^{(i)} \mathbf{x}) \end{bmatrix}, \quad \mathbf{H}_{x,1}^{(i)} = \phi(\mathbf{W}_1 \cdot \boldsymbol{\gamma}_x^{(i)}(\mathbf{x}) + \mathbf{b}_1), \quad \text{for } i = 1, 2, \dots, M_x, \quad (3.29)$$

$$\boldsymbol{\nu}_t^{(j)}(t) = \begin{bmatrix} \cos(2\pi \mathbf{B}_t^{(j)} t) \\ \sin(2\pi \mathbf{B}_t^{(j)} t) \end{bmatrix}, \quad \mathbf{H}_{t,1}^{(j)} = \phi(\mathbf{W}_1 \cdot \boldsymbol{\nu}_t^{(j)}(t) + \mathbf{b}_1), \quad \text{for } j = 1, 2, \dots, M_t, \quad (3.30)$$

Table 1

Training time (s) for performing 10 stochastic gradient iterations for the different numerical examples and neural network architectures considered in this section. Reported timings are measured on a Lenovo X1 Carbon ThinkPad laptop with an Intel Core i5 2.3 GHz processor and 8 Gb of RAM memory.

<span id="page-12-4"></span><span id="page-12-3"></span><span id="page-12-2"></span><span id="page-12-1"></span>

|            | Computational cost (s) Poisson equation | Plain 0.03 | MFF 0.03 | ST-MFF – |
|------------|-----------------------------------------|------------|----------|----------|
| Heat       | equation                                | 0.04       | 0.05     | 0.08     |
| Wave       | equation                                | 0.13       | 0.28     | 0.37     |
| Gray–Scott | equation                                | 2.39       | –        | 4.24     |

$$H_{x,\ell}^{(i)} = \phi(W_\ell \cdot H_{x,\ell-1}^{(i)} + b_\ell), \quad \text{for } \ell = 2, \dots, L \text{ and } i = 1, 2, \dots, M_x, \quad (3.31)$$

$$\mathbf{H}_{t,\ell}^{(j)} = \phi(\mathbf{W}_\ell \cdot \mathbf{H}_{t,\ell-1}^{(j)} + \mathbf{b}_\ell), \quad \text{for } \ell = 2, \dots, L \text{ and } j = 1, 2, \dots, M_t, \quad (3.32)$$

$$\mathbf{H}_L^{(i,j)} = \mathbf{H}_{x,L}^{(i)} \odot \mathbf{H}_{t,L}^{(j)}, \quad \text{for } i = 1, 2, \dots, M_x \text{ and } j = 1, 2, \dots, M_t, \quad (3.33)$$

$$\mathbf{f}_{\theta}(\mathbf{x}, t) = \mathbf{W}_{L+1} \cdot \left[ \mathbf{H}_L^{(1,1)}, \dots, \mathbf{H}_L^{(M_x, M_t)} \right] + \mathbf{b}_{L+1}, \quad (3.34)$$

where  $\boldsymbol{y}_x^{(i)}$  and  $\boldsymbol{y}_t^{(j)}$  denote spatial and temporal Fourier feature mappings, respectively, and  $\odot$  represents the point-wise multiplication. Here each entry of  $\boldsymbol{B}_x^{(i)}$  and  $\boldsymbol{B}_t^{(j)}$  is sampled from  $\mathcal{N}(0, \sigma_i^x)$  and  $\mathcal{N}(0, \sigma_j^t)$ , respectively, and are held fixed during model training. A visualization of this architecture is presented in Fig. 8b. One key difference from Fig. 8a is that we apply separate Fourier feature embeddings to spatial and temporal input coordinates before passing the embedded inputs through the same fully-connected network. Another key difference is that we merge spatial outputs  $\boldsymbol{H}_{x,L}^{(i)}$  and temporal outputs  $\boldsymbol{H}_{t,L}^{(j)}$  using point-wise multiplication and passing them through a linear layer. Heuristically, this architecture is consistent with the Fourier spectral method [46], i.e., given a function  $f(\mathbf{x}, t)$ , using Fourier series we may rewrite it as

$$f(\mathbf{x}, t) = \sum_{k=-\infty}^{\infty} \hat{f}_k(t) e^{ikx} \quad (3.35)$$

where <sup>ˆ</sup>*f<sup>k</sup>* (*t*) is the Fourier coefficient corresponding to the wave-number *k* at time *<sup>t</sup>*.

It is also worth noting that both proposed architectures neither introduce any additional trainable parameters compared to conventional PINN models, nor do they require significantly more floating point operations to evaluate their forward or backward pass. Therefore they can be used as drop-in replacements to conventional fully-connected architectures with no sacrifices to computational efficiency (see [Table](#page-12-1) [1](#page-12-1)). In Section [4,](#page-12-0) we will validate the effectiveness of the proposed architectures through a series of systematic numerical experiments.

#### 4. Results

<span id="page-12-0"></span>In this section we demonstrate the performance of the proposed architectures in solving forward and inverse multi-scale problems. Throughout all benchmarks, we employ hyperbolic tangent activation functions and initialize the network using the Glorot normal scheme [\[47](#page-27-3)]. All networks are trained via stochastic gradient descent using the Adam optimizer [\[43\]](#page-26-24) with defaulting settings. Particularly, we employ exponential learning rate decay with a decay-rate of 0.9 every 1000 training iterations. [Table](#page-12-1) [1](#page-12-1) summarizes the computational cost for each numerical example in this section, in terms of training time (in sec) for performing 10 stochastic gradient iterations on a Lenovo X1 Carbon ThinkPad laptop with an Intel Core i5 2.3 GHz processor and 8 Gb of RAM memory. All results presented in this section can be reproduced using our publicly available codes at [https://github.com/Predicti](https://github.com/PredictiveIntelligenceLab/MultiscalePINNs) [veIntelligenceLab/MultiscalePINNs.](https://github.com/PredictiveIntelligenceLab/MultiscalePINNs)

## *4.1. 1D Poisson equation*

We begin with a pedagogical example involving the one-dimensional (1D) Poisson equation benchmark described in Section [2](#page-1-0) and examine the performance of the proposed architectures.

We begin by approximating the latent solution *u*(*x*) with the proposed multi-scale Fourier feature architecture [\(Fig. 8a](#page-11-0)). Specifically, we apply two Fourier feature mappings to 1D input coordinates, respectively, before passing

![](_page_13_Figure_2.jpeg)

<span id="page-13-0"></span>

**Fig. 9. *1D Poisson equation*:** Results obtained by training a fully-connected network (2-layer, 100 hidden units, tanh activations) with the proposed multi-scale Fourier feature mappings via 40,000 iterations of gradient descent. *Left*: Comparison of the predicted and exact solutions. The relative  $L^2$  error is  $1.36e-03$ . *Middle*: Point-wise error between the predicted and the exact solution. *Right*: Evolution of the residual loss  $\mathcal{L}_r$ , the boundary loss  $\mathcal{L}_b$ , as well as the relative  $L^2$  error during training.

![](_page_13_Figure_4.jpeg)

<span id="page-13-1"></span>Fig. 10. *1D Poisson equation:* Relative *L* 2 errors of predicted solutions averaged over 10 independent trials by training a plain fully-connected neural network (2-layer, 100 hidden units, tanh activations), as well as the same network with single Fourier feature mapping initialized by different σ ∈ [1, 50].

them through a 2-layer fully-connected neural network with 100 units per hidden layer, and then concatenating them through a linear layer. Particularly, these Fourier feature mappings are initialized with σ<sup>1</sup> = 1 and σ<sup>2</sup> = 10, respectively. We train the network by minimizing the loss function ([2.7](#page-2-1)) in Section [2](#page-1-0) under the exactly same hyperparameter settings. [Fig.](#page-13-0) [9](#page-13-0) summarizes our results of the predicted solution to the 1D Poisson equation after 40,000 training iterations. One can see that the predicted solution obtained using the proposed architecture achieves excellent agreement with the exact solution, yielding a 1.36*e*−03 prediction error measured in the relative *L* 2 -norm.

Furthermore, we aim to demonstrate that the proposed architecture outperforms the conventional PINNs, as well as the PINNs with a single Fourier feature mapping. To this end, we first train a plain a conventional physicsinformed network using exactly the same hyper-parameters and take the resulting relative *L* 2 error as our baseline. Next, we train the same network with a conventional Fourier feature mapping, considering different initializations for σ in the range [1, 50], and report the resulting relative *L* 2 errors over 10 independent trials in [Fig.](#page-13-1) [10.](#page-13-1) It can be observed that either plain PINNs or PINNs with vanilla Fourier features fail to attain good prediction accuracy, yielding errors ranging from 10% to above 100% in the relative *L* 2 -norm. In particular, we visualize the results obtained using the same network with conventional Fourier features [[41\]](#page-26-21) initialized by σ = 1 and σ = 50, respectively. As shown in [Figs. 11a](#page-14-0) and [11b](#page-14-1), the network with conventional Fourier features initialized by σ = 1 tends to capture the low frequency components of the solution while the one initialized by σ = 50 successfully captures the high frequency oscillations but ignores the low frequency components.

<span id="page-14-0"></span>![](_page_14_Figure_2.jpeg)

**Fig. 11. *1D Poisson equation:*** (a) Results obtained by training a fully-connected network (2-layer, 100 hidden units, tanh activations) with a single Fourier feature mapping initialized by  $\sigma = 1$  via 40,000 iterations of gradient descent. *Left:* Comparison of the predicted and exact solutions. *Middle:* Point-wise error between the predicted and the exact solution. *Right:* Evolution of the residual loss  $\mathcal{L}_r$ , the boundary loss  $\mathcal{L}_b$ , as well as the relative  $L^2$  error during training. (b) Results obtained by training the same network with single Fourier feature mapping initialized by  $\sigma = 50$  via 40,000 iterations of gradient descent. *Left:* Comparison of the predicted and exact solutions. *Middle:* Point-wise error between the predicted and the exact solution. *Right:* Evolution of the residual loss  $\mathcal{L}_r$ , the boundary loss  $\mathcal{L}_b$ , as well as the relative  $L^2$  error during training.

#### *4.2. High frequencies in a heat equation*

To demonstrate the necessity and effectiveness of the proposed spatio-temporal multi-scale Fourier feature architecture (ST-MFF), let us consider the one-dimensional heat equation taking the form

<span id="page-14-1"></span>
$$u_t = \frac{1}{(500\pi)^2}u_{xx}, \quad (x, t) \in (0, 1) \times (0, 1) \quad (4.1)$$

$$u(x, 0) = \sin(500\pi x)$$
,     $x \in [0, 1]$     (4.2)

$$u(0, t) = u(1, t) = 0, \quad t \in [0, 1]. \quad (4.3)$$

The exact solution *u*(*x*, *t*) for this benchmark is given by

$$u(x, t) = e^{-t} \sin(500\pi x). \quad (4.4)$$

As the solution is mainly dominated by a single high frequency in the spatial domain, it suffices to employ just single Fourier feature mapping in the network architecture. We proceed by approximating the latent variable *u*(*x*, *t*) with the network *u*<sup>θ</sup> (*x*) using the proposed spatio-temporal architecture ([Fig. 8b\)](#page-11-2). Specifically, we embed the spatial and temporal input coordinates through two separate Fourier features initialized with σ = 200 and σ = 1, respectively, and pass the embedded inputs though a 3-layer fully-connected neural network with 100 neurons per hidden layer and finally merge them according to Eqs. ([3.31\)](#page-12-2)–([3.34\)](#page-12-3). The network is trained by minimizing the following loss

$$\mathcal{L}(\theta) = \mathcal{L}_{bc}(\theta) + \mathcal{L}_{ic}(\theta) + \mathcal{L}_r(\theta) \quad (4.5)$$

$$= \frac{1}{N_{bc}} \sum_{i=1}^{N_{bc}} |u_{\theta}(x_{ic}^i, t_{bc}^i) - u(x_{bc}^i, t_{bc}^i)|^2 + \frac{1}{N_{ic}} \sum_{i=1}^{N_{ic}} |u_{\theta}(x_{ic}^i, t_{ic}^i) - u(x_{ic}^i, t_{ic}^i)|^2 \quad (4.6)$$

$$+ \frac{1}{N_r} \sum_{i=1}^{N_r} \left| \frac{\partial u_{\theta}}{\partial t}(x_r^i, t_r^i) - \frac{\partial^2 u_{\theta}}{\partial x^2}(x_r^i, t_r^i) \right|^2, \quad (4.7)$$

<span id="page-15-0"></span>![](_page_15_Figure_2.jpeg)

Fig. 12. *1D heat equation: (a)* Exact solution versus the predicted solution by training a fully-connected network (3-layer, 100 hidden units, tanh activations) with the spatio-temporal Fourier feature mappings via 40,000 iterations of gradient descent. The relative *L* 2 error is 1.78*e*−03. *(b)* Evolution of the different terms in the loss function, as well as the relative *L* 2 error during training.

where we set the batch sizes to *Nbc* = *Nic* = *N<sup>r</sup>* = 128. The predictions of the trained model against the exact solution along with the point-wise absolute error between them are presented in [Fig. 12a.](#page-15-0) This figure indicates that our spatio-temporal multi-scale Fourier feature architecture is able to accurately capture the high frequency oscillations, leading to a 1.78*e*−03 prediction error measured in the relative *L* 2 -norm. To the best of author's knowledge, this is the first time that PINNs can be effective in solving a time-dependent problem exhibiting such extremely high frequencies.

Next, we test the performance of the multi-scale Fourier feature architecture. To this end, we represent the unknown solution *u*(*x*, *t*) by the same network (3-layer, 100 hidden units) with single Fourier feature mapping initialized using different σ ∈ [1, 1000]. A visual assessment of the resulting relative *L* 2 error, as well as the baseline obtained by the conventional PINNs are shown in [Fig.](#page-16-0) [13.](#page-16-0) As suggested in this figure, all reported relative *L* 2 errors are around 100%, which implies that both conventional PINNs and the multi-scale Fourier feature architecture are incapable of learning high frequency components of solutions in the spatio-temporal domain.

# *4.3. Wave propagation*

In this example, we aim to demonstrate that employing appropriate architectures solely cannot guarantee accurate predictions. To this end, we consider one-dimensional wave equation taking the form

$$u_{tt}(x, t) - 100u_{xx}(x, t) = 0, \quad (x, t) \in (0, 1) \times (0, 1) \quad (4.8)$$

<span id="page-15-2"></span>
$$u(0, t) = u(1, t) = 0, \quad t \in [0, 1] \quad (4.9)$$

<span id="page-15-1"></span>
$$u(x, 0) = \sin(\pi x) + \sin(2\pi x), \quad x \in [0, 1] \quad (4.10)$$

$$u_t(x, 0) = 0, \quad x \in [0, 1]. \quad (4.11)$$

![](_page_16_Figure_2.jpeg)

<span id="page-16-0"></span>Fig. 13. *1D heat equation:* Relative *L* 2 errors of predicted solutions averaged over 10 independent trials by training a plain fully-connected neural network (3-layer, 100 hidden units, tanh activations), as well as the same network with single Fourier feature mapping initialized by different σ ∈ [1, 1000]. We can see that the resulting relative *L* 2 errors of all trained models are greater than 100%, which indicates that both the conventional PINNs and the plain Fourier feature networks completely fail to learn the correct solution.

By d'Alembert's formula [[45\]](#page-27-1), the solution *u*(*x*, *t*) is given by

$$u(x, t) = \sin(\pi x) \cos(10\pi t) + \sin(2\pi x) \cos(20\pi t). \quad (4.12)$$

To handle the multi-scale behavior in both spatial and temporal directions, we employ the spatio-temporal architecture [\(Fig. 8b](#page-11-2)) to approximate the latent solution *u*(*x*, *t*). Specifically, we apply two separate Fourier feature mappings initialized by σ = 1, 10 respectively to temporal coordinates *t* and apply one Fourier feature mapping initialized by σ = 1 to spatial coordinates *x*. Then we pass all featurized spatial and temporal inputs coordinated through a 3-layer fully-connected neural network with 200 units per hidden layer and concatenate network outputs using Eqs. [\(3.33\)](#page-12-4)–[\(3.34\)](#page-12-3). In particular, we treat the initial condition [\(4.10\)](#page-15-1) as a special boundary condition on the spatio-temporal domain Ω. Then Eqs. ([4.9](#page-15-2)) and ([4.10](#page-15-1)) can be summarized as

$$u(\mathbf{x}) = g(\mathbf{x}), \quad x \in \partial\Omega$$

Then, the network can be trained by minimizing the following loss function

$$\mathcal{L}(\boldsymbol{\theta}) = \mathcal{L}_u(\boldsymbol{\theta}) + \mathcal{L}_{u_l}(\boldsymbol{\theta}) + \mathcal{L}_r(\boldsymbol{\theta}) \quad (4.13)$$

$$= \frac{1}{N_u} \sum_{i=1}^{N_u} |u(\mathbf{x}_i^i, \boldsymbol{\theta}) - g(\mathbf{x}_u^i)|^2 + \frac{1}{N_{u_t}} \sum_{i=1}^{N_{u_t}} |u_t(\mathbf{x}_{u_t}^i, \boldsymbol{\theta})|^2 + \frac{1}{N_r} \sum_{i=1}^{N_r} \left| \frac{\partial^2 u_{\boldsymbol{\theta}}}{\partial t^2}(\mathbf{x}_r^i) - 100 \frac{\partial^2 u_{\boldsymbol{\theta}}}{\partial x^2}(\mathbf{x}_r^i) \right|^2, \quad (4.14)$$

where the batch sizes are set to *N<sup>u</sup>* = *N<sup>u</sup><sup>t</sup>* = *N<sup>r</sup>* = 360 and all data points {*x i u* , *g*(*x i u* )} *Nu i*=1 ,{*x i ut* } *Nut i*=1 and {*x i r* } *Nr i*=1 are uniformly sampled from the appropriate regions in the computational domain at each iteration of gradient descent.

Fig. 14 presents a comparison of the exact and predicted solution obtained after 40,000 iterations of gradient descent. It is evident that the PINN model completely fails to learn the correct solution. This illustrated the fact that even if we choose an appropriate network architecture to approximate the latent PDE solution, there might be some other issues that lead PINNs to fail. Wang et al. [6] found that multi-scale problems are more likely to cause a large discrepancy in the convergence rate of different terms contributing to the total training error, which may lead to severe training difficulties of PINNs in practice. Such a discrepancy can be further justified in Fig. 14b, from which one can see that the loss  $\mathcal{L}_r$  and loss  $\mathcal{L}_{u_t}$  decrease much faster than the loss  $\mathcal{L}_u$  during training. We believe that this may be a fundamental reason behind the collapse of physics-informed neural networks, and their inability to yield accurate predictions for this specific example.

To address this a training pathology, we employ the adaptive weights algorithm proposed by Wang et al. [[6\]](#page-25-9) to train the same network with the same spatio-temporal Fourier feature mappings under the same exactly hyperparameter settings. As shown in [Fig.](#page-18-0) [15,](#page-18-0) the results demonstrate excellent agreement between the predicted and the exact solution with relative *L* 2 error within 0.1%. Furthermore, we test the performance of standard fully-connected network and the proposed multi-scale Fourier feature architecture, with or without the adaptive weights algorithm

![](_page_17_Figure_2.jpeg)

<span id="page-17-0"></span>Fig. 14. *1D Wave equation: (a)* Exact solution versus the predicted solution by training a fully-connected network (3-layer, 200 hidden units, tanh activations) with the spatio-temporal Fourier feature mappings via 40,000 iterations of gradient descent. The relative *L* 2 error is 1.03*e*+00. *(b)* Evolution of the different terms in the loss function, as well as the relative *L* 2 error during training.

<span id="page-17-1"></span>Table 2

*1D wave equation:* Relative *L* 2 errors of the predicted solutions obtained using conventional fully-connected networks (plain), multi-scale Fourier features architecture (MFF) and spatio-temporal multi-scale Fourier features architecture (ST-MFF).

<span id="page-17-2"></span>

| Method                | Architecture |          |          |
|-----------------------|--------------|----------|----------|
|                       | Plain        | MFF      | ST-MFF   |
| No adaptive weights   | 1.01e+00     | 1.03e+00 | 1.02e+00 |
| With adaptive weights | 8.77e−01     | 1.00e+00 | 9.93e−04 |

and the resulting relative *L* 2 errors are summarized in [Table](#page-17-2) [2.](#page-17-2) For all results shown in the table, we employ a 3-layer fully-connected network with 200 units per hidden layer as a backbone. To obtain the result of the multi-scale Fourier features architecture, we jointly embed the spatio-temporal coordinates (*x*, *t*) using two separate Fourier feature mappings initialized with σ = 1, 10, respectively. We observe that only the proposed spatio-temporal Fourier feature architecture trained with the adaptive weights algorithm of Wang et al. [[6\]](#page-25-9) is capable of achieving an accurate approximation of the true solution, which highly suggests the necessity of combining the proposed architecture with an appropriate optimization scheme for training.

## *4.4. Reaction–diffusion dynamics in a two-dimensional Gray–Scott model*

Our final example aims to highlight the ability of the proposed methods to handle inverse problems. Let us consider a two-dimensional Gray–Scott model [[48\]](#page-27-4) that describes two non-real chemical species *U*, *V* reacting and transforming to each other. This model is governed by a coupled system of reaction–diffusion equations taking the

![](_page_18_Figure_2.jpeg)

<span id="page-18-0"></span>Fig. 15. *1D wave equation: (a)* Exact solution versus the predicted solution by training a fully-connected network (3-layer, 200 hidden units, tanh activations) with the spatio-temporal Fourier feature mappings using adaptive weights algorithm [\[6](#page-25-9)] via 40,000 iterations of gradient descent. The relative *L* 2 error is 9.83*e*−04. *(b)* Evolution of the different terms in the loss function, as well as the relative *L* 2 error during training.

form

$$u_t = \varepsilon_1 \Delta u + b(1-u) - uv^2 \quad (4.15)$$

$$v_t = \varepsilon_2 \Delta v - dv + uv^2 \quad (4.16)$$

where *u*, v represent the concentrations of *U*, *V* respectively and ϵ1, ϵ<sup>2</sup> are their corresponding diffusion rates.

We generate a data-set containing a direct numerical solution of the two-dimensional Gray–Scott equations with 40,000 spatial points and 401 temporal snapshots. Specifically, we take *b* = 0.04, *d* = 0.1, ϵ<sup>1</sup> = 2*e*−5, ϵ<sup>2</sup> = 1*e*−5 and, assuming periodic boundary conditions, we start from an initial condition

$$u(x, y, 0) = 1 - \exp(-80(x + 0.05)^2 + (y + 0.02)^2), \quad (x, y) \in [-1, 1] \times [-1, 1]$$

$$v(x, y, 0) = \exp(-80(x - 0.05)^2 + (y - 0.02)^2), \quad (x, y) \in [-1, 1] \times [-1, 1],$$

and integrate the equations up to the final time *t* = 4000. Synthetic training data for this example are generated using the Chebfun package [\[49](#page-27-5)] with a spectral Fourier discretization and a fourth-order stiff time-stepping scheme [[50\]](#page-27-6) with time-step size of 0.5. Temporal snapshots of the solution are saved every ∆*t* = 10. From this data-set, we create a smaller training subset by collecting the data points from time *t* = 3500 to *t* = 4000 (50 snapshots in total) as our training data. A representative snapshot of the numerical solution is presented in [Fig.](#page-19-0) [16](#page-19-0). As illustrated in this figure, the solution exhibits complex spatial patterns with a non-trivial frequency content.

Given training data {(*x i* , *y i* , *t i* ), (*u i* , v*<sup>i</sup>* )} *N i*=1 and assuming that *b*, *d* are known, we are interested in predicting the latent concentration fields *u*, v, as well as inferring the unknown diffusion rates ϵ1, ϵ2. To this end, we represent

![](_page_19_Figure_2.jpeg)

Fig. 16. *2D Gray–Scott equation:* Representative snapshots of the ground truth concentration fields *u*, v at *t* = 3500.

<span id="page-19-0"></span>the latent variables *u*, v by a deep network employing the proposed spatio-temporal Fourier feature architecture

$$(x, y, t) \xrightarrow{f_\theta} (u_\theta, v_\theta) \quad (4.17)$$

To be precise, we map temporal coordinates *t* by a Fourier feature embedding with σ = 1 and map spatial coordinates (*x*, *y*) by another Fourier feature embedding with σ = 30. Then we pass the embedded inputs through a 9-layer fully-connected neural network with 100 neurons per hidden layer. The corresponding loss function is given by

$$\mathcal{L}(\boldsymbol{\theta}) = \mathcal{L}_u(\boldsymbol{\theta}) + \mathcal{L}_v(\boldsymbol{\theta}) + \mathcal{L}_{ru}(\boldsymbol{\theta}) + \mathcal{L}_{rv}(\boldsymbol{\theta}) \quad (4.18)$$

$$= \frac{1}{N_u} \sum_{i=1}^{N_u} |u_{\theta}(x^i, y^i, y^i) - u^i|^2 + \frac{1}{N_v} \sum_{i=1}^{N_v} |v_{\theta}(x^i, y^i, y^i) - v^i|^2 \quad (4.19)$$

$$+ \frac{1}{N_{r^u}} \sum_{i=1}^{N_{r^u}} |r_\theta^u(x_r^i, y_r^i, t_r^i)|^2 + \frac{1}{N_{r^v}} \sum_{i=1}^{N_{r^v}} |r_\theta^v(x_r^i, y_r^i, t_r^i)|^2, \quad (4.20)$$

where the PDE residuals are defined as

$$r_\theta^{ii} = \frac{\partial u_\theta}{\partial t} - \epsilon_1 \Delta u_\theta - b(1 - u_\theta) + u_\theta v_\theta^2 \quad (4.21)$$

$$r_\theta^v = \frac{\partial v_\theta}{\partial t} - \epsilon_2 \Delta v_\theta + d v_\theta - u_\theta v_\theta^2. \quad (4.22)$$

Here we choose batch sizes *N<sup>u</sup>* = *N*<sup>v</sup> = *N<sup>r</sup> <sup>u</sup>* = *N<sup>r</sup>* <sup>v</sup> = 1000 where all data points along with collocation points are randomly sampled at each iteration of gradient descent. Particularly, since the diffusion rates are strictly positive and generally very small, we parameterize ϵ1, ϵ<sup>2</sup> by exponential functions, i.e ϵ*<sup>i</sup>* = *e* <sup>α</sup>*<sup>i</sup>* for *i* <sup>=</sup> 1, 2 where α*i*'s are trainable parameters initialized by −10.

We train the network by minimizing the above loss function via 120,000 iterations of gradient descent. [Figs. 17a](#page-20-1) and [17b](#page-20-2) present the comparisons of reconstructed concentrations *u*, v against the ground truth functions at the final time *t* = 4000. The results show excellent agreement between the predictions and the numerical estimations. This is further validated by the relative *L* 2 -norm of error results shown in [Fig. 17c](#page-20-2). Moreover, the evolution of inferred diffusion rates during training, as well as the final predictions are presented in [Fig. 17d](#page-20-2) and [Table](#page-20-3) [3](#page-20-3) respectively, which show good agreement with the exact values.

To compare these results against the performance of a conventional PINNs model [\[4\]](#page-25-3), we also train the same fully-connected neural network (9-layer, width 100) under the same hyper-parameter settings. The results of this experiment are summarized in [Fig.](#page-21-0) [18](#page-21-0). Evidently, conventional PINNs are incapable of accurately learning the concentrations *u*, v, as well as inferring the unknown diffusion rates under the current setting.

<span id="page-20-1"></span>![](_page_20_Figure_2.jpeg)

Fig. 17. *2D Gray–Scott equation:* Results obtained by training a fully-connected network (9 layers, 100 hidden units, tanh activations) with the spatio-temporal Fourier feature mappings after 120,000 iterations of gradient descent. (a) (b) Numerical estimations versus the predicted concentration fields *u*, v respective at the final time *t* = 4000. (c) Relative *L* 2 errors between the model predictions and the corresponding exact concentration fields for each snapshot *t* ∈ [3500, 4000]. (d) Evolution of the inferred diffusion rates ϵ1, ϵ<sup>2</sup> during training.

<span id="page-20-3"></span><span id="page-20-2"></span>Table 3 *2D Gray–Scott equation:* Exact diffusion rates versus the inferred diffusion rates after training.

| Parameters   | Exact   | Learned    | Relative $L^2$ error |
|--------------|---------|------------|----------------------|
| $\epsilon_1$ | $2e-05$ | $1.95e-05$ | 3.00%                |
| $\epsilon_2$ | $1e-05$ | $9.70e-06$ | 8.06%                |

## 5. Discussion

<span id="page-20-0"></span>In this work, we study Fourier feature networks through the lens of their limiting neural tangent kernel, and show that Fourier feature mappings determine the frequency of the eigenvectors of the resulting NTK. This analysis sheds light into mechanisms that introduce spectral bias in the training of deep neural networks, and suggests possible avenues for overcoming this fundamental limitation. Specific to the context of physics-informed neural networks, our analysis motivates the design of two novel network architectures to tackle forward and inverse problems involving time-dependent PDEs with solutions that exhibit complex multi-scale spatio-temporal features. To gain further

![](_page_21_Figure_2.jpeg)

<span id="page-21-0"></span>Fig. 18. *2D Gray–Scott equation:* Results obtained by training a fully-connected network (9 layers, 100 hidden units, tanh activations) after 120,000 iterations of gradient descent. (a)(b) Numerical estimations versus the predicted concentration fields *u*, v respective at the final time *t* = 4000. (c) Relative *L* errors between the model predictions and the corresponding exact concentration fields for each snapshot *t* ∈ [3500, 4000]. (d) Evolution of the inferred diffusion rates ϵ1, ϵ<sup>2</sup> during training.

insight, we propose a series of benchmarks for which conventional PINN approaches fail, and demonstrate the effectiveness of the proposed methods under these challenging settings. Taken together, the developments presented in this work provide a principled way of analyzing the performance of PINN models, and enable the design of a new generation of architectures and training algorithms that introduce significant improvements both in terms of training speed and generalization accuracy, especially for multi-scale PDEs for which current PINN models struggle.

Despite this progress, we must admit that we are still at the very early stages of tackling realistic multi-scale and multi-physics problems with PINNs. One main limitation of the proposed architectures is that we have to carefully choose the appropriate number of Fourier feature mappings and their scale, such that the frequency of the NTK eigenvectors and the target function are roughly matched to each other. In other words, the proposed architectures require some prior knowledge regarding the frequency distribution of the target PDE solution. However, this kind of information may not be accessible for some forward problems, especially for more complex dynamical systems involving the fast transitions of frequencies such as the Kuramoto–Sivashinsky equation [[51,](#page-27-7)[52](#page-27-8)], or the Navier– Stokes equations in the turbulent regime. In the case where the frequency distribution of the target solution is unknown, two to three sets of Fourier features corresponding to different frequency bands are generally sufficient to obtain good results. These Fourier feature embeddings can be consecutively initialized using σ = 10*<sup>n</sup>* for *n* = 0, 1, 2, . . . , etc. Also, one may tune σ by monitoring the loss function during training. Furthermore, this issue could be mitigated for some inverse problems where we may perform some spectral analysis on the training data to determine the appropriate number and scale of the Fourier feature mappings.

There are also many open questions worth considering as future research directions. From a theoretical standpoint, we numerically verify that the frequency of Fourier feature mappings determines the frequency of the NTK eigenvectors. Can we rigorously establish a theory for general networks? Besides, what is the behavior of the NTK eigensystem of PINNs? What is the difference between the resulting eigensystem of PINNs and conventional neural networks? From a practical standpoint, we observe that the eigenvalue distribution moves outward (see [Fig. 5b](#page-8-2)) when choosing an inappropriate scale of Fourier feature mappings, which implies that the parameters of the network have to move far away from their initialization to find a good local minimum. Thus, it is natural to ask how to initialize PINNs such that the desirable local minima exist in the vicinity of the parameter initialization in the corresponding loss landscape? Moreover, can we design other useful feature embeddings that aim to handle different scenarios (e.g., shocks, boundary layers, etc.)? We believe that answering these questions not only paves a new way to better understand PINNs and their training dynamics, but also opens a new door for developing scientific machine learning algorithms with provable convergence guarantees, as needed for many critical applications in computational science and engineering.

## Declaration of competing interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

#### Acknowledgments

PP acknowledges support from the US Department of Energy (grant DE-SC0019116), the Air Force Office of Scientific Research, United States of America (grant FA9550-20-1-0060), and DOE-ARPA grant DE-AR0001201. We also thank the developers of the software that enabled our research, including JAX [\[53](#page-27-9)], Matplotlib [[54\]](#page-27-10), and NumPy [\[55](#page-27-11)].

# Appendix A. Definition of fully-connected neural networks

<span id="page-22-0"></span>A scalar-valued fully-connected neural network with *L* hidden layers is defined recursively as follows

$$f^{(0)}(\mathbf{x}) = x \quad (\text{A.1})$$

$$f^{(h)}(\mathbf{x}) = \frac{1}{\sqrt{d_h}} \mathbf{W}^{(h)} \cdot \mathbf{g}^{(h)} + \mathbf{b}^{(h)} \in \mathbb{R}^{d_{h+1}}, \quad (\text{A.2})$$

$$g^{(h)}(\mathbf{x}) = \sigma(W^{(h-1)} f^{(h-1)}(\mathbf{x}) + b^{(h-1)}), \quad (\text{A.3})$$

for  $h = 1, \dots, L$ , where  $\mathbf{W}^{(h)} \in \mathbb{R}^{d_{h+1} \times d_h}$  are weight matrices and  $\mathbf{b}^{(h)} \in \mathbb{R}^{d_{h+1}}$  are bias vectors in the  $h$ th hidden layer, and  $\sigma : \mathbb{R} \rightarrow \mathbb{R}$  is a coordinate-wise smooth activation function. The final output of the neural network is given by

$$f(\mathbf{x}, \boldsymbol{\theta}) = f^{(L)}(\mathbf{x}) = \frac{1}{\sqrt{d_L}} \mathbf{W}^{(L)} \cdot \mathbf{g}^{(L)}(\mathbf{x}) + \mathbf{b}^{(L)}, \quad (\text{A.4})$$

where  $W^{(L)} \in \mathbb{R}^{1 \times d_L}$  and  $b^{(L)} \in \mathbb{R}$  are the weight and bias parameters of the last layer. Here,  $\theta = \{W^{(0)}, b^{(0)}, \dots, W^{(L)}, b^{(L)}\}$  denotes all parameters of the network and are initialized as independent and identically distributed (i.i.d.) Gaussian random variables  $\mathcal{N}(0, 1)$ . We remark that such a parameterization is known as the “NTK parameterization” following the original work of Jacot et al. [34].

## Appendix B. Proof of [Lemma](#page-5-1) [3.1](#page-5-1)

<span id="page-23-0"></span>Proof. Recall that *K*(*x*, *x* ′ ) = *m* ∑*<sup>m</sup> k*=1 cos(*b T k* (*x* − *x* ′ )), where *x* = (*x*1, . . . , *xl*, . . . , *x<sup>d</sup>* ). By Eq. ([3.11](#page-5-2)), we have

$$\frac{1}{m} \sum_{k=1}^m \int_C \cos(\mathbf{b}_k^T (\mathbf{x} - \mathbf{x}')) g(\mathbf{x}') d\mathbf{x}' = \lambda g(\mathbf{x}). \quad (\text{B.1})$$

For *l* = 1, 2, . . . , *d*, taking derivatives with respect to *x<sup>l</sup>* gives

$$-\frac{1}{m} \sum_{k=1}^m \mathbf{b}_{kl} \int_C \sin(\mathbf{b}_k^T(\mathbf{x} - \mathbf{x}')) g(\mathbf{x}') d\mathbf{x}' = \lambda \frac{\partial g(\mathbf{x})}{\partial \mathbf{x}_l}. \quad (\text{B.2})$$

Again taking derivatives with respect to *x<sup>l</sup>* yields

$$-\frac{1}{m} \sum_{k=1}^m \mathbf{b}_{kl}^2 \int_C \cos(\mathbf{b}_k^T (\mathbf{x} - \mathbf{x}')) g(\mathbf{x}') d\mathbf{x}' = \lambda \frac{\partial^2 g(\mathbf{x})}{\partial \mathbf{x}_l^2}. \quad (\text{B.3})$$

Summing over *l* gives

$$-\frac{1}{m} \sum_{k=1}^m \sum_{l=1}^d b_{kl}^2 \int_C \cos(b_k^T (\mathbf{x} - \mathbf{x}')) g(\mathbf{x}') d\mathbf{x}' = \lambda \sum_{l=1}^d \frac{\partial^2 g(\mathbf{x})}{\partial \mathbf{x}_l^2}.$$

Note that  $\|B\|_F^2 = \sum_{k,l} \mathbf{b}_{kl}^2$  and  $\Delta = \sum_l \partial_{\mathbf{x}}^2$ . Therefore, we have

$$-\frac{1}{m}\|\mathbf{B}\|_F^2\lambda g(\mathbf{x}) = \lambda \Delta g(\mathbf{x}). \quad (\text{B.4})$$

When  $\lambda \neq 0$ , the above equation is equivalent to

$$\Delta g(\mathbf{x}) = -\frac{1}{m} \|\mathbf{B}\|_F^2 g(\mathbf{x}). \quad (\text{B.5})$$

This concludes the proof. □

## Appendix C. Proof of [Proposition](#page-5-0) [3.2](#page-5-0)

<span id="page-23-1"></span>Proof. Suppose that *g*(*x*) is an eigenfunction of the integral operator *K*(*x*, *x* ′ ) = cos(*b*(*x* − *x* ′ )) with respect to the non-zero eigenvalue λ, i.e.

<span id="page-23-2"></span>
$$\int_0^1 \cos(b(x - x')) g(\mathbf{x}') d\mathbf{x}' = \lambda g(\mathbf{x}). \quad (\text{C.1})$$

By [Lemma](#page-5-1) [3.1](#page-5-1), first we know that *g*(*x*) satisfies

$$g''(x) = -b^2g(x). \quad (\text{C.2})$$

Note that this is an ODE and thus *g*(*x*) must have the form of

$$g(x) = C_1 \cos(bx) + C_2 \sin(bx), \quad (\text{C.3})$$

where *C*1,*C*<sup>2</sup> are some constants.

Next, we compute the corresponding eigenvalue. Substituting the expression of *g* into Eq. ([C.1](#page-23-2)) we get

$$\int_0^1 \cos(b(x-x')) [C_1 \cos(bx') + C_2 \sin(bx')] dx' = \lambda [C_1 \cos(bx') + C_2 \sin(bx')].$$

Then,

$$\begin{aligned} LHS &= \int_0^1 \cos(b(x - x')) [C_1 \cos(bx') + C_2 \sin(bx')] dx' \\ &= \int_0^1 \cos(bx) \cos(bx') + \sin(bx) \sin(bx') [C_1 \cos(bx') + C_2 \sin(bx')] dx' \end{aligned}$$

$$\begin{aligned} &= \cos(bx) \int_0^1 \cos(bx') [C_1 \cos(bx') + C_2 \sin(bx')] dx' + \sin(bx) \int_0^1 \sin(bx') [C_1 \cos(bx') \\ &\quad + C_2 \sin(bx')] dx' \\ &= \cos(bx)[C_1 I_1 + C_2 I_2] + \sin(bx)[C_1 I_2 + C_2 I_3], \end{aligned}$$

where

$$I_1 = \int_0^1 \cos(bx') \cos(bx') dx' = \frac{1}{2} + \frac{\sin(2b)}{4b},$$

$$I_2 = \int_0^1 \cos(bx') \sin(bx') dx' = \frac{1 - \cos(2b)}{4b},$$

$$I_3 = \int_0^1 \sin(bx') \sin(bx') dx' = \frac{1}{2} - \frac{\sin(2b)}{4b}.$$

Since *L H S* = *R H S*, we have

$$[C_1 I_1 + C_2 I_2] \cos(bx) + [C_1 I_2 + C_2 I_3] \sin(bx) = \lambda [C_1 \cos(bx) + C_2 \sin(bx)], \quad (\text{C.4})$$

which follows

$$C_1 I_1 + C_2 I_2 = \lambda C_1 \quad (\text{C.5})$$

$$C_1 I_2 + C_2 I_3 = \lambda C_2. \quad (\text{C.6})$$

Let *A* = [ *I*<sup>1</sup> *I*<sup>2</sup> *I*<sup>2</sup> *I*<sup>3</sup> ] and v = [ *C*<sup>1</sup> *C*<sup>2</sup> ] . Then, the above linear system can be written as

$$Av = \lambda v.$$

This means that the eigenvalue of the kernel function *K*(*x*, *x* ′ ) is determined by the eigenvalue of the matrix *A*. The characteristic polynomial is given by

$$\det(\lambda I - A) = (\lambda - I_1)(\lambda - I_3) - I_2^2 = \lambda^2 - (I_1 + I_3)\lambda + I_1 I_3 - I_2^2.$$

Note that *I*<sup>1</sup> + *I*<sup>3</sup> = 1, and

$$\begin{aligned} I_1 I_3 - I_2^2 &= \left( \frac{1}{2} + \frac{\sin(2b)}{4b} \right) \left( \frac{1}{2} - \frac{\sin(2b)}{4b} \right) - \left( \frac{1 - \cos(2b)}{4b} \right)^2 \\ &= \frac{1}{4} - \frac{\sin^2(2b)}{16b^2} - \frac{1 - 2\cos(2b) - \cos^2(2b)}{16b^2} \\ &= \frac{1}{4} - \frac{2 - 2\cos(2b)}{16b^2} \\ &= \frac{1}{4} - \frac{\sin^2(b)}{4b^2}. \end{aligned}$$

Hence we have

$$\det(\lambda I - A) = \lambda^2 - \lambda + \frac{1}{4} - \frac{\sin^2(b)}{4b^2}.$$

Then the eigenvalues are

$$\lambda_1 = \frac{1 + \frac{\sin b}{b}}{2}, \quad \lambda_2 = \frac{1 - \frac{\sin b}{b}}{2}$$

which completes the proof. □

# Appendix D. Proof of [Proposition](#page-9-3) [3.3](#page-9-3)

Proof. By assumption (i) in [Proposition](#page-9-3) [3.3,](#page-9-3) we immediately obtain

$$\left[ \frac{d\mathcal{B}[u](\mathbf{x}_b, \theta(t))}{dt} \right] \approx - \begin{bmatrix} \mathbf{K}_{uu}(0) & \mathbf{K}_{ur}(0) \\ \mathbf{K}_{ru}(0) & \mathbf{K}_{rr}(0) \end{bmatrix} \cdot \begin{bmatrix} \mathcal{B}[u](\mathbf{x}_b, \theta(t)) - g(\mathbf{x}_b) \\ \mathcal{N}[u](\mathbf{x}_r, \theta(t)) - f(\mathbf{x}_r) \end{bmatrix}, \quad (\text{D.1})$$

which implies

$$\begin{bmatrix} \mathcal{B}[\mathbf{u}](\mathbf{x}_b, \boldsymbol{\theta}(t)) \\ \mathcal{N}[\mathbf{u}](\mathbf{x}_r, \boldsymbol{\theta}(t)) \end{bmatrix} - \begin{bmatrix} \mathbf{g}(\mathbf{x}_b) \\ \mathbf{f}(\mathbf{x}_r) \end{bmatrix} \approx (I - e^{-\mathbf{K}(0)t}) \cdot \begin{bmatrix} \mathbf{g}(\mathbf{x}_b) \\ \mathbf{f}(\mathbf{x}_r) \end{bmatrix} - \begin{bmatrix} \mathbf{g}(\mathbf{x}_b) \\ \mathbf{f}(\mathbf{x}_r) \end{bmatrix} \quad (\text{D.2})$$

$$\approx -e^{-\mathbf{K}(0)t} \cdot \begin{bmatrix} \mathbf{g}(\mathbf{x}_b) \\ \mathbf{f}(\mathbf{x}_r) \end{bmatrix}. \quad (\text{D.3})$$

By assumption (ii) in [Proposition 3.3](#),  $\mathbf{K}_{uu}(0)$ ,  $\mathbf{K}_{rr}(0)$  are positive definite, and there exist orthogonal matrices  $\mathcal{Q}_u$  and  $\mathcal{Q}_r$  such that

$$K_{uu}(0) = \mathcal{Q}_u^T A_u \mathcal{Q}_u^T, \quad (\text{D.4})$$

$$\mathbf{K}_{rr}(0) = \mathcal{Q}_r^T \Lambda_r \mathcal{Q}_r^T, \quad (\text{D.5})$$

where  $\Lambda_u$  and  $\Lambda_r$  are diagonal matrices whose entries are eigenvalues of  $\mathbf{K}_{uu}(0)$  and  $\mathbf{K}_{rr}(0)$ , respectively. We remark that  $\Lambda_u$  and  $\Lambda_r$  are invertible since all eigenvalues are strictly positive.

Now let  $\mathcal{Q} = \begin{bmatrix} \mathcal{Q}_u & 0 \\ 0 & \mathcal{Q}_r \end{bmatrix}$  to obtain

$$\mathcal{Q}^T \mathbf{K}(0) \mathcal{Q} = \begin{bmatrix} \mathcal{Q}_u^T & 0 \\ 0 & \mathcal{Q}_r^T \end{bmatrix} \begin{bmatrix} \mathbf{K}_{rr}(0) & \mathbf{K}_{ur}(0) \\ \mathbf{K}_{ur}(0) & \mathbf{K}_{rr}(0) \end{bmatrix} \begin{bmatrix} \mathcal{Q}_u & 0 \\ 0 & \mathcal{Q}_r \end{bmatrix} \quad (\text{D.6})$$

$$= \begin{bmatrix} A_u & Q_u^T K_{ur}(0) Q_r \\ Q_r^T K_{ru}(0) Q_u & A_r \end{bmatrix} := \tilde{A}. \quad (\text{D.7})$$

Furthermore, letting  $\mathbf{B} = \mathbf{Q}_r^T \mathbf{K}_{ru}(0) \mathbf{Q}_u$  and  $\mathbf{P} = \begin{bmatrix} I & 0 \\ -\mathbf{B} \mathbf{\Lambda}_u^{-1} & I \end{bmatrix}$ , gives

$$\tilde{\Lambda} = \mathbf{P}^T \begin{bmatrix} \mathbf{A}_u & 0 \\ 0 & \mathbf{A}_r - \mathbf{B}^T \mathbf{A}_u^{-1} \mathbf{B} \end{bmatrix} \mathbf{P} = \mathbf{P}^T \mathbf{A} \mathbf{P}. \quad (\text{D.8})$$

Therefore, we obtain

$$Q^T \left( \begin{bmatrix} \mathcal{B}[u](\mathbf{x}_b, \boldsymbol{\theta}(t)) \\ \mathcal{N}[u](\mathbf{x}_r, \boldsymbol{\theta}(t)) \end{bmatrix} - \begin{bmatrix} \mathbf{g}(\mathbf{x}_b) \\ \mathbf{f}(\mathbf{x}_r) \end{bmatrix} \right) \approx e^{-\mathbf{P}^T \Delta \mathbf{P}_t} Q^T \begin{bmatrix} \mathbf{g}(\mathbf{x}_b) \\ \mathbf{f}(\mathbf{x}_r) \end{bmatrix}. \quad (\text{D.9})$$

This concludes the proof. □
