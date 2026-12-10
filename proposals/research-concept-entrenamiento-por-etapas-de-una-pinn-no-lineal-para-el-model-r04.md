<!-- proposal-workspace:artifact:v1 -->
# Entrenamiento por etapas de una PINN no lineal para el modelado directo de celdas solares de película delgada con el sistema acoplado de Poisson y deriva-difusión

## 1. Alcance y premisas

Esta revisión trata únicamente el problema directo de una celda solar de película delgada con el sistema acoplado de Poisson y deriva-difusión sobre el conjunto $\partial\text{PV}$; el problema inverso queda fuera. Se asumen como premisas los resultados propios del autor, obtenidos con una sola semilla sobre 400 dispositivos (320 de entrenamiento) y tomados tal cual de `handoff/resultados-TDG`: (i) los términos de la pérdida difieren en unos 21 órdenes de magnitud en su escala $\sigma^2$ (Sección 4), de modo que un solo término domina el gradiente al inicio; (ii) el piso de discretización de $\partial\text{PV}$ es mucho menor que esa escala en todas las componentes, por lo que el límite del entrenamiento es el desbalance entre términos y no el error de la referencia; (iii) con pesos fijos y simples, solo una variante aprendió (entre 2.85 % y 9.59 % de error de PCE de validación según los pesos) y el resto colapsó a 19.18 % o divergió; (iv) L-BFGS aplicado a esa pérdida sin normalizar divergió, y se asume que por mal condicionamiento desde el inicio. Por eso los pesos $\lambda$ no pueden ser constantes elegidos a mano: se optimizan, y el método de segundo orden forma parte de la receta.

## 2. Escalamiento de Debye y normalización de entradas y salidas

Sea $x \in [0, L_{\text{total}}]$ la coordenada espacial física a $T = 300\text{ K}$. Las escalas características, la coordenada normalizada por dispositivo y la construcción de las tres salidas $(\phi, \phi_n, \phi_p)$ son las de la revisión r10 del trabajo anterior, sin cambios (la normalización de $\partial\text{PV}$, verificada por el autor, es solo la elección matemática con que se adimensionalizan las ecuaciones):

$$
\begin{aligned}
V_{\text{th}} &= \frac{k_B T}{q}, & L_D &= \sqrt{\frac{\varepsilon_0 k_B T}{q^2 C_0}}, & t_0 &= \frac{\varepsilon_0}{q C_0 \mu_0}, \\
v_0 &= \frac{L_D}{t_0}, & G_0 &= \frac{C_0}{t_0} = \frac{C_0 \mu_0 k_B T}{q L_D^2}, & J_0 &= \frac{q C_0 L_D}{t_0} = \frac{k_B T C_0 \mu_0}{L_D}.
\end{aligned}
\tag{1}
$$

$$
\hat{x} = \frac{x}{L_{\text{total}}} = \delta\,\tilde{x}_D \in [0, 1], \qquad \delta = \frac{L_D}{L_{\text{total}}}, \qquad \frac{\partial}{\partial \tilde{x}_D} = \delta\,\frac{\partial}{\partial \hat{x}}, \qquad \frac{\partial^2}{\partial \tilde{x}_D^2} = \delta^2\,\frac{\partial^2}{\partial \hat{x}^2}.
\tag{2}
$$

$$
\begin{aligned}
\hat{\xi}_j &= \frac{g_j(\xi_j) - g_j^{\min}}{g_j^{\max} - g_j^{\min}} \in [0, 1], \\
\phi(\hat{x}, \hat{\boldsymbol{\xi}}) &= \phi_{\text{eq}}(0) + \bigl(\phi_{\text{eq}}(1) + \tilde{V} - \phi_{\text{eq}}(0)\bigr)\,\hat{x} + 4\,\hat{x}(1 - \hat{x})\,D_{\phi}\,\hat{u}_{\phi}(\hat{x}, \hat{\boldsymbol{\xi}}; \theta), \\
Y_k(\hat{x}, \hat{\boldsymbol{\xi}}) &= Y_k^{\min} + \bigl(Y_k^{\max} - Y_k^{\min}\bigr)\,\hat{u}_k(\hat{x}, \hat{\boldsymbol{\xi}}; \theta), \qquad k \in \{\phi_n, \phi_p\}.
\end{aligned}
\tag{3}
$$

## 3. Formulación acoplada y condiciones de contorno

Las concentraciones adimensionales siguen la estadística de Boltzmann en términos de $(\phi, \phi_n, \phi_p)$, y las ecuaciones estacionarias se escriben en primer orden para no multiplicar densidades que varían 15 órdenes de magnitud. Los parámetros de material y los términos de generación óptica $\tilde{G}_{\text{LDS}}$ son los de $\partial\text{PV}$ usados en r10, y $\tilde{n}_i^2 = \tilde{N}_c\tilde{N}_v\exp(-\tilde{E}_g)$:

$$
\tilde{n}(\hat{x}) = \tilde{N}_c(\hat{x})\exp\bigl(\phi(\hat{x}) + \phi_n(\hat{x}) + \tilde{\chi}(\hat{x})\bigr), \qquad \tilde{p}(\hat{x}) = \tilde{N}_v(\hat{x})\exp\bigl(-\phi(\hat{x}) - \phi_p(\hat{x}) - \tilde{\chi}(\hat{x}) - \tilde{E}_g(\hat{x})\bigr),
\tag{4}
$$

$$
\mathcal{R}_{\text{Poisson}}(\hat{x}) = \delta^2\,\frac{\partial}{\partial \hat{x}}\left(\varepsilon_r(\hat{x})\,\frac{\partial \phi}{\partial \hat{x}}\right) - \bigl(\tilde{n}(\hat{x}) - \tilde{p}(\hat{x}) - \tilde{N}_{\text{dop}}(\hat{x})\bigr) = 0.
\tag{5}
$$

$$
\tilde{J}_n(\hat{x}) = \delta\,\tilde{\mu}_n(\hat{x})\,\tilde{n}(\hat{x})\,\frac{\partial \phi_n}{\partial \hat{x}}, \qquad \tilde{J}_p(\hat{x}) = \delta\,\tilde{\mu}_p(\hat{x})\,\tilde{p}(\hat{x})\,\frac{\partial \phi_p}{\partial \hat{x}}.
\tag{6}
$$

$$
\begin{aligned}
\mathcal{R}_n(\hat{x}) &= \delta\,\frac{\partial \tilde{J}_n}{\partial \hat{x}} + \bigl(\tilde{G}_{\text{LDS}}(\hat{x}) - \tilde{R}_{\text{total}}(\hat{x})\bigr) = 0, \\
\mathcal{R}_p(\hat{x}) &= \delta\,\frac{\partial \tilde{J}_p}{\partial \hat{x}} - \bigl(\tilde{G}_{\text{LDS}}(\hat{x}) - \tilde{R}_{\text{total}}(\hat{x})\bigr) = 0, \\
\mathcal{R}_J(\hat{x}) &= \mathcal{R}_n(\hat{x}) + \mathcal{R}_p(\hat{x}) = \delta\,\frac{\partial}{\partial \hat{x}}\bigl(\tilde{J}_n(\hat{x}) + \tilde{J}_p(\hat{x})\bigr) = 0.
\end{aligned}
\tag{7}
$$

$$
\tilde{R}_{\text{total}}(\hat{x}) = \bigl(\tilde{n}\tilde{p} - \tilde{n}_i^2\bigr)\left[\tilde{B}_r + \frac{1}{\tilde{\tau}_p\bigl(\tilde{n} + \tilde{n}_i e^{\tilde{E}_t}\bigr) + \tilde{\tau}_n\bigl(\tilde{p} + \tilde{n}_i e^{-\tilde{E}_t}\bigr)}\right].
\tag{8}
$$

Las condiciones de contacto de tipo Robin para $\phi_n$ y $\phi_p$ son (la condición de Dirichlet de $\phi$ se cumple por construcción en la Ec. 3 y no aparece en la pérdida; $\tilde{n}_{\text{eq}}, \tilde{p}_{\text{eq}}$ son las densidades de equilibrio por la Ec. 4 con $\phi_n = \phi_p = 0$):

$$
\begin{aligned}
\mathcal{B}_{n,0} &= \tilde{J}_n(0) - \tilde{S}_{n,0}\bigl(\tilde{n}(0) - \tilde{n}_{\text{eq}}(0)\bigr) = 0, & \mathcal{B}_{p,0} &= \tilde{J}_p(0) + \tilde{S}_{p,0}\bigl(\tilde{p}(0) - \tilde{p}_{\text{eq}}(0)\bigr) = 0, \\
\mathcal{B}_{n,1} &= \tilde{J}_n(1) + \tilde{S}_{n,1}\bigl(\tilde{n}(1) - \tilde{n}_{\text{eq}}(1)\bigr) = 0, & \mathcal{B}_{p,1} &= \tilde{J}_p(1) - \tilde{S}_{p,1}\bigl(\tilde{p}(1) - \tilde{p}_{\text{eq}}(1)\bigr) = 0.
\end{aligned}
\tag{9}
$$

## 4. Pérdida con residuos relativos por nodo

Sea $\mathcal{I} = \{\text{Poisson}, n, p, \text{BCn}, \text{BCp}\}$ el conjunto de residuos de la pérdida: $\mathcal{R}_{\text{Poisson}}$ de la Ec. 5, $\mathcal{R}_n$ y $\mathcal{R}_p$ de la Ec. 7, y los residuos de contorno de la Ec. 9 agrupados por portador en $\mathcal{R}_{\text{BCn}}$ y $\mathcal{R}_{\text{BCp}}$. Sea $T_{iq}(\hat{x})$ el sumando $q$ del residuo $\mathcal{R}_i$ evaluado en el nodo $\hat{x}$, entendiendo por sumandos los términos con signo de $\mathcal{R}_i$ una vez expandido todo paréntesis de las Ecs. 5, 7 y 9 (en Poisson, el término de flujo, $\tilde{n}$, $\tilde{p}$ y $\tilde{N}_{\text{dop}}$ por separado; en cada continuidad, el término de corriente, $\tilde{G}_{\text{LDS}}$ y $\tilde{R}_{\text{total}}$ por separado; en cada contorno, el flujo y los dos términos de densidad por separado). La revisión anterior normalizaba cada término por una sola escala global $\sigma_i^2$, la media sobre nodos, dispositivos y voltajes del cuadrado de la suma de sumandos. Con esa escala, medida en $\sigma_n^2 = 1.70 \times 10^{-22}$ frente a $\sigma_{\text{Poisson}}^2 = 2.52 \times 10^{-3}$, la continuidad de $n$ tomó entre el 97 % y el 100 % de la norma del gradiente en todas las corridas y Poisson no recibió gradiente alguno. La causa es interna al término y no entre términos: $\tilde{n}$ varía unos quince órdenes de magnitud dentro de un mismo dispositivo, de modo que una escala global queda fijada por los nodos donde el residuo es diminuto y amplifica cualquier error en los nodos donde es grande. Por eso la escala se lleva de global a puntual: cada residuo se divide, nodo a nodo, por la suma de los valores absolutos de sus propios sumandos más un piso $\varepsilon_i$ (Ec. 10), y la pérdida es la media del cuadrado del residuo relativo (Ec. 11):

$$
\hat{\mathcal{R}}_i(\hat{x};\theta) = \frac{\mathcal{R}_i(\hat{x};\theta)}{\sum_q \bigl|T_{iq}(\hat{x};\theta)\bigr| + \varepsilon_i}, \qquad \mathcal{R}_i = \sum_q T_{iq}, \qquad \varepsilon_i = \sigma_i, \qquad i \in \mathcal{I}.
\tag{10}
$$

$$
\mathcal{L}_i(\theta) = \bigl\langle \hat{\mathcal{R}}_i^{2} \bigr\rangle_{\theta}, \qquad \rho_i = \bigl\langle \hat{\mathcal{R}}_i^{2} \bigr\rangle_{\text{ref}}, \qquad \mathcal{L}(\theta; \boldsymbol{\lambda}) = \sum_{i \in \mathcal{I}} \lambda_i\,\mathcal{L}_i(\theta).
\tag{11}
$$

El residuo relativo satisface $|\hat{\mathcal{R}}_i| < 1$ en todo nodo, con lo que los nodos de la zona $p$ y los de la zona $n$ pesan por igual en la continuidad de cada portador. El piso $\varepsilon_i$ no es arbitrario: es la raíz de la escala global $\sigma_i^2$ medida en la revisión anterior sobre los perfiles de $\partial\text{PV}$ (E1A, semilla 0), de modo que un nodo donde todos los sumandos están por debajo de la escala típica del término no aporta un cociente $0/0$ sino un residuo relativo que tiende a cero con el residuo absoluto. $\rho_i$ es el valor que alcanza la solución de referencia de $\partial\text{PV}$ con el residuo relativo, y se usa solo como piso de comparación; se mide con el operador discreto de $\partial\text{PV}$ (corrientes de interfaz de Scharfetter-Gummel) y la conclusión se enuncia solo para ese operador.

| Término $i$ | $\sigma_i^2$ (r03, escala global) | $\varepsilon_i = \sigma_i$ |
|---|---|---|
| Poisson | $2.52 \times 10^{-3}$ | $5.02 \times 10^{-2}$ |
| $\text{BCn}$ | $0.204$ | $0.452$ |
| $\text{BCp}$ | $0.334$ | $0.578$ |
| $n$ | $1.70 \times 10^{-22}$ | $1.30 \times 10^{-11}$ |
| $p$ | $1.70 \times 10^{-22}$ | $1.30 \times 10^{-11}$ |

## 5. Optimización de los pesos

Los pesos $\lambda_i$ de la Ec. 11 no se fijan a mano. Se sigue el recocido de la tasa de aprendizaje de wang2020 en su forma original: la referencia es el término de mayor gradiente en la iteración, no un término fijado de antemano, porque en las corridas de la revisión anterior el término fijado (Poisson) tenía gradiente nulo y los contactos, satisfechos casi desde el inicio, tenían gradiente medio que tendía a cero; el cociente creció hasta $10^{21}$ sin techo. Por eso el cociente lleva un piso $\varepsilon_g$ en el denominador y se acota al intervalo $[\lambda_{\min}, \lambda_{\max}]$ (Ec. 12), y cada peso se actualiza con un promedio móvil de coeficiente $\alpha_\lambda$ (Ec. 13); la barra indica la media sobre las componentes de $\theta$:

$$
\hat{\lambda}_i = \operatorname{clip}\!\left( \frac{\max_{j \in \mathcal{I}} \max_{\theta} \bigl|\nabla_{\theta} \mathcal{L}_j(\theta_k)\bigr|}{\overline{\bigl|\nabla_{\theta} \mathcal{L}_i(\theta_k)\bigr|} + \varepsilon_g},\; \lambda_{\min},\; \lambda_{\max} \right), \qquad i \in \mathcal{I}.
\tag{12}
$$

$$
\lambda_i \leftarrow (1 - \alpha_\lambda)\,\lambda_i + \alpha_\lambda\,\hat{\lambda}_i.
\tag{13}
$$

Un término cuyo gradiente medio es menor que $\varepsilon_g$ recibe a lo sumo $\lambda_{\max}$; un término que ya domina recibe $\lambda_{\min}$ o uno. Los valores de $\varepsilon_g$, $\lambda_{\min}$, $\lambda_{\max}$ y $\alpha_\lambda$ se declaran en el protocolo experimental. La optimización bayesiana de los pesos en un lazo externo, como en zhang2025-bo-sa-pinns, deja de ser una comparación del núcleo: en la revisión anterior cada unidad costó 9.6 h de GPU y no se completó; queda como experimento opcional. Un método cuasi-Newton exige una función objetivo fija mientras acumula su memoria; por eso $\lambda$ solo se actualiza entre bloques de iteraciones, nunca dentro de uno, y la memoria del método se reinicia en cada actualización.

## 6. Optimizador de segundo orden

El optimizador principal es L-BFGS, un método cuasi-Newton de memoria limitada: la actualización usa una aproximación $\mathbf{H}_k$ de la inversa del hessiano que satisface la condición secante con los últimos $m$ pares de pasos y diferencias de gradiente (Ecs. 14 y 15):

$$
\theta_{k+1} = \theta_k - a_k\,\mathbf{H}_k\,\nabla_{\theta} \mathcal{L}(\theta_k;\boldsymbol{\lambda}).
\tag{14}
$$

$$
\mathbf{H}_{k+1}\,\mathbf{y}_k = \mathbf{s}_k, \qquad \mathbf{s}_k = \theta_{k+1} - \theta_k, \qquad \mathbf{y}_k = \nabla_{\theta} \mathcal{L}(\theta_{k+1};\boldsymbol{\lambda}) - \nabla_{\theta} \mathcal{L}(\theta_k;\boldsymbol{\lambda}).
\tag{15}
$$

Se asume que la divergencia observada con L-BFGS se debió al mal condicionamiento de la pérdida sin normalizar, que la normalización por $\sigma_i^2$ de la Ec. 11 corrige. Se compara siempre con SOAP, el precondicionador de segundo orden de ragan2026 para residuos cuyos gradientes compiten. Para una matriz de pesos $\mathbf{W} \in \mathbb{R}^{m \times n}$ con gradiente $\mathbf{G}_W$, mantiene las dos matrices de correlación (Ec. 16) y actualiza en su base propia con los momentos de Adam sesgo-corregidos $\hat{\mathbf{m}}'$ y $\hat{\mathbf{v}}'$ (Ec. 17), donde $\mathbf{Q}_L, \mathbf{Q}_R$ son las matrices de vectores propios de $\mathbf{P}_L, \mathbf{P}_R$:

$$
\mathbf{P}_L = \mathbb{E}\bigl[\mathbf{G}_W\mathbf{G}_W^{\top}\bigr] \in \mathbb{R}^{m \times m}, \qquad \mathbf{P}_R = \mathbb{E}\bigl[\mathbf{G}_W^{\top}\mathbf{G}_W\bigr] \in \mathbb{R}^{n \times n}.
\tag{16}
$$

$$
\mathbf{G}_W' = \mathbf{Q}_L^{\top}\,\mathbf{G}_W\,\mathbf{Q}_R, \qquad \Delta\mathbf{W} = -\eta\,\mathbf{Q}_L\,\frac{\hat{\mathbf{m}}'}{\sqrt{\hat{\mathbf{v}}' + \epsilon_{\text{s}}}}\,\mathbf{Q}_R^{\top}.
\tag{17}
$$

Las dos ecuaciones anteriores suponen que el gradiente de la Ec. 14 y la diferencia $\mathbf{y}_k$ de la Ec. 15 se evalúan sobre la misma función objetivo en $\theta_k$ y $\theta_{k+1}$. En la revisión anterior cada bloque muestreaba un subconjunto de dispositivos y nodos por limitación de memoria, de modo que la condición secante se evaluaba sobre dos objetivos distintos y la curvatura medida ($\text{tr}\,\mathbf{H}/\lambda_{\max}$ en torno a $2 \times 10^{5}$) mezclaba el mal condicionamiento con el ruido de muestreo. El régimen de entrenamiento de esta revisión es de lote completo en doble precisión: el gradiente de cada iteración se evalúa sobre todos los dispositivos de entrenamiento, todos sus nodos y todos los voltajes de la etapa, y la condición secante de la Ec. 15 se satisface sobre un objetivo fijo. El conjunto completo (4096 dispositivos, 500 a 720 nodos, el barrido de voltaje de $\partial\text{PV}$) y las derivadas de segundo orden de la Ec. 5 por diferenciación automática caben en la memoria de un acelerador de 80 GB; el protocolo declara el acelerador y la memoria que el régimen exige.

## 7. Alcances y descartes

No se usan la ponderación BRDR de chen2024 ni las variantes de Fourier, que en los resultados propios dieron 18.4 % a 19.18 % o divergieron, ni la fase previa de ajuste solo con datos, que colapsó a 19.18 %. De la revisión anterior se conservan el arranque en equilibrio ($\phi_n = \phi_p = 0$, $\phi$ lineal entre sus valores de contacto), que eliminó toda divergencia en las 35 unidades completadas, y la normalización por término, que redujo el error de PCE de más de $10^{5}$ % sin normalizar a entre 75 % y 80 %; se descarta la escala global $\sigma_i^2$ como normalizador, sustituida por el residuo relativo por nodo de la Sección 4, y se descarta el peso de referencia fijo en Poisson, sustituido por la Ec. 12. Las dos arquitecturas de la propuesta anterior se mantienen sin cambio: ninguna medición de la revisión anterior señala a la red como cuello de botella, y cambiarla junto con la pérdida impediría atribuir el resultado. La comparación a evaluar en el protocolo es L-BFGS frente a SOAP, cada uno con los pesos de la Sección 5, con las dos arquitecturas y en el régimen de lote completo de la Sección 6.

El grafo de esta propuesta sobre el cielo SOTA está en research-concept-entrenamiento-por-etapas-de-una-pinn-no-lineal-para-el-model-r04.graph.html.

## Paper Guide Reference

- guidance/paper-guide/wang2020-gradient-pathologies/wang2020-gradient-pathologies.md
- guidance/paper-guide/ko2024-vs-pinn/ko2024-vs-pinn.md
- guidance/paper-guide/chen2024-brdr-self-adaptive-weights/chen2024-brdr-self-adaptive-weights.md
- guidance/paper-guide/pankaczy2026-stiff-pnp-benchmark-arxiv/pankaczy2026-stiff-pnp-benchmark-arxiv.md
- guidance/paper-guide/ragan2026-pinn-drift-diffusion/ragan2026-pinn-drift-diffusion.md
- guidance/paper-guide/mann2021-dpv/mann2021-dpv.md
- guidance/reference-papers/zhang2025-bo-sa-pinns/zhang2025-bo-sa-pinns.md

