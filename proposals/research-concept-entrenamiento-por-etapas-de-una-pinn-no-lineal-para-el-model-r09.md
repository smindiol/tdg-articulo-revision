<!-- proposal-workspace:artifact:v1 -->
# Entrenamiento por etapas de una PINN no lineal para el modelado directo de celdas solares de película delgada con el sistema acoplado de Poisson y deriva-difusión

## 1. Alcance y premisas

Esta revisión trata únicamente el problema directo de una celda solar de película delgada con el sistema acoplado de Poisson y deriva-difusión sobre el conjunto $\partial\text{PV}$; el problema inverso queda fuera. Se asumen como premisas los resultados propios del autor, obtenidos con una sola semilla sobre 400 dispositivos (320 de entrenamiento) y tomados tal cual de `handoff/resultados-TDG`: (i) los términos de la pérdida difieren en unos 21 órdenes de magnitud en su escala $\sigma^2$ (Sección 4), de modo que un solo término domina el gradiente al inicio; (ii) el piso de discretización de $\partial\text{PV}$ es mucho menor que esa escala en todas las componentes, por lo que el límite del entrenamiento es el desbalance entre términos y no el error de la referencia; (iii) con pesos fijos y simples, solo una variante aprendió (entre 2.85 % y 9.59 % de error de PCE de validación según los pesos) y el resto colapsó a 19.18 % o divergió; (iv) L-BFGS aplicado a esa pérdida sin normalizar divergió, y se asume que por mal condicionamiento desde el inicio. Por eso los pesos $\lambda$ no pueden ser constantes elegidos a mano: se optimizan, y el método de segundo orden forma parte de la receta.

Las corridas de la revisión anterior en Kaggle (E1, E2, E4 y E5; arquitecturas A y B; 5 semillas; resultados en `implementations/pinn-solar-staged/Staged-PINN-Solar/Results`) añaden cuatro premisas medidas: (v) con solo L-BFGS desde el arranque en equilibrio y $\lambda_i = 1$, la pérdida de la primera etapa bajó de 0.142 a 0.137 en 500 iteraciones y el error de PCE quedó entre 72 % y 80 % con cualquier normalización; (vi) el residuo relativo por nodo de la Sección 4 no eliminó por sí solo la dominancia: un único término siguió tomando entre 0.89 y 0.94 de la norma del gradiente al inicio; (vii) la actualización de $\lambda$ por estadísticas de gradiente durante el entrenamiento llevó los pesos hasta $10^{23}$ y el error de PCE a entre 93 % y 100 %; (viii) la búsqueda bayesiana de $\lambda$ dio el menor error medido (65.5 %), pero cada ensayo costó cerca de una hora de GPU y el objetivo fue casi insensible a $\lambda$, porque el entrenamiento interno no salía del arranque. Esta revisión cambia, por eso, cómo se entrena y no qué se resuelve: un pre-entrenamiento con datos, un término de datos en la pérdida, pesos elegidos antes de entrenar y fijos durante todo el entrenamiento, y Adam antes de L-BFGS.

El entrenamiento final de r08 (5 semillas, 24 etapas, sin divergencias) añade dos premisas medidas sobre los 409 dispositivos de prueba. (ix) Las medianas del error de PCE quedaron entre 3.42 % y 4.21 %, iguales a las de r05 dentro de la variación entre semillas, pero el error no se reparte entre los dispositivos: en E1A queda entre 2.1 % y 2.9 %, y dentro de E1B crece con el espesor de la capa $n$ (correlación de Spearman $+0.85$), de 3 % con $L_n < 1\,\mu\text{m}$ a 83 % con $L_n > 2.5\,\mu\text{m}$. (x) El 97 % de los dispositivos con error mayor que 20 % tiene al menos una etapa con $|J(V_j;\theta) - J^{\partial\text{PV}}(V_j)| > 0.2\,J_{\text{sc}}^{\partial\text{PV}}$, y esas etapas se concentran en $V \le 0.1$ V y entre 0.95 V y 1.05 V; una sola etapa que cruza cero corta el barrido y lleva la PCE estimada a casi cero. Los potenciales de esos dispositivos no se ven peores que los de los demás, de modo que el error no está en la escala de los campos sino en cómo la Ec. 20 lo amplifica (Sección 4).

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

La corriente terminal se evalúa por la identidad que resulta de integrar la Ec. 7 sobre $[0,1]$. Como $\tilde{J}_n + \tilde{J}_p$ es constante ($\mathcal{R}_J = 0$), la corriente total es $\tilde{J}_n(0) + \tilde{J}_p(0)$; la primera línea de la Ec. 7 integrada da $\delta\bigl(\tilde{J}_n(1) - \tilde{J}_n(0)\bigr) = -\int_0^1 \bigl(\tilde{G}_{\text{LDS}} - \tilde{R}_{\text{total}}\bigr)\,d\hat{x}$, y la Ec. 9 fija $\tilde{J}_n(1)$ y $\tilde{J}_p(0)$ por los valores de contacto:

$$
J^{\text{GR}}(V;\theta) = J_0 \left[ \frac{1}{\delta} \int_0^1 \bigl(\tilde{G}_{\text{LDS}}(\hat{x}) - \tilde{R}_{\text{total}}(\hat{x})\bigr)\,d\hat{x} - \tilde{S}_{n,1}\bigl(\tilde{n}(1) - \tilde{n}_{\text{eq}}(1)\bigr) - \tilde{S}_{p,0}\bigl(\tilde{p}(0) - \tilde{p}_{\text{eq}}(0)\bigr) \right].
\tag{20}
$$

Para una solución exacta de las Ecs. 5 a 9, la Ec. 20 coincide con $J_0\bigl(\tilde{J}_n + \tilde{J}_p\bigr)$ en cualquier punto; para una red que no las cumple exactamente, las dos difieren en la integral del residuo de continuidad. La diferencia está en el condicionamiento. La Ec. 20 no contiene derivadas, y por la Ec. 4 se tiene $\tilde{n}\tilde{p} = \tilde{n}_i^2 \exp(\phi_n - \phi_p)$, de modo que un error $\epsilon$ en $\phi_n - \phi_p$ cambia $\tilde{R}_{\text{total}}$ en un factor relativo de orden $\epsilon$. La media espacial de las corrientes de la Ec. 6, en cambio, multiplica el error de $\partial_{\hat{x}}\phi_n$ por $\tilde{n}$, que del lado donador es del orden de $\tilde{N}_{\text{dop}}$ mientras la derivada exacta es casi nula. La Ec. 20 también se degrada cerca de $V_{oc}$, donde $\int \tilde{R}_{\text{total}}$ se acerca a $\int \tilde{G}_{\text{LDS}}$ y la diferencia de dos cantidades parecidas vuelve a amplificar el error relativo. Sobre los potenciales de $\partial\text{PV}$, la Ec. 20 reproduce la corriente almacenada con un error mediano de $3.4 \times 10^{-3}\,J_{\text{sc}}$, el piso de discretización de la malla. Sobre las redes finales de r05, evaluadas en los 409 dispositivos de prueba, el error relativo de PCE pasa de una mediana de 100 % con la media de la Ec. 6 a medianas de 4.70 %, 4.33 %, 5.95 %, 3.32 % y 3.55 % con la Ec. 20 en las semillas 0 a 4, con entre el 67 % y el 72 % de los dispositivos por debajo del 10 %. La corriente terminal de la red, en la Ec. 13 y en la PCE del entrenamiento final, es la de la Ec. 20.

## 4. Pérdida con residuos relativos por nodo

Sea $\mathcal{I} = \{\text{Poisson}, n, p, \text{BCn}, \text{BCp}\}$ el conjunto de residuos de la pérdida: $\mathcal{R}_{\text{Poisson}}$ de la Ec. 5, $\mathcal{R}_n$ y $\mathcal{R}_p$ de la Ec. 7, y los residuos de contorno de la Ec. 9 agrupados por portador en $\mathcal{R}_{\text{BCn}}$ y $\mathcal{R}_{\text{BCp}}$. Sea $T_{iq}(\hat{x})$ el sumando $q$ del residuo $\mathcal{R}_i$ evaluado en el nodo $\hat{x}$, entendiendo por sumandos los términos con signo de $\mathcal{R}_i$ una vez expandido todo paréntesis de las Ecs. 5, 7 y 9 (en Poisson, el término de flujo, $\tilde{n}$, $\tilde{p}$ y $\tilde{N}_{\text{dop}}$ por separado; en cada continuidad, el término de corriente, $\tilde{G}_{\text{LDS}}$ y $\tilde{R}_{\text{total}}$ por separado; en cada contorno, el flujo y los dos términos de densidad por separado). La revisión anterior normalizaba cada término por una sola escala global $\sigma_i^2$, la media sobre nodos, dispositivos y voltajes del cuadrado de la suma de sumandos. Con esa escala, medida en $\sigma_n^2 = 1.70 \times 10^{-22}$ frente a $\sigma_{\text{Poisson}}^2 = 2.52 \times 10^{-3}$, la continuidad de $n$ tomó entre el 97 % y el 100 % de la norma del gradiente en todas las corridas y Poisson no recibió gradiente alguno. La causa es interna al término y no entre términos: $\tilde{n}$ varía unos quince órdenes de magnitud dentro de un mismo dispositivo, de modo que una escala global queda fijada por los nodos donde el residuo es diminuto y amplifica cualquier error en los nodos donde es grande. Por eso la escala se lleva de global a puntual: cada residuo se divide, nodo a nodo, por la suma de los valores absolutos de sus propios sumandos más un piso $\varepsilon_i$ (Ec. 10), y la pérdida es la media del cuadrado del residuo relativo, más el término de datos de la Ec. 18 (Ec. 11):

$$
\hat{\mathcal{R}}_i(\hat{x};\theta) = \frac{\mathcal{R}_i(\hat{x};\theta)}{\sum_q \bigl|T_{iq}(\hat{x};\theta)\bigr| + \varepsilon_i}, \qquad \mathcal{R}_i = \sum_q T_{iq}, \qquad \varepsilon_i = \sigma_i, \qquad i \in \mathcal{I}.
\tag{10}
$$

$$
\mathcal{L}_i(\theta) = \bigl\langle \hat{\mathcal{R}}_i^{2} \bigr\rangle_{\theta}, \qquad \rho_i = \bigl\langle \hat{\mathcal{R}}_i^{2} \bigr\rangle_{\text{ref}}, \qquad \mathcal{L}(\theta; \boldsymbol{\lambda}) = \sum_{i \in \mathcal{I}} \lambda_i\,\mathcal{L}_i(\theta) + \lambda_{\text{data}}\,\mathcal{L}_{\text{data}}(\theta).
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

El término de datos mide la distancia entre las salidas de la red y las de $\partial\text{PV}$ en los dispositivos de entrenamiento $\mathcal{D}_{\text{tr}}$, en la etapa de voltaje $V_j$ que se entrena, con cada salida dividida por la amplitud de su propia construcción en la Ec. 3, de modo que los tres sumandos son adimensionales y del mismo orden; se mide sobre las salidas físicas y no sobre $\hat{u}_{\phi}$, cuya inversión por la Ec. 3 es singular en los contactos:

$$
\mathcal{L}_{\text{data}}(\theta) = \left\langle \left(\frac{\phi - \phi^{\partial\text{PV}}}{D_{\phi}}\right)^{2} + \sum_{k \in \{\phi_n, \phi_p\}} \left(\frac{Y_k - Y_k^{\partial\text{PV}}}{Y_k^{\max} - Y_k^{\min}}\right)^{2} \right\rangle_{\mathcal{D}_{\text{tr}},\,V_j}, \qquad \mathcal{I}' = \mathcal{I} \cup \{\text{data}\}.
\tag{18}
$$

La normalización por residuo relativo se mantiene, porque sin normalizar el error de PCE superó $10^{5}$ %, pero la premisa (vi) muestra que no basta para equilibrar los términos: ese equilibrio lo fijan los pesos de la Sección 5 sobre $\mathcal{I}'$.

Ningún término de la Ec. 11 mide el error de la corriente con el peso con que entra en la PCE. Sea $\tilde{R}_{\theta} = \tilde{R}_{\text{total}}\,(1 + r)$ la recombinación de la red, con $r(\hat{x})$ su error relativo local; si $\tilde{n}\tilde{p} \gg \tilde{n}_i^2$, la Ec. 4 da $r \approx e^{\epsilon} - 1$ con $\epsilon$ el error de $\phi_n - \phi_p$. Despreciando el cambio de los términos de contacto, la Ec. 20 da

$$
\frac{J(V;\theta) - J(V)}{J(V)} = -\,\kappa\,\langle r \rangle_{R}, \qquad \kappa = \frac{\int_0^1 \tilde{R}_{\text{total}}\,d\hat{x}}{\left| \int_0^1 \bigl(\tilde{G}_{\text{LDS}} - \tilde{R}_{\text{total}}\bigr)\,d\hat{x} \right|}, \qquad \langle r \rangle_{R} = \frac{\int_0^1 \tilde{R}_{\text{total}}\,r\,d\hat{x}}{\int_0^1 \tilde{R}_{\text{total}}\,d\hat{x}}.
\tag{22}
$$

$\kappa$ es el número de condición de la identidad G−R: cuánta recombinación se resta de la generación para obtener la corriente. Medido sobre los potenciales de $\partial\text{PV}$, sin la red, su mediana es 0.12 hasta 0.8 V y entre 1.5 y 1.7 a partir de 1.0 V, y a $V = 0$ crece con el espesor de la capa $n$, de 0.07 con $L_n < 1\,\mu\text{m}$ a 1.1 con $L_n > 2.5\,\mu\text{m}$. Sobre las redes finales de r08, la fracción de etapas con error de corriente mayor que $0.2\,J_{\text{sc}}$ es 0.3 % con $\kappa < 0.13$, 4.8 % con $0.13 \le \kappa < 0.47$, 27 % con $0.47 \le \kappa < 1.2$ y 47 % con $\kappa \ge 1.2$ (correlación de Spearman 0.63). La Ec. 22 explica así las dos regularidades de la premisa (x): una capa $n$ gruesa recombina más, y cerca de $V_{oc}$ la recombinación se acerca a la generación. La Ec. 18 pesa los nodos por igual y divide cada salida por una amplitud del orden de 200 unidades térmicas, de modo que un error $\epsilon = 2$, que multiplica $\tilde{R}_{\text{total}}$ por $e^{2}$, aporta del orden de $10^{-4}$; la Ec. 10 divide cada nodo por la suma de sus sumandos y quita peso, a propósito, a los nodos donde $\tilde{R}_{\text{total}}$ es grande, que son los que dominan la Ec. 22. Por eso se añade a la pérdida el error de la corriente de la Ec. 20, normalizado por la corriente de cortocircuito, sobre un subconjunto $\mathcal{D}_J \subset \mathcal{D}_{\text{tr}}$ de dispositivos de entrenamiento evaluados en su malla completa:

$$
\mathcal{L}_J(\theta) = \left\langle \left( \frac{J^{\text{GR}}(V_j;\theta) - J^{\partial\text{PV}}(V_j)}{J_{\text{sc}}^{\partial\text{PV}}} \right)^{2} \right\rangle_{\mathcal{D}_J,\,V_j}, \qquad \mathcal{I}'' = \mathcal{I}' \cup \{J\}, \qquad \mathcal{L}(\theta; \boldsymbol{\lambda}) = \sum_{i \in \mathcal{I}''} \lambda_i\,\mathcal{L}_i(\theta).
\tag{23}
$$

Por la Ec. 22, $\mathcal{L}_J$ pesa el error de la recombinación por $\kappa^2$, y su gradiente, $2\,\Delta J\,J_{\text{sc}}^{-2}\,\nabla_{\theta} J^{\text{GR}}$, pasa por $\tilde{R}_{\text{total}}(\phi, \phi_n, \phi_p)$ y por los términos de contacto, sin derivadas espaciales; una etapa que cruza cero aporta un valor del orden de la unidad, varios órdenes por encima del resto de la pérdida. $\mathcal{L}_J$ no introduce información nueva: $J^{\partial\text{PV}}$ es función de los mismos perfiles de $\partial\text{PV}$ que ya usa la Ec. 18 en $\mathcal{D}_{\text{tr}}$, y solo cambia la distancia con que se miden, alineándola con la de la PCE. Un solo escalar por dispositivo y etapa fija un momento de $r$ y no su forma, de modo que la red podría acertar la corriente con los campos mal; por eso se conservan los términos de física y de datos, y el error de campo de la Ec. 18 en prueba se reporta junto con la PCE. Si el mecanismo de la Ec. 22 es el correcto, la mejora debe concentrarse en las etapas con $\kappa$ alto y dejar casi igual las de $\kappa$ bajo.

## 5. Optimización de los pesos

Los pesos $\lambda_i$ de la Ec. 11, ahora sobre $\mathcal{I}'$, no se fijan a mano ni se actualizan durante el entrenamiento. Las dos alternativas de la revisión anterior se midieron (premisas (vii) y (viii)): la actualización por estadísticas de gradiente durante el entrenamiento, el recocido de wang2020 sin techo, empeoró el error respecto de $\lambda_i = 1$; la optimización bayesiana en un lazo externo encontró el mejor error medido, pero con un entrenamiento interno estancado y caro. Esta revisión toma de cada una lo que funcionó. Primero, el cociente de gradientes de wang2020 se evalúa una sola vez, en la red pre-entrenada $\theta_{\text{pre}}$ de la Sección 6, para fijar el centro $\lambda_i^{0}$ del espacio de búsqueda (Ec. 12): la referencia es el término de mayor gradiente, el piso $\varepsilon_g$ evita el cociente sin techo y la cota $[\lambda_{\min}, \lambda_{\max}]$ lo acota; la barra indica la media sobre las componentes de $\theta$. Segundo, un lazo externo de optimización bayesiana (Optuna, muestreador TPE con semilla fija) elige $\boldsymbol{\lambda}^{*}$ en una caja de semiancho $b$ décadas alrededor de ese centro, minimizando el error de validación de la corriente terminal tras $T$ pasos de Adam (Ec. 19) por etapa desde las redes finales $\theta_{\text{prev}}$ del entrenamiento final de r05 (Ec. 13):

$$
\lambda_i^{0} = \operatorname{clip}\!\left( \frac{\max_{j \in \mathcal{I}'} \max_{\theta} \bigl|\nabla_{\theta} \mathcal{L}_j(\theta_{\text{pre}})\bigr|}{\overline{\bigl|\nabla_{\theta} \mathcal{L}_i(\theta_{\text{pre}})\bigr|} + \varepsilon_g},\; \lambda_{\min},\; \lambda_{\max} \right), \qquad i \in \mathcal{I}'.
\tag{12}
$$

$$
\begin{aligned}
\boldsymbol{\lambda}^{*} &= \arg\min_{\boldsymbol{\lambda} \in \mathcal{B}} E_{\text{val}}\bigl(\theta_T(\boldsymbol{\lambda})\bigr), \qquad \mathcal{B} = \prod_{i \in \mathcal{I}'} \bigl[10^{-b}\lambda_i^{0},\; 10^{b}\lambda_i^{0}\bigr], \\
E_{\text{val}}(\theta) &= \left\langle \left( \frac{J(V_j;\theta) - J^{\partial\text{PV}}(V_j)}{J_{\text{sc}}^{\partial\text{PV}}} \right)^{2} \right\rangle_{\mathcal{D}_{\text{val}},\, j \in \mathcal{J}_T}, \qquad J(V_j;\theta) = J^{\text{GR}}(V_j;\theta).
\end{aligned}
\tag{13}
$$

$\theta_T(\boldsymbol{\lambda})$ es la red tras $T$ pasos de Adam por etapa sobre $\mathcal{L}(\theta; \boldsymbol{\lambda})$ en la malla reducida $\mathcal{J}_T$ de etapas de voltaje, partiendo de $\theta_{\text{prev}}$, la red final de la semilla 0 en cada etapa del entrenamiento final de r05, y $\mathcal{D}_{\text{val}}$ son los dispositivos de validación. $J(V_j;\theta)$ es la corriente terminal de la red de la etapa $j$ por la Ec. 20; $J^{\partial\text{PV}}(V_j)$ es la de $\partial\text{PV}$ y $J_{\text{sc}}^{\partial\text{PV}} = J^{\partial\text{PV}}(0)$ la normaliza, de modo que $E_{\text{val}}$ es adimensional y del orden de la unidad. El criterio es la corriente y no el error de campo de la Ec. 18, que usó r05: con ese criterio el lazo bajó $\lambda_n$ y $\lambda_p$ unas dos décadas por debajo del centro, el error de campo en prueba quedó entre $10^{-4}$ y $6 \times 10^{-4}$ y aun así el error relativo de PCE fue del 100 % en las cinco semillas, porque una norma $L^2$ pequeña de los potenciales no acota su derivada y la Ec. 6 multiplica el error de $\partial_{\hat{x}}\phi_n$ por $\tilde{n}$. La revisión anterior midió la corriente del criterio con esa misma media y heredó el defecto: su mejor ensayo dejó el error de corriente entre $10^{4}$ y $10^{5}$ veces $J_{\text{sc}}$ y subió el error de campo a 0.08, por lo que su $\boldsymbol{\lambda}^{*}$ no se usa; con la Ec. 20 el criterio mide la corriente sin derivadas. Tampoco es la PCE, que exige la curva J-V completa que un ensayo corto no construye, pero la corriente de cada etapa sí está disponible y la controla: como el máximo es 1-Lipschitz en la norma del supremo, la diferencia de PCE queda acotada por $\max_V |V|\,|J(V;\theta) - J^{\partial\text{PV}}(V)| / P_{\text{in}}$, con $P_{\text{in}}$ la potencia incidente, cota que $E_{\text{val}}$, un promedio cuadrático sobre $\mathcal{J}_T$, aproxima sin garantizar. La PCE sigue siendo la métrica del entrenamiento final. Un ensayo que diverge recibe una penalización fija, y un podador de mediana corta los ensayos peores antes de terminar. Los valores de $\varepsilon_g$, $\lambda_{\min}$, $\lambda_{\max}$, $b$, $T$, la malla de etapas y el número de ensayos se declaran en el protocolo experimental. Una vez elegido, $\boldsymbol{\lambda}^{*}$ queda fijo en todas las fases del entrenamiento final: un método cuasi-Newton exige una función objetivo fija, y agregar, quitar o reescalar un término entre fases cambiaría la escala de la pérdida.

Los nodos de colocación de cada dispositivo no se muestrean de manera uniforme. Sobre las redes finales de r05, el 10 % de los nodos situados a menos de $0.05$ de la unión metalúrgica $\hat{x}_{\text{j}}$, el punto donde $\tilde{N}_{\text{dop}}$ cambia de signo, concentra entre el 51 % y el 72 % del error cuadrático de los potenciales: allí los campos varían en una escala mucho menor que la longitud del dispositivo, mientras que cerca de los contactos y en el volumen la red los aprende con pocos nodos. En cada etapa de voltaje, el lote de un dispositivo toma todos los nodos de la ventana $|\hat{x} - \hat{x}_{\text{j}}| \le w_{\text{j}}$, todos los nodos a distancia menor que $w_{\text{c}}$ de cada contacto y $k$ nodos uniformes, sin reemplazo, del resto; $w_{\text{j}}$, $w_{\text{c}}$ y $k$ se declaran en el protocolo. Con este lote, las medias de la Ec. 11 dejan de ser medias uniformes sobre $[0,1]$ y pesan más la unión, de modo que los valores de cada $\mathcal{L}_i$ en $\theta_{\text{prev}}$ suben respecto del lote uniforme sin que la red haya cambiado. Eso desplaza el centro de la Ec. 12, que se recalcula sobre el lote nuevo en $\theta_{\text{pre}}$ como $\lambda_i^{0,\text{j}}$. El estudio de la Ec. 13 no se repite: un estudio local con este lote no encontró un ensayo mejor que $\boldsymbol{\lambda}^{*}$ de r05. Se conserva el desplazamiento que el lazo bayesiano eligió respecto de su propio centro, $\lambda_i^{0}$ del lote uniforme, y se traslada al centro nuevo (Ec. 21):

$$
\lambda_i^{\text{r08}} = \lambda_i^{0,\text{j}}\,\frac{\lambda_i^{*,\text{r05}}}{\lambda_i^{0}}, \qquad i \in \mathcal{I}', \qquad \lambda_{\text{data}}^{\text{r08}} = 1.
\tag{21}
$$

En escala logarítmica, la Ec. 21 mantiene $\log_{10}\lambda_i - \log_{10}\lambda_i^{\text{centro}}$ igual al elegido por el estudio y solo mueve el centro. Se asume que ese desplazamiento depende de la red y del criterio de la Ec. 13, que no cambian, y no de la distribución de nodos, que sí cambia; si la distribución también lo moviera, la Ec. 21 sería una aproximación de primer orden y no el óptimo del estudio. El entrenamiento final usa $\boldsymbol{\lambda}^{\text{r08}}$ fijo en todas sus fases, con la misma justificación que $\boldsymbol{\lambda}^{*}$.

El peso del término de corriente se fija con la misma regla de centro de la Ec. 12, evaluada una sola vez en las redes finales de r08, $\theta_{\text{prev}}^{\text{r08}}$, sobre el conjunto ampliado $\mathcal{I}''$; los demás pesos conservan los valores de la Ec. 21 y no se abre un estudio bayesiano nuevo, porque r08 mostró que mover los pesos no cambia el error:

$$
\lambda_J^{\text{r09}} = \operatorname{clip}\!\left( \frac{\max_{j \in \mathcal{I}''} \max_{\theta} \bigl|\nabla_{\theta} \mathcal{L}_j(\theta_{\text{prev}}^{\text{r08}})\bigr|}{\overline{\bigl|\nabla_{\theta} \mathcal{L}_J(\theta_{\text{prev}}^{\text{r08}})\bigr|} + \varepsilon_g},\; \lambda_{\min},\; \lambda_{\max} \right), \qquad \lambda_i^{\text{r09}} = \lambda_i^{\text{r08}},\quad i \in \mathcal{I}'.
\tag{24}
$$

$\boldsymbol{\lambda}^{\text{r09}}$ queda fijo en todas las fases del entrenamiento final, con la misma justificación que $\boldsymbol{\lambda}^{*}$.

## 6. Pre-entrenamiento, Adam y optimizador de segundo orden

El entrenamiento recorre las etapas de voltaje en continuación: en la etapa $j$ el voltaje es $V_j$ y la red se inicializa con la de la etapa $j-1$; la de la etapa $0$ parte del arranque en equilibrio. La red no recibe el voltaje como entrada (Ec. 3), de modo que la curva J-V se arma con una red por etapa. Según la premisa (v), L-BFGS desde ese arranque da pasos mínimos lejos de la cuenca. Por eso la receta tiene tres fases. La primera es un pre-entrenamiento con datos: en cada etapa se minimiza $\mathcal{L}_{\text{data}}$ de la Ec. 18 con Adam, recorriendo todo el barrido de voltaje para que ninguna etapa arranque lejos de su solución; el resultado es $\theta_{\text{pre}}$, una red por etapa. La segunda y la tercera forman el entrenamiento final: en cada etapa, desde la red final $\theta_{\text{prev}}^{\text{r08}}$ de esa etapa y de la misma semilla en el entrenamiento final de r08, primero Adam (Ec. 19) y después L-BFGS (Ecs. 14 y 15), ambos sobre la misma pérdida $\mathcal{L}(\theta; \boldsymbol{\lambda}^{\text{r09}})$ de la Ec. 23 con los pesos de la Ec. 24, el lote concentrado en la unión de la Sección 5 y, para $\mathcal{L}_J$, el subconjunto $\mathcal{D}_J$ en su malla completa. Se pasa de Adam a L-BFGS cuando la mejora relativa de la pérdida en una ventana de pasos cae por debajo de un umbral $\tau$ que el protocolo declara. Adam, con momentos de primer y segundo orden corregidos por sesgo, tasa $\eta_k$ y constante $\epsilon_{\text{a}}$:

$$
\begin{aligned}
\mathbf{g}_k &= \nabla_{\theta} \mathcal{L}(\theta_k; \boldsymbol{\lambda}^{*}), \qquad \mathbf{m}_{k+1} = \beta_1 \mathbf{m}_k + (1 - \beta_1)\,\mathbf{g}_k, \qquad \mathbf{v}_{k+1} = \beta_2 \mathbf{v}_k + (1 - \beta_2)\,\mathbf{g}_k^{2}, \\
\theta_{k+1} &= \theta_k - \eta_k\,\frac{\mathbf{m}_{k+1} / (1 - \beta_1^{k+1})}{\sqrt{\mathbf{v}_{k+1} / (1 - \beta_2^{k+1})} + \epsilon_{\text{a}}}.
\end{aligned}
\tag{19}
$$

El optimizador de la tercera fase es L-BFGS, un método cuasi-Newton de memoria limitada: la actualización usa una aproximación $\mathbf{H}_k$ de la inversa del hessiano que satisface la condición secante con los últimos $m$ pares de pasos y diferencias de gradiente (Ecs. 14 y 15):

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

Las Ecs. 14 y 15 suponen que el gradiente y la diferencia $\mathbf{y}_k$ se evalúan sobre la misma función objetivo en $\theta_k$ y $\theta_{k+1}$. Dentro de cada etapa, el lote de dispositivos y nodos queda fijo durante la fase de L-BFGS y los pesos $\boldsymbol{\lambda}^{*}$ no cambian, de modo que la condición secante se satisface sobre un objetivo fijo; Adam no exige esa condición. El régimen de lote completo en un acelerador de 80 GB deja de ser un requisito: el protocolo declara el acelerador, el tamaño del lote por etapa y la memoria que el régimen exige.

## 7. Alcances y descartes

No se usan la ponderación BRDR de chen2024 ni las variantes de Fourier, que en los resultados propios dieron 18.4 % a 19.18 % o divergieron. La fase de datos se reincorpora con una diferencia respecto de la que colapsó a 19.18 % en los resultados propios: aquella ajustaba solo datos y después los apagaba para entrenar solo con la física, un cambio brusco de función objetivo; aquí el término de datos forma parte de la pérdida en todas las fases del entrenamiento final, con el mismo peso $\lambda_{\text{data}}^{*}$. Se descartan la actualización de los pesos durante el entrenamiento (premisa (vii)) y el uso de L-BFGS como único optimizador desde el arranque en equilibrio (premisa (v)). De la revisión anterior se conservan el arranque en equilibrio, como inicialización del pre-entrenamiento, y la normalización por residuo relativo de la Sección 4. La arquitectura A se mantiene sin cambio; la B, que costó unas tres veces más por corrida sin menor error, queda fuera del protocolo por presupuesto. Cambiar la red junto con la forma de entrenar impediría atribuir el resultado. La comparación a evaluar en el protocolo es el entrenamiento por fases de la Sección 6, con los pesos de la Ec. 13, frente al régimen de la revisión anterior.

El grafo de esta propuesta sobre el cielo SOTA está en research-concept-entrenamiento-por-etapas-de-una-pinn-no-lineal-para-el-model-r09.graph.html.

## Paper Guide Reference

- guidance/paper-guide/wang2020-gradient-pathologies/wang2020-gradient-pathologies.md
- guidance/paper-guide/ko2024-vs-pinn/ko2024-vs-pinn.md
- guidance/paper-guide/chen2024-brdr-self-adaptive-weights/chen2024-brdr-self-adaptive-weights.md
- guidance/paper-guide/pankaczy2026-stiff-pnp-benchmark-arxiv/pankaczy2026-stiff-pnp-benchmark-arxiv.md
- guidance/paper-guide/ragan2026-pinn-drift-diffusion/ragan2026-pinn-drift-diffusion.md
- guidance/paper-guide/mann2021-dpv/mann2021-dpv.md
- guidance/reference-papers/zhang2025-bo-sa-pinns/zhang2025-bo-sa-pinns.md

