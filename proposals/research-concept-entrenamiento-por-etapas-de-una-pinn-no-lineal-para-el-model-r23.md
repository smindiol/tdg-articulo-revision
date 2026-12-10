<!-- proposal-workspace:artifact:v1 -->
# Entrenamiento por etapas de una PINN no lineal para el modelado directo de celdas solares de película delgada con el sistema acoplado de Poisson y deriva-difusión

## 1. Alcance y premisas

Esta revisión trata únicamente el problema directo de una celda solar de película delgada con el sistema acoplado de Poisson y deriva-difusión sobre el conjunto $\partial\text{PV}$; el problema inverso queda fuera. Se asumen como premisas los resultados propios del autor, obtenidos con una sola semilla sobre 400 dispositivos (320 de entrenamiento) y tomados tal cual de `handoff/resultados-TDG`: (i) los términos de la pérdida difieren en unos 21 órdenes de magnitud en su escala $\sigma^2$ (Sección 4), de modo que un solo término domina el gradiente al inicio; (ii) el piso de discretización de $\partial\text{PV}$ es mucho menor que esa escala en todas las componentes, por lo que el límite del entrenamiento es el desbalance entre términos y no el error de la referencia; (iii) con pesos fijos y simples, solo una variante aprendió (entre 2.85 % y 9.59 % de error de PCE de validación según los pesos) y el resto colapsó a 19.18 % o divergió; (iv) L-BFGS aplicado a esa pérdida sin normalizar divergió, y se asume que por mal condicionamiento desde el inicio. Por eso los pesos $\lambda$ no pueden ser constantes elegidos a mano: se optimizan, y el método de segundo orden forma parte de la receta.

Las corridas de la revisión anterior en Kaggle (E1, E2, E4 y E5; arquitecturas A y B; 5 semillas; resultados en `implementations/pinn-solar-staged/Staged-PINN-Solar/Results`) añaden cuatro premisas medidas: (v) con solo L-BFGS desde el arranque en equilibrio y $\lambda_i = 1$, la pérdida de la primera etapa bajó de 0.142 a 0.137 en 500 iteraciones y el error de PCE quedó entre 72 % y 80 % con cualquier normalización; (vi) el residuo relativo por nodo de la Sección 4 no eliminó por sí solo la dominancia: un único término siguió tomando entre 0.89 y 0.94 de la norma del gradiente al inicio; (vii) la actualización de $\lambda$ por estadísticas de gradiente durante el entrenamiento llevó los pesos hasta $10^{23}$ y el error de PCE a entre 93 % y 100 %; (viii) la búsqueda bayesiana de $\lambda$ dio el menor error medido (65.5 %), pero cada ensayo costó cerca de una hora de GPU y el objetivo fue casi insensible a $\lambda$, porque el entrenamiento interno no salía del arranque. Esta revisión cambia, por eso, cómo se entrena y no qué se resuelve: un pre-entrenamiento con datos, un término de datos en la pérdida, pesos elegidos antes de entrenar y fijos durante todo el entrenamiento, y Adam antes de L-BFGS.

El entrenamiento final de r08 (5 semillas, 24 etapas, sin divergencias) añade dos premisas medidas sobre los 409 dispositivos de prueba. (ix) Las medianas del error de PCE quedaron entre 3.42 % y 4.21 %, iguales a las de r05 dentro de la variación entre semillas, pero el error no se reparte entre los dispositivos: en E1A queda entre 2.1 % y 2.9 %, y dentro de E1B crece con el espesor de la capa $n$ (correlación de Spearman $+0.85$), de 3 % con $L_n < 1\,\mu\text{m}$ a 83 % con $L_n > 2.5\,\mu\text{m}$. (x) El 97 % de los dispositivos con error mayor que 20 % tiene al menos una etapa con $|J(V_j;\theta) - J^{\partial\text{PV}}(V_j)| > 0.2\,J_{\text{sc}}^{\partial\text{PV}}$, y esas etapas se concentran en $V \le 0.1$ V y entre 0.95 V y 1.05 V; una sola etapa que cruza cero corta el barrido y lleva la PCE estimada a casi cero. Los potenciales de esos dispositivos no se ven peores que los de los demás, de modo que el error no está en la escala de los campos sino en cómo la Ec. 20 lo amplifica (Sección 4).

Esta revisión extiende el dominio de un material a cuatro y añade dos premisas medidas sobre simulaciones nuevas de $\partial\text{PV}$. (xi) En un barrido de cribado de 900 dispositivos sobre seis materiales de la biblioteca de $\partial\text{PV}$ (`dpv-dataset/salidas/crudo/barrido150`), el $\kappa$ de la Ec. 22 a $V = 0$ quedó ordenado por el cociente $L_n / L_{\text{dif}}$ entre el espesor de la capa $n$ y la longitud de difusión de los minoritarios de esa capa, $L_{\text{dif}} = \sqrt{\mu_p V_{\text{th}} \tau}$ (correlación de Spearman 0.90). Todos los dispositivos del 10 % de mayor PCE tenían $L_n / L_{\text{dif}} \le 0.54$ y $\kappa \le 0.13$. La perovskita y el GaAs, con medianas de $\kappa$ de 5.1 y 1.3, quedaron fuera. (xii) Con esa regla se generó la base B (`dpv-dataset/base_b`). InP, CdTe y Si mantienen fijo el $E_g$ de cada material. El material genérico E1, que no representa un compuesto concreto, recorre $E_g \in [1.3, 1.7]$ eV. Todos se muestrearon por Sobol uniforme con $L_n / L_{\text{dif}} \le 0.5$ y se filtraron por $\kappa \le 0.15$ a $V = 0$, sin filtro de eficiencia. La partición balanceada tiene 2024 dispositivos: E1 700, InP 557, CdTe 500 y Si 267. Todos comparten la malla de voltaje de paso 0.05 V. El Si tiene $V_{oc} \approx 0.62$ V y entre 12 y 16 etapas; los otros tres materiales tienen entre 0.95 V y 1.09 V y entre 16 y 29 etapas. Se asume que la receta de esta revisión, entrenada desde una inicialización aleatoria y sin las redes de revisiones anteriores, alcanza un error comparable al de r09; el control desde cero de r09 con una semilla, en curso, pone a prueba esa premisa.

Esta revisión añade cuatro premisas medidas con la red M. (xiii) El entrenamiento con Adam de la red M sobre la base B completa (semillas 0 a 2) dejó medianas del error de PCE de prueba entre 1.4 % y 3.2 %, pero los residuos relativos de continuidad de $n$ y de $p$ quedaron entre 0.6 y 0.7 y el término de datos subió unas 3.6 veces durante la fase con física. Los dispositivos de los orígenes E1A y E1B, heredados de revisiones anteriores, no siguen el muestreo de la base B y cubren otra región de parámetros, de modo que la comparación con la red A sobre E1 mezclaba dos poblaciones. Por eso la base de la red M queda restringida a los 1731 dispositivos generados por el muestreo de la base B (origen dpvB2): 1384 de entrenamiento, 175 de validación y 172 de prueba.

(xiv) Sobre esa base, desde la red pre-entrenada con datos, dos diagnósticos de 500 pasos de Adam por etapa probaron si el estancamiento venía del peso relativo de los términos. En el primero, los pesos se actualizaron cada 100 pasos con la regla de cociente de gradientes de wang2020 que r12 usaba para fijar el centro del estudio bayesiano, reescalada a $\lambda_{\text{data}} = 1$ y suavizada con una media móvil exponencial de factor 0.1. En el segundo, los pesos quedaron en ese centro y cada paso proyectó los gradientes en conflicto con PCGrad. En los dos, los residuos relativos de continuidad de $n$ y de $p$ quedaron entre 0.44 y 0.58 en todas las etapas, y el término de datos subió entre 4 y 10 veces en la mayoría de ellas. El error de validación de la corriente no mejoró de forma sistemática: en la etapa 4 bajó de $4.7 \times 10^{-3}$ a $9.2 \times 10^{-4}$ con los pesos adaptativos y a $1.2 \times 10^{-3}$ con PCGrad, pero en la etapa 12 subió de $2.6 \times 10^{-3}$ a $3.3 \times 10^{-2}$ con los pesos adaptativos. PCGrad encontró entre 20 y 30 de los 42 pares de términos en conflicto en cada paso. En el centro, los pesos de $n$ y de $p$ fueron 0.042 y 0.033, los menores del conjunto: con esa regla, un peso pequeño indica que el gradiente del término ya es el mayor, no que el término esté desatendido.

(xv) La causa no es el peso sino el condicionamiento de la continuidad puntual escrita en las variables $(\phi_n, \phi_p)$. Por las Ecs. 6 y 7, un error $\eta(\hat{x})$ de $\phi_n$ cambia $\mathcal{R}_n$ en $\delta^2 \tilde{\mu}_n \bigl(\partial_{\hat{x}}\tilde{n}\,\partial_{\hat{x}}\eta + \tilde{n}\,\partial_{\hat{x}}^2 \eta\bigr)$, que para un error de amplitud $a$ y número de onda $k$ es del orden de $\delta^2 \tilde{\mu}_n \tilde{n}\, a k^2$ y, donde $n$ es mayoritario, supera en varios órdenes a $\tilde{G}_{\text{LDS}}$ y a $\tilde{R}_{\text{total}}$. Sobre los perfiles de $\partial\text{PV}$ perturbados con un error de campo cuadrático medio de $10^{-8}$, el residuo relativo puntual de r12 ya vale 0.47: satura en la fracción de nodos mayoritarios, cerca de la mitad, para todo error de campo de ese tamaño o mayor, y el pre-entrenamiento deja errores del orden de $10^{-5}$. Se midió que no lo corrigen un piso mayor en el divisor, una escala $\sigma^2$ global, una forma débil con funciones sombrero sobre subintervalos, cortes restringidos a la zona minoritaria, la supervisión de $\tilde{J}_n(\hat{x})$ con datos ni la supervisión con datos de las derivadas de los potenciales. La única expresión bien condicionada de la r12 es la integral de la Ec. 20, que no contiene derivadas.

(xvi) En los dispositivos de la base, las velocidades de recombinación de los contactos minoritarios son nulas, $\tilde{S}_{n,1} = \tilde{S}_{p,0} = 0$, y en los mayoritarios la corriente que el contacto puede extraer supera a la fotogenerada entre $6 \times 10^{4}$ y $5 \times 10^{7}$ veces. $\delta$ va de $8 \times 10^{-5}$ a $3 \times 10^{-4}$, las corrientes adimensionales de la Ec. 6 son del orden de $10^{-8}$ y la pendiente cuadrática media de $\phi_n$ y $\phi_p$ sobre los perfiles de entrenamiento es $s_K = 58.1$. Esta revisión cambia, por eso, las incógnitas de la red y la forma en que el sistema entra en la pérdida, y no el problema que se resuelve: las Ecs. 4 a 9 y 20 siguen siendo el modelo físico. La conclusión de la premisa (iv) sobre los pesos deja de valer en el sistema escalado: allí los términos tienen la misma magnitud y los pesos dejan de optimizarse (Sección 5).

**Vigencia de las ecuaciones.** El documento conserva, en el orden en que se ejecutaron, las formulaciones de cada revisión. Rigen el modelo físico, las escalas y la formulación de las Secciones 10 y 11; las demás ecuaciones son antecedentes y no describen lo que se entrena.

| Estado | Ecuaciones | Contenido |
| --- | --- | --- |
| Vigente | Ecs. 1, 2, 3, 25, 28 y 40 | Escalas de $\partial\mathrm{PV}$, normalización de entradas, $J_{\mathrm{gen}}$ y corrientes en la escala de la generación |
| Vigente | Ecs. 4 a 8 | Densidades, Poisson, transporte, continuidad y recombinación |
| Vigente | Ecs. 9 y 34 | Contactos y potenciales de equilibrio, impuestos por el decodificador |
| Vigente | Ecs. 20, 44 y 45 | Corriente terminal, su cuadratura y decodificador de corrientes |
| Vigente | Ecs. 48 y 49 | Residuos y pérdida de la Sección 11 |
| Vigente | Ec. 19 | Adam |
| Histórica | Ecs. 14 a 17 y 27 | L-BFGS, SOAP y continuación por etapas |
| Histórica | Ecs. 18, 22, 23 y 29 a 33 | Pérdidas, corriente leída en un contacto y muestreo de r03 a r13 |
| Histórica | Ecs. 35 a 39 | Decodificador, residuos y pesos de r14 |
| Histórica | Ecs. 41 a 43 | Decodificador, residuos y pérdida de r15 |
| Histórica | Ecs. 46 y 47 | Pérdida discreta de VMP22 |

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

La red multimaterial M recibe once parámetros por dispositivo, con un mismo tiempo de vida $\tau = \tau_n = \tau_p$: cuatro de diseño, que son los dopajes y los espesores de las dos capas, y siete de material. Cada uno pasa por la transformación $g_j$ de la Ec. 25 antes del min-max de la Ec. 3: logaritmo para las magnitudes que recorren órdenes de magnitud e identidad para las demás. La afinidad $\chi$, el coeficiente radiativo $B_r$ y el coeficiente de absorción $A$ de $\alpha = A\sqrt{E - E_g}$ también cambian entre materiales, pero son fijos dentro de cada uno y la red no tiene que estimarlos. $\chi$ y $B_r$ entran en las Ecs. 4 y 8 como coeficientes conocidos del dispositivo (Sección 3). $A$ llega a la pérdida dentro de la generación $\tilde{G}_{\text{LDS}}$, que es dato de $\partial\text{PV}$ nodo a nodo, adimensionalizada con la escala global $G_0$ de la Ec. 1, y entra en los residuos de las Ecs. 7 y en la corriente de la Ec. 20 sin pasar por la red.

$$
\begin{aligned}
\boldsymbol{\xi} &= \bigl(N_d,\, N_a,\, L_n,\, L_p,\, E_g,\, N_c,\, N_v,\, \varepsilon_r,\, \mu_n,\, \mu_p,\, \tau\bigr), \\
g_j(\xi_j) &= \begin{cases} \log_{10} \xi_j, & \xi_j \in \{N_d, N_a, N_c, N_v, \mu_n, \mu_p, \tau\}, \\ \xi_j, & \xi_j \in \{L_n, L_p, E_g, \varepsilon_r\}, \end{cases} \qquad g_j^{\min} = \min_{i \in \mathcal{D}_{\text{tr}}} g_j\bigl(\xi_j^{(i)}\bigr), \quad g_j^{\max} = \max_{i \in \mathcal{D}_{\text{tr}}} g_j\bigl(\xi_j^{(i)}\bigr).
\end{aligned}
\tag{25}
$$

La entrada de la red es $(\hat{x}, \hat{\boldsymbol{\xi}}) \in [0,1]^{12}$, de modo que ninguna entrada pesa más que otra por su escala. Los extremos $g_j^{\min}$ y $g_j^{\max}$ se miden solo sobre los dispositivos de entrenamiento. Un dispositivo de validación o de prueba fuera de ese rango produce $\hat{\xi}_j \notin [0,1]$, y el protocolo lo reporta en lugar de recortarlo. El material no entra como etiqueta categórica. Basta que los once parámetros identifiquen el dispositivo, y en la base B lo hacen: InP y Si difieren de los demás en $(N_c, N_v, \varepsilon_r)$, y CdTe y E1, que comparten esos tres, difieren en el cociente de movilidades, $\mu_n = \mu_p$ en E1 y $\mu_n = 8\,\mu_p$ en CdTe. Ningún par de materiales comparte un mismo $\boldsymbol{\xi}$, y E1 varía $E_g$ de forma continua, de modo que la red interpola dentro del dominio. Las velocidades de recombinación superficial $S$ y el nivel de trampa $E_t$ son iguales en toda la base y no entran.

La red de esta revisión tiene dos salidas más, las corrientes de portador escaladas $\hat{\jmath}_n$ y $\hat{\jmath}_p$. Su escala es la corriente fotogenerada del dispositivo, $J_{\text{gen}}$, que depende solo de la generación, dato de $\partial\text{PV}$, y no de la red. Con esa escala las dos salidas son del orden de la unidad: en la base, $(\tilde{J}_n + \tilde{J}_p) / J_{\text{gen}}$ va de 0.87 a 4.6, mientras que las corrientes adimensionales de la Ec. 6 son del orden de $10^{-8}$. Su construcción impone por la forma las condiciones de los contactos minoritarios, que en la base son bloqueantes (premisa (xvi)):

$$
\bar{G} = \int_0^1 \tilde{G}_{\text{LDS}}(\hat{x})\,d\hat{x}, \qquad J_{\text{gen}} = \frac{\bar{G}}{\delta}, \qquad \tilde{J}_n = J_{\text{gen}}\,\hat{\jmath}_n, \qquad \tilde{J}_p = J_{\text{gen}}\,\hat{\jmath}_p, \qquad \hat{\jmath}_n = (1 - \hat{x})\,\hat{u}_{jn}(\hat{x}, \hat{\boldsymbol{\xi}}; \theta), \qquad \hat{\jmath}_p = \hat{x}\,\hat{u}_{jp}(\hat{x}, \hat{\boldsymbol{\xi}}; \theta).
\tag{28}
$$

$\hat{u}_{jn}$ y $\hat{u}_{jp}$ son salidas lineales de la red, sin función de activación, porque las corrientes cambian de signo a lo largo del barrido de voltaje. La construcción da $\tilde{J}_n(1) = 0$ y $\tilde{J}_p(0) = 0$, que son las Ecs. 9 de los contactos minoritarios con $\tilde{S}_{n,1} = \tilde{S}_{p,0} = 0$. Si un dispositivo tuviera una de esas dos velocidades distinta de cero, la construcción no valdría y ese contacto tendría que volver a la pérdida.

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
\tilde{R}_{\text{total}}(\hat{x}) = \bigl(\tilde{n}\tilde{p} - \tilde{n}_i^2\bigr)\left[\tilde{B}_r + \tilde{C}_n\,\tilde{n} + \tilde{C}_p\,\tilde{p} + \frac{1}{\tilde{\tau}_p\bigl(\tilde{n} + \tilde{n}_i e^{\tilde{E}_t}\bigr) + \tilde{\tau}_n\bigl(\tilde{p} + \tilde{n}_i e^{-\tilde{E}_t}\bigr)}\right].
\tag{8}
$$

La recombinación suma la radiativa, la Auger y la SRH, como `dpv_discrete.recombination`. $\tilde{C}_n$ y $\tilde{C}_p$ son los coeficientes Auger de cada material, nulos en CdTe y en el genérico E1.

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

Para una solución exacta de las Ecs. 5 a 9, la Ec. 20 coincide con $J_0\bigl(\tilde{J}_n + \tilde{J}_p\bigr)$ en cualquier punto; para una red que no las cumple exactamente, las dos difieren en la integral del residuo de continuidad. La diferencia está en el condicionamiento. La Ec. 20 no contiene derivadas, y por la Ec. 4 se tiene $\tilde{n}\tilde{p} = \tilde{n}_i^2 \exp(\phi_n - \phi_p)$, de modo que un error $\epsilon$ en $\phi_n - \phi_p$ cambia $\tilde{R}_{\text{total}}$ en un factor relativo de orden $\epsilon$. La media espacial de las corrientes de la Ec. 6, en cambio, multiplica el error de $\partial_{\hat{x}}\phi_n$ por $\tilde{n}$, que del lado donador es del orden de $\tilde{N}_{\text{dop}}$ mientras la derivada exacta es casi nula. La Ec. 20 también se degrada cerca de $V_{oc}$, donde $\int \tilde{R}_{\text{total}}$ se acerca a $\int \tilde{G}_{\text{LDS}}$ y la diferencia de dos cantidades parecidas vuelve a amplificar el error relativo. Sobre los potenciales de $\partial\text{PV}$, la Ec. 20 reproduce la corriente almacenada con un error mediano de $3.4 \times 10^{-3}\,J_{\text{sc}}$, el piso de discretización de la malla. Sobre las redes finales de r05, evaluadas en los 409 dispositivos de prueba, el error relativo de PCE pasa de una mediana de 100 % con la media de la Ec. 6 a medianas de 4.70 %, 4.33 %, 5.95 %, 3.32 % y 3.55 % con la Ec. 20 en las semillas 0 a 4, con entre el 67 % y el 72 % de los dispositivos por debajo del 10 %. En esta revisión la corriente terminal de la red es la de la Ec. 31, que coincide con la Ec. 20 cuando los contactos minoritarios son bloqueantes.

En la red M las Ecs. 4 a 9 y 20 conservan su forma, pero sus coeficientes son los del dispositivo $i$. Son $\tilde{N}_c^{(i)}$, $\tilde{N}_v^{(i)}$, $\tilde{E}_g^{(i)}$, $\tilde{\chi}^{(i)}$, $\varepsilon_r^{(i)}$, $\tilde{\mu}_n^{(i)}$, $\tilde{\mu}_p^{(i)}$, $\tilde{\tau}^{(i)}$ y $\tilde{B}_r^{(i)}$, más el dopaje $\tilde{N}_{\text{dop}}^{(i)}(\hat{x})$ y el factor $\delta^{(i)} = L_D / L_{\text{total}}^{(i)}$ que ya dependían de él. Cada celda es una homounión, así que esos coeficientes son constantes en $\hat{x}$ dentro de cada dispositivo. Las escalas de la Ec. 1 se fijan una sola vez para toda la base ($C_0 = 10^{19}\ \text{cm}^{-3}$, $\mu_0 = 1\ \text{cm}^2/(\text{V s})$), de modo que la diferencia entre materiales queda en los coeficientes adimensionales y no en las escalas. Una escala distinta por material haría que una misma salida de la red significara un potencial físico distinto según el dispositivo. La coordenada física se lleva a $\hat{x} = x / L_{\text{total}}^{(i)}$ desde el centímetro, con independencia de la unidad en que $\partial\text{PV}$ guardó cada archivo.

Con las salidas de la Ec. 28, la Ec. 6 deja de definir la corriente y pasa a ser una ecuación que la red tiene que cumplir: el sistema queda en forma mixta, con $(\phi, \phi_n, \phi_p, \hat{\jmath}_n, \hat{\jmath}_p)$ como incógnitas y solo derivadas primeras de $\phi_n$, $\phi_p$ y de las corrientes. Cada ecuación se divide por una escala propia del dispositivo, que no depende de la red, y el sistema que entra en la pérdida es

$$
\begin{aligned}
\mathcal{R}_{P} &= \frac{1}{N^{*}}\left[\delta^2\,\frac{\partial}{\partial \hat{x}}\left(\varepsilon_r\,\frac{\partial \phi}{\partial \hat{x}}\right) - \bigl(\tilde{n} - \tilde{p} - \tilde{N}_{\text{dop}}\bigr)\right], & N^{*} &= \max_{\hat{x}} \bigl|\tilde{N}_{\text{dop}}(\hat{x})\bigr|, \\
\mathcal{R}_{Cn} &= \frac{\partial \hat{\jmath}_n}{\partial \hat{x}} - \frac{\tilde{R}_{\text{total}} - \tilde{G}_{\text{LDS}}}{\bar{G}}, & \mathcal{R}_{Cp} &= \frac{\partial \hat{\jmath}_p}{\partial \hat{x}} + \frac{\tilde{R}_{\text{total}} - \tilde{G}_{\text{LDS}}}{\bar{G}}, \\
\mathcal{R}_{Kn} &= \frac{1}{s_K}\left[\frac{\partial \phi_n}{\partial \hat{x}} - \frac{\bar{G}\,\hat{\jmath}_n}{\delta^2\,\tilde{\mu}_n\,\tilde{n}}\right], & \mathcal{R}_{Kp} &= \frac{1}{s_K}\left[\frac{\partial \phi_p}{\partial \hat{x}} - \frac{\bar{G}\,\hat{\jmath}_p}{\delta^2\,\tilde{\mu}_p\,\tilde{p}}\right].
\end{aligned}
\tag{29}
$$

$\mathcal{R}_P$ es la Ec. 5 dividida por el mayor dopaje del dispositivo. $\mathcal{R}_{Cn}$ y $\mathcal{R}_{Cp}$ son las dos primeras líneas de la Ec. 7 divididas por $\bar{G}$, porque $\delta\,\partial_{\hat{x}}\tilde{J}_n = \delta J_{\text{gen}}\,\partial_{\hat{x}}\hat{\jmath}_n = \bar{G}\,\partial_{\hat{x}}\hat{\jmath}_n$; su suma es $\partial_{\hat{x}}(\hat{\jmath}_n + \hat{\jmath}_p)$, la tercera línea de la Ec. 7. $\mathcal{R}_{Kn}$ y $\mathcal{R}_{Kp}$ son la Ec. 6 despejada para la derivada del potencial, $\partial_{\hat{x}}\phi_n = \tilde{J}_n / (\delta\,\tilde{\mu}_n\,\tilde{n}) = \bar{G}\,\hat{\jmath}_n / (\delta^2\,\tilde{\mu}_n\,\tilde{n})$, divididas por la pendiente típica $s_K$ de la premisa (xvi). En esta forma un error de $\phi_n$ entra en $\mathcal{R}_{Kn}$ por su derivada primera y no multiplicado por $\tilde{n}$, que es el factor que saturaba la continuidad de la premisa (xv).

Las condiciones de los contactos mayoritarios se escriben en forma logarítmica. Como $\phi(0) = \phi_{\text{eq}}(0)$ y $\phi(1) = \phi_{\text{eq}}(1) + \tilde{V}$ por la Ec. 3, la Ec. 4 da $\tilde{n}(0) = \tilde{n}_{\text{eq}}(0)\,e^{\phi_n(0)}$ y $\tilde{p}(1) = \tilde{p}_{\text{eq}}(1)\,e^{-\tilde{V} - \phi_p(1)}$, y $\mathcal{B}_{n,0} = 0$ y $\mathcal{B}_{p,1} = 0$ de la Ec. 9 equivalen a

$$
\mathcal{R}_{Bn} = \phi_n(0) - \ln\!\left(1 + \frac{\hat{\jmath}_n(0)}{\beta_{n,0}}\right), \qquad \mathcal{R}_{Bp} = -\bigl(\tilde{V} + \phi_p(1)\bigr) - \ln\!\left(1 + \frac{\hat{\jmath}_p(1)}{\beta_{p,1}}\right), \qquad \beta_{n,0} = \frac{\tilde{S}_{n,0}\,\tilde{n}_{\text{eq}}(0)}{J_{\text{gen}}}, \qquad \beta_{p,1} = \frac{\tilde{S}_{p,1}\,\tilde{p}_{\text{eq}}(1)}{J_{\text{gen}}}.
\tag{30}
$$

$\beta_{n,0}$ y $\beta_{p,1}$ son los cocientes de la premisa (xvi), entre $6 \times 10^{4}$ y $5 \times 10^{7}$. En la forma de la Ec. 9, un error de $\phi_n(0)$ entra multiplicado por $\beta_{n,0}$; en la Ec. 30 entra en unidades térmicas, y como $\hat{\jmath}$ es del orden de la unidad el argumento del logaritmo queda cerca de 1, de modo que los contactos mayoritarios son prácticamente de Dirichlet. Los minoritarios los cumple la construcción de la Ec. 28.

La corriente terminal de la red es la corriente total en $\hat{x} = 0$, donde $\hat{\jmath}_p(0) = 0$:

$$
J(V;\theta) = J_0\,J_{\text{gen}}\,\hat{\jmath}_n(0).
\tag{31}
$$

Si $\mathcal{R}_{Cn} = 0$, integrar sobre $[0,1]$ con $\hat{\jmath}_n(1) = 0$ da $\hat{\jmath}_n(0) = \bar{G}^{-1}\int_0^1 \bigl(\tilde{G}_{\text{LDS}} - \tilde{R}_{\text{total}}\bigr)\,d\hat{x}$, y la Ec. 31 coincide con la Ec. 20 con $\tilde{S}_{n,1} = \tilde{S}_{p,0} = 0$. Sobre los perfiles y corrientes de $\partial\text{PV}$ las dos difieren en menos de $4 \times 10^{-3}$, el piso de la cuadratura, y todos los residuos de las Ecs. 29 y 30 se anulan al nivel del piso de la malla: Poisson en $4 \times 10^{-21}$, continuidades en $6 \times 10^{-9}$, relaciones de corriente en $6 \times 10^{-7}$ y contactos en $10^{-28}$. Para una red, la Ec. 20 se sigue evaluando como control sobre los campos, y la diferencia entre las dos mide cuánto falla la continuidad integrada.

## 4. Pérdida con residuos escalados

Sea $\mathcal{I} = \{P, Cn, Cp, Kn, Kp, Bn, Bp\}$ el conjunto de residuos de las Ecs. 29 y 30. La revisión r12 dividía cada residuo, nodo a nodo, por la suma de los valores absolutos de sus sumandos; la premisa (xv) muestra que, con la continuidad escrita en $(\phi_n, \phi_p)$, ese cociente satura cerca de 0.5 cualquiera sea el divisor. En el sistema mixto cada residuo ya está dividido por una escala fija del dispositivo, y la pérdida es la media de sus cuadrados más el término de datos y el de corriente, todos con peso uno:

$$
\mathcal{L}_i(\theta) = \bigl\langle \mathcal{R}_i^{2} \bigr\rangle_{\mathcal{D}_{\text{tr},j}}, \quad i \in \mathcal{I}, \qquad \mathcal{L}(\theta) = \sum_{i \in \mathcal{I}} \mathcal{L}_i(\theta) + \mathcal{L}_{\text{data}}(\theta) + \mathcal{L}_J(\theta).
\tag{32}
$$

Los pesos son uno porque las magnitudes ya son comparables, no por omisión. Sobre los perfiles de $\partial\text{PV}$ perturbados con un error de campo cuadrático medio de $10^{-5}$, el orden que deja el pre-entrenamiento, los términos valen $1.3 \times 10^{-2}$ en Poisson, $8.7 \times 10^{-3}$ en las continuidades, $10^{-2}$ en las relaciones de corriente y $2.8 \times 10^{-2}$ en los contactos: ningún término domina por su escala, que era el problema que los pesos de r12 intentaban corregir.

El término de datos mide la distancia entre las salidas de la red y las de $\partial\text{PV}$ en los dispositivos de entrenamiento, en la etapa de voltaje $V_j$ que se entrena. Los potenciales se dividen por la amplitud de su propia construcción en la Ec. 3, y las corrientes, que ya son del orden de la unidad, se comparan sin dividir. $\partial\text{PV}$ guarda $\tilde{J}_n$ y $\tilde{J}_p$ en los $N-1$ puntos medios $\hat{x}_{m+1/2}$ de la malla, de modo que la parte de corrientes se promedia sobre esos puntos:

$$
\mathcal{L}_{\text{data}}(\theta) = \left\langle \left(\frac{\phi - \phi^{\partial\text{PV}}}{D_{\phi}}\right)^{2} + \sum_{k \in \{\phi_n, \phi_p\}} \left(\frac{Y_k - Y_k^{\partial\text{PV}}}{Y_k^{\max} - Y_k^{\min}}\right)^{2} \right\rangle_{\mathcal{D}_{\text{tr},j}} + \left\langle \sum_{c \in \{n, p\}} \left(\hat{\jmath}_c(\hat{x}_{m+1/2}) - \frac{\tilde{J}_c^{\partial\text{PV}}(\hat{x}_{m+1/2})}{J_{\text{gen}}}\right)^{2} \right\rangle_{\mathcal{D}_{\text{tr},j}}.
\tag{18}
$$

Ningún término de física mide el error de la corriente con el peso con que entra en la PCE. Sea $\tilde{R}_{\theta} = \tilde{R}_{\text{total}}\,(1 + r)$ la recombinación de la red, con $r(\hat{x})$ su error relativo local; si $\tilde{n}\tilde{p} \gg \tilde{n}_i^2$, la Ec. 4 da $r \approx e^{\epsilon} - 1$ con $\epsilon$ el error de $\phi_n - \phi_p$. Despreciando el cambio de los términos de contacto, la Ec. 20 da

$$
\frac{J(V;\theta) - J(V)}{J(V)} = -\,\kappa\,\langle r \rangle_{R}, \qquad \kappa = \frac{\int_0^1 \tilde{R}_{\text{total}}\,d\hat{x}}{\left| \int_0^1 \bigl(\tilde{G}_{\text{LDS}} - \tilde{R}_{\text{total}}\bigr)\,d\hat{x} \right|}, \qquad \langle r \rangle_{R} = \frac{\int_0^1 \tilde{R}_{\text{total}}\,r\,d\hat{x}}{\int_0^1 \tilde{R}_{\text{total}}\,d\hat{x}}.
\tag{22}
$$

$\kappa$ es el número de condición de la identidad G−R: cuánta recombinación se resta de la generación para obtener la corriente. Medido sobre los potenciales de $\partial\text{PV}$, sin la red, su mediana es 0.12 hasta 0.8 V y entre 1.5 y 1.7 a partir de 1.0 V, y a $V = 0$ crece con el espesor de la capa $n$. Sobre las redes finales de r08, la fracción de etapas con error de corriente mayor que $0.2\,J_{\text{sc}}$ es 0.3 % con $\kappa < 0.13$, 4.8 % con $0.13 \le \kappa < 0.47$, 27 % con $0.47 \le \kappa < 1.2$ y 47 % con $\kappa \ge 1.2$ (correlación de Spearman 0.63). Por eso la pérdida conserva el error de la corriente terminal, normalizado por la corriente de cortocircuito, sobre un subconjunto $\mathcal{D}_J \subset \mathcal{D}_{\text{tr},j}$ de dispositivos evaluados en su malla completa, ahora con la corriente de la Ec. 31:

$$
\mathcal{L}_J(\theta) = \left\langle \left( \frac{J(V_j;\theta) - J^{\partial\text{PV}}(V_j)}{J_{\text{sc}}^{\partial\text{PV}}} \right)^{2} \right\rangle_{\mathcal{D}_J,\,V_j}.
\tag{23}
$$

Con la Ec. 31, el gradiente de $\mathcal{L}_J$ llega a la red por $\hat{\jmath}_n(0)$, y la Ec. 29 lo propaga a los campos a través de la continuidad y de la relación de corriente. $\mathcal{L}_J$ no introduce información nueva, porque $J^{\partial\text{PV}}$ es función de los mismos perfiles que usa la Ec. 18; solo alinea la distancia con la de la PCE. Un solo escalar por dispositivo y etapa no fija la forma de los campos, y por eso se conservan los términos de física y de datos y el error de campo en prueba se reporta junto con la PCE.

## 5. Pesos de la pérdida y muestreo de nodos

Esta revisión no optimiza los pesos de la Ec. 32: todos valen uno y quedan fijos en todas las fases. Las alternativas se midieron y se descartan. La actualización de los pesos por estadísticas de gradiente durante el entrenamiento llevó los pesos hasta $10^{23}$ (premisa (vii)), y en la red M, con techo y suavizado, no movió los residuos de continuidad y subió el término de datos (premisa (xiv)). La búsqueda bayesiana con Optuna costó cerca de una hora de GPU por ensayo y su objetivo fue casi insensible a los pesos (premisa (viii)). PCGrad, que no cambia los pesos sino la dirección del paso, tampoco movió los residuos de continuidad (premisa (xiv)). Los tres métodos actúan sobre el peso o la dirección de un término cuyo valor no podía bajar por condicionamiento (premisa (xv)), de modo que ninguno ataca la causa. Con el sistema escalado de las Ecs. 29 y 30 los términos ya son del mismo orden (Sección 4), y un peso igual para todos deja la función objetivo fija, que es lo que exige el método cuasi-Newton de la Sección 6.

Los nodos de colocación de cada dispositivo no se muestrean de manera uniforme: la densidad es mayor en la unión y en los dos contactos. Sobre las redes finales de r05, el 10 % de los nodos situados a menos de $0.05$ de la unión metalúrgica $\hat{x}_{\text{j}}$, el punto donde $\tilde{N}_{\text{dop}}$ cambia de signo, concentra entre el 51 % y el 72 % del error cuadrático de los potenciales, porque allí los campos varían en una escala mucho menor que la longitud del dispositivo; la pendiente máxima de $\phi_n$ y $\phi_p$ en la base, cerca de 2000 frente a la media $s_K = 58.1$, está en esa capa. Los contactos ganan peso en esta revisión por dos razones: en ellos se evalúan los residuos de la Ec. 30, y en ellos la construcción de la Ec. 28 anula una de las dos corrientes, de modo que $\hat{\jmath}_n$ cerca de $\hat{x} = 1$ y $\hat{\jmath}_p$ cerca de $\hat{x} = 0$ pasan de su valor en el volumen a cero. Se asume que esa transición ocurre en una capa delgada junto al contacto; el protocolo mide la fracción del error de la red que cae en cada ventana. En cada etapa de voltaje, el lote del dispositivo $i$ es

$$
\mathcal{N}^{(i)} = W_{\text{j}}^{(i)} \cup W_{\text{c}} \cup \mathcal{U}_k^{(i)}, \qquad W_{\text{j}}^{(i)} = \bigl\{\hat{x}_m : |\hat{x}_m - \hat{x}_{\text{j}}^{(i)}| \le w_{\text{j}}\bigr\}, \qquad W_{\text{c}} = \bigl\{\hat{x}_m : \hat{x}_m < w_{\text{c}} \ \text{o} \ \hat{x}_m > 1 - w_{\text{c}}\bigr\},
\tag{33}
$$

donde $\hat{x}_m$ son los nodos interiores de la malla de $\partial\text{PV}$ y $\mathcal{U}_k^{(i)}$ son $k$ nodos uniformes, sin reemplazo, del resto. Las ventanas toman todos sus nodos y el resto solo $k$, de modo que la densidad de colocación en las ventanas supera a la del volumen en el factor $(N-1)(1 - 2w_{\text{j}} - 2w_{\text{c}})/k$, con $N$ el número de nodos de la malla. Con este lote las medias de la Ec. 32 pesan más la unión y los contactos que una media uniforme sobre $[0,1]$; como los pesos son fijos, eso no desplaza ningún centro ni exige recalibrar nada. $w_{\text{j}}$, $w_{\text{c}}$ y $k$ se declaran en el protocolo.

## 6. Pre-entrenamiento, Adam y optimizador de segundo orden

El entrenamiento recorre las etapas de voltaje en continuación: en la etapa $j$ el voltaje es $V_j$ y la red se inicializa con la de la etapa $j-1$; la de la etapa $0$ parte del pre-entrenamiento. La red no recibe el voltaje como entrada (Ec. 3), de modo que la curva J-V se arma con una red por etapa. Según la premisa (v), L-BFGS desde un arranque lejano da pasos mínimos fuera de la cuenca. Por eso la receta tiene tres fases. La primera es un pre-entrenamiento con datos: en cada etapa se minimiza $\mathcal{L}_{\text{data}}$ de la Ec. 18, que ahora incluye las corrientes $\hat{\jmath}_n$ y $\hat{\jmath}_p$, con Adam, recorriendo todo el barrido de voltaje para que ninguna etapa arranque lejos de su solución; el resultado es $\theta_{\text{pre}}$, una red por etapa. La segunda y la tercera forman el entrenamiento final: en cada etapa, desde $\theta_{\text{pre}}$ de esa etapa, primero Adam (Ec. 19) y después L-BFGS (Ecs. 14 y 15), ambos sobre la misma pérdida $\mathcal{L}(\theta)$ de la Ec. 32, con pesos uno, el lote de la Ec. 33 y, para $\mathcal{L}_J$, el subconjunto $\mathcal{D}_J$ en su malla completa. Se pasa de Adam a L-BFGS cuando la mejora relativa de la pérdida en una ventana de pasos cae por debajo de un umbral $\tau_{\text{A}}$ que el protocolo declara. Adam, con momentos de primer y segundo orden corregidos por sesgo, tasa $\eta_k$ y constante $\epsilon_{\text{a}}$:

$$
\begin{aligned}
\mathbf{g}_k &= \nabla_{\theta} \mathcal{L}(\theta_k), \qquad \mathbf{m}_{k+1} = \beta_1 \mathbf{m}_k + (1 - \beta_1)\,\mathbf{g}_k, \qquad \mathbf{v}_{k+1} = \beta_2 \mathbf{v}_k + (1 - \beta_2)\,\mathbf{g}_k^{2}, \\
\theta_{k+1} &= \theta_k - \eta_k\,\frac{\mathbf{m}_{k+1} / (1 - \beta_1^{k+1})}{\sqrt{\mathbf{v}_{k+1} / (1 - \beta_2^{k+1})} + \epsilon_{\text{a}}}.
\end{aligned}
\tag{19}
$$

El optimizador de la tercera fase es L-BFGS, un método cuasi-Newton de memoria limitada: la actualización usa una aproximación $\mathbf{H}_k$ de la inversa del hessiano que satisface la condición secante con los últimos $m$ pares de pasos y diferencias de gradiente (Ecs. 14 y 15):

$$
\theta_{k+1} = \theta_k - a_k\,\mathbf{H}_k\,\nabla_{\theta} \mathcal{L}(\theta_k).
\tag{14}
$$

$$
\mathbf{H}_{k+1}\,\mathbf{y}_k = \mathbf{s}_k, \qquad \mathbf{s}_k = \theta_{k+1} - \theta_k, \qquad \mathbf{y}_k = \nabla_{\theta} \mathcal{L}(\theta_{k+1}) - \nabla_{\theta} \mathcal{L}(\theta_k).
\tag{15}
$$

Se asume que la divergencia observada con L-BFGS en las primeras revisiones se debió al mal condicionamiento de la pérdida sin escalar, que el escalamiento de las Ecs. 29 y 30 corrige. Se compara siempre con SOAP, el precondicionador de segundo orden de ragan2026 para residuos cuyos gradientes compiten. Para una matriz de pesos $\mathbf{W} \in \mathbb{R}^{m \times n}$ con gradiente $\mathbf{G}_W$, mantiene las dos matrices de correlación (Ec. 16) y actualiza en su base propia con los momentos de Adam sesgo-corregidos $\hat{\mathbf{m}}'$ y $\hat{\mathbf{v}}'$ (Ec. 17), donde $\mathbf{Q}_L, \mathbf{Q}_R$ son las matrices de vectores propios de $\mathbf{P}_L, \mathbf{P}_R$:

$$
\mathbf{P}_L = \mathbb{E}\bigl[\mathbf{G}_W\mathbf{G}_W^{\top}\bigr] \in \mathbb{R}^{m \times m}, \qquad \mathbf{P}_R = \mathbb{E}\bigl[\mathbf{G}_W^{\top}\mathbf{G}_W\bigr] \in \mathbb{R}^{n \times n}.
\tag{16}
$$

$$
\mathbf{G}_W' = \mathbf{Q}_L^{\top}\,\mathbf{G}_W\,\mathbf{Q}_R, \qquad \Delta\mathbf{W} = -\eta\,\mathbf{Q}_L\,\frac{\hat{\mathbf{m}}'}{\sqrt{\hat{\mathbf{v}}' + \epsilon_{\text{s}}}}\,\mathbf{Q}_R^{\top}.
\tag{17}
$$

Las Ecs. 14 y 15 suponen que el gradiente y la diferencia $\mathbf{y}_k$ se evalúan sobre la misma función objetivo en $\theta_k$ y $\theta_{k+1}$. Dentro de cada etapa, el lote de dispositivos y nodos queda fijo durante la fase de L-BFGS y los pesos de la Ec. 32 no cambian, de modo que la condición secante se satisface sobre un objetivo fijo; Adam no exige esa condición. El protocolo declara el acelerador, el tamaño del lote por etapa y la memoria que el régimen exige.

En la red M todas las etapas usan la misma malla de voltaje, $V_j = 0.05\,j$ V, pero no todos los dispositivos la recorren completa: la curva del dispositivo $i$ tiene $n_V^{(i)}$ voltajes y termina donde la corriente cambia de signo. Por eso la etapa $j$ entrena solo con los dispositivos cuya curva llega a $V_j$, y el número de etapas es el de la curva más larga del entrenamiento (Ec. 27):

$$
\mathcal{D}_{\text{tr},j} = \bigl\{\, i \in \mathcal{D}_{\text{tr}} : n_V^{(i)} > j \,\bigr\}, \qquad j = 0, \dots, K - 1, \qquad K = \max_{i \in \mathcal{D}_{\text{tr}}} n_V^{(i)}, \qquad \text{PCE}^{(i)}(\theta) = \text{PCE}\Bigl(\bigl\{ J(V_j;\theta_j) \bigr\}_{j < n_V^{(i)}}\Bigr).
\tag{27}
$$

Las medias de las Ecs. 18, 23 y 32 en la etapa $j$ se toman sobre $\mathcal{D}_{\text{tr},j}$, y la PCE de cada dispositivo se arma con la corriente de la Ec. 31 de las redes de sus propias etapas. El Si deja de entrenarse después de su etapa 11 a 15, y las etapas siguientes las aprenden solo los otros tres materiales. La red de la etapa $j$ inicializa la de la etapa $j+1$. Así el Si conserva la parte de la red que comparte con los demás materiales en las etapas de voltaje bajo, sin forzarlo hacia voltajes donde su curva ya terminó.

La red M es un perceptrón multicapa con activación $\tanh$ y precisión doble, de ancho 256 y 5 capas ocultas, con una entrada de 12 componentes, como en r12. Esta revisión cambia solo su capa de salida, que pasa de 3 a 5 componentes: $(\hat{u}_{\phi}, \hat{u}_{\phi_n}, \hat{u}_{\phi_p})$ con la construcción de la Ec. 3 y $(\hat{u}_{jn}, \hat{u}_{jp})$ con la de la Ec. 28. Con $n_{\text{in}}$ entradas, ancho $w$, profundidad $d$ y $n_{\text{out}}$ salidas, el número de parámetros es $(n_{\text{in}}+1)w + (d-1)(w+1)w + (w+1)n_{\text{out}}$: con $n_{\text{in}} = 12$, $w = 256$, $d = 5$ y $n_{\text{out}} = 5$ son 267781, 514 más que los 267267 de r12. No se agranda más por el costo medido en r12: con ancho 320 y 5 capas ocultas, cada paso de Adam tomó 1.62 s en una T4. La receta es la de esta sección desde una inicialización aleatoria: $\theta_{\text{pre}}$ con la Ec. 18 en todas las etapas y después, en cada etapa, Adam y L-BFGS sobre la Ec. 32. La fase de Adam y la de L-BFGS pueden correr en kernels separados: la de L-BFGS parte, en cada etapa, de la red de esa etapa al final de Adam, con la misma pérdida, de modo que la premisa de una misma función objetivo en todas las fases se mantiene.

## 7. Alcances y descartes

No se usan la ponderación BRDR de chen2024 ni las variantes de Fourier, que en los resultados propios dieron 18.4 % a 19.18 % o divergieron. El término de datos forma parte de la pérdida en todas las fases del entrenamiento final, con el mismo peso; no se repite la fase de datos que, en los resultados propios, se apagaba antes de entrenar con la física. Se descartan, con la evidencia de las premisas (vii), (viii), (xiv) y (xv): la optimización bayesiana de los pesos con Optuna, la actualización de los pesos durante el entrenamiento por cociente de gradientes, la proyección de gradientes de PCGrad, el residuo relativo por nodo de r12 en cualquiera de sus variantes de divisor, las formas débiles por subintervalos y la supervisión con datos de las derivadas de los potenciales. También se descarta L-BFGS como único optimizador desde un arranque lejano (premisa (v)).

Esta revisión no cambia el problema físico ni las entradas: las Ecs. 4 a 9 y 20, la normalización de las Ecs. 3 y 25 y la continuación por etapas de la Ec. 27 son las de r12. Cambian las incógnitas de la red, que suman las dos corrientes de la Ec. 28; la forma en que el sistema entra en la pérdida, que pasa a ser el sistema mixto escalado de las Ecs. 29 y 30 con pesos uno; y la corriente terminal, que pasa a ser la de la Ec. 31. La construcción de la Ec. 28 vale solo con contactos minoritarios bloqueantes, que es el caso de toda la base. El dominio es la base B restringida al origen dpvB2 (premisa (xiii)); quedan fuera los orígenes E1A, E1B y los dispositivos cancelados, la perovskita y el GaAs (premisa (xi)), los dispositivos con $\kappa > 0.15$ a $V = 0$ y una codificación categórica del material. Se retira la comparación de la red M con la red A en los dispositivos E1, porque los dispositivos E1 de la base restringida no son los de la red A. La comparación a evaluar en el protocolo es la red M con el sistema mixto en la base dpvB2, por material, frente a los diagnósticos de la red M con la formulación de r12 en esa misma base (premisa (xiv)).

El grafo de esta propuesta sobre el cielo SOTA está en research-concept-entrenamiento-por-etapas-de-una-pinn-no-lineal-para-el-model-r22.graph.html.

## 8. Revisión r14: red única con la tensión como entrada, contornos en la salida y escalas globales

Esta sección reemplaza, para el entrenamiento, la continuación por etapas de la Ec. 27, los reescalados por dispositivo de las Ecs. 28 a 31 y la pérdida de la Ec. 32. La física es la misma: las Ecs. 5 a 9 escritas con las escalas globales de $\partial\text{PV}$. Motivo: en el humo de E8 la física bajó y el término de datos subió unas siete veces, con la PCE de validación peor que el control solo con datos en los cuatro materiales; sobre los campos exactos de $\partial\text{PV}$ los residuos de r13 quedan entre $10^{-11}$ y $10^{-6}$, de modo que la falla no está en las ecuaciones sino en cómo se entrenan.

Escalas: las globales de $\partial\text{PV}$, iguales para todos los dispositivos, $V_T = k_B T/q$, $N_0 = 10^{19}\,\text{cm}^{-3}$, $\mu_0 = 1\,\text{cm}^2/(\text{V s})$, la longitud de Debye $L_0$, y $t_0$, $v_0$, $J_0$, $G_0$ derivadas de ellas. Los potenciales se dividen por $V_T$, las densidades por $N_0$, las movilidades por $\mu_0$, los tiempos de vida por $t_0$, las velocidades de superficie por $v_0$, la generación y la recombinación por $G_0$ y las corrientes por $J_0$. Los parámetros de cada dispositivo son constantes por dispositivo. La posición entra como $s = x/L \in [0,1]$, y la regla de la cadena da el factor $\delta = L_0/L$. Los potenciales, las corrientes en las interfaces y la generación que guarda $\partial\text{PV}$ ya están en estas unidades; la tensión viene en voltios y se divide por $V_T$, y la corriente terminal viene en $\text{A}/\text{cm}^2$.

Una sola red $\mathcal{N}_\theta$ recibe $(s, \hat{\xi}, V/V_{\max})$, con $V_{\max}$ la mayor tensión del entrenamiento, y devuelve cinco salidas crudas $(N_\phi, N_n, N_p, u_n, u_p)$. Con los potenciales de contacto óhmicos calculados de los parámetros del dispositivo,

$$
\tilde{\phi}_{eq}(s_c) = \begin{cases} -\tilde{\chi} + \ln\left(\hat{N}_D/\hat{N}_c\right), & \text{lado } n,\\ -\tilde{\chi} - \tilde{E}_g - \ln\left(\hat{N}_A/\hat{N}_v\right), & \text{lado } p, \end{cases} \qquad \hat{n}_{eq} = \hat{N}_c e^{\tilde{\chi} + \tilde{\phi}_{eq}}, \quad \hat{p}_{eq} = \hat{N}_v e^{-\tilde{\chi} - \tilde{E}_g - \tilde{\phi}_{eq}},
\tag{34}
$$

la transformación de la salida impone las seis condiciones de contorno de $\partial\text{PV}$ para cualquier valor de $\theta$:

$$
\begin{aligned}
\tilde{\phi}(s) &= (1-s)\,\tilde{\phi}_{eq}(0) + s\,\bigl(\tilde{\phi}_{eq}(1) + \tilde{V}\bigr) + s(1-s)\,N_\phi, \qquad \tilde{\phi}_n = N_n, \qquad \tilde{\phi}_p = N_p,\\
\hat{J}_n(s) &= (1-s)\Bigl[\hat{S}_{n,0}\,\hat{n}_{eq}(0)\bigl(e^{\tilde{\phi}_n(0)} - 1\bigr) + s\,u_n\Bigr],\\
\hat{J}_p(s) &= s\Bigl[\hat{S}_{p,L}\,\hat{p}_{eq}(1)\bigl(e^{-(\tilde{\phi}_p(1) + \tilde{V})} - 1\bigr) + (1-s)\,u_p\Bigr].
\end{aligned}
\tag{35}
$$

En $s = 0$ queda $\hat{J}_n(0) = \hat{S}_{n,0}\bigl(\hat{n}(0) - \hat{n}_{eq}(0)\bigr)$ y $\hat{J}_p(0) = 0$; en $s = 1$ queda $\hat{J}_n(1) = 0$ y $\hat{J}_p(1) = \hat{S}_{p,L}\bigl(\hat{p}(1) - \hat{p}_{eq}(1)\bigr)$, porque los contactos minoritarios son bloqueantes en toda la base. Ninguna condición de contorno entra en la pérdida.

Con $\hat{n} = \hat{N}_c e^{\tilde{\chi} + \tilde{\phi}_n + \tilde{\phi}}$, $\hat{p} = \hat{N}_v e^{-\tilde{\chi} - \tilde{E}_g - \tilde{\phi}_p - \tilde{\phi}}$, $\hat{n}_i^2 = \hat{N}_c \hat{N}_v e^{-\tilde{E}_g}$ y $\hat{R}$ la suma de las recombinaciones SRH, radiativa y Auger de la Ec. 9 en estas unidades, los cinco residuos son

$$
\begin{aligned}
r_P &= \varepsilon_r\,\delta^2\,\frac{d^2\tilde{\phi}}{ds^2} - \bigl(\hat{n} - \hat{p} - \hat{N}_{dop}\bigr), &
r_{K_n} &= \hat{J}_n - \hat{\mu}_n\,\hat{n}\,\delta\,\frac{d\tilde{\phi}_n}{ds}, &
r_{K_p} &= \hat{J}_p - \hat{\mu}_p\,\hat{p}\,\delta\,\frac{d\tilde{\phi}_p}{ds},\\
r_{C_n} &= \delta\,\frac{d\hat{J}_n}{ds} - \bigl(\hat{R} - \hat{G}\bigr), &
r_{C_p} &= \delta\,\frac{d\hat{J}_p}{ds} + \bigl(\hat{R} - \hat{G}\bigr). & &
\end{aligned}
\tag{36}
$$

Con las corrientes como salida desaparecen las segundas derivadas de $\tilde{\phi}_n$ y $\tilde{\phi}_p$; queda la de $\tilde{\phi}$ en Poisson y las primeras derivadas de las relaciones de corriente y de las continuidades. La relación de corriente no puede quitarse: es la única ecuación que liga $\hat{J}_n$ con $\tilde{\phi}_n$.

El término de datos compara los tres potenciales en los nodos y las dos corrientes en los puntos medios de las interfaces, donde $\partial\text{PV}$ las guarda por Scharfetter-Gummel:

$$
\mathcal{L}_d = \bigl\langle (\tilde{\phi} - \tilde{\phi}^{\star})^2 + (\tilde{\phi}_n - \tilde{\phi}_n^{\star})^2 + (\tilde{\phi}_p - \tilde{\phi}_p^{\star})^2 \bigr\rangle_{\text{nodos}} + \bigl\langle (\hat{J}_n - \hat{J}_n^{\star})^2 + (\hat{J}_p - \hat{J}_p^{\star})^2 \bigr\rangle_{\text{interfaces}},
\tag{37}
$$

donde la estrella marca el valor de $\partial\text{PV}$. La pérdida es

$$
\mathcal{L}(\theta) = \lambda_d\,\mathcal{L}_d + a\,\lambda_P\,\langle r_P^2 \rangle + b\,\bigl(\lambda_{K_n}\langle r_{K_n}^2 \rangle + \lambda_{K_p}\langle r_{K_p}^2 \rangle\bigr) + c\,\bigl(\lambda_{C_n}\langle r_{C_n}^2 \rangle + \lambda_{C_p}\langle r_{C_p}^2 \rangle\bigr),
\tag{38}
$$

con $(a, b, c) \in \{0, 1\}^3$ que enciende cada grupo. Los pesos se fijan una sola vez, en la red pre-entrenada $\theta_{pre}$, con el valor medio $\mathcal{L}_i(\theta_{pre})$ de cada término sobre un lote fijo:

$$
\lambda_i = 10^{-\lfloor \log_{10} \mathcal{L}_i(\theta_{pre}) \rfloor}, \qquad \lambda_d = 10 \cdot 10^{-\lfloor \log_{10} \mathcal{L}_d(\theta_{pre}) \rfloor},
\tag{39}
$$

de modo que cada término de la física empieza de orden uno y los datos con un factor diez más de peso de base; después no cambian.

La corriente terminal no entra en la pérdida. Como la suma de las continuidades da $d(\hat{J}_n + \hat{J}_p)/ds = 0$, se lee en el contacto izquierdo, $J(V) = J_0\,\hat{J}_n(0)$, igual que $\partial\text{PV}$, que promedia $J_n + J_p$ sobre las interfaces. La curva se barre en la grilla de $\partial\text{PV}$, de 0 V en pasos de 0.05 V hasta que $J$ cambia de signo, y de ella salen $J_{sc}$, $V_{oc}$, FF y PCE.

Datos y muestreo: solo el origen dpvB2, partido por dispositivo, con la curva entera de cada dispositivo en un solo conjunto. Por cada dispositivo y tensión se conservan unos 250 nodos fijos: todos los de la ventana de ancho 0.30 centrada en la unión de ese dispositivo, todos los que están a menos de 0.05 de cada contacto, y el resto, hasta completar, tomados al azar una sola vez al armar el conjunto; las corrientes se toman en las interfaces de esos nodos. Dentro del entrenamiento los lotes mezclan puntos de cualquier dispositivo y tensión.

Entrenamiento: pre-entrenamiento de 300 épocas solo con $\mathcal{L}_d$, fijación única de la Ec. 39, Adam con la Ec. 38 y L-BFGS de hasta 500 iteraciones con la misma pérdida. Las métricas son errores absolutos de la curva J-V, $J_{sc}$, $V_{oc}$, FF y PCE.

## 9. Revisión r15: corrientes en la escala de la generación, contactos despejados para el potencial y relación de corriente ponderada

Esta sección corrige tres defectos de escala de la Sección 8 encontrados al analizar E9 (2026-11-16); la física y sus ceros no cambian. Primero, en unidades de $J_0$ las corrientes son de orden $10^{-8}$ y los potenciales de orden diez, de modo que el término de datos de la Ec. 37 no ve las corrientes: en E9 el error de $\hat{J}_n$ quedó unas cien mil veces por encima de su valor y la curva J-V de validación con errores del orden de $10^{6}\,\text{mA/cm}^2$ en los cuatro brazos. Segundo, el contacto óhmico de la Ec. 35 hace a la corriente exponencialmente sensible al potencial de contacto, porque $A_n / J_{gen}$ y $A_p / J_{gen}$ son del orden de $10^{6}$ mientras $\tilde{\phi}_n(0)$ es del orden de $10^{-6}$. Tercero, en la relación de corriente la conductancia relativa $g$ abarca nueve órdenes de magnitud.

La escala de las corrientes es la corriente que genera la luz en cada dispositivo, que acota la corriente terminal en estado estacionario:

$$
J_{gen} = \frac{\bar{G}}{\delta}, \qquad \bar{G} = \int_0^1 \hat{G}\,ds, \qquad j_n = \frac{\hat{J}_n}{J_{gen}}, \qquad j_p = \frac{\hat{J}_p}{J_{gen}}.
\tag{40}
$$

La transformación de la salida conserva las seis condiciones de contorno de la Ec. 35, pero despeja el potencial de contacto en lugar de la corriente, con $a_n$ y $b_p$ las salidas de la red en $s = 0$ y $s = 1$:

$$
\begin{aligned}
j_n(s) &= (1-s)\bigl[a_n + s\,u_n\bigr], & \tilde{\phi}_n(s) &= \ln\Bigl(1 + \frac{J_{gen}}{A_n}\,a_n\Bigr) + s\,N_n,\\
j_p(s) &= s\bigl[b_p + (1-s)\,u_p\bigr], & \tilde{\phi}_p(s) &= -\tilde{V} - \ln\Bigl(1 + \frac{J_{gen}}{A_p}\,b_p\Bigr) - (1-s)\,N_p,
\end{aligned}
\tag{41}
$$

de modo que $\hat{J}_n(0) = A_n\bigl(e^{\tilde{\phi}_n(0)} - 1\bigr)$ y $\hat{J}_p(1) = A_p\bigl(e^{-(\tilde{\phi}_p(1) + \tilde{V})} - 1\bigr)$ valen para todo $\theta$, como en la Ec. 30 de r13 pero impuestas. La corriente terminal es $J(V) = J_0\,J_{gen}\,a_n$.

Con $g_n = \hat{\mu}_n \hat{n}\,\delta / J_{gen}$ y $g_p = \hat{\mu}_p \hat{p}\,\delta / J_{gen}$, los residuos de corriente y de continuidad de la Ec. 36 se dividen por factores positivos, lo que no cambia sus ceros:

$$
\tilde{r}_{K_n} = \frac{j_n - g_n\,\tilde{\phi}_n'}{1 + g_n}, \qquad \tilde{r}_{K_p} = \frac{j_p - g_p\,\tilde{\phi}_p'}{1 + g_p}, \qquad \tilde{r}_{C_n} = \frac{r_{C_n}}{\bar{G}}, \qquad \tilde{r}_{C_p} = \frac{r_{C_p}}{\bar{G}}.
\tag{42}
$$

Donde $g \ll 1$ el residuo de corriente se mide en unidades de corriente y donde $g \gg 1$ en unidades de pendiente, como la relación de corriente de r13. Poisson queda como en la Ec. 36. El término de datos compara $j_n$ y $j_p$ en lugar de $\hat{J}_n$ y $\hat{J}_p$:

$$
\mathcal{L}_d = \bigl\langle (\tilde{\phi} - \tilde{\phi}^{\star})^2 + (\tilde{\phi}_n - \tilde{\phi}_n^{\star})^2 + (\tilde{\phi}_p - \tilde{\phi}_p^{\star})^2 \bigr\rangle_{\text{nodos}} + \bigl\langle (j_n - j_n^{\star})^2 + (j_p - j_p^{\star})^2 \bigr\rangle_{\text{interfaces}},
\tag{43}
$$

y la pérdida y los pesos siguen las Ecs. 38 y 39 con estos residuos.

Verificación sobre los campos exactos de $\partial\text{PV}$ (35 dispositivos de validación, todas sus tensiones): los contactos de la Ec. 41 se cumplen con error del orden de $10^{-14}$; los residuos de corriente de la Ec. 42 tienen mediana entre $10^{-10}$ y $10^{-7}$ y percentil 99 del orden de $10^{-3}$, frente a $|j|$ con mediana del orden de $0.2$; las continuidades quedan del orden de $10^{-8}$ y Poisson del orden de $10^{-15}$. En una prueba local corta con todos los términos, ninguno quedó por encima del orden de $10^{2}$ y todos bajaron.

## 10. Formulación discreta ejecutada en VMP22

Esta sección documenta el método que se ejecutó para la ablación VMP22 del protocolo v16. Las Ecs. 40 a 43 describen el antecedente r15. En VMP22 se trabaja sobre la malla discreta de $\partial\mathrm{PV}$, con potenciales en los nodos y corrientes en las caras. La representación heredada de VMP18 se ajusta conjuntamente con la receta de VMP20. El modelo usa posición, parámetros del dispositivo y voltaje. La cabeza de $V_{\mathrm{mp}}$ usa los parámetros del dispositivo.

### Corriente total y contactos

Para cada voltaje se construye la corriente a partir de la recombinación evaluada en los potenciales decodificados. Sean $N$ el número de nodos, $\Delta\hat x_i=\hat x_{i+1}-\hat x_i$ y $h_i=(\Delta\hat x_{i-1}+\Delta\hat x_i)/2$ el ancho discreto asociado al nodo interior $i$. Sean $\hat G_i$ y $\hat R_i$ la generación y la recombinación en la escala del operador discreto. La variable $T_{\mathrm{VMP}}$ representa la corriente terminal en unidades de $J_{\mathrm{gen}}$. El código calcula este normalizador por dispositivo como la generación nodal media multiplicada por la longitud de la malla adimensional.

$$
T_{\mathrm{VMP}}
=\frac{1}{J_{\mathrm{gen}}}\sum_{i=2}^{N-1} h_i(\hat G_i-\hat R_i).
\tag{44}
$$

Sean $s$ la posición normalizada de una cara, $s_a$ y $s_b$ las posiciones de la primera y la última cara de la malla uniforme, y $u(s)$ la salida que controla la forma espacial de la corriente. Las corrientes reescaladas por $J_{\mathrm{gen}}$ se reconstruyen como

$$
j_n(s)=\frac{s_b-s}{s_b-s_a}T_{\mathrm{VMP}}+(s-s_a)(s_b-s)u(s),
\qquad j_p(s)=T_{\mathrm{VMP}}-j_n(s).
\tag{45}
$$

La suma es constante en las caras y $j_p(s_a)=j_n(s_b)=0$ por la forma algebraica de la Ec. 45. Esta propiedad corresponde a los contactos minoritarios bloqueantes de la base. El potencial electrostático usa la recta entre los valores prescritos en los dos contactos más una corrección que se anula en los extremos. Para los contactos Robin de portadores mayoritarios se calcula primero una corriente con desplazamientos nulos, se actualizan los desplazamientos con esa corriente y se vuelve a decodificar para hallar $T_{\mathrm{VMP}}$. El decodificador también acota el desplazamiento de huecos. La actualización es un paso de punto fijo. La condición Robin queda impuesta por esta construcción, como las demás condiciones de contorno: se verifica al validar el decodificador, pero no es término de la pérdida ni se registra durante el entrenamiento. [Decodificador](../analysis/nightlab/VMP6/vmp6.py) · [Desplazamientos y potenciales](../analysis/nightlab/VMP5/vmp5.py)

### Incrementos supervisados y pérdidas físicas

Los términos supervisados de potencial se calculan en las representaciones escaladas de la red. Se supervisan también la forma de corriente, tras retirar de la referencia la componente terminal que multiplica al perfil lineal de la Ec. 45, y la cabeza de $V_{\mathrm{mp}}$. El ajuste conjunto añadió un término por cada potencial $f\in\{\phi,\phi_n,\phi_p\}$. Sea $\mathcal E$ el conjunto de aristas entre nodos consecutivos situados del mismo lado de la unión y $\sigma_{\Delta f}$ la raíz cuadrática media del incremento de referencia calculada sobre las aristas de entrenamiento.

$$
\mathcal L_{\Delta f}
= \left\langle
\left(\frac{(\widehat f_{i+1}-\widehat f_i)-(f^{\star}_{i+1}-f^{\star}_i)}
{\sigma_{\Delta f}}\right)^2
\right\rangle_{i\in\mathcal E}.
\tag{46}
$$

Los incrementos supervisan diferencias nodales. Los residuos físicos se obtienen del operador discreto aplicado a los potenciales y a las corrientes predichos. Poisson se escala por la máxima magnitud local entre electrones, huecos y dopaje. Continuidad por el máximo de generación del dispositivo. Scharfetter–Gummel usa sus relaciones de cara divididas por el factor local que multiplica a la diferencia exponencial. En cada familia $k$ se promedia $\log(1+r_k^2)$ sobre las filas de su residuo escalado $r_k$. Los residuos brutos y los escalados se conservan al evaluar, también en los brazos donde el término no aporta gradiente. [Operador](../analysis/nightlab/VMP/vmp3.py) · [Pérdidas e incrementos](../analysis/nightlab/VMP20/vmp20.py)

Sea $\mathcal D$ el conjunto de los ocho términos supervisados y $\mathcal A$ el subconjunto activo de Poisson, Scharfetter–Gummel y continuidad en un brazo. Sean $\lambda_k$ los pesos calibrados por normas de gradiente, $m_k$ los multiplicadores fijos heredados de la búsqueda interna y $\rho_t$ la rampa física en la actualización $t$. El objetivo de Adam fue

$$
\mathcal L_{\mathrm{VMP}}^{(t)}
=\sum_{k\in\mathcal D}\lambda_k \mathcal L_k
+\rho_t\sum_{k\in\mathcal A}m_k\lambda_k \left\langle\log(1+r_k^2)\right\rangle.
\tag{47}
$$

Los pesos se recalibraron en la primera actualización y cada 50 pasos después. La referencia fue la media de las normas de gradiente de los ocho términos supervisados. El cociente entre esa referencia y la norma de cada término activo se acotó a $[10^{-3},10^4]$. En las calibraciones posteriores a la primera se aplicó una media móvil con peso $0{,}1$ para el valor nuevo. Los términos inactivos recibieron peso cero. Los multiplicadores de Poisson, Scharfetter–Gummel y continuidad fueron, respectivamente, $0{,}7523719900957836$, $0{,}022283160368164762$ y $0{,}20993124162912696$. La inicialización, el presupuesto, las ventanas de voltaje y los términos supervisados fueron comunes a los brazos. El protocolo y su registro documentan el detalle y las comparaciones. [Campaña](../analysis/nightlab/VMP22/campaign.py) · [Registro experimental](../analysis/nightlab/VMP22/analisis/registro_experimental.md)

### Alcance de la evidencia

La conservación espacial de la suma de corrientes y las restricciones de las caras terminales se deducen de la Ec. 45. El balance integral de la Ec. 44 deja abiertas la satisfacción de la continuidad por portador en cada nodo y la concordancia con Scharfetter–Gummel en cada cara. El residuo de cada ecuación y el error predictivo se miden como magnitudes distintas.

La ablación exploratoria permite comparar la activación de las tres familias de pérdida en el régimen ejecutado. Los cambios de arquitectura, inicialización y supervisión de incrementos se documentan en su orden histórico. Su contribución individual queda abierta allí donde cambiaron junto con otros componentes. Los diagnósticos anteriores al factorial registraron extremos espurios en perfiles aun con la supervisión de incrementos. Su posible dependencia de la representación, la pérdida o el régimen de voltaje queda por determinar. La evidencia factorial usa una semilla de entrenamiento y referencias sintéticas. Las comprobaciones en la ventana cercana a máxima potencia y a lo largo del barrido tienen alcances distintos.

## 11. Formulación continua de la pérdida física

Esta sección documenta la formulación continua de la pérdida física, que rige desde r19. E11, E12, E13 y E14 se entrenaron con la de r18, que difiere solo en los residuos de transporte: la Ec. 48 de r18 escribía $r_{K_p} = h_i\bigl(\hat J_p - \hat\mu_p\,\hat p\,\phi_p'\bigr)/(\hat\mu_p\,\hat p\,\tau_T)$, y $r_{K_n}$ igual con $\hat n$, con el divisor evaluado sin propagar gradiente, $h_i = \hat x_{i+1} - \hat x_i$ y $\tau_T = 0.03\ \mathrm{mV}/V_T$. La densidad del divisor es exponencialmente pequeña donde el portador es minoritario, de modo que una deriva $\Delta$ de $\phi + \phi_p$ multiplicaba el término por $e^{2\Delta}$ sin que el gradiente lo registrara: el transporte de huecos valía del orden de $10^{11}$ en el primer paso de la semilla 2 de E14, y esa ponderación produjo las explosiones de E12, E13 y E14 registradas en el protocolo v28. La red, su decodificador y la corriente terminal son los de la Sección 10 (Ecs. 44 y 45). Cambia la física de la pérdida: ya no se aplica el operador discreto de $\partial\mathrm{PV}$ ni la Ec. 47. La red es una función continua de la posición y sus derivadas se calculan por diferenciación automática, $d/d\hat x = L^{-1}\,d/ds$, con $L$ la longitud del dispositivo en las unidades de longitud de $\partial\mathrm{PV}$. Con la derivada en esas unidades, el factor $\delta$ de las Ecs. 5 a 7 queda absorbido. Los residuos se evalúan en los nodos $\hat x_i$ y en las caras $\hat x_{i+1/2}$ de la malla de $\partial\mathrm{PV}$, en sus unidades adimensionales. Las densidades salen de la Ec. 4 con los potenciales predichos, la recombinación es la de la Ec. 8 y la generación es la almacenada; todas se calculan con `dpv_discrete`. [Términos físicos](../implementations/pinn-solar-staged/src/Staged_PINN_Solar/physics_r19.py)

Con $f' = df/d\hat x$, $\hat J_n = J_{\mathrm{gen}}\,j_n$ y $\hat J_p = J_{\mathrm{gen}}\,j_p$ tomadas del decodificador, los residuos son

$$
\begin{aligned}
r_P &= \frac{-\varepsilon_r\,\phi'' - \bigl(\hat p - \hat n + \hat N_{\mathrm{dop}}\bigr)}{q^{*}\,\tau_P}, & q^{*} &= \max\bigl(\hat n, \hat p, |\hat N_{\mathrm{dop}}|\bigr), \\
r_C &= \frac{\hat J_n' + \hat G - \hat R}{\hat G_{\max}\,\tau_C}, & \hat G_{\max} &= \max_{\hat x} \hat G, \\
r_{K_n} &= \frac{1}{\tau_K}\Bigl(j_n - \frac{\hat\mu_n\,\hat n\,\phi_n'}{J_{\mathrm{gen}}}\Bigr), & r_{K_p} &= \frac{1}{\tau_K}\Bigl(j_p - \frac{\hat\mu_p\,\hat p\,\phi_p'}{J_{\mathrm{gen}}}\Bigr).
\end{aligned}
\tag{48}
$$

$r_P$ y $r_C$ se evalúan en los nodos, y $r_{K_n}$ y $r_{K_p}$ en las caras. $r_P$ es la Ec. 5 dividida por la mayor magnitud local entre electrones, huecos y dopaje; como cada celda es una homounión, $\varepsilon_r$ es constante en $\hat x$ y la derivada de $\varepsilon_r\,\phi'$ es $\varepsilon_r\,\phi''$. $r_C$ es la primera línea de la Ec. 7 dividida por la mayor generación del dispositivo. Como $T_{\mathrm{VMP}}$ no depende de $\hat x$ en la Ec. 45, $\hat J_p' = -\hat J_n'$ y el residuo de continuidad de huecos es $-r_C$ en cada punto. $r_{K_n}$ y $r_{K_p}$ son la Ec. 6 tal cual, con las corrientes en la escala de la generación (Ec. 40), divididas por $\tau_K$: miden el error de la corriente de cada portador en fracciones de $J_{\mathrm{gen}}$, de modo que un error de $\phi_n'$ o de $\phi_p'$ pesa por su efecto sobre la corriente y no por la inversa de la densidad. Las densidades de los transportes conservan su gradiente; el único divisor que depende de la red es $q^{*}$, que se evalúa sin propagar gradiente y está acotado por debajo por $|\hat N_{\mathrm{dop}}|$. Las escalas son $\tau_P = \tau_C = \tau_K = 10^{-2}$.

Por cada estado de entrenamiento, que es un dispositivo en una tensión de la ventana MPP, se sortean en cada paso 200 índices $i \in \{0, \dots, N-2\}$: cinco junto a cada contacto, la mitad del resto en la zona de transición alrededor de la unión y lo que queda repartido entre los dos lados. En cada índice se evalúan el nodo $\hat x_i$ y la cara $\hat x_{i+1/2}$. Con $j_{\mathrm u}$ el nodo de la unión, $r_P$ y $r_C$ excluyen el nodo $i = 0$ y los nodos $j_{\mathrm u} - 1 \le i \le j_{\mathrm u} + 2$, y $r_{K_n}$ y $r_{K_p}$ excluyen las caras $j_{\mathrm u} - 2 \le i \le j_{\mathrm u} + 2$. Sea $\mathcal P_k$ el conjunto de puntos admitidos para el residuo $k$. La pérdida es

$$
\mathcal L_k = \bigl\langle r_k^{2} \bigr\rangle_{\mathcal P_k}, \qquad \mathcal L_{\mathrm d} = \sum_{c} \Bigl\langle \Bigl(\frac{\widehat y_c - y_c^{\star}}{s_c}\Bigr)^{2} \Bigr\rangle, \qquad \mathcal L = 10\,\mathcal L_{\mathrm d} + \mathcal L_P + \mathcal L_C + \mathcal L_{K_n} + \mathcal L_{K_p}.
\tag{49}
$$

En $\mathcal L_{\mathrm d}$, $c$ recorre $\phi$, $\phi_n$ y $\phi_p$ en todos los nodos del estado y $j_n$ y $j_p$ en todas sus caras; la estrella marca el valor de $\partial\mathrm{PV}$, y $s_c$ son las cinco escalas fijas de VMP26, constantes de la pérdida y no pesos. Los pesos 10 y 1 son fijos durante todo el entrenamiento y no se recalibran con normas de gradiente. E11 sumaba además el término de continuidad de huecos, igual a $\mathcal L_C$, lo que daba a la continuidad un peso efectivo de 2; E12, E13 y E14 lo calculan sin gradiente y solo lo registran. El brazo de control minimiza $10\,\mathcal L_{\mathrm d}$ y calcula los términos físicos sobre los mismos lotes solo para el registro. El optimizador, el calendario de la tasa de aprendizaje y la selección de checkpoints los declara el protocolo.

El diagnóstico discreto fija un piso de referencia en la malla de $\partial\mathrm{PV}$. Como $\partial\mathrm{PV}$ guarda solo valores nodales, el piso de cada residuo se mide con las relaciones discretas equivalentes sobre su malla (diferencias finitas en los nodos y, en las caras, la densidad como media geométrica de los dos nodos), no con la Ec. 48 continua. Sobre los estados de la ventana de validación, Poisson y las continuidades de electrones y de huecos tienen percentil 95 de $6.4 \times 10^{-10}$, $9.0 \times 10^{-7}$ y $1.1 \times 10^{-5}$ sin dividir por $\tau$. Sobre las 6.96 millones de caras de la ventana de entrenamiento, los transportes de la Ec. 48 sin dividir por $\tau_K$ tienen percentil 95 de $1.3 \times 10^{-4}$ y $4.6 \times 10^{-4}$, percentil 99 de $1.3 \times 10^{-3}$ y $4.6 \times 10^{-3}$, y máximos de $0.13$ y $0.28$ en pocos puntos de campo fuerte, donde la relación de diferencias finitas se aparta de Scharfetter–Gummel; las medianas de $|j_n|$ y $|j_p|$ son $0.16$ y $0.72$. $\tau_K = 10^{-2}$ queda por encima del percentil 99 de los dos portadores y en la escala de $\tau_C$, también relativa a la generación. Los $\tau$ son escalas de la pérdida, no tolerancias que el residuo deba alcanzar. Estas medidas caracterizan la discrepancia para las relaciones discretas y en los conjuntos indicados. La comparación de la Ec. 50 sobre una reconstrucción continua de la referencia, en los mismos puntos y con la misma estadística que los residuos de las redes, queda pendiente. [Residuos de referencia](../analysis/nightlab/VMP23_estructura/resultados_residuos_realistas.json) · [Piso del transporte](../analysis/nightlab/VMP23_estructura/piso_transporte_r19.json)

Todas las condiciones de contorno se imponen por construcción en el decodificador de la Sección 10. Ninguna es término de la pérdida ni se registra durante el entrenamiento. El potencial electrostático prescrito en los dos contactos, los ceros de las corrientes minoritarias, $j_p(s_a) = j_n(s_b) = 0$, y la suma constante $j_n + j_p = T_{\mathrm{VMP}}$ son identidades para cualquier valor de los pesos de la red (Ec. 45). Las condiciones Robin de los contactos mayoritarios se imponen con el paso de punto fijo del decodificador y con su cota del desplazamiento de huecos. Como no son identidades algebraicas, se verifican al validar el decodificador sobre un modelo entrenado, sin reportarse como resultado.

## 12. Variantes de escala y diagnóstico tras la Fase 0 de E16

Esta sección documenta las variantes de pérdida planteadas para E16 y el diagnóstico que queda abierto tras su Fase 0. La Ec. 49 es la pérdida vigente. El motivo es E15. En el brazo con física, los términos de datos de $\phi_n$ y $\phi_p$ no bajaron entre las épocas 1 y 500, mientras que el control, con el mismo decodificador, sí los ajustó. La corrección aprendida de los dos cuasiniveles quedó casi en cero sin que la $\tanh$ se saturara. En 24 estados de entrenamiento, la razón entre las normas de gradiente de la física y de los datos en la rama de los cuasiniveles midió entre 4.6 y 132. Con $\tau_P = \tau_C = \tau_K = 10^{-2}$, cada término físico de la Ec. 49 lleva un factor $10^{4}$. Ese factor actúa como un peso y no como una escala física, porque con $\tau_k$ constante se cumple $\mathcal L_k = \tau_k^{-2}\,\langle \tilde r_k^{2} \rangle$.

Los residuos naturales son los de la Ec. 48 sin $\tau$:

$$
\begin{aligned}
\tilde r_P &= \frac{-\varepsilon_r\,\phi'' - \bigl(\hat p - \hat n + \hat N_{\mathrm{dop}}\bigr)}{q^{*}}, & \tilde r_C &= \frac{\hat J_n' + \hat G - \hat R}{\hat G_{\max}}, \\
\tilde r_{K_n} &= j_n - \frac{\hat\mu_n\,\hat n\,\phi_n'}{J_{\mathrm{gen}}}, & \tilde r_{K_p} &= j_p - \frac{\hat\mu_p\,\hat p\,\phi_p'}{J_{\mathrm{gen}}}.
\end{aligned}
\tag{50}
$$

$q^{*}$, $\hat G_{\max}$ y $J_{\mathrm{gen}}$ se definen como en la Ec. 48, y los puntos admitidos $\mathcal P_k$ son los mismos. Cada residuo es una fracción adimensional de su magnitud física dominante. Por ejemplo, $\tilde r_C = 0.01$ es un desbalance igual al 1 % de la mayor generación del dispositivo.

Sea $e_c = \widehat y_c - y_c^{\star}$ el error de datos del canal $c$, con los potenciales en unidades de $V_T$ y las corrientes en fracciones de $J_{\mathrm{gen}}$ (Ec. 40). Las tres variantes son

$$
\begin{aligned}
\mathcal L^{\mathrm N} &= \sum_{c} \bigl\langle e_c^{2} \bigr\rangle + \sum_{k} \bigl\langle \tilde r_k^{2} \bigr\rangle_{\mathcal P_k}, \\
\mathcal L^{\mathrm S} &= \sum_{c} \Bigl\langle \Bigl(\frac{e_c}{\sigma_c}\Bigr)^{2} \Bigr\rangle + \sum_{k} \bigl\langle \tilde r_k^{2} \bigr\rangle_{\mathcal P_k}, \\
\mathcal L^{\mathrm K} &= \sum_{m} \Bigl(\frac{\langle e_m^{2} \rangle}{2\,\varsigma_m^{2}} + \ln \varsigma_m\Bigr).
\end{aligned}
\tag{51}
$$

- **$\mathcal L^{\mathrm N}$** mide todo en unidades naturales, con peso 1 y sin constantes libres.
- **$\mathcal L^{\mathrm S}$** divide cada canal de datos por $\sigma_c$, la desviación estándar del canal $c$ sobre los estados de train. Solo usa estadísticas de train, como la normalización de la Sección 2.
- **$\mathcal L^{\mathrm K}$** es la ponderación por incertidumbre homocedástica de Kendall, Gal y Cipolla (CVPR 2018). $m$ recorre los cinco canales de datos y los cuatro residuos, $e_m$ es $e_c$ o $\tilde r_k$, y $\varsigma_m > 0$ son parámetros entrenables. Es una variante considerada en r21. Sus pesos entrenables son incompatibles con los pesos fijos de la Sección 11, y el protocolo de E16 dejó K fuera de la comparación.

El brazo de control de cada variante minimiza solo su parte de datos y registra los residuos de la Ec. 50 sin gradiente.

**Resultado de E16.** T1 evaluó cada $\langle \tilde r_k^{2} \rangle$ de la Ec. 50 sobre los mismos estados de la ventana MPP de los 374 dispositivos de validación, con E15 `all` y E15 `control` en la época 500. El índice $k$ recorre Poisson, continuidad y los dos transportes. En las semillas 2 y 3, `control` dio mayor residuo en Poisson y en ambos transportes. La continuidad dio el orden contrario. Esta fue la lectura (b) según la regla de E16 y detuvo el experimento antes de las Fases 1 y 2. Las variantes N y S quedaron sin comparar en esas fases. T1 compara dos redes con objetivos distintos. El transporte de `all` quedó por debajo de 0,5 en la media del cuadrado para ambos portadores y ambas semillas, mientras sus cuasiniveles seguían mal ajustados. Esta coexistencia deja abiertas la sensibilidad del residuo a los errores de perfil y la influencia de la optimización. [Resultados de E15 y E16](../experiments/experiments-protocolo-experimental-de-la-pinn-por-etapas-sobre-dpv-v37.md)

**Sensibilidad del transporte y referencia.** En la Ec. 50, la sensibilidad directa a la pendiente del cuasinivel, a corriente y densidad fijas, tiene magnitud $\hat\mu_n\hat n/J_{\mathrm{gen}}$ o $\hat\mu_p\hat p/J_{\mathrm{gen}}$. Esta contribución se atenúa cuando la densidad es pequeña. El cambio total del residuo al perturbar un perfil incluye también el cambio de la densidad y, si se pasa por el decodificador, el de la corriente. Dividir por la densidad amplifica también los errores de corriente en las regiones minoritarias, como ilustra la forma histórica de r18 en la Sección 11.

La comprobación propuesta usa los mismos 374 dispositivos como un solo conjunto, los estados de la ventana MPP y los puntos admitidos de T1. Sobre la referencia se conserva el cálculo discreto como control y se evalúa la Ec. 50 sobre campos reconstruidos a partir de los valores guardados de $\partial\mathrm{PV}$. Para estimar la sensibilidad a la reconstrucción en transporte, se calcula el residuo en las caras con dos estimaciones de la derivada. Una usa la pendiente entre los dos nodos vecinos y la otra usa la derivada de una reconstrucción local suave que respete la unión. Las corrientes de referencia son las de $\partial\mathrm{PV}$ en las caras. Para las redes se usan las corrientes del decodificador y diferenciación automática, como en la Sección 11. Si el residuo de la referencia reconstruida supera sistemáticamente al de `all` por un margen mayor que la discrepancia entre reconstrucciones, el término favorece a esos perfiles errados en esa comparación. Si el orden cambia con la reconstrucción, el diagnóstico queda indeterminado. El orden observado entre estos perfiles no determina los mínimos de la pérdida acoplada.

La hipótesis de sensibilidad se contrasta por portador, con perturbaciones hacia el cuasinivel de referencia que respeten los contornos del decodificador. En las direcciones examinadas, una disminución del error del cuasinivel debe acompañarse de una disminución de su residuo de transporte que exceda la sensibilidad al método de reconstrucción. Ambos cambios se evalúan por dispositivo. La PCE de curva completa se conserva como medida predictiva.

**Gradientes por rama.** T1b midió en una muestra fija de estados de entrenamiento razones física/datos de 211 y 156 en las ramas n y p de E15 `all` al final del entrenamiento. N y S dieron razones iniciales mayores que R en ambas ramas. La comparación cambia también el término de datos, por lo que no aísla el efecto de retirar $\tau$. Para evaluar interferencia se propone medir, en cada rama y sobre los mismos estados, el producto escalar entre el gradiente de física y el gradiente del error supervisado de su cuasinivel. Con un paso infinitesimal en la dirección del gradiente físico negativo, un producto escalar negativo indica aumento del error supervisado a primer orden. Este diagnóstico local no reproduce la trayectoria de Adam ni el efecto del recorte.

## 13. Transporte con peso acotado y comparación de remedios tras E17

Esta sección propone un cambio en la forma del residuo de transporte y lo enfrenta a un repesado de los datos. El motivo es E17, registrado en el protocolo v39 con los `last` de la época 500 de E15 sobre los 374 dispositivos de validación. Sobre la referencia de $\partial\mathrm{PV}$ reconstruida por los dos métodos de E17, el transporte de la Ec. 50 dio una media cuadrática entre $10^{4}$ y $10^{6}$ veces menor que la de E15 `all`. El coseno mediano entre el gradiente físico y el gradiente del error del cuasinivel en las ramas de los portadores quedó entre 0.96 y 0.99. Un desplazamiento virtual que fija una baja nominal del 1 % del error del cuasinivel aumentó la media cuadrática del transporte en varios órdenes de magnitud. La norma mediana del gradiente físico fue del orden de $10^{6}$ veces la del gradiente del cuasinivel. Ninguna de las seis señales de E17 se declaró.

La lectura que motiva esta sección es de condicionamiento y no de formulación: la Ec. 50 no ordena a la red con cuasiniveles incorrectos por delante de la referencia, y a primer orden la física no se opone al ajuste. La pendiente del cuasinivel entra en el transporte multiplicada por $c_n = \hat\mu_n\,\hat n/J_{\mathrm{gen}}$, y en $c_p = \hat\mu_p\,\hat p/J_{\mathrm{gen}}$ para los huecos. Como la densidad crece exponencialmente con los potenciales (Ec. 4), $c_n$ es muy grande donde el portador es mayoritario. Allí un error pequeño de $\phi_n'$ produce un residuo grande. Esta explicación es una inferencia de E17. E17 no midió la curvatura de la pérdida.

Con las densidades de las caras de la Ec. 50, evaluadas sin propagar gradiente, se definen los pesos y los residuos de transporte

$$
\begin{aligned}
w_n &= \max\Bigl(1, \frac{\hat\mu_n\,\hat n}{J_{\mathrm{gen}}}\Bigr), & w_p &= \max\Bigl(1, \frac{\hat\mu_p\,\hat p}{J_{\mathrm{gen}}}\Bigr), \\
\bar r_{K_n} &= \frac{\tilde r_{K_n}}{w_n}, & \bar r_{K_p} &= \frac{\tilde r_{K_p}}{w_p}.
\end{aligned}
\tag{52}
$$

$\tilde r_{K_n}$ y $\tilde r_{K_p}$ son los de la Ec. 50, y la densidad del numerador conserva su gradiente. En las unidades adimensionales de $\partial\mathrm{PV}$, $c_n$ y $c_p$ son adimensionales, porque $c_n\,\phi_n'$ es una fracción de $J_{\mathrm{gen}}$. Las propiedades que siguen dependen solo de $w_n \geq 1$ y $w_p \geq 1$.

- **Mismos ceros.** Como $w_n$ y $w_p$ son finitos y mayores o iguales que uno, $\bar r_{K_n} = 0$ si y solo si $\tilde r_{K_n} = 0$, y lo mismo para los huecos. La Ec. 6 y su solución no cambian; cambia solo cómo pesa el residuo fuera de la solución.
- **Nunca amplifica.** $|\bar r_{K_n}| \leq |\tilde r_{K_n}|$. Donde $c_n \leq 1$ el residuo es el de la Ec. 50. Ningún divisor menor que uno puede reproducir el crecimiento que produjo en r18 la división por la densidad minoritaria.
- **Pendiente de orden uno.** Donde $c_n > 1$, $\bar r_{K_n} = j_n/c_n - \phi_n'$, y su sensibilidad directa a $\phi_n'$ tiene magnitud uno en lugar de $c_n$.
- **Costo.** En esa misma zona la sensibilidad directa a $j_n$ es $1/c_n$, así que la física acopla poco a la corriente del portador mayoritario. Allí la corriente queda sostenida por el término de datos y por la identidad $j_n + j_p = T_{\mathrm{VMP}}$ de la Ec. 45.

Las tres pérdidas a comparar parten de $\mathcal L^{\mathrm N}$ de la Ec. 51. No llevan $\tau$ en ningún término, todos sus pesos son uno y no dividen los errores de datos. Con $e_c$ como en la Ec. 51, los potenciales en unidades de $V_T$ y las corrientes en fracciones de $J_{\mathrm{gen}}$, son

$$
\begin{aligned}
\mathcal L^{\mathrm N} &= \sum_{c} \bigl\langle e_c^{2} \bigr\rangle + \bigl\langle \tilde r_P^{2} \bigr\rangle_{\mathcal P_P} + \bigl\langle \tilde r_C^{2} \bigr\rangle_{\mathcal P_C} + \bigl\langle \tilde r_{K_n}^{2} \bigr\rangle_{\mathcal P_{K_n}} + \bigl\langle \tilde r_{K_p}^{2} \bigr\rangle_{\mathcal P_{K_p}}, \\
\mathcal L^{\mathrm W} &= \sum_{c} \bigl\langle e_c^{2} \bigr\rangle + \bigl\langle \tilde r_P^{2} \bigr\rangle_{\mathcal P_P} + \bigl\langle \tilde r_C^{2} \bigr\rangle_{\mathcal P_C} + \bigl\langle \bar r_{K_n}^{2} \bigr\rangle_{\mathcal P_{K_n}} + \bigl\langle \bar r_{K_p}^{2} \bigr\rangle_{\mathcal P_{K_p}}, \\
\mathcal L^{\mathrm R} &= \mathcal L^{\mathrm N} + 9\,\bigl\langle e_{\phi_n}^{2} \bigr\rangle + 9\,\bigl\langle e_{\phi_p}^{2} \bigr\rangle.
\end{aligned}
\tag{53}
$$

En $\mathcal L^{\mathrm N}$, la física es la Ec. 50 con continuidad de electrones únicamente, como en la Sección 11. $\mathcal L^{\mathrm W}$ difiere de $\mathcal L^{\mathrm N}$ solo en el transporte de la Ec. 52. $\mathcal L^{\mathrm R}$ da peso 10 a los errores de $\phi_n$ y $\phi_p$ y deja en uno los demás términos. Un peso constante escala por igual el gradiente y la curvatura de su término y no cambia la forma de la física. Un peso que varía con la densidad, como $w_n$ y $w_p$, sí cambia esa forma.

Consecuencia contrastable. Se supone que el estancamiento de los cuasiniveles en E15 se debe al condicionamiento del transporte donde el portador es mayoritario. Las tres pérdidas se entrenan desde cero con la misma semilla, red, decodificador, muestreo y optimizador. Con $\mathcal L^{\mathrm W}$, el error de datos de $\phi_n$ y $\phi_p$ debe bajar desde las primeras épocas con todos los términos físicos finitos, y quedar por debajo del de $\mathcal L^{\mathrm N}$. Si $\mathcal L^{\mathrm R}$ produce la misma baja que $\mathcal L^{\mathrm W}$, alcanza con un repesado de los datos. Si solo $\mathcal L^{\mathrm W}$ la produce, hace falta cambiar la forma del transporte. Si ninguna de las dos la produce, el diagnóstico de condicionamiento no basta para explicar el estancamiento. Las épocas, el umbral de la baja, el ensayo previo y la condición de lanzamiento se declaran en el protocolo experimental y no en esta sección.

## Paper Guide Reference

- guidance/paper-guide/wang2020-gradient-pathologies/wang2020-gradient-pathologies.md
- guidance/paper-guide/ko2024-vs-pinn/ko2024-vs-pinn.md
- guidance/paper-guide/chen2024-brdr-self-adaptive-weights/chen2024-brdr-self-adaptive-weights.md
- guidance/paper-guide/pankaczy2026-stiff-pnp-benchmark-arxiv/pankaczy2026-stiff-pnp-benchmark-arxiv.md
- guidance/paper-guide/ragan2026-pinn-drift-diffusion/ragan2026-pinn-drift-diffusion.md
- guidance/paper-guide/mann2021-dpv/mann2021-dpv.md
- guidance/reference-papers/zhang2025-bo-sa-pinns/zhang2025-bo-sa-pinns.md

