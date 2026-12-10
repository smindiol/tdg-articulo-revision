<!-- proposal-workspace:artifact:v1 -->
# Protocolo experimental de la PINN por etapas sobre dPV

## Changes

**What:** Se registra el resultado de E20 al final de su bloque: criterio 1 explica (A y B), criterio 2 artefacto de calibre (huecos de 44,6 % y 45,0 % de caras sobre tau a 0 % con el cuasinivel referido al contacto), control de electrones válido; con los números de T1 y T2, la corrida y su lectura.

**Why:** E20 corrió el 2026-12-10 en la CPU de la workstation sobre los 374 de validación; su resultado es la premisa de la deliberación de la propuesta sobre la medida del transporte de huecos.

## Reglas de lectura

Este documento planifica trabajo que no ocurrió. Ninguna tabla de reporte lleva números: sus celdas se llenan cuando una corrida las mida. Todo entrenamiento se ejecuta en un acelerador remoto con las cuentas del proyecto, en Kaggle (T4, 16 GB, con muestreo de dispositivos por bloque) o en Colab con una A100 de 80 GB (lote completo en doble precisión, el régimen que la Sección 6 de r04 declara como principal), y solo después de que el operador autorice cada lanzamiento. Los brazos de un mismo experimento se corren en el mismo acelerador. E10 se ejecuta en la estación de trabajo RTX A5000 con una sesión propia y una cola serial; E11 y E12 también se ejecutan en esa estación de trabajo. La referencia numérica es el simulador ∂PV, no una red.

**Dataset:** dPV E1A+E1B, 4096 devices, device-level split 80/10/10 with seed 42 (E1 to E6); dPV base B, 2024 devices over InP, CdTe, Si and generic E1, the 200 devices from E1A+E1B keeping their seed-42 split and the rest split 80/10/10 stratified by material with seed 42 (E7); dPV base B restricted to origin dpvB2, 1731 devices, 1384 / 175 / 172 from the same split_m.csv (E8); for E10, frozen dPV Base B split with 1566 train, 195 historical validation (checkpoint selection), 196 reserved test (primary endpoint), and 179 usable devices in the expanded panel (supplementary assessment); for E11, the same frozen split for training (1566 curves) and ONE validation set of 374 devices, the 195 base_fixed validation devices together with the 179 usable devices of the expanded panel, equal weight per device and never reported apart, with the 196 test devices untouched; for E12, E13 and E14, exactly the E11 training split (only the nine MPP-window states per curve) and the same ONE validation set of 374 devices; for E15, the 1566 training curves of the frozen base_fixed split (only the nine MPP-window states per curve) and the same ONE validation set of 374 devices, with the 196 test devices untouched.

**Validation scheme:** paired two-sided Wilcoxon signed-rank test over test devices on the per-device error averaged across seeds, Holm-corrected within each experiment, with paired-bootstrap CI (10000 resamples); 5 seeds (0-4) for E1 to E6 3 seeds (0-2) for E7 and 3 seeds (0-2) for E8; 1 training repetition per seed. E10 uses a descriptive paired exact sign-permutation test across seeds 0 and 1, one training repetition per arm and seed, and a paired, material-stratified bootstrap over devices (anchor blocks in the expanded panel). E11 and E12 use 1 seed (seeds: 1), 1 training repetition per arm, and a paired two-sided Wilcoxon signed-rank test over the 374 validation devices. E14 uses 3 seeds (seeds: 1, 2 and 3; seeds 2 and 3 decide the criterion), 1 training repetition per arm and seed, and a paired two-sided Wilcoxon signed-rank test over the 374 validation devices on the per-device error averaged across seeds. E15 uses 2 seeds (seeds: 2 and 3), 1 training repetition per arm and seed (both arms of both seeds trained anew from one commit), and a paired two-sided Wilcoxon signed-rank test over the 374 validation devices on the per-device error averaged across seeds. E17 uses the existing E15 seeds 2 and 3, one deterministic diagnostic evaluation per checkpoint, zero training repetitions, and one-sided paired anchor-block bootstrap tests of the per-device median against zero with 20,000 resamples and Bonferroni adjustment across the six primary contrasts.

La unidad estadística es el dispositivo. El conjunto de prueba tiene alrededor de 410 dispositivos y se mantiene fijo en todas las corridas. Las semillas aportan media y desviación estándar; los dispositivos aportan el test, porque con 5 semillas el menor valor p exacto bilateral de un Wilcoxon es 0.0625 y nunca podría alcanzar 0.05.

**Regla de decisión de los experimentos previos a E10.** Para cada brazo y cada dispositivo de prueba, el error relativo de PCE se promedia sobre las 5 semillas, de modo que cada dispositivo aporta un solo valor por brazo. Cada comparación entre dos brazos usa el Wilcoxon pareado bilateral sobre esos valores. La corrección de Holm se aplica a los valores p de las comparaciones de una misma familia, que es el experimento, y nunca a los intervalos. El intervalo bootstrap pareado del 95 % de la mediana de la diferencia por dispositivo se reporta como magnitud del efecto y fija su signo. Una comparación se declara a favor de un brazo solo si su valor p de Holm es menor que 0.05 y el intervalo excluye el cero con ese mismo signo. La media y la desviación estándar entre semillas de la mediana de cada brazo se reportan aparte y no entran al test.

**Prerrequisitos de ejecución.** La implementación (`implementations/pinn-solar-staged`, 137 pruebas de invariantes en verde) cubre las Ecs. 1 a 17 de r03 con bucle de entrenamiento, evaluador de J-V y PCE y lazo de optimización bayesiana, y la primera ola en Kaggle completó 35 de 90 unidades sin divergencias. Para este protocolo debe además implementar el residuo relativo por nodo (Ec. 10 de r04), los pesos acotados (Ec. 12 de r04) y el régimen de lote completo, con una prueba de invariante por cada uno, y reproducir la PCE almacenada en ∂PV para los dispositivos de entrenamiento. Las horas de GPU se registran por corrida; el presupuesto de pared por unidad es de 11 h en Kaggle y se declara en el cuaderno de Colab.

Fuentes de la elección: Rathore et al. ejecutan cada combinación con 5 semillas aleatorias y reportan el error L2 relativo, y PINNacle reporta el error L2 relativo contra una solución numérica de referencia. El error relativo de PCE por dispositivo es la métrica propia de este trabajo; no se encontró un protocolo publicado de PCE para dPV [pending-verification].

| Parameter | Value |
|---|---|
| Training seeds | 0, 1, 2, 3, 4 |
| Split train / validation / test | 80% / 10% / 10% |
| Split seed | 42 |
| Bootstrap resamples | 10000 |
| Confidence level | 95% |
| Network width and depth | 256 by 4 |
| Activation | tanh(z) exp(-z^2/2) of zhang2025 |
| Residual floor εᵢ (Eq. 10 of r04) | σᵢ of the r03 table, per term |
| Gradient floor εg (Eq. 12 of r04) | 1e-8 |
| λmin, λmax (Eq. 12 of r04) | 1e-2, 1e4 |
| αλ (Eq. 13) | 0.1 |
| Precision | float64 |
| Full-batch accelerator | A100 80 GB (Colab); T4 16 GB (Kaggle) samples devices per block |

## Arquitecturas del protocolo

- **Arquitectura A:** perceptrón Kaiming de 256 por 4 con la activación de zhang2025, sin rasgos de Fourier, con una sola red para las tres salidas (φ, φn, φp).
- **Arquitectura B:** el mismo perceptrón, con una red separada por cada campo.

Son las dos arquitecturas a las que se refiere la Sección 7 de r03, que no las define. Provienen de los resultados propios del autor en handoff/resultados-TDG.

## Afirmaciones de r04 a r09 bajo prueba

- El residuo relativo por nodo (Ec. 10) elimina la dominancia de la continuidad de n en el gradiente que la escala global σᵢ² produjo, y L-BFGS sobre esa pérdida no diverge (Sección 4 y Ec. 11). (Ecs. 10 y 11 de r04) [tests:E1]
- Los pesos λ acotados por estadísticas de gradiente con referencia al término de mayor gradiente (Ecs. 12 y 13) funcionan mejor que pesos fijos simples y no explotan. (Ecs. 12 y 13 de r04) [tests:E2]
- L-BFGS y SOAP, cada uno con los pesos optimizados, difieren en el error de PCE (Ecs. 14 a 17). (Ecs. 14, 15, 16 y 17 de r04) [tests:E3]
- La optimización bayesiana de λ en un lazo externo es una alternativa opcional a las Ecs. 12 y 13. [tests:E4]
- Actualizar λ solo entre bloques y reiniciar la memoria del método cuasi-Newton es necesario (Sección 5). [tests:E5]

- r07 entrena por fases: pre-entrenamiento con datos por continuación de etapas de voltaje, Adam y luego L-BFGS sobre la misma pérdida de la Ec. 11 con el término de datos de la Ec. 18 y los pesos de la Ec. 13, centrados por la Ec. 12 y fijos en todas las fases (Secciones 4 a 6 de r07). (Ecs. 18 y 19 de r07) [tests:E6]
- La corriente terminal leída por la identidad de generación y recombinación (Ec. 20 de r07), sin derivadas de los cuasi-potenciales, es la que entra en el criterio de la Ec. 13 y en la PCE; la media espacial de las corrientes de la Ec. 6 amplifica el error de la derivada por la densidad y no sirve para evaluar una red (Sección 3 de r07). (Ec. 20 de r07) [tests:E6]
- r08 concentra los nodos de colocación en la unión y en los bordes en todas las etapas de voltaje y recentra los pesos por la Ec. 21: el centro de la Ec. 12 se recalcula sobre el lote nuevo y se conserva el desplazamiento que el estudio de r05 eligió respecto de su centro (Sección 5 de r08). (Ec. 21 de r08) [tests:E6]
- r09 añade a la pérdida el error de la corriente terminal de la Ec. 20, normalizado por J_sc (Ec. 23), con su peso por la regla de centro de la Ec. 12 evaluada en las redes finales de r08 (Ec. 24), porque el número de condición κ de la identidad G−R (Ec. 22) amplifica el error de la recombinación en las capas n gruesas y cerca de Voc (Sección 4 de r09). (Ecs. 22, 23 y 24 de r09) [tests:E6]
- r11 entrena una sola red para cuatro materiales: once parámetros de diseño y material normalizados como entrada (Ec. 25), coeficientes de material por dispositivo en los residuos, pisos y pesos medidos sobre la base B desde la red pre-entrenada (Ec. 26) y etapas por dispositivo (Ec. 27) (Secciones 2, 3, 5 y 6 de r11). (Ecs. 25, 26 y 27 de r11) [tests:E7]

E1 a E5 se diseñaron sobre r04 y ya corrieron en Kaggle; lo que midieron entra en r05 como sus premisas (v) a (viii), y el brazo de residuo relativo de E1 es el control de E6. Las Ecs. 11, 12 y 13 cambiaron de r04 a r05: las líneas de E1 y E2 citan la forma de r04. La Ec. 13 cambió dos veces más: r06 pasó su criterio del error de campo a la corriente terminal, y r07 lee esa corriente por la Ec. 20. Los errores de PCE que E1 a E5 reportaron, y los de la corrida final de r05 y del estudio de r06, se calcularon con la media espacial de las corrientes de la Ec. 6; no se comparan con los de E6 sin reevaluar las redes con la Ec. 20, y las redes de E1 a E5 no se conservaron.

Las Ecs. 1 a 9 son definiciones y construcciones de la formulación; las verifica la suite de invariantes de la implementación y no un experimento: [out-of-scope:1] [out-of-scope:2] [out-of-scope:3] [out-of-scope:4] [out-of-scope:5] [out-of-scope:6] [out-of-scope:7] [out-of-scope:8] [out-of-scope:9]

- r13 sustituye las incógnitas y la pérdida de la red M: las corrientes escaladas son salidas de la red con los contactos minoritarios impuestos por construcción (Ec. 28), el sistema mixto escalado y los contactos mayoritarios en forma logarítmica (Ecs. 29 y 30) entran con pesos uno (Ec. 32), la corriente terminal se lee en el contacto (Ec. 31) y el lote es denso en la unión y en los contactos (Ec. 33) (Secciones 2 a 6 de r13). (Ecs. 28, 29, 30, 31, 32 y 33 de r13) [tests:E8]

- r20 reemplaza el transporte por la Ec. 48 (la Ec. 6 dividida por $J_{\mathrm{gen}}\,\tau_K$, sin dividir por la densidad) y entrena con la pérdida de la Ec. 49; afirma que con esa pérdida el entrenamiento no diverge y que la red predice la PCE de curva completa con menor error que la misma red entrenada solo con datos (Sección 11 de r20). [claims:48] [claims:49] [tests:E15]

Las citas de E1 a E8 nombran en texto ecuaciones de revisiones retiradas (r04 a r13) y no se cruzan con la propuesta vigente: r20 renumeró su formulación y reutiliza varios de esos números para otras ecuaciones. Las demás ecuaciones que r20 declara son la formulación que E15 mantiene fija (la red, el decodificador, los residuos y el lector de PCE) y ningún experimento vigente las pone a prueba: [out-of-scope:14] [out-of-scope:15] [out-of-scope:16] [out-of-scope:17] [out-of-scope:18] [out-of-scope:19] [out-of-scope:20] [out-of-scope:22] [out-of-scope:23] [out-of-scope:25] [out-of-scope:27] [out-of-scope:28] [out-of-scope:29] [out-of-scope:30] [out-of-scope:31] [out-of-scope:32] [out-of-scope:33] [out-of-scope:34] [out-of-scope:35] [out-of-scope:36] [out-of-scope:37] [out-of-scope:38] [out-of-scope:39] [out-of-scope:40] [out-of-scope:41] [out-of-scope:42] [out-of-scope:43] [out-of-scope:44] [out-of-scope:45] [out-of-scope:46] [out-of-scope:47]

- r21 declara en su Sección 12 los residuos naturales sin $\tau$ (Ec. 50) y las variantes de escala de la pérdida de datos (Ec. 51). Afirma que con esas escalas los cuasiniveles del brazo con física bajan y que una de las variantes, N o S, no necesita constantes elegidas a mano. [claims:50] [claims:51] [tests:E16]

## Experiment [exp:E1] — Residuo relativo por nodo frente a escala global y pérdida sin normalizar

- **Afirmación que sostiene:** la dominancia de un término en el gradiente es interna al término (ñ varía quince órdenes dentro de un dispositivo) y el residuo relativo por nodo de la Ec. 10 la elimina; L-BFGS sobre esa pérdida no diverge (r04, Sección 4).
- **Hipótesis:** con los mismos datos, la misma semilla y la misma arquitectura, la pérdida de residuo relativo (λᵢ = 1) reduce la fracción máxima del gradiente de un solo término y la dispersión de la curvatura respecto de la pérdida con σᵢ² global y respecto de la pérdida sin normalizar, y reduce el error relativo de PCE respecto de ambas.
- **Variables:** independiente, pérdida (sin normalizar, σᵢ² global, residuo relativo por nodo); dependientes, error relativo de PCE por dispositivo, bandera de divergencia y dos diagnósticos de condicionamiento adimensionales: (a) la fracción máxima del gradiente que aporta un solo término en las primeras iteraciones, la misma medida que dio entre 0.97 y 1.0 en la primera ola, junto con el logaritmo decimal del cociente entre la mayor y la menor norma de gradiente por término; (b) el cociente entre el autovalor máximo del hessiano de la pérdida total, estimado por iteración de potencia con productos hessiano-vector, y la traza media estimada por Hutchinson; ambos en la inicialización y al cierre de cada bloque de iteraciones; controladas, arquitectura, semilla, número de iteraciones, acelerador y datos.
- **Datos y particiones:** los de la declaración **Dataset** de arriba; entrenamiento en los dispositivos de entrenamiento y reporte en los de prueba.
- **Protocolo:** 2 arquitecturas, 3 pérdidas, 5 semillas, L-BFGS con las mismas iteraciones en todos los brazos, lote completo en doble precisión; Colab A100.
- **Success criterion:** el brazo de residuo relativo se considera mejor que cada uno de los otros dos, para una arquitectura, solo si cumple la regla de decisión común a su favor en el error relativo de PCE (Holm sobre las 4 comparaciones: 2 arquitecturas por 2 brazos de control) y su proporción de corridas divergentes no es mayor; la parte causal de la afirmación se considera sostenida solo si además la fracción máxima del gradiente de un término en la inicialización es menor que 0.9 en la mediana de sus corridas y menor que la de los dos controles por la misma regla.
- **Prioridad:** core.
- **Costo estimado:** 30 corridas, más los productos hessiano-vector de los diagnósticos.

Informe esperado:

| Brazo | Arquitectura | Mediana del error relativo de PCE | IC 95 % | Corridas divergentes | Fracción máxima del gradiente de un término | Log10 del cociente de normas por término | Cociente autovalor máximo sobre traza media |
|---|---|---|---|---|---|---|---|
| Sin normalizar | A | | | | | | |
| Sin normalizar | B | | | | | | |
| σᵢ² global | A | | | | | | |
| σᵢ² global | B | | | | | | |
| Residuo relativo | A | | | | | | |
| Residuo relativo | B | | | | | | |

## Experiment [exp:E2] — Pesos fijos frente a pesos acotados por estadísticas de gradiente

- **Afirmación que sostiene:** los pesos λ no pueden ser constantes elegidos a mano; se actualizan con estadísticas del gradiente retropropagado, con referencia al término de mayor gradiente, piso εg y cota [λmin, λmax] (r04, Sección 5, Ecs. 12 y 13).
- **Hipótesis:** con L-BFGS y con SOAP, la actualización de λ por las Ecs. 12 y 13 produce menor error relativo de PCE que λᵢ = 1 fijo, y ningún λᵢ sale del intervalo declarado en ninguna iteración.
- **Variables:** independiente, pesos fijos o acotados por estadísticas de gradiente, y optimizador; dependientes, error relativo de PCE por dispositivo y el máximo de λᵢ a lo largo de la corrida; controladas, pérdida (residuo relativo por nodo), arquitectura, semilla, iteraciones, acelerador y datos.
- **Datos y particiones:** los de la declaración **Dataset**.
- **Protocolo:** 2 pesados, 2 optimizadores, 2 arquitecturas, 5 semillas; λ se actualiza solo entre bloques de iteraciones, con la memoria de L-BFGS reiniciada en cada actualización; lote completo en doble precisión; Colab A100.
- **Success criterion:** el pesado acotado se considera mejor que el fijo, para un optimizador y una arquitectura, solo si cumple a su favor la regla de decisión común, con Holm sobre las 4 comparaciones del experimento (2 optimizadores por 2 arquitecturas); la cota se considera respetada solo si el máximo de λᵢ registrado es igual o menor que λmax en todas las corridas.
- **Prioridad:** core.
- **Costo estimado:** 40 corridas; horas de GPU registradas por corrida.

Informe esperado:

| Pesado | Optimizador | Arquitectura | Mediana del error relativo de PCE | IC 95 % | Máximo de λ |
|---|---|---|---|---|---|
| Fijo | L-BFGS | A | | | |
| Fijo | L-BFGS | B | | | |
| Fijo | SOAP | A | | | |
| Fijo | SOAP | B | | | |
| Acotado por gradiente | L-BFGS | A | | | |
| Acotado por gradiente | L-BFGS | B | | | |
| Acotado por gradiente | SOAP | A | | | |
| Acotado por gradiente | SOAP | B | | | |

## Experiment [exp:E3] — L-BFGS frente a SOAP con pesos optimizados

- **Afirmación que sostiene:** la comparación central de r03, L-BFGS frente a SOAP, cada uno con los pesos optimizados de la Sección 5 y con las dos arquitecturas (Sección 7, Ecs. 14 a 17).
- **Hipótesis:** el error relativo de PCE por dispositivo de L-BFGS y el de SOAP difieren, para al menos una arquitectura, con los pesos por estadísticas de gradiente.
- **Variables:** independiente, optimizador; dependiente, error relativo de PCE por dispositivo; controladas, pesos, arquitectura, semilla, iteraciones y datos.
- **Datos y particiones:** los de la declaración **Dataset**.
- **Protocolo:** reutiliza, sin corridas nuevas, los brazos de pesos por estadísticas de gradiente de E2; el análisis aplica la regla de decisión común entre optimizadores.
- **Success criterion:** los dos optimizadores se consideran distintos para una arquitectura solo si cumplen la regla de decisión común, con Holm sobre las 2 arquitecturas; el signo del intervalo dice cuál de los dos tiene menor error.
- **Prioridad:** core.
- **Costo estimado:** 0 corridas nuevas (reutiliza E2).

Informe esperado:

| Arquitectura | Mediana del error relativo de PCE con L-BFGS | Mediana del error relativo de PCE con SOAP | Diferencia mediana | IC 95 % | Valor p de Holm |
|---|---|---|---|---|---|
| A | | | | | |
| B | | | | | |

## Experiment [exp:E4] — Optimización bayesiana de λ frente a estadísticas de gradiente

- **Afirmación que sostiene:** la optimización bayesiana en un lazo externo, como en zhang2025-bo-sa-pinns, es una alternativa a las Ecs. 12 y 13 (r03, Sección 5).
- **Hipótesis:** el error relativo de PCE con λ elegido por optimización bayesiana difiere del obtenido con las estadísticas de gradiente, a igual presupuesto de entrenamiento.
- **Variables:** independiente, método de elección de λ; dependiente, error relativo de PCE por dispositivo; controladas, optimizador (el mejor de E3), arquitectura (la mejor de E3), semilla y datos.
- **Datos y particiones:** los de la declaración **Dataset**.
- **Protocolo:** 2 métodos, 5 semillas, con el optimizador y la arquitectura que E3 deje; la rama de estadísticas de gradiente reutiliza E2; el lazo bayesiano exige una librería de optimización bayesiana que el repositorio aún no tiene.
- **Success criterion:** las dos formas de elegir λ se consideran distintas solo si cumplen la regla de decisión común; al ser una sola comparación, la corrección de Holm no cambia su valor p.
- **Prioridad:** optional.
- **Costo estimado:** 10 corridas nuevas más la búsqueda externa; horas de GPU registradas por corrida.

Informe esperado:

| Método de λ | Mediana del error relativo de PCE | IC 95 % | Evaluaciones del lazo externo |
|---|---|---|---|
| Estadísticas de gradiente | | | |
| Optimización bayesiana | | | |

## Experiment [exp:E5] — Actualizar λ por bloques con reinicio de memoria

- **Afirmación que sostiene:** un método cuasi-Newton exige una función objetivo fija mientras acumula memoria, por eso λ se actualiza solo entre bloques y la memoria se reinicia (r03, Sección 5).
- **Hipótesis:** reiniciar la memoria de L-BFGS en cada actualización de λ reduce el error relativo de PCE respecto de conservarla.
- **Variables:** independiente, con o sin reinicio de memoria; dependiente, error relativo de PCE por dispositivo; controladas, pesos por estadísticas de gradiente, arquitectura, semilla y datos.
- **Datos y particiones:** los de la declaración **Dataset**.
- **Protocolo:** 2 brazos, 5 semillas, solo L-BFGS; el brazo con reinicio reutiliza E2.
- **Success criterion:** el reinicio se considera necesario solo si cumple a su favor la regla de decisión común; al ser una sola comparación, la corrección de Holm no cambia su valor p.
- **Prioridad:** ablation.
- **Costo estimado:** 10 corridas nuevas; horas de GPU registradas por corrida.

Informe esperado:

| Brazo | Mediana del error relativo de PCE | IC 95 % |
|---|---|---|
| Con reinicio de memoria | | |
| Sin reinicio de memoria | | |

## Experiment [exp:E6] — Término de corriente en la pérdida frente al entrenamiento por fases de r08

- **Afirmación que sostiene:** añadir el error de la corriente de la Ec. 20 a la pérdida (Ecs. 23 y 24 de r09), sin cambiar nada más del régimen de r08, reduce el error relativo de PCE, sobre todo en los dispositivos y etapas con número de condición κ alto (Ec. 22 de r09), es decir, en las capas n gruesas y cerca de Voc (r09, Sección 4).
- **Hipótesis:** con la arquitectura A, los mismos datos y el mismo conjunto de prueba, el régimen de r09 da menor error relativo de PCE por dispositivo que la corrida final de r08 en el conjunto de prueba completo y en el subconjunto de E1B con L_n ≥ 2 µm, sin empeorar E1A; y la reducción de la fracción de etapas con error de corriente mayor que 0.2 J_sc es mayor en las etapas con κ ≥ 0.47 que en las de κ < 0.13.
- **Variables:** independiente, la pérdida (r09 con el término de corriente frente a r08 sin él); dependientes, error relativo de PCE por dispositivo con la corriente de la Ec. 20, fracción de etapas con error de corriente mayor que 0.2 J_sc por intervalo de κ, error de corriente terminal por etapa en prueba, error de campo de la Ec. 18 en prueba, bandera de divergencia y fracción máxima del gradiente de un término al inicio de cada etapa; controladas, arquitectura A, residuo relativo por nodo, lote concentrado en la unión, pesos de la Ec. 21 de r08 para los términos de r08, receta de Adam y L-BFGS, dataset, partición y precisión float64.
- **Datos y particiones:** los de la declaración **Dataset**; la prueba se evalúa una sola vez, en el entrenamiento final. κ se calcula por dispositivo y etapa sobre los potenciales de ∂PV con la Ec. 22, sin la red.
- **Punto de partida:** las redes finales por etapa de cada semilla de la corrida final de r08 (`Results/e6-runs/r8-f/`, 24 estados por semilla), publicadas en la rama como `handoff-e6/prev-r8-s0.pt` a `prev-r8-s4.pt`. El entrenamiento final de la semilla s arranca de su propia red de r08; no se pre-entrena de nuevo.
- **Pesos:** λ_J se calcula en local, en una evaluación corta sin entrenamiento, por la Ec. 24 de r09 en las redes finales de r08 de la semilla 0 sobre las etapas 0, 4, 8, 12, 16 y 20 (media geométrica), con el lote concentrado en la unión y 16 dispositivos de malla completa para el término de corriente; los demás pesos son los de `best_lambda_r08.json`. El resultado se entrega en `handoff-e6/best_lambda_r09.json` por un commit de la rama. No se corre un estudio de Optuna.
- **Protocolo:** dos etapas lanzadas con autorización del operador. (H) humo pareado, tope de 25 min por corrida, dos corridas en paralelo: H-r09 en cuenta-kaggle-A con la pérdida de r09 y H-ctl en cuenta-kaggle-B con la pérdida de r08 (control del efecto de entrenar más pasos), ambas desde las redes finales de r08 de la semilla 0, en las etapas de voltaje 0, 1, 10, 19, 20 y 21, con 200 pasos de Adam por etapa y sin L-BFGS; cada una mide en validación, antes y después, el error de corriente de la Ec. 13 de r07 por etapa y el error de campo de la Ec. 18. (F) tope de 10.5 h por cuenta: 5 semillas del entrenamiento final, una por GPU (unidades `e6r9-A-s0` y `e6r9-A-s1` en cuenta-kaggle-A, `e6r9-A-s2` en cuenta-kaggle-C, `e6r9-A-s3` en cuenta-kaggle-D y `e6r9-A-s4` en cuenta-kaggle-B). F se lanza solo si H cumple su regla de paso. El control es la corrida final de r08 ya medida (semillas 0 a 4, misma partición), sin cómputo nuevo; la corrida final de r05 reevaluada con la Ec. 20 se reporta como referencia. Cada job escribe checkpoints por etapa y por tiempo, la historia por paso con el término de corriente, una línea de progreso visible en el registro de Kaggle y gráficos, y se detiene limpio antes de su presupuesto.
- **Regla de paso del humo (declarada antes de correr):** se lanza F si, sobre las etapas 0, 1, 19, 20 y 21, la media del error de corriente de validación después de los 200 pasos es al menos un 20 % menor en H-r09 que en H-ctl, el error de campo medio de H-r09 no supera en más de un 20 % al de H-ctl y ninguna de las dos diverge. Si no se cumple, no se lanza F y el resultado vuelve a deliberación.
- **Success criterion:** el régimen de r09 se considera mejor que r08 solo si cumple a su favor la regla de decisión común en el error relativo de PCE en el conjunto de prueba completo y en el subconjunto de E1B con L_n ≥ 2 µm (dos comparaciones, corregidas por Holm), si en E1A el extremo superior del intervalo bootstrap del 95 % de la mediana de la diferencia (r09 menos r08) es menor que 0.5 puntos porcentuales y si su proporción de corridas divergentes no es mayor que la de r08. La predicción del mecanismo se lee aparte y no entra al test: si la reducción de la fracción de etapas con error de corriente mayor que 0.2 J_sc no es mayor con κ ≥ 0.47 que con κ < 0.13, la explicación de la Ec. 22 queda refutada aunque el error de PCE baje.
- **Prioridad:** core.
- **Costo estimado:** unas 0.8 h de GPU para el humo (dos corridas de hasta 25 min) y entre 15 y 20 h de GPU para el final (5 semillas de 3 a 4 h cada una, estimadas desde la corrida final de r08, de 3.0 a 3.4 h por semilla en T4, más el costo del término de corriente), unas 4 h de reloj con una semilla por GPU; cada job mide sus tiempos y corta antes de su presupuesto.

| Parameter | Value |
|---|---|
| Starting networks | final per-stage networks of the r08 final run, one file per seed (prev-r8-s0.pt to prev-r8-s4.pt) |
| Collocation batch | as r08: per device and stage, every node within 0.05 of the junction, every node within 0.02 of each contact, plus 32 uniform nodes; 64 devices per stage |
| Current-term batch | 16 training devices per step, drawn without replacement, evaluated on their full dPV mesh; the subset is fixed during the L-BFGS phase of a stage |
| Current term | Eq. 23 of r09: squared error of the Eq. 20 current against the dPV current at the stage voltage, divided by the dPV short-circuit current |
| Weights | r08 terms: Eq. 21 of r08 (Poisson 0.1649, BCn 4.489, BCp 0.02764, n 6.361e-4, p 4.801e-4, data 1); lambda_J: Eq. 24 of r09, file best_lambda_r09.json |
| Final Adam | up to 1000 steps per stage, lr 1e-4 cosine to 5e-6, grad-norm clip 1.0 |
| Switch threshold tau | relative loss improvement below 1e-3 over 100 steps |
| Final L-BFGS | torch LBFGS, history 50, strong Wolfe line search, up to 500 iterations per stage, same batch and weights |
| Final seeds and accounts | 0 and 1 on cuenta-kaggle-A (one per GPU); 2 on cuenta-kaggle-C; 3 on cuenta-kaggle-D; 4 on cuenta-kaggle-B |
| Smoke runs | seed 0, stages 0, 1, 10, 19, 20, 21, 200 Adam steps per stage, no L-BFGS; H-r09 on cuenta-kaggle-A, H-ctl (r08 loss) on cuenta-kaggle-B |
| Condition number kappa | Eq. 22 of r09 on the dPV potentials per device and stage; bins below 0.13, 0.13 to 0.47, 0.47 to 1.2, 1.2 and above |
| Bad stage | absolute current error above 0.2 times the dPV short-circuit current |
| Telemetry | history every 25 steps with the current term; checkpoint per stage and every 15 min |
| GPU budgets | H: 25 min cap per run; F: 10.5 h cap per account |

Informe esperado:

| Régimen | Mediana del error relativo de PCE | IC 95 % | Mediana en E1B con L_n ≥ 2 µm | Mediana en E1A | Corridas divergentes |
|---|---|---|---|---|---|
| r05 por fases, corriente de la Ec. 20 | | | | | |
| r08 por fases, lote en la unión | | | | | |
| r09 con término de corriente | | | | | |

| Intervalo de κ | Etapas malas r08 | Etapas malas r09 | Error de corriente r08 | Error de corriente r09 |
|---|---|---|---|---|
| κ < 0.13 | | | | |
| 0.13 ≤ κ < 0.47 | | | | |
| 0.47 ≤ κ < 1.2 | | | | |
| κ ≥ 1.2 | | | | |

| Corrida del humo | Error de corriente antes | Error de corriente después | Error de campo después | Diverge |
|---|---|---|---|---|
| H-r09 | | | | |
| H-ctl | | | | |

## Experiment [exp:E7] — Red multimaterial M sobre la base B

- **Afirmación que sostiene:** una sola red, la M de r11, con los once parámetros de diseño y material normalizados como entrada (Ec. 25 de r11), coeficientes de material por dispositivo en los residuos (incluidos χ y B_r, que no entran a la red), pisos y pesos medidos sobre la base B (Ec. 26 de r11) y etapas por dispositivo (Ec. 27 de r11), aprende la curva J-V de cuatro materiales con la receta de r09 entrenada desde cero (r11, Secciones 2, 3, 5 y 6).
- **Hipótesis:** la red M alcanza en la prueba de la base B una mediana del error absoluto de PCE de a lo sumo 1 punto porcentual en cada uno de los cuatro materiales. En los dispositivos E1 del conjunto de prueba de la arquitectura A con κ ≤ 0.15 a V = 0, su error relativo de PCE no supera al de la red final de r09 en más de 0.5 puntos porcentuales.
- **Variables:**
  - Independiente: el material del dispositivo, como factor de lectura; la red es una sola.
  - Dependientes:
    - error absoluto y relativo de PCE por dispositivo, con la corriente de la Ec. 20;
    - error de Voc, Jsc y FF;
    - error de corriente terminal por etapa;
    - error de campo de la Ec. 18;
    - bandera de divergencia;
    - memoria pico de GPU y tiempo por paso.
  - Controladas:
    - la receta de r09 (pérdida de la Ec. 23, residuo relativo por nodo, lote concentrado en la unión, Adam y luego L-BFGS con los mismos pesos);
    - la red de 256 por 5 (el ancho de la arquitectura A con una capa oculta más, 267267 parámetros);
    - la partición;
    - la precisión float64.
- **Datos y particiones:** la base B de la declaración **Dataset**. Cada uno de los 200 dispositivos E1 que vienen de E1A y E1B conserva la asignación de la partición de semilla 42 de E1 a E6. Así ninguno de los dispositivos de prueba de la arquitectura A entra al entrenamiento de M. Los otros 1824 se reparten 80/10/10 estratificados por material con semilla 42. La lista queda en `dpv-dataset/base_b/split_m.csv` antes de cualquier corrida. Los extremos de la Ec. 25 se miden sobre la partición de entrenamiento. La prueba se evalúa una sola vez, al final. El conjunto de comparación con A es su conjunto de prueba de E1A y E1B restringido a κ ≤ 0.15 a V = 0. Ninguno de esos dispositivos está en el entrenamiento ni en la validación de M.
- **Punto de partida:** ninguna red anterior. θ_pre^M es el pre-entrenamiento con datos de la Ec. 18 desde una inicialización aleatoria, en todas las etapas, una vez por semilla.
- **Pesos:** σ_i^{2,M} se mide sobre los perfiles de ∂PV de la partición de entrenamiento. El centro λ^{0,M} sale de la Ec. 12 en θ_pre^M de la semilla 0 sobre las etapas de la malla de ensayos, con λ_data = 1 y media geométrica entre etapas. λ^M sale del estudio de la Ec. 26 de r11 y se entrega en `handoff-e6/best_lambda_m.json` por un commit de la rama.
- **Protocolo:** tres etapas en orden, cada una lanzada con autorización del operador. Una etapa no se lanza si la anterior no cumple su regla de paso.
  - **S, humo.** Ya corrió, con la red de 320 por 5 de r11 (kernel e7ms), y no se repite. Cumplió tres de las cuatro condiciones de su regla de paso: memoria pico de 6.7 GB, ningún NaN ni infinito, y la pérdida de la etapa de prueba bajó de 0.379 a 0.324 con Adam y a 0.146 con L-BFGS. Falló solo la proyección del estudio: 1.62 s por paso de Adam, que daban 12.9 h para 25 ensayos con dos GPU, por encima del tope de 10.5 h. Por eso la red pasa a 256 por 5 y el estudio a 15 ensayos. No se corre un humo nuevo: la bitácora del propio estudio P es la medida de tiempo de la red de 256 por 5.
  - **P, estudio de pesos.** Un solo estudio en una cuenta, con sus dos GPU sobre una misma bitácora, de modo que cada ensayo ve a los demás, como en el control desde cero de r09. Objetivo: 15 ensayos, suficientes para una estimación de los pesos; el estudio corta limpio al completar 15 ensayos o al llegar al tope de 10.5 h. El tiempo por paso de Adam de la red de 256 por 5 se lee de la bitácora del estudio y proyecta el reloj del final.
  - **F, final.** Tres semillas (0, 1 y 2). Cada semilla corre en dos kernels en orden:
    - **F-Adam:** el pre-entrenamiento y 2000 pasos de Adam por etapa. Las etapas se reparten entre las GPU del kernel, porque con el pre-entrenamiento cada etapa arranca de su propia θ_pre^M y no depende de la anterior. Escribe el modelo al final de Adam de cada etapa.
    - **F-LBFGS:** hasta 500 evaluaciones de L-BFGS por etapa, cada una desde el modelo al final de Adam de esa etapa, con la misma pérdida de la Ec. 23 y el mismo λ^M.

    Cada kernel corta antes de 10.5 h; cada cuenta corre a lo sumo un kernel a la vez. El kernel de L-BFGS puede correr en otra cuenta: los modelos al final de Adam viajan por un commit de la rama a `handoff-e6/`, como `best_lambda_m.json`. Las semillas 3 y 4 no se lanzan en este protocolo; si las tres semillas cumplen el criterio, su lanzamiento vuelve a deliberación.
- **Regla de paso del estudio:** se lanza F si al menos 10 ensayos terminaron completos y el mejor E_val es finito. Si la bitácora proyecta que un kernel F-Adam no cabe en 10.5 h, sus etapas se reparten en más kernels antes del lanzamiento, sin cambiar la red. El resultado del estudio se reporta antes del lanzamiento.
- **Success criterion:** la red M se considera exitosa solo si se cumplen las tres condiciones:
  - la mediana sobre la prueba del error absoluto de PCE, promediado por dispositivo sobre las tres semillas, es a lo sumo 1 punto porcentual en cada material;
  - en el conjunto de comparación con A, el extremo superior del intervalo bootstrap del 95 % de la mediana de la diferencia por dispositivo del error relativo de PCE (M menos la red final de r09) es menor que 0.5 puntos porcentuales;
  - ninguna semilla diverge.

  El Si se reporta aparte de los demás materiales, porque tiene menos etapas y su curva termina antes. El error de campo de la Ec. 18 en prueba se reporta junto con la PCE.
- **Prioridad:** core.
- **Costo estimado:**
  - S: ya gastado, unos 20 min de dos GPU; no se repite.
  - P: hasta 10.5 h de pared en una cuenta. Escalando el tiempo por paso medido en el humo por el número de parámetros (267267 frente a unos 416000), 15 ensayos llevan unas 5 h.
  - F-Adam: 29 etapas por 2000 pasos son unos 58000 pasos, unas 17 h de GPU por semilla con la misma escala, unas 8.5 h de pared en dos GPU más el pre-entrenamiento; si no cabe en 10.5 h, se parte en más kernels.
  - F-LBFGS: hasta 29 por 500 evaluaciones por semilla, en un kernel aparte de a lo sumo 10.5 h.
  - Total F: unas tres veces 17 h de GPU de Adam más los tres kernels de L-BFGS, a lo sumo seis kernels de 10.5 h, que la bitácora del estudio corrige antes del lanzamiento.
- **Resultado registrado (2026-11-15), E7 cerrado:** el estudio P terminó y entregó λ^M; F-Adam corrió las semillas 0, 1 y 2 sobre la base B completa y F-LBFGS no se lanzó. Lo que se midió queda como premisas (xiii) a (xvi) de r13, y E7 no se continúa:
  - F-Adam dejó medianas del error relativo de PCE de prueba entre 1.4 % y 3.2 %, con los residuos relativos de continuidad de n y de p entre 0.6 y 0.7 y el término de datos multiplicado por unas 3.6 durante la fase con física.
  - Los dispositivos de E1A y E1B no siguen el muestreo de la base B; la base de la red M pasa a ser solo el origen dpvB2 (1731 dispositivos, 1384, 175 y 172), y la comparación con la arquitectura A se retira.
  - Dos diagnósticos sobre dpvB2, 500 pasos de Adam por etapa desde la red pre-entrenada (kernels e7mdada y e7mdpcg), probaron los pesos adaptativos por cociente de gradientes con media móvil de factor 0.1 cada 100 pasos y PCGrad con los pesos del centro. En los dos, los residuos de continuidad de n y de p quedaron entre 0.44 y 0.58 en todas las etapas y el término de datos subió entre 4 y 10 veces en la mayoría de ellas; PCGrad encontró entre 20 y 30 de 42 pares en conflicto por paso; el error de validación de la corriente bajó en la etapa 4 y subió en la etapa 12 (de 2.6e-3 a 3.3e-2 con pesos adaptativos). Cada paso tomó cerca de 1.1 s y cada etapa unos 10 min en una T4.
  - La causa medida no es el peso: con la continuidad escrita en (φ, φn, φp), el residuo relativo por nodo satura cerca de 0.5 desde un error de campo de 1e-8, y ni un piso mayor, ni una escala global, ni formas débiles, ni supervisión de corrientes o derivadas lo corrigieron. Ningún método de pesos (Optuna, adaptativo, PCGrad) se vuelve a probar sobre esa formulación.

| Parameter | Value |
|---|---|
| Network | MLP 256 by 5 (width of architecture A, one more hidden layer), 267267 parameters, input 12 (x_hat and 11 normalized parameters of Eq. 25 of r11), three outputs with the ansatz of Eq. 3, float64 |
| Input transforms | log10 for Nd, Na, Nc, Nv, mu_n, mu_p, tau; identity for L_n, L_p, Eg, eps_r; min-max over the training split; chi, B_r per device in the residuals only; A only through the dPV generation G |
| Physical scales | C0 = 1e19 cm^-3, mu0 = 1 cm^2/(V s), global for the whole base |
| Stages | V_j = 0.05 j V; stage j trains on devices with n_V > j (Eq. 27 of r11); K = max n_V over the training split |
| Residual floors | sigma_i of Eq. 26 of r11, measured on the training split of base B |
| Pretraining | Eq. 18 alone from a random initialization, 500 Adam steps per stage, 64 devices and 32 nodes per step |
| Study | Optuna TPE, seed 0, 5 startup trials, median pruner, box of 2 decades around the Eq. 12 centre, lambda_data = 1, 300 Adam steps per trial stage on stages 0, 4, 8, 12, 16, 20, 24 |
| Study budget | 15 trials, one account, both GPUs on one journal, 10.5 h cap; at least 10 complete trials to pass |
| Collocation batch | as r09: every node within 0.05 of the junction, every node within 0.02 of each contact, plus 32 uniform nodes; 64 devices per stage |
| Current-term batch | 16 training devices per step on their full dPV mesh |
| Final Adam | kernel F-Adam: pretraining then 2000 steps per stage, stages split over the kernel's GPUs, writes per-stage Adam-end models, lr 1e-4 cosine to 5e-6, grad-norm clip 1.0, no plateau switch |
| Final L-BFGS | kernel F-LBFGS: torch LBFGS from the per-stage Adam-end models, history 50, strong Wolfe line search, up to 500 evaluations per stage, Eq. 23 loss, same batch and lambda |
| Final seeds | 0, 1, 2; two kernels per seed, each under 10.5 h; Adam-end models handed off by branch commit to handoff-e6/ |
| Smoke | already run with 320 by 5 (e7ms); not repeated; timing check is the study log |
| Telemetry | history every 25 steps; checkpoint per stage and every 15 min; progress line with ETA in the Kaggle log |

Informe esperado:

| Material | Dispositivos de prueba | Mediana del error absoluto de PCE | IC 95 % | Mediana del error relativo de PCE | Error de Voc | Error de Jsc | Error de FF |
|---|---|---|---|---|---|---|---|
| E1 | | | | | | | |
| InP | | | | | | | |
| CdTe | | | | | | | |
| Si | | | | | | | |

| Comparación en E1 con κ ≤ 0.15 | Mediana del error relativo de PCE | Diferencia M menos A | IC 95 % | Cumple el margen de 0.5 |
|---|---|---|---|---|
| Red final de r09 (A) | | | | |
| Red M | | | | |

| Etapa del protocolo | Memoria pico de GPU | Tiempo por paso de Adam | Tiempo por evaluación de L-BFGS | Ensayos completos | Reloj |
|---|---|---|---|---|---|
| P | | | | | |
| F-Adam | | | | | |
| F-LBFGS | | | | | |

## Experiment [exp:E8] — Sistema mixto escalado de r13 con la red M de cinco salidas sobre dpvB2

- **Afirmación que sostiene:** con las corrientes escaladas como salidas de la red (Ec. 28 de r13), el sistema mixto escalado (Ecs. 29 y 30 de r13) entra en la pérdida con pesos uno (Ec. 32 de r13) sin que ningún término sature, y la corriente terminal leída en el contacto (Ec. 31 de r13) da la curva J-V de los cuatro materiales; el lote denso en la unión y en los contactos (Ec. 33 de r13) concentra la colocación donde los campos cambian (r13, Secciones 2 a 6).
- **Antecedentes que no se repiten:** E7 y sus diagnósticos (resultado registrado en E7). La formulación de r12 sobre dpvB2, con cualquiera de los tres métodos de pesos medidos, no es un brazo de E8.
- **Hipótesis:**
  - H1, entrenabilidad: en cada etapa, durante Adam, la suma de los términos de continuidad y de relación de corriente baja al menos un orden de magnitud respecto de su valor en θ_pre, y el término de datos no supera el doble de su valor en θ_pre.
  - H2, precisión: la mediana sobre la prueba del error absoluto de PCE, promediado por dispositivo sobre las tres semillas, es a lo sumo 1 punto porcentual en cada material.
  - H3, aporte de la física: el error relativo de PCE de la red final es menor que el de θ_pre, la misma red solo pre-entrenada con datos, en la regla de decisión común.
- **Variables:**
  - Independiente: el brazo, red final (pre-entrenamiento, Adam y L-BFGS sobre la Ec. 32 de r13) frente a control (θ_pre de la misma semilla, solo la Ec. 18 de r13); el material como factor de lectura.
  - Dependientes:
    - error absoluto y relativo de PCE por dispositivo, con la corriente de la Ec. 31 de r13, y la misma PCE con la Ec. 20 como control del lector;
    - error de Voc, Jsc y FF;
    - error de corriente terminal por etapa;
    - error de campo de la Ec. 18 de r13, potenciales y corrientes por separado;
    - cada término de la Ec. 32 de r13 por etapa al inicio y al final de cada fase;
    - fracción del error de campo y de cada residuo que cae en la ventana de la unión, en las de los contactos y en el volumen;
    - bandera de divergencia, memoria pico de GPU y tiempo por paso.
  - Controladas: la red de 256 por 5 con cinco salidas (267781 parámetros), la partición, la precisión float64, el lote de la Ec. 33 de r13 y la malla de etapas de la Ec. 27 de r13.
- **Datos y particiones:** la base dpvB2 de la declaración **Dataset**, con la partición de `split_m.csv` restringida al origen dpvB2: 1384 de entrenamiento, 175 de validación y 172 de prueba. Los extremos de la Ec. 25 de r13 se miden sobre esa partición de entrenamiento. Las corrientes de referencia son las que ∂PV guarda en los puntos medios de la malla, divididas por J_gen del dispositivo. La prueba se evalúa una sola vez, al final.
- **Comprobación previa sin GPU:** antes del humo, sobre los perfiles de ∂PV de diez dispositivos de entrenamiento por material, cada residuo de las Ecs. 29 y 30 de r13 queda en su piso de malla y la Ec. 31 coincide con la Ec. 20 dentro del piso de cuadratura; la implementación tiene una prueba de invariante por cada ecuación de r13 que toca.
- **Protocolo:** tres etapas en orden, cada una lanzada con autorización del operador. Una etapa no se lanza si la anterior no cumple su regla de paso.
  - **S, humo.** Una semilla (0), una cuenta, a lo sumo 1 h: pre-entrenamiento de 100 pasos por etapa en las etapas 0, 8 y 16, 200 pasos de Adam y 50 evaluaciones de L-BFGS en esas etapas.
  - **F-Adam.** Tres semillas (0, 1 y 2). Por semilla: el pre-entrenamiento con la Ec. 18 de r13 en todas las etapas, que escribe θ_pre (el control), y 2000 pasos de Adam por etapa sobre la Ec. 32 de r13. Las etapas se reparten entre las GPU del kernel, porque cada etapa arranca de su propia θ_pre. Si el humo proyecta más de 10.5 h por kernel, las etapas de una semilla se reparten en más kernels antes del lanzamiento, sin cambiar la red ni los pasos.
  - **F-LBFGS.** Hasta 500 evaluaciones de L-BFGS por etapa desde el modelo al final de Adam de esa etapa, con la misma pérdida y el mismo lote; los modelos viajan por un commit de la rama a `handoff-e6/`.
- **Regla de paso del humo:** ningún NaN ni infinito; en las tres etapas la pérdida total baja en Adam y en L-BFGS; ningún término de la Ec. 32 de r13 sube más de diez veces durante Adam; y la proyección de tiempo cabe en los kernels declarados.
- **Success criterion:** E8 sostiene r13 solo si se cumplen H1 en todas las etapas de las tres semillas, H2 en los cuatro materiales y ninguna semilla diverge. H3 se decide con la regla de decisión común y se reporta aunque las otras fallen. Si H1 falla, el resultado se lee como falla de la formulación de r13 y vuelve a deliberación, sin probar métodos de pesos. El Si se reporta aparte. Si las ventanas de los contactos no concentran más error por nodo que el volumen, el ensanchamiento de los contactos vuelve a deliberación.
- **Prioridad:** core.
- **Costo estimado:**
  - S: hasta 1 h de una GPU.
  - F-Adam: 29 etapas por 2000 pasos son unos 58000 pasos por semilla. Con el tiempo de 1.1 s por paso medido en los diagnósticos de E7 y un lote unas 1.4 veces mayor, unas 25 h de GPU por semilla más el pre-entrenamiento, unas 13 h de pared en dos GPU: dos kernels por semilla. El humo corrige esta cifra antes del lanzamiento.
  - F-LBFGS: hasta 29 por 500 evaluaciones por semilla, un kernel aparte de a lo sumo 10.5 h.
  - Total: unos nueve kernels de a lo sumo 10.5 h, repartidos entre las cuentas con cuota.

| Parameter | Value |
|---|---|
| Network | MLP 256 by 5, tanh, float64, input 12 (x_hat and 11 normalized parameters of Eq. 25 of r13), five outputs: phi, phi_n, phi_p with the ansatz of Eq. 3, and two linear current outputs with the ansatz of Eq. 28; 267781 parameters |
| Base | dpvB2 origin only: 1731 devices, 1384 / 175 / 172 |
| Loss | Eq. 32 of r13: P, Cn, Cp, Kn, Kp, Bn, Bp of Eqs. 29-30 plus data (Eq. 18) plus current (Eq. 23), every weight 1, fixed in every phase |
| Scales | N* = max abs Ndop per device; G_bar = integral of G; J_gen = G_bar / delta; s_K = 58.1 (rms slope of phi_n, phi_p over the training split); beta from S, n_eq, p_eq and J_gen per device |
| Collocation batch (Eq. 33) | w_j = 0.05 (every node within 0.05 of the junction, 50 nodes), w_c = 0.05 (every node within 0.05 of each contact, 25 nodes each), k = 32 uniform nodes from the rest; 132 nodes per device; window density about 12.5 times the bulk density on the 500-node mesh; 64 devices per stage |
| Current-term batch | 16 training devices per step on their full dPV mesh |
| Pretraining | Eq. 18 of r13 alone (fields and currents) from a random initialization, 500 Adam steps per stage, lr 1e-4 cosine to 5e-6 as in E7 |
| Final Adam | 2000 steps per stage, lr 1e-4 cosine to 5e-6, grad-norm clip 1.0, no plateau switch |
| Final L-BFGS | torch LBFGS, history 50, strong Wolfe line search, up to 500 evaluations per stage, same loss and batch |
| Seeds | 0, 1, 2; one repetition per seed |
| Smoke | seed 0, stages 0, 8, 16; 100 pretraining steps, 200 Adam steps, 50 L-BFGS evaluations per stage; at most 1 h |
| Telemetry | every term of Eq. 32 every 25 steps; per-window error shares at each phase end; checkpoint per stage and every 15 min; progress line with ETA in the Kaggle log |

Informe esperado:

| Material | Dispositivos de prueba | Mediana del error absoluto de PCE, red final | Mediana del error absoluto de PCE, control | Diferencia | IC 95 % | Error de Voc | Error de Jsc | Error de FF |
|---|---|---|---|---|---|---|---|---|
| E1 | | | | | | | | |
| InP | | | | | | | | |
| CdTe | | | | | | | | |
| Si | | | | | | | | |

| Término de la pérdida | Valor en θ_pre | Final de Adam | Final de L-BFGS | Cociente de bajada | Cumple H1 |
|---|---|---|---|---|---|
| Poisson | | | | | |
| Continuidad de n | | | | | |
| Continuidad de p | | | | | |
| Relación de corriente de n | | | | | |
| Relación de corriente de p | | | | | |
| Contactos | | | | | |
| Datos | | | | | |
| Corriente terminal | | | | | |

| Ventana del lote | Fracción de nodos | Fracción del error de campo | Fracción del residuo de continuidad | Fracción del residuo de relación de corriente |
|---|---|---|---|---|
| Unión | | | | |
| Contacto en x̂ = 0 | | | | |
| Contacto en x̂ = 1 | | | | |
| Volumen | | | | |

| Etapa del protocolo | Memoria pico de GPU | Tiempo por paso de Adam | Tiempo por evaluación de L-BFGS | Kernels | Reloj |
|---|---|---|---|---|---|
| S | | | | | |
| F-Adam | | | | | |
| F-LBFGS | | | | | |

## Experiment [exp:E9] — Red única con V de entrada, contornos en la salida y combinaciones de Poisson con relación de corriente y continuidad

- **Afirmación que sostiene:** con una sola red que recibe la posición, los parámetros del dispositivo y la tensión, y con las seis condiciones de frontera impuestas en la transformación de la salida, agregar a los datos Poisson junto con la relación de corriente, Poisson junto con la continuidad, o las tres ecuaciones, reduce el error de la curva J-V en dispositivos que la red no vio respecto de la misma red entrenada solo con datos (r14).
- **Resultado registrado de E8 (2026-11-15), que motiva E9:** el humo e8smoke corrió 29 etapas, 150 pasos de pre-entrenamiento por etapa con lr 1e-3 y 500 pasos de Adam por etapa, sin divergencias y con unos 8.2 min por etapa en una T4. La física bajó (mediana del cociente final sobre inicial: 2.6e-3 en Kn, 1.4e-2 en Cn, 0.11 en P), pero el término de datos de campos subió en las 29 etapas con mediana 7.3 veces, y la mediana del error absoluto de PCE de validación de la red final quedó por encima de la del control θ_pre en los cuatro materiales (InP 1.03 pp frente a 0.62 pp; CdTe 0.39 frente a 0.31; E1gen 1.08 frente a 0.93; Si 0.58 frente a 0.47). H1 y H3 de E8 no se cumplen y F-Adam y F-LBFGS de E8 no se lanzan. Diagnósticos locales posteriores: los residuos de las Ecs. 29 y 30 de r13 sobre los campos exactos de ∂PV quedan entre 1e-11 y 1e-6, y renovar el lote en cada paso o calentar la tasa de aprendizaje no evitó la subida del término de datos. La literatura ingerida (ragan2026, riganti2025, cai2024, pankaczy2026) entrena física en un dispositivo por corrida y sin datos; ninguna entrena física sobre un modelo paramétrico de muchos dispositivos.
- **Hipótesis:**
  - H1: al menos uno de los brazos con física tiene una mediana del error absoluto de la curva J-V de validación menor que la del control, en al menos tres de los cuatro materiales.
  - H2: el término de datos al final del entrenamiento con física no supera el doble de su valor en θ_pre.
- **Variables:**
  - Independiente: el brazo. Control: θ_pre seguido del mismo número de pasos de Adam con solo el término de datos. PK: datos más Poisson más las dos relaciones de corriente. PC: datos más Poisson más las dos continuidades. PKC: datos más las cinco ecuaciones. El material es factor de lectura.
  - Dependientes, todas en error absoluto y por dispositivo de validación: la curva J-V (raíz del error cuadrático medio de J sobre las tensiones del dispositivo, en mA/cm²), Jsc (mA/cm²), Voc (V), FF (puntos porcentuales) y PCE (puntos porcentuales); cada término de la pérdida al inicio y al final de cada fase; tiempo por paso y memoria pico de GPU. No se calculan métricas relativas.
  - Controladas: la red, la transformación de salida, la normalización, el lote, la semilla, los pasos y la tasa de aprendizaje son iguales en los cuatro brazos; los cuatro arrancan del mismo θ_pre de su semilla.
- **Datos y particiones:** el origen dpvB2 con la partición de `split_m.csv` (1384 de entrenamiento, 175 de validación, 172 de prueba). La partición es por dispositivo: la curva entera de un dispositivo está en un solo conjunto. Dentro del entrenamiento, los lotes mezclan puntos de cualquier dispositivo y tensión. Un dispositivo de validación o prueba con algún parámetro fuera del rango del entrenamiento, o con Voc mayor que la tensión máxima del entrenamiento, se reporta aparte como fuera de dominio. La prueba se evalúa una sola vez, al final de las cuatro semillas.
- **Red y salida (r14):**
  - Entradas: s = x/L en [0, 1], los 11 parámetros normalizados del dispositivo y V/V_max, con V_max la mayor tensión de la partición de entrenamiento. Red de 256 por 5, tanh, float64, cinco salidas crudas N_φ, N_n, N_p, u_n, u_p.
  - Transformación de salida con las seis condiciones de frontera exactas: φ̃(s) = (1 − s) φ̃_eq(0) + s (φ̃_eq(1) + Ṽ) + s(1 − s) N_φ; φ̃_n = N_n; φ̃_p = N_p; Ĵ_n(s) = (1 − s)[Ŝ_n0 n̂_eq(0)(exp(φ̃_n(0)) − 1) + s u_n]; Ĵ_p(s) = s[Ŝ_pL p̂_eq(1)(exp(−(φ̃_p(1) + Ṽ)) − 1) + (1 − s) u_p]. Los potenciales de contacto se calculan con la fórmula óhmica de `bcond.py` (lado n: −χ̃ + ln(N̂_D/N̂_c); lado p: −χ̃ − Ẽ_g − ln(N̂_A/N̂_v)), y n̂_eq, p̂_eq salen de ellos; la red no los aprende.
  - Normalización: las escalas globales de ∂PV (V_T, N0 = 1e19 cm⁻³, μ0 = 1 cm²/Vs, longitud de Debye L0, t0, v0, J0, G0); los parámetros de cada dispositivo son constantes por dispositivo; el dopaje se toma como lo construye hoy el cargador del repositorio, sin cambiarlo; δ = L0/L por la regla de la cadena al pasar a s.
  - Unidades al cargar: φ, φ_n, φ_p, φ_eq, J_n, J_p y G de ∂PV ya vienen adimensionales y no se reescalan; V viene en voltios y se divide por V_T; la corriente terminal viene en A/cm² y se compara con J0 Ĵ_n(0).
- **Residuos (r14):** Poisson ε_r δ² d²φ̃/ds² − (n̂ − p̂ − N̂_dop); relaciones de corriente Ĵ_n − μ̂_n n̂ δ dφ̃_n/ds y Ĵ_p − μ̂_p p̂ δ dφ̃_p/ds; continuidades δ dĴ_n/ds − (R̂ − Ĝ) y δ dĴ_p/ds + (R̂ − Ĝ); n̂ y p̂ por Boltzmann y R̂ con SRH, radiativa y Auger, todo con las magnitudes normalizadas. La corriente terminal J(V) = J0 Ĵ_n(0) no entra en la pérdida; se usa para la curva J-V.
- **Muestreo de colocación por (dispositivo, tensión):** todos los nodos de la ventana de ancho 0.30 centrada en la unión de cada dispositivo, todos los nodos a menos de 0.05 de cada contacto, y 32 nodos al azar del resto, renovados en cada paso; unos 232 de los 500 nodos de la malla.
- **Protocolo:**
  - Pre-entrenamiento: 300 épocas solo con el término de datos (los tres potenciales y las dos corrientes contra ∂PV en los nodos muestreados), donde una época recorre una vez los 1384 dispositivos de entrenamiento en lotes de 64 dispositivos con todas sus tensiones; Adam, lr 1e-3 con coseno hasta 5e-6, recorte de norma 1.0. Escribe θ_pre de la semilla.
  - Normalización única de los pesos, en θ_pre y antes de la fase con física: para cada término i se mide su valor medio L_i sobre un lote fijo de 64 dispositivos y se fija λ_i = 10^(−⌊log10 L_i⌋), de modo que cada término empieza de orden uno; el término de datos recibe además un factor 10, λ_d = 10 · 10^(−⌊log10 L_d⌋), para que tenga más peso de base. Por ejemplo, datos en 1e-4 llevan λ_d = 1e5 y Poisson en 1e2 lleva λ_P = 1e-2. Los λ quedan fijos el resto del entrenamiento y se registran.
  - Fase con física: 3000 pasos de Adam desde θ_pre, lr 1e-4 con coseno hasta 5e-6, recorte de norma 1.0, lote de 64 dispositivos con todas sus tensiones y el muestreo de colocación de arriba. El control corre los mismos 3000 pasos con λ_d y sin física.
  - Telemetría cada 25 pasos: cada término, el total, y en validación el error absoluto de J, Jsc, Voc, FF y PCE; checkpoint cada 15 min y al final de cada fase.
  - Ejecución: un brazo por GPU. Ahora se lanza una semilla (0): los cuatro brazos en dos kernels de dos GPU, con autorización del operador. Las semillas 1, 2 y 3 se lanzan solo si la semilla 0 cumple la regla de paso.
- **Regla de paso de la semilla 0:** ningún NaN ni infinito en los cuatro brazos; el pre-entrenamiento termina con el término de datos menor que al inicio; la proyección de tiempo de un brazo cabe en un kernel de 9 h.
- **Success criterion:** E9 sostiene r14 si, con las cuatro semillas, H1 se cumple con el intervalo de confianza del 95 % de la diferencia de medianas (brazo menos control, pareada por dispositivo y semilla) por debajo de cero en al menos tres materiales, y H2 se cumple en ese mismo brazo. Si ningún brazo cumple H1, el resultado se reporta como que la física no reduce el error de la curva en el modelo paramétrico, y la física de la tesis pasa al problema inverso.
- **Prioridad:** core.
- **Costo estimado:** el pre-entrenamiento son unos 6600 pasos y la fase con física 3000 pasos por brazo; con el tiempo por paso de E8 corregido por el lote de curvas enteras, el humo de la semilla 0 fija la cifra antes de lanzar las semillas 1 a 3. Cuatro semillas por cuatro brazos son 16 brazos de una GPU.

| Parameter | Value |
|---|---|
| Network | MLP 256 by 5, tanh, float64; inputs s, 11 normalized parameters, V/V_max; five raw outputs with the exact boundary transform of r14 |
| Arms | Control (data only), PK (data, Poisson, Kn, Kp), PC (data, Poisson, Cn, Cp), PKC (data and all five) |
| Pretraining | 300 epochs, data term only, 64 devices per batch with all their voltages, Adam lr 1e-3 cosine to 5e-6, clip 1.0 |
| Lambda | once at theta_pre: lambda_i = 10^(-floor(log10 L_i)); lambda_d = 10 * 10^(-floor(log10 L_d)); fixed afterwards |
| Physics phase | 3000 Adam steps, lr 1e-4 cosine to 5e-6, clip 1.0 |
| Collocation | window 0.30 centered on each device junction, 0.05 at each contact, 32 random nodes per step |
| Seeds | 0 now; 1, 2, 3 after the seed-0 pass rule |
| Hardware | one arm per T4 GPU |

Informe esperado:

| Material | Brazo | Dispositivos de validación | Error de la curva J-V | Error de Jsc | Error de Voc | Error de FF | Error de PCE | Diferencia con el control | IC 95 % |
|---|---|---|---|---|---|---|---|---|---|
| E1gen | | | | | | | | | |
| InP | | | | | | | | | |
| CdTe | | | | | | | | | |
| Si | | | | | | | | | |

| Brazo | Datos en θ_pre | Datos al final | Poisson inicio | Poisson final | Relación de corriente inicio | Relación de corriente final | Continuidad inicio | Continuidad final | Cumple H2 |
|---|---|---|---|---|---|---|---|---|---|
| Control | | | | | | | | | |
| PK | | | | | | | | | |
| PC | | | | | | | | | |
| PKC | | | | | | | | | |

| Fase | Tiempo por paso | Memoria pico de GPU | Reloj |
|---|---|---|---|
| Pre-entrenamiento | | | |
| Fase con física | | | |

## Experiment [exp:E9b] — E9 relanzado con las escalas de r15

- **Afirmación que sostiene:** la misma de E9, con la formulación de r15 (Ecs. 40 a 43): agregar a los datos Poisson con la relación de corriente, Poisson con la continuidad, o las tres ecuaciones, reduce el error de la curva J-V en dispositivos de validación respecto del control solo con datos.
- **Resultado registrado de E9 (2026-11-16):** seis semillas (0 a 5) en tres kernels de dos GPU, unas seis horas por semilla, los cuatro brazos sin valores no finitos y L-BFGS completo. El término de datos bajó en todos los brazos respecto de θ_pre (cociente entre 0.11 y 0.19), pero las corrientes en unidades de J0 son del orden de 1e-8 y su error quedó unas cien mil veces por encima de su valor; la mediana del error de la curva J-V de validación quedó entre 5.9e5 y 9.0e5 mA/cm² en todos los brazos y materiales, de modo que H1 no es evaluable. Los brazos con física bajaron el error de las corrientes entre cincuenta y ochenta veces más que el control. Diagnóstico: escala de las corrientes en la Ec. 37, sensibilidad exponencial del contacto de la Ec. 35 y conductancia relativa de nueve órdenes en la relación de corriente; corregidos en r15 y verificados sobre los campos exactos de ∂PV.
- **Hipótesis:** H1 y H2 de E9, sin cambios.
- **Variables:** las de E9. Brazos Control, PK, PC y PKC; dependientes en error absoluto: curva J-V (mA/cm²), Jsc (mA/cm²), Voc (V), FF y PCE (puntos porcentuales); cada término de la pérdida al inicio y al final de cada fase.
- **Datos y particiones:** el conjunto reducido `base_m6.h5`, solo dpvB2, partido por dispositivo (1384 de entrenamiento, 175 de validación, 172 de prueba). Por dispositivo se guardan 250 nodos fijos para todas sus tensiones: todos los de la ventana de ancho 0.30 centrada en la unión, todos los que están a menos de 0.05 de cada contacto y 50 más al azar con semilla fija; las corrientes se guardan en la interfaz a la derecha de cada nodo, donde ∂PV las calcula por Scharfetter-Gummel. Cada kernel arma el conjunto de forma determinista a partir del conjunto público de dpvB2, idéntico byte a byte al local.
- **Lotes:** el pre-entrenamiento y el control usan 64 dispositivos con todas sus tensiones y 64 de sus 250 nodos por paso; los brazos con física usan 16 dispositivos con todas sus tensiones y 32 nodos, porque con 64 dispositivos la segunda derivada en float64 no cabe en una T4.
- **Protocolo:** pre-entrenamiento de 300 épocas solo con datos desde cero, Adam lr 1e-3 con coseno hasta 5e-6 y recorte de norma 1.0; pesos fijados una vez con la Ec. 39 sobre 16 lotes; luego cada brazo desde θ_pre con 2000 pasos de Adam, lr 1e-4 con coseno hasta 5e-6, y L-BFGS de hasta 600 iteraciones con búsqueda de Wolfe sobre un lote fijo, con la misma pérdida. Telemetría cada 25 pasos con cada término por separado y el error de validación; checkpoint cada 15 minutos.
- **Ejecución:** una semilla por GPU, dos semillas por kernel en tres cuentas a la vez: semillas 0 y 1 en cuenta-kaggle-A, 2 y 3 en cuenta-kaggle-C, 4 y 5 en cuenta-kaggle-B, lanzadas el 2026-11-16 con autorización del operador. La prueba previa fue local (ocho dispositivos, brazos PKC y Control).
- **Success criterion:** el de E9: H1 con el intervalo de confianza del 95 % de la diferencia de medianas (brazo menos control, pareada por dispositivo y semilla) por debajo de cero en al menos tres materiales, y H2 en ese mismo brazo.
- **Prioridad:** core.
- **Costo estimado:** del orden de seis horas por semilla en una T4, medido en E9 con 3000 pasos de Adam; seis semillas en tres kernels.

| Parameter | Value |
|---|---|
| Formulation | r15, Eqs. 40 to 43 |
| Pretraining | 300 epochs from scratch, data term only |
| Adam | 2000 steps, lr 1e-4 cosine to 5e-6 |
| L-BFGS | at most 600 iterations, strong Wolfe, fixed batch |
| Seeds | 0 to 5, one per GPU |

| Material | Brazo | Error de la curva J-V | Error de Jsc | Error de Voc | Error de FF | Error de PCE | Diferencia con el control |
|---|---|---|---|---|---|---|---|
| E1gen | | | | | | | |
| InP | | | | | | | |
| CdTe | | | | | | | |
| Si | | | | | | | |

## Continuidad documental de E9 y E9b en VMP22

El [registro experimental de VMP22](../analysis/nightlab/VMP22/analisis/registro_experimental.md) reúne el procedimiento ejecutado, el origen de los presupuestos, los resultados y el criterio de selección para el artículo. El alcance de la evidencia VMP22 se fija por su operador discreto, su pérdida y su régimen de entrenamiento.

La secuencia documentada comprende el split fijo por dispositivo, el estudio interno de tres multiplicadores físicos con Optuna, la inicialización común de VMP18, el ajuste conjunto derivado de VMP20, la ablación factorial de tres términos físicos y la evaluación pareada en validación histórica y en un panel independiente de DeltaPV. El registro distingue el presupuesto fijado para cada ejecución del checkpoint seleccionado en validación. El control emparejado es el brazo con objetivo solo de datos.

Para la selección del modelo, se admite un margen de MAE de PCE frente al menor valor observado y se ordenan los brazos admisibles por el índice normalizado de residuos brutos de Poisson, Scharfetter–Gummel y continuidad, en la ventana común cercana a Vmp. El registro sitúa esta regla después de la inferencia. La sensibilidad usa el filtro histórico aplicado a las referencias. La evidencia corresponde a una semilla por brazo y una repetición por semilla. El remuestreo pareado agrupa cada ancla con sus perturbaciones del panel nuevo.

El simulador de referencia es ∂PV de Mann et al., Computer Physics Communications, 2022, y la búsqueda usa Optuna de Akiba et al., KDD 2019. La metodología de lectura emplea el remuestreo por grupos de Field y Welsh, 2007, y la selección por restricción ε. [Repositorio de ∂PV](https://github.com/romanodev/deltapv) [verified: 2026-11-25], [artículo de ∂PV](https://arxiv.org/abs/2105.06305) [verified: 2026-11-25], [Optuna](https://arxiv.org/abs/1907.10902) [verified: 2026-11-25], [remuestreo por grupos](https://doi.org/10.1111/j.1467-9868.2007.00593.x) [verified: 2026-11-25] y [restricción ε](https://link.springer.com/article/10.1007/s10878-025-01376-2) [verified: 2026-11-25].

## Experiment [exp:E10] — Ablación pareada de la conservación de corriente de VMP22

Pone a prueba la contribución del decodificador conservativo de la Sección 10 y la Ec. 45 de la propuesta r16 [tests:E10]. Los dos brazos usan las mismas corrientes terminales por cuadratura, contactos y receta de entrenamiento. La intervención libera exclusivamente un modo interior común. La pregunta es si imponer la suma constante mejora la predicción de las corrientes de portador en dispositivos reservados, con una diferencia aceptable en el error de PCE.

**Hipótesis.** El brazo conservativo tendrá menor error de los perfiles de corriente cerca del máximo de potencia en prueba y mantendrá un error absoluto medio de PCE dentro del margen preespecificado respecto al brazo liberado.

**Variables.** La variable independiente es la activación del modo común interior. Sean (b(s)=(s-s_a)(s_b-s)) y (j_n^C,j_p^C) las salidas de la Ec. 45 con la corriente terminal (T) obtenida mediante la cuadratura de generación menos recombinación. El brazo `conserved` devuelve ((j_n^C,j_p^C)). El brazo `released` devuelve ((j_n^C+b(s)w(s),j_p^C+b(s)w(s))). El modo (w) reutiliza la segunda fila de salida (índice 1) del MLP basal de cuatro salidas, que está disponible en la arquitectura compartida. Se ponen a cero sus pesos y sesgo en ambos brazos antes de entrenar. Los brazos emparejados comparten tensores iniciales, número de parámetros almacenados, contornos, primera evaluación y valor de (T). La condición (b(s_a)=b(s_b)=0) preserva las corrientes de contacto. Se verifican la igualdad de predicciones iniciales y el bloqueo en los contactos antes de aceptar una corrida. En `released`, continuidad proporciona gradiente al modo común. El contraste mide la contribución de imponer conservación interior con una cuadratura compartida. La sustitución de la cuadratura por una cabeza terminal aprendida queda fuera de este experimento.

**Datos y selección.** El entrenamiento usa los 1.566 dispositivos del reparto fijo Base B. Los 195 de validación histórica seleccionan `best.pt` desde la época 400 con MAE de PCE y 0,2 veces MAE de (V_{\mathrm{MPP}}), ambos divididos por sus escalas de entrenamiento. Los 196 de prueba reservada dan la comparación principal una vez congelados los cuatro checkpoints. La validación complementaria reúne esos 195 dispositivos históricos con las 179 referencias utilizables del panel ampliado. Se reportan los dos conjuntos por separado y la media conjunta sobre 374 dispositivos, con igual peso por dispositivo. Los históricos también se usaron para seleccionar los checkpoints, por lo que la validación conjunta no es una prueba independiente. En el panel se preservan los bloques de ancla. Se mantienen los UID, las escalas, la ventana y las reglas de admisión sin reajustar sobre prueba o panel.

**Entrenamiento y comparabilidad.** Cada par parte del checkpoint congelado VMP18 del paso 12.200. Se conservan el orden de lotes dentro de cada semilla, los ocho términos supervisados, las penalizaciones activas Poisson y continuidad de `pois-cont`, sus multiplicadores, calibración, rampa física y esquema de Adam de VMP22. El presupuesto es de 1.000 épocas exactas y 98.000 actualizaciones por corrida, con lotes de 16 dispositivos y hasta cuatro para la pérdida física. Se desactiva la parada por meseta. La prioridad es de ablación principal del artículo. El historial de VMP22 registró 40–50 s por época en operación concurrente. Como estimación de planificación, ese ritmo equivale a unas 11–14 h por brazo y 22–28 h por par en cola serial, antes de medir el rendimiento real del nuevo contraste. Se guardan el tiempo por corrida y los checkpoints en una carpeta propia de la estación.

**Métrica primaria.** Para cada dispositivo y semilla se calcula el MAE de (J_n) y (J_p) en mA/cm² respecto de DeltaPV. Se promedian por igual los dos portadores, las caras y los nueve sesgos de la ventana común alineada al MPP de referencia. Se promedian luego los dispositivos por igual en prueba. La diferencia pareada es el error de `released` menos el de `conserved`. Se reportan los dos valores, uno por semilla, y su media. Como métricas secundarias se reportan exactitud J–V completa y cerca del MPP, PCE en la ventana predicha, perfiles, residuos brutos locales de las tres familias y tiempo de inferencia bajo el mismo hardware y condiciones de medida. La corriente terminal de ambas curvas y la PCE usan la cuadratura (T). Se etiqueta por separado cualquier curva diagnóstica del promedio interior de (J_n+J_p). La variación espacial de (J_n+J_p) verifica la intervención y se presenta como diagnóstico estructural.

**Análisis.** Con semillas de entrenamiento 0 y 1 y una repetición por brazo y semilla, se reporta la permutación exacta pareada por cambio de signo de las dos diferencias de semilla como descriptiva. Para cuantificar variación entre dispositivos a checkpoints fijos, se remuestrean los pares por material con 20.000 réplicas y semilla 22. En el panel ampliado se preserva cada bloque de ancla y variantes. Se reportan la media pareada, el intervalo descriptivo y los efectos individuales por semilla. La permutación por signos con dos pares tiene un valor p bilateral mínimo de 0,50. Los dispositivos y las semillas se mantienen como unidades distintas. El alcance se redujo de tres a dos pares el 27 de noviembre de 2026, después de observar los resultados de las semillas 0 y 1.

**Success criterion:** la diferencia de MAE primario en prueba favorece estrictamente a `conserved` en las dos semillas y el MAE medio de PCE de `conserved` excede el de `released` como máximo 0,001 puntos porcentuales. El margen de PCE empleado antes en el análisis retrospectivo de VMP22 se fija para E10 antes de entrenar. Si falta un par completo o falla el criterio, se reporta explícitamente el alcance observado.

| Brazo | MAE de corrientes en prueba | MAE de PCE en prueba | MAE J–V terminal completo | Tiempo |
| --- | --- | --- | --- | --- |
| Conservación impuesta | | | | |
| Modo común liberado | | | | |

PINND utiliza un balance integrado de continuidad para leer la corriente terminal de una unión. Sirve de antecedente para distinguir la cuadratura compartida de la nueva intervención sobre corrientes de cara. El protocolo de Rathore et al. da un precedente para reportar variación entre semillas. E10 usa dos pares como evaluación exploratoria. [PINND, arXiv 2026](https://arxiv.org/html/2610.33133) [verified: 2026-11-25] · [Rathore et al., ICML 2024](https://proceedings.mlr.press/v235/rathore24a.html) [verified: 2026-11-25] · [Implementación de Rathore et al.](https://github.com/pratikrathore8/opt_for_pinns) [verified: 2026-11-25]

| Baseline | Repositorio | Publicación | Papel en E10 |
| --- | --- | --- | --- |
| DeltaPV de Mann et al. | [Repositorio DeltaPV](https://github.com/romanodev/deltapv) [verified: 2026-11-25] | Computer Physics Communications, 2022 | Referencia numérica compartida de las corrientes y la PCE |

## Experiment [exp:E11] — Formulación de VMP26 desde cero: brazo con física frente a control de datos

Pone a prueba si la física con escalas realistas, activa desde el primer paso, deja una red con residuos físicos menores sin perder exactitud de PCE frente a la misma red entrenada solo con datos [tests:E11]. VMP22 y VMP26 parten de pesos de VMP18, que a su vez vienen de VMP13; E11 es el primer entrenamiento de esta formulación sin ningún checkpoint previo.

**Hipótesis.** El brazo `all` tendrá un p95 de los residuos de Poisson y de continuidad, en escala realista, de la mitad o menos que el del brazo `control`, con un MAE de PCE como máximo un 10 % mayor.

**Variables.** La variable independiente es la presencia de la física en el gradiente. El brazo `all` minimiza datos más física; el brazo `control` minimiza solo datos y calcula los mismos términos físicos sobre los mismos lotes únicamente para el registro, sin gradiente. Se controlan la arquitectura de VMP22 con su decodificador duro (contactos y Robin exactos por construcción, corriente terminal T de la cuadratura de G − R), la inicialización aleatoria con la misma semilla, el orden de lotes, los puntos de física, el optimizador y el calendario de lr. Las variables dependientes son el MSE de las cinco salidas, los residuos en escala realista (mediana, p95 y RMSE), el MAE y el p95 de PCE, el error relativo de PCE, los dispositivos dentro del 1 % y el MAE de Vmp.

**Pérdida, idéntica a VMP26.** Datos: diez veces la suma sobre φ, φₙ, φₚ, Jₙ y Jₚ de la media de (e/s_c)², con s_c las cinco escalas fijas de VMP26, que son constantes de la pérdida y no pesos. Física: media simple de (r/τ)² en los 200 puntos de pilot23.draw, con Poisson dividido por max(n, p, |N|) y τ_P del 1 %, continuidad dividida por Gmax y τ_C del 1 %, y transporte como paso de cuasi-Fermi por celda con τ_T de 0,03 mV; nodos de la unión y del contacto excluidos. Pesos λ fijos: 10 para datos y 1 para física. Robin no entra a la pérdida ni se reporta. Nota de v22, escrita después de ver los resultados: el decodificador impone Jₙ + Jₚ = T con T constante en x, de modo que dJₚ/dx = −dJₙ/dx y el residuo de continuidad de huecos es, en cada punto, el de electrones con el signo cambiado. De los cinco términos físicos solo cuatro son independientes: la suma cuenta la continuidad dos veces y le da un peso efectivo de 2 frente a 1 de Poisson y de cada transporte. La pérdida entrenada no cambia; E12 aísla ese peso.

**Datos y selección.** Entrenamiento con las 1.566 curvas del reparto fijo base_fixed, estados de la ventana MPP, lotes de 64. La validación en cada época usa los 195 dispositivos de validación de base_fixed como un solo conjunto, con igual peso por dispositivo; el panel ampliado de 179 se dejó fuera por decisión del operador para reducir el tiempo de cada época. Los 196 de prueba no se tocan. `best_pce.pt` se elige por el MAE de PCE de los 195; `best_phys.pt`, por la suma de los p95 de Poisson y continuidad.

| Parameter | Valor |
| --- | --- |
| Épocas | 500, con 221 actualizaciones por época |
| Optimizador | Adam, recorte de gradiente 1 |
| Learning rate | calentamiento lineal de 1 época y coseno de 1e-4 a 2e-6 en el último paso, verificado paso a paso con el LambdaLR del script |
| Semilla | 1, una repetición por brazo |
| Escalas de datos | φ 0,00865; φₙ 0,01467; φₚ 0,00936; Jₙ 0,001645; Jₚ 0,001681 |
| τ de física | Poisson 1 %, continuidad 1 %, transporte 0,03 mV |
| Checkpoints | last, best_pce, best_phys y una copia cada 100 épocas |

El coseno sin reinicios sigue a Loshchilov y Hutter ([SGDR, ICLR 2017](https://arxiv.org/abs/1608.03983v5) [verified: 2026-11-29]). Se excluyen los reinicios porque subir de nuevo el lr a 1e-4 sobre una red ya ajustada la degradó en VMP25. El pico de 1e-4 y el piso del 2 % son los de VMP18 y VMP22; el piso de 2e-6 se verificó estable en VMP26.

**Análisis.** Una semilla y una repetición por brazo. La comparación entre brazos se hace por dispositivo con el test de rangos con signo de Wilcoxon pareado sobre los 195 dispositivos, para el error de PCE y para el p95 por dispositivo de cada residuo, en `best_pce.pt` y en la última época. VMP22 `all` (p95 de Poisson 2,91 %, continuidad 1,00 %, MAE de PCE 0,0077 pp en los 195) se reporta como referencia y no como criterio. Desde v22 la continuidad se reporta y se contrasta como un solo residuo, porque sus dos términos son iguales en valor absoluto; los contrastes de residuos son cuatro: Poisson, continuidad, transporte n y transporte p. El transporte es una variable dependiente secundaria, sin umbral, y no entra al criterio.

**Success criterion:** con `best_pce.pt`, el p95 de Poisson y el de continuidad del brazo `all` sobre los 195 dispositivos de validación son a lo sumo la mitad de los del brazo `control`, y el MAE de PCE de `all` es a lo sumo 1,10 veces el de `control`.

**Prioridad y costo.** Núcleo. Los dos brazos corren en paralelo en la RTX A5000. Medido en las primeras épocas en paralelo: unos 92 s de entrenamiento por época en `all` y unos 47 s en `control`, más la validación; las 500 épocas toman del orden de 14 horas en `all` y 8 en `control`.

| Brazo | MAE PCE (pp) | p95 Poisson | p95 continuidad | RMSE transporte n/p (mV) | MAE Vmp (mV) | Dentro del 1 % |
| --- | --- | --- | --- | --- | --- | --- |
| `all`, best_pce | | | | | | |
| `control`, best_pce | | | | | | |
| `all`, última época | | | | | | |
| `control`, última época | | | | | | |

| Comparación pareada en los 195 | Diferencia mediana `all` − `control` | Wilcoxon |
| --- | --- | --- |
| Error de PCE | | |
| p95 de Poisson por dispositivo | | |
| p95 de continuidad por dispositivo | | |

![Curvas por época de pérdidas de entrenamiento, MAE de PCE y p95 de residuos de ambos brazos](figures/e11_curvas.png)

**Amenazas propias.** Con una semilla no se mide la varianza entre inicializaciones; la diferencia de dos semillas de E10 sirve de escala de lo que una semilla puede mover. Al inicio los términos físicos pesan mucho más que los de datos y pueden dominar las primeras épocas del brazo `all`; el registro por época lo muestra y no se corrige durante la corrida. Las escalas de datos provienen del error de VMP22 y fijan el peso relativo entre datos y física, no los pesos de la red.

### Enmienda v20 — reevaluación en la ventana MPP sin reentrenar

Esta enmienda se escribe después de ver los resultados de E11 y se declara como tal. No cambia la hipótesis, la pérdida ni el entrenamiento; cambia el dominio de evaluación y la elección del checkpoint. El operador fijó el objetivo: que la red cumpla la física y prediga bien cerca del Vmp; la extrapolación a voltajes fuera de la ventana queda fuera del alcance de E11 y se reporta solo como limitación.

**Motivo.** Los residuos y el error de las cinco salidas ya se midieron sobre los estados de la ventana MPP. La PCE de validación por época, la elección de `best_pce.pt` y las figuras de mérito de la evaluación final se leyeron de la J–V completa con el lector del primer cruce por cero. El diagnóstico offline (E11/DIAG_COLAPSO.md) ubicó los cambios de signo de la corriente terminal del control en V de 0 a 0,15 V, muy por debajo de la ventana, donde la recombinación predicha crece sin control. La selección de `best_pce.pt` quedó dominada por esos colapsos.

**Dominio de evaluación.** Los nueve voltajes de la ventana MPP de cada dispositivo, los mismos estados del entrenamiento. La ventana está centrada en el Vmp verdadero; su ubicación viene del oráculo y el valor de J es predicho, por eso la medida se llama PCE en la ventana y no PCE predicha de extremo a extremo. PCE en la ventana: potencia máxima del spline cuadrático por tramos de `calcPmax` de dPV sobre los nueve voltajes, dividida por la potencia incidente, con el mismo lector para la J predicha y la J guardada; Vmp en la ventana: el voltaje de la grilla con mayor V·J. Nota de v26: hasta v25 este párrafo decía «máximo de V·J sobre los nueve voltajes» y «el voltaje de ese máximo»; el código de la evaluación siempre usó el spline para la PCE y la grilla para el Vmp. Residuos, salidas y J–V se reportan sobre los mismos estados.

**Checkpoints y selección.** Por brazo se reevalúan los checkpoints guardados ep100, ep200, ep300, ep400, last, best_pce y best_phys, sin reentrenar. Se elige por brazo el de menor MAE de PCE en la ventana sobre los 374 dispositivos de validación; en empate, la época mayor. Los valores de last y best_pce en la ventana ya se vieron durante el diagnóstico; la regla se fija aquí antes de evaluar el resto.

**Comparación.** Los dos checkpoints elegidos se comparan física contra control sobre los 374 dispositivos de validación. La validación es un solo conjunto: los 195 de validación de base_fixed y los 179 utilizables del panel ampliado, con igual peso por dispositivo; nunca se separan en la selección, el criterio, las tablas ni las figuras. La validación por época del entrenamiento usó solo los 195 por tiempo, decisión del operador; toda evaluación posterior al entrenamiento usa los 374. Los 196 de prueba no se tocan. Se repite el Wilcoxon pareado por dispositivo del protocolo y se desagrega el error por material (CdTe, E1gen, InP, Si). Las gráficas de dispersión de predicho frente a verdadero cubren los 374 dispositivos.

- **Success criterion:** con los checkpoints elegidos por esta enmienda, el p95 de Poisson y el de continuidad del brazo `all` sobre los 374 dispositivos de validación son a lo sumo la mitad de los del brazo `control`, y el MAE de PCE en la ventana de `all` es a lo sumo 1,10 veces el de `control`. Es el mismo umbral de E11 aplicado al dominio corregido.

| Parameter | Valor |
| --- | --- |
| Checkpoints por brazo | ep100, ep200, ep300, ep400, last, best_pce, best_phys |
| Voltajes de evaluación | 9 por dispositivo, ventana MPP |
| Selección | menor MAE de PCE en la ventana, 374 de validación |
| Dispositivos de validación | 374, un solo conjunto |
| Reentrenamiento | ninguno |

| Brazo | Checkpoint elegido | MAE PCE en la ventana | p95 Poisson | p95 continuidad | MAE φ | MAE Jₙ |
| --- | --- | --- | --- | --- | --- | --- |
| `all` | | | | | | |
| `control` | | | | | | |

| Material | MAE PCE `all` | MAE PCE `control` | p95 Poisson `all` | p95 Poisson `control` |
| --- | --- | --- | --- | --- |
| CdTe | | | | |
| E1gen | | | | |
| InP | | | | |
| Si | | | | |

![Dispersión de PCE, Vmp y residuos predichos frente a verdaderos en la ventana MPP, 374 dispositivos](figures/e11_ventana_dispersion.png)

**Amenazas de la enmienda.** Es un análisis posterior a ver resultados: elegir el dominio después de conocer el fallo puede favorecer a un brazo, y por eso la regla de selección es la misma para ambos y se reportan todos los checkpoints. Sigue habiendo una sola semilla. La ventana centrada en el Vmp verdadero no evalúa si la red ubica el MPP por sí sola. El peso doble de la continuidad en la pérdida se identificó después de ver los resultados; puede haber trasladado capacidad de la red desde el transporte hacia la continuidad, y E12 lo pone a prueba en lugar de suponerlo.

## Experiment [exp:E12] — E11 `all` con un solo término de continuidad: ablación del peso doble

Pone a prueba si el brazo `all` de E11 cedió en el residuo de transporte porque su pérdida contaba la continuidad dos veces [tests:E12]. Es una ablación de E11: entrena desde cero solo el brazo con física, con la pérdida de E11 menos el término de continuidad de huecos, y se compara con los brazos `all` y `control` de E11, que se reutilizan sin reentrenar.

**Hipótesis.** Con un solo término de continuidad, el p95 por dispositivo de los residuos de transporte n y p de E12 será menor que el de E11 `all`, en la ventana MPP y sobre los 374 dispositivos de validación.

**Variables.** La variable independiente es el número de términos de continuidad en la pérdida: dos en E11 `all` (electrones y huecos, iguales en valor absoluto por construcción) y uno en E12 (electrones). Se controlan la arquitectura de VMP22 con su decodificador duro, la inicialización aleatoria con la semilla 1, el orden de lotes, los 200 puntos de física, las escalas de datos, los τ, el optimizador, el calendario de lr y las 500 épocas. Las variables dependientes son las de E11: MSE de las cinco salidas, residuos en escala realista (mediana, p95 y RMSE) de Poisson, continuidad y transporte n y p, MAE y p95 de PCE en la ventana, error relativo de PCE, dispositivos dentro del 1 % y MAE de Vmp en la ventana.

**Pérdida.** Datos idénticos a E11: diez veces la suma sobre φ, φₙ, φₚ, Jₙ y Jₚ de la media de (e/s_c)², con las mismas escalas fijas. Física: Poisson, continuidad de electrones, transporte n y transporte p, cada uno como media de (r/τ)² en los 200 puntos de pilot23.draw, con los mismos divisores de E11 (Poisson entre max(n, p, |N|) con τ_P del 1 %, continuidad entre Gmax con τ_C del 1 %, transporte como paso de cuasi-Fermi por celda con τ_T de 0,03 mV) y los mismos nodos de la unión y del contacto excluidos. Pesos λ fijos: 10 para datos y 1 para cada término físico. El residuo de continuidad de huecos se sigue calculando y registrando sin gradiente, para comprobar en cada época que coincide con el de electrones. Robin no entra a la pérdida ni se reporta.

**Datos, entrenamiento y selección.** Entrenamiento desde cero: inicialización aleatoria con semilla 1, sin checkpoint, el mismo sorteo inicial de E11; mismo orden de lotes y mismos puntos de física. Las 1.566 curvas del reparto fijo base_fixed, estados de la ventana MPP, lotes de 64. La validación por época y los checkpoints guardados repiten los de E11, para que las curvas por época se comparen con las de E11; no deciden la selección final. La evaluación final es la de la enmienda v20 de E11: los nueve voltajes de la ventana MPP, los 374 dispositivos de validación como un solo conjunto, reevaluación de ep100, ep200, ep300, ep400, last, best_pce y best_phys, y elección del checkpoint de menor MAE de PCE en la ventana (en empate, la época mayor). De E11 se usan los checkpoints que esa misma regla eligió. Los 196 de prueba no se tocan. Corre en la estación de trabajo RTX A5000, lanzado con el lanzador habitual y solo con la autorización del operador.

**Análisis.** Una semilla y una repetición. Comparación pareada por dispositivo con Wilcoxon bilateral sobre los 374 dispositivos, de E12 frente a E11 `all` y de E12 frente a E11 `control`, para el p95 por dispositivo de Poisson, continuidad, transporte n y transporte p, y para el error de PCE en la ventana. La continuidad se reporta como un solo residuo. Se desagrega por material (CdTe, E1gen, InP, Si). Las curvas por época de los términos de pérdida muestran un solo término de continuidad en E11 y en E12.

- **Success criterion:** con los checkpoints elegidos por la regla de la enmienda v20, el p95 por dispositivo del residuo de transporte n y el de transporte p de E12 son menores que los de E11 `all`, con Wilcoxon pareado bilateral sobre los 374 dispositivos de validación a α = 0,05 y mediana de la diferencia E12 − E11 `all` negativa, en las dos ecuaciones.

**Lectura secundaria, declarada antes de correr.** Si además el transporte n y p de E12 no es peor que el de E11 `control` (Wilcoxon bilateral sin diferencia a α = 0,05, o diferencia a favor de E12), el peso doble explica toda la cesión en transporte; si E12 mejora frente a E11 `all` pero sigue peor que E11 `control`, la explica solo en parte. Se reportan además el costo en Poisson, continuidad y MAE de PCE en la ventana frente a E11 `all`, y el criterio de E11 frente a `control` (p95 de Poisson y de continuidad a lo sumo la mitad, MAE de PCE en la ventana a lo sumo 1,10 veces) aplicado a E12.

**Prioridad y costo.** Ablación. Un brazo en la RTX A5000, del orden de 14 horas como E11 `all`, porque los cinco residuos se siguen calculando. A lo sumo dos corridas propias a la vez en la estación.

| Parameter | Valor |
| --- | --- |
| Épocas | 500, con 221 actualizaciones por época |
| Optimizador | Adam, recorte de gradiente 1 |
| Learning rate | calentamiento lineal de 1 época y coseno de 1e-4 a 2e-6 en el último paso, como E11 |
| Semilla | 1, una repetición, desde cero |
| Escalas de datos | φ 0,00865; φₙ 0,01467; φₚ 0,00936; Jₙ 0,001645; Jₚ 0,001681 |
| τ de física | Poisson 1 %, continuidad 1 %, transporte 0,03 mV |
| Términos físicos con gradiente | Poisson, continuidad de electrones, transporte n, transporte p |
| Pesos λ | datos 10, cada término físico 1 |
| Checkpoints | last, best_pce, best_phys y una copia cada 100 épocas |
| Comparadores | E11 `all` y E11 `control`, sin reentrenar |

| Brazo | Checkpoint elegido | MAE PCE en la ventana | p95 Poisson | p95 continuidad | p95 transporte n (mV) | p95 transporte p (mV) | Dentro del 1 % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E12, un término de continuidad | | | | | | | |
| E11 `all`, dos términos | | | | | | | |
| E11 `control` | | | | | | | |

| Comparación pareada en los 374 | Mediana E12 − E11 `all` | Wilcoxon frente a E11 `all` | Mediana E12 − E11 `control` | Wilcoxon frente a E11 `control` |
| --- | --- | --- | --- | --- |
| p95 de transporte n por dispositivo | | | | |
| p95 de transporte p por dispositivo | | | | |
| p95 de Poisson por dispositivo | | | | |
| p95 de continuidad por dispositivo | | | | |
| Error de PCE en la ventana | | | | |

| Material | p95 transporte n E12 | p95 transporte n E11 `all` | p95 transporte p E12 | p95 transporte p E11 `all` |
| --- | --- | --- | --- | --- |
| CdTe | | | | |
| E1gen | | | | |
| InP | | | | |
| Si | | | | |

![Curvas por época de los términos de pérdida de E12 y de E11 `all`, con un solo término de continuidad](figures/e12_curvas.png)

**Amenazas propias.** Quitar un término también reduce el peso total de la física frente a los datos, de cinco a cuatro términos frente a diez veces los datos; la intervención reduce a la mitad el peso de la continuidad y, a la vez, baja un poco el peso total de la física. Escalar los cuatro términos por 5/4 para conservar el total habría cambiado los pesos de la física y queda fuera. Con una sola semilla, el emparejamiento con E11 `all` (mismo sorteo inicial, mismo orden de lotes y mismos puntos de física) deja la pérdida como única diferencia declarada, pero el no determinismo de la GPU introduce una variación entre corridas que no se mide, y un efecto pequeño no se puede separar de ella. El checkpoint se elige por PCE en la ventana y no por transporte, para no sesgar el criterio. El diseño se escribió después de ver los resultados de E11 y se declara como tal.

**Resultado registrado de E12 (2026-12-01), criterio no cumplido.** El brazo terminó las 500 épocas y se evaluó por la regla de la enmienda v20 en los 374 dispositivos de validación; se eligió best_phys de la época 499, con MAE de PCE en la ventana de 0,01618 pp, frente a 0,01615 pp de E11 `all` (best_pce, época 487) y 0,01548 pp del control (best_phys, época 495). El p95 por dispositivo de transporte n bajó frente a E11 `all` (E12 menor en 271 de 374 dispositivos, Wilcoxon p = 4,9e-24, mediana de la diferencia −0,0079 mV), pero en el de transporte p no se detectó diferencia (196 de 374, p = 0,67), de modo que el criterio, que exige las dos ecuaciones, no se cumple y la lectura secundaria no aplica. La continuidad empeoró (E12 menor en 91 de 374, p = 2,2e-27; p95 conjunto de 0,0233 a 0,0267); en Poisson (p = 0,23) y en el error de PCE en la ventana (p = 0,94) no se detectó diferencia, lo que no demuestra que sean iguales. Frente al control, E12 queda peor en transporte n (p = 4,8e-3) y en transporte p (p = 1,3e-25). El criterio de E11 frente al control aplicado a E12 tampoco se cumple (razones 0,528 en Poisson, 1,027 en continuidad y 1,045 en MAE de PCE). Resultados en analysis/nightlab/E12/ e informe en analysis/nightlab/E11/e11_informe.html.

## Experiment [exp:E13] — Regla adaptativa del lr por significancia de la pendiente: `all` de E12 y `control`, desde cero

Pone a prueba si bajar el learning rate solo cuando la pérdida de entrenamiento deja de bajar de forma significativa, en lugar del coseno fijo de E11 y E12, reduce los residuos de transporte del brazo con física [tests:E13]. Entrena desde cero dos brazos, `all` con la pérdida de E12 y `control` solo con datos, y los compara con E12 `all` y E11 `control`, que se reutilizan sin reentrenar.

**Motivación, escrita después de ver los resultados de E11 y E12.** En los historiales de E11 y E12, con lr 1e-4 y una época de calentamiento, solo los brazos con física explotan y solo al inicio: E12 entre las épocas 4 y 30 (física hasta 7e25, datos fijos en 1,8e14 entre las épocas 18 y 28) y E11 `all` entre las épocas 7 y 25; el control nunca explota y desde la época 50 el mismo lr ya no explota. Con la red estable, la pérdida de transporte de E12 baja entre 0,9 y 1 % por época con cualquier lr entre 7e-5 y 2e-5 y se frena por debajo de 1,6e-5 (0,4 % por época con 7,5e-6 y 0,15 % con 2,8e-6); el coseno pasa 141 de las 500 épocas por debajo de 2e-5. El ruido de la pérdida media de entrenamiento de una época a la siguiente crece con el lr (7 % con 5e-5, 3,4 % con 2,3e-5, 0,8 % con 5e-6), por lo que una regla de meseta con paciencia fija dispara por ruido; la regla usa en cambio una prueba sobre la pendiente. Dos sondas de 10 épocas desde E12 `last` con λ de física 3 frente a 1 (registradas en analysis/nightlab/E13_sonda/) mostraron que con lr 2e-6 y peso 1 la pérdida queda plana y que un salto de lr a 1e-5 perturba la red.

**Hipótesis.** Con la regla adaptativa, el p95 por dispositivo de los residuos de transporte n y p de E13 `all` será menor que el de E12 `all`, en la ventana MPP y sobre los 374 dispositivos de validación, sin empeorar el MAE de PCE en la ventana más de 1,10 veces.

**Variables.** La variable independiente es la forma de fijar el lr: coseno fijo de 1e-4 a 2e-6 con una época de calentamiento (E11 y E12) frente a la regla adaptativa de esta sección (E13). Se controlan la arquitectura de VMP22 con su decodificador duro, la inicialización con la semilla 1, el orden de lotes, los 200 puntos de física, las escalas de datos, los τ, los pesos λ, la pérdida de cada brazo, el optimizador y las 500 épocas. Las variables dependientes son las de E12, más la curva del lr de cada brazo, la cantidad de reducciones del lr y la cantidad de épocas con explosión.

**Regla del lr.** Sea L_t la pérdida media que optimiza cada brazo en la época t (datos y física en `all`, solo datos en `control`). Calentamiento lineal de 1e-6 a 5e-5 en las épocas 1 a 20. Desde la época 21, en cada época t en la que pasaron al menos 20 épocas desde el último cambio del lr (o desde el fin del calentamiento), se ajusta por mínimos cuadrados ln L_s = a + b s sobre las últimas 20 épocas y se calculan la pendiente estimada y su error estándar; si la cota superior unilateral del 95 % de la pendiente, con la t de Student de 18 grados de libertad, no es negativa, el lr se reduce a la mitad, con un piso de 2e-6. Guardia de explosión: si L_t supera 10 veces el menor valor previo de L, el lr se reduce a la mitad en esa época, con el mismo piso. La señal es solo la pérdida de entrenamiento de cada brazo; la validación no decide el lr. Cada brazo aplica la regla a su propia pérdida, de modo que las curvas del lr pueden diferir entre brazos. No hay enfriamiento final fijo: decisión del operador, que acepta el riesgo de terminar con lr alto si la pérdida no se estanca.

**Pérdida.** Brazo `all`: la de E12, diez veces la suma sobre φ, φₙ, φₚ, Jₙ y Jₚ de la media de (e/s_c)² más Poisson, continuidad de electrones, transporte n y transporte p, cada uno como media de (r/τ)² en los 200 puntos de pilot23.draw, con los τ de E11; la continuidad de huecos se calcula y registra sin gradiente. Brazo `control`: solo el término de datos; los cinco residuos físicos se calculan y registran sin gradiente. Robin no entra a la pérdida ni se reporta.

**Datos, entrenamiento y selección.** Desde cero, inicialización aleatoria con semilla 1, el mismo sorteo inicial, orden de lotes y puntos de física de E11 y E12. Las 1.566 curvas del reparto fijo base_fixed, estados de la ventana MPP, lotes de 64. Validación por época en los 195 de base_fixed como en E12, que no decide el lr. La evaluación final es la de la enmienda v20 de E11: los nueve voltajes de la ventana MPP, los 374 dispositivos de validación como un solo conjunto, reevaluación de ep100, ep200, ep300, ep400, last, best_pce y best_phys, y elección del checkpoint de menor MAE de PCE en la ventana (en empate, la época mayor). De E12 `all` y E11 `control` se usan los checkpoints que esa regla eligió. Los 196 de prueba no se tocan. Corre en la estación de trabajo RTX A5000, los dos brazos en paralelo, con el lanzador habitual y solo con la autorización del operador.

**Análisis.** Una semilla y una repetición. Comparación pareada por dispositivo con Wilcoxon bilateral sobre los 374 dispositivos de E13 `all` frente a E12 `all` y de E13 `control` frente a E11 `control`, para el p95 por dispositivo de Poisson, continuidad, transporte n y transporte p, y para el error de PCE en la ventana. Se desagrega por material. Se reportan la curva del lr de cada brazo, las épocas de cada reducción y la cantidad de épocas con explosión, comparada con la de E12 `all` contada con la misma definición.

- **Success criterion:** con los checkpoints elegidos por la regla de la enmienda v20, el p95 por dispositivo del residuo de transporte n y el de transporte p de E13 `all` son menores que los de E12 `all`, con Wilcoxon pareado bilateral sobre los 374 dispositivos de validación a α = 0,05 y mediana de la diferencia E13 `all` − E12 `all` negativa en las dos ecuaciones, y el MAE de PCE en la ventana de E13 `all` es a lo sumo 1,10 veces el de E12 `all`.

**Lecturas secundarias, declaradas antes de correr.** El error de PCE en la ventana de E13 `control` frente a E11 `control` (Wilcoxon bilateral) mide el efecto de la regla sin física. Dentro de E13 se aplica el criterio de E11 a `all` frente a `control` (p95 de Poisson y de continuidad a lo sumo la mitad, MAE de PCE en la ventana a lo sumo 1,10 veces) y se reportan los p95 de transporte de ambos. Se reporta si algún brazo termina las 500 épocas sin ninguna reducción del lr.

**Prioridad y costo.** Ablación del calendario. Dos brazos en paralelo en la RTX A5000, del orden de 105 s por época, unas 15 horas.

| Parameter | Valor |
| --- | --- |
| Épocas | 500, con 221 actualizaciones por época |
| Optimizador | Adam, recorte de gradiente 1 |
| Calentamiento | lineal de 1e-6 a 5e-5 en 20 épocas |
| Ventana de la prueba de la pendiente | 20 épocas, mínimos cuadrados sobre ln L |
| Nivel de la prueba | cota superior unilateral del 95 %, t de Student con 18 grados de libertad |
| Factor de reducción del lr | 0,5 |
| Piso del lr | 2e-6 |
| Guardia de explosión | L de la época mayor que 10 veces su mínimo previo |
| Semilla | 1, una repetición, desde cero |
| Escalas de datos | φ 0,00865; φₙ 0,01467; φₚ 0,00936; Jₙ 0,001645; Jₚ 0,001681 |
| τ de física | Poisson 1 %, continuidad 1 %, transporte 0,03 mV |
| Pesos λ | datos 10; cada término físico 1 en `all` y 0 en `control` |
| Checkpoints | last, best_pce, best_phys y una copia cada 100 épocas |
| Comparadores | E12 `all` y E11 `control`, sin reentrenar |

| Brazo | Checkpoint elegido | MAE PCE en la ventana | p95 Poisson | p95 continuidad | p95 transporte n (mV) | p95 transporte p (mV) | Dentro del 1 % | Reducciones del lr | Épocas con explosión |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E13 `all`, regla adaptativa | | | | | | | | | |
| E12 `all`, coseno | | | | | | | | | |
| E13 `control`, regla adaptativa | | | | | | | | | |
| E11 `control`, coseno | | | | | | | | | |

| Comparación pareada en los 374 | Mediana E13 `all` − E12 `all` | Wilcoxon frente a E12 `all` | Mediana E13 `control` − E11 `control` | Wilcoxon frente a E11 `control` |
| --- | --- | --- | --- | --- |
| p95 de transporte n por dispositivo | | | | |
| p95 de transporte p por dispositivo | | | | |
| p95 de Poisson por dispositivo | | | | |
| p95 de continuidad por dispositivo | | | | |
| Error de PCE en la ventana | | | | |

![Curva del lr y pérdida de entrenamiento por época de los dos brazos de E13, frente a E12 all y E11 control](figures/e13_lr.png)

**Amenazas propias.** Las curvas del lr de los dos brazos pueden diferir; la comparación `all` frente a `control` dentro de E13 se hace bajo la misma regla y no bajo el mismo calendario, lo que relaja la lección L33 y se declara. Sin enfriamiento final, si la pendiente sigue siendo significativa con 5e-5 hasta la época 500, el lr nunca baja y la red termina con un ruido de PCE mayor; con lr de 3e-5 la PCE de validación de E12 iba de 0,025 a 0,033 pp. El pico de 5e-5, la ventana de 20 épocas y el nivel de la prueba se calibraron sobre los historiales de E11 y E12, después de ver sus resultados. La señal incluye el ruido del muestreo de los puntos de física. Una semilla, con el no determinismo de la GPU sin medir. El calendario warmup-stable-decay de Hägele et al. ([arXiv 2405.18392](https://arxiv.org/abs/2405.18392) [verified: 2026-12-01], NeurIPS 2024) y el calentamiento gradual de Goyal et al. ([arXiv 1706.02677](https://arxiv.org/abs/1706.02677) [verified: 2026-12-01]) son los antecedentes del calentamiento y del lr sostenido; la reducción por significancia de la pendiente es propia de este protocolo.

**Resultado registrado de E13 (2026-12-02), criterio no cumplido.** Los dos brazos completaron las 500 épocas y se evaluaron con la regla de la enmienda v20 sobre los 374 dispositivos de validación. La regla eligió `last` (época 500) en E13 `all` y en E13 `control`, y en ambos los checkpoints seguían mejorando al final. E13 `all` dio un MAE de PCE en la ventana de 0,05286 pp frente a 0,01618 de E12 `all` (razón 3,27, por encima del límite de 1,10); p95 de Poisson 0,2653 frente a 0,05462; p95 de continuidad 0,1074 frente a 0,02673; p95 de transporte n 0,2285 mV frente a 0,06012 y de transporte p 0,2663 mV frente a 0,06102. En el contraste pareado por dispositivo, E13 `all` es menor que E12 `all` en 3 de 374 dispositivos en transporte n y en 0 de 374 en transporte p (Wilcoxon bilateral, p de 5,8e-63 y 4,8e-63, mediana de la diferencia positiva), y es mayor en los cuatro materiales. E13 `control` dio 0,02275 pp frente a 0,01548 de E11 `control` (error de PCE menor en 112 de 374 dispositivos, p = 6,5e-18). El criterio de E11 aplicado a `all` frente a `control` dentro de E13 tampoco se cumple (razones 2,054 en Poisson, 3,693 en continuidad y 2,324 en MAE de PCE). Hubo 1 época con explosión en E13 `all` frente a 29 en E12 `all`, y ninguna en E13 `control`. Ningún brazo terminó sin reducir el lr.

**Diagnóstico de E13.** En `all`, la guardia redujo la rampa en la época 17 (pérdida 5,5e9 frente a un mínimo previo de 4,6e8) y el pico quedó en 2,5e-5. Entre las épocas 40 y 72 la pérdida quedó en una meseta de 3e5 a 5e5 con un ruido de 10 a 18 % por época; la prueba de la pendiente no pudo afirmar una caída y redujo el lr en las épocas 52 y 72, hasta 6,25e-6. Con ese lr la caída posterior era lenta pero significativa, de modo que la regla no volvió a actuar en las 428 épocas restantes, y la regla no prevé subir el lr. La pérdida de entrenamiento terminó en 7157, frente a 200 de E12 `all`; E12, con un lr cercano a 1e-4, salió de la misma meseta (de 4,5e5 en la época 40 a 2,1e4 en la 70). En `control` no hubo explosión; el lr de 5e-5 hasta la época 237, y después 2,5e-5, 1,25e-5 (época 366) y 6,25e-6 (época 472), dejó la pérdida de entrenamiento en 329 frente a 134,5 de E11 `control`. Lectura para el protocolo: al inicio del entrenamiento una meseta no indica que el lr sea demasiado alto, y una regla que solo reduce el lr no puede corregir un corte prematuro; la guardia sí redujo las explosiones, de 29 épocas a 1. La atribución del fallo de E13 al recorte temprano del lr es probable, pero no está aislada: el pico, la rampa y la regla cambiaron a la vez respecto de E12. Resultados en analysis/nightlab/E13/ (compare/e13_comparison.md, la figura compare/e13_lr.png y los historiales de ambos brazos).

## Experiment [exp:E14] — PCE de la curva J–V completa sin oráculo: física frente a control en tres semillas, entrenando solo en la ventana MPP

Pone a prueba si la pérdida de la Ec. 49 de r18, entrenada solo con los estados de la ventana MPP, deja una red que predice la curva J–V completa y su PCE sin conocer el Vmp, mientras la misma red entrenada solo con datos no lo hace [tests:E14]. Es la afirmación del artículo sobre la PCE, que es su variable final.

**Origen y cambio de alcance.** La enmienda v20 dejó la extrapolación fuera de la ventana fuera del alcance de E11 y leyó la PCE en la ventana centrada en el Vmp verdadero, cuya ubicación viene del oráculo; con ese lector E11 y E12 no separan los brazos en PCE. La evaluación de curva completa de E11 sobre los 374 dispositivos (analysis/nightlab/E11/eval374 y E11/DIAG_COLAPSO.md), con la semilla 1, dio en la última época un MAE de PCE de 0,0163 pp en `all` frente a 0,931 pp en `control`, con 370 y 353 de 374 dispositivos dentro del 1 %; en `best_pce`, el Wilcoxon pareado sobre el error absoluto de PCE dio una mediana de la diferencia `all` − `control` de −0,042 pp y p = 7,6e-57. Ese lector se eligió después de ver los resultados, y por eso esa lectura es exploratoria. Por decisión del operador del 2026-12-03, E14 hace de la PCE de curva completa la medida principal, mantiene el entrenamiento solo en la ventana y confirma la lectura con semillas que nadie ha visto.

**Hipótesis.** Sobre las semillas 2 y 3, el error absoluto de PCE de curva completa por dispositivo, promediado sobre las semillas, será menor en `all` que en `control`, sin que el MAE de PCE en la ventana de `all` pase de 1,10 veces el de `control`.

**Variables.** La variable independiente es la presencia de la física en el gradiente. `all` minimiza la Ec. 49 de r18 (diez veces los datos más Poisson, una continuidad y los dos transportes), que es la pérdida de E12; `control` minimiza solo los datos, como E11 `control`. Se controlan la arquitectura y el decodificador de VMP22, la inicialización y el orden de lotes por semilla, los puntos de física, el optimizador y el calendario de lr, todos los de E11 y E12. Las variables dependientes son la PCE de curva completa (primaria), la PCE en la ventana, Jsc, Voc, FF y Vmp de curva completa, los dispositivos dentro del 1 %, los residuos y el error de las cinco salidas en los estados de la ventana, y el número de curvas con error de signo en la corriente terminal por tramo de voltaje.

**Datos.** Entrenamiento con las 1.566 curvas de base_fixed y solo los nueve estados de la ventana MPP de cada curva, como en E11 y E12; no se entrena con ningún otro voltaje. Validación con los 374 dispositivos como un solo conjunto, con igual peso por dispositivo; nunca se separan en el criterio, las tablas ni las figuras. Los 196 de prueba no se tocan.

**Entrenamiento.** Semilla 1: se reutilizan E12 `all` y E11 `control` sin reentrenar; ya forman un par con la misma inicialización, el mismo orden de lotes y los mismos puntos de física. Semillas 2 y 3: los dos brazos se entrenan desde cero con los mismos scripts de E12 y E11 (`e12_una_continuidad.py --arm all` y `e11_desde_cero.py --arm control`, cambiando solo `--seed`; los dos quedaron en `lab/VMP23_estructura/` del commit 6176122 de `implementations/pinn-solar-staged`, y desde r20 el entrenamiento vive en `src/Staged_PINN_Solar/train_r19.py`), 500 épocas, Adam con recorte de gradiente 1, calentamiento de 1 época y coseno de 1e-4 a 2e-6, y las escalas fijas de datos de E11. Primero corre la semilla 2, con sus dos brazos en paralelo en la RTX A5000; el operador revisa sus resultados antes de lanzar la semilla 3. Esa revisión no cambia el criterio, el lector ni el checkpoint.

**Lector de curva completa.** Para cada dispositivo, la red predice la corriente terminal T en todos los voltajes guardados del barrido de dPV, desde 0 V. La curva predicha se corta donde dPV la cortaría, en el primer voltaje con índice de 2 o más en el que la corriente cambia de signo o es negativa, y la PCE y el Vmp salen de `calcPmax` de dPV (spline cuadrático por tramos) sobre esa curva, con el mismo lector para la J predicha y la guardada (`pce.jv_summary`, como en `eval_e11_374.py`). Jsc es la corriente en 0 V; Voc, la interpolación lineal entre los dos últimos voltajes de la curva cortada; FF, Pmax/(Voc·Jsc). Ningún paso usa el Vmp verdadero.

**Checkpoint.** `last`, la época 500, en todos los brazos y semillas, la semilla 1 incluida; se fija antes de correr y no se elige por validación.

**Análisis.** La unidad estadística es el dispositivo. Por brazo y dispositivo, el error absoluto de PCE de curva completa se promedia sobre las semillas, y los dos brazos se comparan con el Wilcoxon pareado bilateral sobre los 374 dispositivos. Se reportan por semilla el MAE, el error relativo medio y los dispositivos dentro del 1 %, y la media y la desviación estándar entre semillas, para las semillas 2 y 3 y para las semillas 1 a 3. La PCE en la ventana se trata igual. Como lecturas secundarias, sin umbral: los errores de Jsc, Voc, FF y Vmp; el p95 por dispositivo de Poisson, continuidad y los dos transportes en los estados de la ventana; y el número de curvas con error de signo de la corriente terminal en tres tramos, de 0 a 0,15 V, dentro de la ventana y en los dos voltajes guardados que encierran el Voc de referencia, más las curvas con cruce prematuro, ausente o múltiple. En las curvas con error de signo se reemplaza la recombinación predicha por la de dPV, primero en el tramo de bajo voltaje y luego junto a Voc, con la misma cuadratura, y se registra cuántos errores desaparecen en cada caso; así se contrasta si el error de signo nace junto a Voc o a bajo voltaje.

**Success criterion:** con `last` y sobre las semillas 2 y 3 (la semilla 1 ya se vio y no decide), el Wilcoxon pareado bilateral sobre el error absoluto de PCE de curva completa por dispositivo, promediado sobre las dos semillas, da p < 0,05 con mediana de la diferencia `all` − `control` negativa, y el MAE de PCE en la ventana de `all`, promediado sobre las dos semillas, es a lo sumo 1,10 veces el de `control`.

**Después del criterio.** Si se cumple, y tras analizar las tres semillas, se propone sumar las semillas 4 y 5 con este mismo diseño en una nueva deliberación. Si no se cumple, el resultado se registra tal cual y no se agregan semillas para buscarlo. La evaluación de los 196 de prueba se hace una sola vez, al final, con la receta congelada.

**Prioridad y costo.** Núcleo. Semilla 1: solo evaluación, del orden de minutos en la workstation. Cada semilla nueva: unas 14 h de `all` y 8 h de `control` en paralelo en la RTX A5000, según E11; las dos semillas, unas 28 h de pared más la evaluación.

| Parameter | Valor |
| --- | --- |
| Semillas | 1 reutilizada; 2 y 3 nuevas |
| Semillas que deciden el criterio | 2 y 3 |
| Épocas | 500, con 221 actualizaciones por época |
| Learning rate | calentamiento lineal de 1 época y coseno de 1e-4 a 2e-6 |
| Pérdida de `all` | Ec. 49 de r18, la de E12 |
| Pérdida de `control` | solo datos, la de E11 `control` |
| Checkpoint | last, época 500 |
| Estados de entrenamiento | 9 por curva, ventana MPP |
| Voltajes de evaluación | todos los del barrido guardado de dPV |
| Dispositivos de validación | 374, un solo conjunto |

| Brazo y semilla | MAE PCE curva completa (pp) | Error relativo medio (%) | Dentro del 1 % | MAE PCE en la ventana (pp) | MAE Jsc (mA/cm²) | MAE Voc (mV) | MAE FF (pp) | MAE Vmp (mV) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `all`, semilla 1 | | | | | | | | |
| `control`, semilla 1 | | | | | | | | |
| `all`, semilla 2 | | | | | | | | |
| `control`, semilla 2 | | | | | | | | |
| `all`, semilla 3 | | | | | | | | |
| `control`, semilla 3 | | | | | | | | |
| `all`, media y desviación, semillas 2 y 3 | | | | | | | | |
| `control`, media y desviación, semillas 2 y 3 | | | | | | | | |
| `all`, media y desviación, semillas 1 a 3 | | | | | | | | |
| `control`, media y desviación, semillas 1 a 3 | | | | | | | | |

| Comparación pareada en los 374, semillas 2 y 3 | Mediana de la diferencia `all` − `control` | Wilcoxon p |
| --- | --- | --- |
| Error de PCE de curva completa | | |
| Error de PCE en la ventana | | |
| p95 de Poisson por dispositivo | | |
| p95 de continuidad por dispositivo | | |
| p95 de transporte n por dispositivo | | |
| p95 de transporte p por dispositivo | | |

| Brazo y semilla | Error de signo de 0 a 0,15 V | Error de signo en la ventana | Error de signo junto a Voc | Cruce prematuro, ausente o múltiple | Errores que desaparecen con R de dPV a bajo voltaje | Errores que desaparecen con R de dPV junto a Voc |
| --- | --- | --- | --- | --- | --- | --- |
| `all`, semilla 1 | | | | | | |
| `control`, semilla 1 | | | | | | |
| `all`, semilla 2 | | | | | | |
| `control`, semilla 2 | | | | | | |
| `all`, semilla 3 | | | | | | |
| `control`, semilla 3 | | | | | | |

![PCE de curva completa predicha frente a verdadera y curvas J–V de los dispositivos con mayor error, por brazo y semilla, 374 dispositivos](figures/e14_curva_completa.png)

**Amenazas propias.** Tres semillas miden la varianza entre inicializaciones de forma gruesa, y solo dos deciden el criterio. En la semilla 1 la diferencia de MAE la dominan pocos dispositivos del control con error de signo; si eso se repite, el MAE puede depender de unos pocos dispositivos, y por eso el criterio usa el Wilcoxon sobre todos y se reportan los dispositivos dentro del 1 %. El barrido de evaluación termina en el último voltaje que dPV guardó antes de su cambio de signo, información de la referencia sobre la grilla y no sobre el Vmp. Jsc y FF de curva completa dependen de la extrapolación a 0 V: en la semilla 1, `all` sobreestimó la corriente cerca de 0 V en un 2 %, con MAE de 0,67 mA/cm² en Jsc y de 2,37 pp en FF que se compensan en la PCE; se reportan como limitación. El no determinismo de la GPU introduce una variación entre corridas que no se mide. El diseño se escribió después de ver la semilla 1 y se declara como tal.

**Resultado registrado de E14 (2026-12-05), criterio no cumplido.** El brazo `all` de la semilla 2 divergió y no dejó una red: en la época 500 todos sus parámetros son NaN, de modo que el promedio sobre las semillas 2 y 3 que exige el criterio no se puede calcular. Por la regla de este experimento, el resultado se registra tal cual; por decisión del operador del 2026-12-05 no se lanza la semilla 3 ni se repite la semilla 2, y los 196 de prueba no se tocan. Evaluación de curva completa con `last` sobre los 374 dispositivos de validación como un solo conjunto:

- `all`, semilla 1 (E12 `all`): MAE de PCE de curva completa de 0,0166 pp, error relativo medio de 0,079 %, 370 de 374 dentro del 1 %, MAE de PCE en la ventana de 0,01660 pp; MAE de Jsc de 0,620 mA/cm², de Voc de 0,180 mV y de FF de 2,17 pp (1 dispositivo sin Voc ni FF definidos), de Vmp de 0,320 mV. Una curva con error de signo, en la ventana y junto a Voc, sin cruce.
- `control`, semilla 1 (E11 `control`): MAE de PCE de curva completa de 0,931 pp, error relativo medio de 4,55 %, 353 de 374 dentro del 1 %, MAE de PCE en la ventana de 0,01593 pp; MAE de Jsc de 2,66 mA/cm², de Voc de 19,3 mV (12 sin definir), de FF de 10,7 pp (20 sin definir) y de Vmp de 42,3 mV. Veinte curvas con 48 errores de signo: 46 entre 0 y 0,15 V en 18 curvas, 2 en la ventana y 2 junto a Voc; 18 curvas con cruce prematuro y múltiple y 2 sin cruce.
- `control`, semilla 2: MAE de PCE de curva completa de 0,0180 pp, error relativo medio de 0,085 %, 370 de 374 dentro del 1 %, MAE de PCE en la ventana de 0,01710 pp; MAE de Jsc de 0,743 mA/cm², de Voc de 0,177 mV y de FF de 3,25 pp (1 sin definir), de Vmp de 0,351 mV. Una curva con error de signo, en la ventana y junto a Voc, sin cruce.
- `all`, semilla 2: sin evaluación, porque `last` no es finito.

Al sustituir la R predicha por la de dPV desaparecen todos los errores de signo de su banda (46 de 46 a bajo voltaje y 2 de 2 junto a Voc en `control` semilla 1; 1 de 1 junto a Voc en las otras dos evaluaciones), como implica la construcción de T; la diferencia máxima entre la cuadratura de dPV y su propia corriente terminal fue de 1,75e-5, de modo que la sustitución no deja errores atribuibles a la referencia. Lectura exploratoria, no pareada y fuera del criterio: el `control` de la semilla 2 no repite el colapso de signo del `control` de la semilla 1, y su MAE de curva completa es del mismo orden que el de `all` en la semilla 1; la ventaja de `all` observada en la semilla 1 no se reproduce como propiedad del control.

**Diagnóstico de E14.** La divergencia no se debe a un cambio de código, datos ni entorno: los 77 archivos de lab y src comunes a la copia con que corrió E12 y la de E14 son idénticos por sha256, la configuración guardada difiere solo en la semilla, los archivos de base_fixed y su split (sha b007aa06) son anteriores a E12, y el entorno (torch 2.15.0) no cambió. La única diferencia operativa es que E14 `all` compartió la GPU con `control`. En `all` semilla 2, tras la época de calentamiento y con el lr en su pico, el término de transporte p subió de 2e9 a 7e13 en la época 6 y a 2,8e30 en la 12; desde la época 12 la PCE de validación del registro de entrenamiento quedó constante, los pesos de las épocas 100, 200 y 300 son idénticos bit a bit, y desde la época 349 todas las pérdidas son NaN; el mejor checkpoint por PCE es el de la época 1. E12 `all` semilla 1 explotó de la misma forma (épocas 4 a 30, hasta 6e25, 29 épocas con explosión) y se recuperó hacia la época 50; ningún brazo `control` explotó. Mecanismo: el residuo de transporte de minoritarios se normaliza por la densidad p sin gradiente, que en la región n es exponencialmente pequeña, de modo que una deriva Δ de φ + φ_p multiplica el término al cuadrado por e^{2Δ} sin que el gradiente lo registre; los saltos observados corresponden a derivas de unas 5 y 19 kT. La pérdida se calcula en doble precisión, pero los gradientes de la red son de precisión simple; la lectura de que la norma del gradiente desbordó la precisión simple, el recorte dio un coeficiente nulo, congeló los pesos y más tarde un elemento no finito los volvió NaN es inferida y no medida. La estabilidad del entrenamiento con física se deja a un experimento deliberado aparte. Resultados en <almacenamiento-workstation>/TDG/E14_curva_completa/ (eval/ y los registros de entrenamiento de la semilla 2) y en el código de la rama feat/e14-full-curve.

## Experiment [exp:E15] — Física corregida de r20 frente a control: estabilidad del entrenamiento y PCE de curva completa en las semillas 2 y 3

Pone a prueba si la pérdida de la Ec. 49 de r20, con el transporte de la Ec. 48 corregido en r19, entrena sin divergir y deja una red que predice la PCE de curva completa mejor que la misma red entrenada solo con datos [tests:E15]. Es la afirmación sobre la PCE con la física que la Sección 11 de r20 declara vigente.

**Origen.** En E14 el brazo `all` de la semilla 2 divergió y su `last` quedó con todos los parámetros NaN, de modo que su criterio no se pudo calcular. El diagnóstico de E14 atribuye la explosión al residuo de transporte de r18, normalizado por una densidad sin gradiente que es exponencialmente pequeña donde el portador es minoritario. r19 reemplazó ese residuo: el transporte es la Ec. 6 dividida por $J_{\mathrm{gen}}\,\tau_K$, sin dividir por la densidad, y r20 lo mantiene. E15 no reutiliza ninguna red, ningún archivo ni ningún código de experimentos anteriores: sus cuatro entrenamientos y sus evaluaciones salen del mismo commit del repositorio y se juzgan solo con lo que este bloque declara. Decisiones del operador del 2026-12-05: deciden las semillas 2 y 3, y los dos brazos de las dos semillas se entrenan desde cero.

**Hipótesis.** En las semillas 2 y 3 ningún entrenamiento de `all` diverge, y el error absoluto de PCE de curva completa por dispositivo, promediado sobre las dos semillas, será menor en `all` que en `control`, sin que el MAE de PCE en la ventana de `all` pase de 1,10 veces el de `control`.

**Variables.** La variable independiente es la presencia de la física en el gradiente. `all` minimiza la Ec. 49 de r20 (diez veces los datos más Poisson, la continuidad de electrones y los dos transportes, con las escalas $\tau$ de r20); `control` minimiza solo los datos de la misma Ec. 49. Se controlan la red de estados y su decodificador (`state_network` y `state_decoder`, Ecs. 34, 44 y 45 de r20), la inicialización y el orden de lotes por semilla, los puntos de física, el optimizador, el calendario de lr y las cinco escalas fijas de datos de la tabla de parámetros. Las variables dependientes son la finitud de `last` y, para cada término de la pérdida de entrenamiento, el mayor cociente entre su media en una época y su media en la época 1 (estabilidad); la PCE de curva completa (primaria); la PCE en la ventana, Jsc, Voc, FF y Vmp de curva completa; los dispositivos dentro del 1 %; los residuos de la Ec. 48 sin $\tau$ en los estados de la ventana; y las curvas con error de signo en la corriente terminal por tramo de voltaje.

**Datos.** Entrenamiento con las 1.566 curvas de entrenamiento de base_fixed (split congelado, sha256 b007aa06) y solo los nueve estados de la ventana MPP de cada curva. Validación con los 374 dispositivos (los 195 de validación de base_fixed y los 179 utilizables del panel ampliado) como un solo conjunto, con igual peso por dispositivo, nunca separados en el criterio, las tablas ni las figuras. Los 196 de prueba no se tocan.

**Código.** Todo vive en el repositorio `implementations/pinn-solar-staged` y se ejecuta desde una copia de un commit publicado, desplegada en `<almacenamiento-workstation>/TDG/E15_fisica_r20/code/`. El entrenamiento es `python -m Staged_PINN_Solar.train_r19` (ligado a r20), con `--arm all` o `--arm control`, `--seed`, `--epochs 500`, `--lr 1e-4` y `--validate val195`; las cinco escalas fijas de datos son constantes del código, declaradas en la tabla de parámetros, y ninguna corrida lee la configuración de otra corrida. La evaluación de cada `last` sobre los 374, la medida de estabilidad y el veredicto son módulos del mismo repositorio ligados a esta revisión y a E15. Cada entrenamiento se lanza con `scripts/launch_e15.sh <brazo> <semilla>`, solo a través de `gpu_launch.sh` y con la autorización del operador.

**Mapa de implementación.** Cada pieza de E15 es un módulo del repositorio, ligado a esta revisión o a r20, con un test por invariante:

- `train_r19` (r20, Ecs. 19 y 49): entrena los dos brazos; toma las cinco escalas fijas de datos de `e15.DATA_SCALES` y no tiene opción para leerlas de otra corrida.
- `e15` (esta revisión, E15): los tramos de voltaje, los errores de signo y los cruces; la fila de PCE por brazo y semilla; la estabilidad, leída de history.json sobre los términos de la pérdida de cada brazo (en `all`, los cinco canales de datos más Poisson, la continuidad de electrones y los dos transportes; en `control`, solo los datos; la continuidad de huecos solo se registra y no cuenta); la finitud de `last`; el Wilcoxon pareado y el criterio, que queda pendiente mientras falte un entrenamiento o una evaluación de las semillas 2 y 3.
- `eval_e15` (esta revisión, E15): `evaluate` rechaza toda corrida cuyo history.json no sea de E15 con su brazo, su semilla y sus épocas, o que no tenga DONE; evalúa `last` sobre los 374 y escribe `eval/<brazo>_seed<N>.npz` y `.json`; un `last` no finito se registra sin evaluar. `verdict` escribe las cuatro tablas de E15 y el veredicto en `eval/e15_verdict.json` y `.md`.
- `evaluation` y `pce`: el lector de curva completa, la PCE en la ventana y los residuos de la Ec. 48 sin $\tau$.
- `scripts/launch_e15.sh <brazo> <semilla>` y `scripts/eval_e15.sh evaluate <brazo> <semilla>` o `verdict [semillas]`: los únicos lanzadores. El ensayo usa los mismos con `E15_RUNS=<almacenamiento-workstation>/TDG/E15_fisica_r20/ensayo` y `EPOCHS=3`; cualquier otra raíz se rechaza.
- Retirados del repositorio: el módulo y los scripts de E14, las comparaciones de E12 y E14 con sus tests, el test de equivalencia contra las salidas del laboratorio y `plot_history.py`. Ningún test compara E15 con código anterior: los cuatro entrenamientos salen del mismo commit.

**Requisitos de lanzamiento.** Antes de cualquier entrenamiento de E15: (1) `verify` y `agree` de `/experimental-implementation` sin hallazgos abiertos contra esta revisión, con todos los módulos de E15 ligados a ella, y la suite del repositorio en verde en la workstation; (2) un ensayo en la workstation con el lanzador exacto y la semilla 0, que no decide nada: `all` y `control`, 3 épocas cada uno, y luego la evaluación de curva completa de cada `last` sobre los 374 dispositivos y el veredicto sobre esas dos evaluaciones. El ensayo comprueba que el entrenamiento, la evaluación y el veredicto terminan sin errores, que todas las salidas quedan solo en la partición de datos, que history.json registra todos los términos por época y que la evaluación llena todas las columnas de las tablas de E15. Sus números no se reportan, no entran en el criterio y no cambian el diseño; si el ensayo falla, se corrige el código y se repite el ensayo, nunca el diseño. Sus salidas quedan en `E15_fisica_r20/ensayo/`.

**Lanzamiento cancelado (2026-12-05).** Los dos `all` de las semillas 2 y 3 se lanzaron sin los requisitos anteriores y se cancelaron por decisión del operador al terminar la época 1. Sus salidas quedan en `E15_fisica_r20/cancelado_2026-12-05/`; no se evalúan, no entran en el criterio y no cuentan como corridas existentes, porque no llegaron a las 300 épocas que exige una corrida evaluada. Las semillas 2 y 3 se entrenan desde cero con este diseño. Se declara que se vieron los términos de la época 1: el transporte de electrones medio fue del orden de 1e9 en las dos semillas; el umbral de estabilidad se fijó antes y no cambia.

**Entrenamiento.** Cuatro entrenamientos nuevos: `all` y `control` en las semillas 2 y 3. En todos, 500 épocas, Adam con recorte de la norma del gradiente en 1, calentamiento lineal de 1 época y coseno de 1e-4 a 2e-6, lote de 64 estados. La RTX A5000 admite a lo sumo dos corridas a la vez: primero los dos `all` en paralelo y después los dos `control` en paralelo. La revisión del operador entre tandas no cambia el criterio, el lector ni el checkpoint.

**Salidas y copia local.** Todo lo que E15 escribe en la workstation va a la partición de datos, `<almacenamiento-workstation>/TDG/E15_fisica_r20/`, con `{all,control}/seed_N/` por entrenamiento (history.json, last.pt, best_pce.pt, best_phys.pt, epNNN.pt y DONE), `logs/` para los registros y `eval/` para las evaluaciones; la partición del sistema, casi llena, no recibe ninguna salida. Cuando terminen los cuatro entrenamientos y todas las evaluaciones, y no antes, la carpeta completa de E15 se copia al repositorio local, en `implementations/pinn-solar-staged/Staged-PINN-Solar/Models/E15/`, y la copia se verifica archivo por archivo con sha256 contra la workstation. Los checkpoints se guardan en el repositorio sin entrar a sus commits, por su tamaño.

**Lector de curva completa.** Para cada dispositivo, la red predice la corriente terminal en todos los voltajes guardados del barrido de dPV, desde 0 V. La curva predicha se corta donde dPV la cortaría, en el primer voltaje con índice de 2 o más en el que la corriente cambia de signo o es negativa, y la PCE y el Vmp salen de `calcPmax` de dPV (spline cuadrático por tramos) sobre esa curva, con el mismo lector para la corriente predicha y la guardada. Jsc es la corriente en 0 V; Voc, la interpolación lineal entre los dos últimos voltajes de la curva cortada; FF, Pmax/(Voc·Jsc). La PCE en la ventana se lee con el mismo `calcPmax` sobre los nueve voltajes de la ventana MPP. Ningún paso usa el Vmp verdadero para cortar ni para leer la curva completa.

**Residuos en validación.** Se reportan las formas de la Ec. 48 de r20 sin dividir por $\tau$, en todos los nodos y caras admitidos de los estados de la ventana: el transporte es el error de la corriente como fracción de $J_{\mathrm{gen}}$. No se comparan con residuos de experimentos anteriores, que usaban otras formas y otras unidades.

**Checkpoint.** `last`, la época 500, en todos los brazos y semillas; se fija antes de correr y no se elige por validación.

**Análisis.** La unidad estadística es el dispositivo. Estabilidad: por cada entrenamiento se leen de su history.json las medias por época de cada término de entrenamiento y se reporta el mayor cociente sobre la época 1, el término y la época en que ocurre y el número de épocas en que algún término supera 1000 veces su media de la época 1; se verifica además que todos los parámetros de `last` sean finitos. PCE: por brazo y dispositivo, el error absoluto de PCE de curva completa se promedia sobre las semillas 2 y 3, y los brazos se comparan con el Wilcoxon pareado bilateral sobre los 374 dispositivos; se reportan por semilla el MAE, el error relativo medio y los dispositivos dentro del 1 %, y la media y la desviación estándar entre las dos semillas. La PCE en la ventana se trata igual. Lecturas secundarias, sin umbral: los errores de Jsc, Voc, FF y Vmp; el p95 por dispositivo de Poisson, la continuidad y los dos transportes en los estados de la ventana; y el número de curvas con error de signo de la corriente terminal en tres tramos, de 0 a 0,15 V, dentro de la ventana y en los dos voltajes guardados que encierran el Voc de referencia, más las curvas con cruce prematuro, ausente o múltiple.

**Success criterion:** con `last` y sobre las semillas 2 y 3 se cumplen las dos partes: (i) en las dos semillas de `all`, todos los parámetros de `last` son finitos y ningún término de la pérdida de entrenamiento tiene en ninguna época una media mayor que 1000 veces su media en la época 1; (ii) el Wilcoxon pareado bilateral sobre el error absoluto de PCE de curva completa por dispositivo, promediado sobre las dos semillas, da p < 0,05 con mediana de la diferencia `all` − `control` negativa, y el MAE de PCE en la ventana de `all`, promediado sobre las dos semillas, es a lo sumo 1,10 veces el de `control`.

**Después del criterio.** Si se cumple, se propone en una nueva deliberación sumar las semillas 4 y 5 con este diseño. Si no se cumple, el resultado se registra tal cual y no se agregan semillas para buscarlo; un `all` que diverja no se repite. La evaluación de los 196 de prueba se hace una sola vez, al final, con la receta congelada.

**Prioridad y costo.** Núcleo. Los dos `all` en paralelo, del orden de 14 a 18 h de pared en la RTX A5000; los dos `control` en paralelo, del orden de 8 a 10 h; la evaluación de cada red, del orden de minutos; el ensayo, unos 6 minutos de entrenamiento más sus dos evaluaciones.

| Parameter | Valor |
| --- | --- |
| Semillas que deciden el criterio | 2 y 3 |
| Entrenamientos | `all` y `control` en las semillas 2 y 3, todos nuevos |
| Ensayo previo | semilla 0, `all` y `control`, 3 épocas cada uno, no se reporta |
| Épocas | 500, con 221 actualizaciones por época |
| Learning rate | calentamiento lineal de 1 época y coseno de 1e-4 a 2e-6 |
| Recorte de gradiente | norma 1 |
| Lote | 64 estados |
| Pérdida de `all` | Ec. 49 de r20, datos por 10 y física por 1 |
| Pérdida de `control` | solo el término de datos de la Ec. 49 |
| Escalas fijas de datos s_c | phi 0.00865213119493999, phi_n 0.014670124485981616, phi_p 0.009359910209395628, Jn 0.0016446567037440676, Jp 0.0016811414010394349 |
| Precisión | red en simple; decodificador y física en doble |
| Umbral de estabilidad | 1000 veces la media del término en la época 1 |
| Checkpoint | last, época 500 |
| Estados de entrenamiento | 9 por curva, ventana MPP |
| Dispositivos de validación | 374, un solo conjunto |
| Salidas en la workstation | <almacenamiento-workstation>/TDG/E15_fisica_r20/ |
| Copia local, al terminar todo | implementations/pinn-solar-staged/Staged-PINN-Solar/Models/E15/ |

| Entrenamiento | Parámetros de last finitos | Mayor cociente de un término sobre la época 1 | Término y época del mayor cociente | Épocas con algún término sobre 1000 veces la época 1 |
| --- | --- | --- | --- | --- |
| `all`, semilla 2 | | | | |
| `control`, semilla 2 | | | | |
| `all`, semilla 3 | | | | |
| `control`, semilla 3 | | | | |

| Brazo y semilla | MAE PCE curva completa (pp) | Error relativo medio (%) | Dentro del 1 % | MAE PCE en la ventana (pp) | MAE Jsc (mA/cm²) | MAE Voc (mV) | MAE FF (pp) | MAE Vmp (mV) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `all`, semilla 2 | | | | | | | | |
| `control`, semilla 2 | | | | | | | | |
| `all`, semilla 3 | | | | | | | | |
| `control`, semilla 3 | | | | | | | | |
| `all`, media y desviación, semillas 2 y 3 | | | | | | | | |
| `control`, media y desviación, semillas 2 y 3 | | | | | | | | |

| Comparación pareada en los 374, semillas 2 y 3 | Mediana de la diferencia `all` − `control` | Wilcoxon p |
| --- | --- | --- |
| Error de PCE de curva completa | | |
| Error de PCE en la ventana | | |
| p95 de Poisson por dispositivo | | |
| p95 de continuidad por dispositivo | | |
| p95 de transporte n por dispositivo | | |
| p95 de transporte p por dispositivo | | |

| Brazo y semilla | Error de signo de 0 a 0,15 V | Error de signo en la ventana | Error de signo junto a Voc | Cruce prematuro, ausente o múltiple |
| --- | --- | --- | --- | --- |
| `all`, semilla 2 | | | | |
| `control`, semilla 2 | | | | |
| `all`, semilla 3 | | | | |
| `control`, semilla 3 | | | | |

**Amenazas propias.** Dos semillas miden la varianza entre inicializaciones de forma gruesa. El no determinismo de la GPU introduce una variación entre corridas que no se mide. El umbral de estabilidad se fijó antes de correr, con un margen amplio frente a las explosiones de la forma de r18 (de 1e9 a 1e25 veces); una inestabilidad menor que ese umbral no lo dispara y se lee en la tabla de estabilidad. La magnitud de la pérdida de `all` depende de la escala $\tau_K$ de r20 y no es comparable con la de otras formas del transporte. Las cinco escalas fijas de datos se declaran como constantes antes de correr; vienen de una medición anterior del error de datos y no se recalculan por semilla. Los términos de la época 1 de las semillas 2 y 3 de `all` se vieron en el lanzamiento cancelado; el resto de sus entrenamientos, y los de `control`, no los vio nadie.

**Resultado registrado de E15 (2026-12-06), criterio no cumplido.** Los cuatro entrenamientos completaron las 500 épocas y se evaluaron con `last` sobre los 374 dispositivos de validación como un solo conjunto; los 196 de prueba no se tocan. La parte (i) se cumple: `last` es finito en los cuatro entrenamientos, y el mayor cociente de un término sobre su media de la época 1 fue 1,758 en `all` semilla 2 (Poisson, época 42) y 1,687 en `all` semilla 3 (Poisson, época 39), sin ninguna época por encima de 1000. La parte (ii) no se cumple: el Wilcoxon pareado bilateral sobre el error absoluto de PCE de curva completa, promediado sobre las semillas 2 y 3, da p = 1,2e-62 con mediana de la diferencia `all` − `control` de +0,3246 pp, a favor de `control`, y el MAE de PCE en la ventana de `all` es 45,9 veces el de `control` (límite 1,10).

- `all`: MAE de PCE de curva completa de 0,806 y 0,804 pp en las semillas 2 y 3, error relativo medio de 3,65 % y 3,64 %, 150 y 149 de 374 dentro del 1 %; MAE en la ventana igual al de curva completa; MAE de Jsc de 0,722 mA/cm² en las dos, de Voc de 0,72 y 0,71 mV, de FF de 0,45 y 0,43 pp y de Vmp de 0,99 y 1,12 mV.
- `control`: MAE de PCE de curva completa de 0,0180 y 0,0187 pp, error relativo medio de 0,085 % y 0,089 %, 370 de 374 dentro del 1 % en las dos; MAE en la ventana de 0,0171 y 0,0180 pp; MAE de Jsc de 0,74 y 0,94 mA/cm², de Voc de 0,18 mV, de FF de 3,25 y 5,03 pp y de Vmp de 0,35 y 0,38 mV.
- Lecturas secundarias pareadas, mediana de `all` − `control` con su Wilcoxon: p95 de Poisson +0,110 (p = 1,6e-60) y de continuidad +0,086 (p = 4,8e-63), mayores en `all`; p95 de transporte n −262,6 y de transporte p −55,8 (p de 4,8e-63 y 5,6e-63), menores en `all`. Curvas con error de signo: 8 y 4 en `all`, todas en la ventana y junto a Voc, con cruce prematuro, ausente o múltiple; 1 y 1 en `control`; ninguna entre 0 y 0,15 V.

Lectura exploratoria, fuera del criterio: el Jsc de `all` coincide en las dos semillas hasta 2e-11, lo que es consistente con una recombinación predicha casi nula en 0 V (T cercana a 1); la lectura es inferida y no medida. Por la regla del experimento no se agregan semillas. Resultados en <almacenamiento-workstation>/TDG/E15_fisica_r20/eval/ (e15_verdict.md, e15_verdict.json y las evaluaciones por brazo y semilla); la copia local a Models/E15/ con verificación sha256 queda pendiente.

**Decisión del operador del 2026-12-06 sobre E16.** Al registrar E15 se señaló que la lectura de la Fase 0 de E16 puede quedar determinada de antemano: E15 `control` ya muestra p95 de transporte mayores que E15 `all`, y un término que solo `all` entrena tiende a ser menor en `all` sin que eso pruebe un defecto de la formulación. El operador decidió no cambiar la Fase 0 y lanzar E16 tal como está declarado en esta revisión, primero con el ensayo previo y después con la Fase 0 y la Fase 1. La observación queda como amenaza a la validez de la lectura de la Fase 0.

## Experiment [exp:E16] — Escalas naturales de la pérdida sin τ: por qué no bajan los cuasiniveles y qué escala de datos usar

Pone a prueba las variantes de escala de la Sección 12 de r21: los residuos naturales de la Ec. 50, sin $\tau$, divididos solo por $q^{*}$, $\hat G_{\max}$ y $J_{\mathrm{gen}}$, y las pérdidas de datos $\mathcal L^{\mathrm N}$ y $\mathcal L^{\mathrm S}$ de la Ec. 51 [tests:E16]. La afirmación es doble. Primero, que con esas escalas los términos de datos de $\phi_n$ y $\phi_p$ bajan en el brazo con física. Segundo, que una de las dos variantes deja una red que predice la PCE de curva completa al menos tan bien como la receta de E15, sin ninguna constante elegida a mano.

**Origen.** En E15, `all` dejó sin mover los términos de datos de $\phi_n$ y $\phi_p$ entre las épocas 1 y 500 en las semillas 2 y 3: el MSE directo de $\phi_n$ fue de 11,99 a 11,99 y el de $\phi_p$ de 21,56 a 21,50, en unidades de $V_T^2$. En cambio, `control` de la semilla 2 ya tenía en la época 100 un MSE de validación de 0,014 en $\phi_n$ y de 0,007 en $\phi_p$. La corrección aprendida de los dos cuasiniveles de `all` quedó casi en cero sin que la $\tanh$ se saturara. En 24 estados de entrenamiento de la época 500, la razón entre las normas de gradiente de la física y de los datos midió 54 y 132 en la rama de $\phi_n$ y 4,6 y 6,4 en la de $\phi_p$. Con $\tau = 10^{-2}$ cada término físico va multiplicado por $10^{4}$. Decisiones del operador del 2026-12-06: se cancela el estudio de pesos con Optuna, la física pasa a escalarse solo por $q^{*}$, $\hat G_{\max}$ y $J_{\mathrm{gen}}$, la escala de los datos se elige por un criterio declarado y no a mano, la duración de las corridas no tiene mínimo, y el reporte final se hace sobre los 374 dispositivos.

**Hipótesis.** Hay dos explicaciones excluyentes para E15:

- **(a) Optimización:** la física solo pesa de más. Entonces, con la Ec. 50 sin $\tau$, los cuasiniveles del brazo con física se acercan a los de su control.
- **(b) Formulación:** algún residuo de la Ec. 50 es menor en la red de E15 `all` que en la de E15 `control`, sobre los mismos estados. Ese residuo favorece cuasiniveles incorrectos, y ningún cambio de escala lo corrige.

E16 decide entre (a) y (b) antes de comparar variantes. Si se cumple (a), compara N con S.

**Variables.** La variable independiente es la escala de la pérdida, con tres variantes:

- **R:** la receta de E15, con la Ec. 49 de r20, sus $\tau$, el factor 10 y las $s_c$.
- **N:** la Ec. 51, $\mathcal L^{\mathrm N}$, todo en unidades naturales.
- **S:** la Ec. 51, $\mathcal L^{\mathrm S}$, con cada canal de datos dividido por $\sigma_c$.

Cada variante tiene un brazo `all` y un brazo `control`. El control minimiza solo la parte de datos de su propia variante y registra los residuos de la Ec. 50 sin gradiente. Se controlan la red de estados y su decodificador (Ecs. 34, 44 y 45), la inicialización y el orden de lotes por semilla, los puntos de física, Adam con recorte de la norma del gradiente en 1, el calendario de lr de E15 y el lote. Las variables dependientes son:

- el MSE directo de los cinco canales en entrenamiento y en los 374;
- la PCE de curva completa;
- los dispositivos dentro del 1 %;
- el p95 por dispositivo de los cuatro residuos de la Ec. 50 en los estados de la ventana;
- la razón entre las normas de gradiente de la física y de los datos por rama;
- la estabilidad, medida como en E15.

**Datos.** Los de E15. Entrenamiento con las 1.566 curvas de entrenamiento de base_fixed, split congelado con sha256 b007aa06, y los nueve estados de la ventana MPP de cada curva. Validación con los 374 dispositivos como un solo conjunto, con igual peso por dispositivo, también en la validación de cada época durante el entrenamiento. Los checkpoints `best_pce.pt` y `best_phys.pt` se guardan, pero ninguna decisión los usa: las decisiones leen `ep100.pt` en la Fase 1 y `last.pt` en la Fase 2. Los 196 de prueba no se tocan. $\sigma_c$ es la desviación estándar poblacional de cada canal sobre los estados de entrenamiento. Se calcula al inicio de cada corrida de S a partir de esos mismos estados, así que es determinista e idéntica en todas las corridas, y queda registrada en el history.json de cada una.

**Fase 0. Diagnóstico sin entrenar.**

- **T1.** Se evalúa cada $\langle \tilde r_k^{2} \rangle$ de la Ec. 50 con los `last` de la época 500 de E15 `all` y E15 `control`, en las semillas 2 y 3, sobre los mismos puntos admitidos de los estados de la ventana de los 374. Se reporta el término, la red y la semilla.
- **T1b.** Se mide la norma del gradiente de la parte de datos y de la parte física respecto de los parámetros de cada una de las tres ramas de la red: la base, que produce $\phi$; el portador n, que produce $\phi_n$ y $u_n$; y el portador p, que produce $\phi_p$ y $u_p$. Las corrientes $j_n$ y $j_p$ no tienen parámetros propios: salen de $u = (u_n - u_p)/2$, que se construye con los dos portadores, así que su gradiente queda contado en esas dos ramas. Se mide en 24 estados de entrenamiento fijos. Se mide para la receta R, en la inicialización de la semilla 2 y en la época 500 de E15 `all`, y para N y S en la inicialización de la semilla 2.
- **Lectura de la Fase 0.** Si en las dos semillas el control da un valor mayor que `all` en algún término $k$, se cumple (b) para ese término. E16 se detiene antes de la Fase 1, y el residuo se lleva a una nueva deliberación de la propuesta. Si no, se cumple (a) y sigue la Fase 1. La Fase 0 no entrena ninguna red.

**Fase 1. Cribado.** Cuatro entrenamientos nuevos desde cero, todos con la semilla 2: `all` y `control` de N, y `all` y `control` de S. Cada uno sigue el calendario de lr de E15 para 500 épocas (calentamiento lineal de 1 época y coseno de 1e-4 a 2e-6) y se detiene en la época 100. Así, su estado de entrenamiento es comparable con el `ep100.pt` de E15, que es la referencia R y no se vuelve a correr. Las redes que se comparan son los checkpoints de la época 100. Las cuatro redes de N y S, y los `ep100.pt` de E15 `all` y `control` de la semilla 2, se evalúan sobre los 374 con el lector de curva completa de E15. En la tabla de la Fase 1, cada columna de p95 es la mediana sobre los 374 del p95 por dispositivo del residuo.

**Fase 2. Confirmación.** La variante ganadora se entrena en sus dos brazos con las semillas 2 y 3, desde cero, con el calendario completo de E15 de 500 épocas, y se evalúa con `last` sobre los 374. R es solo la referencia de la Fase 1: no compite en la regla 2 y no tiene Fase 2.

**Reglas de decisión de la Fase 1, declaradas antes de correr:**

1. Los cuasiniveles bajan en una variante si el MSE de validación de $\phi_n$ y de $\phi_p$ de su `all` en la época 100 es a lo sumo 2 veces el de su `control` en la misma época.
2. Entre las variantes N y S que cumplen la regla 1 y tienen sus dos brazos estables, gana la de menor MAE de PCE de curva completa de su `all` en los 374. Si las dos quedan a menos del 5 % una de otra, gana N por ser la más simple. Si ninguna cumple la regla 1, no hay ganador: el resultado se registra y la escala se lleva a una nueva deliberación.
3. La regla 3 es la de la Fase 2 y se juzga con el criterio de éxito.

**Código.** Todo vive en el repositorio `implementations/pinn-solar-staged`, en módulos ligados a r21 y a esta revisión. Se ejecuta desde una copia de un commit publicado, desplegada en `<almacenamiento-workstation>/TDG/E16_escalas_naturales/code/`. El entrenamiento reutiliza la red, el decodificador, los puntos de física y el optimizador de E15. Solo agrega la Ec. 50 sin $\tau$ y las pérdidas N y S de la Ec. 51, que se eligen con una opción de variante y un brazo. Ninguna corrida lee la configuración de otra. Los lanzadores son `scripts/launch_e16.sh <variante> <brazo> <semilla>` y `scripts/eval_e16.sh`, y se usan solo a través de `gpu_launch.sh` y con la autorización del operador. El diagnóstico de la Fase 0 es un módulo del mismo repositorio que solo lee checkpoints de E15.

**Requisitos de lanzamiento.**

1. `verify` y `agree` de `/experimental-implementation` sin hallazgos abiertos contra esta revisión y contra r21, y la suite en verde en la workstation.
2. Un ensayo en la workstation con la semilla 0, de N y S en sus dos brazos, 3 épocas cada uno, más su evaluación sobre los 374. El ensayo no decide nada. Sus salidas quedan en `E16_escalas_naturales/ensayo/` y sus números no se reportan.
3. Que hayan terminado los entrenamientos y la evaluación de E15, que la Fase 0 necesita.

**Salidas.** Todo va a la partición de datos de la workstation, `<almacenamiento-workstation>/TDG/E16_escalas_naturales/`, con estas carpetas:

- `fase0/`;
- `{N,S}/{all,control}/seed_N/`, de la Fase 1, con history.json, last.pt, ep100.pt y DONE;
- `fase2/{N,S}/{all,control}/seed_N/`, de la Fase 2, con los mismos archivos y los `epNNN.pt` cada 100 épocas;
- `ensayo/`, con el ensayo previo, que no se reporta;
- `logs/`;
- `eval/`.

La partición del sistema no recibe ninguna salida. Cuando todo termine, la carpeta se copia a `implementations/pinn-solar-staged/Staged-PINN-Solar/Models/E16/` y la copia se verifica con sha256, sin que entre a los commits.

**Análisis.** La unidad estadística es el dispositivo. En la Fase 1 hay una semilla por brazo: se reportan los valores y se aplican las reglas 1 y 2, sin prueba de significancia. En la Fase 2, el error absoluto de PCE de curva completa por dispositivo se promedia sobre las semillas 2 y 3, y los brazos se comparan con el Wilcoxon pareado bilateral sobre los 374, como en E15. El p95 de los residuos y el MSE de los cuasiniveles se tratan igual.

**Success criterion:** se cumplen las tres partes: (i) en la Fase 0, ningún término de la Ec. 50 es mayor en E15 `control` que en E15 `all` en las dos semillas; (ii) en la Fase 1, al menos una de las variantes N o S cumple la regla 1 y sus dos brazos son estables, sin que ningún término de su pérdida pase en alguna época de 1000 veces su media de la época 1; (iii) en la Fase 2, el `all` de la variante ganadora es estable en las dos semillas, el MSE de validación de $\phi_n$ y de $\phi_p$ de su `all` es a lo sumo 2 veces el de su `control`, y el Wilcoxon pareado bilateral sobre el error absoluto de PCE de curva completa, promediado sobre las semillas 2 y 3, da una mediana de la diferencia `all` − `control` menor o igual a cero.

**Después del criterio.** Si se cumple, la variante ganadora reemplaza la Ec. 49 en una nueva deliberación de la propuesta, y la regla 14 de la guía dPV se reescribe con ella. Si no se cumple, el resultado se registra tal cual y no se agregan semillas para buscarlo.

**Prioridad y costo.** Núcleo. Fase 0: menos de 1 h de GPU. Fase 1: dos `all` en paralelo, unas 2,8 h, y dos `control` en paralelo, unas 1,6 h; en total unas 4,5 h de pared. Fase 2: dos `all` en paralelo, de 14 a 18 h, y dos `control`, de 8 a 10 h. El ensayo cuesta unos 10 minutos. La RTX A5000 admite a lo sumo dos corridas a la vez.

| Parameter | Valor |
| --- | --- |
| Variantes | R (E15, referencia, no se vuelve a correr), N y S de la Ec. 51 de r21 |
| Residuos físicos de N y S | Ec. 50 de r21, sin τ, peso 1 |
| Datos de N | MSE directo, potenciales en V_T y corrientes en fracciones de J_gen, peso 1 |
| Datos de S | MSE de cada canal dividido por su desviación estándar en entrenamiento, peso 1 |
| Semilla de la Fase 1 | 2 |
| Semillas de la Fase 2 | 2 y 3 |
| Épocas de la Fase 1 | 100, con el calendario de E15 para 500 épocas |
| Épocas de la Fase 2 | 500 |
| Learning rate | calentamiento lineal de 1 época y coseno de 1e-4 a 2e-6 sobre 500 épocas |
| Recorte de gradiente | norma 1 |
| Lote | 64 estados, 221 actualizaciones por época |
| Umbral de estabilidad | 1000 veces la media del término en la época 1 |
| Regla 1 | MSE de validación de phi_n y phi_p de all a lo sumo 2 veces el de su control |
| Empate de la regla 2 | 5 % del MAE de PCE de curva completa |
| Estados de T1b | 24 estados de entrenamiento fijos |
| Ensayo previo | semilla 0, N y S en sus dos brazos, 3 épocas cada uno, no se reporta |
| Dispositivos de validación | 374, un solo conjunto |
| Salidas en la workstation | <almacenamiento-workstation>/TDG/E16_escalas_naturales/ |

| Red de E15, época 500 | Poisson natural | Continuidad natural | Transporte n natural | Transporte p natural |
| --- | --- | --- | --- | --- |
| `all`, semilla 2 | | | | |
| `control`, semilla 2 | | | | |
| `all`, semilla 3 | | | | |
| `control`, semilla 3 | | | | |

| Rama de la red | Razón física/datos, R al inicio | Razón física/datos, R en la época 500 de E15 | Razón física/datos, N al inicio | Razón física/datos, S al inicio |
| --- | --- | --- | --- | --- |
| base (phi) | | | | |
| portador n (phi_n, u_n) | | | | |
| portador p (phi_p, u_p) | | | | |

| Variante y brazo, semilla 2, época 100 | MSE phi_n validación | MSE phi_p validación | MAE PCE curva completa (pp) | Dentro del 1 % | p95 Poisson | p95 continuidad | p95 transporte n | p95 transporte p | Estable |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R `all` (E15) | | | | | | | | | |
| R `control` (E15) | | | | | | | | | |
| N `all` | | | | | | | | | |
| N `control` | | | | | | | | | |
| S `all` | | | | | | | | | |
| S `control` | | | | | | | | | |

| Fase 2, brazo y semilla | MSE phi_n validación | MSE phi_p validación | MAE PCE curva completa (pp) | Error relativo medio (%) | Dentro del 1 % | MAE PCE en la ventana (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| ganadora `all`, semilla 2 | | | | | | |
| ganadora `control`, semilla 2 | | | | | | |
| ganadora `all`, semilla 3 | | | | | | |
| ganadora `control`, semilla 3 | | | | | | |
| `all`, media y desviación | | | | | | |
| `control`, media y desviación | | | | | | |

| Comparación pareada de la Fase 2 en los 374 | Mediana de la diferencia `all` − `control` | Wilcoxon p |
| --- | --- | --- |
| Error de PCE de curva completa | | |
| MSE de phi_n por dispositivo | | |
| MSE de phi_p por dispositivo | | |
| p95 de Poisson por dispositivo | | |
| p95 de transporte n por dispositivo | | |
| p95 de transporte p por dispositivo | | |

**Amenazas propias.**

- **La Fase 1 usa una sola semilla.** Su decisión es un cribado, y la Fase 2 la confirma con dos.
- **Detener en la época 100 un calendario de 500 épocas deja el lr alto.** Las redes de la Fase 1 no están convergidas, y el orden entre variantes podría cambiar más tarde. Por eso la Fase 2 entrena el calendario completo.
- **El recorte de la norma en 1 hace que la escala global de la pérdida importe.** Sin $\tau$ los gradientes de la física son unas $10^{4}$ veces menores, así que el recorte actúa menos en N y S que en R. Ese efecto es parte de la variable y no se separa.
- **Las razones de gradiente se miden en estados de muestra** y no en un registro continuo del optimizador.
- **La Fase 1 elige la variante sobre los mismos 374 de la Fase 2.** La comparación entre variantes queda sesgada hacia la elegida. La comparación `all` frente a `control` de la Fase 2 no lo está, porque los dos brazos usan la misma variante.
- **$\sigma_c$ sale de los mismos estados de entrenamiento** y es la misma en todas las semillas y brazos.
- **T1 usa las redes de E15 `control` como representantes de cuasiniveles correctos.** Su error de datos no es cero, así que T1 compara dos redes y no la red con la solución de $\partial\mathrm{PV}$.

**Resultado registrado de la Fase 0 de E16 (2026-12-06): se cumple (b) y E16 se detiene; criterio no cumplido.** Antes de la Fase 0 corrió el ensayo previo (semilla 0, N y S en sus dos brazos, 3 épocas, evaluación sobre los 374, T1 y T1b sobre el ensayo de E15 y el veredicto de la Fase 1); pasó las 57 comprobaciones de su verificación, en `E16_escalas_naturales/ensayo/VERIFICACION.md`, y no se reporta. La Fase 0 se evaluó con los `last` de la época 500 de E15 `all` y `control`, en las semillas 2 y 3, sobre los puntos admitidos de los estados de la ventana de los 374.

- T1, $\langle \tilde r_k^{2} \rangle$ de `all` frente a `control` en las semillas 2 y 3: Poisson 0,025 y 0,026 frente a 0,126 y 0,030; continuidad 0,0097 y 0,0100 frente a 0,0012 y 0,0012; transporte n 0,17 y 0,14 frente a 1,8e7 y 1,8e7; transporte p 0,45 y 0,39 frente a 2,6e6 y 2,1e6. El control es mayor en Poisson, transporte n y transporte p en las dos semillas, así que por la lectura de la Fase 0 se cumple (b) para esos tres términos, E16 se detiene antes de la Fase 1 y la parte (i) del criterio no se cumple. La continuidad va en sentido contrario.
- T1b, cociente entre las normas de gradiente de la física y de los datos en las ramas base, portador n y portador p: R en la inicialización de la semilla 2, 3,4e3, 2,7e5 y 3,5e5; R en E15 `all` de la época 500, 0,50, 211 y 156; N en la inicialización, 5,3e4, 4,0e6 y 3,6e6; S en la inicialización, 2,8e5, 8,8e6 y 1,4e7.

Lectura, sujeta a la amenaza ya declarada: T1 compara la red `all` con la red `control` y no con la solución de $\partial\mathrm{PV}$, y `control` nunca entrenó la física, así que sus residuos de transporte grandes no prueban por sí solos que la formulación favorezca cuasiniveles incorrectos. Sí queda medido que E15 `all` lleva el transporte a $\langle \tilde r^{2} \rangle$ menor que 0,5 con $\phi_n$ y $\phi_p$ sin aprender: residuos pequeños conviven con cuasiniveles incorrectos, lo que es compatible con (b). T1b muestra además que, sin $\tau$, N y S aumentan el desbalance inicial en las ramas de los portadores entre 15 y 40 veces respecto de R. Por la regla del experimento, las Fases 1 y 2 no se corren y no se agregan semillas; el residuo pasa a una nueva deliberación de la propuesta. Resultados en <almacenamiento-workstation>/TDG/E16_escalas_naturales/fase0/ (t1.json y t1b.json).

## Experiment [exp:E17] — Residuos frente a dPV y oposición de gradientes en los checkpoints de E15

E17 contrasta la sensibilidad del transporte de la Ec. 50 a los errores de cuasinivel y el diagnóstico de interferencia de la Sección 12 de [r22](../proposals/research-concept-entrenamiento-por-etapas-de-una-pinn-no-lineal-para-el-model-r22.md). La física y los pesos usados para medir gradientes son los de las Ecs. 48 y 49. [claims:48] [claims:49] [claims:50] [tests:E17]

**Hipótesis.** La referencia dPV y una red pueden quedar ordenadas de modo distinto por el residuo de transporte y por el error del cuasinivel. Para probar si el transporte responde a una mejora local de perfil se perturba una rama por vez hacia un MSE menor del cuasinivel. Para probar oposición de gradientes se contrasta si el descenso en física aumenta ese MSE a primer orden. Las señales pueden coexistir y se juzgan por portador.

**Datos y controles.** Se usan los 374 dispositivos de validación de E15 como un solo conjunto, con igual peso por dispositivo. Se conservan los UID, los voltajes guardados de la ventana MPP, la admisión y los índices de nodos y caras de T1. Se leen los cuatro `last.pt` de E15 a época 500, `all` y `control` de las semillas 2 y 3, con sus escalas y su decodificador originales. Se verifica la identidad de checkpoints, estados y mapas de anclas antes del diagnóstico. El conjunto de entrenamiento solo aporta las escalas ya fijadas y los 196 dispositivos de prueba quedan reservados. Las variables de comparación son el brazo, la semilla de origen, el método de derivación de la referencia, la rama y la dirección de la perturbación. Las medidas son la media del cuadrado de cada residuo por dispositivo, el MSE del cuasinivel en los nodos supervisados de esos estados, los productos escalares y sus normas.

**T1. Comparación en la malla.** Se evalúan los cuatro términos de la Ec. 50 en el soporte de T1. Para las redes se usan diferenciación automática y las corrientes predichas por el decodificador. Para dPV se usa la segunda diferencia nodal de $\phi$ en Poisson y la diferencia de las corrientes de las caras adyacentes dividida por la distancia entre caras en continuidad. Se reutilizan las unidades, las densidades, Auger y las escalas de las Ecs. 48 y 50. Como control discreto se reportan Poisson, continuidad y la diferencia entre las corrientes de cara guardadas y los flujos Scharfetter–Gummel calculados sobre los campos dPV, en las mismas escalas y puntos. Se coteja también la media agrupada de los puntos de las redes con T1 de E16. La regla de decisión usa las medias por dispositivo.

Para el transporte de dPV se fijan las corrientes guardadas y las densidades calculadas con los potenciales interpolados linealmente en la cara. El método A usa la pendiente de los dos nodos adyacentes. El método B deriva en la cara un polinomio cúbico local que interpola cuatro nodos consecutivos del mismo lado de la unión. La plantilla incluye ambos nodos de la cara y toma el bloque de cuatro cuyo centro quede más próximo a la cara, con desempate por el menor índice y uso unilateral en los extremos. Solo se usan nodos de referencia convergidos. Si falta soporte para una plantilla se registra el dispositivo, estado e índice afectado. Se reporta la cobertura y los contrastes que requieren esa reconstrucción quedan indeterminados si falta cobertura en el soporte predeclarado. La comparación con A y los resultados de las redes conservan el soporte de T1.

Por dispositivo y portador, $S$ es la media sobre las caras admitidas de la diferencia absoluta entre los residuos al cuadrado de A y B. Si $M_A$, $M_B$ y $M_{\mathrm{all}}$ son las medias del cuadrado, la señal de orden desfavorable a la referencia es $\min(M_A,M_B)-M_{\mathrm{all}}-S$. Se reportan también ambas diferencias con `all` y `control` sin el descuento y la proporción de dispositivos con inversión de orden entre A y B. $S$ mide sensibilidad al método en esta malla. Las dos reconstrucciones no permiten estimar el error de discretización por refinamiento.

**T2. Respuesta a perturbaciones.** Para cada dispositivo, portador y `all` se calcula el gradiente $g_q$ del MSE directo del cuasinivel del portador $q$ respecto de los parámetros de su rama. Se evalúa el decodificador con dos desplazamientos virtuales en la dirección $-g_q$. El paso completo es $0.01\,L_q/\lVert g_q\rVert^2$ donde $L_q$ es el MSE directo del cuasinivel, y el otro es la mitad. El factor fija una disminución relativa nominal de primer orden. Los pesos de los demás componentes se mantienen fijos en la evaluación funcional y se recomputan densidades, recombinación, contexto, corrientes y contactos con el decodificador. No hay paso del optimizador ni se guardan pesos perturbados. Si ambos pasos bajan el MSE observado, la señal es la menor de las dos caídas de la media cuadrática de su transporte menos $S$. Si el gradiente es nulo se registra señal cero. Si alguno de los pasos no baja el MSE, la señal es el menor valor entre cero y la señal calculada con las dos caídas de transporte. Se registra el motivo junto con las diferencias observadas. Una evaluación no finita se registra como faltante para el contraste y deja su lectura indeterminada. El alcance son las dos perturbaciones predeclaradas.

**T3. Oposición de gradientes.** Para cada checkpoint, dispositivo y rama portadora se calcula el gradiente de la suma física de la Ec. 49, $g_F$, y el gradiente de la parte de datos completa de esa ecuación, $g_D$, ambos restringidos a la rama. Se usan los mismos estados y puntos admitidos para todos los checkpoints. La continuidad de huecos queda fuera de la suma física. Se informa $g_F\cdot g_q$, el coseno entre $g_F$ y $g_q$, sus normas y el producto escalar del gradiente combinado con $g_q$. La señal primaria para `all` es el coseno con signo cambiado, y el coseno se registra como indefinido cuando alguna norma es cero. En esos casos la señal primaria es cero, coherente con una variación de primer orden nula. Se cuenta además cuántos dispositivos satisfacen simultáneamente $g_D\cdot g_q>0$ y $(g_D+g_F)\cdot g_q<0$. En `control` el gradiente de física se calcula como diagnóstico contrafactual. Los productos se calculan en doble precisión y corresponden a la dirección de descenso sin precondicionar, antes del recorte. Las normas por sí solas no indican oposición.

**Análisis.** Cada dispositivo aporta un valor por semilla a cada una de las tres señales primarias por portador. Se reportan por semilla y se promedian dentro de cada dispositivo para el contraste. Se toma la mediana entre dispositivos y se usa el límite inferior unilateral bootstrap pareado, con 20.000 remuestreos a semilla 22, estratificado por material y preservando juntos cada ancla y sus variantes. Cada dispositivo sin variantes figura como bloque unitario. Se ajusta por Bonferroni a nivel familiar de 0,05 para los seis contrastes. Si falta el mapa de anclas o cobertura válida para un contraste, se reporta la lectura descriptiva y se deja indeterminado su contraste. El remuestreo cuantifica la variación entre dispositivos con los checkpoints fijos. Los estados, nodos, caras y repeticiones del remuestreo no cuentan como semillas de entrenamiento.

**Success criterion:** se declara cada señal por portador cuando su mediana es estrictamente positiva en ambas semillas y su límite inferior ajustado es mayor que cero. T1 identifica un orden desfavorable a dPV que supera la discrepancia entre reconstrucciones. T2 identifica una caída resoluble del residuo al mejorar el cuasinivel en ambas perturbaciones. T3 identifica oposición local de la física al ajuste. Se reportan las seis lecturas aun cuando alguna resulte indeterminada. La PCE de curva completa de E15 se incluye como contexto predictivo, fuera del criterio.

**Prioridad y costo.** Núcleo. Presupuesto preliminar de 2 a 6 horas de pared en la A5000 para lectura, derivadas, gradientes y perturbaciones virtuales. Se registra el tiempo de cada tarea. Cero entrenamientos y una evaluación determinista por checkpoint. Los diagnósticos se ejecutarán únicamente tras autorización del operador y verificación de la implementación ligada a r22 y a este protocolo.

**Reporte previsto.** Un archivo por dispositivo con UID, estados y conteos de puntos admitidos, método y cobertura, errores y residuos por checkpoint, ambas perturbaciones, los productos escalares y normas. Las tablas de resumen conservan un solo conjunto de validación.

| Método o checkpoint | Cobertura | Poisson | Continuidad | Transporte n | Transporte p | MSE del cuasinivel n | MSE del cuasinivel p | MAE de PCE de curva completa |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dPV, control discreto | | | | | | | | |
| dPV, método A | | | | | | | | |
| dPV, método B | | | | | | | | |
| E15, all, semilla 2 | | | | | | | | |
| E15, control, semilla 2 | | | | | | | | |
| E15, all, semilla 3 | | | | | | | | |
| E15, control, semilla 3 | | | | | | | | |

| Señal y portador | Mediana semilla 2 | Mediana semilla 3 | Mediana del efecto pareado | Límite inferior ajustado | Dictamen |
| --- | --- | --- | --- | --- | --- |
| T1, orden desfavorable a dPV, n | | | | | |
| T1, orden desfavorable a dPV, p | | | | | |
| T2, respuesta a perturbación, n | | | | | |
| T2, respuesta a perturbación, p | | | | | |
| T3, oposición, n | | | | | |
| T3, oposición, p | | | | | |

| Checkpoint y rama | Producto escalar física y cuasinivel | Coseno | Norma física | Norma del cuasinivel | Inversiones de descenso | Casos de norma nula |
| --- | --- | --- | --- | --- | --- | --- |
| E15, all, semilla 2, rama n | | | | | | |
| E15, all, semilla 2, rama p | | | | | | |
| E15, control, semilla 2, rama n | | | | | | |
| E15, control, semilla 2, rama p | | | | | | |
| E15, all, semilla 3, rama n | | | | | | |
| E15, all, semilla 3, rama p | | | | | | |
| E15, control, semilla 3, rama n | | | | | | |
| E15, control, semilla 3, rama p | | | | | | |

**Comparación y evidencia externa.** La referencia numérica son los perfiles de dPV y el control de aprendizaje son los checkpoints de E15 solo con datos. En la búsqueda de esta deliberación no se encontró un benchmark público para el panel de 374 ni un protocolo externo para esta comparación. Mann et al., Computer Physics Communications (2022), documentan el simulador y su discretización. [Artículo y apéndice D](https://arxiv.org/html/2105.06305v3#A4) [verified: 2026-12-06] · [Repositorio de dPV](https://github.com/romanodev/deltapv) [verified: 2026-12-06]

Wang et al., NeurIPS (2025), describen el diagnóstico direccional por coseno entre gradientes. E17 lo aplica a ramas de los checkpoints ya entrenados. El remuestreo usa los bloques del panel descritos en E10. [Alineación de gradientes en PINN, Sec. 3](https://arxiv.org/html/2502.00604#S3) [verified: 2026-12-06]

**Amenazas y exclusiones.** T1 enfrenta una reconstrucción de datos discretos con derivadas exactas de una red continua y depende de las dos plantillas fijadas. T2 depende de las direcciones accesibles desde el checkpoint y de las amplitudes evaluadas. T3 mide un efecto local que el estado de Adam y el recorte pueden cambiar. Los dispositivos comparten los checkpoints y parte del panel comparte anclas. Las dos semillas disponibles fijan el alcance de la lectura. Se dejan fuera el refinamiento de malla y las nuevas corridas de N y S. Se conserva el lector de PCE y el criterio cerrado de E16. El diagnóstico no decide por sí solo una nueva forma de la pérdida.

**Resultado registrado de E17 (2026-12-06): ninguna de las seis señales se declara; criterio no cumplido.** Implementación en el commit `0122abc`, ligada a v38 y r22. Antes de la producción corrió un ensayo previo sobre 4 dispositivos, marcado como no publicable, que pasó y no se reporta. La producción corrió el 2026-12-06 en la A5000 sobre los 374 dispositivos de validación como un solo conjunto. Se usaron los cuatro `last` de la época 500 de E15 con el mapa de anclas, 20.000 remuestreos a semilla 22 y ajuste de Bonferroni para seis contrastes. Tomó 240 s de pared, muy por debajo del presupuesto de 2 a 6 horas. La cobertura fue completa en los cuatro términos y en los tres métodos de referencia, con 1.662.804 puntos de 1.662.804. El cotejo con T1 de E16 coincide en todos los checkpoints y términos, con diferencias relativas menores que 1e-4.

- **T1, media cuadrática de los residuos de la Ec. 50.**
  - **Control discreto de dPV:** Poisson 1,2e-19, continuidad 3,5e-12, transporte n y p 2,9e-19 y 7,6e-19, este último medido entre las corrientes de cara y Scharfetter–Gummel.
  - **Transporte n y p de dPV:** 5,3e-7 y 6,7e-6 por el método A; 2,8e-7 y 3,1e-6 por el método B.
  - **E15 `all`, semillas 2 y 3:** transporte n 0,17 y 0,14; transporte p 0,45 y 0,39.
  - **E15 `control`:** transporte n 1,8e7; transporte p 2,6e6 y 2,1e6.
  - **Señal T1, mediana del efecto pareado:** −0,103 en n y −0,379 en p. Los límites inferiores ajustados son −0,114 y −0,407. La proporción de inversión de orden entre A y B es cero en los cuatro checkpoints.
- **T2, respuesta a las dos perturbaciones virtuales hacia un MSE menor del cuasinivel en `all`.** Las medianas por semilla son −1,06e4 y −1,01e4 en n, y −2,0e3 y −2,0e3 en p. Los límites inferiores ajustados son −2,18e4 y −5,11e3. Al bajar el MSE del cuasinivel, la media cuadrática del transporte sube varios órdenes de magnitud sobre su valor del checkpoint.
- **T3, oposición entre el gradiente físico y el del cuasinivel en `all`.**
  - **Coseno mediano:** 0,988 y 0,993 en n, y 0,972 y 0,961 en p. La señal es el coseno con signo cambiado, así que su límite inferior ajustado es −0,992 en n y −0,971 en p.
  - **Normas medianas:** la del gradiente físico va de 5,5e6 a 6,5e6 y la del cuasinivel de 2,3 a 5,2.
  - **Inversiones de descenso:** semilla 2, 135 dispositivos en n y 69 en p; semilla 3, 92 en n y 90 en p, de 374. Hay cero casos de norma nula.
  - **`control` como contrafactual:** el coseno mediano va de −0,03 a 0,08 y la norma física de 3,6e9 a 4,7e10.
- **Contexto fuera del criterio.** El MSE del cuasinivel es 11,24 en n y 21,89 en p para `all`, frente a 1,5e-3 y 7e-4 para `control`. El MAE de PCE de curva completa es 0,81 y 0,80 pp para `all`, y 0,018 y 0,019 pp para `control`.

Lectura, sujeta a las amenazas ya declaradas.

- **La referencia queda muy por debajo de `all`.** Con las dos reconstrucciones fijadas, la solución de dPV tiene un residuo de transporte de la Ec. 50 entre 1e4 y 1e6 veces menor que el de E15 `all`, en la media agrupada, y la mediana pareada favorece a la referencia por ambos métodos. En este soporte, la Ec. 50 no ordena a la red con cuasiniveles incorrectos por delante de la referencia. La amenaza que dejó abierta E16, que el residuo admitiera un mínimo incorrecto, no se sostiene con esta medida.
- **No hay oposición de la física a primer orden.** El gradiente físico está casi alineado con el del cuasinivel en la mediana. Aun así, una minoría de dispositivos, entre 69 y 135 por rama, invierte el descenso.
- **Un paso finito pequeño no conserva ese acuerdo de primer orden.** El paso fija una baja nominal del 1 % en el MSE del cuasinivel y dispara el transporte, con normas físicas unas 1e6 veces mayores que las del cuasinivel. Esto es compatible con una física muy rígida en la dirección del cuasinivel y con el desbalance que midió T1b de E16. Es lectura, no criterio.

E17 no decide por sí solo una nueva forma de la pérdida; el resultado pasa a la deliberación de la propuesta. Los resultados están en <almacenamiento-workstation>/TDG/E17_diagnostico_r22/0122abc371cb/produccion/: summary.json, summary.md y un archivo por dispositivo en devices/.

## Experiment [exp:E18] — Transporte con peso acotado frente a repesado de los cuasiniveles, desde cero y sin τ

E18 contrasta la consecuencia de la Sección 13 de [r23](../proposals/research-concept-entrenamiento-por-etapas-de-una-pinn-no-lineal-para-el-model-r23.md). Su pregunta es si el transporte con peso acotado de la Ec. 52, o un repesado de los datos de los cuasiniveles, hace bajar el error de $\phi_n$ y $\phi_p$ que en E15 quedó estancado. Las tres pérdidas son las de la Ec. 53. [claims:52] [claims:53] [tests:E18]

**Origen.** E17 (v39) no declaró ninguna de sus seis señales. Midió que la referencia de $\partial\mathrm{PV}$ tiene un transporte de la Ec. 50 mucho menor que E15 `all`, y que el gradiente físico está casi alineado con el del cuasinivel. También midió que un paso finito hacia cuasiniveles mejores dispara el transporte. r23 lee esto como un problema de condicionamiento del transporte donde el portador es mayoritario. Para atacarlo propone el peso $w = \max(1, \hat\mu\,\hat n/J_{\mathrm{gen}})$, evaluado sin gradiente, y lo enfrenta a un repesado.

**Hipótesis.** Con la pérdida W, el error de datos de $\phi_n$ y $\phi_p$ baja en las primeras 20 épocas, con todos los términos finitos, y queda por debajo del de la pérdida N. La lectura de R separa dos explicaciones: si R baja igual que W, alcanza con dar más peso a los datos de los cuasiniveles; si solo baja W, hace falta cambiar la forma del transporte.

**Variables.** La variable independiente es la pérdida de la Ec. 53.

- **N.** Datos con peso uno y sin dividir, con los potenciales en unidades de $V_T$ y las corrientes en fracciones de $J_{\mathrm{gen}}$. Poisson dividido por $q^{*}$, continuidad de electrones dividida por $\hat G_{\max}$, y el transporte de la Ec. 50.
- **W.** N con el transporte de la Ec. 52.
- **R.** N con peso 10 en los errores de $\phi_n$ y $\phi_p$.

Ningún término lleva $\tau$ y ninguno lleva las escalas fijas de datos de E15. Se controlan la red de estados y su decodificador de E15, la inicialización y el orden de lotes de la semilla, el muestreo de los puntos de física, el optimizador y el calendario. La variable dependiente principal es la media por época, en entrenamiento, de $\langle e_{\phi_n}^{2} \rangle$ y $\langle e_{\phi_p}^{2} \rangle$. En R se mide sin el peso 10, para que los tres brazos se lean en la misma unidad.

**Datos.** Entrenamiento con las 1.566 curvas de base_fixed y solo los nueve estados de la ventana MPP de cada curva. Validación con los 374 dispositivos como un solo conjunto, con igual peso por dispositivo. Los 196 de prueba no se tocan. No se usa ninguna red preentrenada.

**Smoke de 20 épocas.** Cada brazo corre primero un smoke de 20 épocas, desde cero y con la semilla 2. El learning rate sigue el calendario de 200 épocas cortado en la época 20, de modo que el smoke ve las mismas condiciones que el comienzo de la corrida larga. Al terminar la época 20 el brazo se juzga sobre las medias por época de su history.json. Pasa si se cumplen las dos condiciones siguientes:

- las medias de $\langle e_{\phi_n}^{2} \rangle$ y $\langle e_{\phi_p}^{2} \rangle$ de la época 20 son a lo sumo 0,8 veces las de la época 1;
- todos los parámetros y términos son finitos, y ningún término tiene una media mayor que 1000 veces su media de la época 1.

El smoke escribe `GATE_PASS` o `GATE_FAIL` con los valores medidos y guarda `ep020.pt` y `last.pt`. El umbral se fija antes de correr y no cambia con lo que se observe.

**Corrida de 200 épocas.** Solo los brazos que pasan el smoke corren después una corrida nueva de 200 épocas, desde cero, con la semilla 2 y el calendario completo, sin chequeo intermedio. Un brazo que no pasa el smoke no tiene corrida de 200 épocas.

**Cola y lanzamiento.** La RTX A5000 admite a lo sumo dos corridas a la vez. Primero corren en paralelo los smokes de N y W, y el de R se lanza en cuanto uno de ellos termina. Al terminar los tres smokes se lanzan las corridas de 200 épocas de los brazos que pasaron, en el orden N, W, R y con a lo sumo dos a la vez. Todo se lanza automáticamente con `gpu_launch.sh`. El operador autorizó la cadena completa una sola vez, antes de lanzarla, y pidió que corra sin atención. Ninguna otra corrida se lanza sin su autorización.

**Sin ensayo previo.** No hay ensayo aparte. El ensayo de v40 (semilla 0, 3 épocas, chequeo en la época 2) ya comprobó que el chequeo decide, que la cola libera un lugar, que history.json registra los términos sin peso y que la evaluación sobre los 374 termina, y su informe dio ok. El smoke ejercita de nuevo esa misma mecánica con la semilla real. El paso del smoke a la corrida de 200 épocas, si falla, falla al arrancar y queda en el registro; la evaluación se puede repetir desde `last.pt`.

**Ejecuciones previas, fuera del análisis.** El ensayo de v40 corrió el 2026-12-06 entre las 23:31 y las 23:40 de Bogotá; no se reporta y no decide nada. La primera cadena de producción de v40, con el chequeo en la época 10, arrancó a las 23:40 y se detuvo desde el escritorio de la estación a las 23:44, durante la época 2 de N y W. Sus salidas se apartan sin leerlas.

**Código.** Todo vive en `implementations/pinn-solar-staged`, ligado a esta revisión y a r23, y se ejecuta desde una copia de un commit publicado en `<almacenamiento-workstation>/TDG/E18_transporte_w/`. Las pérdidas de la Ec. 53 y el peso de la Ec. 52 van en un módulo con un test por invariante:

- los ceros coinciden con los de la Ec. 50;
- $w \geq 1$ y el peso no propaga gradiente;
- W es igual a N donde $\hat\mu\,\hat n/J_{\mathrm{gen}} \leq 1$;
- R es igual a N más nueve veces los dos errores de los cuasiniveles;
- ningún término lleva $\tau$.

El chequeo del smoke, la cola de dos fases y el veredicto son módulos del mismo repositorio. Cada entrenamiento se lanza con `gpu_launch.sh`.

**Checkpoint.** El chequeo usa la época 20 del smoke en los tres brazos. La lectura secundaria usa `last`, la época 200 de la corrida larga, en los brazos que pasaron el smoke. Ambos se fijan antes de correr.

**Análisis.**

- **Principal.** Compara las medias de entrenamiento de las épocas 1 y 20 del smoke por brazo, con su cociente y la decisión del chequeo.
- **Secundario.** Solo para los brazos que llegaron a la época 200. Se evalúa `last` sobre los 374 con el lector de curva completa de E15 y se reportan el MSE de $\phi_n$ y $\phi_p$ en validación, el MAE de PCE de curva completa y los residuos de la Ec. 50 sin $\tau$. Si dos o más brazos llegan a la época 200, se comparan por dispositivo con el Wilcoxon pareado bilateral sobre el error absoluto de PCE de curva completa. La unidad es el dispositivo, sin agrupar ni separar el panel.
- **Contexto descriptivo, fuera del criterio.** Los valores de E15 `control` de la semilla 2, que entrenó 500 épocas con otra pérdida de datos.

**Success criterion:** W pasa el chequeo de la época 20 del smoke y sus medias de entrenamiento de $\langle e_{\phi_n}^{2} \rangle$ y $\langle e_{\phi_p}^{2} \rangle$ en la época 20 quedan ambas por debajo de las de N en la misma época.

**Lectura de R, declarada antes de correr.** Si R pasa el chequeo con medias en la época 20 no mayores que las de W, el repesado basta para mover los cuasiniveles. Si R no pasa y W sí, hace falta la forma nueva del transporte. Si ninguno pasa, el condicionamiento del transporte no basta para explicar el estancamiento, y el resultado vuelve a la deliberación de la propuesta.

**Después del criterio.** Si se cumple, se proponen en una nueva deliberación las semillas 3 y siguientes con este diseño. Si no se cumple, el resultado se registra tal cual y no se agregan semillas para buscarlo.

**Prioridad y costo.** Núcleo.

- El smoke, del orden de 40 minutos por brazo con dos corridas en paralelo; los tres, del orden de 1 a 1,5 horas.
- Cada corrida de 200 épocas, del orden de 6 a 8 horas de pared con dos corridas en paralelo; con tres brazos que pasen, hasta del orden de 14 horas.
- La evaluación de cada `last`, del orden de minutos.

| Parameter | Valor |
| --- | --- |
| Semilla | 2 |
| Brazos | N, W y R de la Ec. 53 de r23, todos desde cero |
| Épocas | smoke de 20; corrida de 200 para los que pasan; 221 actualizaciones por época |
| Learning rate | calentamiento lineal de 1 época y coseno de 1e-4 a 2e-6 en 200 épocas; el smoke usa sus primeras 20 |
| Optimizador | Adam con recorte de la norma del gradiente en 1, lote de 64 estados |
| Pesos | 1 en todos los términos; en R, 10 en los errores de los dos cuasiniveles |
| Escalas τ | ninguna |
| Chequeo | época 20 del smoke frente a época 1, cociente máximo 0,8 en los dos cuasiniveles, estabilidad 1000 veces |

| Brazo | Media de $\phi_n$ en la época 1 | Media de $\phi_n$ en la época 20 | Cociente de $\phi_n$ | Media de $\phi_p$ en la época 1 | Media de $\phi_p$ en la época 20 | Cociente de $\phi_p$ | Estable | Decisión |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| N | | | | | | | | |
| W | | | | | | | | |
| R | | | | | | | | |

| Brazo en la época 200 | MSE de $\phi_n$ | MSE de $\phi_p$ | MAE de PCE de curva completa | Poisson | Continuidad | Transporte n | Transporte p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N | | | | | | | |
| W | | | | | | | |
| R | | | | | | | |

**Amenazas y exclusiones.**

- **Una sola semilla.** El resultado es un cribado, no una conclusión.
- **El smoke y la corrida de 200 épocas son entrenamientos distintos.** Con la misma semilla, sus primeras 20 épocas coinciden salvo el no determinismo de la GPU.
- **El chequeo mira medias de entrenamiento.** Su conexión con la validación se mide en la lectura secundaria.
- **El peso 10 de R cambia la magnitud total de la pérdida.** Adam es invariante solo a un escalado global, así que R difiere de N también en el equilibrio con la física.
- **Las épocas 200 no se comparan con las 500 de E15.** Ningún número de E15 entra en el criterio.
- **Lo que queda fuera:**
  - las variantes S y K de r21;
  - las escalas τ;
  - la combinación de W con el peso 10;
  - las semillas adicionales;
  - el refinamiento de la malla.

**Resultado registrado de E18 (2026-12-07): W pasa el chequeo y queda por debajo de N; criterio cumplido.** Implementación en el commit `6624262`, ligada a v41 y r23. La cadena corrió sin atención en la A5000 desde las 23:58 del 2026-12-06, con los smokes de N y W en paralelo y el de R al liberarse un lugar. Solo W pasó el smoke, así que solo W tuvo corrida de 200 épocas. La evaluación de su `last` sobre los 374 terminó con 374 dispositivos y parámetros finitos.

- **Smoke, medias de entrenamiento de las épocas 1 y 20.**
  - **N:** $\phi_n$ de 11,995 a 11,943, cociente 0,996; $\phi_p$ de 21,567 a 21,467, cociente 0,995. Estable, con un máximo de 2,03 veces la época 1 en `Jn` en la época 3. No pasa.
  - **W:** $\phi_n$ de 7,569 a 0,058, cociente 0,0077; $\phi_p$ de 12,368 a 0,103, cociente 0,0084. Estable, con un máximo de 1,02 veces la época 1 en Poisson en la época 2. Pasa.
  - **R:** $\phi_n$ de 11,980 a 11,945, cociente 0,997; $\phi_p$ de 21,567 a 21,462, cociente 0,995. Estable, con un máximo de 2,64 veces la época 1 en `Jn` en la época 4. No pasa.
  - **Criterio:** W pasa y sus dos medias de la época 20 quedan por debajo de las de N. **Lectura de R:** R no pasa y W sí, así que hace falta la forma nueva del transporte; el peso 10 en los datos de los cuasiniveles no los mueve mientras el transporte de la Ec. 50 esté en la pérdida.
- **Corrida de 200 épocas de W, medias de entrenamiento por época.** Fue estable en las 200 épocas, con un cociente máximo de 1,02 frente a la época 1 y cero épocas sobre el límite. Sus primeras 20 épocas coinciden con las del smoke.
  - **$\phi_n$:** 7,57 en la época 1; 0,058 en la 20; 0,0045 en la 100; 0,0014 en la 200. Baja unas 5500 veces.
  - **$\phi_p$:** 12,37; 0,103; 0,0037; 0,0013. Baja unas 9600 veces.
  - **Poisson:** 0,99; 0,083; 0,0058; 0,0025. **Continuidad de electrones:** 0,54; 0,012; 0,0016; 0,0007.
  - **Transporte con el peso de la Ec. 52:** 1,0e-3 y 2,1e-3 en n y p en la época 1, menor que 1e-5 en la época 200.
  - **Transporte de la Ec. 50 sin peso, registrado sin gradiente:** en n, 3,9e10; 1,3e9; 2,9e8; 2,0e8. En p, 7,7e10; 8,0e8; 1,5e8; 6,2e7. Baja unas 200 y 1200 veces, pero queda en el orden de 1e8.
- **Lectura secundaria sobre los 374, `last` de la época 200 de W.**
  - **PCE de curva completa:** MAE 0,033 pp, error relativo medio 0,155 %, 367 de 374 dispositivos dentro del 1 %.
  - **Figuras de mérito:** MAE de Voc 1,07 mV, indefinido en 7 dispositivos; MAE de Jsc 1,12 mA/cm²; MAE de Vmp 0,98 mV. El MAE de FF es 10,3 pp, arrastrado por los mismos 7 dispositivos sin FF definido y por valores extremos: su mediana es 1,13 pp y su máximo 677 pp.
  - **MSE de validación de los cuasiniveles:** 1,64 kT² en $\phi_n$ y 1,46 kT² en $\phi_p$, sobre la curva completa; el entrenamiento ve solo la ventana MPP, así que no se compara con las medias de entrenamiento.
  - **Residuos de la Ec. 50 sin τ, mediana de los p95 por dispositivo:** Poisson 0,055, continuidad 0,031, transporte n 366 y transporte p 105.
  - **Wilcoxon pareado:** no corresponde, porque solo un brazo llegó a la época 200.
- **Contexto descriptivo, fuera del criterio.** E15 semilla 2, `last` de la época 500 y otra pérdida: `control` con MAE de PCE 0,018 pp y MSE de cuasiniveles 1,00 y 0,49; `all` con 0,806 pp, 7514 y 14631.

Lectura, sujeta a las amenazas ya declaradas.

- **El peso acotado mueve los cuasiniveles.** Con la Ec. 52 el error de $\phi_n$ y $\phi_p$ baja más de cien veces en 20 épocas, mientras N y R quedan planos con la misma semilla, red y optimizador. Esto es compatible con la lectura de condicionamiento de r23.
- **El costo declarado en r23 aparece.** W cumple el transporte dividido por $w$, pero el transporte de la Ec. 50 sin peso queda en el orden de 1e8 en entrenamiento y la mediana de sus p95 por dispositivo es de cientos. En la zona donde el portador es mayoritario la física casi no ata la corriente, y la PCE queda sostenida por los datos. El residuo de transporte de W no es comparable en magnitud con la referencia de dPV ni con E15 `all` medidos en E17.
- **Una sola semilla.** El resultado es un cribado.

Según lo declarado, el paso siguiente es proponer en una nueva deliberación las semillas 3 y siguientes con este diseño. El costo del transporte de la Ec. 50 pasa además a la deliberación de la propuesta. Los resultados están en <almacenamiento-workstation>/TDG/E18_transporte_w/: smoke/<brazo>/seed_2/GATE.json, W/seed_2/history.json, eval/W_seed2.json y eval/e18_verdict.json.

## Experiment [exp:E19] — Distribución de c y piso de precisión float32 del transporte de la Ec. 50 sobre la referencia dPV

E19 mide si el transporte de la Ec. 50 de [r23](../proposals/research-concept-entrenamiento-por-etapas-de-una-pinn-no-lineal-para-el-model-r23.md), escrito en unidades de corriente, puede cumplirse a una tolerancia declarada con la precisión con que entrena la red. Solo mide: no entrena ninguna red y no evalúa ningún checkpoint.

**Origen.** En E18 (v42), W bajó los cuasiniveles con el transporte de la Ec. 52, pero el transporte de la Ec. 50 sin peso quedó del orden de 1e8 en entrenamiento, con una mediana de los p95 por dispositivo de 366 en electrones y 105 en huecos sobre los 374. El smoke de N lo dejó entre 2 y 3 en validación, con los cuasiniveles estancados. Donde el portador es mayoritario, el coeficiente $c_n = \hat\mu_n\,\hat n/J_{\mathrm{gen}}$ (o $c_p$) multiplica la pendiente del cuasinivel, así que cumplir la Ec. 50 a una tolerancia $\tau_K$ exige un error de pendiente menor que $\tau_K/c_n$. Si ese error está por debajo de lo que float32 puede representar, ninguna red entrenada en float32 cumple la Ec. 50 en esa zona, se entrene como se entrene. E19 mide las dos cosas que esa inferencia supone y que nadie midió: la distribución de $c$ y el piso de precisión.

**Hipótesis.** No se declara un sentido. Las dos lecturas del criterio son igualmente admisibles.

**Variables.** La variable independiente es la precisión del cálculo del residuo: float64 frente a float32. Las dependientes son $c_n$ y $c_p$ en cada cara admitida y el piso $|\tilde r_{K,32} - \tilde r_{K,64}|$ por cara, para electrones y huecos. Quedan fijos los dispositivos, los estados, los puntos admitidos, las densidades de cara y las dos reconstrucciones de E17.

**Datos.** Los 374 dispositivos de validación, 195 de base_fixed y 179 del panel, como un solo conjunto. Se usan los estados de la ventana MPP y los puntos de transporte admitidos de E17 T1, con la máscara de convergencia. Nunca se usa el split de test.

**Protocolo.**

- **T1, distribución de $c$.** Para cada cara admitida se calculan $c_n = \hat\mu_n\,\hat n/J_{\mathrm{gen}}$ y $c_p = \hat\mu_p\,\hat p/J_{\mathrm{gen}}$ con las densidades de cara que usa la Ec. 50 sobre la referencia de $\partial\mathrm{PV}$, en float64.
- **T2, piso de precisión.** Se calcula la Ec. 50 sobre la referencia reconstruida con las dos reconstrucciones de E17: A, pendiente entre los dos nodos vecinos; B, interpolante cúbico local que respeta la unión. Se calcula una vez en float64 y otra con los campos guardados ($\phi$, $\phi_n$, $\phi_p$, $J_n$, $J_p$) convertidos a float32 antes de todo cálculo, que se hace después en float32. El piso por cara es $|\tilde r_{K,32} - \tilde r_{K,64}|$.
- **Código.** Reutiliza `e17_reference` y `dpv_discrete`, sin física nueva. Corre en la CPU de la workstation, sin GPU, desde una copia de un commit publicado, a través de `gpu_launch.sh`.

**Esquema de validación.** Cálculo determinista, sin semillas de entrenamiento y con una sola repetición. Los cuantiles agregados llevan un intervalo bootstrap percentil del 95 % por remuestreo de dispositivos, con 1000 remuestreos y semilla 0.

**Tolerancia.** $\tau_K = 10^{-2}$, el valor de $\tau_K$ de la Ec. 48, usado aquí como umbral de cumplimiento y no como peso: un residuo de transporte del 1 % de $J_{\mathrm{gen}}$.

**Success criterion:** se decide por portador con la reconstrucción B y se repite con A. Lectura (a), la Ec. 50 no puede cumplirse a $\tau_K$ en float32 en la zona mayoritaria, si el piso supera $\tau_K$ en más del 5 % de las caras admitidas. Lectura (b), puede cumplirse en principio y el estancamiento es de optimización, si el piso queda en o por debajo de $\tau_K$ en al menos el 95 % de las caras. Si A y B dan lecturas distintas en un portador, ese portador queda indeterminado.

**Después del criterio.** Con la lectura (a), la medida del transporte y su forma pasan a la deliberación de la propuesta con este resultado como premisa. Con la lectura (b), el estancamiento de N se trata como problema de optimización en esa deliberación. E19 no propone ninguna forma nueva del transporte.

**Prioridad y costo.** Núcleo. Minutos de CPU; sin GPU.

| Parameter | Valor |
| --- | --- |
| Tolerancia $\tau_K$ | 1e-2 |
| Umbral de fracción de caras | 5 % |
| Remuestreos bootstrap | 1000 |
| Semilla del bootstrap | 0 |
| Precisiones | float64 y float32 |
| Reconstrucciones | A y B de E17 |

| Portador y material | Mediana de c | p90 de c | p99 de c | Máximo de c | Caras con c mayor que 1e3 | Caras con c mayor que 1e5 | Caras con c mayor que 1e7 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Electrones, todos | | | | | | | |
| Huecos, todos | | | | | | | |

| Portador y reconstrucción | Mediana del piso | p95 del piso | Fracción de caras con piso mayor que tau | Residuo float64, p95 | Lectura |
| --- | --- | --- | --- | --- | --- |
| Electrones, A | | | | | |
| Electrones, B | | | | | |
| Huecos, A | | | | | |
| Huecos, B | | | | | |

**Amenazas y exclusiones.**

- **El piso es el de la referencia, no el de una red.** La red deriva por autograd y no por diferencias o cúbicas, así que su piso real puede ser distinto. Una lectura (b) no garantiza que una red concreta pueda cumplir la Ec. 50.
- **float32 solo en los campos.** Las propiedades del material y las escalas se usan en la misma precisión que los campos de cada pasada; las de la referencia vienen en float64.
- **La tolerancia del 1 % es una elección.** Se declara antes de correr; cambiarla después no cambia el piso medido.
- **Lo que queda fuera:**
  - Poisson y continuidad, que no se miden aquí;
  - cualquier forma nueva del transporte;
  - la evaluación de checkpoints de E15 o E18.

**Resultado registrado de E19 (2026-12-07): electrones en la lectura (b), huecos en la lectura (a).** Implementación en el commit `9235a4f`, ligada a v43. Corrió el 2026-12-07 en la CPU de la workstation, sin GPU, en 68 segundos. Cubrió los 374 dispositivos de validación y 1.662.804 caras admitidas por portador, sin caras faltantes. En cada dispositivo, la pasada en float64 coincidió exactamente con el transporte de referencia de E17, en las dos reconstrucciones.

- **T1, distribución de $c$, todas las caras.**
  - **Electrones:** mediana 5,9e5; p90 2,3e8; p99 1,6e9; máximo 6,4e9. El 68 % de las caras tiene $c_n$ mayor que 1e3, el 55 % mayor que 1e5 y el 35 % mayor que 1e7.
  - **Huecos:** mediana 3,6e4; p90 7,7e7; p99 4,4e8; máximo 1,3e9. Los porcentajes son 81 %, 47 % y 25 %.
  - **Por material, mediana de $c_n$:** de 9,1e4 en E1gen a 1,0e7 en InP. **Mediana de $c_p$:** de 2,1e4 en InP a 5,9e4 en CdTe.
- **T2, piso de float32 $|\tilde r_{K,32} - \tilde r_{K,64}|$.**
  - **Electrones, A y B:** mediana 1,8e-6 y 1,6e-6; p95 9,6e-6 en ambas; máximo 1,1e-4 y 1,2e-4. Ninguna cara supera $\tau_K$; el intervalo bootstrap de la fracción es [0, 0].
  - **Huecos, A:** mediana 1,8e-3; p95 0,96; máximo 285. El 44,6 % de las caras supera $\tau_K$, con intervalo bootstrap [42,8 %, 46,4 %].
  - **Huecos, B:** mediana 2,0e-3; p95 1,10; máximo 309. El 45,0 % de las caras supera $\tau_K$, con intervalo [43,1 %, 46,7 %].
  - **Residuo en float64, p95 de su valor absoluto:** 1,3e-4 y 7,1e-5 en electrones (A y B); 4,6e-4 y 3,5e-4 en huecos.
- **Lecturas.** Electrones: A (b), B (b), lectura (b). Huecos: A (a), B (a), lectura (a).

Lectura, sujeta a las amenazas ya declaradas.

- **Electrones.** La Ec. 50 en unidades de corriente puede cumplirse a $\tau_K$ con la precisión de float32, aun con $c_n$ de hasta 6e9. El estancamiento de N en el cuasinivel de electrones no se explica por la precisión y queda como problema de optimización.
- **Huecos.** El solo redondeo a float32 de los campos exactos de $\partial\mathrm{PV}$ deja el residuo de transporte por encima del 1 % de $J_{\mathrm{gen}}$ en cerca de la mitad de las caras admitidas. Ninguna red que calcule así la Ec. 50 de huecos en float32 puede cumplirla a $\tau_K$ en esas caras.
- **La asimetría no la explica $c$.** $c_p$ no es mayor que $c_n$. Una hipótesis no verificada es la cancelación en float32 dentro del exponente de la densidad de huecos, $-\chi - E_g - \phi - \phi_p$, cuyos términos son grandes y casi se anulan. E19 no mide de dónde viene el piso, si de la densidad o de la pendiente.

Según lo declarado, el resultado pasa a la deliberación de la propuesta como premisa, para la medida y la forma del transporte de huecos. Los resultados están en <almacenamiento-workstation>/TDG/E19_piso_transporte/9235a4f263ed/produccion/: summary.json, summary.md y faces.npz.

## Experiment [exp:E20] — Origen del piso float32 del transporte de huecos: redondeo de la pendiente y cambio de calibre del cuasinivel

E20 mide de dónde sale el piso float32 que E19 encontró en el transporte de huecos de la Ec. 50 de [r23](../proposals/research-concept-entrenamiento-por-etapas-de-una-pinn-no-lineal-para-el-model-r23.md). Solo mide: no entrena ninguna red, no evalúa ningún checkpoint y no propone ninguna forma nueva del transporte.

**Origen.** E19 (v44) dejó los electrones en la lectura (b) y los huecos en la lectura (a): cerca del 45 % de las caras admitidas de huecos tienen un piso mayor que $\tau_K$. La asimetría quedó sin explicar. Un modelo de error de primer orden da una explicación que nadie midió. Se redondea al más cercano en float32, con unidad $u = 2^{-24}$, y cada valor guardado $x$ pasa a $x(1+\eta)$ con $|\eta| \le u$. Con la reconstrucción A, el residuo de huecos depende de la corriente, de la densidad de cara y de la pendiente $s_p = (\phi_{p,i+1} - \phi_{p,i})/\Delta x$. A primer orden en $u$, el error de la pendiente está acotado por $u\,(|\phi_{p,i}| + |\phi_{p,i+1}|)/\Delta x$ y depende del valor absoluto del cuasinivel, no de su variación. Al multiplicarse por $c_p$, da la cota de pendiente $\hat F_s = c_p\,u\,(|\phi_{p,i}| + |\phi_{p,i+1}|)/\Delta x$. La corriente y la densidad aportan como mucho $\hat F_d = |j_p/J_{\mathrm{gen}}|\,u\,(1 + M)$, con $M$ la suma de los valores absolutos de los términos del exponente de la densidad. Los cuasiniveles están definidos a menos de una constante, y $\partial\mathrm{PV}$ suma la tensión en $x = L$. Si $|\phi_p|$ es grande en la zona donde los huecos son mayoritarios, que es donde $c_p$ es grande, $\hat F_s$ explicaría el piso y la asimetría con los electrones. En ese caso el piso sería un artefacto del calibre de los valores guardados y no un límite de la Ec. 50. Esto es una derivación sin verificar; E20 la pone a prueba.

**Hipótesis.** Se declara un sentido derivado del modelo anterior: el piso de huecos lo explica $\hat F_s$, y desaparece al referir el cuasinivel a su contacto. Las lecturas contrarias de los dos criterios son igualmente admisibles.

**Variables.** Las variables independientes son la precisión del cálculo (float64 frente a float32) y el calibre de los cuasiniveles guardados: el de $\partial\mathrm{PV}$, o el referido al contacto. Las dependientes son el piso $|\tilde r_{K,32} - \tilde r_{K,64}|$ por cara, las cotas $\hat F_s$ y $\hat F_d$, el cociente $\rho = |\tilde r_{K,32} - \tilde r_{K,64}|/\hat F_s$ y $|\phi_n|$, $|\phi_p|$ en cada cara. Quedan fijos los dispositivos, los estados, las caras admitidas, las densidades de cara, $c_n$, $c_p$ y las dos reconstrucciones de E17, todo igual que en E19.

**Datos.** Los 374 dispositivos de validación, 195 de base_fixed y 179 del panel, como un solo conjunto. Se usan los estados de la ventana MPP y las caras admitidas de E19, con la máscara de convergencia. Nunca se usa el split de test.

**Protocolo.**

- **T1, modelo de redondeo.** En cada cara admitida se calculan $\hat F_s$ y $\hat F_d$ para cada portador en float64, junto con el piso de E19 recalculado con el mismo código. Con la reconstrucción B, $\hat F_s$ usa la suma de los valores absolutos de los pesos del interpolante por los valores absolutos de los cuasiniveles de sus nodos, en lugar de los dos nodos vecinos. Se reportan $\rho$, $\hat F_d$ y los cuantiles de $|\phi_n|$ y $|\phi_p|$, en todas las caras y en las caras con piso mayor que $\tau_K$.
- **T2, cambio de calibre.** Se repite la pasada float32 de E19 con cada cuasinivel referido a su contacto antes de convertirlo a float32: $\phi_n - \phi_n(0)$ para electrones, cuyo contacto selectivo está en $x = 0$, y $\phi_p - \phi_p(L)$ para huecos, cuyo contacto selectivo está en $x = L$. La referencia es el valor del cuasinivel en el nodo de contacto, en el mismo estado y en float64. Las pendientes son idénticas en aritmética exacta. Las densidades se evalúan con el cuasinivel sin referir, restituido con la constante en float32 dentro del exponente, de modo que solo cambia el valor guardado de la pendiente. El piso se mide contra la misma pasada float64 de E19.
- **Código.** Reutiliza el módulo de E19, `e17_reference` y `dpv_discrete`, sin física nueva. Corre en la CPU de la workstation, sin GPU, desde una copia de un commit publicado, a través de `gpu_launch.sh`.

**Esquema de validación.** Cálculo determinista, sin semillas de entrenamiento y con una sola repetición. Las fracciones y los cuantiles agregados llevan un intervalo bootstrap percentil del 95 % por remuestreo de dispositivos, con 1000 remuestreos y semilla 0, como en E19.

**Tolerancia.** $\tau_K = 10^{-2}$, la misma de E19.

**Success criterion:** se decide para huecos con la reconstrucción B y se repite con A; si A y B dan lecturas distintas en un criterio, ese criterio queda indeterminado. Criterio 1, el modelo de redondeo de la pendiente explica el piso, si en las caras de huecos con piso mayor que $\tau_K$ la mediana de $\rho$ es al menos 0,05, a lo sumo el 5 % de esas caras tiene $\rho$ mayor que 2 y al menos el 95 % tiene $\hat F_d$ menor o igual que $\tau_K$; si no se cumple alguna de las tres condiciones, el modelo no lo explica. Criterio 2, el piso de huecos es un artefacto del calibre, si con el cuasinivel referido al contacto la fracción de caras de huecos con piso mayor que $\tau_K$ es menor o igual que 5 %; si es mayor, no lo es. Control: con los electrones referidos a su contacto, la fracción de caras de electrones con piso mayor que $\tau_K$ debe seguir siendo menor o igual que 5 %; si no, el procedimiento de T2 queda invalidado y ningún criterio se lee.

**Después del criterio.** Si el criterio 2 da artefacto de calibre, la deliberación de la propuesta recibe como premisa que la Ec. 50 de huecos se mide con el cuasinivel referido a su contacto y que su forma no cambia; si además el criterio 1 se cumple, la premisa lleva su explicación. Si el criterio 2 da que no es artefacto, la deliberación recibe que el piso de huecos no se va con el calibre y que su origen sigue abierto, con lo que T1 haya mostrado. E20 no decide ninguna forma del transporte.

**Prioridad y costo.** Núcleo. Minutos de CPU; sin GPU.

| Parameter | Valor |
| --- | --- |
| Tolerancia $\tau_K$ | 1e-2 |
| Unidad de redondeo $u$ | 2^-24 |
| Umbral de fracción de caras | 5 % |
| Mediana mínima de rho | 0.05 |
| Umbral de rho por encima de la cota | 2 |
| Remuestreos bootstrap | 1000 |
| Semilla del bootstrap | 0 |
| Reconstrucciones | A y B de E17 |
| Referencia de calibre | nodo de contacto selectivo de cada portador |

| Portador, reconstrucción y caras | Mediana de rho | p95 de rho | Fracción con rho mayor que dos | Fracción con F_d hasta tau | Mediana de abs(phi) | p95 de abs(phi) | Criterio 1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Huecos, A, piso mayor que tau | | | | | | | |
| Huecos, B, piso mayor que tau | | | | | | | |
| Huecos, A, todas | | | | | | | |
| Huecos, B, todas | | | | | | | |
| Electrones, A, todas | | | | | | | |
| Electrones, B, todas | | | | | | | |

| Portador, reconstrucción y calibre | Mediana del piso | p95 del piso | Fracción de caras con piso mayor que tau | Intervalo bootstrap de la fracción | Criterio 2 o control |
| --- | --- | --- | --- | --- | --- |
| Huecos, A, dPV | | | | | |
| Huecos, B, dPV | | | | | |
| Huecos, A, contacto | | | | | |
| Huecos, B, contacto | | | | | |
| Electrones, A, contacto | | | | | |
| Electrones, B, contacto | | | | | |

**Amenazas y exclusiones.**

- **El piso sigue siendo el de la referencia, no el de una red.** La red deriva su decodificador por autograd, y el término constante del cuasinivel tiene derivada nula; E20 no mide el piso de ese cálculo.
- **El modelo es de primer orden.** Ignora productos de errores de redondeo y los errores de las operaciones intermedias que no sean la resta de la pendiente; el umbral de $\rho$ mayor que 2 deja margen para ellos.
- **La referencia de calibre es un nodo.** Si el nodo de contacto de un estado está fuera de la máscara de convergencia, ese estado se excluye de T2 y se reporta cuántos son.
- **Lo que queda fuera:**
  - Poisson y continuidad;
  - cualquier forma nueva del transporte o de su peso;
  - la evaluación de checkpoints de E15 o E18;
  - el piso del cálculo por autograd de una red.

**Resultado registrado de E20 (2026-12-10): el modelo de redondeo de la pendiente explica el piso de huecos, y el piso es un artefacto del calibre.** Implementación en el commit `d6eb701`, ligada a v45, con una corrección posterior que solo toca un test (`54cd15d`). La suite de la workstation pasó 162 tests. Corrió el 2026-12-10 en la CPU de la workstation, sin GPU, en 133 segundos, desde la copia del commit `54cd15d`. El lanzador detectó un trabajo de GPU de otro usuario; E20 no usa la GPU y se lanzó con `--force` con autorización del operador. Cubrió los 374 dispositivos de validación y 1.662.804 caras admitidas por portador, las mismas de E19. Ningún estado quedó fuera de T2 por nodo de contacto sin converger.

- **T1, huecos, caras con piso mayor que $\tau_K$** (742.367 con A y 747.776 con B).
  - **A:** mediana de $\rho$ 0,134; p95 0,605; máximo 0,971. Ninguna cara con $\rho$ mayor que 2. $\hat F_d \le \tau_K$ en el 100 % de las caras.
  - **B:** mediana de $\rho$ 0,064; p95 0,289; máximo 0,465. Ninguna cara con $\rho$ mayor que 2. $\hat F_d \le \tau_K$ en el 100 %.
  - **Cuasinivel en esas caras:** $|\phi_p|$ con mediana 30,9, p95 42,6 y máximo 52,2.
- **T1, todas las caras.**
  - **Huecos:** mediana de $\rho$ 0,186 con A y 0,089 con B; $\rho$ mayor que 2 en el 0,19 % y el 0,01 % de las caras. $|\phi_p|$ con mediana 34,5.
  - **Electrones:** mediana de $\rho$ 0,385 con A y 0,157 con B; $\rho$ mayor que 2 en el 13,1 % y el 5,4 % de las caras. $|\phi_n|$ con mediana 5,3e-4 y p95 8,9. Ninguna cara de electrones tiene piso mayor que $\tau_K$, así que el criterio 1 no se evalúa en ellos.
- **T2, piso float32 y fracción de caras con piso mayor que $\tau_K$.**
  - **Huecos, calibre de $\partial\mathrm{PV}$:** A, mediana 1,8e-3, p95 0,96, máximo 285, fracción 44,6 % con intervalo bootstrap [42,8 %, 46,4 %]. B, mediana 2,0e-3, p95 1,10, máximo 309, fracción 45,0 % con intervalo [43,1 %, 46,7 %]. Coinciden con E19.
  - **Huecos, referidos al contacto:** A, mediana 8,6e-6, p95 4,1e-5, máximo 4,5e-4, fracción 0 % con intervalo [0, 0]. B, mediana 6,6e-6, p95 4,4e-5, máximo 4,9e-4, fracción 0 % con intervalo [0, 0].
  - **Electrones, referidos al contacto (control):** A, mediana 1,7e-6, p95 9,5e-6, máximo 1,1e-4. B, mediana 1,6e-6, p95 9,5e-6, máximo 1,3e-4. Fracción 0 % en las dos, igual que con el calibre de $\partial\mathrm{PV}$.
- **Lecturas.** Criterio 1: A lo explica, B lo explica; huecos, lo explica. Criterio 2: A y B, artefacto de calibre; huecos, artefacto de calibre. Control: válido en A y en B.

Lectura, sujeta a las amenazas ya declaradas.

- **El origen del piso de huecos es el redondeo del valor guardado del cuasinivel, no la Ec. 50.** Donde el piso supera $\tau_K$, $|\phi_p|$ ronda 31, porque $\partial\mathrm{PV}$ suma la tensión en $x = L$; float32 guarda ese valor con un error absoluto que, dividido por $\Delta x$ y multiplicado por $c_p$, da el piso. Al referir $\phi_p$ a su contacto, el p95 del piso baja de cerca de 1 a 4e-5 y ninguna cara supera $\tau_K$.
- **La cancelación en el exponente de la densidad queda descartada.** $\hat F_d$ está por debajo de $\tau_K$ en todas las caras.
- **B quedó cerca del umbral de $\rho$.** Su mediana, 0,064, supera por poco el 0,05 declarado; A y B dan la misma lectura.
- **Electrones con $\rho$ mayor que 2.** En el 13 % de sus caras con A, el piso de electrones supera la cota de pendiente. Son caras con piso del orden de 1e-6, donde pesan otros redondeos que el modelo de primer orden no incluye, como el de la grilla: su término es del orden de $|j/J_{\mathrm{gen}}|\,u\,x/\Delta x$, a lo sumo unos 3e-5, muy por debajo de $\tau_K$. No interviene en ningún criterio.
- **El piso referido de huecos es unas cuatro veces el de electrones** (p95 4e-5 frente a 1e-5). Sigue tres órdenes por debajo de $\tau_K$.

Según lo declarado, la deliberación de la propuesta recibe como premisa que la Ec. 50 de huecos conserva su forma y se mide con el cuasinivel referido a su contacto, $\phi_p - \phi_p(L)$, con la explicación del criterio 1. E20 no mide el piso del cálculo por autograd de una red, que sigue declarado como amenaza. Los resultados están en <almacenamiento-workstation>/TDG/E20_origen_piso/54cd15d2220d/produccion/: summary.json, summary.md y faces.npz.

## Comparación

| Baseline | Repositorio | Venue | Year | Por qué es relevante |
|---|---|---|---|---|
| SOAP, Vyas et al. | [nikhilvyas/SOAP](https://github.com/nikhilvyas/SOAP) [verified: 2026-11-10] | ICLR | 2025 | Es el brazo de segundo orden de la comparación central; en las actas de [ICLR 2025](https://iclr.cc/virtual/2025/poster/30183) [verified: 2026-11-10] el título termina en "for Language Modeling" y el preprint es [arXiv 2409.11321](https://arxiv.org/abs/2409.11321) [verified: 2026-11-10]. |
| Rathore et al., Challenges in Training PINNs | [pratikrathore8/opt_for_pinns](https://github.com/pratikrathore8/opt_for_pinns) [verified: 2026-11-10] | ICML | 2024 | Práctica de L-BFGS para PINN; el texto del artículo en [arXiv](https://arxiv.org/html/2402.01868) [verified: 2026-11-10] dice que cada combinación se ejecuta con 5 semillas y reporta el error L2 relativo. |
| Wang, Teng y Perdikaris, patologías de gradiente | [GradientPathologiesPINNs](https://github.com/PredictiveIntelligenceLab/GradientPathologiesPINNs) [verified: 2026-11-10] | SIAM Journal on Scientific Computing | 2021 | Fuente de la actualización de λ por estadísticas de gradiente (Ecs. 12 y 13); el README del repositorio da volumen 43, número 5, páginas A3055 a A3081. |
| Wang et al., Gradient Alignment in PINNs | [jaxpi, rama pirate](https://github.com/PredictiveIntelligenceLab/jaxpi/tree/pirate) [verified: 2026-11-10] | NeurIPS | 2025 | SOAP aplicado a PINN; los autores declaran ese código en el texto de [arXiv 2502.00604](https://arxiv.org/html/2502.00604v2) [verified: 2026-11-10], aunque el README de la rama describe PirateNets; página del póster en [NeurIPS](https://neurips.cc/virtual/2025/poster/116510) [verified: 2026-11-10]. |
| PINNacle | [i207M/PINNacle](https://github.com/i207M/PINNacle) [verified: 2026-11-10] | NeurIPS | 2024 | Banco de pruebas de área que reporta L2 relativo; publicado en la pista Datasets and Benchmarks según las [actas](https://proceedings.neurips.cc/paper_files/paper/2024/hash/8c63299fb2820ef41cb05e2ff11836f5-Abstract.html) [verified: 2026-11-10]. |
| Pankaczy et al., banco de pruebas PNP rígido | [physicsnemo-sym-pnp](https://github.com/Feugmo-Group/physicsnemo-sym-pnp) [verified: 2026-11-10] | Journal of The Electrochemical Society, enviado según el README | 2026 | Banco de pruebas PNP y deriva-difusión más cercano, con ponderación adaptativa de pérdidas; el README lo titula "A Systematic Benchmark of Physics-Informed Neural Network Strategies for Stiff Ion Transport in Lithium Symmetric Cells", distinto del título de la versión ingerida en la guía. |
| zhang2025, optimización bayesiana de pesos | [zr777777777777/BO-SA-PINNs](https://github.com/zr777777777777/BO-SA-PINNs) [verified: 2026-11-10] | Preprint de arXiv | 2025 | Brazo alternativo de E4 y fuente de la activación; el repositorio es el que imprime el texto de [arXiv 2504.09804](https://arxiv.org/html/2504.09804) [verified: 2026-11-10], que no lista venue. |

## Evidencia consultada

- Búsquedas de 2026-11-01 y de 2026-11-10. En 2026-11-10 se volvió a alcanzar cada repositorio y cada artículo de la tabla de comparación.
- Rathore et al. ejecutan cada combinación de ecuación en derivadas parciales, optimizador y arquitectura con 5 semillas aleatorias (texto del artículo, leído en 2026-11-10).
- PINNacle reporta el error L2 relativo contra soluciones numéricas; su número de semillas por caso no se leyó, porque ni el README ni la página de arXiv lo dicen y el PDF excede el tamaño permitido [pending-verification].
- Gradient Alignment reporta en una de sus comparaciones el mejor resultado sobre diez semillas; ese criterio no se adopta aquí.
- No existe un test de significancia único en el área; se vieron Wilcoxon pareado, t pareado y bootstrap pareado.
- No se halló ningún artículo publicado que entrene una PINN sobre dPV con el criterio de PCE; el trabajo más cercano encontrado es DDNet (riganti2025), que mide error relativo contra TCAD y no PCE [pending-verification].
- ragan2026 es el preprint arXiv 2610.33133, "PINND: Physics Informed Neural Networks for Solving the Drift-Diffusion Equations"; en 2026-11-10 no lista venue ni repositorio y usa SOAP en la Sección 2.4.2 de su texto.

- Búsqueda de 2026-11-12 para E6 sobre inicialización, el paso de Adam a L-BFGS y la búsqueda de pesos: Rathore et al. combinan Adam y L-BFGS con línea de búsqueda strong Wolfe ([arXiv 2402.01868](https://arxiv.org/abs/2402.01868) [verified: 2026-11-10]); Urbán, Stefanou y Pons calientan con Adam antes de un cuasi-Newton ([arXiv 2405.04230](https://arxiv.org/abs/2405.04230) [pending-verification]); Kiyani et al. usan Adam y luego BFGS en float64 ([arXiv 2501.16371](https://arxiv.org/abs/2501.16371) [pending-verification]); la guía de Wang, Sankaran, Wang y Perdikaris recomienda la inicialización de Glorot y el balance de pesos por gradiente ([arXiv 2308.08468](https://arxiv.org/abs/2308.08468) [pending-verification]); Optuna y su poda por mediana vienen de Akiba et al. ([arXiv 1907.10902](https://arxiv.org/abs/1907.10902) [pending-verification]).

## Amenazas a la validez

- Las premisas de r03 vienen de una sola semilla; este protocolo las somete a 5 semillas por brazo.
- Un test por dispositivo trata los dispositivos como unidades independientes aunque comparten la inicialización de la semilla; el pareo por semilla y la corrección de Holm limitan el riesgo.
- El conjunto de prueba es de la misma familia p-n que el de entrenamiento; no se evalúa generalización a otras familias de dPV.
- El error de la referencia ∂PV (piso de discretización) no se mide de nuevo aquí.
- La regla de decisión promedia el error de cada dispositivo sobre las semillas antes del test; una diferencia entre brazos que dependa de la semilla queda en la media y la desviación estándar reportadas, no en el valor p.
- El control de E1 conserva solo sus errores de PCE calculados con la media de la Ec. 6, porque sus redes no se guardaron; la comparación de E6 contra E1 mezcla dos lectores de corriente y se reporta con esa salvedad. La comparación contra la corrida final de r05 usa la Ec. 20 en ambos brazos.
- La Ec. 20 resta la recombinación integrada de la generación integrada; cerca de $V_{oc}$ las dos se acercan y el error relativo de la corriente crece, lo que pesa en la cola de errores de PCE. Su piso sobre los potenciales de ∂PV se reporta junto con los resultados.
- Las redes de E6 parten de las redes finales de r08, que a su vez partieron de las de r05: el resultado no es independiente de esas corridas, y la comparación contra r08 mide el efecto de seguir entrenando con el término de corriente, no el de entrenar con él desde cero. El humo pareado separa ese efecto del de dar más pasos con la pérdida de r08 solo en pocas etapas y pocos pasos.
- El término de corriente fija un escalar por dispositivo y etapa; la red podría acertar la corriente con los campos peor. El error de campo de la Ec. 18 en prueba se reporta junto con la PCE para detectarlo.
- La corrida final reparte las semillas entre cuatro cuentas; todas usan el mismo tipo de acelerador (T4) y el mismo commit, de modo que la cuenta no es una variable.
- El cociente entre el autovalor máximo y la traza media del hessiano es un indicador del condicionamiento, no su número de condición; la curvatura negativa de una pérdida no convexa puede sesgar la traza.
- E7 corre con tres semillas y no con cinco, por presupuesto. La media y la desviación estándar entre semillas tienen menos soporte que en E1 a E6, y la regla de decisión sigue usando el dispositivo como unidad.
- En E7 los materiales tienen tamaños distintos en la base B (Si 267 frente a E1 700). El criterio se lee por material para que el Si no quede oculto en la mediana global.
- El conjunto de comparación de E7 con A excluye los dispositivos con κ > 0.15. La comparación vale solo en el dominio de la base B y no en todo el conjunto de prueba de A.
- E7 depende de que la receta de r09 funcione desde cero. El control desde cero de r09 con una semilla está en curso cuando se escribe este protocolo, y su resultado se reporta junto con el de E7.
- En E8 el control es θ_pre de la misma semilla, de modo que H3 mide lo que agrega la fase con física sobre el mismo pre-entrenamiento y no frente a una red independiente.
- La construcción de la Ec. 28 de r13 supone contactos minoritarios bloqueantes; vale en toda la base dpvB2 y no se evalúa en dispositivos con esas velocidades distintas de cero.
- s_K se mide sobre la partición de entrenamiento y es global; un dispositivo con pendientes mucho mayores pesa más en la relación de corriente que uno típico.
- Que la transición de las corrientes ocurra en una capa delgada junto a los contactos es un supuesto de r13; E8 lo mide con la fracción de error por ventana antes de sacar conclusiones del ensanchamiento.
- E8 no tiene comparación externa en la misma base: los diagnósticos de E7 sobre dpvB2 duraron 500 pasos por etapa y se reportan como antecedente, no como brazo.

## Qué se dejó fuera

- El problema inverso, que r03 excluye.
- La ponderación BRDR de chen2024 ([ET-PINN](https://github.com/pnnl/ET-PINN) [verified: 2026-11-01]) y las variantes de Fourier, que los resultados propios descartan en la Sección 7 de r03.
- La fase de ajuste solo con datos seguida de su apagado, que colapsó en los resultados propios; E6 mantiene el término de datos en todas las fases del entrenamiento final.
- La arquitectura B en E6, que costó unas tres veces más por corrida sin menor error, por presupuesto.
- Completar las semillas 3 y 4 del brazo de residuo relativo de E1, porque no cambiarían la lectura de E1 y su costo competiría con E6.
- Las familias E2, E3 y E4 de dPV (CdS/CdTe, perovskita y capa LDS), para no cambiar el problema medido en las premisas.
- La segunda etapa del estudio de Optuna (Q) y las otras cuentas del proyecto, sin cuota; el estudio corre en una sola etapa en cuenta-kaggle-A.
- El λ* del estudio de r06 y su entrenamiento final, porque el criterio se midió con la media de la Ec. 6.
- Un cambio de arquitectura (red por campo, variantes de Fourier, MLP modificado, PirateNets), para poder atribuir el resultado al régimen de entrenamiento y al lector de corriente.
- Un término de Sobolev sobre las derivadas de los cuasi-potenciales en la pérdida, que la Ec. 20 vuelve innecesario para leer la corriente.
- Un estudio nuevo de Optuna con el lote concentrado en la unión: el estudio local de 5 ensayos no superó a λ* de r05, y la Ec. 21 traslada su centro sin gastar cuota.
- Las semillas 5 a 7: r08 no las entrenó y arrancarlas desde cero mezclaría dos regímenes de inicialización; se mantienen las 5 semillas pareadas con r08.
- Arreglar el error en la evaluación (quitar picos de corriente o ajustar una curva monótona antes de calcular la PCE): cambiaría la métrica después de ver los datos y no corrige el error sistemático de las capas gruesas.
- Estratificar los dispositivos del lote por L_n: la causa medida es κ, no la escasez de capas gruesas, que son un tercio de E1B.
- Reponderar el término de datos por la recombinación: es la versión puntual de la misma idea, pero no ve κ ni el corte del barrido.
- En E7, la perovskita y el GaAs, que el cribado de r11 descartó por su κ alto y por las fallas de Newton, y una codificación categórica del material.
- Las semillas 3 y 4 de E7, que solo se lanzan si las tres primeras cumplen el criterio y tras una nueva deliberación.
- En E8, cualquier método de pesos sobre la formulación de r12 (Optuna, actualización adaptativa por cociente de gradientes, PCGrad), medidos en E4, E7 y sus diagnósticos sin mover los residuos de continuidad.
- El residuo relativo por nodo de r12 y sus variantes (piso mayor, escala global, forma débil por subintervalos, cortes en la zona minoritaria) y la supervisión de derivadas o de corrientes como único remedio, descartados por las pruebas de sensibilidad de la premisa (xv) de r13.
- Los orígenes E1A, E1B y los dispositivos cancelados de la base B, y la comparación de la red M con la arquitectura A en E1.
- Un estudio de pesos para el sistema de r13: sus términos ya tienen la misma magnitud y los pesos quedan en uno.
- Entrenar con voltajes fuera de la ventana MPP, como puntos cercanos a 0 V o la pareja que encierra el Voc: decisión del operador del 2026-12-03, porque no aportan a la PCE, que es la variable final, y alargan cada época; en E14 la curva completa se usa solo en la evaluación.
- En E14, la regla del lr de E13, que cortó el lr de forma prematura, y un brazo `all` con la pérdida de E11, que contaba la continuidad dos veces; E14 usa el coseno de E11 y E12 y la Ec. 49 de r18.
- En E15, `all` con r20 en la semilla 1: su `control` colapsó y ya se vio; se propone solo si se cumple el criterio.
- En E15, reutilizar el `control` de la semilla 2 de E14 o cualquier otra red, archivo o código de experimentos anteriores: decisión del operador del 2026-12-05, para que los cuatro entrenamientos y sus evaluaciones salgan del mismo commit y no dependan de equivalencias con código retirado.
- En E15, cambiar el recorte de gradiente, el lr o la precisión para estabilizar el entrenamiento: la variable de E15 es la presencia de la física de r20, y el optimizador queda fijo.

- En E16, el estudio de pesos λ con Optuna sobre la PCE: decisión del operador del 2026-12-06. Con $\tau$ constante, un λ es la misma familia de pérdidas que $\tau$, así que no responde por qué no bajan los cuasiniveles. La elección entre N y S no deja constantes libres.
- En E16, la variante K de la Ec. 51 de r21, con pesos aprendidos: contradice los pesos fijos de la regla 14 de la guía dPV y solo entra si el operador cambia esa regla.

