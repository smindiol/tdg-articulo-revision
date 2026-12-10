# Instrucciones para agentes revisores

Este repositorio contiene un artículo científico en español y las fuentes que lo sostienen. Tu tarea es **revisarlo**: comprobar que cada afirmación, cifra y ecuación coincide con su fuente, y señalar los problemas de rigor, claridad o alcance. Por defecto trabajas en modo de solo lectura. No edites `articulo/main.tex` ni las fuentes salvo que la persona que te usa lo pida explícitamente.

## Qué hay en el repositorio

| Ruta | Contenido |
|---|---|
| `articulo/main.pdf` | El artículo compilado: 26 páginas, dos columnas, en español. |
| `articulo/main.tex` | El fuente LaTeX. Cada oración ocupa una línea. |
| `articulo/refs.bib` | La bibliografía. Cada entrada sale de metadatos resueltos en Crossref, arXiv u OpenAlex; el comentario anterior a la entrada indica el resolvedor. |
| `articulo/evaluacion/matriz.md` | La matriz de evaluación previa a la redacción: una ficha por experimento, con veredicto, fuerza de la evidencia y lo que puede o no afirmarse. |
| `articulo/tools/check_trace.py` | El verificador de trazabilidad numérica. |
| `articulo/tools/check_equations.py` | El verificador de ecuaciones contra la revisión de la propuesta de origen. |
| `experiments/…-v46.md` | El protocolo experimental, versión 46. Contiene el diseño, los criterios de éxito fijados antes de correr y los resultados de E1 a E20 y E9b. |
| `proposals/…-rNN.md` | Las revisiones de la propuesta matemática que el artículo cita: r01, r04, r05, r07 a r09 y r11 a r23. Las ecuaciones llevan `\tag{N}`. |
| `analysis/` | Los registros de resultados que v46 enlaza: el factorial VMP22, el diagnóstico de E11 y el informe de E11. |
| `handoff/e6-runbook.md` | La bitácora de resultados de E6, la única fuente local admitida fuera de v46. |
| `guidance/` | Los textos ingeridos (en Markdown) de los trabajos citados y la ficha del conjunto de datos ∂PV. |
| `MANIFEST.sha256` | Los hashes de todos los archivos anteriores. |

Solo están las fuentes que el artículo cita. El código de entrenamiento, los modelos y los datos crudos no forman parte del repositorio.

## Convenciones de trazabilidad en `main.tex`

- `% fuente: ruta:línea[-línea][; …]` en la línea siguiente a una oración o a una fila de tabla con datos propios. Cada número de esa oración debe aparecer en las líneas citadas, con coma decimal y punto de miles en el artículo.
- `% evidencia: guidance/…:línea` en la línea siguiente a una afirmación sobre un trabajo externo citado con `\citep` o `\citet`. La afirmación debe estar contenida en esa línea del texto ingerido.
- Cada ecuación lleva debajo `% fuente: proposals/…-rNN.md:<línea del \tag>`. El cuerpo se copió tal cual de esa revisión. Las cuatro ecuaciones que formalizan definiciones dadas en prosa citan una línea de `experiments/`.
- Los criterios de éxito van entre comillas latinas «…» y copian textualmente la línea `**Success criterion:**` de v46. Algunas difieren solo en que la fuente escribe la matemática en Unicode (λᵢ, ≥) y el artículo en LaTeX.
- Las líneas `%% paper-writing block <id> begin|end sha256=…` son marcas de la herramienta de redacción y delimitan cada sección.

## Terminología de veredictos

La define la Sección 6 del artículo y se aplica a cada experimento:

- **cumplido** y **no cumplido** se miden frente al criterio fijado antes de correr;
- **no evaluable**: el corpus autorizado no contiene el resultado que exige el criterio;
- **cribado**: una semilla, para decidir si procede una evaluación más amplia;
- **diagnóstico**: caracteriza un mecanismo, sin criterio de superioridad.

Las enmiendas adoptadas después de ver resultados (E10, E11 y el criterio retrospectivo de VMP22) están marcadas como tales.

El artículo presenta cada formulación como la que se ejecutó, con su resultado. No narra incidencias operativas ni de código. El paso de una formulación a la siguiente se motiva por el resultado medido.

## Protocolo de revisión sugerido

1. Ejecuta `bash scripts/verificar.sh`. Comprueba la integridad de las fuentes, la trazabilidad numérica y las ecuaciones, y compila el PDF si hay LaTeX. Requiere solo Python 3, sin dependencias.
2. Contrasta afirmaciones al azar. Para varias oraciones de las Secciones 7 y 8, abre la línea que indica `% fuente:` y comprueba que dice lo mismo, no solo que contiene el número.
3. Comprueba los criterios: cada «…» frente a su línea de v46.
4. Revisa los veredictos: el de cada experimento frente a su ficha en la matriz y frente a la tabla de la Sección 8.
5. Busca afirmaciones que vayan más allá de la evidencia. La referencia para eso es la tabla «Qué puede afirmarse» de la matriz, la Sección 9 (limitaciones) y el número de semillas de cada experimento.
6. Comprueba las citas externas: cada `% evidencia:` frente al texto ingerido en `guidance/`.
7. Revisa redacción y estructura: redundancias, definiciones repetidas y coherencia de la notación con la tabla de la Sección 4.

## Formato de respuesta sugerido

Una tabla de hallazgos ordenados por severidad, con estas columnas:
- severidad (bloqueante, importante o menor);
- ubicación (`articulo/main.tex:línea` o página y sección del PDF);
- fuente (`ruta:línea`);
- problema;
- sugerencia.

Separa los hallazgos verificados contra la fuente de las opiniones de estilo.

## Limitaciones conocidas, ya declaradas

- La corrección de Holm se nombra sin cita: la referencia de 1979 no tiene un DOI resoluble en Crossref ni en OpenAlex.
- En las tablas del apéndice B, «—» marca una celda sin valor.
- LaTeX puede advertir que se pidió una versión del formato más reciente que la instalada. El aviso viene del paquete `array` de la distribución y no afecta al documento.
- En tres fuentes se reemplazaron los nombres de cuentas de cómputo y las rutas de almacenamiento por marcadores (`cuenta-kaggle-A` a `cuenta-kaggle-D` y `<almacenamiento-workstation>`). Ningún número cambió y todas las líneas conservan su posición.
