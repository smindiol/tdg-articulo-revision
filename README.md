# Evaluación experimental de PINN para celdas solares de película delgada

Repositorio de revisión del artículo *Evaluación experimental de redes neuronales informadas por la física para el modelado directo de celdas solares de película delgada con Poisson y deriva-difusión en el conjunto ∂PV*.

**Para leer:** [`articulo/main.pdf`](articulo/main.pdf).

## Qué reporta

El artículo reúne los 21 experimentos del protocolo, E1 a E20 y E9b. De cada uno da:
- la formulación matemática tal como se implementó, de F1 a F12;
- el criterio de éxito fijado antes de correr;
- el resultado medido y el veredicto, que puede ser cumplido, no cumplido, no evaluable, cribado o diagnóstico.

La Sección 8 resume qué quedó demostrado, qué no y qué sigue abierto. La Sección 10 recoge el trabajo futuro que se deriva de esos resultados.

## Cómo se puede verificar

Cada cifra del artículo remite, en un comentario del `.tex`, a la línea exacta de la fuente de donde sale. Cada ecuación remite a la revisión de la propuesta de donde se copió. Las fuentes citadas están incluidas en este repositorio:

- `experiments/`: el protocolo y sus resultados;
- `proposals/`: las revisiones de la propuesta;
- `analysis/`: los registros de resultados;
- `handoff/`: la bitácora de E6;
- `guidance/`: los textos de los trabajos citados.

Para comprobarlo de forma automática, con solo Python 3:

```bash
bash scripts/verificar.sh
```

El script revisa la integridad de las fuentes, que cada número coincida con su fuente y que cada ecuación coincida con su revisión. Si hay LaTeX instalado, además compila el PDF.

## Revisión con agentes

`AGENTS.md` describe el repositorio, las convenciones de trazabilidad y un protocolo de revisión para agentes de código como Codex, Claude Code o Gemini CLI. `CLAUDE.md` y `GEMINI.md` remiten a ese archivo. Basta con abrir el agente en la raíz del repositorio y pedirle, por ejemplo:

> Revisa el artículo siguiendo AGENTS.md y entrega la tabla de hallazgos.

## Alcance

El repositorio contiene el artículo y las fuentes que cita. No incluye el código de entrenamiento, los modelos ni los datos crudos.

En tres fuentes se reemplazaron nombres de cuentas de cómputo y rutas de almacenamiento por marcadores. Ningún número cambió y todas las líneas conservan su posición.
