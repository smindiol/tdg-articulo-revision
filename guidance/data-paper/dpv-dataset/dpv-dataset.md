# Ficha del dataset sintetico dPV para el benchmark PINN

## Que es

Simulaciones directas de celdas solares de capa delgada con dPV (deltapv, commit f874e24), generadas en CPU en Kaggle entre el 2026-10-24 y el 2026-10-26 con el generador `dpvgen` del repositorio dpv-dataset (commits fbc3526 para E1/E3 y 012f1b2 para E2/E4). Son datos sinteticos de referencia para entrenar y evaluar las PINN de la propuesta r04 (Seccion 7); no contienen mediciones de dispositivos reales.

## Contenido

- Cuatro familias (E1 homounion, E2 CdS/CdTe, E3 perovskita ETM/absorbedor/HTM, E4 CdS/CdTe con capa LDS) y dos etapas: A barre dopajes (y eta_PL en E4), B suma espesores.
- Muestreo Sobol aleatorizado con semilla fija por familia-etapa, en bloques de 1024 dispositivos que no se solapan: 2 bloques por etapa en E1 y E3, 3 en E2 y E4.
- 20480 dispositivos Sobol: 20322 con estado ok y 158 con fallo de Newton (157 en E3B, el 7.7 % de esa etapa, y 1 en E4B).
- 116 esquinas del hipercubo de xi (2^d por familia-etapa); solo fallan 12 de las 32 de E3B.
- 561 dispositivos re-simulados con 4 veces los nodos de su malla base, para el piso de la Ec. 21.
- Por dispositivo: xi y xi normalizado, estado, curva J-V completa (pasos de 0.05 V hasta el cambio de signo), Jsc, Voc, FF, Pmax y PCE, iteraciones de Newton por voltaje, y perfiles x, G, phi_eq, los tres potenciales y Jn, Jp en la malla de dPV.
- Mallas base: 500 nodos uniformes en E1 y E3; la malla graduada de ex2 con 4 veces sus nodos (720) en E2 y E4. PCE con el espectro estandar sin LDS como denominador, tambien en E4.
- 20 archivos HDF5, unos 8.3 GB, fuera de git en dpv-dataset/salidas (E2/E4 en m4-s5 a m4-s10).

## Diferencias con r04 que este dataset fija

- Nominal de E3 en 60/500/100 nm; con 350 nm el equilibrio de dPV no converge.
- Cota superior de Na del HTM en 1.87e18 cm^-3, el Nv del HTM de psc.py.
- Malla de E2/E4 con 4 veces los nodos de ex2: con 180 nodos el piso de E2/E4 era de 0.20 a 0.48 pp.
- Unos 20500 dispositivos en lugar de 100000, ampliables con bloques nuevos sin repetir.
- El refinado 4x va en un 5 % aleatorio de cada bloque y no del conjunto de prueba; en E2, E4 y los bloques nuevos de E1B, solo en el bloque b000.
- La particion 80/10/10 por dispositivo se aplica al cargar, con la semilla de cada corrida.

## Limite de lo que se puede afirmar con estos datos

- Piso Q95 de abs(Delta PCE) en puntos porcentuales: E1A 0.047, E1B 0.082, E2A 0.034, E2B 0.008, E3A 0.026, E3B 0.072, E4A 0.048, E4B 0.017. Una diferencia de PCE menor que el piso de su familia-etapa no distingue a la PINN de dPV.
- La extrapolacion de H4 en E3B solo cuenta con 20 esquinas convergidas.
- Los fallos de Newton no tienen referencia de dPV y no entran en las metricas.
- Toda afirmacion es sobre dPV y su modelo, no sobre celdas fabricadas.
