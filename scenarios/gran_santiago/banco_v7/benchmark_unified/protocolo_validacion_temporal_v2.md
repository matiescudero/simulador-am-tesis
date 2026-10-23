# Protocolo validación temporal v2 (fijado 2026-09-30, ANTES de correr)

**Por qué v2:** la v1 usó la serie por defecto de Open-Meteo, que cambia de modelo en 2017 (ERA5-Land → IFS) y genera un salto de ~2,2 °C frente a las estaciones. Además usaba el emulador. La v1 se reporta como superada, no se oculta.

## Exposición (simulador directo, sin emulador)
- Capa invariante v7 (339.052 caminantes; altitud de ruta). `SimConfig.principal()`:
  - ERA5-Seamless horario, hora local oficial America/Santiago; geometría solar con el desfase UTC real de cada fecha;
  - corrección de temperatura de la ciudad por hora × tipo de día (tabla SINCA 2003–2025);
  - altitud −6,5 °C/km de 12 a 20 h;
  - sin NDVI; sombra de copa.
- Un día simulado por fecha, sin arrastre entre días. Semilla = número de día. Días de noviembre a marzo, 1997–2026.
- Se guardan, por día, comuna y tramo de edad: grados-minuto sobre umbrales de 20 a 32 °C (cada 0,5), minutos caminando y WBGT medio al caminar.
- **Índice principal:** carga de la ciudad por adulto mayor con θ = 27 °C y desfases 0/1,5/3 (el modelo tal como está diseñado).
- Otros índices, que se reportan todos sin elegir el mejor:
  - curva θ = 24–28 °C;
  - desfases 0/0/0;
  - índice sin umbral: caminantes × minutos × WBGT medio al caminar, sobre 20 °C.

## Resultado y modelos (igual que v1)
- Muertes diarias de 60+ por causas naturales, residentes en las 34 comunas (DEIS), 1997–2026, noviembre a marzo, sin 2020–2022.
- Cuasi-Poisson. Confusores: spline de tiempo df=10 + spline de día de temporada df=4 + día de semana. Exposición: promedio de rezagos 0–2.
- Modelos:
  - M1: spline de T_max df=3 (T_max diaria ERA5-Seamless sin corregir: el comparador estándar);
  - M2: índice lineal;
  - M3: M1 + índice;
  - M4: spline de WBGT máximo al sol, df=3 (del mismo perfil corregido).
- Métricas: RR por 10 unidades e IC 95%; mejora de desviación fuera de muestra dejando un verano fuera (LOSO-CV); prueba F de M3 vs M1.

## Criterios (iguales a v1)
1. **Asociación:** RR > 1 con IC que excluye 1.
2. **Predice al menos igual que la temperatura:** mejora LOSO(M2) ≥ LOSO(M1).
3. **Aporta información:** F de M3 vs M1 con p < 0,05.

## Secundarios (fijados ahora, se reportan todos)
- Por edad (60–74, 75–84, 85+): se espera que el efecto crezca con la edad.
- Por sexo.
- Por lugar de defunción (casa vs hospital/otro).
- Por período: 1997–2010 vs 2011–2026.
- Espacial v2 (comuna × día, con los guardados por comuna): mismo diseño que el protocolo espacial v1, ahora con el simulador directo.

Se reporta todo, salga como salga.

---
## Enmienda 1 (2026-09-30, ANTES de correr; aún no se ha visto ningún resultado de la v2)

**Motivo:** revisión de fuentes de los parámetros fisiológicos (ver memoria `reference_umbrales_calor`). El umbral 27 °C con desfases 0/1,5/3 no tenía respaldo verificado. Las velocidades 68/60/52 m/min venían de la etapa temprana.

**Cambios en el modelo principal (`SimConfig.principal()`):**
- Velocidades por edad: Bohannon & Andrews (2011), promedio hombres/mujeres → 77,4 / 71,7 / 57,3 m/min.
- Umbral por agente: límite de alerta NIOSH (2016) según el gasto metabólico de su caminata (reposo 2,6 mL/kg/min, Hall et al. 2013; costo neto 2,64 J/kg/m, Das Gupta et al. 2021; 70 kg), menos 3,0 °C por la menor tolerancia de los mayores (PSU HEAT: Wolf et al. 2023; Kenney et al. 2025). Resulta en 22,0 / 22,4 / 23,4 °C.

**Índice principal:** carga de la ciudad por adulto mayor calculada con este umbral (columna exacta `heat_load`).

**Sensibilidad (se reportan todas):**
- reducción por edad 0 y 1,5 °C;
- esquema antiguo (27 con desfases 0/1,5/3);
- curva de umbral uniforme 22–28 °C;
- velocidades antiguas (68/60/52): requiere una corrida aparte, solo si los resultados principales lo justifican.

**Afirmaciones que NO se harán:** magnitud ni dirección del efecto del tramo de edad dentro de los mayores sobre la carga por caminante.
