# Protocolo validación con urgencias de atención primaria (fijado 2026-09-25, ANTES de ver resultados)

**Pregunta:** ¿las atenciones de urgencia de 65+ en SAPU/SAR/SUR responden al índice del simulador en el tiempo y, sobre todo, en el espacio?

## Datos
- DEIS Atenciones de Urgencia 2018, 2019, 2022–2025. Establecimientos de tipo SAPU, SAR y SUR (sin hospitales ni CEAR).
- Comuna del establecimiento:
  - 2023–2025: columna CodigoComuna;
  - 2018–2022: cruce por IdEstablecimiento con 2023–2025. Se reporta el % de atenciones sin comuna, que quedan fuera.
- Solo las 34 comunas simuladas.
- Resultado principal: IdCausa 1 (total de atenciones), columna De_65_y_mas. Secundario: total circulatorio (IdCausa 12).
- Días de noviembre a marzo con T_max ERA5 ∈ [26, 38], sin 2020–2022 (igual que antes).
- Días con datos faltantes: se excluye el día-comuna si el total de todas las edades es < 30% de la mediana de esa comuna en esa temporada.
- Exposición: índice ciudad e índice comunal del emulador (los mismos de la validación espacial), promedio de rezagos 0–2.

## Confusores (todos los modelos)
- Comuna × temporada (efectos fijos): absorbe aperturas y cierres de SAPU/SAR y cambios de población.
- Comuna × spline de día de temporada (df=4): vacaciones de febrero distintas por comuna.
- Día de semana + feriado: 8 dic, 24, 25 y 31 dic, 1 ene, Viernes y Sábado Santo.

## Test T (temporal, requisito previo)
- Serie sumada de la ciudad, cuasi-Poisson. Confusores: temporada + spline de día de temporada (df=4) + día de semana + feriado.
- Modelos: M1 = spline de T_max (df=3); M2 = índice; M3 = ambos.
- Criterio: RR del índice > 1 con IC 95% que excluye 1.
- **Si no se cumple:** la prueba espacial se corre y se reporta igual, pero se interpreta como no concluyente.

## Test A (espacial, panel comuna × día)
- A1: + índice_ciudad; A2: + índice_c (mismo número de parámetros).
- A3: + índice_ciudad × vuln_z; A4: A3 + índice_ciudad × k_z.
- Criterios:
  - **La distribución espacial aporta** si la desviación de A2 < A1, en muestra y en LOSO-CV por temporada.
  - **Aporta más allá de la vulnerabilidad** si en A4 k_z tiene p < 0,05.

## Test B (meta-regresión)
- RR de cada comuna (por 10 unidades de índice_ciudad) vs k_c, vuln_c y ambos, ponderado por 1/se².

## Advertencias fijadas de antemano
- El supuesto comuna del SAPU ≈ comuna de residencia.
- Sesgo de previsión: en comunas acomodadas, los usuarios de ISAPRE no aparecen.
- Solo 6 temporadas.
- Solo 32 de 34 comunas tienen SAPU/SAR.

Se reporta todo, salga como salga.
