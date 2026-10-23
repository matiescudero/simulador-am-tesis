# Protocolo: sensibilidad al umbral y métrica alternativa (fijado 2026-09-28, ANTES de correr)

**Motivo:** en días reales el WBGT queda cerca del umbral, y los resultados podrían depender de parámetros fisiológicos poco respaldados (umbral base 27 °C; desfases por edad 0/1,5/3 °C).

## Datos
- 5 olas reales × 3 días = 15 días reales (ERA5 horario).
- Modelo principal: sesgo horario + altitud, sin NDVI, capa v7. 3 semillas.
- Métrica por día, sin arrastre.

## Grilla
- Umbral base θ ∈ {24, 25, 26, 27, 28, 29, 30} °C WBGT.
- Desfases por edad (60–69 / 70–79 / 80+): {0/0/0, 0/1/2, 0/1,5/3 (actual), 0/2/4}.
- Carga del agente = grados-minuto sobre (θ − desfase de su edad). Carga comunal = caminantes × media / adultos mayores 60+.

## Afirmaciones a poner a prueba
- **C1 (desigualdad poblacional):** r(carga comunal, % en manzanas de vulnerabilidad alta) ≥ 0,4 y brecha (5 comunas más vulnerables / 5 menos) ≥ 1,3.
- **C2 (orden de comunas estable):** Spearman del orden comunal vs la referencia (θ = 27, 0/1,5/3) del mismo día ≥ 0,9.
- **C3 (gradiente por edad, por caminante):** carga 80+ > 70–79 > 60–69. Se evalúa aparte en el caso 0/0/0, donde la edad solo actúa por la velocidad al caminar.
- Una afirmación es **robusta** si se cumple en ≥ 80% de las combinaciones (θ, desfase) × 15 días con carga no nula. Si no, no se afirma o se afirma con condición explícita.

## Métrica sin umbral (complemento)
- Minutos caminando y WBGT medio mientras camina, por comuna y por grupo de vulnerabilidad.
- Descompone la carga en duración (cuánto camina) e intensidad (a qué WBGT). No es de riesgo: describe la exposición.

Se reporta todo, salga como salga.
