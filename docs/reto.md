# Del volante a la cuota - texto oficial del reto

Fuente: texto público de la página del track Fintech (hackcis.lat/tracks/fintech), leído el 2026-11-29.
Se omiten botones, el enlace al token y datos del equipo.

> **Ojo:** el texto público describe seis tablas (`viajes`, `puntos_gps`, `contratos`, `pagos`,
> `estados_semanales`, `evaluacion`). Los datos reales entregados son otros: el **Excel de cuotas y
> pagos** (498 contratos, corte 2026-11-01) y el **GPS por unidad** vía API. Ver `DATASET_README.md` en el dataset privado de Kaggle.

EL RETO

Del volante a la cuota

Track dorado: S/ 1 000 al equipo ganador y una carta oferta para cada integrante

¿Cómo podemos usar la telemetría GPS para anticipar qué contratos pasarán a tener 7 o más días de atraso en las próximas dos semanas, y qué debería hacer cobranzas con cada caso?

CONTEXTO

Millennium entrega vehículos en leasing a conductores que trabajan en taxi por aplicativo, que pagan su cuota con lo que ganan manejando. La hipótesis es que la forma de usar el vehículo cambia antes de que se deje de pagar: compruébenla o refútenla con datos. El GPS solo no basta, por eso el reto combina el uso del vehículo con el historial de pagos.

QUÉ VALORAN

Cada equipo decide qué señales construir (kilómetros por día, horas activas, días trabajados, horarios y zonas, excesos de velocidad, conducción nocturna u otras) y cómo explicarlas. Deben ser útiles para una persona de cobranzas: un agrupamiento que no sirva para cobranzas, o un tablero que solo describa el pasado, no resuelve el reto.

QUÉ ENTREGAR
Predicciones (obligatorio): CSV con id_contrato, fecha_corte y la probabilidad de llegar a 7 o más días de atraso en las dos semanas siguientes, para todas las filas de «evaluacion».
Recomendado: motivo y acción de cobranza por cada contrato en alerta.
Recomendado: explicación en lenguaje de negocio de las señales o perfiles usados.
Bonus: un hallazgo en los datos que cambiaría la forma de operar el leasing.
DATOS

Seis tablas anonimizadas: viajes, puntos_gps (muestra), contratos, pagos, estados_semanales y evaluacion. El GPS va desde el 2 de marzo de 2026; las últimas 6 semanas se reservan para evaluar.

OJO CON LOS DATOS
Un silencio largo indica falta de señal o desconexión, no necesariamente un vehículo apagado.
«ignition» no es confiable: usen velocidad y movimiento.
«distance» está en kilómetros e «io16» (odómetro) en metros; no usen «totaldistance».
La ubicación llega como zona y el atraso se mide una vez por semana.
Para saber si hubo atraso usen «estados_semanales», no «se_cobro_mora».
Hay tres productos codificados (A, B, C), dos modelos de rastreador y reportes duplicados en el tiempo.
REGLAS DEL RETO
Corte temporal: solo se usa información anterior al vencimiento de la cuota y a la fecha de corte. Incumplirlo anula la solución analítica.
Sin señal no es inactividad: no se trata como cero kilómetros ni como vacío.
El perfil es del vehículo y su contrato, no la conducta personal del titular.
Durante el desarrollo se anunciará un cambio en una regla de negocio, que todos deben incorporar antes del cierre.
CÓMO SE MIDE
Anticipación de atrasos: del 20 % marcado como de mayor riesgo, cuántos de los nuevos atrasos reales quedaron dentro.
Mejora frente a un modelo que use solo el historial de pagos.
Utilidad para cobranzas: cada alerta, motivo y acción se entienden sin ayuda.
USO RESPONSABLE DE LOS DATOS
Son confidenciales y describen a personas reales (Ley 29733), aunque estén anonimizados.
Solo para este reto y durante el evento; no se suben a servicios no autorizados ni al control de versiones.
No se intenta identificar clientes ni reconstruir domicilios o rutinas.
Al cierre, cada equipo elimina sus copias.
Las acciones propuestas son gestiones de cobranza; ninguna sanción se aplica sin revisión de una persona.

MATERIAL DE APOYO

Data del reto
API de datos de Millennium

Recorrido GPS de cada unidad: GET /api/integrations/v1/code/{code}, con el header X-API-Key. El code es la columna «Código de unidad (API)» del Excel. Rango del 31 ago al 1 nov 2026. El límite es de 240 peticiones por minuto y se comparte: guarden lo que descarguen.

Confidencial: solo para tu equipo y solo para este reto.
Cuotas y pagos al 1 de noviembre (Excel)

498 contratos anonimizados, con diccionario y definiciones. Se predicen las cuotas del 2 al 15 de noviembre.

Confidencial: solo para tu equipo y solo para este reto.
CÓMO PARTICIPAR

Del Bootcamp a la Gran Final
El viernes 27 de noviembre, cuando los tres sponsors terminen sus pitches (desde las 8:30 p. m.), cada equipo elige su track, con plazo hasta el domingo 29 a las 12:00 m.
El líder se une al track y, automáticamente, todo su equipo se une con él.
Equipos de 2 a 4 personas, de las carreras o facultades que quieran. A pedido de ustedes, ya no es obligatorio que sean distintas.
Del sábado 28 a las 00:00 al miércoles 2 a las 4:00 p. m. construyen y entregan su proyecto. Fintech acepta hasta la mitad de los equipos habilitados, máximo 40 (los primeros en elegirlo) y todos construyen.

En la Gran Final del sábado 5 de diciembre, en el Auditorio de la FIIS de la UNI, se anuncian los 5 equipos de Fintech que hacen pitch y, al final, el ganador del track.
