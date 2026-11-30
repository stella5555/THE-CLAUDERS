# Millennium Tracker Integrations API v1 - public documentation (raw capture)

Source: Millennium Tracker public Integrations API documentation page (URL omitted)
Captured: 2026-11-28 with Playwright (own tab, closed afterwards; the single collapsed endpoint was expanded; page text of the `#integrations_endpoints_panel` element, original Spanish).
Table cell separators (tabs in the page text) are rendered here as ` | `. Nothing else was edited.
Example values (token, unit code, coordinates) were replaced by placeholders in this repo copy. No API token was used and no API call was made. Only ONE endpoint is documented: `GET /api/integrations/v1/code/{code}` (tag "Code").
Output formats: the page says "Formato: json" / "Solo JSON" for this endpoint (csv and kml exist only for keys that have them, none documented here).

```text
Endpoints
Integrations API
v1

Base URL Integrations API: https://millenniumtracker.com/api/integrations/v1 Copiar

Autorización. Header X-API-Key o query api_key. El token se guarda como sha256. Vale con o sin prefijo.

401 missing_api_key si no llega token. 401 invalid_api_key si no hay una key activa.

Cada endpoint exige el permiso indicado. json, csv y kml solo si la key los tiene. Si la key no tiene formatos guardados, solo json.

time_window de la key es 24h, 7d o all y recorta desde dónde puede partir from.

Límite por key, método y ruta: 240 peticiones cada 60 segundos. Al pasarlo, 429 too_many_requests y header Retry-After.

Filtrar por tag, ruta o resumen
Code
GET
/api/integrations/v1/code/{code}
Historial con sensores y eventos de una unidad, identificados solo por code.

GET /code/{code}. {code} es el code de la ficha (6 letras y 4 numeros), guardado en devices.comment. No acepta nombre, placa, id ni IMEI. Una sola respuesta JSON 200 trae historial y eventos; el parametro dato ya no es obligatorio y, si se envia, se ignora. from y to son obligatorios, ISO-8601. Sin zona se leen como America/Lima y la consulta va en UTC. Si to es futuro se recorta a ahora UTC. time_window de la key recorta from (24h, 7d o all desde 2026-01-01 UTC). Historial usa el mismo DeviceHistory del panel (parada 180 s). JSON 200: ok, code, desde, hasta, historial, eventos. Cada punto en historial.items[].positions incluye id, t, s, c, lat, lng y sensores (nombre del sensor => valor). eventos incluye page, offset, limit, hasMore, count e items con id, type, type_title, message, time (UTC), alert_id, latitude, longitude, speed, address, duration_seconds, additional. La respuesta no incluye nombre, placa, imei, VIN, modelo, SIM, modelo de dispositivo, propietario, grupo ni usuario. El permiso de la key es code. Solo JSON.

Permiso API Key: code

Formato: json

Parámetros
Endpoint | Descripción
code *
en path string
 | code de 6 letras y 4 numeros.
AAAAAA0000

dato
en query string
 | Se ignora. La respuesta siempre incluye historial y eventos.
from *
en query string
 | ISO-8601. Sin zona se lee como America/Lima.
2026-11-27T00:00:00-05:00

to *
en query string
 | ISO-8601. Sin zona se lee como America/Lima.
2026-11-28T00:00:00-05:00

limit
en query integer
 | Solo eventos. Maximo 2000, default 500.
500

page
en query integer
 | Solo eventos. Default 1.
1

offset
en query integer
 | Solo eventos.
type
en query string
 | Solo eventos. Filtro por tipo.
api_key
en query string
 | Solo si no envias X-API-Key. La key necesita el permiso code.
<YOUR_API_TOKEN>
Respuestas
Code | Content-Type | Descripción
200 | application/json | Historial con sensores y eventos. Solo code como identificador.
401 | application/json | missing_api_key o invalid_api_key.
403 | application/json | forbidden. La key no tiene el permiso code.
404 | application/json | code_not_found.
409 | application/json | code_not_unique.
422 | application/json | invalid_code, date_filter_required, invalid_date_filter, invalid_range o range_too_large.
500 | application/json | route_history_failed.
503 | application/json | no_user_context.
URL de ejemplo
https://millenniumtracker.com/api/integrations/v1/code/AAAAAA0000?from=2026-11-27T00:00:00-05:00&to=2026-11-28T00:00:00-05:00&api_key=<YOUR_API_TOKEN>
Copiar URL
Ejemplo curl
curl -sS -H "X-API-Key: <YOUR_API_TOKEN>" "https://millenniumtracker.com/api/integrations/v1/code/AAAAAA0000?from=2026-11-27T00:00:00-05:00&to=2026-11-28T00:00:00-05:00"
Copiar curl
Ejemplo de respuesta
{
  "ok": true,
  "code": "AAAAAA0000",
  "desde": "2026-09-30T12:00:00+00:00",
  "hasta": "2026-09-30T12:01:00+00:00",
  "historial": {
    "items": [
      {
        "positions": [
          {
            "t": "2026-09-30 07:00:03",
            "s": "22",
            "lat": -12.000000,
            "lng": -77.000000,
            "sensores": {
              "Encendido": "ON",
              "Movimiento": "ON",
              "Satelites": "18",
              "Batería Ext": "14.07 v",
              "Batería Int": "4.09 v",
              "Potencia Señal": "100 %",
              "Operador": "Claro",
              "Horas de motor": "0 hrs",
              "Odómetro Total": "628 km",
              "GPS / CPU": "Activo",
              "GNSS / GPS": "Con ubicación",
              "Bloqueo": "OFF"
            }
          }
        ]
      }
    ]
  },
  "eventos": {
    "count": 0,
    "items": []
  }
}
Ejemplo de evento
{
  "type": "stop_duration",
  "type_title": "Duración de estacionado",
  "message": "Tiempo detenido mayor a (7205 minutos)",
  "time": "2026-10-05 19:50:38",
  "latitude": -11.9409183,
  "longitude": -77.0707383,
  "speed": 0,
  "duration_seconds": 432272
}
Definiciones del historial

La hora t del punto sale en la zona del usuario que arma el historial. En esta plataforma es America/Lima. desde y hasta van en UTC. La velocidad s es solo el número, en kilómetros por hora.

Campo | Definición
ok | true si la consulta se armó.
code | Código de la unidad. Es el único identificador. No se devuelve nombre, placa, IMEI, VIN, modelo, SIM, propietario, grupo ni usuario.
desde | Inicio del rango consultado, en UTC.
hasta | Fin del rango consultado, en UTC. Si pediste una hora futura, se recorta a ahora.
historial.stats | Totales del rango: distancia, duración en movimiento, duración detenido, velocidad máxima, combustible y horas de motor, cuando el tramo los tiene.
historial.items | Tramos. status puede ser drive (en movimiento), stop (detenido) o event (un evento marcado sobre la ruta).
items[].title | Nombre del tramo. Por ejemplo Conducir o Detenerse.
items[].start | Inicio del tramo: hora y coordenadas.
items[].end | Fin del tramo. En un evento de ruta puede venir vacío.
items[].stats | Del tramo en movimiento: velocidad máxima, distancia y duración. Del tramo detenido: velocidad, altitud y duración.
positions[].id | Identificador del punto GPS.
positions[].t | Hora del punto en America/Lima.
positions[].s | Velocidad en km/h, solo el número. 22 es 22 km/h.
positions[].c | Color del tramo en el mapa.
positions[].lat | Latitud.
positions[].lng | Longitud.
positions[].sensores | Sensores con valor en ese punto. Si un sensor no tiene dato, no aparece.
Sensores
Sensor | Definición
Encendido | ON o OFF. Motor o ignición según el equipo.
Movimiento | ON si el equipo detecta movimiento, OFF si no.
Satelites | Cantidad de satélites GPS usados en el punto.
Batería Ext | Voltaje de la batería del vehículo, en voltios.
Batería Int | Voltaje de la batería interna del equipo, en voltios.
Potencia Señal | Nivel de señal celular, en porcentaje.
Operador | Operador de la línea que reporta el equipo.
Horas de motor | Horas de motor acumuladas que reporta el equipo.
Odómetro Total | Odómetro acumulado que reporta el equipo.
GPS / CPU | Estado del módulo GPS del equipo. Activo cuando está en funcionamiento.
GNSS / GPS | Si el punto tiene ubicación válida.
Bloqueo | Estado de la salida de bloqueo. OFF es sin bloqueo.
Aceleracion Brusca | El punto marcó aceleración brusca en el sensor.
Frenado brusco | El punto marcó frenado brusco en el sensor.
Giro brusco | El punto marcó giro brusco en el sensor.
Definiciones de eventos

Los eventos van en el mismo JSON, en eventos. time está en UTC. Si el rango no tiene eventos, count es 0 e items viene vacío. limit corta la lista: el máximo es 2000 y el valor por defecto es 500. hasMore en true indica que hay más páginas.

Campo | Definición
eventos.page | Página pedida. Empieza en 1.
eventos.offset | Cuántos eventos se saltan antes de la página.
eventos.limit | Cuántos eventos como máximo trae esta respuesta.
eventos.hasMore | true si quedaron eventos fuera de esta página.
eventos.count | Cuántos eventos trae esta página.
items[].id | Identificador del evento.
items[].type | Código del tipo. Es el campo estable para clasificar.
items[].type_title | Nombre legible del tipo.
items[].message | Texto del evento. En los personalizados aquí está la variante.
items[].time | Hora UTC del evento.
items[].alert_id | Alerta que generó el evento.
items[].latitude | Latitud del evento.
items[].longitude | Longitud del evento.
items[].speed | Velocidad en el momento del evento.
items[].address | Dirección, si el sistema la tenía.
items[].duration_seconds | Duración del evento en segundos.
items[].additional | Datos extra del tipo. La tabla de tipos dice qué clave usar.
Tipos de evento
type | Título | Definición | additional
zone_in | Entrar a zona | La unidad entra a una geocerca. | geofence
zone_out | Salir de zona | La unidad sale de una geocerca. | geofence
overspeed | Exceso de velocidad | Supera el límite configurado. | overspeed_speed
stop_duration | Duración de estacionado | Sigue detenida más del tiempo configurado. | stop_duration en minutos, moved_at
offline_duration | Duración fuera de línea | Deja de reportar más del tiempo configurado. | offline_duration
move_duration | Duración en movimiento | Lleva en movimiento el tiempo configurado. | move_duration
idle_duration | Duración de inactividad | Sigue en ralentí o inactiva el tiempo configurado. | idle_duration
ignition_duration | Duración de encendido | El encendido permanece el tiempo configurado. | ignition_duration
ignition_on | Encendido | El encendido pasa a ON. | 
ignition_off | Apagado | El encendido pasa a OFF. El código fiable es ignition_off. | 
move_start | Inicio del movimiento | Empieza a moverse. | 
move_start_filtered | Inicio del movimiento filtrado | Inicio de movimiento que pasó el filtro de ruido. | 
time_duration | Duración de tiempo | Cumple una duración configurada en la alerta. | time_duration
night_driving | Conducción nocturna | Circula dentro de la ventana nocturna configurada. | night_ignition_minutes, threshold_minutes
fuel_fill | Relleno de combustible | Sube el combustible. | difference, sensor_id
fuel_theft | Robo de combustible | Baja el combustible. | difference, sensor_id
distance | Distancia | Alcanza un recorrido configurado. | distance, limit
poi_stop_duration | Parada en un punto | Detenida junto a un punto de interés. | poi, distance
poi_idle_duration | Inactividad en un punto | Inactiva junto a un punto de interés. | poi, distance
sos | SOS | Botón de emergencia. | 
unplugged | Desconectado | El equipo se desconecta. | 
plugged_in | Conectado | El equipo vuelve a conectarse. | 
gps_spike | Salto GPS anómalo | Tramo de posición imposible. | segment_km, implied_kmh
driver | Conductor | Cambio de conductor. | driver_name
driver_unauthorized | Conductor no autorizado | Conductor que no está permitido. | driver_name
driver_authorized | Conductor autorizado | Conductor permitido. | driver_name
task_new | Tarea nueva | Se crea una tarea. | task
task_in_progress | Tarea en progreso | La tarea queda en curso. | task
task_complete | Tarea completada | La tarea se cierra. | task
task_failed | Tarea fallida | La tarea falla. | task
custom | Evento personalizado | La variante está en message, no en type. | Datos del sensor que disparó la alerta, por ejemplo event o io253.
Mensajes de eventos personalizados

Giro, frenado, aceleración y corte de energía no tienen un type propio. Llegan con type igual a custom y el nombre en message.

message | Definición
Aceleracion brusca | Aceleración brusca.
Frenado brusco | Frenado brusco.
Giro brusco | Giro brusco.
Eco/Green Driving Type - Aceleracion Brusca | La misma aceleración, con el texto antiguo.
Eco/Green Driving Type - Frenado Brusco | El mismo frenado, con el texto antiguo.
Eco/Green Driving Type - Giro Brusco | El mismo giro, con el texto antiguo.
Eco/Green Driving Value | Valor de conducción ecológica.
Eco/Green Driving Duration | Duración de ese evento de conducción.
Crash Detection | Detección de choque.
Crash Trace Data | Traza del choque.
Crash Event Counter | Contador de choques.
Posible Manipulacion | Posible manipulación del equipo.
Posible Manipulacion Towing | Posible remolque.
Energía Externa Desconectada | Corte de energía externa.
Bateria Baja | Batería baja.
Desconexion | Desconexión configurada en alertas.
Bateria Externa | Alerta de batería externa.
Bateria GPS | Alerta de batería del equipo.
Error de Satelite | Error de cobertura o de satélites.
```
