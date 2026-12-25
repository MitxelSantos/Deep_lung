# Reglas para datos clínicos

Este documento describe controles técnicos. No es asesoría jurídica ni reemplaza el aval del
comité de ética, la autorización de la institución o la revisión de Jurídica.

## Dónde se entrena

| Datos | Equipo personal o GPU alquilada | Equipo del hospital |
|---|---|---|
| Públicos (LUNA16, LNDb) | Sí | Sí |
| Clínicos, aunque estén anonimizados | **No** | Solo con aval |

El modelo se preentrena con datos públicos y sus pesos se llevan al hospital. El ajuste y la
evaluación con pacientes ocurren allí. El equipo del hospital necesitará una GPU adecuada.

## Requisitos antes de abrir un estudio

1. Aval ético y autorización escrita.
2. Revisión jurídica de la Ley 1581 de 2012, la Resolución 1995 de 1999 y la Resolución 8430
   de 1993.
3. Anonimización dentro del hospital: nombre, documento, fechas, número de estudio, UID, campos
   privados y texto escrito sobre la imagen.
4. Un código por paciente, sin relación con su documento. Si hay tabla de equivalencias, se
   queda en el hospital y fuera del proyecto. El código permite separar por paciente.
5. Etiquetas confirmadas por radiología.

## Qué controla el código

- `require_allowed` niega los datos clínicos sin referencia del aval o fuera de un equipo marcado
  con `DEEPLUNG_SITE=hospital`. Es una barrera contra descuidos, no contra alguien que quiera
  saltársela.
- `require_deidentified` rechaza un DICOM que conserve campos de riesgo.
- El lector de series DICOM (`deeplung.data.dicom`) solo informa los **nombres** de los campos
  de riesgo que encuentra, nunca sus valores. Se verificó con los DICOM originales de 89
  estudios de LIDC-IDRI (GE, Philips y Siemens): da el mismo volumen que los `.mhd` de LUNA16.
  También lee DICOM comprimido sin pérdida (RLE, JPEG sin pérdida, JPEG-LS y JPEG 2000), con
  `python-gdcm` para los dos JPEG; se comprobó con copias comprimidas de esas series.
- La página «Analizar estudio» del panel se niega a abrir un DICOM con campos de riesgo fuera de
  un equipo marcado con `DEEPLUNG_SITE=hospital`. Dentro del hospital lo abre con un aviso.
- La única excepción son las series de conjuntos públicos que su archivo ya anonimizó, como
  LIDC-IDRI. Se reconocen por la raíz de su SeriesInstanceUID (`PUBLIC_DICOM_ROOTS` en
  `data/privacy.py`), que un estudio del hospital nunca lleva. Sus campos traen valores
  ficticios.
- `scripts/verificar_anonimizacion.py` es la segunda revisión que corre el custodio sobre una
  carpeta ya anonimizada, dentro del hospital. Rechaza una serie si conserva campos de identidad
  o privados, si tiene UID sin regenerar (que no empiezan con la raíz del anonimizador, `--raiz`)
  o si no es una serie axial original de TC. Lista para revisar a mano el texto libre y la falta
  de `PatientIdentityRemoved=YES`. El informe da nombres de campos y conteos, nunca valores, UID
  ni rutas (salvo `--mostrar-rutas`), y sirve para el acta. No sustituye la revisión visual del
  texto escrito sobre la imagen.
- El nodo de investigación (`deeplung.node`, `scripts/nodo_investigacion.py`) rechaza, sin
  escribirlos, los cortes que conservan campos de riesgo, también en un equipo del hospital,
  y solo acepta TC en formatos sin pérdida de los AE Title permitidos. Ver «Conexión con el
  PACS».
- El panel escucha solo en el propio equipo. Un estudio subido se copia a memoria y su carpeta
  temporal se borra enseguida; no se guarda en disco ni en `outputs/`.
- Los errores no muestran identificadores ni valores.

**No controla** los UID ni el texto escrito sobre la imagen. Eso requiere el protocolo de
anonimización y revisión humana.

## Formato de las etiquetas para entrenar el detector

El entrenamiento del detector propio (`deeplung.detection`) lee los estudios del hospital desde
un CSV con una fila por nódulo. Un estudio sin nódulos lleva una fila con x, y, z vacíos.

| Columna | Contenido |
|---|---|
| `estudio` | código interno del estudio anonimizado |
| `paciente` | código interno del paciente, nunca el documento; separa por paciente |
| `fold` | fold asignado por paciente; todos los estudios de un paciente van en el mismo |
| `ruta` | carpeta DICOM anonimizada (o `.mhd`) dentro del equipo del hospital |
| `x`, `y`, `z` | centro del nódulo en mm, coordenadas del paciente (LPS) del DICOM |
| `diametro_mm` | diámetro confirmado por el radiólogo |

En la configuración se agrega `hospital: {etiquetas: <csv>, aval: <referencia del acta>}`. Sin
la referencia del aval, o fuera de un equipo con `DEEPLUNG_SITE=hospital`, el entrenamiento se
niega a abrir el CSV. El código rechaza también un paciente con estudios en folds distintos.

## Pesos y resultados

Un modelo ajustado con pacientes puede retener información de ellos. Sus pesos, predicciones e
imágenes de ejemplo se tratan como datos clínicos: no salen del hospital ni se publican sin
autorización expresa. En los informes solo van resultados agregados.

## Evaluación clínica

Antes de ajustar el modelo se reserva un grupo de pacientes para la prueba final. Se reporta el
rendimiento antes y después del ajuste, con intervalos de confianza y por tamaño de nódulo y
equipo. El uso asistencial exigiría, además, validación prospectiva y revisión regulatoria.

## Conexión con el PACS

La integración futura con el PACS del hospital empezaría en **modo silencioso**: un equipo de
investigación dentro del hospital recibe copias de las TC de tórax, corre el detector y guarda
sus resultados sin devolver nada al PACS, al sistema de información ni al radiólogo. Sirve solo
para medir el rendimiento con estudios del hospital. Requiere las mismas aprobaciones de este
documento, y la anonimización ocurre antes de que el estudio llegue a ese equipo. Como recibe
los estudios a medida que se toman, esa parte del estudio sería prospectiva: se pide al comité
como enmienda, después del aval de un estudio retrospectivo con estudios ya tomados.

```mermaid
flowchart LR
    A["PACS"] -->|"copia de las TC de tórax"| B["Anonimizador<br/>(por ejemplo, CTP de RSNA)"]
    B -->|"C-STORE"| C["Nodo de investigación"]
    C --> D["Resultados con seudónimo<br/>en el nodo"]
    C -.->|"nada vuelve"| A
```

El prototipo del nodo está en `deeplung.node` y se arranca con `scripts/nodo_investigacion.py`
(o con el servicio `nodo` de Docker). Se probó solo con estudios públicos de LIDC-IDRI enviados
desde `scripts/enviar_dicom.py`, un PACS simulado en el mismo equipo: 3 series en cinco formatos
sin pérdida dieron las mismas detecciones que la corrida de evaluación. Lo que hace:

- **Recibe** por la red DICOM (C-STORE) y responde al C-ECHO, para probar la conexión.
- **Da una serie por completa** cuando pasan 30 segundos sin cortes nuevos (`--espera`), porque
  DICOM no avisa cuándo termina una serie. Un corte que llegue después abre otra recepción y su
  resultado se guarda aparte, sin borrar el anterior.
- **Analiza de a una serie**, con el mismo lector y el mismo detector del panel, y guarda las
  detecciones con y sin la corrección de posición.
- **Retoma lo pendiente** si el nodo se apaga a mitad de una recepción o de un análisis.
- **Se sigue desde el panel**, en la página «Nodo de investigación», que lee el estado que el nodo escribe cada 2 segundos (`estado.json`): solo seudónimos, conteos y tiempos, nunca valores de los DICOM.

Protecciones:

- Solo acepta asociaciones de los AE Title permitidos (`--permitidos`) dirigidas a su propio AE
  Title. Por defecto escucha solo en el propio equipo (127.0.0.1). En el hospital, además, el
  firewall debe abrir el puerto solo para la IP del anonimizador.
- **Cifra la conexión con TLS 1.2 o más** si se le dan su certificado y su clave (`--tls-cert`,
  `--tls-clave`). Con `--tls-ca-clientes` exige además el certificado de quien envía, firmado
  por esa autoridad: así solo entra el anonimizador, aunque otro equipo copie su AE Title. Si
  escucha fuera de 127.0.0.1 sin TLS, lo avisa al arrancar.
- Solo acepta TC (CT Image Storage) en formatos sin pérdida que puede decodificar: sin
  comprimir, RLE, JPEG sin pérdida, JPEG-LS y JPEG 2000 sin pérdida. Un formato con pérdida se
  rechaza al negociar la asociación, porque cambia las HU que ve el detector.
- Rechaza, sin escribirlos en disco, los cortes que conservan campos de riesgo, **también en un
  equipo del hospital**: el anonimizador va antes del nodo. La única excepción son los conjuntos
  públicos de `PUBLIC_DICOM_ROOTS`.
- Acepta sin guardar los localizadores, las capturas secundarias y las imágenes derivadas, para
  que el PACS no los reintente.
- Carpetas, archivos, registro y resultados usan un **seudónimo** de 16 caracteres: un HMAC del
  SeriesInstanceUID con una clave que se crea en el nodo (`clave_seudonimos.txt`) y no debe
  salir de él. Con la clave, el custodio puede enlazar un resultado con su estudio dentro del
  hospital; sin ella no se puede.
- Borra los DICOM recibidos apenas termina el análisis, salvo con `--conservar-dicom`.
- Los errores inesperados solo registran su tipo, no su mensaje, porque podría llevar un valor.
- `pynetdicom` se deja en nivel de error: en niveles más detallados escribe el contenido de los
  DICOM en la consola.

### Certificados TLS en el hospital

Los emite y custodia TI del hospital. Pasos:

1. Usar una autoridad interna del hospital, solo para los equipos de imágenes. Su clave privada
   no va al nodo ni al anonimizador.
2. Emitir un certificado para el nodo, con su nombre o su IP en los nombres alternativos (SAN) y
   uso de autenticación de servidor, y otro para el anonimizador, con uso de autenticación de
   cliente.
3. Generar cada clave privada en su propio equipo y dejarla con permisos solo para la cuenta del
   servicio. Nunca va al repositorio: el `.gitignore` excluye `*.pem`, `*.key`, `*.crt`, `*.p12`,
   `*.pfx` y `certificados/`.
4. Arrancar el nodo con `--tls-cert`, `--tls-clave` y `--tls-ca-clientes`, y configurar el
   anonimizador para enviar por DICOM sobre TLS, confiando en la misma autoridad. El puerto
   registrado para DICOM sobre TLS es el 2762; el nodo usa el que indique `--puerto`.
5. Probar con `scripts/enviar_dicom.py --eco` y certificados de la misma autoridad antes de
   abrir el envío real.
6. Renovar los certificados antes de que venzan y revocar el de un equipo si su clave se expone.

Se probó en este equipo con certificados de prueba (`scripts/certificados_prueba.py`, válidos
30 días y sin contraseña, así que no sirven para el hospital). Con TLS y el certificado del PACS
simulado, una serie de LIDC-IDRI de 109 cortes dio las mismas detecciones que sin cifrar. Las
pruebas automáticas comprueban que se rechazan las conexiones sin cifrar, sin certificado, con
un certificado de otra autoridad, hacia un nodo de otra autoridad o con otro nombre de nodo.

Lo que falta definir con el hospital está en el documento de preguntas para la reunión del
PACS: el AE Title, la IP y el puerto de cada equipo, qué estudios se reenvían (solo TC de tórax)
y en qué formato, si el anonimizador envía por TLS y quién custodia la clave de los seudónimos.
