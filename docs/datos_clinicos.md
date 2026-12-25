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
documento, y la anonimización ocurre antes de que el estudio llegue a ese equipo.
