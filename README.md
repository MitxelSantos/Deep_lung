# deep-lung

**Detección de nódulos pulmonares en tomografía computarizada, rehecha de forma reproducible y
evaluada por paciente.**

[![Pruebas](https://github.com/MitxelSantos/Deep_lung/actions/workflows/tests.yml/badge.svg)](https://github.com/MitxelSantos/Deep_lung/actions/workflows/tests.yml)
[![Licencia MIT](https://img.shields.io/badge/licencia-MIT-green)](LICENSE)
![Python 3.14](https://img.shields.io/badge/python-3.14-3776AB?logo=python&logoColor=white)
![PyTorch 2.15](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)
![MONAI 1.6.2](https://img.shields.io/badge/MONAI-1.6.2-00A3E0)
![Docker](https://img.shields.io/badge/Docker-GPU%20o%20CPU-2496ED?logo=docker&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-3.19-0194E2?logo=mlflow&logoColor=white)

Este proyecto retoma el trabajo de grado de Jose Miguel Santos Naranjo (Universidad de Ibagué,
2023, publicado en SPIE 11842) y lo rehace con PyTorch y MONAI. El objetivo es llevarlo a las
prácticas actuales del área: evaluación por paciente, métricas estándar y resultados que
cualquiera pueda repetir.

> [!CAUTION]
> Es software de investigación. No es un dispositivo médico ni debe usarse para diagnosticar.

## En una mirada

| Pregunta | Resultado |
|---|---|
| ¿Qué se mantiene de la tesis? | La ResNet29, rehecha en PyTorch, repite el 84 % sin aumento; evaluada por paciente y con aumento solo en entrenamiento, llega a AUC **0,965** |
| ¿Cuánto rinde el detector publicado de MONAI en LUNA16? | CPM **0,747** con la regla oficial |
| ¿Por qué pierde nódulos? | Sus cajas salen corridas **~1,8 mm** siempre hacia el mismo lado: un sesgo en los pesos publicados |
| ¿Y corrigiendo ese sesgo? | CPM **0,915** (IC 95 % 0,860 a 0,964), los 112 nódulos encontrados, verificado con el script oficial |
| ¿Funciona en otro hospital? | En LNDb el sesgo se repite y la misma corrección lo elimina: CPM de 0,267 a **0,447** (0,710 con acuerdo de dos lectores) |
| ¿Puede recibir estudios de un PACS? | Hay un prototipo de nodo que los recibe por la red DICOM, corre el detector y no devuelve nada. Con un PACS simulado, 15 envíos en cinco formatos dieron las mismas detecciones que la evaluación, también por una conexión cifrada con TLS y detrás del anonimizador CTP de RSNA |
| ¿Lee bien el DICOM de un tomógrafo? | Sí: los 89 estudios de prueba, leídos desde el DICOM original de LIDC-IDRI (GE, Philips y Siemens), dan el mismo volumen y el mismo CPM que los `.mhd`, también comprimidos sin pérdida como en un PACS |

```mermaid
flowchart LR
    A["TC en .mhd o DICOM"] --> B["Remuestreo a 0,7 x 0,7 x 1,25 mm"]
    B --> C["RetinaNet 3D de MONAI"]
    C --> D["Corrección de posición<br/>medida en entrenamiento"]
    D --> E["Candidatos con puntaje"]
    E --> F["FROC y CPM<br/>regla oficial de LUNA16"]
    E --> G["Panel: visor y<br/>Analizar estudio"]
```

## Contenido

- [Resultados](#resultados): de la tesis a este proyecto, clasificación de cubos y detección
- [Panel](#panel): seguimiento en vivo y análisis de un estudio nuevo
- [Cómo usarlo](#cómo-usarlo): datos, instalación, entrenamiento, detector, MLflow, Docker y
  [nodo de investigación](#nodo-de-investigación-modo-silencioso)
- [Decisiones](#decisiones) y [datos clínicos](#datos-clínicos)
- [Pendiente](#pendiente)

## Resultados

### De la tesis a este proyecto

Al rehacer el código de 2023 se revisó cada paso. Estos son los cambios de método y lo que
motivó cada uno:

| Tesis (2023) | Ahora | Por qué |
|---|---|---|
| Al recortar las HU no se copiaba la orientación del volumen | `Volume` conserva la orientación, con pruebas en volúmenes rotados e invertidos | En 245 de 1954 nódulos (12,5 %), casi todos de LNDb, el cubo no quedaba sobre el nódulo |
| Partición por cubo; en una versión, las copias rotadas se creaban antes de separar | Partición por paciente, aumento solo en entrenamiento y `assert_disjoint` | Que el mismo nódulo, girado, no aparezca en entrenamiento y en prueba |
| Exactitud en 200 cubos | AUC con intervalo de confianza en cinco folds | El 97 % con aumento no se pudo reproducir: la prueba incluía rotaciones del mismo nódulo |
| Exactitud por vóxel en segmentación (95,59 %) | Dice | Con poco nódulo en cada parche, la exactitud por vóxel ronda el 95 % aunque se prediga solo fondo |
| Clasificación de cubos | Además, FROC y CPM con la regla oficial de LUNA16 | Es la métrica con la que se comparan los detectores |

El detalle está en [de la tesis a este proyecto](docs/hallazgos_tesis.md).

### Clasificación de cubos (ResNet29 de la tesis, en PyTorch)

Cinco folds por paciente, LUNA16 y LNDb juntos, cubos con la orientación corregida. Se entrenó
desde cero en este proyecto; no se usan los pesos de 2023.

| Variante | AUC (IC 95 %) | Exactitud |
|---|---|---|
| Tesis (2023): con aumento, partición por cubo | no reportado | 97 % (no se pudo reproducir) |
| Tesis (2023): sin aumento | no reportado | 84,3 % |
| Partición por cubo, sin aumento | 0,883 | 81,1 % |
| Partición por paciente, sin aumento | 0,911 | 84,0 % |
| Partición por paciente, cubo de 24 mm y aumento solo en entrenamiento | **0,965** (0,957 a 0,973) | **90,4 %** |

El aumento de datos sí mejora el resultado: con evaluación por paciente, la exactitud pasa de
84,0 % a 90,4 %. El promedio esconde una diferencia grande entre conjuntos: AUC de 0,995 en
LUNA16 y de 0,795 en LNDb.

### Detección en estudio completo (RetinaNet 3D de MONAI)

Detector preentrenado de MONAI evaluado en el subconjunto 0 de LUNA16 (89 estudios que el
modelo no vio al entrenar), con la regla oficial del reto. Sensibilidad según los falsos
positivos por estudio:

| Falsos positivos por estudio | 1/8 | 1/4 | 1/2 | 1 | 2 | 4 | 8 | CPM (IC 95 %) |
|---|---|---|---|---|---|---|---|---|
| Sin corregir | 0,616 | 0,679 | 0,750 | 0,759 | 0,804 | 0,804 | 0,821 | 0,747 (0,667 a 0,838) |
| **Con corrección de posición** | 0,795 | 0,866 | 0,884 | 0,911 | 0,964 | 0,991 | 0,991 | **0,915** (0,860 a 0,964) |

- **Los 20 nódulos que parecía perder tenían una detección encima, pero corrida.** El modelo
  publicado desplaza sus cajas unos 1,5 a 1,9 mm hacia la derecha, adelante y arriba, más cuanto
  más grande es la caja. En nódulos de 3 a 6 mm eso las deja fuera del radio.
- **El sesgo está en los pesos:** no cambia con una ventana más grande, no viene del remuestreo y
  aparece igual en estudios de entrenamiento.
- **La corrección se midió en 30 estudios de entrenamiento** (subconjuntos 1 a 9), sin mirar
  etiquetas de prueba. Es estable con la mitad de esos estudios (CPM de 0,907 a 0,915), y el
  script oficial de LUNA16 da exactamente lo mismo.
- **Usar la ResNet29 como filtro de falsos positivos no mejora**, ni siquiera reentrenada con
  931 falsos positivos reales del detector («negativos difíciles»): el peso que se elige en
  estudios de entrenamiento es cero. Ahora descarta el 86 % de esos errores, pero entre las
  detecciones de puntaje alto, que deciden el CPM, separa peor que el propio detector (AUC de
  0,860 frente a 0,908).

> [!NOTE]
> Es un solo subconjunto, con ventana de 192x192x80 por la GPU de 4 GB. Las cifras publicadas
> de 0,84 a 0,88 usan otras particiones y reglas de acierto, así que no son directamente
> comparables.

#### Prueba externa en LNDb (236 estudios de un hospital de Portugal)

Misma regla, referencia de nódulos de 3 mm o más. LNDb tiene de 1 a 3 lectores por estudio.

| Referencia | Nódulos | CPM sin corregir | CPM corregido |
|---|---|---|---|
| Todos los nódulos de 3 mm o más | 768 | 0,267 (0,231 a 0,305) | **0,447** (0,411 a 0,484) |
| Marcados por al menos dos radiólogos | 221 | 0,458 (0,398 a 0,519) | **0,710** (0,655 a 0,761) |

El sesgo se repite (1,6, 1,5 y 1,2 mm) y la corrección medida en LUNA16 lo elimina sin usar
etiquetas de LNDb. La diferencia con LUNA16 se concentra en los nódulos de 3 a 6 mm marcados por
un solo lector, que son el 75 % de la referencia.

El análisis completo, las cifras de referencia y el plan de modelos están en
[estado del arte](docs/estado_del_arte.md).

#### DICOM original de tomógrafo (LIDC-IDRI)

LUNA16 se armó convirtiendo a `.mhd` estudios de LIDC-IDRI. Para probar el lector DICOM con los
archivos tal como salieron del tomógrafo, se descargaron de TCIA los DICOM originales de los 89
estudios del subconjunto 0: 22 870 cortes, 12 GB.

| Comprobación | Resultado |
|---|---|
| Tomógrafos | 59 GE, 16 Philips y 14 Siemens, de 11 modelos; cortes de 0,6 a 2,5 mm |
| Volumen leído desde DICOM frente al `.mhd` | 89 de 89 idénticos: mismas HU vóxel por vóxel, mismo origen y orientación |
| Detecciones | Iguales en 88 de 89 estudios, con la posición a menos de 0,001 mm. En el otro falta una detección de puntaje 0,02, justo en el umbral; como el volumen es idéntico, viene de la variación numérica de la GPU |
| CPM | El mismo: 0,747 sin corregir y **0,915** corregido, con la misma curva FROC e intervalos |

Las 89 series vienen sin comprimir. Para probar los formatos que usa un PACS, tres de ellas (una
por fabricante) se copiaron con GDCM a cuatro formatos comprimidos sin pérdida, y cada copia se
leyó con el lector del proyecto:

| Formato | Tamaño frente al original | Volumen |
|---|---|---|
| RLE | 46 % a 61 % | Idéntico en las 3 series |
| JPEG sin pérdida (Process 14) | 41 % a 48 % | Idéntico en las 3 series |
| JPEG-LS sin pérdida | 34 % a 43 % | Idéntico en las 3 series |
| JPEG 2000 sin pérdida | 36 % a 43 % | Idéntico en las 3 series |

Cada corte comprimido también se verificó con pylibjpeg, un decodificador independiente de GDCM.
JPEG sin pérdida y JPEG-LS necesitan `python-gdcm` (licencia BSD), que ya está en las
dependencias. Si falta, el lector lo dice con un mensaje claro.

TCIA reemplaza los datos personales por valores ficticios, pero esos campos siguen presentes. El
panel reconoce las
series de LIDC-IDRI por la raíz de su identificador (SeriesInstanceUID) y las deja analizar;
cualquier otro DICOM con esos campos sigue bloqueado fuera del hospital.

## Panel

Un panel de Streamlit lee `outputs/` y se actualiza solo. Tiene cuatro páginas:

| Página | Qué muestra |
|---|---|
| **Analizar estudio** | Corre el detector con la corrección sobre un estudio nuevo (un `.mhd` o una carpeta DICOM, por ruta o subido) y muestra los candidatos en el visor. El análisis corre en segundo plano: se puede cambiar de pestaña y el resultado espera |
| **Nodo de investigación** | En vivo, lo que el nodo recibe por la red DICOM: si está activo, la serie que analiza, lo que tiene en recepción, los cortes rechazados por motivo y cada resultado con sus detecciones. Solo seudónimos y conteos |
| **Evaluación del detector** | Estudios hechos, tiempo restante, FROC y CPM, sensibilidad por tamaño y un visor con los nódulos anotados y las detecciones |
| **Entrenamiento** | Curvas de pérdida y AUC por época y fold, y la comparación entre corridas |

El visor tiene ventana de pulmón o mediastino, botones de corte anterior y siguiente y un
botón para reproducir los cortes.

![Visor del panel: corte axial con un nódulo de 6 mm encontrado por una detección de 0,98, acercamiento de 50 mm y controles de corte y reproducción](docs/img/panel_visor.png)

*Visor de la evaluación en LUNA16: el círculo verde es el nódulo anotado por los radiólogos, el
cuadrado naranja la detección que lo encontró (puntaje 0,98) y el círculo gris un hallazgo que el
reto ignora.*

<details>
<summary>Analizar estudio</summary>

![Página Analizar estudio: aviso de uso en investigación y carga por ruta, carpeta DICOM o archivos .mhd](docs/img/panel_analizar.png)

</details>

<details>
<summary>Entrenamiento</summary>

![Página de entrenamiento: curvas de pérdida y AUC por fold, resultado de prueba y comparación de corridas](docs/img/panel_entrenamiento_curvas.png)

</details>

```powershell
# PowerShell, en la carpeta del repositorio y con el entorno activado
streamlit run app\streamlit_app.py
# Se abre en http://127.0.0.1:8501; solo responde en este equipo
```

> [!IMPORTANT]
> El panel muestra tomografías. Escucha solo en este equipo, no envía estadísticas de uso ni
> carga recursos externos, y lo que se sube se copia a memoria sin dejar archivos. Un DICOM que
> conserva datos del paciente solo se abre en un equipo marcado como del hospital
> (`DEEPLUNG_SITE=hospital`), y el panel nunca muestra esos valores.

## Cómo usarlo

### Datos

Los datos no están en el repositorio. Se necesita una carpeta con esta estructura:

```
LUNA/Data/*.mhd, *.raw
LUNA/csv/annotations.csv, candidates_V2.csv
LNDB/Data/*.mhd, *.raw
LNDB/trainset_csv/trainNodules_gt.csv, trainFolds.csv
```

Fuentes: [LUNA16](https://luna16.grand-challenge.org/) y
[LNDb](https://zenodo.org/records/8348419), ambas con licencia CC BY 4.0 en Zenodo. Para la
prueba con DICOM original, [LIDC-IDRI](https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX) en TCIA,
con licencia CC BY 3.0.

Los archivos auxiliares (folds oficiales de LUNA16, script de evaluación, máscaras de LNDb y el
detector preentrenado de MONAI) se descargan y verifican con:

```powershell
# PowerShell. Descarga unos 130 MB en data\external y escribe los folds oficiales
python scripts\descargar_externos.py data\external

# Descomprime el script de evaluación y las máscaras (tar viene con Windows)
tar -xf data\external\luna16\evaluationScript.zip -C data\external\luna16
tar -xf data\external\lndb\masks.rar -C data\external\lndb
```

<details>
<summary>DICOM original de LIDC-IDRI (opcional, unos 12 GB)</summary>

```powershell
# PowerShell. Descarga de TCIA los DICOM del subconjunto 0 en data\lidc_idri (se puede retomar)
python scripts\descargar_lidc.py --fold 0

# Detector leyendo el DICOM en lugar del .mhd
python scripts\evaluar_detector.py --root "D:\ruta\a\los\datos" --fold 0 --dicom data\lidc_idri --out outputs\detector\monai_dicom_fold0

# Compara cada serie con su .mhd y las detecciones de las dos corridas
python scripts\comparar_dicom.py --root "D:\ruta\a\los\datos" --corridas outputs\detector\monai_fold0 outputs\detector\monai_dicom_fold0

# Copia series a cuatro formatos comprimidos sin pérdida (data\lidc_comprimido) y comprueba
# que el lector da el mismo volumen
python scripts\comprimir_dicom.py --series <SeriesInstanceUID> <otro SeriesInstanceUID>
```

</details>

### Instalación y pruebas

```powershell
# PowerShell, en la carpeta del repositorio, con Python 3.11 o superior
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# PyTorch con CUDA 13.2 (la versión que exige MONAI) y el resto, con las versiones fijas
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
pip install -c requirements\constraints.txt -e ".[train,panel,dev,tracking,nodo]"

# Las pruebas no necesitan datos ni GPU
pytest
```

<details>
<summary>Revisar los datos y extraer cubos</summary>

```powershell
# Comprobar que los volúmenes y las anotaciones coinciden
deeplung check luna16 --root "D:\ruta\a\los\datos"

# Escribir el fold de cada paciente
deeplung folds luna16 --root "D:\ruta\a\los\datos" --out outputs\folds_luna16.csv

# Extraer cubos de 48 mm de 12 estudios, para probar
deeplung cubes lndb --root "D:\ruta\a\los\datos" --out outputs\cubos --limit 12
```

</details>

### Entrenar y detectar

```powershell
# Entrenar un clasificador de cubos; la terminal muestra el avance por época y por lote
python -m deeplung.train configs\resnet29_patient_aug.yaml

# Detector de MONAI en el subconjunto 0 de LUNA16 (se puede interrumpir y retomar)
python scripts\evaluar_detector.py --root "D:\ruta\a\los\datos" --fold 0
```

Con una GTX 1650 de 4 GB se puede evaluar el detector (unas 2,5 horas por subconjunto), pero
entrenarlo requiere una GPU de 16 GB o más.

<details>
<summary>Corrección de posición, LNDb y filtro con la ResNet29</summary>

```powershell
# Medir el sesgo en estudios de entrenamiento y corregir el subconjunto 0
python scripts\calibrar_desplazamiento.py outputs\detector\monai_calibracion outputs\detector\monai_fold0

# Comparar con el script oficial de LUNA16 (necesita un entorno con scikit-learn y matplotlib)
python scripts\comparar_script_oficial.py --python C:\ruta\a\otro\venv\Scripts\python.exe

# Prueba externa: detectar y evaluar las 236 TC de LNDb, con y sin corrección
python scripts\detectar_lndb.py --root "D:\ruta\a\los\datos"
python scripts\evaluar_lndb.py --root "D:\ruta\a\los\datos"

# ResNet29 como filtro de falsos positivos (el peso se elige en calibración)
python scripts\filtrar_resnet29.py --root "D:\ruta\a\los\datos" --run outputs\detector\monai_fold0_calibrado

# Segundo intento: negativos difíciles. El detector corre en 100 estudios de entrenamiento,
# sus falsos positivos se recortan como cubos y la ResNet29 se reentrena con ellos
python scripts\evaluar_detector.py --root "D:\ruta\a\los\datos" --fold 1 2 3 4 5 6 7 8 9 --series outputs\detector\negativos_series.txt --out outputs\detector\monai_negativos
python scripts\negativos_dificiles.py --root "D:\ruta\a\los\datos"
python -m deeplung.train configs\resnet29_dificiles.yaml
# el peso se elige en esos 100 estudios, con la corrección fija (medida en los otros 30)
python scripts\filtrar_resnet29.py --root "D:\ruta\a\los\datos" --run outputs\detector\monai_fold0_calibrado --calibracion outputs\detector\monai_negativos --correccion-fija --clasificador outputs\runs\resnet29_dificiles
```

La corrección que usa el panel está en `configs/correccion_monai.json`: seis números, sin datos
de pacientes.

</details>

### Detector propio (listo para una GPU grande)

El código para entrenar nuestro propio RetinaNet ya está listo, con la receta del bundle de MONAI.
Entrena con LUNA16 y LNDb juntos, con la partición oficial por paciente, y deja preparada la
entrada de los estudios del hospital para la fase 4. Falta correrlo en una GPU de 24 GB o más.

| Grupo | LUNA16 | LNDb |
|---|---|---|
| Prueba | subconjunto 0 (el mismo con que se midió el modelo publicado) | fold oficial 0 |
| Validación (elige el mejor modelo por CPM) | subconjunto 1 | fold oficial 1 |
| Entrenamiento | subconjuntos 2 a 9 | folds oficiales 2 y 3 |

- Cada estudio se remuestrea una sola vez a la rejilla del bundle, con la misma función que usa
  la inferencia. Si se corta, sigue con los que faltan.
- Cada época guarda un punto de control completo, incluidos los generadores aleatorios. Con
  `--reanudar` se sigue donde quedó y el resultado es idéntico al de una corrida sin cortes (lo
  comprueba una prueba). En una GPU alquilada eso evita pagar dos veces lo perdido.
- `mejor.pt` tiene el formato de los pesos del bundle, así que `evaluar_detector.py --weights`
  y `detectar_lndb.py --weights` lo miden igual que al modelo publicado.
- La validación usa el CPM de LUNA16, no el mAP de COCO del bundle.

<details>
<summary>Comandos del detector propio</summary>

```powershell
# 1. Prueba de punta a punta en la GTX 1650: red pequeña, 4 estudios y 2 épocas
python -m deeplung.detection.cache configs\detector_prueba.yaml --root "D:\ruta\a\los\datos"
python -m deeplung.detection.entrenar configs\detector_prueba.yaml --root "D:\ruta\a\los\datos"

# 2. Entrenamiento real (GPU de 24 GB o más), en el contenedor: remuestrea y entrena
docker compose run --rm entrenar_detector
# Si se corta, retomarlo desde el último punto de control
docker compose run --rm entrenar_detector configs/detector_luna_lndb.yaml --reanudar

# 3. Medir en la prueba, igual que el modelo publicado
python scripts\evaluar_detector.py --root "D:\ruta\a\los\datos" --fold 0 `
    --weights outputs\detector_entrenado\retinanet_luna_lndb\mejor.pt --roi 512 512 192 `
    --out outputs\detector\propio_fold0
```

El remuestreo ocupa unos 150 MB por estudio (unos 170 GB para LUNA16 y LNDb completos).

</details>

### Registro de corridas con MLflow

Cada entrenamiento y cada corrida del detector se registran solos al terminar: parámetros,
métricas (también por época y fold) y archivos de resultados. Se guardan en `outputs/mlflow/`,
fuera de git y con la telemetría apagada. Sin el extra `tracking`, o con `DEEPLUNG_MLFLOW=0`, no
se registra nada.

<details>
<summary>Comandos de MLflow</summary>

```powershell
# Registrar las corridas que ya estaban en outputs/
python scripts\registrar_mlflow.py

# Ver y comparar las corridas en http://127.0.0.1:5000 (Ctrl+C para cerrarlo)
mlflow ui --backend-store-uri sqlite:///outputs/mlflow/mlflow.db
```

Con `MLFLOW_TRACKING_URI` se puede apuntar a otro servidor, por ejemplo uno junto a una GPU
alquilada.

</details>

### Con Docker

La misma imagen corre en una GPU local, en una alquilada o solo con CPU, y da los mismos
resultados que el entorno local. Los datos no entran en la imagen: se montan solo para lectura
y lo único que se escribe es `outputs/`. Para la GPU hace falta el controlador de NVIDIA y
Docker Desktop con WSL 2, o el NVIDIA Container Toolkit en Linux.

<details>
<summary>Comandos de Docker</summary>

```powershell
# PowerShell, en la carpeta del repositorio. Carpeta con LUNA/ y LNDB/
$env:DEEPLUNG_DATOS = "D:\ruta\a\los\datos"

# Construir la imagen con CUDA 13.2 (pesa varios GB) y correr las pruebas
docker compose build
docker compose run --rm pruebas

# Detector en el subconjunto 0; en una GPU de 16 GB o más, con la ventana del bundle
docker compose run --rm detector
docker compose run --rm detector --roi 512 512 192 --out outputs/detector/monai_fold0_roi512

# Panel en http://127.0.0.1:8501 y MLflow en http://127.0.0.1:5000
docker compose up panel
docker compose up mlflow

# Nodo de investigación en 127.0.0.1:11112, con la GPU
docker compose up nodo

# Cadena de prueba: anonimizador CTP en 127.0.0.1:1104 y el nodo detrás, en la red interna
docker compose --profile cadena up ctp nodo_cadena

# Si el puerto ya está ocupado, elegir otro
$env:PANEL_PUERTO = "8502"; docker compose up panel
```

Sin GPU: `docker build -t deeplung:cpu --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu .`.
La integración continua construye esa variante y corre las pruebas y el panel dentro de ella.
Las versiones de todas las dependencias están fijas en `requirements/constraints.txt`.

</details>

### Nodo de investigación (modo silencioso)

Prototipo del equipo que, en la fase 4, recibiría dentro del hospital copias anonimizadas de
las TC de tórax. Las recibe por la red DICOM (C-STORE), corre el detector y guarda el resultado
con un seudónimo. Nada vuelve al PACS ni al radiólogo. Rechaza los estudios que conservan datos
del paciente, solo acepta formatos sin pérdida y solo atiende a los equipos permitidos; el
detalle está en [datos clínicos](docs/datos_clinicos.md#conexión-con-el-pacs), y la prueba
con el anonimizador CTP de RSNA, en
[anonimización con CTP](docs/datos_clinicos.md#anonimización-con-ctp-cadena-de-prueba).

Se probó en este equipo con un PACS simulado (`scripts/enviar_dicom.py`) y el detector real en
la GTX 1650. Se enviaron 3 series de LIDC-IDRI (una de GE, una de Philips y una de Siemens),
primero sin comprimir y después en los cuatro formatos sin pérdida, una tanda a la vez:

| Comprobación | Resultado |
|---|---|
| Recepción | 15 envíos, 2 995 cortes, todos aceptados |
| Detecciones | Las mismas de la corrida de evaluación desde DICOM: el mismo número y la misma posición (0,000 mm de diferencia); el puntaje cambia menos de 0,00005, por la variación numérica de la GPU |
| Formatos | Sin comprimir, RLE, JPEG sin pérdida, JPEG-LS y JPEG 2000 dan resultados idénticos entre sí |
| Tiempo | De 1 a 2,3 minutos por serie |
| Privacidad | No quedó ningún DICOM en el nodo; el registro y los resultados solo llevan seudónimos |
| Cifrado | Con TLS y el certificado del PACS simulado, una serie de 109 cortes dio las mismas detecciones que sin cifrar; sin certificado, o con uno de otra autoridad, la conexión se rechaza |
| Detrás de CTP | Con la cadena PACS simulado, anonimizador CTP de RSNA y nodo, en Docker, las 4 series de la prueba pasaron el verificador de anonimización y las 3 completas dieron las mismas detecciones; un paciente fuera de la tabla de correspondencia quedó en la cuarentena de CTP |

Las pruebas automáticas cubren lo demás con series sintéticas: un estudio con datos del paciente
se rechaza sin escribirse en disco, también en un equipo del hospital; otro AE Title no entra;
los localizadores se descartan; un corte tardío abre otra recepción, y lo pendiente se retoma
al reiniciar.

<details>
<summary>Comandos del nodo</summary>

```powershell
# PowerShell, terminal 1: el nodo escucha en 127.0.0.1:11112 y acepta solo al PACS simulado.
# Muestra en vivo lo que recibe y lo que analiza; Ctrl+C lo detiene y lo pendiente se retoma
python scripts\nodo_investigacion.py

# Terminal 2: el PACS simulado prueba la conexión y envía series públicas de LIDC-IDRI
python scripts\enviar_dicom.py --eco
python scripts\enviar_dicom.py data\lidc_idri\<serie> data\lidc_comprimido\jpeg_ls\<serie>

# Con TLS: certificados de prueba (solo este equipo) en outputs\certificados_prueba
python scripts\certificados_prueba.py
$c = "outputs\certificados_prueba"
python scripts\nodo_investigacion.py --tls-cert $c\nodo.pem --tls-clave $c\nodo.key --tls-ca-clientes $c\ca.pem
python scripts\enviar_dicom.py data\lidc_idri\<serie> --tls-ca $c\ca.pem --tls-cert $c\cliente.pem --tls-clave $c\cliente.key
```

Cada serie deja `outputs\nodo\resultados\<seudónimo>.json`, con las detecciones con y sin la
corrección de posición, y una fila en `outputs\nodo\registro.csv`. Mientras corre, el nodo escribe cada 2 segundos `outputs\nodo\estado.json`, que lee la página «Nodo de investigación» del panel.

</details>

### Estructura

```
app/            panel de Streamlit (una página por archivo en app_pages/)
configs/        configuraciones de entrenamiento y corrección del detector
docker/ctp/     anonimizador CTP de RSNA para la cadena de prueba: imagen, configuración y perfil
docs/           de la tesis a este proyecto, estado del arte y reglas para datos clínicos
scripts/        detector, calibración, LNDb, comparación con el script oficial, MLflow,
                anonimización, nodo de investigación, PACS simulado y certificados de prueba
src/deeplung/   paquete: lectura de volúmenes y DICOM, cubos, modelos, métricas, panel y nodo
  detection/    entrenamiento del detector propio: estudios, remuestreo, recortes y bucle
tests/          pruebas con pytest, incluido el panel con AppTest
```

## Decisiones

- La partición es siempre por paciente. En LNDb se usan los cuatro folds oficiales.
- En LUNA16 se usan los diez subconjuntos oficiales del reto (`folds luna16 --official`). Sin
  ese archivo, `folds` genera otros y avisa que no son comparables con otros trabajos.
- El FROC sigue el script oficial de LUNA16, incluido el límite de 100 detecciones por estudio.
  Con las detecciones reales de los 89 estudios del subconjunto 0 da las mismas siete
  sensibilidades que el script oficial, con diferencias menores que 10⁻⁹
  (`scripts\comparar_script_oficial.py`). Esa comparación encontró y corrigió un error en la
  interpolación entre escalones de la curva, que subía el CPM en 0,001.
- Toda corrección o combinación se ajusta en estudios de entrenamiento y se aplica a los de
  prueba sin mirar sus etiquetas. Los scripts se niegan a correr si los dos grupos comparten
  estudios.
- LUNA16 identifica series y no pacientes, así que cada serie se trata como un paciente.
- Los cubos se guardan en HU. La ventana de intensidad se aplica al entrenar.
- Semillas y versiones fijas (torch 2.15.0, MONAI 1.6.2) para que los resultados se repitan.

## Datos clínicos

Una fase futura contempla ajustar y evaluar el modelo con estudios de un hospital. Eso solo
ocurrirá con aprobación del comité de ética, con los estudios anonimizados dentro del hospital y
sin que salgan de él. El código impide abrir datos clínicos fuera de un equipo marcado como del
hospital. Ver [reglas para datos clínicos](docs/datos_clinicos.md).

Para esa fase, `scripts/verificar_anonimizacion.py` revisa una carpeta ya anonimizada y entrega
un informe sin valores: campos de identidad o privados, UID sin regenerar y series que no son
axiales originales. Probado con las 89 series de LIDC-IDRI: TCIA regeneró todos los UID, pero
dejó campos con valores ficticios (fechas, PatientID), así que bajo las reglas del hospital las
89 quedarían rechazadas hasta quitarlos. El modo silencioso usaría el
[nodo de investigación](#nodo-de-investigación-modo-silencioso), detrás del anonimizador.

```powershell
# PowerShell, en el equipo del hospital. --raiz: la que el anonimizador usa para los UID nuevos
python scripts\verificar_anonimizacion.py D:\anonimizados --raiz 1.2.826.0.1.3680043.8.498 --informe D:\actas\verificacion.json
```

## Pendiente

- [x] Reentrenar la ResNet29 con los falsos positivos del detector como negativos: no mejora
  el CPM (ver [estado del arte](docs/estado_del_arte.md)).
- [ ] Entrenar el detector propio con LUNA16 y LNDb en una GPU de 24 GB o más (el código está
  listo y probado) y, en la fase 4, afinarlo con estudios del hospital.
- [x] Probar el lector DICOM con estudios reales de tomógrafo: 89 series de LIDC-IDRI, idénticas
  a los `.mhd`.
- [x] Probar DICOM comprimido: RLE, JPEG sin pérdida, JPEG-LS y JPEG 2000 dan el mismo volumen.
- [x] Prototipo del nodo de investigación en modo silencioso, probado con un PACS simulado.
- [ ] Conectar el nodo en el hospital, detrás del anonimizador, solo con el aval de una enmienda
  al estudio retrospectivo, porque recibir estudios a medida que se toman es prospectivo.
- [ ] Repetir el detector con la ventana del bundle (512x512x192) en una GPU de 16 GB o más, y
  recalibrar el sesgo para esa configuración.
- [ ] Probar un modelo fundacional para reducir falsos positivos.
- [ ] Segmentación con nnU-Net en LNDb.

## Publicaciones de origen

- SPIE 11842 (2021), [10.1117/12.2594548](https://doi.org/10.1117/12.2594548)
- SPIE 11842 (2021), [10.1117/12.2594562](https://doi.org/10.1117/12.2594562)

## Citas de los datos

LIDC-IDRI se cita como pide TCIA:

- Armato III, S. G., et al. (2011). The Lung Image Database Consortium (LIDC) and Image Database
  Resource Initiative (IDRI): a completed reference database of lung nodules on CT scans.
  *Medical Physics*, 38(2), 915-931. [10.1118/1.3528204](https://doi.org/10.1118/1.3528204)
- Datos: [10.7937/K9/TCIA.2015.LO9QL9SX](https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX)
- Clark, K., et al. (2013). The Cancer Imaging Archive (TCIA): maintaining and operating a
  public information repository. *Journal of Digital Imaging*, 26(6), 1045-1057.
  [10.1007/s10278-013-9622-7](https://doi.org/10.1007/s10278-013-9622-7)

## Licencia

El código está bajo la [licencia MIT](LICENSE). Los datos y los pesos externos conservan sus
propias licencias: LUNA16 y LNDb son CC BY 4.0, LIDC-IDRI es CC BY 3.0, y el detector
preentrenado tiene la licencia de su bundle de MONAI. El script oficial de evaluación de LUNA16 no se incluye en el repositorio.
