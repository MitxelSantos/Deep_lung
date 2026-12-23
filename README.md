# deep-lung

Detección de nódulos pulmonares en tomografía computarizada, rehecha de forma reproducible y
evaluada por paciente.

Este proyecto retoma el trabajo de grado de Jose Miguel Santos Naranjo (Universidad de Ibagué,
2023, publicado en SPIE 11842) y lo rehace con PyTorch y MONAI. El objetivo no es solo repetir
las cifras: es comprobar cuáles se sostienen cuando la evaluación se hace bien.

**Es software de investigación: no es un dispositivo médico ni debe usarse para diagnosticar.**

## Resultados

### Lo que se encontró al revisar la tesis

| Hallazgo | Efecto | Corrección |
|---|---|---|
| Se perdía la orientación del volumen al recortar las HU | 245 de 1954 nódulos (12,5 %) quedaron fuera de su cubo y se usaron con la etiqueta «nódulo» | `Volume` conserva la orientación; pruebas con volúmenes rotados e invertidos |
| Partición por cubo y copias rotadas creadas antes de separar | El mismo nódulo, girado, quedaba en entrenamiento y en prueba | Partición por paciente, aumento solo en entrenamiento y `assert_disjoint` |
| Exactitud del 97 % medida en 200 cubos con rotaciones repetidas | Cifra con poco respaldo | Se reporta AUC con intervalo de confianza |
| Exactitud de segmentación por vóxel (95,59 %) | Predecir solo fondo ya da casi 95 % | Se usará Dice |
| Nunca se calculó la curva FROC | No había métrica comparable con otros trabajos | FROC y CPM con la regla oficial de LUNA16 |

El detalle está en [hallazgos sobre la tesis](docs/hallazgos_tesis.md).

### Clasificación de cubos (ResNet29 de la tesis, en PyTorch)

Cinco folds, LUNA16 y LNDb juntos, cubos con la orientación corregida.

| Variante | AUC (IC 95 %) | Exactitud |
|---|---|---|
| Tesis: partición por cubo, con aumento | no reportado | 97 % (no reproducible) |
| Tesis: sin aumento | no reportado | 84,3 % |
| Partición por cubo, sin aumento | 0,883 | 81,1 % |
| Partición por paciente, sin aumento | 0,911 | 84,0 % |
| Partición por paciente, cubo de 24 mm y aumento correcto | **0,965** (0,957 a 0,973) | **90,4 %** |

El 84,3 % de la tesis sin aumento sí se reproduce (84,0 %). El aumento de datos ayuda de verdad,
pero el 97 % no se sostiene. El promedio esconde una diferencia grande entre conjuntos: AUC de
0,995 en LUNA16 y de 0,795 en LNDb, que sigue siendo el punto débil.

### Detección en estudio completo (RetinaNet 3D de MONAI)

Detector preentrenado de MONAI evaluado en el subconjunto 0 de LUNA16 (89 estudios que el
modelo no vio al entrenar), con la regla oficial del reto.

| Falsos positivos por estudio | 1/8 | 1/4 | 1/2 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|---|---|
| Sin corregir | 0,616 | 0,679 | 0,750 | 0,759 | 0,804 | 0,804 | 0,821 |
| Con corrección de posición | 0,795 | 0,866 | 0,884 | 0,911 | 0,964 | 0,991 | 0,991 |

- **Sin corregir, CPM de 0,747** (IC 95 % de 0,667 a 0,838, bootstrap por paciente). Parecía
  perder 20 nódulos, sobre todo de 3 a 6 mm.
- **Los 20 tenían una detección encima, pero corrida.** El modelo publicado desplaza sus cajas
  unos 1,5 a 1,9 mm hacia la derecha, adelante y arriba, más cuanto más grande es la caja, y en
  nódulos pequeños eso las deja fuera del radio. El sesgo está en los pesos: no cambia con una
  ventana más grande, no viene del remuestreo y aparece igual en estudios de entrenamiento.
- **Con la corrección medida en 30 estudios de entrenamiento** (subconjuntos 1 a 9, sin
  etiquetas de prueba), el CPM sube a **0,915** (IC 95 % de 0,860 a 0,964) y encuentra los 112
  nódulos. El script oficial de LUNA16 da lo mismo, y el resultado es estable con la mitad de
  los estudios de calibración (0,907 a 0,915).
- Es un solo subconjunto y con ventana de 192x192x80. Las cifras publicadas de 0,84 a 0,88 usan
  otras particiones y reglas, así que no son directamente comparables.
- **En LNDb (236 estudios de otro hospital, con la misma regla) el sesgo se repite** (1,6, 1,5
  y 1,2 mm) y la corrección ajustada en LUNA16 lo elimina sin mirar etiquetas de LNDb: el CPM
  pasa de 0,267 a 0,447 con todos los nódulos de 3 mm o más, y de 0,458 a 0,710 con los que
  marcaron al menos dos radiólogos. La diferencia con LUNA16 se concentra en los nódulos de 3 a
  6 mm de un solo lector, que son el 75 % de la referencia de LNDb.

Las cifras de referencia y el plan de modelos están en
[estado del arte](docs/estado_del_arte.md).

## Panel en vivo

Mientras algo entrena o detecta, un panel de Streamlit lee `outputs/` y se actualiza solo:

- **Detector**: estudios hechos, tiempo restante, FROC y CPM parciales, sensibilidad por
  tamaño de nódulo y un visor de cortes con los nódulos anotados y las detecciones, con ventana
  de pulmón o mediastino, botones de corte anterior y siguiente y reproducción.
- **Analizar estudio**: corre el detector, con la corrección de posición, sobre un estudio
  nuevo (un `.mhd` o una carpeta DICOM, por ruta o subido) y muestra los candidatos. Todo queda
  en el equipo y no se guarda nada. Un DICOM con datos del paciente solo se abre en un equipo
  marcado como del hospital (`DEEPLUNG_SITE=hospital`). Es una herramienta de investigación,
  no un dispositivo médico.
- **Entrenamiento**: curvas de pérdida y AUC por época y fold, y la comparación entre corridas.

![Panel del detector: métricas, FROC, sensibilidad por tamaño y tabla por estudio](docs/img/panel_detector.png)

![Panel de entrenamiento: curvas de pérdida y AUC por fold y resultado de prueba](docs/img/panel_entrenamiento.png)

```powershell
# PowerShell, en la carpeta del repositorio y con el entorno activado
streamlit run app\streamlit_app.py
# Se abre en http://127.0.0.1:8501; solo responde en este equipo
```

El panel muestra tomografías, así que `.streamlit/config.toml` lo deja escuchando solo en este
equipo, sin enviar estadísticas de uso y sin cargar recursos externos.

## Datos

Los datos no están en el repositorio. Se necesita una carpeta con esta estructura:

```
LUNA/Data/*.mhd, *.raw
LUNA/csv/annotations.csv, candidates_V2.csv
LNDB/Data/*.mhd, *.raw
LNDB/trainset_csv/trainNodules_gt.csv, trainFolds.csv
```

Fuentes: [LUNA16](https://luna16.grand-challenge.org/) y
[LNDb](https://zenodo.org/records/8348419), ambas con licencia CC BY 4.0 en Zenodo.

Los archivos auxiliares (folds oficiales de LUNA16, script de evaluación, máscaras de LNDb y el
detector preentrenado de MONAI) se descargan y verifican con:

```powershell
# PowerShell. Descarga unos 130 MB en data\external y escribe los folds oficiales
python scripts\descargar_externos.py data\external

# Descomprime el script de evaluación y las máscaras (tar viene con Windows)
tar -xf data\external\luna16\evaluationScript.zip -C data\external\luna16
tar -xf data\external\lndb\masks.rar -C data\external\lndb
```

## Uso

En PowerShell, desde la carpeta del repositorio y con Python 3.11 o superior:

```powershell
# Crear un entorno propio y activarlo
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Instalar el paquete con las herramientas de desarrollo
pip install -e ".[dev]"

# Ejecutar las pruebas (no necesitan datos)
pytest

# Comprobar que los volúmenes y las anotaciones coinciden
deeplung check luna16 --root "D:\ruta\a\los\datos"

# Escribir el fold de cada paciente
deeplung folds luna16 --root "D:\ruta\a\los\datos" --out outputs\folds_luna16.csv

# Extraer cubos de 48 mm de 12 estudios, para probar
deeplung cubes lndb --root "D:\ruta\a\los\datos" --out outputs\cubos --limit 12
```

### Entrenar y detectar

```powershell
# PyTorch con CUDA 13.2 (la versión que exige MONAI) y el resto de dependencias
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
pip install -e ".[train,panel,dev]"

# Entrenar un clasificador de cubos; la terminal muestra el avance por época y por lote
python -m deeplung.train configs\resnet29_patient_aug.yaml

# Correr el detector de MONAI en el subconjunto 0 de LUNA16 (se puede interrumpir y retomar)
python scripts\evaluar_detector.py --root "D:\ruta\a\los\datos" --fold 0
```

Con una GTX 1650 de 4 GB se puede evaluar el detector (unas 2,5 horas por fold), pero
entrenarlo requiere una GPU de 16 GB o más.

### Registro de corridas con MLflow

Cada entrenamiento y cada corrida del detector se registran solos en MLflow al terminar:
parámetros, métricas (también por época y fold) y archivos de resultados. Se guardan en
`outputs/mlflow/` (fuera de git) y con la telemetría de MLflow apagada. Es opcional: sin el
extra `tracking`, o con `DEEPLUNG_MLFLOW=0`, no se registra nada.

```powershell
# Instalar el extra y registrar las corridas que ya estaban en outputs/
pip install -e ".[tracking]"
python scripts\registrar_mlflow.py

# Ver y comparar las corridas en http://127.0.0.1:5000
mlflow ui --backend-store-uri sqlite:///outputs/mlflow/mlflow.db
```

Con `MLFLOW_TRACKING_URI` se puede apuntar a otro servidor, por ejemplo uno junto a una GPU
alquilada.

### Con Docker

La misma imagen corre en una GPU local, en una alquilada o solo con CPU. Los datos no entran
en la imagen: se montan solo para lectura y lo único que se escribe es `outputs/`. Para usar
la GPU hace falta el controlador de NVIDIA y Docker Desktop con WSL 2 (o el NVIDIA Container
Toolkit en Linux).

```powershell
# PowerShell, en la carpeta del repositorio. Carpeta con LUNA/ y LNDB/
$env:DEEPLUNG_DATOS = "D:\ruta\a\los\datos"

# Construir la imagen con CUDA 13.2 (pesa varios GB) y correr las pruebas
docker compose build
docker compose run --rm pruebas

# Detector en el subconjunto 0; en una GPU de 16 GB o más, con la ventana del bundle
docker compose run --rm detector
docker compose run --rm detector --roi 512 512 192 --out outputs/detector/monai_fold0_roi512

# Panel en http://127.0.0.1:8501 (solo responde en este equipo)
docker compose up panel
```

Sin GPU: `docker build -t deeplung:cpu --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu .`.
La integración continua construye esa variante y corre las pruebas y el panel dentro de ella.
Las versiones de todas las dependencias están fijas en `requirements/constraints.txt`.

## Decisiones

- La partición es siempre por paciente. En LNDb se usan los cuatro folds oficiales.
- En LUNA16 se usan los diez subconjuntos oficiales del reto (`folds luna16 --official`). Sin
  ese archivo, `folds` genera otros y avisa que no son comparables con otros trabajos.
- El FROC sigue el script oficial de LUNA16, incluido el límite de 100 detecciones por estudio.
  Sobre las 89 detecciones reales del subconjunto 0 da las mismas siete sensibilidades que
  el script oficial, con diferencias menores que 10⁻⁹ (`scripts\comparar_script_oficial.py`).
  Esa comparación encontró y corrigió un error en la interpolación entre escalones de la
  curva, que subía el CPM en 0,001.
- LUNA16 identifica series y no pacientes, así que cada serie se trata como un paciente.
- Los cubos se guardan en HU. La ventana de intensidad se aplica al entrenar.
- Semillas y versiones fijas (torch 2.15.0, MONAI 1.6.2) para que los resultados se repitan.

## Datos clínicos

Una fase futura contempla ajustar el modelo con estudios de un hospital. Eso solo ocurrirá con
aprobación del comité de ética, con los estudios anonimizados dentro del hospital y sin que
salgan de él. El código ya incluye una barrera que impide abrir datos clínicos fuera de un
equipo marcado como del hospital. Ver [reglas para datos clínicos](docs/datos_clinicos.md).

## Pendiente

- Repetir el detector con la ventana del bundle (512x512x192) en una GPU de 16 GB o más, y
  recalibrar el sesgo de posición para esa configuración.
- Mostrar las anotaciones de LNDb en el visor del panel.
- Reducción de falsos positivos y segmentación con nnU-Net en LNDb.

## Publicaciones de origen

- SPIE 11842 (2021), [10.1117/12.2594548](https://doi.org/10.1117/12.2594548)
- SPIE 11842 (2021), [10.1117/12.2594562](https://doi.org/10.1117/12.2594562)

## Licencia

El código está bajo la [licencia MIT](LICENSE). Los datos y los pesos externos conservan sus
propias licencias: LUNA16 y LNDb son CC BY 4.0, y el detector preentrenado tiene la licencia de
su bundle de MONAI. El script oficial de evaluación de LUNA16 no se incluye en el repositorio.
