# deep-lung

Detección de nódulos pulmonares en tomografía computarizada, con evaluación por paciente.

Este proyecto retoma el trabajo de grado de Jose Miguel Santos Naranjo (Universidad de Ibagué,
2023) y lo rehace con PyTorch y métodos actuales. **Es software de investigación: no es un
dispositivo médico ni debe usarse para diagnosticar.**

## Estado

| Parte | Estado |
|---|---|
| Lectura de volúmenes con orientación, cubos en HU | Lista |
| Particiones por paciente | Lista |
| FROC, CPM, AUC e intervalos de confianza | Lista |
| Barreras para datos clínicos | Primera versión |
| Entrenamiento y modelos | Pendiente |

Aún no hay resultados de modelos nuevos.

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
# Descarga unos 130 MB en data\external y escribe los folds oficiales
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

### Panel en vivo

Mientras algo entrena o detecta, el panel lee `outputs/` y se actualiza solo: curvas de pérdida
y AUC por época, avance del detector con tiempo restante, FROC parcial y un visor de cortes con
los nódulos anotados y las detecciones.

```powershell
# En otra terminal de PowerShell, en la carpeta del repositorio, con el entorno activado
streamlit run app\streamlit_app.py
# Se abre en http://127.0.0.1:8501; solo responde en este equipo
```

El panel muestra tomografías, así que `.streamlit/config.toml` lo deja escuchando solo en este
equipo y sin enviar estadísticas de uso. Con datos de pacientes, corre en el equipo del hospital.

## Decisiones

- La partición es siempre por paciente. En LNDb se usan los cuatro folds oficiales.
- En LUNA16 se usan los diez subconjuntos oficiales del reto (`folds luna16 --official`). Sin
  ese archivo, `folds` genera otros y avisa que no son comparables con otros trabajos.
- El FROC sigue el script oficial de LUNA16, incluido el límite de 100 detecciones por estudio.
  En dos detecciones sintéticas dio las mismas siete sensibilidades que el script oficial.
- LUNA16 identifica series y no pacientes, así que cada serie se trata como un paciente.
- Los cubos se guardan en HU. La ventana de intensidad se aplica al entrenar.

## Documentación

- [Hallazgos sobre la tesis](docs/hallazgos_tesis.md)
- [Estado del arte y plan de modelos](docs/estado_del_arte.md)
- [Reglas para datos clínicos](docs/datos_clinicos.md)

## Publicaciones de origen

- SPIE 11842 (2021), [10.1117/12.2594548](https://doi.org/10.1117/12.2594548)
- SPIE 11842 (2021), [10.1117/12.2594562](https://doi.org/10.1117/12.2594562)
