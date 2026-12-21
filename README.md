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
[LNDb](https://zenodo.org/records/8348419). Cada una tiene su propia licencia.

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

## Decisiones

- La partición es siempre por paciente. En LNDb se usan los cuatro folds oficiales.
- Los folds de LUNA16 que genera `folds` **no son los oficiales**. Para comparar con otros
  trabajos hay que usar los diez subconjuntos del reto.
- LUNA16 identifica series y no pacientes, así que cada serie se trata como un paciente.
- Los cubos se guardan en HU. La ventana de intensidad se aplica al entrenar.

## Documentación

- [Hallazgos sobre la tesis](docs/hallazgos_tesis.md)
- [Estado del arte y plan de modelos](docs/estado_del_arte.md)
- [Reglas para datos clínicos](docs/datos_clinicos.md)

## Publicaciones de origen

- SPIE 11842 (2021), [10.1117/12.2594548](https://doi.org/10.1117/12.2594548)
- SPIE 11842 (2021), [10.1117/12.2594562](https://doi.org/10.1117/12.2594562)
