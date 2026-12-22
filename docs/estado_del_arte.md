# Estado del arte y plan de modelos

Revisión de diciembre de 2026. Las cifras son las que reportan los autores.

## Detección

| Método | Resultado en LUNA16 | Fuente |
|---|---|---|
| Deformable DETR 3D (ResEnc) con preentrenamiento autosupervisado | FROC de 87,5 | [2509.15947](https://arxiv.org/html/2509.15947v1) |
| Deformable DETR 3D desde cero | FROC de 84,4 a 86,1 | mismo estudio |
| Retina U-Net (nnDetection) desde cero | FROC de 84,7 a 85,0 | mismo estudio |
| RetinaNet 3D de MONAI | mAP de 0,852, solo fold 0 | [ficha del modelo](https://huggingface.co/monai-test/lung_nodule_ct_detection/raw/main/README.md) |

El primer estudio usa una sola partición de LUNA16 (711/88/89) y empareja por IoU de 0,10, no
por la regla oficial de distancia. Sus cifras orientan, pero no equivalen a un CPM oficial.

Hay trabajos que reportan CPM de 0,93 a 0,94. No se toman como meta:
[uno](https://doi.org/10.3390/biomedicines14091923) usa un conjunto reconstruido y
[otro](https://doi.org/10.3390/diseases14010021) describe su validación de forma contradictoria.

## Segmentación

- [nnU-Net Revisited](https://www.alphaxiv.org/abs/2404.09556): MedNeXt y nnU-Net ResEnc siguen
  siendo referencias sólidas.
- En nódulos, [un estudio](https://arxiv.org/html/2502.21187) reporta Dice de 0,69 para nnU-Net
  y 0,64 para VISTA3D.

## Clasificación y modelos fundacionales

Candidatos: CT-FM, FMCIB, [SPECTRE](https://arxiv.org/html/2511.17209),
[Pillar-0](https://huggingface.co/YalaLab/Pillar0-ChestCT) y
[TANGERINE](https://www.nature.com/articles/s43856-025-01328-1).

Para malignidad, [CT-FM y FMCIB](https://arxiv.org/html/2608.07857) empataron con usar solo el
tamaño del nódulo (AUC de 0,86 interno y cerca de 0,73 externo). Toda comparación debe incluir
esa referencia. Malignidad es una tarea distinta de separar nódulos y falsos positivos; para
ella existe [LUNA25](https://zenodo.org/records/14223624).

## Plan

1. ResNet29 de la tesis en PyTorch, como referencia histórica.
2. RetinaNet 3D de MONAI y luego Deformable DETR preentrenado.
3. Reducción de falsos positivos: ResNet 3D pequeña frente a un modelo fundacional congelado.
4. Segmentación con nnU-Net ResEnc en LNDb.
5. Entrenar en LUNA16 y evaluar en LNDb, para medir la generalización a otro hospital.

Antes de usar pesos preentrenados hay que revisar su licencia y si vieron LUNA16, LIDC-IDRI o
LNDb. De lo contrario, la prueba podría estar contaminada.

## Detector de MONAI en la GTX 1650

Medido con `scripts/medir_detector.py` (RetinaNet con ResNet50, 20,9 M de parámetros, fp32,
torch 2.15 y MONAI 1.6.2). La GPU tiene unos 3 GB libres; lo que pasa de ahí, Windows lo
manda a la RAM compartida y se vuelve muy lento.

| Uso | Tamaño | Memoria | Tiempo |
|---|---|---|---|
| Inferencia | ventana 192x192x80 | 0,7 GB | ~100 s por estudio |
| Inferencia | ventana 256x256x128 | 1,6 GB | ~130 s por estudio |
| Inferencia | ventana 512x512x192 (la del bundle) | 9 GB | no cabe |
| Entrenamiento | parche 192x192x80, lote 1 | 3,9 GB | 8 s por paso, no cabe |
| Entrenamiento | parche 192x192x80, lote 2 | 7,6 GB | no cabe |

Conclusión: en este equipo se puede **evaluar** el detector preentrenado (unas 2,5 horas para
un fold de 89 estudios), pero **entrenarlo o ajustarlo** requiere una GPU alquilada de 16 GB o
más, como indica el bundle (lote 4 de 192x192x80). El modelo publicado se entrenó con los folds
1 a 9 de su partición, así que solo es válido evaluarlo en el fold 0.

### Resultado en el subconjunto 0 (89 estudios, ninguno visto en entrenamiento)

Comando: `python scripts\evaluar_detector.py` con ventana 192x192x80. FROC con la regla oficial
de LUNA16 (acierto si la distancia es menor que el radio, hallazgos excluidos ignorados,
100 detecciones por estudio).

| Falsos positivos por estudio | 0,125 | 0,25 | 0,5 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|---|---|
| Sensibilidad (89 estudios) | 0,616 | 0,679 | 0,750 | 0,759 | 0,804 | 0,804 | 0,821 |

- **CPM: 0,747**, con intervalo del 95 % de 0,667 a 0,838 (bootstrap por paciente). Con solo
  los 67 estudios que tienen nódulos da 0,746.
- Encontró 92 de los 112 nódulos con algún puntaje. Los que pierde son sobre todo pequeños:

| Diámetro | Nódulos | Encontrados | Con puntaje mayor que 0,5 |
|---|---|---|---|
| 3 a 6 mm | 40 | 27 | 24 |
| 6 a 10 mm | 43 | 38 | 37 |
| 10 a 20 mm | 27 | 25 | 24 |
| 20 a 40 mm | 2 | 2 | 2 |

**Verificación con el script oficial.** `scripts/comparar_script_oficial.py` pasa el script de
evaluación de LUNA16 (Python 2) a Python 3 con cambios mínimos (print, iteritems, lectura de CSV
y dos argumentos de matplotlib) y lo corre sobre las mismas detecciones. Coinciden los 92
aciertos, los 20 nódulos perdidos, los 909 falsos positivos y las siete sensibilidades, con
diferencias menores que 10⁻⁹. La primera comparación no coincidía en 1/8: el FROC propio daba
0,623 y el oficial 0,616. La causa era nuestra. Con 12 falsos positivos la sensibilidad sube de
0,616 a 0,670 en vertical, y el código unía solo los puntos altos de cada escalón, lo que
adelantaba esa subida. Se corrigió y el CPM pasó de 0,748 a 0,747.

Este CPM queda por debajo de los 0,84 a 0,88 que reportan los métodos actuales. No es una
comparación justa todavía: la ficha de MONAI no publica CPM, y aquí se usó una ventana de
192x192x80 en lugar de la de 512x512x192 del bundle, porque la GPU no da para más. La sensibilidad
se estanca en 0,82 desde 2 falsos positivos, así que el límite son los nódulos que nunca
detecta, no el umbral. El siguiente paso es repetir con la ventana del bundle en una GPU
alquilada para saber cuánto se debe a la ventana.
