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
