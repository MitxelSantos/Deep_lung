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

| Paso | Estado (diciembre de 2026) |
|---|---|
| 1. ResNet29 de la tesis en PyTorch, como referencia histórica | Hecho: AUC 0,965 por paciente |
| 2. RetinaNet 3D de MONAI y luego Deformable DETR preentrenado | RetinaNet evaluado y corregido (CPM 0,915); DETR pendiente de GPU |
| 3. Reducción de falsos positivos: ResNet 3D pequeña frente a un modelo fundacional congelado | La ResNet29 no ayuda, ni con negativos difíciles; falta probar un modelo preentrenado |
| 4. Segmentación con nnU-Net ResEnc en LNDb | Pendiente |
| 5. Entrenar en LUNA16 y evaluar en LNDb, para medir la generalización a otro hospital | Hecho con el detector publicado (CPM 0,447 corregido); falta con un detector propio |
| 6. Detector propio con LUNA16 y LNDb, y después afinado con el hospital | Código listo y probado (`deeplung.detection`); falta una GPU de 24 GB o más |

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

### Los nódulos perdidos no eran invisibles: sesgo de posición del modelo publicado

`scripts/analizar_perdidos.py` busca, para cada nódulo perdido, la detección más cercana. Los
20 perdidos tienen una detección a entre 1,02 y 1,73 radios del centro anotado, 13 de ellas con
puntaje de 0,9 o más. El detector los veía, pero los marcaba corridos y quedaban fuera del
radio por poco.

En los 112 nódulos la detección más cercana está corrida siempre hacia el mismo lado: a la
derecha y adelante en el 99 % de los casos y arriba en el 96 %, en promedio 1,9, 1,8 y 1,5 mm
(RAS). El desplazamiento crece con el tamaño de la caja (correlación de 0,76): cerca del 20 %
del tamaño en x e y y del 10 % en z. En un nódulo de 5 mm, con radio de 2,5 mm, eso basta para
fallar.

Se descartaron tres causas:

- **El remuestreo propio.** Un punto de posición conocida pasado por `Orientationd` y
  `Spacingd` del bundle y por `resample_ras` queda a menos de 0,3 mm del real en los dos casos.
- **Las ventanas de 192x192x80.** Con 256x256x128, en los 16 estudios de los perdidos, el
  desplazamiento medio no cambia (1,84, 1,73 y 1,60 mm frente a 1,89, 1,81 y 1,56). La
  ventana más grande recupera 4 de 40 nódulos por otras razones.
- **Algo propio del subconjunto de prueba.** En 30 estudios de los subconjuntos 1 a 9, con los
  que se entrenó el modelo, el sesgo es el mismo: 1,7, 2,0 y 1,4 mm.

Así que está en los pesos publicados. Es coherente con que MONAI reporte mAP con IoU de 0,10,
que tolera unos 2 mm; la regla de LUNA16 (distancia menor que el radio) no los tolera en
nódulos pequeños. No se sabe si viene de cómo se prepararon las cajas de entrenamiento o de
otra convención; lo que se midió es su efecto.

### Corrección calibrada en estudios de entrenamiento

`scripts/calibrar_desplazamiento.py` ajusta, por eje, desplazamiento = pendiente x tamaño de
caja + constante en los 30 estudios de calibración (elegidos al azar con semilla 0 entre los
subconjuntos 1 a 9, 50 nódulos) y lo resta a las detecciones del subconjunto 0. No usa ninguna
etiqueta de prueba, y el script se niega a correr si las dos corridas comparten estudios.

| Falsos positivos por estudio | 1/8 | 1/4 | 1/2 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|---|---|
| Sin corregir | 0,616 | 0,679 | 0,750 | 0,759 | 0,804 | 0,804 | 0,821 |
| Corregido | 0,795 | 0,866 | 0,884 | 0,911 | 0,964 | 0,991 | 0,991 |

- **CPM corregido: 0,915**, con IC 95 % de 0,860 a 0,964, frente a 0,747 sin corregir. Encuentra
  los 112 nódulos con algún puntaje (antes 92).
- El script oficial de LUNA16 da lo mismo: 112 aciertos, 0 perdidos y diferencias menores que
  10⁻⁹ en las siete sensibilidades.
- Es estable. Ajustada con solo 15 de los 30 estudios (20 mitades al azar), el CPM queda entre
  0,907 y 0,915. Un desplazamiento fijo, sin pendiente, ya da 0,907. Ajustada con el propio
  subconjunto 0, lo que no es válido y solo sirve de techo, también da 0,915: la calibración
  con estudios de entrenamiento no deja margen escondido.

**Límites.** Es un solo subconjunto (89 estudios), con la ventana de 192x192x80. Las cifras de
0,84 a 0,88 de la tabla de arriba usan otras particiones y otras reglas de acierto, así que no
se puede decir que este detector las supere. Lo que sí se puede decir es que, con la regla
oficial, casi todo lo que el modelo publicado parecía perder era un error de posición
corregible. La calibración debe repetirse para cada configuración (ventana, pesos), porque
mide el sesgo de esa combinación.

### Prueba externa en LNDb (236 estudios de otro hospital)

`scripts/detectar_lndb.py` corrió el mismo detector, con la misma ventana, en las 236 TC de
entrenamiento de LNDb (las de prueba no tienen anotaciones públicas), y `scripts/evaluar_lndb.py`
las evalúa con la regla de LUNA16. Esta no es la métrica oficial del reto LNDb. La referencia son
los nódulos de 3 mm o más, con el diámetro de la esfera equivalente al volumen anotado (768
nódulos). Los menores de 3 mm y los «no nódulos» se ignoran. LNDb tiene de 1 a 3 lectores por
estudio, así que también se reporta la variante con acuerdo de al menos dos (221 nódulos), más
cercana a LUNA16, que pide 3 de 4.

| Falsos positivos por estudio | 1/8 | 1/4 | 1/2 | 1 | 2 | 4 | 8 | CPM (IC 95 %) |
|---|---|---|---|---|---|---|---|---|
| Sin corregir | 0,104 | 0,155 | 0,227 | 0,287 | 0,341 | 0,366 | 0,388 | 0,267 (0,231 a 0,305) |
| Corregido | 0,224 | 0,284 | 0,362 | 0,444 | 0,525 | 0,611 | 0,678 | 0,447 (0,411 a 0,484) |
| Acuerdo >= 2, sin corregir | | | | | | | | 0,458 (0,398 a 0,519) |
| Acuerdo >= 2, corregido | | | | | | | | 0,710 (0,655 a 0,761) |

- **El sesgo se repite en otro hospital y con otros equipos:** 1,6, 1,5 y 1,2 mm (RAS), y
  también crece con la caja. Confirma que está en los pesos y no en LUNA16.
- **La corrección medida en LUNA16 lo elimina sin mirar ninguna etiqueta de LNDb:** el sesgo
  medio queda en 0,3, 0,1 y 0,0 mm, la distancia media al centro baja de 2,65 a 0,96 mm y los
  nódulos encontrados con algún puntaje pasan de 322 a 560 de 768 (de 141 a 211 de 221 con
  acuerdo >= 2).
- **Aun corregido, rinde bastante menos que en LUNA16** (0,447 frente a 0,915). Hay dos
  razones visibles. La primera: el 75 % de la referencia de LNDb son nódulos de 3 a 6 mm, muchos
  marcados por un solo radiólogo, y ahí encuentra 385 de 579, frente a 126 de 136 de 6 a 10 mm.
  La segunda: la sensibilidad sigue subiendo hasta 8 falsos positivos, así que muchos aciertos
  tienen puntajes bajos. Parte de esos «falsos positivos» pueden ser hallazgos que LNDb no
  anotó; no se revisaron uno por uno.
- Para comparar con el reto LNDb haría falta su métrica oficial y su conjunto de prueba, que
  no son públicos. Lo que esta prueba sí muestra es que la corrección se traslada a otro
  hospital y que el punto débil son los nódulos pequeños de un solo lector.

### La ResNet29 de la fase 1 como filtro de falsos positivos

`scripts/filtrar_resnet29.py` pasa cada detección (ya corregida) por la ResNet29 entrenada en
la fase 1 (`resnet29_patient_aug`, cubo de 24 mm) y combina los puntajes como
p = p_detector^(1 - w) x p_resnet^w. Cada estudio lo clasifica el modelo del fold que no vio a
ese paciente; el script reconstruye la partición y comprueba que coincide con la del
entrenamiento (1036 pacientes). El peso w se elige en los 30 estudios de calibración.

**Resultado: no ayuda, y no se aplica.** En la calibración el mejor peso es w = 0 (CPM de 0,991
con w = 0, 0,963 con 0,25 y 0,700 con 1). En prueba el CPM queda en 0,915.

Por qué no ayuda:

- Separa aciertos de falsos positivos un poco peor que el propio detector (AUC de 0,883 frente a
  0,899 en las 1339 detecciones del subconjunto 0), y bastante peor entre las detecciones con
  puntaje mayor que 0,5 (0,808 frente a 0,880), que son las que deciden el CPM.
- A la mitad de los falsos positivos les da más de 0,55. Se entrenó contra candidatos negativos
  de LUNA16 (`candidates_V2`) y «no nódulos» de LNDb, que son más fáciles que los errores de un
  detector moderno: vasos y cicatrices que parecen nódulos.
- La calibración está saturada (0,991), porque la corrección de posición se ajustó en esos
  mismos estudios, así que deja poco margen para elegir w. Solo como descripción, sin valor de
  elección: en prueba, w = 0,25 daría 0,925, dentro del intervalo de 0,915.

Para que sirva habría que reentrenarla con los falsos positivos del detector como negativos
(minería de negativos difíciles) en estudios de entrenamiento, y elegir w en estudios distintos
de los usados para la corrección. Eso es lo que hace el segundo intento.

### Segundo intento: la ResNet29 con negativos difíciles

- **Negativos:** el detector corrió en 100 estudios de entrenamiento (subconjuntos 1 a 9, semilla
  1), distintos de los 30 de calibración y del subconjunto 0. Dio 1555 detecciones y CPM de 0,768
  sin corregir. Con la corrección aplicada, las que quedan a más de 1,5 radios de todo nódulo y de
  todo hallazgo ignorado (y a más de 5 mm de estos) son 931 negativos difíciles en 99 estudios; 89
  tienen puntaje de 0,5 o más (`scripts/negativos_dificiles.py`). Cada cubo conserva al paciente
  de LUNA16, así que nunca cae en un fold distinto del de sus otros cubos.
- **Entrenamiento:** desde cero, con la misma receta y los 5 folds por paciente
  (`configs/resnet29_dificiles.yaml`). AUC de 0,953 (IC 0,946 a 0,962): 0,989 en LUNA16 y 0,817
  en LNDb. Fuera de su fold, descarta el 86 % de los negativos difíciles (puntaje medio 0,18).
- **Elección del peso:** en los 100 estudios, con la corrección fija medida en los otros 30. Así
  ninguno de los dos pasos se ajustó con las etiquetas donde se elige w. CPM según w: 0,963 con
  0, 0,961 con 0,25, 0,943 con 0,5, 0,919 con 0,75 y 0,810 con 1. **Se elige w = 0** y la prueba
  queda igual: 0,915 en el subconjunto 0 y 0,447 en LNDb (0,710 con acuerdo de 2 o más).

Por qué sigue sin ayudar, medido en esas 1555 detecciones:

| Detecciones | Aciertos | Falsos positivos | AUC del detector | AUC de la ResNet29 |
|---|---|---|---|---|
| Todas | 142 | 931 | 0,913 | **0,945** |
| Puntaje de 0,5 o más | 118 | 89 | **0,908** | 0,860 |
| Puntaje de 0,9 o más | 101 | 12 | **0,734** | 0,698 |

En el total la ResNet29 ya separa mejor que el detector: los negativos difíciles sí le
enseñaron a reconocer sus errores. Pero el CPM se decide entre las detecciones de puntaje alto, y
ahí sigue por debajo. Entre las 207 de puntaje 0,5 o más, un corte en 0,5 de la ResNet29
quitaría 60 de los 89 falsos positivos y también 10 de los 118 nódulos. Perder el 8 % de la
sensibilidad cuesta más en el CPM que lo que se gana en falsos positivos.

Conclusión: el límite ya no son los negativos fáciles. Una red 3D pequeña entrenada desde cero
con cubos de 24 mm no le gana al detector donde importa. No vale la pena insistir con la
ResNet29. Los caminos razonables son un modelo preentrenado (paso 3 del plan) o el detector
propio, que aprende de sus errores en el mismo entrenamiento.
