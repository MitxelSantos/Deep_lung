# De la tesis a este proyecto

Revisión del código original (TensorFlow 2.8, 2022 y 2023) antes de rehacerlo en PyTorch: qué
se cambió, por qué y qué resultados se mantienen. Los modelos y los cubos de 2023 ya no
existen, así que cada cifra se comparó rehaciendo el experimento.

## Resumen

| | Tesis (2023) | Este proyecto |
|---|---|---|
| ResNet29 sin aumento | 84,3 % de exactitud | 84,0 %: se reproduce |
| ResNet29 con aumento | 97 % de exactitud | 90,4 % y AUC de 0,965 (el 97 % no se pudo reproducir) |
| Partición | Por cubo | Por paciente |
| Orientación del volumen | Se perdía al recortar las HU | Se conserva |
| Métrica de detección | No se calculó | FROC y CPM con la regla oficial de LUNA16 |

## 1. Orientación del volumen

Al recortar las HU se creaba una imagen nueva sin copiar su matriz de orientación. En los
estudios rotados o invertidos, el cubo se extraía de otro lugar.

| Conjunto | Nódulos | En estudios con otra orientación | A más de 8 mm del centro real |
|---|---|---|---|
| LUNA16 | 1186 | 24 | 24 |
| LNDb | 768 | 323 | 221 |

En 245 de 1954 nódulos (12,5 %), el cubo de 16 mm no quedaba sobre el nódulo aunque llevaba la
etiqueta «nódulo». Con la orientación correcta, en los estudios afectados de LNDb la intensidad
mediana en el centro pasa de -850 HU (aire) a -132 HU.

**Ahora:** `Volume` conserva la orientación y hay pruebas con volúmenes invertidos y rotados.

## 2. Partición por paciente

En la tesis la partición era por cubo. En una simulación de esa partición, cerca del 94 % de
los cubos de prueba eran de pacientes que también estaban en entrenamiento. En una de las
versiones con aumento, además, las copias rotadas se crearon antes de separar, así que el mismo
nódulo, girado, podía quedar a ambos lados.

Medido con la ResNet29 sin aumento (cinco folds, cubos con la orientación corregida), separar
por cubo **no** mejoró el resultado: AUC de 0,883 frente a 0,911 separando por paciente, y
exactitud de 81,1 % frente a 84,0 %. Con un nódulo por cubo, compartir paciente casi no cambió
la cifra. Lo que sí importa es en qué momento se aplica el aumento.

**Ahora:** partición por paciente, aumento de datos solo en entrenamiento y distinto en cada
época, y `assert_disjoint`, que falla si un paciente se repite.

## 3. El resultado con aumento

El 97 % se midió en 200 cubos que incluían rotaciones de un mismo nódulo, y no se pudo
reproducir. Sus 6 errores eran nódulos no detectados, no falsos positivos.

El 84,3 % sin aumento sí se reproduce: rehecho en PyTorch con partición por paciente, dio
84,0 %. El promedio esconde una diferencia grande: AUC de 0,954 en LUNA16 y de 0,771 en LNDb.

Con cubos de 24 mm y el aumento aplicado solo en entrenamiento, la misma red llegó a 90,4 % de
exactitud y AUC de 0,965 [0,957 a 0,973], separando por paciente. El aumento sí ayuda, siempre
que la prueba no incluya copias del mismo nódulo. En LUNA16 el AUC fue de 0,995, pero ahí los
negativos son candidatos al azar, en su mayoría fáciles. LNDb, con 0,795, sigue siendo el punto
débil.

## 4. Segmentación: Dice en lugar de exactitud por vóxel

El 95,59 % de la tesis es exactitud por vóxel. Los parches se elegían con más de 5 % de nódulo,
así que la exactitud por vóxel ronda el 95 % aunque se prediga solo fondo. Por eso se usará
Dice. Las máscaras de LUNA16 son cajas, no contornos.

## 5. Otros cambios

- El AUC se calcula con los puntajes continuos, no con las clases ya decididas.
- La intensidad se normaliza con límites fijos de HU, no por corte, para conservar la escala.
- Los no nódulos ya no llevan un diámetro de relleno de 3 mm: el campo queda vacío.
- Se agregó la curva FROC, la métrica habitual en detección, con la regla oficial de LUNA16.
