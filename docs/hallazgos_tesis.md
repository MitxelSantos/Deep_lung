# Hallazgos sobre la tesis

Revisión del código original (TensorFlow 2.8, 2022 y 2023) antes de rehacerlo. Los modelos y
los cubos originales ya no existen, así que las cifras no se pueden verificar directamente.

## 1. Se perdía la orientación del volumen

Al recortar las HU se creaba una imagen nueva sin copiar su matriz de orientación. En los
estudios rotados o invertidos, el cubo se extraía de otro lugar.

| Conjunto | Nódulos | En estudios con otra orientación | A más de 8 mm del centro real |
|---|---|---|---|
| LUNA16 | 1186 | 24 | 24 |
| LNDb | 768 | 323 | 221 |

En total, 245 de 1954 nódulos (12,5 %) quedaron fuera de un cubo de 16 mm, pero se usaron con
la etiqueta «nódulo». Con la orientación correcta, en los estudios afectados de LNDb la
intensidad mediana en el centro pasa de -850 HU (aire) a -132 HU.

**Corrección:** `Volume` conserva la orientación y hay pruebas con volúmenes invertidos y rotados.

## 2. Un mismo paciente estaba en entrenamiento y prueba

La partición era por cubo. En una simulación de esa partición, cerca del 94 % de los cubos de
prueba pertenecían a pacientes que también estaban en entrenamiento. En una de las versiones
con aumento, además, las copias rotadas se crearon antes de separar.

**Corrección:** partición por paciente y `assert_disjoint`, que falla si hay repetidos.

## 3. La cifra del 97 % tiene poco respaldo

Se midió en 200 cubos, que incluyen rotaciones de un mismo nódulo. Los 6 errores son nódulos no
detectados, no falsos positivos. Sin aumento, la misma red obtuvo 84,3 %.

## 4. La exactitud de segmentación no era informativa

El 95,59 % es exactitud por vóxel. Los parches se elegían con más de 5 % de nódulo, así que
predecir solo fondo ya da casi 95 %. Se usará Dice. Las máscaras de LUNA16 eran cajas, no
contornos.

## 5. Otros puntos

- El AUC se calculó con clases ya decididas. Ahora se usan los puntajes continuos.
- La intensidad se normalizaba por corte, lo que borra la escala HU. Ahora los límites son fijos.
- Los no nódulos tenían un diámetro de relleno de 3 mm. Ahora el diámetro queda vacío.
- Nunca se calculó la curva FROC, la métrica habitual en detección.
