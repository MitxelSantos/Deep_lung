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
con aumento, además, las copias rotadas se crearon antes de separar: el mismo nódulo, girado,
quedaba a ambos lados.

Al medirlo con la ResNet29 sin aumento (cinco folds, cubos corregidos), separar por cubo **no**
mejoró el resultado: AUC de 0,883 frente a 0,911 separando por paciente, y exactitud de 81,1 %
frente a 84,0 %. Con un nódulo por cubo, compartir paciente aportó poco. El riesgo real estaba
en las copias rotadas del mismo nódulo.

**Corrección:** partición por paciente, aumento de datos solo en entrenamiento y en cada época,
y `assert_disjoint`, que falla si hay repetidos.

## 3. La cifra del 97 % tiene poco respaldo

Se midió en 200 cubos, que incluyen rotaciones de un mismo nódulo. Los 6 errores son nódulos no
detectados, no falsos positivos. Sin aumento, la misma red obtuvo 84,3 %.

Ese 84,3 % sí resultó creíble: rehecho en PyTorch, con partición por paciente, dio 84,0 %. Pero
el promedio oculta una diferencia grande: AUC de 0,954 en LUNA16 y de 0,771 en LNDb.

Con cubos de 24 mm y aumento aplicado bien (solo en entrenamiento, distinto en cada época), la
misma red llegó a 90,4 % de exactitud y AUC de 0,965 [0,957 a 0,973], separando por paciente.
El aumento sí ayuda; lo que no vale es medirlo sobre copias del mismo nódulo. En LUNA16 el AUC
fue de 0,995, pero ahí los negativos son candidatos al azar, en su mayoría fáciles. LNDb, con
0,795, sigue siendo el punto débil.

## 4. La exactitud de segmentación no era informativa

El 95,59 % es exactitud por vóxel. Los parches se elegían con más de 5 % de nódulo, así que
predecir solo fondo ya da casi 95 %. Se usará Dice. Las máscaras de LUNA16 eran cajas, no
contornos.

## 5. Otros puntos

- El AUC se calculó con clases ya decididas. Ahora se usan los puntajes continuos.
- La intensidad se normalizaba por corte, lo que borra la escala HU. Ahora los límites son fijos.
- Los no nódulos tenían un diámetro de relleno de 3 mm. Ahora el diámetro queda vacío.
- Nunca se calculó la curva FROC, la métrica habitual en detección.
