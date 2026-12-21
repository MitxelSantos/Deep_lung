# Reglas para datos clínicos

Este documento describe controles técnicos. No es asesoría jurídica ni reemplaza el aval del
comité de ética, la autorización de la institución o la revisión de Jurídica.

## Dónde se entrena

| Datos | Equipo personal o GPU alquilada | Equipo del hospital |
|---|---|---|
| Públicos (LUNA16, LNDb) | Sí | Sí |
| Clínicos, aunque estén anonimizados | **No** | Solo con aval |

El modelo se preentrena con datos públicos y sus pesos se llevan al hospital. El ajuste y la
evaluación con pacientes ocurren allí. El equipo del hospital necesitará una GPU adecuada.

## Requisitos antes de abrir un estudio

1. Aval ético y autorización escrita.
2. Revisión jurídica de la Ley 1581 de 2012, la Resolución 1995 de 1999 y la Resolución 8430
   de 1993.
3. Anonimización dentro del hospital: nombre, documento, fechas, número de estudio, UID, campos
   privados y texto escrito sobre la imagen.
4. Un código por paciente, sin relación con su documento. Si hay tabla de equivalencias, se
   queda en el hospital y fuera del proyecto. El código permite separar por paciente.
5. Etiquetas confirmadas por radiología.

## Qué controla el código

- `require_allowed` niega los datos clínicos sin referencia del aval o fuera de un equipo marcado
  con `DEEPLUNG_SITE=hospital`. Es una barrera contra descuidos, no contra alguien que quiera
  saltársela.
- `require_deidentified` rechaza un DICOM que conserve campos de riesgo.
- Los errores no muestran identificadores ni valores.

**No controla** los UID ni el texto escrito sobre la imagen. Eso requiere el protocolo de
anonimización y revisión humana. Todavía no existe un comando que lea DICOM.

## Pesos y resultados

Un modelo ajustado con pacientes puede retener información de ellos. Sus pesos, predicciones e
imágenes de ejemplo se tratan como datos clínicos: no salen del hospital ni se publican sin
autorización expresa. En los informes solo van resultados agregados.

## Evaluación clínica

Antes de ajustar el modelo se reserva un grupo de pacientes para la prueba final. Se reporta el
rendimiento antes y después del ajuste, con intervalos de confianza y por tamaño de nódulo y
equipo. El uso asistencial exigiría, además, validación prospectiva y revisión regulatoria.
