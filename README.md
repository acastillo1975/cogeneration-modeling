# cogeneration-modeling

Código fuente del modelamiento predictivo de potencia eléctrica cogenerada,
con LightGBM y análisis de interpretabilidad SHAP, desarrollado como parte de
una tesis doctoral en Energética (UNI).

## Contenido

- `COGENERACION_MODELADO.py` (`cogen_regimes_v4.py`) — pipeline de modelado que incluye:
  - **Block bootstrap** para intervalos de predicción con residuos autocorrelacionados
    (Künsch 1989; Politis & Romano 1994).
  - **Permutation importance** (Breiman 2001), más robusta que la importancia nativa
    de árboles ante variables de alta cardinalidad.
  - **SHAP** (Lundberg & Lee 2017) para descomposición aditiva e interpretación
    física de las predicciones.

## Uso

```bash
python COGENERACION_MODELADO.py COGENERACION.xlsx --no_monotonic
python COGENERACION_MODELADO.py COGENERACION.xlsx --no_monotonic --block_len 100
python COGENERACION_MODELADO.py COGENERACION.xlsx --no_monotonic --n_boot 1000 --n_perm 20
```

## Datos

Este repositorio contiene únicamente el código de análisis. Los datos operativos
del ingenio piloto utilizados en la tesis son confidenciales y no se incluyen.

## Contexto

Desarrollado en el marco de una tesis del Doctorado en Energética, Universidad
Nacional de Ingeniería (UNI), Perú.

## Requisitos

Ver `requirements.txt`.
