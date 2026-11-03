# Validación de correcciones

220 pruebas. El almacén local y el S3 (`S3RawStore`, antes `MinioRawStore`) validan origen y sufijos; el local bloquea escapes mediante enlaces simbólicos. Se conservan identificadores arXiv normalizados y sufijos compuestos como .consolidado.xml.

Ejecutar `PYTHONPATH=src python -m pytest -q` con las dependencias de desarrollo. Se utilizaron los dobles de servicios y muestras locales de las suites; sin inferencia ni APIs de pago.

## Revisión 2026-09-09

223 pruebas superadas. nDCG cuenta una sola vez cada documento relevante y RRF una sola vez cada documento por ranking, preservando el rango original y el refuerzo entre rankings distintos. Tres pruebas de regresión cubren duplicados y la normalización de nDCG. Ruff pasa en los archivos modificados.
