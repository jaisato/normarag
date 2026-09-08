# Validación de correcciones

220 pruebas. El almacén local y MinIO validan origen y sufijos; el local bloquea escapes mediante enlaces simbólicos. Se conservan identificadores arXiv normalizados y sufijos compuestos como .consolidado.xml.

Ejecutar `PYTHONPATH=src python -m pytest -q` con las dependencias de desarrollo. Se utilizaron los dobles de servicios y muestras locales de las suites; sin inferencia ni APIs de pago.
