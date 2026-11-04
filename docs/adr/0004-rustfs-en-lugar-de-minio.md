# ADR 0004 — RustFS en lugar de MinIO como S3 del stack

- **Estado**: aceptada (enmienda el [ADR 0003](0003-almacenamiento-hibrido.md))
- **Fecha**: 2026-11-03

## Contexto

El almacén S3 de los crudos (ADR 0003) se levantaba en compose con
`minio/minio:latest`, y MinIO ya no se puede descargar: el repositorio
`github.com/minio/minio` está archivado, Docker Hub responde 404 para
`minio/minio` y `minio/mc`, y `quay.io/minio/minio` no admite descargas
anónimas. El siguiente `docker compose up` desde cero fallaba al bajar la
imagen. La aplicación solo necesita un S3 compatible: `MinioRawStore` habla S3
con boto3 y no usa nada propio de MinIO.

## Decisión

Usar **RustFS** (`rustfs/rustfs:1.0.4`, Apache-2.0) como servicio `rustfs`:

- API S3 compatible con lo que usa la aplicación: bucket, objetos (también con
  claves no ASCII), metadatos, listados y URL firmadas con boto3, y rechazo de
  una clave incorrecta. `MinioRawStore` funciona contra él sin cambios, con
  direccionamiento por ruta (`http://rustfs:9000/<bucket>/<clave>`).
- Es lo más parecido a MinIO: los mismos puertos (9000 para S3, 9001 para la
  consola web, en `/rustfs/console/`), un solo proceso y un solo volumen
  (`/data`), credenciales por variables de entorno y sondas `/health` y
  `/health/ready` (y las `/minio/health/*` de MinIO).
- La imagen trae `curl`: el healthcheck consulta `/health/ready` y la API
  espera a `service_healthy`, como con Postgres y Redis (y el worker, desde que
  el backend S3 se puede activar en el `.env`: es quien escribe los crudos).
- Versión fijada (`1.0.4`, no `latest`); se actualiza a mano, como el resto de
  servicios de datos.

## Alternativas consideradas

- **SeaweedFS** (`chrislusf/seaweedfs`, Apache-2.0, activo): válido, pero más
  distinto de MinIO. Su S3 es una pasarela sobre varios componentes (master,
  volume y filer; `weed server -s3` los junta en un proceso), con puertos y
  configuración propios: cambia más piezas del stack para el mismo resultado.
- **Seguir con MinIO** compilándolo desde el código archivado o con una imagen
  antigua de quay.io (que exige autenticación): sin parches de seguridad y sin
  una forma reproducible de obtenerla.

## Consecuencias

- Los nombres de la aplicación no cambiaron con este ADR: `NORMARAG_MINIO_*`,
  `NORMARAG_RAW_STORE_BACKEND=minio` y `MinioRawStore` servían ya para
  cualquier S3 compatible, y renombrarlos a algo neutro quedó como posible
  mejora. **Hecho el 2026-11-03**: los ajustes son `s3_*` (variables
  `NORMARAG_S3_*`), el backend es `s3` y la clase, `S3RawStore`, sin romper lo
  anterior. Las `NORMARAG_MINIO_*` siguen valiendo como alias (si están las dos
  en la misma fuente, manda la nueva, y si difieren en el entorno, el log lo
  dice; entre el entorno y el `.env`, el entorno, como siempre); `minio` se
  acepta como `s3`, con un aviso en el log una vez por proceso;
  `Settings(minio_*=...)` sigue funcionando, con un
  `DeprecationWarning` (con `extra="ignore"`, dejar de reconocerlo no daría
  error: se ignoraría y el almacén usaría el bucket por defecto), y
  `MinioRawStore` es un alias obsoleto de `S3RawStore` (la misma clase).
  Compose pasa a api, worker y scheduler los nombres nuevos y, del `.env`, el
  backend (`local` si no se define) y el bucket (`NORMARAG_S3_BUCKET`, o
  `NORMARAG_MINIO_BUCKET` si falta); antes no les llegaba ninguno de los dos y
  el backend S3 no se podía activar en el stack sin tocar `compose.yaml`.
  **Seguimiento (2026-11-04)**: la app avisa en el log, una vez por proceso y
  sin valores, de cada `NORMARAG_MINIO_*` que se use sin su `NORMARAG_S3_*`
  (en el entorno, o en el `.env` sin la nueva en ningún sitio); hasta
  entonces nada avisaba cuando solo se usaban los nombres antiguos y los alias
  no se podían retirar con garantías. El grupo `s3` (boto3) entra en el
  `EXTRAS` por defecto de la imagen (`Dockerfile`, `IMAGE_EXTRAS` en
  `compose.yaml`): boto3 ya estaba en ella como dependencia de litellm, y una
  dependencia de la imagen se declara; `api/extras.py` lo exige con
  `NORMARAG_RAW_STORE_BACKEND=s3`, como al resto de grupos. **Hecho el
  2026-11-04**: `s3` también en el `build-args` de `docker.yml` (la imagen de
  GHCR) y en la imagen con OCR de `ci.yml`, los dos sitios donde los workflows
  fijan el `EXTRAS` explícitamente. **Pendiente**: retirar los alias
  `NORMARAG_MINIO_*`, `minio` y `MinioRawStore` en una versión posterior,
  cuando ningún despliegue avise.
- Las variables de compose pasan a `RUSTFS_ACCESS_KEY` y `RUSTFS_SECRET_KEY`
  (las que genera `make secrets`), con `MINIO_ROOT_USER` y
  `MINIO_ROOT_PASSWORD` como respaldo: un `.env` anterior sigue valiendo (el
  usuario, si falta en los dos, es `normarag`, como antes). Sin ninguna de las
  dos claves, compose la pasa vacía: el entrypoint de RustFS sale con error
  («RUSTFS_SECRET_KEY must not be empty»), el healthcheck no pasa y la API y el
  worker, que esperan a que esté sano, no arrancan. La clave por defecto de la
  imagen (`rustfsadmin`) solo se usaría si la variable no existiera, y compose
  siempre la pasa. No se usa `${VAR:?}` dentro del valor por defecto porque
  Compose 2.38 (el de los runners de GitHub) lo evalúa aunque el nombre nuevo
  esté definido, y `docker compose config` fallaba con solo los nombres
  nuevos; el CI valida `compose.yaml` con ese Compose en los casos de nombres
  nuevos, antiguos, ambos y ninguno, y el backend y el bucket que reciben api,
  worker y scheduler. RustFS lee la clave en cada arranque: rotarla es
  cambiar el `.env` y ejecutar `make rotate-secrets`, que recrea con
  `docker compose up -d` los servicios afectados.
- RustFS no lee el formato en disco de MinIO: usa un volumen nuevo
  (`rustfs-data`) y el antiguo (`normarag_minio-data`) queda sin uso. El stack
  no activaba el backend S3 (hasta el 2026-11-03 los contenedores no recibían
  `NORMARAG_RAW_STORE_BACKEND`), así que ese volumen no suele guardar nada de
  la aplicación; se borra a mano (`docker volume rm normarag_minio-data`). Si
  guardara objetos que conservar, hay que sacarlos por S3 con un MinIO que aún
  funcione antes de borrarlo.
- Un stack ya levantado con MinIO necesita una vez `docker compose up -d
  --remove-orphans`: sin eso, el contenedor `minio` sigue ocupando los puertos
  9000/9001 y `rustfs` no arranca. Lo mismo en el VPS al actualizar su
  `compose.yaml`, que el despliegue no copia.
