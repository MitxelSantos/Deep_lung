# Imagen de deep-lung: la misma para la GTX 1650 local, una GPU alquilada o solo CPU.
#
# Con GPU (CUDA 13.2, la que exige MONAI 1.6.2 con torch 2.15.0):
#   docker build -t deeplung .
# Solo CPU (integración continua o un equipo sin GPU):
#   docker build -t deeplung:cpu --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu .
#
# Las ruedas de torch con CUDA traen sus propias bibliotecas, así que basta una imagen de
# Python. Para usar la GPU, el anfitrión necesita el controlador de NVIDIA y el
# NVIDIA Container Toolkit (Docker Desktop con WSL 2 ya lo incluye).
#
# Los datos nunca entran en la imagen: se montan al correr (ver docker-compose.yml).

FROM python:3.14.4-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cu132

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DEBIAN_FRONTEND=noninteractive

# Fuente con tildes para las etiquetas del visor (panel._font la busca por nombre)
RUN apt-get update \
    && apt-get install -y --no-install-recommends fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

# Usuario sin privilegios: los archivos que escriba en outputs/ no quedan como root
RUN useradd --create-home --uid 1000 deeplung
WORKDIR /app

# Primero las dependencias, para que Docker reutilice esta capa si solo cambia el código
COPY requirements/constraints.txt requirements/constraints.txt
RUN pip install torch==2.15.0 torchvision==0.29.2 --index-url ${TORCH_INDEX}

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install -c requirements/constraints.txt -e ".[train,panel,dev,tracking,nodo]"

COPY app ./app
COPY scripts ./scripts
COPY configs ./configs
COPY tests ./tests
COPY .streamlit ./.streamlit

RUN mkdir -p outputs data && chown deeplung:deeplung outputs data
USER deeplung

# Por defecto corre las pruebas, que no necesitan datos
CMD ["pytest", "-q", "-p", "no:cacheprovider"]
