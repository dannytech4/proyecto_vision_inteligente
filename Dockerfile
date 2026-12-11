# Ruta B (opcional) — Empaquetado del sistema de inferencia en un contenedor.
# Elegir la Ruta A o la Ruta B no modifica la calificación máxima posible.
#
#   docker build -t vision-app .
#   docker run --rm -v "$(pwd)/outputs:/app/outputs" vision-app
#
# El segundo comando monta outputs/ para recuperar las imágenes anotadas.

FROM python:3.11-slim

# Dependencias de sistema que OpenCV (dependencia de Ultralytics) necesita.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Se instalan primero las dependencias para aprovechar la caché de capas.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Se copia el resto del proyecto (código, modelo, config, ejemplos).
COPY . .

# Comando por defecto: inferencia sobre las imágenes de ejemplo.
ENTRYPOINT ["python", "src/inference.py"]
CMD ["--input", "examples/"]
