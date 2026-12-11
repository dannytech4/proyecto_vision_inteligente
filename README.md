# Sistema de detección de martillo y pinzas (YOLOv8n)

Sistema de inferencia reproducible y ejecutable que detecta martillos y pinzas en imágenes. Toma el modelo YOLOv8n validado en la Actividad 3.3-3.4
y lo ejecuta fuera del notebook de entrenamiento: recibe una imagen o una carpeta, aplica el mismo preprocesamiento del entrenamiento, ejecuta la
detección y entrega una salida interpretable junto con la medición de rendimiento.

## ¿Qué problema resuelve?

Saca el modelo entrenado del notebook y lo vuelve reproducible para cualquier persona: basta con construir el contenedor (o instalar las dependencias documentadas) para obtener detecciones sobre imágenes nuevas con un solo comando, sin pasar por el entrenamiento.

## Requisitos

**Software**
- Docker (Ruta B).
- Solo para la Ruta A: Python 3.10 a 3.12 y las dependencias de requirements.txt (Ultralytics 8.4.225, PyTorch 2.15 CPU).

**Hardware**
- Basta con CPU; no es necesario GPU: el modelo (YOLOv8n, ~3 M de parámetros) corre
  cómodamente en CPU. Si hay GPU disponible, se usa con --device 0 (solo con la Ruta A).

## Instalación y ejecución (Ruta B: contenedor Docker)

```bash
# 1. Construir la imagen (instala las dependencias de requirements.txt)
docker build -t vision-app .

# 2. Ejecutar la demostración sobre las imágenes de ejemplo
docker run --rm -v "$(pwd)/outputs:/app/outputs" vision-app
```

El segundo comando monta outputs/ para recuperar las imágenes anotadas y los resultados.
En Linux y PowerShell, el comando funciona tal cual. En CMD, cambia $(pwd) por %cd%

El modelo (models/modelo_final.pt) ya viene incluido en la imagen, por lo que no es
necesario entrenarlo ni descargarlo aparte.

## Comando exacto para una demostración

```bash
# Carpeta completa de ejemplos (comando por defecto del contenedor)
docker run --rm -v "$(pwd)/outputs:/app/outputs" vision-app

# Una sola imagen
docker run --rm -v "$(pwd)/outputs:/app/outputs" vision-app --input examples/img_030.jpg

# Ver todas las detecciones candidatas (umbral bajo)
docker run --rm -v "$(pwd)/outputs:/app/outputs" vision-app --input examples/ --conf 0.25
```

Los argumentos que siguen a vision-app se pasan directamente a src/inference.py.
Ejecute los comandos desde la raíz del proyecto. Las salidas se escriben en outputs/.

## Alternativa: Ruta A (entorno Python)

Si no se dispone de Docker, el mismo sistema se ejecuta en un entorno virtual.

### Linux / macOS

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/inference.py --input examples/
```

### Windows (PowerShell)

Requisito: Python 3.10, 3.11 o 3.12 instalado (64 bits, marcando
**Add python.exe to PATH** durante la instalación). Para ver qué versiones
tiene instaladas: `py --list`.

```powershell
# 1. Crear y activar el entorno con una versión compatible (ej. 3.11)
py -3.11 -m venv .venv          # o py -3.10 / py -3.12
.\.venv\Scripts\Activate.ps1
python --version                 # debe mostrar 3.10, 3.11 o 3.12

# 2. Instalar dependencias
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Ejecutar la demostración
python src/inference.py --input examples/
```

Si la activación falla con "la ejecución de scripts está deshabilitada", ejecute
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` y vuelva a activar.

La carpeta .venv/ no se incluye a propósito: se regenera con pip install -r requirements.txt.

## Formato de entrada y de salida

Entrada
- **Una imagen** (.jpg, .jpeg, .png, .bmp, .webp) o una carpeta con varias. Las rutas o archivos inválidos se informan y se omiten sin detener la ejecución.

Salida (en outputs/)
- **det_<nombre>.jpg:** imagen con las cajas, la clase y la confianza (un color por clase).
- **resultados.json:** detalle por imagen (clase, confianza y caja xyxy).
- **resultados.csv:** resumen tabular (conteo por clase, tiempo por imagen).
- **benchmark.json:** dispositivo, latencia media/mediana/mín./máx.
- **run.log:** registro de la ejecución con marcas de tiempo.

## Opciones principales

| Opción      | Por defecto               | Descripción                                 |
|-------------|---------------------------|---------------------------------------------|
| --input   | examples/               | Imagen o carpeta de entrada.                |
| --model   | models/modelo_final.pt  | Ruta a los pesos.                           |
| --conf    | 0.775                   | Umbral de confianza (punto de operación).   |
| --iou     | 0.7                     | Umbral de IoU para NMS.                     |
| --device  | cpu                     | cpu o 0 (GPU).                          |
| --output  | outputs/                | Carpeta de salida.                          |
| --config  | config/config.yaml      | Archivo de configuración YAML.              |
| --quiet   | desactivado               | Solo escribe en run.log.                  |

## Punto de operación

El umbral por defecto (0.775) es el que maximizó la métrica F1 en el conjunto
de validación. Con él el sistema prioriza la precisión (pocos falsos positivos).
Para inspeccionar todas las detecciones posibles use un umbral menor
(--conf 0.25).

## Limitaciones conocidas

- La clase pinzas es más difícil que martillo en el conjunto de prueba (AP50 0.497 vs 0.790):
  el modelo puede omitir pinzas en escenas saturadas o de subtipos poco representados
  (p. ej. pinzas de bomba).
- Cuando duda, tiende a clasificar los martillos como pinzas; si la confianza queda bajo
  el umbral, el martillo se queda sin detectar.
- Entrenado con un dataset pequeño (38 imágenes); generaliza mejor con objetos centrados
  y bien iluminados sobre fondos similares a los del entrenamiento. Con fotos de catálogo
  sobre fondo blanco el desempeño baja notablemente.
- Solo detecta las dos clases definidas; cualquier otro objeto se ignora.
- Cajas rectas (sin rotación).

## Estructura del proyecto

```
proyecto/
├── README.md              Este archivo
├── Dockerfile             Empaquetado en contenedor (Ruta B)
├── requirements.txt       Dependencias (usadas por el Dockerfile y por la Ruta A)
├── src/inference.py       Pipeline de inferencia
├── models/modelo_final.pt Pesos del modelo validado
├── config/config.yaml     Clases y umbrales
├── examples/              Imágenes de demostración
├── outputs/               Resultados (se generan al ejecutar)
└── evidencias/            run.log y benchmark.json de la ejecución con Docker
```
