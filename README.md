# Sistema de detección de martillo y pinzas (YOLOv8n)

Sistema de inferencia reproducible y ejecutable que detecta martillos y pinzas en imágenes. Toma el modelo YOLOv8n validado en la Actividad 3.3-3.4
y lo ejecuta fuera del notebook de entrenamiento: recibe una imagen o una carpeta, aplica el mismo preprocesamiento del entrenamiento, ejecuta la
detección y entrega una salida interpretable junto con la medición de rendimiento.

## ¿Qué problema resuelve?

Saca el modelo entrenado del botebook y lo vuelve reproducible para cualquier persona, solo necesita instalar las dependencias documentadas para acceder al modelo y obtenter detecciones sobre imagenes nuevas con un solo comando, sin tener que pasar por el entranamiento.

## Requisitos

**Software**
- Python 3.10 a 3.12
- Dependencias de requirements.txt (Ultralytics 8.4.225, PyTorch 2.15 CPU).

**Hardware**
- Basta con CPU; no es necesario GPU: el modelo (YOLOv8n, ~3 M de parámetros) corre
  cómodamente en CPU. Si hay GPU disponible, se usa con --device 0.

## Instalación (Ruta A: entorno Python reproducible)

```bash
# 1. Crear y activar un entorno virtual
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Ejecutar una demostración sobre las imágenes de ejemplo
python src/inference.py --input examples/
```

El modelo (models/modelo_final.pt) ya viene incluido en el paquete. No es
necesario entregar ni conservar la carpeta .venv/.

El modelo (models/modelo_final.pt) ya viene incluido, por lo que no es necesario entrenarlo ni descargarlo aparte. 
La carpeta .venv/ no se incluye a propósito: se regenera con pip install -r requirements.txt.

## Comando exacto para una demostración

```bash
# Carpeta completa de ejemplos (mide rendimiento sobre todas las imágenes)
python src/inference.py --input examples/

# Una sola imagen
python src/inference.py --input examples/img_030.jpg

# Ver todas las detecciones candidatas (umbral bajo)
python src/inference.py --input examples/ --conf 0.25
```

Ejecute los comandos desde la raíz del proyecto: --input se resuelve
desde el directorio actual. Las salidas se escriben en outputs/.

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

- La clase pinzas es más difícil que martillo (AP50 0.497 vs 0.790): el
  modelo puede omitir pinzas en escenas saturadas o confundirlas con martillo
  cerca del umbral.
- Entrenado con un dataset pequeño (38 imágenes); generaliza mejor con objetos
  centrados y bien iluminados sobre fondos simples.
- Solo detecta las dos clases definidas; cualquier otro objeto se ignora.
- Cajas rectas (sin rotación).

## Alternativa: Ruta B (Docker)

Ver Dockerfile. Es opcional; la Ruta A obtiene la misma calificación.

En Linux y PowerShell, el comando funciona tal cual. En CMD, cambia $(pwd) por %cd%

```bash
docker build -t vision-app .
docker run --rm -v "$(pwd)/outputs:/app/outputs" vision-app
```

## Estructura del proyecto

```
proyecto/
├── README.md              Este archivo
├── requirements.txt       Dependencias (Ruta A)
├── Dockerfile             Empaquetado opcional (Ruta B)
├── src/inference.py       Pipeline de inferencia
├── models/modelo_final.pt Pesos del modelo validado
├── config/config.yaml     Clases y umbrales
├── examples/              Imágenes de demostración
└── outputs/               Resultados (se generan al ejecutar)
```
