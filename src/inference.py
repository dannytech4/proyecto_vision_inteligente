#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
                Detector de martillo / pinzas (YOLOv8n)
------------------------------------------------------------------------

------------"Despliegue de un Modelo de Visión Inteligente".------------

Ejecucion del modelo validado en la Actividad 3.3-3.4 fuera del notebook de entrenamiento. Dada una imagen o una carpeta de imágenes:

  1. Carga el modelo validado (.pt).
  2. Valida la entrada y maneja rutas o archivos inválidos sin romperse.
  3. Aplica el mismo preprocesamiento del entrenamiento (letterbox a 640, normalización), que Ultralytics realiza de forma interna al predecir.
  4. Ejecuta la inferencia.
  5. Aplica el posprocesamiento (NMS con los umbrales configurados).
  6. Guarda una salida interpretable: imagen con cajas + archivo de resultados.
  7. Registra dispositivo, tiempo de inferencia por entrada y latencia mediana.

Uso básico:
    python src/inference.py --input examples/
    python src/inference.py --input examples/imagen.jpg --conf 0.5

Todos los parámetros tienen valores por defecto tomados de config/config.yaml, de modo que `python src/inference.py` ya funciona 
si existen el modelo y las imágenes de ejemplo.
"""

from __future__ import annotations
import argparse
import csv
import json
import logging
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
import yaml

# Ruta base
RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
CONFIG_POR_DEFECTO = RAIZ_PROYECTO / "config" / "config.yaml"

# Extensiones de imagen admitidas.
EXTENSIONES_VALIDAS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

registro = logging.getLogger("inferencia")

# Configuración y registro (logging)
def configurar_logging(carpeta_salida: Path, silencioso: bool) -> None:
    #Envía el registro a consola y a outputs/run.log con marca de tiempo
    carpeta_salida.mkdir(parents=True, exist_ok=True)
    archivo_log = carpeta_salida / "run.log"

    registro.setLevel(logging.INFO)
    registro.handlers.clear()

    formato = logging.Formatter( "%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S" )

    manejador_archivo = logging.FileHandler(archivo_log, encoding="utf-8")
    manejador_archivo.setFormatter(formato)
    registro.addHandler(manejador_archivo)

    if not silencioso:
        manejador_consola = logging.StreamHandler(sys.stdout)
        manejador_consola.setFormatter(formato)
        registro.addHandler(manejador_consola)

#Lee la configuración YAML; si no existe, usa valores por defecto
def cargar_config(ruta_config: Path) -> dict:
    configuracion = {
        "ruta_modelo": "models/modelo_final.pt",
        "clases": {0: "martillo", 1: "pinzas"},
        "imgsz": 640,
        "umbral_confianza": 0.775,  # punto de operación (máx. F1 en validación)
        "umbral_iou": 0.7,
        "dispositivo": "cpu",
    }
    if ruta_config.exists():
        with open(ruta_config, "r", encoding="utf-8") as archivo:
            archivo_cargado = yaml.safe_load(archivo) or {}
        configuracion.update(archivo_cargado)
    else:
        registro.warning(
            "No se encontró %s; se usan los valores por defecto.", ruta_config
        )
    return configuracion

# Validación de entradas
def reunir_imagenes(ruta_entrada: Path) -> list[Path]:
    # devuelve la lista de imágenes a procesar a partir de un archivo o carpeta.
    # nunca lanza una excepción cruda: si la ruta no sirve, devuelve lista vacía
    # y deja un mensaje claro en el registro.
    if not ruta_entrada.exists():
        registro.error("La ruta de entrada no existe: %s", ruta_entrada)
        return []

    if ruta_entrada.is_file():
        if ruta_entrada.suffix.lower() in EXTENSIONES_VALIDAS:
            return [ruta_entrada]
        registro.error(
            "El archivo no es una imagen admitida (%s): %s",
            ", ".join(sorted(EXTENSIONES_VALIDAS)),
            ruta_entrada,
        )
        return []

    # Es una carpeta: se toman las imágenes ordenadas por nombre
    imagenes = sorted(
        archivo for archivo in ruta_entrada.iterdir()
        if archivo.is_file() and archivo.suffix.lower() in EXTENSIONES_VALIDAS
    )
    if not imagenes:
        registro.error("La carpeta no contiene imágenes admitidas: %s", ruta_entrada)
    return imagenes

#verifica que el archivo pueda abrirse como imagen antes de inferir
def imagen_es_legible(ruta_imagen: Path) -> bool:
    try:
        from PIL import Image
        with Image.open(ruta_imagen) as img:
            img.verify()  # detecta archivos corruptos o truncados
        return True
    except Exception as error:  # noqa: BLE001 - se informa y se continúa
        registro.warning("Se omite imagen ilegible o corrupta (%s): %s", ruta_imagen.name, error)
        return False

# Carga el modelo YOLO validado y devuelve el objeto listo para predecir
def cargar_modelo(ruta_modelo: Path):
    if not ruta_modelo.exists():
        registro.error(
            "No se encontró el modelo en %s. Coloque el archivo de pesos "
            "(modelo_final.pt) en la carpeta models/ o indique --model.",
            ruta_modelo,
        )
        raise FileNotFoundError(ruta_modelo)

    try:
        from ultralytics import YOLO
    except ImportError as error:
        registro.error(
            "Ultralytics no está instalado. Ejecute: pip install -r requirements.txt"
        )
        raise error

    inicio = time.perf_counter()
    modelo = YOLO(str(ruta_modelo))
    registro.info(
        "Modelo cargado desde %s en %.2f s.", ruta_modelo.name, time.perf_counter() - inicio,)
    return modelo

#Ejecuta la inferencia sobre una imagen, la guarda anotada y devuelve un diccionario con las detecciones y el tiempo de inferencia.
def inferir_imagen(modelo, ruta_imagen: Path, config: dict, carpeta_salida: Path) -> dict:
    inicio = time.perf_counter()
    resultados = modelo.predict(
        source=str(ruta_imagen),
        imgsz=config["imgsz"],           # mismo tamaño de entrada del entrenamiento
        conf=config["umbral_confianza"], # posprocesamiento: umbral de confianza
        iou=config["umbral_iou"],        # posprocesamiento: NMS
        device=config["dispositivo"],
        verbose=False,
    )
    tiempo_inferencia = time.perf_counter() - inicio
    resultado = resultados[0]

    # Se guarda la imagen con las cajas dibujadas (salida interpretable).
    nombre_salida = carpeta_salida / f"det_{ruta_imagen.stem}.jpg"
    resultado.save(filename=str(nombre_salida))

    # Se extraen las detecciones en formato legible.
    clases = config["clases"]
    detecciones = []
    conteo_por_clase: dict[str, int] = {nombre: 0 for nombre in clases.values()}
    for caja in resultado.boxes:
        id_clase = int(caja.cls.item())
        nombre_clase = clases.get(id_clase, str(id_clase))
        confianza = float(caja.conf.item())
        x1, y1, x2, y2 = (round(v, 1) for v in caja.xyxy[0].tolist())
        detecciones.append({
            "clase": nombre_clase,
            "confianza": round(confianza, 4),
            "caja_xyxy": [x1, y1, x2, y2],
        })
        conteo_por_clase[nombre_clase] = conteo_por_clase.get(nombre_clase, 0) + 1

    # Resultado principal registrado
    if detecciones:
        resumen = ", ".join(
            f"{d['clase']} ({d['confianza']:.2f})" for d in detecciones
        )
    else:
        resumen = "sin detecciones"
    registro.info( "%-22s -> %-40s | %.1f ms", ruta_imagen.name, resumen, tiempo_inferencia * 1000,)

    return {
        "imagen": ruta_imagen.name,
        "n_detecciones": len(detecciones),
        "conteo_por_clase": conteo_por_clase,
        "detecciones": detecciones,
        "tiempo_inferencia_s": round(tiempo_inferencia, 4),
        "salida": nombre_salida.name,
    }

# Guardado de resultados y benchmark
def guardar_resultados(resultados_por_imagen: list[dict], carpeta_salida: Path) -> None:
    #Escribe resultados.json y resultados.csv con el detalle por imagen
    with open(carpeta_salida / "resultados.json", "w", encoding="utf-8") as archivo:
        json.dump(resultados_por_imagen, archivo, ensure_ascii=False, indent=2)

    with open(carpeta_salida / "resultados.csv", "w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["imagen", "n_detecciones", "martillo", "pinzas", "tiempo_inferencia_s", "salida"])
        for resultado_imagen in resultados_por_imagen:
            escritor.writerow([
                resultado_imagen["imagen"], resultado_imagen["n_detecciones"],
                resultado_imagen["conteo_por_clase"].get("martillo", 0),
                resultado_imagen["conteo_por_clase"].get("pinzas", 0),
                resultado_imagen["tiempo_inferencia_s"], resultado_imagen["salida"],
            ])


#Calcula y guarda las métricas de rendimiento sobre todas las entradas
def resumir_rendimiento(resultados_por_imagen: list[dict], config: dict,
                        carpeta_salida: Path) -> dict:
    tiempos = [resultado_imagen["tiempo_inferencia_s"] for resultado_imagen in resultados_por_imagen]
    # Se descarta la primera medición (incluye el calentamiento del modelo).
    tiempos_estables = tiempos[1:] if len(tiempos) > 1 else tiempos

    benchmark = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "dispositivo": config["dispositivo"],
        "n_entradas": len(resultados_por_imagen),
        "imgsz": config["imgsz"],
        "umbral_confianza": config["umbral_confianza"],
        "umbral_iou": config["umbral_iou"],
        "latencia_media_ms": round(statistics.mean(tiempos_estables) * 1000, 2),
        "latencia_mediana_ms": round(statistics.median(tiempos_estables) * 1000, 2),
        "latencia_min_ms": round(min(tiempos_estables) * 1000, 2),
        "latencia_max_ms": round(max(tiempos_estables) * 1000, 2),
        "imagenes_sin_deteccion": sum(1 for resultado_imagen in resultados_por_imagen if resultado_imagen["n_detecciones"] == 0),
    }
    if len(tiempos_estables) > 1:
        benchmark["latencia_desv_std_ms"] = round(
            statistics.stdev(tiempos_estables) * 1000, 2
        )

    with open(carpeta_salida / "benchmark.json", "w", encoding="utf-8") as archivo:
        json.dump(benchmark, archivo, ensure_ascii=False, indent=2)
    return benchmark

#Muestra una tabla breve con la medición de rendimiento
def imprimir_resumen(benchmark: dict) -> None:
    registro.info("-" * 52)
    registro.info("RESUMEN DE RENDIMIENTO")
    registro.info("  Dispositivo .............. %s", benchmark["dispositivo"])
    registro.info("  Entradas procesadas ...... %s", benchmark["n_entradas"])
    registro.info("  Latencia mediana ......... %.2f ms", benchmark["latencia_mediana_ms"])
    registro.info("  Latencia media ........... %.2f ms", benchmark["latencia_media_ms"])
    registro.info("  Rango (min-max) .......... %.2f - %.2f ms", benchmark["latencia_min_ms"], benchmark["latencia_max_ms"])
    registro.info("  Imágenes sin detección ... %s", benchmark["imagenes_sin_deteccion"])
    registro.info("-" * 52)

# Programa principal
def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inferencia de detección martillo/pinzas (YOLOv8n).",
    )
    parser.add_argument("--input", default="examples",     help="Imagen o carpeta de imágenes (por defecto: examples/).")
    parser.add_argument("--model", default=None,           help="Ruta a los pesos .pt (por defecto: el de config.yaml).")
    parser.add_argument("--config", default=str(CONFIG_POR_DEFECTO),        help="Archivo de configuración YAML.")
    parser.add_argument("--output", default=str(RAIZ_PROYECTO / "outputs"), help="Carpeta donde se guardan las salidas.")
    parser.add_argument("--conf", type=float, default=None,help="Umbral de confianza (sobrescribe el de config).")
    parser.add_argument("--iou", type=float, default=None, help="Umbral de IoU para NMS (sobrescribe el de config).")
    parser.add_argument("--device", default=None,          help="Dispositivo: cpu o 0 (GPU). Por defecto: el de config.")
    parser.add_argument("--quiet", action="store_true",    help="No imprime en consola (solo escribe run.log).")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = construir_parser().parse_args(argv)
    carpeta_salida = Path(args.output)
    configurar_logging(carpeta_salida, args.quiet)

    registro.info("martillo / pinzas (YOLOv8n)")
    registro.info("-" * 50)

    # 1. Configuración (con sobrescrituras de línea de comandos).
    config = cargar_config(Path(args.config))
    # Las claves de 'clases' pueden llegar como texto desde YAML; se normalizan a int.
    config["clases"] = {int(id_clase): nombre_clase for id_clase, nombre_clase in config["clases"].items()}
    if args.conf is not None:
        config["umbral_confianza"] = args.conf
    if args.iou is not None:
        config["umbral_iou"] = args.iou
    if args.device is not None:
        config["dispositivo"] = args.device

    ruta_modelo = Path(args.model) if args.model else RAIZ_PROYECTO / config["ruta_modelo"]
    registro.info("Dispositivo solicitado: %s | umbral conf: %.3f | imgsz: %d", config["dispositivo"], config["umbral_confianza"], config["imgsz"])

    # 2. Validación de la entrada.
    imagenes = reunir_imagenes(Path(args.input))
    if not imagenes:
        registro.error("No hay imágenes que procesar. Fin del programa.")
        return 1

    # 3. Carga del modelo (una sola vez).
    try:
        modelo = cargar_modelo(ruta_modelo)
    except (FileNotFoundError, ImportError):
        return 1

    # 4-7. Inferencia por imagen.
    resultados_por_imagen: list[dict] = []
    for ruta_imagen in imagenes:
        if not imagen_es_legible(ruta_imagen):
            continue
        try:
            resultados_por_imagen.append(
                inferir_imagen(modelo, ruta_imagen, config, carpeta_salida)
            )
        except Exception as error:  # noqa: BLE001 - se informa y se sigue
            registro.warning("Falló la inferencia en %s: %s", ruta_imagen.name, error)

    if not resultados_por_imagen:
        registro.error("Ninguna imagen pudo procesarse correctamente.")
        return 1

    # Guardado y medición de rendimiento.
    guardar_resultados(resultados_por_imagen, carpeta_salida)
    benchmark = resumir_rendimiento(resultados_por_imagen, config, carpeta_salida)
    imprimir_resumen(benchmark)
    registro.info("Salidas guardadas en: %s", carpeta_salida)
    return 0


if __name__ == "__main__":
    sys.exit(main())
