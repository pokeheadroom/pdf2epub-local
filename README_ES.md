<div align="center">
  <img src="docs/assets/icon.svg" width="112" alt="Logo de pdf2epub-local" />
  <h1>pdf2epub-local</h1>
  <p><b>Conversor local y sin conexión de PDF y libros fotografiados a EPUB3.<br/>Extracción vectorial sin pérdidas para PDF digitales, <code>GLM-OCR Q8_0</code> (MIT) local por defecto para fotos y escaneos difíciles, cero nube, cero AGPL.</b></p>
  <p><a href="README.md">English</a> · <b>Español</b> · <a href="README_PT.md">Português</a> · <a href="README_FR.md">Français</a></p>
  <p>
    <a href="https://github.com/pokeheadroom/pdf2epub-local/releases/tag/v2.12.1"><img alt="Versión" src="https://img.shields.io/badge/versi%C3%B3n-v2.12.1-10b981?style=flat-square" /></a>
    <a href="LICENSE"><img alt="Licencia" src="https://img.shields.io/badge/licencia-MIT-3b82f6?style=flat-square" /></a>
    <img alt="Python" src="https://img.shields.io/badge/python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white" />
    <img alt="Plataforma" src="https://img.shields.io/badge/plataforma-Windows%20%7C%20Linux%20%7C%20macOS-475569?style=flat-square" />
    <img alt="EPUBCheck" src="https://img.shields.io/badge/EPUBCheck%205.4.0-0E%20%2F%200W-10b981?style=flat-square" />
    <img alt="Local" src="https://img.shields.io/badge/nube-ninguna%20%28100%25%20local%29-0f172a?style=flat-square" />
  </p>
</div>

> **Garantía principal:** Todo corre **100% en local** (bucle cerrado `127.0.0.1` para la GUI y el servidor opcional `llama.cpp`). No se incluyen pesos (`.onnx` / `.gguf`) ni libros con derechos de autor en los binarios ni en el repositorio. Las consultas a Wikidata CC0 (`--verify-entities`) y Open Library / Google Books (`enrich`) son estrictamente opcionales.

---

## Características

- **Enrutamiento inteligente (`--ocr-engine auto`):** Extracción vectorial sin pérdidas para PDF digitales, consenso clásico `Tesseract 5` + `RapidOCR` (`Latin PP-OCRv5` ONNX) en CPU y **`GLM-OCR Q8_0` (1.37 GB, MIT)** como motor local **predeterminado** para carpetas de fotos o páginas poco legibles — manteniendo **`PaddleOCR-VL-1.6` (1.73 GB, Apache-2.0)** como alternativa opcional sobre el mismo servidor `llama.cpp`.
- **Aviso de recomendación en modo `auto` (GUI y CLI):** Si detecta fotos de páginas, bajo texto incrustado o baja legibilidad, la app recomienda activar o descargar **`GLM-OCR Q8_0`** antes de conformarse con OCR clásico degradado.
- **Protección contra bucles y notas al pie:** Convierte superíndices LaTeX/HTML (`\(^{35}\)`, `<sup>12</sup>`), enlaza llamadas numéricas simples de `GLM-OCR` (`confusión.21`, `gobierno". 35`, `[57]`), separa notas fusionadas en una línea, detecta bucles de repetición y aplica respaldo no autorregresivo.
- **GUI de escritorio e inspector Onion Skin:** Interfaz `pywebview` con cola por lotes (`+ Add Image Folder`), comprobación previa sin OCR (`Pre-flight`), comparación **Onion Skin / Cortina / Lado a Lado** sincronizada y gestor de modelos multimirror con importación manual + SHA-256.
- **Diseño editorial y auditoría:** Separación de figuras `PP-DocLayoutV3`, unión de panorámicas sin halos, enderezado de lomos, encabezados Title-Case, auditoría de letras espaciadas (`audit`), diccionarios por género y validación **W3C EPUBCheck `5.4.0`**.

---

## Vista de la interfaz y uso rápido

<p align="center">
  <img src="docs/assets/ui-queue-v2.png" width="900" alt="Interfaz de escritorio pdf2epub-local v2.0.0 con aviso de recomendación GLM-OCR y estado EPUBCheck PASS" />
</p>

1. **Carga tus fuentes:** Usa **`+ Add PDF Files`**, **`+ Add PDF Folder`** o **`+ Add Image Folder`** (marca **Recursive** si hay subcarpetas).
2. **Elige preajuste y motor:** Deja **`Engine`** en **`auto (GLM-OCR recommended)`**. Los PDF digitales evitan OCR automáticamente; las fotos o escaneos difíciles muestran el aviso ámbar de **`GLM-OCR`** (y un diálogo previo si aún no está descargado).
3. **Inspecciona y valida:** Usa **`Pre-flight`** antes de convertir, **`Inspect`** para comparar capas con **Onion Skin / Lado a Lado** y **`Audit`** junto con **EPUBCheck `5.4.0`**.

<p align="center">
  <img src="docs/assets/ui-modal-v2.png" width="900" alt="Diálogo de recomendación automática de GLM-OCR en modo auto antes de iniciar una carpeta de fotos" />
</p>

---

## Hojas de benchmark y resultados verificados

<p align="center">
  <img src="docs/assets/bench-photographed-book.svg" width="900" alt="Comparativa de libro fotografiado: Classic OCR vs PaddleOCR-VL-1.6 vs GLM-OCR Q8_0" />
</p>

### Libro fotografiado completo (139 fotos conservadas)

| Motor | Tiempo total (prom./p.) | Bucles | Páginas `> 6s` | Notas / Enlazadas | Capítulos | Tamaño EPUB | Auditoría | EPUBCheck `5.4.0` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Clásico `v1.0.2` (Tesseract + RapidOCR) | `515.0s` (`3.71s/p`) | — | — | `48 / 4` (`8.3%`) | `7` | `0.40 MB` | `OK (0/0)` | **PASS (0E / 0W)** |
| `PaddleOCR-VL-1.6` *(prototipo crudo)* | `383.3s` (`2.76s/p`) | `3 / 139` | `3` | `38 / 35` (`92.1%`) | `8` | `0.30 MB` | `OK (0/0)` | **PASS (0E / 0W)** |
| **`GLM-OCR Q8_0` (`v2.0.0` por defecto)** | **`382.4s` (`2.75s/p`)** | **`0 / 139`** | **`0`** | **`75 / 57` (`76.0%`, 0 FP)** | **`8`** | **`0.30 MB`** | **`OK (0/0)`** | **PASS (0E / 0W)** |

<p align="center">
  <img src="docs/assets/bench-corpus-sheet.svg" width="900" alt="Hoja de verificación en 5 libros reales" />
</p>

> **Nota sobre casos borde:** Los apuntes matemáticos manuscritos al final de libros fotografiados pueden presentar pequeñas imprecisiones en fórmulas con `GLM-OCR`, manteniendo coherencia en el texto y cero bucles. La selección híbrida automática por puntuación de coherencia queda prevista para una versión posterior.

---

## Los 4 idiomas mejor soportados

| Idioma | Guía | Tesseract (`tessdata_fast`) | `RapidOCR` (`Latin PP-OCRv5`) | `GLM-OCR` / `PaddleOCR-VL-1.6` | Notas |
| --- | :---: | :---: | :---: | :---: | --- |
| **English** | [`README.md`](README.md) | Incluido (`eng`) | Soportado | Soportado | Idioma base de CLI/GUI y pies mixtos |
| **Español** | `README_ES.md` | Incluido (`spa`) | Soportado | Soportado | Soporte principal incl. diccionario `es_50k.txt` y reparación de tildes |
| **Português** | [`README_PT.md`](README_PT.md) | `por.traineddata` | Soportado | Soportado | Diacríticos y puntuación romance |
| **Français** | [`README_FR.md`](README_FR.md) | `fra.traineddata` | Soportado | Soportado | Diacríticos y comillas angulares (`« »`) |

---

## Instalación

### Instalador con asistente en Windows (recomendado)
1. Descarga y ejecuta **`pdf2epub-local-Setup-v2.12.1-win-x64.exe`** desde [Releases](https://github.com/pokeheadroom/pdf2epub-local/releases/tag/v2.12.1) (sin permisos de administrador).
2. Selecciona **Recommended for This PC** (detecta compatibilidad `NVIDIA CUDA`, `Vulkan`, `Tesseract`, `Java` y espacio libre) o elige herramientas manualmente.
3. En futuras versiones, usa **`Setup & Updates`** dentro de la app (`pdf2epub-local update`): tus modelos, diccionarios, ajustes e historial se conservan. *(También sigue disponible `pdf2epub-local-v2.12.1-win-x64-portable.zip` + `fetch_deps.bat`.)*

### Python / CLI / código fuente

```bash
pip install "pdf2epub-local[inspect,layout,neural-ocr,gui]"
pdf2epub-local setup --download-all --verify
pdf2epub-local setup --include-vlm --vlm-model glm-ocr   # Recomendado (1.37 GB, MIT)
pdf2epub-local convert "./fotos_libro" -o "salida/libro.epub" --preset photographed-pages --ocr-engine auto
pdf2epub-local gui
```

Requisitos externos: **Tesseract OCR 5** ([instalador Windows](https://github.com/UB-Mannheim/tesseract/wiki)) y **Java JRE 17+** opcional para EPUBCheck ([Adoptium](https://adoptium.net/)).

## Licencia, pruebas y seguridad

```bash
python -m unittest discover -s tests -v   # 90/90 pruebas unitarias aprobadas
```

Código bajo licencia **MIT** ([`LICENSE`](LICENSE)). El diccionario incluido `es_50k.txt` se distribuye bajo **CC BY-SA 4.0** ([`NOTICE.md`](NOTICE.md)). Sin dependencias AGPL. Consulta [`SECURITY.md`](SECURITY.md), [`CHANGELOG.md`](CHANGELOG.md) y [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md).
