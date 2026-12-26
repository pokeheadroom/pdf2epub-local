<div align="center">
  <img src="docs/assets/icon.svg" width="112" alt="Logo de pdf2epub-local" />
  <h1>pdf2epub-local</h1>
  <p><b>Convertisseur local hors ligne de PDF et livres photographiés vers EPUB3.<br/>Extraction vectorielle sans perte pour PDF numériques, <code>GLM-OCR Q8_0</code> (MIT) local par défaut pour photos et scans difficiles, zéro cloud, zéro AGPL.</b></p>
  <p><a href="README.md">English</a> · <a href="README_ES.md">Español</a> · <a href="README_PT.md">Português</a> · <b>Français</b></p>
  <p>
    <a href="https://github.com/pokeheadroom/pdf2epub-local/releases/tag/v2.12.1"><img alt="Version" src="https://img.shields.io/badge/version-v2.12.1-10b981?style=flat-square" /></a>
    <a href="LICENSE"><img alt="Licence" src="https://img.shields.io/badge/licence-MIT-3b82f6?style=flat-square" /></a>
    <img alt="Python" src="https://img.shields.io/badge/python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white" />
    <img alt="Plateforme" src="https://img.shields.io/badge/plateforme-Windows%20%7C%20Linux%20%7C%20macOS-475569?style=flat-square" />
    <img alt="EPUBCheck" src="https://img.shields.io/badge/EPUBCheck%205.4.0-0E%20%2F%200W-10b981?style=flat-square" />
    <img alt="Local" src="https://img.shields.io/badge/cloud-aucun%20%28100%25%20local%29-0f172a?style=flat-square" />
  </p>
</div>

> **Engagement local :** Tout s'exécute en local (`127.0.0.1`). Aucun poids de modèle (`.onnx` / `.gguf`) ni fichier protégé n'est intégré dans l'archive `.zip` ou le paquet Python. Les requêtes Wikidata CC0 et Open Library / Google Books restent strictement optionnelles.

---

## Fonctionnalités

- **Routage intelligent (`--ocr-engine auto`) :** Extraction vectorielle sans perte pour PDF numériques, consensus CPU `Tesseract 5` + `RapidOCR` (`Latin PP-OCRv5` ONNX) et **`GLM-OCR Q8_0` (1.37 GB, MIT)** par défaut pour photos ou scans peu lisibles (`PaddleOCR-VL-1.6` reste disponible en alternative sur le même serveur `llama.cpp`).
- **Alerte de recommandation en mode `auto` (GUI et CLI) :** Lorsqu'un dossier photo ou un PDF peu lisible est détecté, l'application propose explicitement d'utiliser ou de télécharger **`GLM-OCR Q8_0`**.
- **Anti-boucles et notes de bas de page :** Normalise les exposants LaTeX/HTML, relie les appels de note simples de `GLM-OCR` (`confusión.21`, `gobierno". 35`, `[57]`), sépare les notes fusionnées et évite toute boucle de répétition.
- **Interface desktop avec Onion Skin :** Application `pywebview` avec file par lots (`+ Add Image Folder`), pré-vol (`Pre-flight`) sans OCR, comparaison **Onion Skin / Rideau / Côte à côte** synchronisée et téléchargeur multi-miroirs + import local SHA-256.
- **Mise en page et validation :** Détourage `PP-DocLayoutV3`, panoramiques sans halo, audit d'espacement (`audit`), dictionnaires par genre et validation **W3C EPUBCheck `5.4.0`**.

---

## Aperçu de l'interface

<p align="center">
  <img src="docs/assets/ui-queue-v2.png" width="900" alt="Interface pdf2epub-local v2.0.0 affichant la bannière de recommandation GLM-OCR et les badges EPUBCheck PASS" />
</p>

1. Importez vos sources via **`+ Add PDF Files`**, **`+ Add PDF Folder`** ou **`+ Add Image Folder`**.
2. Gardez **`Engine`** sur **`auto (GLM-OCR recommended)`** : les PDF numériques ignorent l'OCR et les dossiers photo déclenchent la recommandation **`GLM-OCR`**.
3. Vérifiez le rendu avec **`Pre-flight`**, **`Inspect`** (Onion Skin / Côte à côte) et **`Audit`**.

<p align="center">
  <img src="docs/assets/ui-modal-v2.png" width="900" alt="Dialogue de recommandation GLM-OCR avant le lancement d'un lot de photos" />
</p>

---

## Benchmarks et résultats vérifiés

<p align="center">
  <img src="docs/assets/bench-photographed-book.svg" width="900" alt="Comparatif livre photographié : Classic OCR vs PaddleOCR-VL-1.6 vs GLM-OCR Q8_0" />
</p>

| Moteur (139 photos) | Temps total | Boucles | Notes / Liens | EPUB | EPUBCheck `5.4.0` |
| --- | :---: | :---: | :---: | :---: | :---: |
| Classique `v1.0.2` | `515.0s` | — | `48 / 4` | `0.40 MB` | **PASS (0E / 0W)** |
| `PaddleOCR-VL-1.6` *(brut)* | `383.3s` | `3 / 139` | `38 / 35` | `0.30 MB` | **PASS (0E / 0W)** |
| **`GLM-OCR Q8_0` (`v2.0.0`)** | **`382.4s`** | **`0 / 139`** | **`75 / 57` (0 FP)** | **`0.30 MB`** | **PASS (0E / 0W)** |

<p align="center">
  <img src="docs/assets/bench-corpus-sheet.svg" width="900" alt="Feuille de vérification sur 5 livres réels" />
</p>

> *Note :* Les croquis mathématiques manuscrits en fin d'ouvrage peuvent entraîner de légères imprécisions de formule avec `GLM-OCR`, tout en gardant un texte cohérent sans boucle. L'arbitrage hybride par score de cohérence est prévu pour une version ultérieure.

---

## Les 4 langues les mieux prises en charge

| Langue | Guide | Tesseract | `RapidOCR` (`Latin PP-OCRv5`) | `GLM-OCR` / `PaddleOCR-VL-1.6` |
| --- | :---: | :---: | :---: | :---: |
| **English** | [`README.md`](README.md) | `eng` | Pris en charge | Pris en charge |
| **Español** | [`README_ES.md`](README_ES.md) | `spa` + `es_50k.txt` | Pris en charge | Pris en charge |
| **Português** | [`README_PT.md`](README_PT.md) | `por.traineddata` | Pris en charge | Pris en charge |
| **Français** | `README_FR.md` | `fra.traineddata` | Pris en charge | Pris en charge |

---

## Installation

### Assistant d'installation Windows (recommandé)
1. Téléchargez et lancez **`pdf2epub-local-Setup-v2.12.1-win-x64.exe`** depuis [Releases](https://github.com/pokeheadroom/pdf2epub-local/releases/tag/v2.12.1) (sans droits administrateur).
2. Choisissez **Recommended for This PC** (détection `NVIDIA CUDA`, `Vulkan`, `Tesseract`, `Java` et espace disque) ou sélectionnez vos outils.
3. Mettez à jour ensuite via **`Setup & Updates`** (`pdf2epub-local update`) en conservant modèles et historique. *(L'archive `pdf2epub-local-v2.12.1-win-x64-portable.zip` + `fetch_deps.bat` reste disponible.)*

### Python / CLI

```bash
pip install "pdf2epub-local[inspect,layout,neural-ocr,gui]"
pdf2epub-local setup --download-all --verify
pdf2epub-local setup --include-vlm --vlm-model glm-ocr
pdf2epub-local convert "./photos_livre" -o "out/livre.epub" --preset photographed-pages --ocr-engine auto
pdf2epub-local gui
```

Prérequis externes : **Tesseract OCR 5** et **Java JRE 17+** (optionnel pour EPUBCheck). Licence **MIT** ([`LICENSE`](LICENSE)) ; `es_50k.txt` sous **CC BY-SA 4.0** ([`NOTICE.md`](NOTICE.md)). Tests : **`90/90 OK`**. Voir [`SECURITY.md`](SECURITY.md) et [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md).
