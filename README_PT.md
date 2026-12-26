<div align="center">
  <img src="docs/assets/icon.svg" width="112" alt="Logotipo do pdf2epub-local" />
  <h1>pdf2epub-local</h1>
  <p><b>Conversor local e offline de PDFs e livros fotografados para EPUB3.<br/>Extração vetorial sem perdas para PDFs digitais, <code>GLM-OCR Q8_0</code> (MIT) local como padrão para fotos e digitalizações difíceis, sem nuvem e sem AGPL.</b></p>
  <p><a href="README.md">English</a> · <a href="README_ES.md">Español</a> · <b>Português</b> · <a href="README_FR.md">Français</a></p>
  <p>
    <a href="https://github.com/pokeheadroom/pdf2epub-local/releases/tag/v2.12.1"><img alt="Versão" src="https://img.shields.io/badge/vers%C3%A3o-v2.12.1-10b981?style=flat-square" /></a>
    <a href="LICENSE"><img alt="Licença" src="https://img.shields.io/badge/licen%C3%A7a-MIT-3b82f6?style=flat-square" /></a>
    <img alt="Python" src="https://img.shields.io/badge/python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white" />
    <img alt="Plataforma" src="https://img.shields.io/badge/plataforma-Windows%20%7C%20Linux%20%7C%20macOS-475569?style=flat-square" />
    <img alt="EPUBCheck" src="https://img.shields.io/badge/EPUBCheck%205.4.0-0E%20%2F%200W-10b981?style=flat-square" />
    <img alt="Offline" src="https://img.shields.io/badge/nuvem-nenhuma%20%28100%25%20local%29-0f172a?style=flat-square" />
  </p>
</div>

> **Compromisso local:** Todo o processamento ocorre em **`127.0.0.1`**. Nenhum peso `.onnx` / `.gguf` ou arquivo protegido por direitos autorais é embutido no `.zip` ou pacote Python. Consultas a Wikidata CC0 e Open Library / Google Books são estritamente opcionais.

---

## Principais Recursos

- **Roteamento inteligente (`--ocr-engine auto`):** Extração nativa sem perdas em PDFs digitais, consenso CPU `Tesseract 5` + `RapidOCR` (`Latin PP-OCRv5` ONNX) e **`GLM-OCR Q8_0` (1.37 GB, MIT)** como motor local **padrão** para fotos ou páginas de baixa legibilidade (`PaddleOCR-VL-1.6` permanece como alternativa no mesmo servidor `llama.cpp`).
- **Recomendação automática no modo `auto` (GUI e CLI):** Ao detectar pastas de imagens, pouco texto embutido ou baixa confiança de OCR, recomenda explicitamente ativar ou baixar o **`GLM-OCR Q8_0`**.
- **Proteção contra loops e notas de rodapé:** Normaliza sobrescritos LaTeX/HTML, vincula chamadas numéricas simples (`confusión.21`, `gobierno". 35`, `[57]`), separa notas mescladas na mesma linha e evita loops de repetição com fallback não autorregressivo.
- **GUI desktop com Onion Skin:** App `pywebview` com fila em lote (`+ Add Image Folder`), `Pre-flight` sem OCR, comparação **Onion Skin / Cortina / Lado a Lado** sincronizada e gerenciador multimirror com importação local + SHA-256.
- **Qualidade editorial e validação:** Separação de figuras `PP-DocLayoutV3`, junção de panorâmicas sem halos, auditoria de espaçamento (`audit`), dicionários por gênero e validação **W3C EPUBCheck `5.4.0`**.

---

## Interface Desktop

<p align="center">
  <img src="docs/assets/ui-queue-v2.png" width="900" alt="Interface pdf2epub-local v2.0.0 com banner de recomendação GLM-OCR e resultados EPUBCheck PASS" />
</p>

1. Adicione arquivos ou pastas com **`+ Add PDF Files`**, **`+ Add PDF Folder`** ou **`+ Add Image Folder`**.
2. Mantenha **`Engine`** em **`auto (GLM-OCR recommended)`** para que PDFs digitais pulem OCR e fotos recebam recomendação automática de **`GLM-OCR`**.
3. Use **`Pre-flight`**, **`Inspect`** (Onion Skin / Lado a Lado) e **`Audit`** antes ou depois da conversão.

<p align="center">
  <img src="docs/assets/ui-modal-v2.png" width="900" alt="Modal de recomendação GLM-OCR antes de converter pasta de fotos" />
</p>

---

## Benchmarks e Resultados Verificados

<p align="center">
  <img src="docs/assets/bench-photographed-book.svg" width="900" alt="Benchmark de livro fotografado: Classic OCR vs PaddleOCR-VL-1.6 vs GLM-OCR Q8_0" />
</p>

| Motor (139 fotos) | Tempo total | Loops | Notas / Links | EPUB | EPUBCheck `5.4.0` |
| --- | :---: | :---: | :---: | :---: | :---: |
| Clássico `v1.0.2` | `515.0s` | — | `48 / 4` | `0.40 MB` | **PASS (0E / 0W)** |
| `PaddleOCR-VL-1.6` *(bruto)* | `383.3s` | `3 / 139` | `38 / 35` | `0.30 MB` | **PASS (0E / 0W)** |
| **`GLM-OCR Q8_0` (`v2.0.0`)** | **`382.4s`** | **`0 / 139`** | **`75 / 57` (0 FP)** | **`0.30 MB`** | **PASS (0E / 0W)** |

<p align="center">
  <img src="docs/assets/bench-corpus-sheet.svg" width="900" alt="Resultados verificados em 5 livros de referência" />
</p>

> *Nota:* Rabiscos matemáticos manuscritos em páginas finais podem gerar pequenas falhas nas fórmulas com `GLM-OCR`, mantendo o texto legível e sem loops. Arbitragem híbrida por coerência fica para uma versão futura.

---

## Os 4 Idiomas Mais Bem Suportados

| Idioma | README | Tesseract | `RapidOCR` (`Latin PP-OCRv5`) | `GLM-OCR` / `PaddleOCR-VL-1.6` |
| --- | :---: | :---: | :---: | :---: |
| **English** | [`README.md`](README.md) | `eng` | Suportado | Suportado |
| **Español** | [`README_ES.md`](README_ES.md) | `spa` + `es_50k.txt` | Suportado | Suportado |
| **Português** | `README_PT.md` | `por.traineddata` | Suportado | Suportado |
| **Français** | [`README_FR.md`](README_FR.md) | `fra.traineddata` | Suportado | Suportado |

---

## Instalação

### Assistente de instalação Windows (recomendado)
1. Baixe e execute **`pdf2epub-local-Setup-v2.12.1-win-x64.exe`** em [Releases](https://github.com/pokeheadroom/pdf2epub-local/releases/tag/v2.12.1) (instalação por usuário, sem UAC).
2. Escolha **Recommended for This PC** (detecta `NVIDIA CUDA`, `Vulkan`, `Tesseract`, `Java` e disco) ou personalize as ferramentas.
3. Atualize depois pelo botão **`Setup & Updates`** no app (`pdf2epub-local update`) preservando modelos e progresso. *(O `pdf2epub-local-v2.12.1-win-x64-portable.zip` + `fetch_deps.bat` continua disponível.)*

### Python / CLI

```bash
pip install "pdf2epub-local[inspect,layout,neural-ocr,gui]"
pdf2epub-local setup --download-all --verify
pdf2epub-local setup --include-vlm --vlm-model glm-ocr
pdf2epub-local convert "./fotos_livro" -o "out/livro.epub" --preset photographed-pages --ocr-engine auto
pdf2epub-local gui
```

Requisitos externos: **Tesseract OCR 5** e **Java JRE 17+** (opcional para EPUBCheck). Licença **MIT** ([`LICENSE`](LICENSE)); `es_50k.txt` sob **CC BY-SA 4.0** ([`NOTICE.md`](NOTICE.md)). Testes: **`90/90 OK`**. Veja [`SECURITY.md`](SECURITY.md) e [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md).
