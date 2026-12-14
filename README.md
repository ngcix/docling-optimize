# Docling Optimize

Default docling project have performance issue.<br>
This repo change some processing logic to save RAM and GPU/CPU.<br>
(Still updating)

Converts a PDF to Markdown and/or JSON. Pictures, tables and formulas are saved as PNG images.
Pages are processed one at a time, and each page keeps only its extracted items once it is done.

## Setup

### 0. Model setup
The layout model is `docling-project/docling-layout-heron`.
- The model is downloaded automatically into `models/docling-project--docling-layout-heron/` on the first run (needs internet once). After that the project runs offline.
- Other model: `--model <local folder or HF id>`, e.g. `--model ds4sd/docling-layout-egret-medium` (downloaded into `models/` the same way).

### 1. Install
Windows (pymanager):
```sh
py exec -V:3.11 -m venv .venv
.\.venv\Scripts\activate
pip install -r .\requirements.txt
```

Linux / macOS:
```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## Usage
```sh
python -m src.docling path/to/file.pdf -o output
```

Output:
```
output/
  file.md          # Markdown, in reading order
  file.json        # pages -> items (type, text, bbox, score, image, table_markdown)
  images/          # file_p<page>_<n>.png for pictures / tables / formulas
  debug/           # only with --debug-bbox
```

Options:

| Option | Default | Description |
|---|---|---|
| `-f, --format md\|json\|both` | `both` | Output format |
| `--pages 1-5,8` | all | Pages to process (1-based) |
| `--no-images` | | Do not crop pictures/tables |
| `--no-page-markers` | | Omit `<!-- page N -->` in Markdown |
| `--debug-bbox` | | Save pages with detected boxes drawn |
| `--model` | heron | Local folder or Hugging Face id |
| `--threshold` | `0.6` | Detection confidence threshold |
| `--dpi` | `160` | Resolution of cropped images |

Notes:
- Text comes from the PDF text layer. Scanned PDFs (no text layer) are not supported yet (no OCR).
- Tables are converted to Markdown tables when PyMuPDF can detect the grid; otherwise the image is used.
