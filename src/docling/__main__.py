import argparse
import sys
from pathlib import Path

from .document import MyDocument
from .export import write_outputs
from .model import ACCURATE, get_model


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m src.docling",
        description="Convert a PDF to Markdown and/or JSON, with figures/tables saved as images.",
    )
    p.add_argument("input", type=Path, help="PDF file to convert")
    p.add_argument(
        "-o", "--output", type=Path, default=Path("output"),
        help="output folder (default: ./output)",
    )
    p.add_argument(
        "-f", "--format", choices=["md", "json", "both"], default="both",
        help="output format (default: both)",
    )
    p.add_argument("--pages", help="pages to process, 1-based, e.g. '1-5,8' (default: all)")
    p.add_argument("--no-images", action="store_true", help="do not crop pictures/tables")
    p.add_argument("--no-page-markers", action="store_true",
                   help="omit <!-- page N --> comments in Markdown")
    p.add_argument("--debug-bbox", action="store_true",
                   help="also save pages with detected boxes drawn on them")
    p.add_argument("--model",
                   help="local model folder or Hugging Face id "
                        "(default: docling-project/docling-layout-heron, "
                        "downloaded into ./models/ on first run)")
    p.add_argument("--threshold", type=float, default=ACCURATE,
                   help=f"detection confidence threshold (default: {ACCURATE})")
    p.add_argument("--dpi", type=int, default=160, help="resolution of cropped images (default: 160)")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if not args.input.is_file():
        print(f"Input not found: {args.input}", file=sys.stderr)
        return 1

    output_dir: Path = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir = None if args.no_images else output_dir / "images"
    debug_dir = output_dir / "debug" if args.debug_bbox else None
    for d in (image_dir, debug_dir):
        if d is not None:
            d.mkdir(exist_ok=True)

    model = get_model(threshold=args.threshold, model=args.model)
    print(f"Model: {model.model_path} on {model.device_name}", file=sys.stderr)

    doc = MyDocument(picture_dpi=args.dpi)
    doc.open(args.input, pages=args.pages)
    if doc.page_count == 0:
        print("No pages selected.", file=sys.stderr)
        doc.close()
        return 1

    try:
        doc.process(output_dir, image_dir=image_dir, debug_dir=debug_dir)
        formats = {"md", "json"} if args.format == "both" else {args.format}
        written = write_outputs(
            doc, output_dir, formats, model=model.model_path,
            page_markers=not args.no_page_markers,
        )
    finally:
        doc.close()

    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
