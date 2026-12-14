import json
import re
from pathlib import Path
from typing import Optional

from .document import FURNITURE_LABELS, Label, MyDocument, MyItem

_BULLET = re.compile(r"^[•●▪◦‣∙·○■□➢►\-–—*]\s*")
_NUMBERED = re.compile(r"^\(?[0-9a-zA-Z]{1,3}[.)]\s")


def _image_md(item: MyItem, alt: str) -> Optional[str]:
    return f"![{alt}]({item.path})" if item.path else None


def item_to_markdown(item: MyItem) -> Optional[str]:
    label, text = item.label, item.text

    if label in FURNITURE_LABELS or label == Label.Icon:
        return None
    if label in (Label.Title, Label.SectionHeader):
        return f"{'#' * item.level} {text}" if text else None
    if label == Label.ListItem:
        if _NUMBERED.match(text):
            return text
        return f"- {_BULLET.sub('', text)}" if text else None
    if label == Label.Caption:
        return f"*{text}*" if text else None
    if label == Label.Code:
        return f"```\n{text}\n```" if text else None
    if label == Label.DocumentIndex:
        return "  \n".join(text.splitlines()) if text else None
    if label == Label.CheckboxSelected:
        return f"- [x] {text}"
    if label == Label.CheckboxUnselected:
        return f"- [ ] {text}"
    if label == Label.Table:
        return item.table_md or _image_md(item, "table") or text or None
    if label == Label.Picture:
        return _image_md(item, "picture") or "<!-- picture -->"
    if label == Label.Formula:
        return _image_md(item, "formula") or (f"$$\n{text}\n$$" if text else None)
    return text or None


def to_markdown(doc: MyDocument, page_markers: bool = True) -> str:
    blocks = []
    for page in doc.pages:
        if page_markers:
            blocks.append(f"<!-- page {page.page_num} -->")
        for item in page.item_list:
            block = item_to_markdown(item)
            if block:
                blocks.append(block)
    return "\n\n".join(blocks) + "\n"


def to_dict(doc: MyDocument, model: str = "") -> dict:
    return {
        "source": doc.source,
        "total_pages": doc.total_pages,
        "processed_pages": [p.page_num for p in doc.pages],
        "model": model,
        "coordinates": "PDF points, origin top-left, bbox = [x1, y1, x2, y2]",
        "pages": [p.to_dict() for p in doc.pages],
    }


def write_outputs(
    doc: MyDocument,
    output_dir: Path,
    formats: set,
    model: str = "",
    page_markers: bool = True,
) -> list:
    written = []
    if "md" in formats:
        md_path = output_dir / f"{doc.file_name}.md"
        md_path.write_text(to_markdown(doc, page_markers), encoding="utf-8")
        written.append(md_path)
    if "json" in formats:
        json_path = output_dir / f"{doc.file_name}.json"
        json_path.write_text(
            json.dumps(to_dict(doc, model), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        written.append(json_path)
    return written
