import re
import threading
import fitz

from PIL import Image, ImageDraw
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .model import get_model
from .processor import get_processor

Box = Tuple[float, float, float, float]

# MuPDF is not thread-safe: every access to the fitz document goes through this lock,
# while model inference (the slow part) runs outside of it.
_fitz_lock = threading.Lock()


class Label(Enum):
    Caption = 0
    Footnote = 1
    Formula = 2
    ListItem = 3
    PageFooter = 4
    PageHeader = 5
    Picture = 6
    SectionHeader = 7
    Table = 8
    Text = 9
    Title = 10
    DocumentIndex = 11
    Code = 12
    CheckboxSelected = 13
    CheckboxUnselected = 14
    Form = 15
    KeyValueRegion = 16
    Icon = 17

    @classmethod
    def from_model_label(cls, name: str) -> Optional["Label"]:
        """Map a model label such as 'Section-header' or 'Key-Value Region' to a Label."""
        key = re.sub(r"[^a-z]", "", name.lower())
        for label in cls:
            if label.name.lower() == key:
                return label
        return None

    @property
    def snake(self) -> str:
        return re.sub(r"(?<!^)(?=[A-Z])", "_", self.name).lower()


# Regions saved as cropped images.
VISUAL_LABELS = {Label.Picture, Label.Table, Label.Formula}
# Regions that sit outside the body text flow.
FURNITURE_LABELS = {Label.PageHeader, Label.PageFooter}
# Regions whose line breaks carry meaning.
KEEP_NEWLINES_LABELS = {Label.Code, Label.DocumentIndex, Label.Table}


def _area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _intersection(a: Box, b: Box) -> float:
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def _iou(a: Box, b: Box) -> float:
    inter = _intersection(a, b)
    union = _area(a) + _area(b) - inter
    return inter / union if union > 0 else 0.0


def _contained_ratio(inner: Box, outer: Box) -> float:
    """Share of `inner` that lies inside `outer`."""
    a = _area(inner)
    return _intersection(inner, outer) / a if a > 0 else 1.0


def _clean_text(text: str, keep_newlines: bool) -> str:
    text = text.replace("­", "")  # soft hyphen
    text = re.sub(r"-\n(?=\w)", "-", text)  # word split across lines: keep the hyphen, join
    if keep_newlines:
        lines = [re.sub(r"[ \t]+", " ", line).rstrip() for line in text.splitlines()]
        return "\n".join(line for line in lines if line.strip()).strip()
    return " ".join(text.split())


class MyItem:
    page_num: int
    label: Label
    text: str
    box: Box  # PDF points, origin top-left
    score: float
    path: str  # cropped image, relative to the output folder
    table_md: str
    level: int  # heading level for Title / SectionHeader

    def __init__(self, page_num=0, label=Label.Text, box=(0, 0, 0, 0), score=0.0):
        self.page_num = page_num
        self.label = label
        self.text = ""
        self.box = tuple(box)  # type: ignore
        self.score = score
        self.path = ""
        self.table_md = ""
        self.level = 0

    @property
    def width(self) -> float:
        return self.box[2] - self.box[0]

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]

    def gap_y(self, item) -> bool:
        """True when both boxes overlap vertically."""
        _, y1, _, y2 = self.box
        _, _y1, _, _y2 = item.box
        return y1 <= _y2 and _y1 <= y2

    def to_dict(self) -> dict:
        d = {
            "type": self.label.snake,
            "text": self.text,
            "bbox": [round(v, 2) for v in self.box],
            "score": self.score,
        }
        if self.level:
            d["level"] = self.level
        if self.path:
            d["image"] = self.path
        if self.table_md:
            d["table_markdown"] = self.table_md
        return d


class MyPage:
    page_num: int
    width: float
    height: float
    item_list: List[MyItem]

    def __init__(self, page_num=0, width=0.0, height=0.0):
        self.page_num = page_num
        self.width = width
        self.height = height
        self.item_list = []

    @property
    def picture_list(self) -> List[MyItem]:
        return [i for i in self.item_list if i.label in VISUAL_LABELS]

    # ---- layout cleanup -------------------------------------------------

    def dedupe(self):
        """Drop duplicate detections and text regions that belong to a picture/table."""
        # 1. A text box that wraps two or more smaller text boxes is a merged region:
        #    keep the precise children instead, otherwise their text is emitted twice.
        def is_child(child: MyItem, parent: MyItem) -> bool:
            return (
                child is not parent
                and _area(child.box) < 0.8 * _area(parent.box)
                and _contained_ratio(child.box, parent.box) >= 0.6
            )

        text_items = [i for i in self.item_list if i.label not in VISUAL_LABELS]
        merged = {
            id(p)
            for p in text_items
            if sum(1 for c in text_items if is_child(c, p)) >= 2
        }
        items = [i for i in self.item_list if id(i) not in merged]

        # 2. Overlapping duplicates: keep the higher-scoring one.
        kept: List[MyItem] = []
        for item in sorted(items, key=lambda i: -i.score):
            if any(_iou(item.box, k.box) > 0.7 for k in kept):
                continue
            kept.append(item)

        # 3. Text regions inside a picture/table are already part of the figure.
        visuals = [k for k in kept if k.label in (Label.Picture, Label.Table)]
        kept = [
            item
            for item in kept
            if item.label in VISUAL_LABELS
            or item.label == Label.Caption
            or not any(_contained_ratio(item.box, v.box) > 0.8 for v in visuals)
        ]
        self.item_list = kept

    def drop_repeated_text(self):
        """Safety net after extraction: same text emitted by two different regions."""
        seen = set()
        out: List[MyItem] = []
        for item in self.item_list:
            if item.label not in VISUAL_LABELS and item.text:
                key = (item.label, item.text)
                if key in seen:
                    continue
                seen.add(key)
            out.append(item)
        self.item_list = out

    def remove_icons(self):
        """Drop tiny pictures and small logos sitting next to the page header/footer."""
        furniture = [i for i in self.item_list if i.label in FURNITURE_LABELS]

        def is_icon(item: MyItem) -> bool:
            if min(item.width, item.height) < 8:
                return True
            small = item.height < 0.12 * self.height
            return small and any(item.gap_y(f) for f in furniture)

        self.item_list = [
            i for i in self.item_list if not (i.label == Label.Picture and is_icon(i))
        ]

    def sort_reading_order(self):
        """Headers, then body (column-aware), then footers."""
        mid = self.width / 2
        tol = 0.05 * self.width

        def column(item: MyItem) -> int:
            x1, _, x2, _ = item.box
            if x2 <= mid + tol:
                return 0
            if x1 >= mid - tol:
                return 1
            return -1  # spans both columns

        def flush(band: List[MyItem]) -> List[MyItem]:
            left = [i for i in band if column(i) == 0]
            right = [i for i in band if column(i) == 1]
            two_columns = any(l.gap_y(r) for l in left for r in right)
            if two_columns:
                return sorted(band, key=lambda i: (column(i), i.box[1], i.box[0]))
            return sorted(band, key=lambda i: (i.box[1], i.box[0]))

        def by_position(items):
            return sorted(items, key=lambda i: (i.box[1], i.box[0]))

        body = by_position(i for i in self.item_list if i.label not in FURNITURE_LABELS)
        ordered: List[MyItem] = []
        band: List[MyItem] = []
        for item in body:
            if column(item) == -1:
                ordered += flush(band)
                band = []
                ordered.append(item)
            else:
                band.append(item)
        ordered += flush(band)

        headers = by_position(i for i in self.item_list if i.label == Label.PageHeader)
        footers = by_position(i for i in self.item_list if i.label == Label.PageFooter)
        self.item_list = headers + ordered + footers

    # ---- content extraction (call under _fitz_lock) ---------------------

    def extract_content(self, fitz_page: fitz.Page):
        for item in self.item_list:
            rect = fitz.Rect(item.box) + (-1, -1, 1, 1)
            try:
                raw = fitz_page.get_text("text", clip=rect)
                item.text = _clean_text(raw, item.label in KEEP_NEWLINES_LABELS)
                if item.label == Label.Table:
                    tables = fitz_page.find_tables(clip=rect).tables
                    if tables:
                        item.table_md = tables[0].to_markdown().strip()
            except Exception as e:
                print(f"Error extracting text from page {self.page_num}:\n\t{e}")

            if item.label == Label.Title:
                item.level = 1
            elif item.label == Label.SectionHeader:
                m = re.match(r"^(\d+(?:\.\d+)*)\.?\s", item.text)
                item.level = min(6, m.group(1).count(".") + 2) if m else 2

    def crop_pictures(
        self, fitz_page: fitz.Page, output_dir: Path, file_name: str, rel_to: Path, dpi=160
    ):
        for i, pic in enumerate(self.picture_list):
            clip = fitz.Rect(pic.box) + (-2, -2, 2, 2)
            clip &= fitz_page.rect
            if clip.is_empty:
                continue
            pix = fitz_page.get_pixmap(dpi=dpi, clip=clip)
            image_path = output_dir / f"{file_name}_p{self.page_num}_{i}.png"
            pix.save(image_path)
            pic.path = image_path.relative_to(rel_to).as_posix()

    def draw_bboxes(self, fitz_page: fitz.Page, output_dir: Path, file_name: str, dpi=100):
        pix = fitz_page.get_pixmap(dpi=dpi)
        image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)  # type: ignore
        draw = ImageDraw.Draw(image)
        scale = dpi / 72

        for order, item in enumerate(self.item_list):
            x1, y1, x2, y2 = (v * scale for v in item.box)
            color = "red" if item.label in VISUAL_LABELS else "blue"
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
            draw.text((x1, y1 - 12), f"{order} {item.label.name} {item.score}", fill=color)

        image.save(output_dir / f"{file_name}_p{self.page_num}.png")

    def to_dict(self) -> dict:
        return {
            "page": self.page_num,
            "width": round(self.width, 2),
            "height": round(self.height, 2),
            "items": [i.to_dict() for i in self.item_list],
        }


def parse_page_range(spec: Optional[str], page_count: int) -> List[int]:
    """'1-3,7' -> [0, 1, 2, 6] (0-based, clipped to the document)."""
    if not spec:
        return list(range(page_count))
    pages: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            first = int(start) if start else 1
            last = int(end) if end else page_count
            pages.extend(range(first, last + 1))
        else:
            pages.append(int(part))
    return sorted({p - 1 for p in pages if 1 <= p <= page_count})


class MyDocument:
    page_count: int
    file_name: str
    fitz_doc: fitz.Document
    page_indices: List[int]
    pages: List[MyPage]

    def __init__(self, layout_dpi: int = 72, picture_dpi: int = 160):
        self.layout_dpi = layout_dpi
        self.picture_dpi = picture_dpi
        self.pages = []

    def open(self, file_path: Path, pages: Optional[str] = None):
        self.file_name = file_path.stem
        self.source = file_path.name
        self.fitz_doc = fitz.open(file_path)
        self.total_pages = len(self.fitz_doc)
        self.page_indices = parse_page_range(pages, self.total_pages)
        self.page_count = len(self.page_indices)
        self.pages = []

    def close(self):
        self.pages = []
        self.fitz_doc.close()

    def process(
        self,
        output_dir: Path,
        image_dir: Optional[Path] = None,
        debug_dir: Optional[Path] = None,
    ):
        """Process page by page; each page keeps only its extracted items afterwards."""
        results: Dict[int, MyPage] = {}

        def run(k: int):
            index = self.page_indices[k]
            results[index] = self._process_page(index, output_dir, image_dir, debug_dir)

        desc = "Processing pages"
        if get_model().device_name == "cpu":
            get_processor().run_parallel(desc, run, self.page_count)
        else:
            get_processor().run_sequential(desc, run, self.page_count)

        self.pages = [results[i] for i in self.page_indices]

    def _process_page(
        self,
        index: int,
        output_dir: Path,
        image_dir: Optional[Path],
        debug_dir: Optional[Path],
    ) -> MyPage:
        model = get_model()

        with _fitz_lock:
            fitz_page = self.fitz_doc[index]
            page = MyPage(index + 1, fitz_page.rect.width, fitz_page.rect.height)
            pix = fitz_page.get_pixmap(dpi=self.layout_dpi)
            image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)  # type: ignore
            del pix, fitz_page

        scale = 72 / self.layout_dpi  # model pixels -> PDF points
        for result in model.predict(image):
            for score, label_id, box in zip(
                result["scores"], result["labels"], result["boxes"]
            ):
                label_idx = int(label_id.item())
                label = Label.from_model_label(model.id2label.get(label_idx, ""))
                if label is None:
                    label = Label(label_idx)
                page.item_list.append(
                    MyItem(
                        page_num=page.page_num,
                        label=label,
                        box=[round(v * scale, 2) for v in box.tolist()],
                        score=round(score.item(), 2),
                    )
                )
        del image

        page.dedupe()
        page.remove_icons()
        page.sort_reading_order()

        with _fitz_lock:
            fitz_page = self.fitz_doc[index]
            page.extract_content(fitz_page)
            page.drop_repeated_text()
            if image_dir is not None:
                page.crop_pictures(
                    fitz_page, image_dir, self.file_name, output_dir, self.picture_dpi
                )
            if debug_dir is not None:
                page.draw_bboxes(fitz_page, debug_dir, self.file_name)
            del fitz_page

        return page
