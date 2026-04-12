from src.docling.document import MyDocument
from pathlib import Path

doc = MyDocument()

file_dir = Path(__file__).resolve().parents[2]

file = file_dir / "doc" / "HID_v1.1.1.pdf"
pic_dir = file_dir / "pictures"
temp_dir = file_dir / "temp"

# Create folder
pic_dir.mkdir(exist_ok=True)
temp_dir.mkdir(exist_ok=True)

print(file)

doc.open(file)

doc.process_pages()

doc.remove_unecessary_items()
doc.crop_pictures(pic_dir)
doc.draw_bbox(temp_dir)
