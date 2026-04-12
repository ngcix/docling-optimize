import torch
from transformers import (
    DFineForObjectDetection,
    RTDetrImageProcessor,
)


class MyModel:
    def __init__(self, threshold: float = 0.6, dpi: int = 120):
        self.threshold = threshold
        self.dpi = dpi

        # file_dir = Path(__file__).resolve().parents[3]
        # model_path = file_dir / "models" / "docling-project--docling-layout-heron"
        model_path = "ds4sd/docling-layout-egret-medium"

        self.device_name = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(self.device_name)
        print(f"Using device: {self.device_name}")

        self.processor = RTDetrImageProcessor.from_pretrained(model_path)
        self.model = DFineForObjectDetection.from_pretrained(model_path)
        self.model = self.model.to(self.device)  # type: ignore
        self.model.eval()

    def predict(self, image):
        inputs = self.processor(images=[image], return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
        results = self.processor.post_process_object_detection(
            outputs,
            target_sizes=torch.tensor([image.size[::-1]]),
            threshold=self.threshold,
        )
        return results


_model = None


def get_model(threshold: float = 0.6, dpi: int = 120):
    global _model
    if _model is None:
        _model = MyModel(threshold=threshold, dpi=dpi)
    return _model
