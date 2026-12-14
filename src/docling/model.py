import torch
from pathlib import Path
from transformers import AutoModelForObjectDetection, RTDetrImageProcessor

ACCURATE = 0.6
BASE_DIR = Path(__file__).resolve().parents[2]

DEFAULT_MODEL_ID = "docling-project/docling-layout-heron"
# Local copy inside the project; downloaded automatically on first run.
MODELS_DIR = BASE_DIR / "models"
LOCAL_MODEL_DIR = MODELS_DIR / "docling-project--docling-layout-heron"


def ensure_local_model(model_id: str = DEFAULT_MODEL_ID) -> Path:
    """Return the project-local model folder, downloading it from Hugging Face if missing."""
    target = MODELS_DIR / model_id.replace("/", "--")
    if (target / "config.json").exists() and (target / "model.safetensors").exists():
        return target

    from huggingface_hub import snapshot_download

    print(f"Downloading {model_id} to {target} ...")
    snapshot_download(repo_id=model_id, local_dir=target)
    return target


def resolve_model_path(model: str | None = None) -> str:
    """Explicit folder or Hugging Face id from --model; otherwise the project-local model."""
    if model:
        path = Path(model)
        if path.is_dir():
            return str(path)
        # a Hugging Face id: fetch it into models/ as well
        return str(ensure_local_model(model))
    return str(ensure_local_model(DEFAULT_MODEL_ID))


class MyModel:

    def __init__(self, threshold: float = ACCURATE, model: str | None = None):
        self.threshold = threshold
        self.model_path = resolve_model_path(model)

        self.device_name = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(self.device_name)

        # RT-DETRv2 (heron) and D-FINE (egret) checkpoints share the same image processor.
        self.processor = RTDetrImageProcessor.from_pretrained(self.model_path)
        self.model = AutoModelForObjectDetection.from_pretrained(self.model_path)
        self.model = self.model.to(self.device)  # type: ignore
        self.model.eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}

    def predict(self, image):
        inputs = self.processor(images=[image], return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
        results = self.processor.post_process_object_detection(
            outputs,
            target_sizes=[(image.size[1], image.size[0])],
            threshold=self.threshold,
        )
        return results


_model = None
_model_key = None


def get_model(threshold: float = ACCURATE, model: str | None = None) -> MyModel:
    """Return the cached model; called with no arguments it reuses whatever was loaded first."""
    global _model, _model_key
    key = (threshold, model)
    if _model is None or (key != _model_key and key != (ACCURATE, None)):
        _model = MyModel(threshold=threshold, model=model)
        _model_key = key
    return _model
