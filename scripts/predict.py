import json
from pathlib import Path

from ultralytics import YOLO


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent


def predict_from_config() -> Path:
    config_path = SCRIPT_DIR / "config.json"
    with config_path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)

    if not isinstance(config, dict):
        raise ValueError(f"Expected a JSON object in {config_path}")

    image_value = config.get("image")
    model_value = config.get("model")
    if not isinstance(image_value, str) or not image_value:
        raise ValueError(f"Config field 'image' must be a non-empty string: {config_path}")
    if not isinstance(model_value, str) or not model_value:
        raise ValueError(f"Config field 'model' must be a non-empty string: {config_path}")

    image_path = Path(image_value).expanduser()
    if not image_path.is_absolute():
        image_path = config_path.parent / image_path
    image_path = image_path.resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Configured image not found: {image_path}")

    model_path = Path(model_value).expanduser()
    if not model_path.is_absolute():
        local_model_path = config_path.parent / model_path
        if local_model_path.is_file():
            model_value = str(local_model_path.resolve())

    model = YOLO(model_value)
    results = model.predict(source=str(image_path))
    if not results:
        raise RuntimeError(f"No prediction result returned for {image_path}")

    output_path = PROJECT_ROOT / "data" / "predictions" / f"{image_path.stem}_prediction{image_path.suffix}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results[0].save(filename=str(output_path))
    return output_path


if __name__ == "__main__":
    print(f"Prediction saved to: {predict_from_config()}")
