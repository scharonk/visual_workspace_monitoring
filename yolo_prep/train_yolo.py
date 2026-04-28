from pathlib import Path

from ultralytics import YOLO

# Edit these values when running this file directly from VS Code.
DEFAULT_DATA_YAML = Path("yolo_prep/data.yaml")
DEFAULT_MODEL_PATH = "yolo_prep/yolov8n.pt"
DEFAULT_EPOCHS = 10
DEFAULT_IMGSZ = 640
DEFAULT_BATCH = 64
DEFAULT_PROJECT = Path("yolo_prep/runs/detect")
DEFAULT_RUN_NAME = "train"
DEFAULT_DEVICE = "0"


def train_model(
	data_yaml: Path,
	model_path: str,
	epochs: int = 10,
	imgsz: int = 640,
	batch: int = 64,
	project: Path = Path("yolo_prep/runs/detect"),
	name: str = "train",
	device: str = "0",
	**kwargs,
):
	model = YOLO(model_path)
	return model.train(
		data=str(data_yaml),
		epochs=epochs,
		imgsz=imgsz,
		batch=batch,
		project=str(project),
		name=name,
		device=device,
		**kwargs,
	)


def main():
	train_model(
		data_yaml=DEFAULT_DATA_YAML,
		model_path=DEFAULT_MODEL_PATH,
		epochs=DEFAULT_EPOCHS,
		imgsz=DEFAULT_IMGSZ,
		batch=DEFAULT_BATCH,
		project=DEFAULT_PROJECT,
		name=DEFAULT_RUN_NAME,
		device=DEFAULT_DEVICE,
		cache=True,
		workers=8,
	)


if __name__ == "__main__":
	main()
