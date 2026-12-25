# Optional YOLO Building Model (`models/buildings.onnx`)

COCFARM can optionally detect enemy buildings with a YOLOv8/YOLOv11 ONNX model via OpenCV (`cv2.dnn`) — no PyTorch, ultralytics, GPU, or Ollama needed at runtime.

Place these files next to `COCFARM.exe` (inside `models/`):

- `models/buildings.onnx` — standard YOLOv8/YOLOv11 ONNX export
- `models/buildings.txt` — one class name per line (e.g. `air_defense`, `town_hall`, `gold_mine`, `inferno_tower`)
- `models/buildings.json` *(optional)* — e.g. `{"imgsz": 1024, "conf": 0.35, "iou": 0.45}`

Class names are normalized automatically (`Air Defense` → `air_defense`). If `models/buildings.onnx` is not present, COCFARM falls back seamlessly to OpenCV template matching (`templates/buildings/`).

## Option A: Export `JawadAhmadKhan04/COC` (`best.pt`, Apache-2.0)

```bash
pip install ultralytics
python -c "from ultralytics import YOLO; m=YOLO('best.pt'); open('buildings.txt','w').write('\n'.join(m.names.values())+'\n'); m.export(format='onnx', imgsz=1024)"
```

Copy `best.onnx` → `models/buildings.onnx` and `buildings.txt` → `models/buildings.txt`.

## Option B: Train on your own Roboflow combination

Good community datasets to combine (export in **YOLOv8** format):
- `https://universe.roboflow.com/mattprojects/coc-bot/dataset/7`
- `https://universe.roboflow.com/find-this-base/clash-of-clans-vop4y/dataset/4`
- `https://universe.roboflow.com/coc-data-set/coc-air-defense/dataset/1`

After merging/mapping class names in Roboflow (or locally):

```bash
pip install ultralytics
yolo detect train model=yolov8n.pt data=data.yaml epochs=50 imgsz=640
python -c "from ultralytics import YOLO; m=YOLO('runs/detect/train/weights/best.pt'); open('buildings.txt','w').write('\n'.join(m.names.values())+'\n'); m.export(format='onnx', imgsz=640)"
```

Copy `best.onnx` → `models/buildings.onnx`, `buildings.txt` → `models/buildings.txt`, and create `models/buildings.json` with `{"imgsz": 640}`.
