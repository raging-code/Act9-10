"""
export_yolo.py: run this ONCE ON YOUR PC (not on the Raspberry Pi). It creates the YOLO model files for the app:
    models/yolo.onnx   models/yolo_labels.txt   models/yolo.json

Setup (PC):   pip install ultralytics onnx
Examples:
    python export_yolo.py                                  YOLOv8s at 480 px (good accuracy, moderate speed)
    python export_yolo.py --weights yolov8n.pt             smaller and faster, less accurate
    python export_yolo.py --size 640                       more accurate on small objects, slower
    python export_yolo.py --world "comb, toothbrush, wallet, screwdriver, keys"
                                                           YOLO-World: detects exactly the names you list

Then:  git add -A && git commit -m "YOLO model" && git push     (on the Pi: git pull, python app.py)
Keep yolo.onnx under 100 MB (GitHub limit). yolov8s is about 45 MB, yolov8n about 12 MB.
"""
import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default=None, help="yolov8n.pt, yolov8s.pt, yolo11s.pt ... (downloaded automatically)")
ap.add_argument("--size", type=int, default=480, help="input size, a multiple of 32 (320, 416, 480, 640)")
ap.add_argument("--world", default=None, help="comma separated object names (YOLO-World, open vocabulary)")
args = ap.parse_args()
if args.size % 32:
    sys.exit("--size must be a multiple of 32, for example 416, 480 or 640")

try:
    from ultralytics import YOLO
except ImportError:
    sys.exit("Install first:  pip install ultralytics onnx")

if args.world:
    from ultralytics import YOLOWorld
    names = [n.strip() for n in args.world.split(",") if n.strip()]
    if not names:
        sys.exit("--world needs at least one name")
    weights = args.weights or "yolov8s-worldv2.pt"
    model = YOLOWorld(weights)
    model.set_classes(names)
    label = "YOLO-World"
else:
    weights = args.weights or "yolov8s.pt"
    model = YOLO(weights)
    label = "YOLO " + os.path.splitext(os.path.basename(weights))[0].replace("yolov", "v").replace("yolo", "")

print(f"Exporting {weights} at {args.size}px to ONNX ...")
onnx_path = model.export(format="onnx", imgsz=args.size, opset=12, simplify=True, dynamic=False)

class_names = model.names
class_names = [class_names[i] for i in sorted(class_names)] if isinstance(class_names, dict) else list(class_names)
os.makedirs(MODELS, exist_ok=True)
shutil.copyfile(onnx_path, os.path.join(MODELS, "yolo.onnx"))
with open(os.path.join(MODELS, "yolo_labels.txt"), "w") as fh:
    fh.write("\n".join(class_names) + "\n")
with open(os.path.join(MODELS, "yolo.json"), "w") as fh:
    json.dump({"imgsz": args.size, "name": f"{label} {args.size}"}, fh)
mb = os.path.getsize(os.path.join(MODELS, "yolo.onnx")) / 1e6
print(f"Done: models/yolo.onnx ({mb:.0f} MB), {len(class_names)} classes.")
if mb > 95:
    print("WARNING: bigger than 95 MB, GitHub will refuse it. Use a smaller model (yolov8n.pt / yolov8s.pt).")
print("Tip: YOLO scores are lower than you may expect for rare objects. If nothing shows, lower the confidence slider to 25-35%.")
