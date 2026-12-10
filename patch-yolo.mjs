#!/usr/bin/env node
// patch-yolo.mjs: replaces the weak detector with a YOLO model (much better accuracy, edge-cut and tilted objects).
//
// Why: your screenshots show EfficientDet-Lite1 (int8, COCO) calling a comb a "cell phone 0.52" and a Starbucks cup
// "cup 0.48". That is the model, not a bug: it is small, quantized, and only knows 80 COCO classes, so anything else
// gets the nearest wrong name. A YOLO model scores better on real objects (and on objects cut by the frame edge, because
// it is trained on cropped images) and can even be exported with YOUR OWN list of object names (YOLO-World).
//
// What this patch does:
//  1. app.py: adds a YOLO backend that runs through OpenCV (no new Python packages on the Pi). If models/yolo.onnx
//     exists it is used; if not (or it fails to load) the app uses the TFLite model exactly as before.
//     Supports YOLOv8 / YOLO11 style ONNX files. The old TFLite code stays as the fallback.
//  2. Writes Object_Detection/export_yolo.py. Run it ONCE ON YOUR PC (not the Pi): it downloads the weights,
//     exports models/yolo.onnx + yolo_labels.txt + yolo.json. Then commit and git pull on the Pi.
//  3. The model name in the video corner now shows the model that is really running.
//
// Run in the repo root:  node patch-yolo.mjs        Safe to run twice.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));
const od = path.join(root, "Object_Detection");

const YOLO_BLOCK = String.raw`# [patch-yolo] begin
# YOLO backend (OpenCV DNN, ONNX). Used when models/yolo.onnx exists. Env: DETECT_BACKEND=tflite forces the old model.
YOLO_ONNX = os.path.join("models", "yolo.onnx")
YOLO_NMS_IOU = 0.6
_yolo = {"net": None, "size": 640, "names": [], "name": "YOLO", "failed": False}


def _load_yolo():
    if os.environ.get("DETECT_BACKEND", "").lower() == "tflite" or not os.path.isfile(YOLO_ONNX):
        return
    try:
        cfg = {}
        cfg_path = os.path.join("models", "yolo.json")
        if os.path.isfile(cfg_path):
            with open(cfg_path) as fh:
                cfg = json.load(fh)
        names_path = os.path.join("models", "yolo_labels.txt")
        if os.path.isfile(names_path):
            with open(names_path) as fh:
                names = [line.strip() for line in fh if line.strip()]
        else:
            names = [n for n in LABELS if n != "???"]
            if len(names) != 80:
                raise ValueError("models/yolo_labels.txt is missing")
        net = cv2.dnn.readNetFromONNX(YOLO_ONNX)
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        try:
            cv2.setNumThreads(NUM_THREADS)
        except Exception:
            pass
        size = int(cfg.get("imgsz", 640))
        net.setInput(cv2.dnn.blobFromImage(np.zeros((size, size, 3), np.uint8), 1 / 255.0, (size, size),
                                           swapRB=True, crop=False))
        net.forward()                                            # warm-up, and fails early if the file is not usable
        _yolo.update(net=net, size=size, names=names, name=str(cfg.get("name", "YOLO")), failed=False)
        for n in names:                                          # so the voice grammar knows the new names
            if n not in LABELS:
                LABELS.append(n)
        print(f"[model] YOLO via OpenCV DNN: {_yolo['name']}, input {size}x{size}, {len(names)} classes", flush=True)
    except Exception as e:
        _yolo["net"] = None
        print("[model] YOLO model could not be loaded, using the TFLite model:", repr(e), flush=True)


_load_yolo()


def model_name():
    if _yolo["net"] is not None and not _yolo["failed"]:
        return _yolo["name"]
    try:
        with open(os.path.join("models", ".installed-model")) as fh:
            tag = fh.read().strip()
    except OSError:
        tag = ""
    if tag.startswith("lite"):
        return "EfficientDet-Lite" + tag[4:]
    return "SSD-MobileNet" if tag == "ssd" else "EfficientDet"


def _detect_yolo(frame, conf_thr):
    net, size, names = _yolo["net"], _yolo["size"], _yolo["names"]
    h, w = frame.shape[:2]
    s = min(size / w, size / h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), 114, np.uint8)             # letterbox: keep the aspect ratio, gray bars
    canvas[oy:oy + nh, ox:ox + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    net.setInput(cv2.dnn.blobFromImage(canvas, 1 / 255.0, (size, size), swapRB=True, crop=False))
    out = np.asarray(net.forward())
    if out.ndim == 3:
        out = out[0]
    if out.ndim != 2:
        return []
    if out.shape[1] == 6 and out.shape[0] != 6 and out.shape[0] <= 1000:    # end-to-end export: x1 y1 x2 y2 score class
        keep = out[:, 4] >= conf_thr
        b, sc, cl = out[keep, :4], out[keep, 4], out[keep, 5].astype(int)
    else:                                                        # YOLOv8 / YOLO11: (4 + classes, anchors)
        if out.shape[0] < out.shape[1]:
            out = out.T
        probs = out[:, 4:]
        sc, cl = probs.max(1), probs.argmax(1)
        keep = sc >= conf_thr
        sc, cl, c4 = sc[keep], cl[keep], out[keep, :4]
        b = np.stack([c4[:, 0] - c4[:, 2] / 2, c4[:, 1] - c4[:, 3] / 2,
                      c4[:, 0] + c4[:, 2] / 2, c4[:, 1] + c4[:, 3] / 2], 1)
    if len(sc) == 0:
        return []
    b = b.astype(np.float32).copy()
    b[:, [0, 2]] = ((b[:, [0, 2]] - ox) / (nw / w)).clip(0, w)   # undo letterbox, clamp to the frame
    b[:, [1, 3]] = ((b[:, [1, 3]] - oy) / (nh / h)).clip(0, h)
    ok = ((b[:, 2] - b[:, 0]) >= 2) & ((b[:, 3] - b[:, 1]) >= 2)
    b, sc, cl = b[ok], sc[ok], cl[ok]
    results = []
    for c in np.unique(cl):
        if not 0 <= int(c) < len(names):
            continue
        m = np.where(cl == c)[0]
        for k in nms_np(b[m], sc[m], YOLO_NMS_IOU):
            x1, y1, x2, y2 = b[m][k].astype(int)
            name = names[int(c)]
            results.append({"label": name, "conf": round(float(sc[m][k]), 2), "cls": int(c),
                            "foreign": name.lower() not in state["allowed"],
                            "box": (int(x1), int(y1), int(x2), int(y2))})
    return results


def detect(frame, conf_thr):
    if _yolo["net"] is not None and not _yolo["failed"]:
        try:
            return _detect_yolo(frame, conf_thr)
        except Exception as e:
            _yolo["failed"] = True                               # print once, then use the TFLite model
            print("[detect] YOLO failed, using the TFLite model:", repr(e), flush=True)
    return _detect_tflite(frame, conf_thr)
# [patch-yolo] end


def _detect_tflite(frame, conf_thr):`;

const EXPORT_PY = String.raw`"""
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
`;

let problems = 0;
function patchFile(file, steps, marker) {
  const name = path.relative(root, file);
  if (!fs.existsSync(file)) { console.log(`[WARN] ${name} not found`); problems++; return; }
  const raw = fs.readFileSync(file, "utf8"), crlf = raw.includes("\r\n");
  let t = raw.replace(/\r\n/g, "\n");
  if (t.includes(marker)) { console.log(`[skip] ${name} (already patched)`); return; }
  const missing = steps.filter(([find]) => !find.test(t));
  if (missing.length) {
    console.log(`[WARN] ${name}: expected code not found - not changed`);
    missing.forEach(([find]) => console.log("         missing: " + find));
    problems++;
    return;
  }
  for (const [find, make] of steps) t = t.replace(find, () => make);
  fs.writeFileSync(file, crlf ? t.replace(/\n/g, "\r\n") : t);
  console.log(`[ok]   ${name}`);
}

if (!fs.existsSync(path.join(od, "app.py"))) {
  console.error("Run this from the repo root (the folder that contains Object_Detection).");
  process.exit(1);
}
console.log("Object_Detection");

patchFile(
  path.join(od, "app.py"),
  [
    [/def detect\(frame, conf_thr\):/, YOLO_BLOCK],
    [
      /( {12}"heard": _drain_heard\(\),\n)( {8}\}\n)/,
      "            \"heard\": _drain_heard(),\n            \"model\": model_name(),   # [patch-yolo]\n        }\n",
    ],
  ],
  "[patch-yolo] begin"
);

patchFile(
  path.join(od, "web", "index.html"),
  [
    [
      /( {4}lastId = d\.id;\n)/,
      "    lastId = d.id;\n    if (d.model) { const mb = document.querySelector('.hud.model'); if (mb && mb.innerText !== d.model) mb.innerText = d.model; }  // [patch-yolo]\n",
    ],
  ],
  "[patch-yolo]"
);

const exp = path.join(od, "export_yolo.py");
fs.writeFileSync(exp, EXPORT_PY);
console.log("[ok]   Object_Detection/export_yolo.py");

console.log(problems ? `\nFinished with ${problems} warning(s).` : `
Done. Now create the model ON YOUR PC (needs internet, about 2 GB for the tools; the Pi does not need them):
  cd Object_Detection
  pip install ultralytics onnx
  python export_yolo.py                      (YOLOv8s, 480 px)
  # or your own object names:
  python export_yolo.py --world "comb, toothbrush, wallet, keys, screwdriver"
Then:  git add -A && git commit -m "YOLO detector" && git push     On the Pi: git pull, python app.py
Look for  [model] YOLO via OpenCV DNN  in the log. Without models/yolo.onnx the app keeps using the TFLite model.`);
