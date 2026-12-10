"""
USB Camera Object Detection - Python Eel + OpenCV + TFLite (LiteRT)
Light-weight version for Raspberry Pi 4B (no PyTorch, no Ultralytics).

Run:  python main.py
Needs: models/detect.tflite and models/labelmap.txt (see README steps)
"""
import importlib.util
import os
import subprocess
import sys
import venv

# ------------------------------------------------------------------ AUTO VENV
# First run: creates ./.venv, installs what is missing, then restarts itself inside it.
# Later runs: reuses ./.venv and only installs packages that are missing.
# Set NO_VENV=1 to skip all of this and use the current Python instead.
HERE = os.path.dirname(os.path.abspath(__file__))
VENV_DIR = os.path.join(HERE, ".venv")
PACKAGES = [   # (import name(s), pip spec, required, optional check code)
    ("cv2", "opencv-python-headless", True, None),
    ("ai_edge_litert|tflite_runtime", "ai-edge-litert", True, None),
    ("eel", "eel", True, None),
    ("numpy", "numpy", True, None),
    ("gpiozero", "gpiozero", False, None),          # buzzer (optional)
    ("vosk", "vosk", False, None),                  # offline voice (optional)
    ("piper_tts|piper", "piper-tts", False, None),            # natural voice (Piper)
]


def _pi_model():
    try:
        with open("/proc/device-tree/model", "rb") as fh:
            return fh.read().decode(errors="ignore").strip("\x00 \n")
    except OSError:
        return ""


IS_PI5 = "Raspberry Pi 5" in _pi_model()
if IS_PI5:                                           # RP1 GPIO chip: RPi.GPIO does not work, lgpio does
    PACKAGES.append(("lgpio", "lgpio", False, None))
    os.environ.setdefault("GPIOZERO_PIN_FACTORY", "lgpio")


def _bootstrap():
    os.chdir(HERE)                                   # model/faces paths are relative to this folder
    if os.environ.get("NO_VENV") == "1":
        return
    py = os.path.join(VENV_DIR, "Scripts", "python.exe") if os.name == "nt" else os.path.join(VENV_DIR, "bin", "python")
    if os.path.realpath(sys.prefix) != os.path.realpath(VENV_DIR):
        if os.path.exists(py):
            print("[setup] Virtual environment found:", VENV_DIR)
        else:
            print("[setup] Creating virtual environment:", VENV_DIR)
            try:                                     # system packages (apt opencv, gpiozero...) stay visible
                venv.EnvBuilder(with_pip=True, system_site_packages=True).create(VENV_DIR)
            except Exception as e:
                sys.exit(f"[setup] Could not create the venv ({e}). Try: sudo apt install python3-venv")
        print("[setup] Activating it...")
        if os.name == "nt":
            sys.exit(subprocess.call([py] + sys.argv))
        os.execv(py, [py] + sys.argv)                # restart this script inside the venv
    skip_file = os.path.join(VENV_DIR, "optional_failed.txt")   # do not retry failed optional packages every run
    skipped = open(skip_file).read().split() if os.path.exists(skip_file) else []
    for names, spec, required, check in PACKAGES:
        found = any(importlib.util.find_spec(n) for n in names.split("|"))
        if found and check:
            found = subprocess.call([sys.executable, "-c", check]) == 0
        if found or (not required and spec in skipped):
            continue
        print(f"[setup] Installing {spec} ...")
        rc = subprocess.call([sys.executable, "-m", "pip", "install", "--no-cache-dir", spec]
                             + (["--index-url", "https://download.pytorch.org/whl/cpu"] if spec == "torch" else []))
        if rc != 0 and required:
            sys.exit(f"[setup] Failed to install {spec}. Check the internet connection and free disk space.")
        if rc != 0:
            print(f"[setup] Optional package {spec} not installed (feature disabled).")
            with open(skip_file, "a") as fh:
                fh.write(spec + "\n")
    importlib.invalidate_caches()


_bootstrap()

import base64
import json
import queue
import os
import subprocess
import threading
import time

import cv2
import eel
import numpy as np

try:                                    # buzzer (Raspberry Pi only)
    from gpiozero import TonalBuzzer
    from gpiozero.tones import Tone
except Exception:
    TonalBuzzer = None

try:                                    # offline speech recognition
    from vosk import Model as VoskModel, KaldiRecognizer, SetLogLevel
    SetLogLevel(-1)
except Exception:
    VoskModel = None

try:                                    # new package name
    from ai_edge_litert.interpreter import Interpreter
except ImportError:                     # older name
    from tflite_runtime.interpreter import Interpreter

# ------------------------------------------------------------------ CONFIG
MODEL_PATH   = "models/detect.tflite"
LABELS_PATH  = "models/labelmap.txt"
CAM_INDEX    = 0
CAM_W, CAM_H = 640, 480        # 320x240 is even lighter
NUM_THREADS  = 4               # Pi 4B has 4 cores
SKIP_FRAMES  = 1               # 1 = detect every frame, 2 = every 2nd frame, ...
JPEG_QUALITY = 65
PORT         = 8000

# --- foreign object + buzzer ---
BUZZER_PIN       = 18          # passive buzzer on GPIO18 (BCM numbering)
BUZZER_FREQ      = 880         # Hz (gpiozero TonalBuzzer default range is 220-880)
ALLOWED_DEFAULT  = ["person"]  # expected objects, everything else is "foreign"
FOREIGN_FRAMES   = 10          # consecutive frames before the alarm starts  [patch-buzzer]
ALARM_HOLD      = float(os.environ.get("ALARM_HOLD", "1.0"))   # buzzer stops this many seconds after the last foreign detection  [patch-alarm-stop]
_alarm_log = {"on": False, "seen": 0.0}                                   # [patch-alarm-stop]
ALARM_MIN_CONF   = float(os.environ.get("ALARM_MIN_CONF", "0.55"))   # weaker foreign detections get a box but no buzzer  [patch-buzzer]
ALARM_UNKNOWN    = os.environ.get("ALARM_UNKNOWN", "on").lower() != "off"  # off = "unknown object" blobs never sound the buzzer  [patch-buzzer]

# --- raw EfficientDet decoding (only used when the model has 2 outputs) ---
RAW_BOX_ORDER  = "yxhw"        # model box order [ty,tx,th,tw]. If boxes look wrong try "xywh"
NMS_IOU        = 0.5
MAX_CANDIDATES = 300

# --- offline voice (Vosk for listening, espeak-ng for speaking) ---
VOSK_MODEL_PATH = "models/vosk-model-small-en-us-0.15"
MIC_DEVICE      = "plughw:CARD=WEBCAM,DEV=0"    # see `arecord -L`
TTS_SPEED       = 150          # espeak-ng words per minute

# Output order of the SSD "postprocess" tflite models:
# 0 = boxes [ymin,xmin,ymax,xmax], 1 = classes, 2 = scores, 3 = count
OUT_BOXES, OUT_CLASSES, OUT_SCORES = 0, 1, 2

# BGR box colours (green, cyan, yellow, orange, magenta, blue)
PALETTE = [(80, 230, 60), (230, 220, 0), (0, 210, 255),
           (0, 140, 255), (255, 90, 200), (255, 140, 60)]

# ------------------------------------------------------------------ MODEL
# [patch.mjs] model-check
for _p in (MODEL_PATH, LABELS_PATH):
    if not os.path.isfile(_p):
        raise SystemExit(f"Missing model file: {_p}\nRun:  node patch.mjs   (downloads the default COCO model)")
with open(LABELS_PATH) as f:
    LABELS = [line.strip() for line in f if line.strip()]
if LABELS and LABELS[0] == "???":
    LABELS.pop(0)                       # so that class 0 = person

interpreter = Interpreter(model_path=MODEL_PATH, num_threads=NUM_THREADS)
interpreter.allocate_tensors()
in_det  = interpreter.get_input_details()[0]
out_det = interpreter.get_output_details()
IN_H, IN_W = int(in_det["shape"][1]), int(in_det["shape"][2])
IS_FLOAT = in_det["dtype"] == np.float32

# 90-class COCO output with 80 real names: some ids are unused
_COCO_UNUSED = {12, 26, 29, 30, 45, 66, 68, 69, 71, 83}
LABEL_MAP = None
if len(LABELS) == 80:
    _ids = [i for i in range(1, 91) if i not in _COCO_UNUSED]
    LABEL_MAP = {i - 1: LABELS[k] for k, i in enumerate(_ids)}


def make_anchors(h, w, min_level=3, max_level=7, num_scales=3,
                 ratios=(1.0, 2.0, 0.5), anchor_scale=4.0):
    """EfficientDet anchors as [center_y, center_x, height, width] in pixels."""
    out = []
    for lvl in range(min_level, max_level + 1):
        stride = 2 ** lvl
        ys = stride / 2 + stride * np.arange(int(np.ceil(h / stride)))
        xs = stride / 2 + stride * np.arange(int(np.ceil(w / stride)))
        xv, yv = np.meshgrid(xs, ys)
        xv, yv = xv.reshape(-1), yv.reshape(-1)
        per = []
        for sc in range(num_scales):
            for r in ratios:
                base = anchor_scale * stride * 2 ** (sc / num_scales)
                ah, aw = base / np.sqrt(r), base * np.sqrt(r)
                per.append(np.stack([yv, xv, np.full_like(yv, ah), np.full_like(xv, aw)], 1))
        out.append(np.stack(per, 1).reshape(-1, 4))
    return np.concatenate(out).astype(np.float32)


def nms_np(boxes, scores, thr):
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        a_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        a_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(a_i + a_r - inter, 1e-6)
        order = rest[iou < thr]
    return keep


# Raw model = 2 outputs (boxes [1,N,4] + class scores [1,N,C], no built-in NMS)
RAW = len(out_det) == 2
if RAW:
    BOX_I = [i for i, o in enumerate(out_det) if o["shape"][-1] == 4][0]
    CLS_I = 1 - BOX_I
    ANCHORS = make_anchors(IN_H, IN_W)
    if len(ANCHORS) != int(out_det[BOX_I]["shape"][1]):
        raise RuntimeError(f"Anchor count {len(ANCHORS)} != model boxes {out_det[BOX_I]['shape'][1]}")
print(f"[model] {'RAW EfficientDet (decoding in Python)' if RAW else 'post-processed SSD'}, "
      f"input {IN_W}x{IN_H}, {len(LABELS)} labels")

# ------------------------------------------------------------------ STATE
lock = threading.Lock()          # protects `state`
frame_lock = threading.Lock()    # protects `latest`
latest = {"frame": None, "seq": 0}
state = {
    "cam_index": CAM_INDEX, "conf": 0.45, "detect": True,
    "reopen": True, "running": True,
    "status": "Starting camera...",
    "frame_id": 0, "image": "", "detections": [], "fps": 0.0,
    "allowed": set(ALLOWED_DEFAULT), "alarm": False, "muted": False,
    "silence_until": 0.0, "test_until": 0.0, "foreign_streak": 0,
    "voice_on": False, "voice_status": "off", "heard": [], "speaking_until": 0.0,
}


def detect_post(frame, conf_thr):
    h, w = frame.shape[:2]
    img = cv2.cvtColor(cv2.resize(frame, (IN_W, IN_H)), cv2.COLOR_BGR2RGB)
    data = np.expand_dims(img, 0)
    if IS_FLOAT:
        data = (data.astype(np.float32) - 127.5) / 127.5
    elif in_det["dtype"] == np.int8:
        data = (data.astype(np.int16) - 128).astype(np.int8)
    interpreter.set_tensor(in_det["index"], data)
    interpreter.invoke()

    boxes   = interpreter.get_tensor(out_det[OUT_BOXES]["index"])[0]
    classes = interpreter.get_tensor(out_det[OUT_CLASSES]["index"])[0]
    scores  = interpreter.get_tensor(out_det[OUT_SCORES]["index"])[0]

    results = []
    for box, cls, score in zip(boxes, classes, scores):
        if score < conf_thr:
            continue
        cls = int(cls)
        name = label_for(cls)
        if name == "???":
            continue
        ymin, xmin, ymax, xmax = box
        results.append({
            "label": name, "conf": round(float(score), 2), "cls": cls,
            "foreign": name.lower() not in state["allowed"],
            "box": (int(max(xmin, 0) * w), int(max(ymin, 0) * h),
                    int(min(xmax, 1) * w), int(min(ymax, 1) * h)),
        })
    return results


def label_for(cls):
    if LABEL_MAP is not None:
        return LABEL_MAP.get(cls, "???")
    return LABELS[cls] if 0 <= cls < len(LABELS) else str(cls)


def _deq(i, arr):
    """Dequantize int8/uint8 model outputs to float32."""
    if arr.dtype == np.float32:
        return arr
    scale, zero = out_det[i]["quantization"]
    arr = arr.astype(np.float32)
    return (arr - zero) * scale if scale else arr


def detect_raw(frame, conf_thr):
    h, w = frame.shape[:2]
    scale = min(IN_W / w, IN_H / h)                    # letterbox, keep aspect ratio
    nw, nh = int(round(w * scale)), int(round(h * scale))
    canvas = np.full((IN_H, IN_W, 3), 127, np.uint8)
    canvas[:nh, :nw] = cv2.cvtColor(cv2.resize(frame, (nw, nh)), cv2.COLOR_BGR2RGB)
    data = np.expand_dims(canvas, 0)
    if IS_FLOAT:
        data = (data.astype(np.float32) - 127.5) / 127.5
    elif in_det["dtype"] == np.int8:
        data = (data.astype(np.int16) - 128).astype(np.int8)
    interpreter.set_tensor(in_det["index"], data)
    interpreter.invoke()

    raw_boxes = _deq(BOX_I, interpreter.get_tensor(out_det[BOX_I]["index"])[0])
    raw_cls = _deq(CLS_I, interpreter.get_tensor(out_det[CLS_I]["index"])[0])
    if raw_cls.min() < 0 or raw_cls.max() > 1:         # logits -> probabilities
        raw_cls = 1 / (1 + np.exp(-raw_cls))

    best = raw_cls.max(1)
    idx = np.where(best > conf_thr)[0]
    if idx.size == 0:
        return []
    if idx.size > MAX_CANDIDATES:
        idx = idx[np.argsort(best[idx])[::-1][:MAX_CANDIDATES]]
    cls_ids = raw_cls[idx].argmax(1)
    scores = best[idx]

    if RAW_BOX_ORDER == "xywh":
        tx, ty, tw, th = raw_boxes[idx].T
    else:
        ty, tx, th, tw = raw_boxes[idx].T
    ya, xa, ha, wa = ANCHORS[idx].T
    yc, xc = ty * ha + ya, tx * wa + xa
    hh, ww = np.exp(np.clip(th, None, 4.1)) * ha, np.exp(np.clip(tw, None, 4.1)) * wa
    boxes = np.stack([(xc - ww / 2) / scale, (yc - hh / 2) / scale,
                      (xc + ww / 2) / scale, (yc + hh / 2) / scale], 1)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)

    results = []
    for c in np.unique(cls_ids):
        m = np.where(cls_ids == c)[0]
        for k in nms_np(boxes[m], scores[m], NMS_IOU):
            name = label_for(int(c))
            if name == "???":
                continue
            x1, y1, x2, y2 = boxes[m][k].astype(int)
            results.append({"label": name, "conf": round(float(scores[m][k]), 2), "cls": int(c),
                            "foreign": name.lower() not in state["allowed"],
                            "box": (int(x1), int(y1), int(x2), int(y2))})
    return results


# [patch-detect] begin
# Better detection: letterbox + gray margin (objects cut by the frame edge), mirrored/tilted extra pass (tilted objects),
# all passes merged with NMS. Env: DETECT_TTA=off, DETECT_PAD, DETECT_TILT, DETECT_LEGACY=1
DETECT_LEGACY  = os.environ.get("DETECT_LEGACY") == "1"
DETECT_TTA     = os.environ.get("DETECT_TTA", "auto").lower()
DETECT_PAD     = max(0.0, min(0.4, float(os.environ.get("DETECT_PAD", "0.12"))))
DETECT_TILT    = float(os.environ.get("DETECT_TILT", "15"))
DETECT_MIN_FPS = 3.0                 # the extra pass is skipped while the frame rate is below this
_FRAME_WH = [CAM_W, CAM_H]
_pass_no = [0]
_new_failed = [False]


def _letterbox(frame):
    """Keep the aspect ratio and put the frame in the middle of a gray square with a margin all around."""
    h, w = frame.shape[:2]
    s = min(IN_W / (w * (1 + 2 * DETECT_PAD)), IN_H / (h * (1 + 2 * DETECT_PAD)))
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    ox, oy = (IN_W - nw) // 2, (IN_H - nh) // 2
    canvas = np.full((IN_H, IN_W, 3), 127, np.uint8)
    canvas[oy:oy + nh, ox:ox + nw] = cv2.cvtColor(cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA),
                                                  cv2.COLOR_BGR2RGB)
    return canvas, (ox, oy, nw / w, nh / h)


def _apply_variant(canvas, variant):
    kind, angle = variant
    if kind == "flip":
        return np.ascontiguousarray(canvas[:, ::-1]), None
    if kind == "rot":
        m = cv2.getRotationMatrix2D((IN_W / 2.0, IN_H / 2.0), angle, 1.0)
        img = cv2.warpAffine(canvas, m, (IN_W, IN_H), flags=cv2.INTER_LINEAR, borderValue=(127, 127, 127))
        return img, cv2.invertAffineTransform(m)
    return canvas, None


def _to_frame(boxes, variant, inv, geom, w, h):
    """Boxes [x1,y1,x2,y2] in model-input pixels -> frame pixels (undo variant, margin and scale, clamp)."""
    if len(boxes) == 0:
        return boxes.reshape(0, 4)
    b = boxes.astype(np.float32).copy()
    if variant[0] == "flip":
        b[:, [0, 2]] = IN_W - b[:, [2, 0]]
    elif variant[0] == "rot":
        corners = np.stack([b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]]], 1)    # N,4,2
        pts = corners @ inv[:, :2].T + inv[:, 2]
        b = np.concatenate([pts.min(1), pts.max(1)], 1)
    ox, oy, sx, sy = geom
    b[:, [0, 2]] = (b[:, [0, 2]] - ox) / sx
    b[:, [1, 3]] = (b[:, [1, 3]] - oy) / sy
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
    return b


def _infer(img, conf_thr):
    """Run the model on an RGB uint8 square. Returns boxes (model-input px), scores, class ids."""
    data = np.expand_dims(img, 0)
    if IS_FLOAT:
        data = (data.astype(np.float32) - 127.5) / 127.5
    elif in_det["dtype"] == np.int8:
        data = (data.astype(np.int16) - 128).astype(np.int8)
    interpreter.set_tensor(in_det["index"], data)
    interpreter.invoke()
    empty = (np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int32))
    if not RAW:                                                  # model with built-in NMS
        boxes = interpreter.get_tensor(out_det[OUT_BOXES]["index"])[0]
        classes = interpreter.get_tensor(out_det[OUT_CLASSES]["index"])[0]
        scores = interpreter.get_tensor(out_det[OUT_SCORES]["index"])[0]
        keep = scores >= conf_thr
        if not keep.any():
            return empty
        b = boxes[keep]                                          # [ymin, xmin, ymax, xmax], 0..1
        return (np.stack([b[:, 1] * IN_W, b[:, 0] * IN_H, b[:, 3] * IN_W, b[:, 2] * IN_H], 1).astype(np.float32),
                scores[keep].astype(np.float32), classes[keep].astype(np.int32))
    raw_boxes = _deq(BOX_I, interpreter.get_tensor(out_det[BOX_I]["index"])[0])
    raw_cls = _deq(CLS_I, interpreter.get_tensor(out_det[CLS_I]["index"])[0])
    if raw_cls.min() < 0 or raw_cls.max() > 1:
        raw_cls = 1 / (1 + np.exp(-raw_cls))
    best = raw_cls.max(1)
    idx = np.where(best > conf_thr)[0]
    if idx.size == 0:
        return empty
    if idx.size > MAX_CANDIDATES:
        idx = idx[np.argsort(best[idx])[::-1][:MAX_CANDIDATES]]
    if RAW_BOX_ORDER == "xywh":
        tx, ty, tw, th = raw_boxes[idx].T
    else:
        ty, tx, th, tw = raw_boxes[idx].T
    ya, xa, ha, wa = ANCHORS[idx].T
    yc, xc = ty * ha + ya, tx * wa + xa
    hh, ww = np.exp(np.clip(th, None, 4.1)) * ha, np.exp(np.clip(tw, None, 4.1)) * wa
    boxes = np.stack([xc - ww / 2, yc - hh / 2, xc + ww / 2, yc + hh / 2], 1).astype(np.float32)
    return boxes, best[idx].astype(np.float32), raw_cls[idx].argmax(1).astype(np.int32)


def _box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _inside(a, b):
    """True when most of box a lies inside box b, or most of b inside a."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    small = max(min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])), 1e-6)
    return inter / small > 0.7


def _variants():
    """Normal pass every frame, plus one extra pass (mirror / tilt right / tilt left) when the frame rate allows it."""
    out = [("none", 0.0)]
    fps = state.get("fps", 0.0)
    if DETECT_TTA != "off" and (fps == 0 or fps >= DETECT_MIN_FPS):
        extra = [("flip", 0.0), ("rot", DETECT_TILT), ("rot", -DETECT_TILT)]
        out.append(extra[_pass_no[0] % len(extra)])
        _pass_no[0] += 1
    return out


def _detect_new(frame, conf_thr):
    h, w = frame.shape[:2]
    _FRAME_WH[0], _FRAME_WH[1] = w, h
    canvas, geom = _letterbox(frame)
    all_b, all_s, all_c, all_t = [], [], [], []
    for variant in _variants():
        img, inv = _apply_variant(canvas, variant)
        b, s, c = _infer(img, conf_thr)
        b = _to_frame(b, variant, inv, geom, w, h)
        all_b.append(b)
        all_s.append(s)
        all_c.append(c)
        all_t.append(np.full(len(s), variant[0] == "rot"))
    boxes, scores, cls, tilted = (np.concatenate(a) for a in (all_b, all_s, all_c, all_t))
    ok = ((boxes[:, 2] - boxes[:, 0]) >= 2) & ((boxes[:, 3] - boxes[:, 1]) >= 2)
    boxes, scores, cls, tilted = boxes[ok], scores[ok], cls[ok], tilted[ok]
    results = []
    for c in np.unique(cls):
        name = label_for(int(c))
        if name == "???":
            continue
        m = np.where(cls == c)[0]
        pb, ps = boxes[m][~tilted[m]], scores[m][~tilted[m]]      # normal + mirrored passes: exact boxes
        tb, ts = boxes[m][tilted[m]], scores[m][tilted[m]]        # tilted pass: loose boxes, only used for objects the others missed
        keep_b = [pb[k] for k in nms_np(pb, ps, NMS_IOU)] if len(pb) else []
        keep_s = [ps[k] for k in nms_np(pb, ps, NMS_IOU)] if len(pb) else []
        for k in (nms_np(tb, ts, NMS_IOU) if len(tb) else []):
            if any(_box_iou(tb[k], kb) > 0.2 or _inside(tb[k], kb) for kb in keep_b):
                continue                                           # same object as a box we already have
            keep_b.append(tb[k])
            keep_s.append(ts[k])
        for kb, ks in zip(keep_b, keep_s):
            x1, y1, x2, y2 = kb.astype(int)
            results.append({"label": name, "conf": round(float(ks), 2), "cls": int(c),
                            "foreign": name.lower() not in state["allowed"],
                            "box": (int(x1), int(y1), int(x2), int(y2))})
    return results


# [patch-yolo] begin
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


def _detect_tflite(frame, conf_thr):
    if not DETECT_LEGACY and not _new_failed[0]:
        try:
            return _detect_new(frame, conf_thr)
        except Exception as e:
            _new_failed[0] = True                                # never spam the log: use the old code from now on
            print("[detect] new detection failed, using the old code:", repr(e), flush=True)
    return detect_raw(frame, conf_thr) if RAW else detect_post(frame, conf_thr)
# [patch-detect] end


def draw_box(frame, x1, y1, x2, y2, label, color):
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    top = max(y1 - th - bl - 6, 0)
    cv2.rectangle(frame, (x1, top), (x1 + tw + 10, top + th + bl + 6), color, -1)
    cv2.putText(frame, label, (x1 + 5, top + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (10, 10, 10), 2, cv2.LINE_AA)


# ------------------------------------------------------------------ THREAD 1: capture
# [patch.mjs] usb-camera-search
_SKIP_CAM = ("pispbe", "rp1-cfe", "rpi-hevc", "hevc", "bcm2835-codec", "bcm2835-isp",
             "codec", "unicam", "m2m")          # Pi 5/4 internal nodes - never a webcam


def _camera_nodes():
    """Indexes of real capture devices (first node of each camera), read from sysfs."""
    base = "/sys/class/video4linux"
    if not os.path.isdir(base):                 # not Linux (Windows/macOS): just try a few indexes
        return list(range(5))
    nodes = []
    for d in sorted(os.listdir(base), key=lambda s: int(s[5:]) if s[5:].isdigit() else 0):
        if not d.startswith("video") or not d[5:].isdigit():
            continue
        try:
            with open(os.path.join(base, d, "name")) as f:
                name = f.read().strip().lower()
            with open(os.path.join(base, d, "index")) as f:
                idx = f.read().strip()
        except OSError:
            continue
        if idx != "0" or any(s in name for s in _SKIP_CAM):
            continue
        nodes.append(int(d[5:]))
    return nodes


def find_camera(prefer=0, max_index=32):
    nodes = _camera_nodes()
    if prefer in nodes:
        nodes.remove(prefer)
        nodes.insert(0, prefer)
    for i in nodes:
        c = cv2.VideoCapture(i, cv2.CAP_V4L2 if os.name != "nt" else cv2.CAP_ANY)
        got = c.isOpened() and c.read()[0]
        c.release()
        if got:
            return i
    if not getattr(find_camera, "warned", False):
        find_camera.warned = True
        print("[camera] No USB webcam found. Plug it in, then check:  ls /dev/video*   and   v4l2-ctl --list-devices")
    return None


def capture_loop():
    """Reads the camera as fast as possible and keeps only the newest frame."""
    cap, last_scan = None, 0.0
    state.setdefault("cam_auto", True)
    while state["running"]:
        if state["reopen"]:
            if cap is not None:
                cap.release()
            cap = cv2.VideoCapture(state["cam_index"], cv2.CAP_V4L2 if os.name != "nt" else cv2.CAP_ANY)  # [patch.mjs] v4l2-open
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            state["reopen"] = False

        ok, frame = cap.read() if (cap is not None and cap.isOpened()) else (False, None)
        if not ok:
            with lock:
                state["status"] = f"No camera found at index {state['cam_index']}"
                state["detections"] = []
            with frame_lock:
                latest["frame"] = None
            state["alarm"], state["foreign_streak"] = False, 0
            if cap is not None:
                cap.release()                        # free the device before scanning
            if state["cam_auto"] and time.time() - last_scan > 5:
                last_scan = time.time()
                idx = find_camera(state["cam_index"])
                if idx is not None:
                    state["cam_index"] = idx
                    print("[camera] using /dev/video%d" % idx)
            time.sleep(1)
            state["reopen"] = True
            continue

        with frame_lock:
            latest["frame"] = frame
            latest["seq"] += 1
    if cap is not None:
        cap.release()


# [patch.mjs] confirm-filter
from collections import deque
CONFIRM_WINDOW, CONFIRM_HITS = 5, 2    # a detection must show up in 2 of the last 5 frames  [patch-detect]
MIN_BOX_FRAC = 0.01                    # ignore boxes smaller than 1% of the frame
_hist = deque(maxlen=CONFIRM_WINDOW)


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _big_enough(d, frame_area):                             # [patch-detect] partial objects at the frame edge may be smaller
    if d["label"] == "unknown object":
        return True
    x1, y1, x2, y2 = d["box"]
    area = (x2 - x1) * (y2 - y1)
    fw, fh = _FRAME_WH
    at_edge = x1 <= 3 or y1 <= 3 or x2 >= fw - 3 or y2 >= fh - 3
    return area >= (0.002 if at_edge else MIN_BOX_FRAC) * frame_area


def confirm(dets, frame_area):
    """Drop tiny boxes and one-frame ghosts: keep a detection only if the same label was seen
    at roughly the same place in enough of the recent frames."""
    dets = [d for d in dets if _big_enough(d, frame_area)]    # [patch-detect]
    _hist.append(dets)
    return [d for d in dets
            if sum(any(p["label"] == d["label"] and _iou(p["box"], d["box"]) > 0.3 for p in past)
                   for past in _hist) >= CONFIRM_HITS]


# [patch-register] unknown-objects
UNKNOWN_LABEL = "unknown object"
UNKNOWN_COLOUR_DIFF = 40        # colour change (0-255, strongest of B/G/R) that counts as "different from the empty scene"
UNKNOWN_MIN_FRAC = 0.004        # a changed area must cover at least 0.4% of the frame (a coin is ~1%)
UNKNOWN_COVERED = 0.4           # ignore it if a recognised object (bottle, phone...) already covers this much of it
UNKNOWN_CHROMA = 25             # in front of a person only clearly COLOURFUL objects count (raise if you still get false boxes)
BG_FRAMES = 15                  # frames averaged to learn the empty scene
_bg = {"img": None, "acc": None, "n": 0, "learning": False}


def _bg_prep(frame):
    small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)   # half size = 4x faster on a Pi
    return cv2.GaussianBlur(small, (9, 9), 0).astype(np.float32)        # colour, so a red brush on a dark mat is seen


def _bg_status():
    return "learning" if _bg["learning"] else ("ready" if _bg["img"] is not None else "none")


def _with_unknown(frame, dets):
    """Recognised detections + red boxes for anything new that the model cannot name."""
    if _bg["learning"]:
        if any(d["label"] == "person" for d in dets):    # never memorise a person as part of the scene
            _bg.update(acc=None, n=0)
            return dets
        g = _bg_prep(frame)
        _bg["acc"] = g if _bg["acc"] is None else _bg["acc"] + g
        _bg["n"] += 1
        if _bg["n"] >= BG_FRAMES:
            _bg["img"] = _bg["acc"] / _bg["n"]
            _bg["learning"] = False
            print("[unknown] empty scene learned")
        return dets
    if _bg["img"] is None:
        return dets
    try:
        return dets + unknown_blobs(frame, dets)
    except Exception as e:
        print("Unknown-object error:", repr(e))
        return dets


def _blob_boxes(mask):
    """Clean a half-size change mask and return [(x, y, w, h, fill)] boxes in half-size pixels."""
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        out.append((x, y, bw, bh, float(cv2.contourArea(c)) / max(bw * bh, 1)))
    return out


def _beside_people(fg, cur, people, k):
    """Inside a person's box shape and brightness are unreliable (face, folds, shadows), so only keep
    changes whose COLOUR is clearly unlike both their skin and their clothes."""
    ch, cw = fg.shape
    inside = np.zeros_like(fg)
    zone = np.zeros_like(fg)
    ycc = cv2.cvtColor(np.clip(cur, 0, 255).astype(np.uint8), cv2.COLOR_BGR2YCrCb)
    chroma = ycc[:, :, 1:].astype(np.float32)                                # colour only, ignores shading
    colourful = np.linalg.norm(chroma - 128, axis=2) > UNKNOWN_CHROMA
    skin = cv2.inRange(ycc, (0, 133, 77), (255, 173, 127)) > 0
    for (x1, y1, x2, y2) in people:
        mx, my = int((x2 - x1) * 0.1 / k), int((y2 - y1) * 0.1 / k)
        X1, Y1 = max(int(x1 / k) - mx, 0), max(int(y1 / k) - my, 0)
        X2, Y2 = min(int(x2 / k) + mx, cw), min(int(y2 / k) + my, ch)
        if X2 - X1 < 4 or Y2 - Y1 < 4:
            continue
        zone[Y1:Y2, X1:X2] = 255
        c, changed = chroma[Y1:Y2, X1:X2], fg[Y1:Y2, X1:X2] > 0
        keep = changed & colourful[Y1:Y2, X1:X2]
        torso = changed.copy()
        torso[:int(0.6 * (Y2 - Y1))] = False                                 # lower part of the box = clothes
        for sample in (torso, changed & skin[Y1:Y2, X1:X2]):
            if sample.sum() > 50:
                keep &= np.linalg.norm(c - np.median(c[sample], axis=0), axis=2) > UNKNOWN_CHROMA
        inside[Y1:Y2, X1:X2] = np.maximum(inside[Y1:Y2, X1:X2], keep.astype(np.uint8) * 255)
    return inside, zone


def unknown_blobs(frame, dets):
    h, w = frame.shape[:2]
    cur, ref = _bg_prep(frame), _bg["img"]
    k = 2.0                                          # the comparison runs at half size
    if cur.shape != ref.shape:                       # camera / resolution changed: scene must be re-learned
        return []
    diff = cur - ref
    people = [d["box"] for d in dets if d["label"] == "person"]
    away = np.ones(diff.shape[:2], bool)             # pixels not covered by a person
    for (x1, y1, x2, y2) in people:
        away[max(int(y1 / k), 0):int(y2 / k), max(int(x1 / k), 0):int(x2 / k)] = False
    enough = away.mean() > 0.08                      # measure lighting on the background, not on the person
    if enough:
        diff = diff - np.median(diff[away], axis=0)
    diff = np.abs(diff)
    fg = (diff.max(axis=2) > UNKNOWN_COLOUR_DIFF).astype(np.uint8) * 255
    if enough and (fg[away] > 0).mean() > 0.5:                     # most of the image changed: camera moved or lights flipped
        return []
    named = [d["box"] for d in dets if d["label"] != "person"]
    if people:
        inside, zone = _beside_people(fg, cur, people, k)
        fg = np.maximum(cv2.bitwise_and(fg, cv2.bitwise_not(zone)), inside)
    out = []
    for (bx, by, bw, bh, fill) in _blob_boxes(fg):
        x, y, bw, bh = int(bx * k), int(by * k), int(bw * k), int(bh * k)    # back to full-frame pixels
        area = bw * bh
        if area < UNKNOWN_MIN_FRAC * w * h:
            continue
        covered = 0.0
        for (x1, y1, x2, y2) in named:               # something the model already named (bottle, phone...)
            ix = max(0, min(x + bw, x2) - max(x, x1))
            iy = max(0, min(y + bh, y2) - max(y, y1))
            covered = max(covered, ix * iy / float(area))
        if covered >= UNKNOWN_COVERED:
            continue
        out.append({"label": UNKNOWN_LABEL, "conf": 1.0, "cls": -1, "foreign": True,
                    "box": (x, y, x + bw, y + bh)})
    return out


@eel.expose
def learn_background():
    """Memorise the empty scene (keep the camera view free of the things you want to catch)."""
    if not state["detect"]:
        return "Resume detection first."
    _bg.update(img=None, acc=None, n=0, learning=True)
    return "Learning the empty scene. Keep the view clear for a moment."


@eel.expose
def forget_background():
    _bg.update(img=None, acc=None, n=0, learning=False)
    return True


# ------------------------------------------------------------------ THREAD 2: detect + encode
def process_loop():
    last_seq, count, fps, last_t = -1, 0, 0.0, time.time()
    cached = []
    while state["running"]:
        with frame_lock:
            frame, seq = latest["frame"], latest["seq"]
        if frame is None or seq == last_seq:
            time.sleep(0.005)
            continue
        last_seq = seq
        frame = frame.copy()
        count += 1

        if state["detect"]:
            if count % SKIP_FRAMES == 0:
                try:
                    cached = confirm(_with_unknown(frame, detect(frame, state["conf"])), frame.shape[0] * frame.shape[1])  # [patch.mjs] confirm-use # [patch-register] unknown-use
                except Exception as e:
                    print("Detection error:", repr(e))
                    cached = []
        else:
            cached = []

        # alarm logic: foreign object must stay in view for a few frames
        has_foreign = any(d["foreign"] and (d["conf"] >= ALARM_MIN_CONF if d["cls"] != -1 else ALARM_UNKNOWN) for d in cached)  # [patch-buzzer]
        _why = [d for d in cached if d["foreign"] and (d["conf"] >= ALARM_MIN_CONF if d["cls"] != -1 else ALARM_UNKNOWN)]  # [patch-alarm-stop]
        if has_foreign:
            _alarm_log["seen"] = time.time()
            state["foreign_seen"] = _alarm_log["seen"]
        state["foreign_streak"] = state["foreign_streak"] + 1 if has_foreign else 0
        state["alarm"] = state["foreign_streak"] >= FOREIGN_FRAMES

        if state["alarm"] and not _alarm_log["on"]:  # [patch-alarm-stop]
            print("[alarm] ON  <- " + ", ".join("%s %.2f" % (d["label"], d["conf"]) for d in _why[:4]))
        if not state["alarm"] and _alarm_log["on"]:
            print("[alarm] OFF")
        _alarm_log["on"] = state["alarm"]
        for d in cached:
            x1, y1, x2, y2 = d["box"]
            if d["foreign"]:
                draw_box(frame, x1, y1, x2, y2, f'! {d["label"]} {d["conf"]:.2f}', (60, 60, 255))
            else:
                draw_box(frame, x1, y1, x2, y2, f'{d["label"]} {d["conf"]:.2f}',
                         PALETTE[d["cls"] % len(PALETTE)])

        now = time.time()
        fps = (1 / max(now - last_t, 1e-6)) if fps == 0 else fps * 0.9 + (1 / max(now - last_t, 1e-6)) * 0.1
        last_t = now

        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if ok:
            with lock:
                state["image"] = base64.b64encode(buf).decode("ascii")
                state["detections"] = [{"label": d["label"], "conf": d["conf"], "cls": d["cls"], "foreign": d["foreign"]} for d in cached]
                state["fps"] = round(fps, 1)
                state["frame_id"] += 1
                state["status"] = "Detecting objects" if state["detect"] else "Detection paused"


# ------------------------------------------------------------------ EEL API
heard_q = queue.Queue()


def _drain_heard():
    items = []
    while True:
        try:
            items.append(heard_q.get_nowait())
        except queue.Empty:
            return items


@eel.expose
def get_frame(last_id=-1):
    with lock:
        new = state["frame_id"] != last_id
        return {
            "id": state["frame_id"],
            "image": state["image"] if new else None,
            "detections": state["detections"],
            "fps": state["fps"],
            "status": state["status"],
            "detect": state["detect"],
            "cam_index": state["cam_index"],
            "alarm": state["alarm"],
            "muted": state["muted"],
            "silenced": time.time() < state["silence_until"],
            "bg": _bg_status(),   # [patch-register] unknown-status
            "allowed": sorted(state["allowed"]),
            "registered_ver": _reg_ver[0],   # [patch-register] register-items-version
            "voice": state["voice_status"],
            "heard": _drain_heard(),
            "model": model_name(),   # [patch-yolo]
        }


@eel.expose
def set_confidence(value):
    state["conf"] = max(0.05, min(0.95, float(value)))
    return state["conf"]


@eel.expose
def set_detection(enabled):
    state["detect"] = bool(enabled)
    return state["detect"]


@eel.expose
def set_camera(index):
    state["cam_index"] = int(index)
    state["cam_auto"] = False
    state["reopen"] = True
    return state["cam_index"]


@eel.expose
def list_cameras(max_test=32):
    # [patch.mjs] list-cameras
    found = [state["cam_index"]]            # the capture thread already holds this one
    for i in _camera_nodes():               # real capture devices only (read from sysfs, no probing)
        if i not in found:
            found.append(i)
    return sorted(found)


@eel.expose
def set_allowed(names):
    """Expected objects. Anything not in this list is treated as foreign."""
    state["allowed"] = {n.strip().lower() for n in names if n.strip()}
    return sorted(state["allowed"])


@eel.expose
def set_mute(flag):
    state["muted"] = bool(flag)
    return state["muted"]


@eel.expose
def silence(seconds=15):
    state["silence_until"] = time.time() + float(seconds)
    return True


@eel.expose
def test_buzzer():
    state["test_until"] = time.time() + 2
    return True


# [patch-register] register-items-backend
REGISTERED_FILE = os.path.join(HERE, "registered_items.json")
registered = []                       # [{"id": 1, "name": "screwdriver", "time": "2025-01-31 14:05:09"}, ...]
_reg_lock = threading.Lock()
_reg_ver = [0]                        # bumped on every change so open pages know to reload the list


def _load_registered():
    try:
        with open(REGISTERED_FILE, encoding="utf-8") as fh:
            data = json.load(fh)
        for it in data:
            if isinstance(it, dict) and it.get("name"):
                registered.append({"id": int(it.get("id", len(registered) + 1)),
                                   "name": str(it["name"])[:40], "time": str(it.get("time", ""))})
        print(f"[register] {len(registered)} manually registered item(s) loaded")
    except FileNotFoundError:
        pass
    except Exception as e:
        print("[register] could not read", REGISTERED_FILE, "-", e)


def _save_registered():
    tmp = REGISTERED_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(registered, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, REGISTERED_FILE)      # atomic: a power cut cannot leave a half-written file


_load_registered()


@eel.expose
def register_item(name):
    """Register a foreign object by name. It then shows up in the dashboard list."""
    name = " ".join(str(name).split())[:40]
    if not name:
        return {"ok": False, "message": "Type the item's name first."}
    with _reg_lock:
        if any(it["name"].lower() == name.lower() for it in registered):
            return {"ok": False, "message": f'"{name}" is already registered.'}
        item = {"id": max([it["id"] for it in registered] + [0]) + 1, "name": name,
                "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        registered.append(item)
        try:
            _save_registered()
        except OSError as e:
            registered.remove(item)
            return {"ok": False, "message": f"Could not save: {e}"}
        _reg_ver[0] += 1
    return {"ok": True, "message": f'Registered "{name}".', "item": item}


@eel.expose
def list_registered():
    with _reg_lock:
        return sorted(registered, key=lambda it: it["id"], reverse=True)    # newest first


@eel.expose
def delete_registered(item_id):
    with _reg_lock:
        keep = [it for it in registered if it["id"] != int(item_id)]
        removed = len(keep) != len(registered)
        if removed:
            registered[:] = keep
            try:
                _save_registered()
            except OSError as e:
                print("[register] could not save:", e)
            _reg_ver[0] += 1
    return removed


# ------------------------------------------------------------------ THREAD 3: buzzer
def buzzer_loop():
    bz = None
    if TonalBuzzer is not None:
        try:
            bz = TonalBuzzer(BUZZER_PIN)
        except Exception as e:
            print("Buzzer unavailable:", e)
    while state["running"]:
        now = time.time()
        alarm = (state["alarm"] and not state["muted"] and now > state["silence_until"]
                 and now - state.get("foreign_seen", 0.0) < ALARM_HOLD)  # [patch-alarm-stop]
        if alarm or now < state["test_until"]:
            if bz:
                bz.play(Tone(frequency=BUZZER_FREQ))
            time.sleep(0.25)
            if bz:
                bz.stop()
            time.sleep(0.15)
        else:
            if bz:                                    # [patch-alarm-stop] make sure the pin is released
                try:
                    bz.stop()
                except Exception:
                    pass
            time.sleep(0.1)
    if bz:
        bz.stop()


# ------------------------------------------------------------------ THREAD 4: offline voice
_speak_proc = None


def _grammar():
    """Only the words Mini-Bot needs: makes recognition faster and more accurate."""
    words = set(("what do you see find look for is there are any how many foreign object objects "
                 "intruder unknown unexpected confirm verify dismiss false alarm ignore stop "
                 "silence quiet buzzer a an the person people").split())
    for name in LABELS:
        for w in name.lower().split():
            if w.isalpha():
                words.add(w)
                words.add(w + "s")
    return json.dumps(sorted(words) + ["[unk]"])


def voice_loop():
    model = rec = proc = None
    while state["running"]:
        if not state["voice_on"]:
            if proc:
                proc.terminate()
                proc.wait()
                proc = None
            if not state["voice_status"].startswith("error"):
                state["voice_status"] = "off"
            time.sleep(0.2)
            continue
        if VoskModel is None:
            state["voice_status"], state["voice_on"] = "error: vosk is not installed (pip install vosk)", False
            continue
        if model is None:
            if not os.path.isdir(VOSK_MODEL_PATH):
                state["voice_status"], state["voice_on"] = f"error: speech model folder not found: {VOSK_MODEL_PATH}", False
                continue
            state["voice_status"] = "loading"
            model = VoskModel(VOSK_MODEL_PATH)
        if rec is None:
            rec = KaldiRecognizer(model, 16000, _grammar())
        if proc is None:
            try:
                proc = subprocess.Popen(
                    ["arecord", "-q", "-D", MIC_DEVICE, "-f", "S16_LE", "-r", "16000", "-c", "1", "-t", "raw"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            except FileNotFoundError:
                state["voice_status"], state["voice_on"] = "error: arecord not found (sudo apt install alsa-utils)", False
                continue
            state["voice_status"] = "listening"

        data = proc.stdout.read(4000)
        if not data:                                    # microphone failed or was unplugged
            state["voice_status"], state["voice_on"] = "error: microphone not available (check arecord -l)", False
            proc.terminate()
            proc.wait()
            proc = None
            continue
        speaking = time.time() < state["speaking_until"] or (_speak_proc is not None and _speak_proc.poll() is None)
        if speaking:                                    # do not listen to our own voice
            continue
        if rec.AcceptWaveform(data):
            text = json.loads(rec.Result()).get("text", "").replace("[unk]", "").strip()
            if text:
                heard_q.put(text)
    if proc:
        proc.terminate()
        proc.wait()


@eel.expose
def set_voice(flag):
    state["voice_on"] = bool(flag)
    if flag:
        state["voice_status"] = "starting"
    return state["voice_status"]


@eel.expose
def speak(text):
    """Offline text-to-speech with espeak-ng."""
    global _speak_proc
    text = str(text)[:300]
    try:
        if _speak_proc is not None and _speak_proc.poll() is None:
            _speak_proc.terminate()
        _speak_proc = subprocess.Popen(["espeak-ng", "-s", str(TTS_SPEED), "--", text], stderr=subprocess.DEVNULL)
        state["speaking_until"] = time.time() + 0.6 + len(text) * 0.09
        return True
    except FileNotFoundError:
        return False


# [patch-tts] mms-voice: the same English voice as Activity 8 (Meta MMS-TTS, facebook/mms-tts-eng)
TTS_MODEL = os.environ.get("TTS_MODEL", "facebook/mms-tts-eng")
TTS_DIR = os.path.join(HERE, "..", "tts-model")          # shared by both apps, not committed
_tts = {"state": "loading", "error": "", "engine": None, "cache": {}}
_tts_lock = threading.Lock()


_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
         "fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_SCALES = ((10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand"))


def int_to_en(n):
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + (" " + _ONES[n % 10] if n % 10 else "")
    if n < 1000:
        return _ONES[n // 100] + " hundred" + (" " + int_to_en(n % 100) if n % 100 else "")
    for size, name in _SCALES:
        if n >= size:
            rest = n % size
            return int_to_en(n // size) + " " + name + (" " + int_to_en(rest) if rest else "")
    return str(n)


def compress_gaps(wav, sr, max_gap=0.18, thresh_db=-40.0, win=0.01):
    """Shorten silences longer than max_gap (seconds) INSIDE a waveform to max_gap.
    MMS/VITS sometimes samples a ~1s pause at a word boundary; this removes it.
    Leading and trailing silence are left untouched."""
    if len(wav) < sr // 10:
        return wav
    h = max(1, int(sr * win))
    n = len(wav) // h
    if n < 3:
        return wav
    env = np.sqrt((wav[: n * h].reshape(n, h) ** 2).mean(axis=1))
    peak = float(env.max())
    if peak <= 0:
        return wav
    quiet = env < peak * (10 ** (thresh_db / 20.0))
    voiced = np.flatnonzero(~quiet)
    if len(voiced) == 0:
        return wav
    first, last = int(voiced[0]), int(voiced[-1])
    keep = int(max_gap / win)
    out, i = [wav[: first * h]], first
    while i <= last:
        j = i
        while j <= last and quiet[j] == quiet[i]:
            j += 1
        seg = wav[i * h : j * h]
        if quiet[i] and (j - i) > keep:
            half = keep * h // 2
            seg = np.concatenate([seg[:half], seg[-half:]])
        out.append(seg)
        i = j
    out.append(wav[(last + 1) * h :])
    return np.concatenate(out).astype(np.float32)


def trim_edges(wav, sr, thresh_db=-40.0, win=0.01, pad=0.02, fade=0.008):
    """Cut leading/trailing near-silence (keeping 'pad' seconds) and add a tiny
    fade in/out so joined chunks don't click."""
    if len(wav) < sr // 20:
        return wav
    h = max(1, int(sr * win))
    n = len(wav) // h
    if n < 2:
        return wav
    env = np.sqrt((wav[: n * h].reshape(n, h) ** 2).mean(axis=1))
    peak = float(env.max())
    if peak <= 0:
        return wav
    voiced = np.flatnonzero(env >= peak * (10 ** (thresh_db / 20.0)))
    if len(voiced) == 0:
        return wav
    a = max(0, int(voiced[0]) * h - int(pad * sr))
    b = min(len(wav), (int(voiced[-1]) + 1) * h + int(pad * sr))
    out = wav[a:b].astype(np.float32).copy()
    f = min(int(fade * sr), len(out) // 2)
    if f > 1:
        ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
        out[:f] *= ramp
        out[-f:] *= ramp[::-1]
    return out


def _tts_words(text):
    """MMS silently drops digits and punctuation, so numbers are spelled out first."""
    import re

    def number(m):
        whole, _, frac = m.group(0).partition(".")
        out = int_to_en(int(whole)) if len(whole) <= 12 else " ".join(_ONES[int(d)] for d in whole)
        if frac:
            out += " point " + " ".join(_ONES[int(d)] for d in frac)
        return " " + out + " "

    text = re.sub(r"\d+(\.\d+)?", number, text.replace("&", " and "))
    text = re.sub(r"[^a-zA-Z0-9\s'-]", " ", text).lower()
    return " ".join(text.split())


def _load_voice():
    try:
        import torch
        from transformers import AutoTokenizer, VitsModel
        print("[tts] loading the voice (first time downloads about 150 MB)...", flush=True)
        try:
            tok = AutoTokenizer.from_pretrained(TTS_MODEL, cache_dir=TTS_DIR, local_files_only=True)
            model = VitsModel.from_pretrained(TTS_MODEL, cache_dir=TTS_DIR, local_files_only=True)
        except OSError:
            tok = AutoTokenizer.from_pretrained(TTS_MODEL, cache_dir=TTS_DIR)
            model = VitsModel.from_pretrained(TTS_MODEL, cache_dir=TTS_DIR)
        model.eval()
        model.noise_scale_duration = 0.1                   # same setting as Activity 8: no long random pauses
        torch.set_num_threads(2)                           # leave cores for the camera
        _tts.update(engine=(tok, model, torch), state="ready")
        print("[tts] voice ready", flush=True)
    except Exception as e:
        _tts.update(state="error", error="%s: %s" % (type(e).__name__, e))
        print("[tts] voice not available:", _tts["error"], flush=True)


# [patch-piper] natural voice: Piper neural text-to-speech (offline, runs well on a Raspberry Pi)
PIPER_VOICE = os.environ.get("PIPER_VOICE", "en_US-lessac-medium")   # try en_US-amy-medium, en_US-ryan-high, en_GB-alba-medium
PIPER_LENGTH = float(os.environ.get("PIPER_LENGTH", "1.0"))          # above 1.0 = slower, below 1.0 = faster
PIPER_DIR = os.path.join(TTS_DIR, "piper")
_piper = {"state": "loading", "error": "", "voice": None, "cache": {}}


def _piper_import(name):                                    # [patch-piper-fix] new package name first, old one as fallback
    for mod in ("piper_tts", "piper"):
        try:
            m = importlib.import_module(mod)
        except ImportError:
            continue
        if hasattr(m, name):
            return getattr(m, name)
    raise ImportError("piper-tts is not installed (pip install piper-tts)")


def _piper_urls():
    lang, *mid, quality = PIPER_VOICE.split("-")             # en_US-lessac-medium -> en_US, lessac, medium
    base = "https://huggingface.co/rhasspy/piper-voices/resolve/main/%s/%s/%s/%s/%s" % (
        lang.split("_")[0], lang, "-".join(mid), quality, PIPER_VOICE)
    return base + ".onnx", base + ".onnx.json"


def _piper_download(model_path):
    import shutil
    import urllib.request
    os.makedirs(PIPER_DIR, exist_ok=True)
    for leftover in os.listdir(PIPER_DIR):                   # [patch-piper-fix] half-downloaded files waste space
        if leftover.endswith(".part"):
            os.remove(os.path.join(PIPER_DIR, leftover))
    if not (os.path.isfile(model_path) and os.path.isfile(model_path + ".json")):
        free = shutil.disk_usage(PIPER_DIR).free
        if free < 150 * 1024 * 1024:
            raise OSError("not enough free disk space for the voice (%d MB free, 150 MB needed). "
                          "Free some space on the Pi, then restart." % (free // (1024 * 1024)))
    for url, dest in zip(_piper_urls(), (model_path, model_path + ".json")):
        if os.path.isfile(dest) and os.path.getsize(dest) > 0:
            continue
        print("[tts] downloading", os.path.basename(dest), "(first time only)...", flush=True)
        with urllib.request.urlopen(url, timeout=90) as r, open(dest + ".part", "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(dest + ".part", dest)                     # never leave a half-downloaded file behind


def _load_piper():
    try:
        PiperVoice = _piper_import("PiperVoice")
        model_path = os.path.join(PIPER_DIR, PIPER_VOICE + ".onnx")
        _piper_download(model_path)
        _piper["voice"] = PiperVoice.load(model_path)
        _piper["state"] = "ready"
        print("[tts] natural voice ready:", PIPER_VOICE, flush=True)
    except Exception as e:
        _piper.update(state="error", error="%s: %s" % (type(e).__name__, e))
        print("[tts] natural voice not available:", _piper["error"], flush=True)


def _piper_text(text):
    import re
    t = str(text).replace("&", " and ")
    t = re.sub(r"[*_`#<>|~^\\]", " ", t)          # markdown/symbols are not spoken
    return " ".join(t.split())[:400]


def _piper_synthesize(text):
    """Return the spoken text as a base64 WAV."""
    import io
    import wave
    with _tts_lock:
        if text in _piper["cache"]:
            return _piper["cache"][text]
        voice = _piper["voice"]
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            if hasattr(voice, "synthesize_wav"):             # piper-tts 1.3+
                try:
                    SynthesisConfig = _piper_import("SynthesisConfig")
                    voice.synthesize_wav(text, w, syn_config=SynthesisConfig(length_scale=PIPER_LENGTH))
                except ImportError:
                    voice.synthesize_wav(text, w)
            else:                                            # older piper-tts
                voice.synthesize(text, w)
        out = base64.b64encode(buf.getvalue()).decode()
        _piper["cache"][text] = out
        while len(_piper["cache"]) > 60:
            _piper["cache"].pop(next(iter(_piper["cache"])))
        return out


def _piper_tts(text):
    spoken = _piper_text(text)
    if not spoken:
        return {"ok": False, "message": "nothing to say."}
    try:
        import gevent                                        # real thread, so the video does not freeze
        return {"ok": True, "wav": gevent.get_hub().threadpool.apply(_piper_synthesize, (spoken,))}
    except Exception as e:
        print("[tts] error:", repr(e))
        return {"ok": False, "message": repr(e)}


def _load_best_voice():
    _load_piper()
    if _piper["voice"] is None and os.environ.get("TTS_FALLBACK") == "mms":   # [patch-piper-fix] old voice only on request
        _load_voice()


def load_voice():
    threading.Thread(target=_load_best_voice, daemon=True).start()


def _synthesize(text):
    """Return the spoken text as base64 WAV."""
    import hashlib
    import io
    import wave
    tok, model, torch = _tts["engine"]
    with _tts_lock:
        if text in _tts["cache"]:
            return _tts["cache"][text]
        inputs = tok(text, return_tensors="pt")
        torch.manual_seed(int(hashlib.sha1(text.encode()).hexdigest(), 16) % (2 ** 31))
        with torch.inference_mode():
            audio = model(**inputs).waveform[0].cpu().numpy().astype(np.float32)
        rate = int(model.config.sampling_rate)
        audio = trim_edges(compress_gaps(audio, rate), rate)
        peak = float(np.abs(audio).max()) if len(audio) else 0.0
        if peak > 0:
            audio = audio / peak * 0.9
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        out = base64.b64encode(buf.getvalue()).decode()
        _tts["cache"][text] = out
        while len(_tts["cache"]) > 60:
            _tts["cache"].pop(next(iter(_tts["cache"])))
        return out


@eel.expose
def tts(text):
    if _piper["voice"] is not None:                          # [patch-piper]
        return _piper_tts(text)
    if _piper["state"] == "loading":
        return {"ok": False, "message": "the natural voice is still loading."}
    if _piper["state"] == "error" and _tts["state"] != "ready":
        return {"ok": False, "message": "natural voice not available (" + _piper["error"] + ")"}
    if _tts["state"] != "ready":
        why = _tts["error"] if _tts["state"] == "error" else "the voice is still loading."
        return {"ok": False, "message": why}
    words = _tts_words(str(text)[:300])
    if not words:
        return {"ok": False, "message": "nothing to say."}
    try:
        import gevent                                      # run in a real thread so the video does not freeze
        return {"ok": True, "wav": gevent.get_hub().threadpool.apply(_synthesize, (words,))}
    except Exception as e:
        print("[tts] error:", repr(e))
        return {"ok": False, "message": repr(e)}


# [patch-mic] browser-mic: the audio comes from the browser, speech is recognised here (offline)
VOSK_URL = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
_vosk = {"model": None, "status": "", "recs": {}, "next": 0}


def _model_dir():
    for p in (VOSK_MODEL_PATH, os.path.join("..", VOSK_MODEL_PATH)):     # app folder or project folder
        if os.path.isfile(os.path.join(p, "am", "final.mdl")):
            return p
    return None


def _download_model():
    import shutil
    import urllib.request
    import zipfile
    tmp = "models/.vosk-download"
    try:
        _vosk["status"] = "downloading"
        print("[voice] downloading the speech model (about 40 MB, first time only)...", flush=True)
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        zpath = os.path.join(tmp, "model.zip")
        with urllib.request.urlopen(VOSK_URL, timeout=60) as r, open(zpath, "wb") as f:
            shutil.copyfileobj(r, f)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(tmp)
        shutil.rmtree(VOSK_MODEL_PATH, ignore_errors=True)               # leftover of a broken copy
        os.replace(os.path.join(tmp, os.path.basename(VOSK_MODEL_PATH)), VOSK_MODEL_PATH)
        _vosk["status"] = ""
        print("[voice] speech model ready")
    except Exception as e:
        _vosk["status"] = "download failed: %s" % e
        print("[voice]", _vosk["status"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def fetch_model_if_missing():
    if VoskModel is not None and not _model_dir() and _vosk["status"] != "downloading":
        _vosk["status"] = "downloading"
        threading.Thread(target=_download_model, daemon=True).start()


@eel.expose
def mic_start():
    if VoskModel is None:
        return {"ok": False, "message": "vosk is not installed. Delete .venv/optional_failed.txt and restart, or: .venv/bin/pip install vosk"}
    if _vosk["model"] is None:
        d = _model_dir()
        if not d:
            failed = _vosk["status"].startswith("download failed")
            msg = _vosk["status"] if failed else "The speech model is still downloading. Try again in a minute."
            fetch_model_if_missing()
            return {"ok": False, "message": msg}
        _vosk["model"] = VoskModel(d)
    _vosk["next"] += 1
    recs = _vosk["recs"]
    words = json.loads(_grammar())                            # [patch-voice] only words the model knows
    known = getattr(_vosk["model"], "vosk_model_find_word", None)
    if known:
        words = [w for w in words if w == "[unk]" or known(w) >= 0]
    recs[_vosk["next"]] = KaldiRecognizer(_vosk["model"], 16000, json.dumps(words))
    while len(recs) > 8:                                  # tabs closed without pressing Stop
        recs.pop(next(iter(recs)))
    return {"ok": True, "id": _vosk["next"]}


@eel.expose
def mic_audio(mic_id, b64):
    """16 kHz mono 16-bit audio from one browser. Returns level, live words and finished command."""
    rec = _vosk["recs"].get(mic_id)
    if rec is None:
        return {"ok": False}
    data = base64.b64decode(b64)
    level = float(np.abs(np.frombuffer(data, np.int16).astype(np.int32)).max()) / 32767 if data else 0.0
    if time.time() < state["speaking_until"]:             # [patch-voice] time limit only: a stuck espeak cannot deafen us
        return {"ok": True, "level": level, "partial": "", "text": "", "paused": True}
    text, partial = "", ""
    last = _vosk.setdefault("last", {})
    clean = lambda s: " ".join(w for w in s.split() if w != "[unk]")
    if rec.AcceptWaveform(data):
        text = clean(json.loads(rec.Result()).get("text", ""))
        last.pop(mic_id, None)
    else:
        partial = clean(json.loads(rec.PartialResult()).get("partial", ""))
        words, count = last.get(mic_id, ("", 0))
        count = count + 1 if partial and partial == words else 0
        last[mic_id] = (partial, count)
        if count >= 5:                                    # same words for about 1.3 s: room noise hid the pause
            text = clean(json.loads(rec.FinalResult()).get("text", ""))
            partial = ""
            last.pop(mic_id, None)
    if text:
        print("[voice] heard:", text, flush=True)
    return {"ok": True, "level": level, "partial": partial, "text": text}


@eel.expose
def mic_stop(mic_id):
    _vosk["recs"].pop(mic_id, None)


# [patch-fix] http-redirect: one port serves https, and plain http:// links are sent there
def _install_https_server(cert, key):
    import re
    import socket
    import ssl
    from gevent import pywsgi

    class Server(pywsgi.WSGIServer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, certfile=cert, keyfile=key, **kwargs)

        def wrap_socket_and_handle(self, sock, address):
            try:
                sock.settimeout(30)
                first = sock.recv(1, socket.MSG_PEEK)                # TLS always starts with byte 0x16
                if first != b"\x16":
                    if first:
                        _to_https(sock)
                    sock.close()
                    return None
                sock.settimeout(None)
                return super().wrap_socket_and_handle(sock, address)
            except (ssl.SSLError, OSError):                          # browser has not accepted the certificate yet
                sock.close()
                return None

    def _to_https(sock):
        text = sock.recv(4096).decode("latin-1")
        line = re.match(r"[A-Z]+ (/[^\s]*) HTTP/", text)
        host = re.search(r"(?im)^Host:[ \t]*([\w.\-\[\]:]+)[ \t]*\r?$", text)
        if line and host:
            sock.sendall(("HTTP/1.1 302 Found\r\nLocation: https://%s%s\r\n"
                          "Content-Length: 0\r\nConnection: close\r\n\r\n" % (host.group(1), line.group(1))).encode("latin-1"))

    pywsgi.WSGIServer = Server


# [patch-mic] https: browsers only allow the microphone on https:// (or localhost)
def enable_https():
    """Serve over HTTPS with a self-signed certificate. Set HTTP=1 to keep plain http."""
    if os.environ.get("HTTP") == "1":
        return "http"
    cert, key = "certs/cert.pem", "certs/key.pem"
    try:
        if not (os.path.isfile(cert) and os.path.isfile(key)):
            os.makedirs("certs", exist_ok=True)
            with open("certs/.gitignore", "w") as f:
                f.write("*\n")                            # never commit the private key
            names = ",".join(["DNS:localhost", "IP:127.0.0.1"] + ["IP:" + i for i in lan_ips()])
            subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825",
                            "-subj", "/CN=pi-vision", "-addext", "subjectAltName=" + names,
                            "-keyout", key, "-out", cert], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        import ssl
        ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(cert, key)   # fail here, not later
        _install_https_server(cert, key)
        return "https"
    except Exception as e:
        print("[https] not available (%r). Microphone will only work on http://localhost" % e)
        return "http"


# ------------------------------------------------------------------ MAIN
def on_close(page, sockets):
    # [patch.mjs] closing a browser tab must not stop the camera/detector
    pass


# [patch.mjs] lan-urls
def lan_ips():
    import socket
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))          # no packet is sent, just picks the active interface
        ips.add(s.getsockname()[0])
        s.close()
    except Exception:
        pass
    try:
        ips.update(socket.gethostbyname_ex(socket.gethostname())[2])
    except Exception:
        pass
    return sorted(i for i in ips if not i.startswith("127."))


def print_urls(scheme="http"):
    print("")
    print("=" * 60)
    print(" Web app is running. Open one of these links in a browser:")
    print(f"   This device : {scheme}://localhost:{PORT}/index.html")
    for ip in lan_ips():
        print(f"   Other device: {scheme}://{ip}:{PORT}/index.html   (same network)")
    print(" Stop with Ctrl+C.")
    print("=" * 60, flush=True)


if __name__ == "__main__":
    eel.init("web")
    threading.Thread(target=capture_loop, daemon=True).start()
    threading.Thread(target=process_loop, daemon=True).start()
    threading.Thread(target=buzzer_loop, daemon=True).start()
    threading.Thread(target=voice_loop, daemon=True).start()
    SCHEME = enable_https()   # [patch-mic] start
    fetch_model_if_missing()
    load_voice()
    print_urls(SCHEME)
    # [patch.mjs] no browser auto-open, reachable from the whole network
    eel.start("index.html", mode=None, host="0.0.0.0", port=PORT, close_callback=on_close)
