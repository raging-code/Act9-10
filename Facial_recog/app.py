"""
Face Recognition Mini-Bot - Python Eel + OpenCV (YuNet detector + SFace recognizer)
Raspberry Pi 4B. Needs OpenCV >= 4.8 (no dlib / PyTorch).

Run:  python app.py
Needs: models/face_detection_yunet_2023mar.onnx
       models/face_recognition_sface_2021dec.onnx
Registered faces are stored in ./faces (one .npy of embeddings + one .jpg per person).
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
    ("cv2", "opencv-python-headless>=4.8", True,
     "import cv2, sys; sys.exit(0 if hasattr(cv2, 'FaceDetectorYN') else 1)"),
    ("eel", "eel", True, None),
    ("numpy", "numpy", True, None),
    ("gpiozero", "gpiozero", False, None),          # buzzer (optional)
    ("vosk", "vosk", False, None),                  # offline voice (optional)
    ("PIL", "pillow", False, None),                 # any image format (TIFF, ...)
    ("pillow_heif", "pillow-heif", False, None),  # HEIC photos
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
import os
import queue
import re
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

# ------------------------------------------------------------------ CONFIG
DET_MODEL = "models/face_detection_yunet_2023mar.onnx"
REC_MODEL = "models/face_recognition_sface_2021dec.onnx"
FACES_DIR = "faces"
CAM_INDEX = 0
CAM_W, CAM_H = 640, 480
SKIP_FRAMES = 1 if IS_PI5 else 2   # analyse every Nth frame (Pi 5 is fast enough for every frame)
JPEG_QUALITY = 65
PORT = 8000
MAX_FACES = 6 if IS_PI5 else 4

MATCH_THRESHOLD = 0.363        # SFace cosine threshold; raise (0.45) for stricter matching
ENROLL_SAMPLES = 5             # photos taken when registering a face
ENROLL_GAP = 0.6               # seconds between samples
ENROLL_TIMEOUT = 30
MAX_SAMPLES = 15               # per person
UNKNOWN_FRAMES = 8             # consecutive frames with an unknown face before the alarm
KNOWN_COOLDOWN, UNKNOWN_COOLDOWN = 15, 8   # seconds between log entries per person

BUZZER_PIN, BUZZER_FREQ = 18, 880
VOSK_MODEL_PATH = "models/vosk-model-small-en-us-0.15"
MIC_DEVICE = "plughw:CARD=WEBCAM,DEV=0"
TTS_SPEED = 150

GREEN, RED, YELLOW = (80, 230, 60), (60, 60, 255), (0, 210, 255)

# ------------------------------------------------------------------ MODELS + FACE DATABASE
for _p in (DET_MODEL, REC_MODEL):
    if not os.path.isfile(_p):
        raise SystemExit(f"Missing model file: {_p} (see the download commands)")
detector = cv2.FaceDetectorYN.create(DET_MODEL, "", (CAM_W, CAM_H), 0.8, 0.3, 500)
recognizer = cv2.FaceRecognizerSF.create(REC_MODEL, "")

db = {}                                 # name -> (n,128) float32 embeddings
db_lock = threading.Lock()


def safe_name(s):
    return re.sub(r"[^A-Za-z0-9 -]", "", str(s)).strip()[:30]


def fpath(name, ext):
    return os.path.join(FACES_DIR, name.replace(" ", "_") + ext)


def load_db():
    os.makedirs(FACES_DIR, exist_ok=True)
    for fn in os.listdir(FACES_DIR):
        if fn.endswith(".npy"):
            try:
                db[fn[:-4].replace("_", " ")] = np.load(os.path.join(FACES_DIR, fn))
            except Exception as e:
                print("Could not load", fn, e)
    print(f"[faces] {len(db)} registered: {sorted(db)}")


def identify(feat):
    f = feat.reshape(-1)
    f = f / (np.linalg.norm(f) + 1e-9)
    best, who = -1.0, "Unknown"
    with db_lock:
        for name, arr in db.items():
            a = arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9)
            s = float((a @ f).max())
            if s > best:
                best, who = s, name
    return (who, best) if best >= MATCH_THRESHOLD else ("Unknown", max(best, 0.0))


def analyse(frame, thr):
    h, w = frame.shape[:2]
    detector.setInputSize((w, h))
    detector.setScoreThreshold(thr)
    _, faces = detector.detect(frame)
    out = []
    if faces is None:
        return out
    for f in faces[:MAX_FACES]:
        x, y, fw, fh = [int(v) for v in f[:4]]
        x1, y1, x2, y2 = max(x, 0), max(y, 0), min(x + fw, w), min(y + fh, h)
        if x2 - x1 < 30 or y2 - y1 < 30:
            continue
        aligned = recognizer.alignCrop(frame, f)
        feat = recognizer.feature(aligned)
        name, sim = identify(feat)
        out.append({"box": (x1, y1, x2, y2), "name": name, "sim": round(sim, 2),
                    "feat": feat, "aligned": aligned})
    return out


def draw_box(frame, x1, y1, x2, y2, label, color):
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    top = max(y1 - th - bl - 6, 0)
    cv2.rectangle(frame, (x1, top), (x1 + tw + 10, top + th + bl + 6), color, -1)
    cv2.putText(frame, label, (x1 + 5, top + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (10, 10, 10), 2, cv2.LINE_AA)


# ------------------------------------------------------------------ STATE
lock = threading.Lock()
frame_lock = threading.Lock()
latest = {"frame": None, "seq": 0}
heard_q, notes_q, events_q = queue.Queue(), queue.Queue(), queue.Queue()
state = {
    "cam_index": CAM_INDEX, "conf": 0.8, "detect": True, "reopen": True, "running": True,
    "status": "Starting camera...", "frame_id": 0, "image": "", "faces": [], "fps": 0.0,
    "alarm": False, "muted": False, "silence_until": 0.0, "test_until": 0.0,
    "unknown_streak": 0, "enroll": None, "people_ver": 0,
    "voice_on": False, "voice_status": "off", "speaking_until": 0.0,
}


def drain(q):
    out = []
    while True:
        try:
            out.append(q.get_nowait())
        except queue.Empty:
            return out


def jpg_b64(img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf).decode("ascii") if ok else ""


def finish_enroll(en):
    name = en["name"]
    arr = np.vstack(en["feats"]).astype(np.float32)
    with db_lock:
        if name in db:
            arr = np.vstack([db[name], arr])[-MAX_SAMPLES:]
        db[name] = arr
    os.makedirs(FACES_DIR, exist_ok=True)
    np.save(fpath(name, ".npy"), arr)
    cv2.imwrite(fpath(name, ".jpg"), en["thumb"])
    state["enroll"] = None
    state["people_ver"] += 1
    notes_q.put(f"Registered {name}.")


def step_enroll(en, faces, now):
    if len(faces) != 1 or now - en["last"] < ENROLL_GAP:
        return
    d = faces[0]
    en["feats"].append(d["feat"].reshape(-1))
    en["thumb"], en["last"] = d["aligned"], now
    if len(en["feats"]) >= ENROLL_SAMPLES:
        finish_enroll(en)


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
            with frame_lock:
                latest["frame"] = None
            with lock:
                state["status"] = f"No camera found at index {state['cam_index']}"
                state["faces"] = []
            state["alarm"], state["unknown_streak"] = False, 0   # never leave the buzzer latched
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


# ------------------------------------------------------------------ THREAD 2: recognise + encode
def process_loop():
    last_seq, count, fps, last_t = -1, 0, 0.0, time.time()
    cached, last_event = [], {}
    while state["running"]:
        with frame_lock:
            frame, seq = latest["frame"], latest["seq"]
        if frame is None or seq == last_seq:
            time.sleep(0.005)
            continue
        last_seq = seq
        frame = frame.copy()
        count += 1
        now = time.time()
        en = state["enroll"]
        fresh = False
        if state["detect"]:
            if count % SKIP_FRAMES == 0 or en:
                try:
                    cached, fresh = analyse(frame, state["conf"]), True
                except Exception as e:
                    print("Detection error:", repr(e))
                    cached = []
        else:
            cached = []

        if en:
            if now - en["start"] > ENROLL_TIMEOUT:
                state["enroll"] = None
                notes_q.put("Registration timed out. Make sure only one face is in view.")
            elif fresh:
                step_enroll(en, cached, now)
        enrolling = state["enroll"] is not None

        has_unknown = (not enrolling) and any(d["name"] == "Unknown" for d in cached)
        state["unknown_streak"] = state["unknown_streak"] + 1 if has_unknown else 0
        state["alarm"] = state["unknown_streak"] >= UNKNOWN_FRAMES

        if fresh and not enrolling:
            for d in cached:
                unk = d["name"] == "Unknown"
                if unk and state["unknown_streak"] < UNKNOWN_FRAMES:
                    continue
                cd = UNKNOWN_COOLDOWN if unk else KNOWN_COOLDOWN
                if now - last_event.get(d["name"], 0) > cd:
                    last_event[d["name"]] = now
                    events_q.put({"name": d["name"], "sim": d["sim"], "known": not unk,
                                  "time": time.strftime("%H:%M:%S"), "thumb": jpg_b64(d["aligned"])})

        for d in cached:
            x1, y1, x2, y2 = d["box"]
            if enrolling:
                draw_box(frame, x1, y1, x2, y2, "Registering...", YELLOW)
            elif d["name"] == "Unknown":
                draw_box(frame, x1, y1, x2, y2, "! Unknown", RED)
            else:
                draw_box(frame, x1, y1, x2, y2, f'{d["name"]} {d["sim"]:.2f}', GREEN)

        dt = max(now - last_t, 1e-6)
        fps = 1 / dt if fps == 0 else fps * 0.9 + (1 / dt) * 0.1
        last_t = now
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if ok:
            with lock:
                state["image"] = base64.b64encode(buf).decode("ascii")
                state["faces"] = [{"name": d["name"], "sim": d["sim"]} for d in cached]
                state["fps"] = round(fps, 1)
                state["frame_id"] += 1
                state["status"] = ("Recognising faces" if state["detect"] else "Detection paused")


# ------------------------------------------------------------------ EEL API
@eel.expose
def get_frame(last_id=-1):
    en = state["enroll"]
    with lock:
        new = state["frame_id"] != last_id
        return {
            "id": state["frame_id"], "image": state["image"] if new else None,
            "faces": state["faces"], "fps": state["fps"], "status": state["status"],
            "detect": state["detect"], "cam_index": state["cam_index"],
            "alarm": state["alarm"], "muted": state["muted"],
            "silenced": time.time() < state["silence_until"],
            "enroll": {"name": en["name"], "got": len(en["feats"]), "need": ENROLL_SAMPLES} if en else None,
            "people_ver": state["people_ver"], "voice": state["voice_status"],
            "heard": drain(heard_q), "notes": drain(notes_q), "events": drain(events_q),
        }


@eel.expose
def register_face(name):
    name = safe_name(name)
    if not name:
        return "Type a name first (letters, numbers, spaces)."
    if not state["detect"]:
        return "Resume detection first."
    state["enroll"] = {"name": name, "feats": [], "thumb": None, "last": 0.0, "start": time.time()}
    return f"Registering {name}. Look at the camera, only one face in view."


# [patch-register] face-upload-backend
UPLOAD_MAX_IMAGES = 3
UPLOAD_MAX_SIDE = 1280                # bigger photos are shrunk first (faster, same accuracy)
UPLOAD_MIN_FACE = 60                  # px; smaller faces are too blurry to recognise
_up_lock = threading.Lock()           # uploads use their own detector/recognizer so they never
_up_rec = None                        # disturb the live camera thread


def _decode_upload(data):
    s = str(data)
    if s.startswith("data:") and "," in s[:200]:
        s = s.split(",", 1)[1]
    raw = base64.b64decode(s)
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:                                  # [patch-anyimage] odd format: let Pillow convert it
        img = cv2.imdecode(np.frombuffer(base64.b64decode(_any_to_jpeg(raw).split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
    return img


# [patch-heic] browsers cannot open HEIC, so the Pi turns it into a JPEG
def _heic_to_jpeg(raw):
    import io
    from PIL import Image, ImageOps
    from pillow_heif import register_heif_opener
    register_heif_opener()
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")     # keep phone photos upright
    img.thumbnail((UPLOAD_MAX_SIDE, UPLOAD_MAX_SIDE))
    out = io.BytesIO()
    img.save(out, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()


@eel.expose
def convert_heic(data):
    if importlib.util.find_spec("pillow_heif") is None:
        return {"ok": False, "message": "HEIC support is not installed. Restart python app.py with internet."}
    try:
        import gevent                                      # real thread, so the video does not freeze
        raw = base64.b64decode(str(data).split(",", 1)[-1])
        def attempt():                                     # catch inside the thread: no scary traceback
            try:
                return True, _heic_to_jpeg(raw)
            except Exception as e:
                return False, repr(e)

        ok, value = gevent.get_hub().threadpool.apply(attempt)
        if ok:
            return {"ok": True, "image": value}
        print("[heic]", value)
        return {"ok": False, "message": "This HEIC photo could not be read."}
    except Exception as e:
        print("[heic]", repr(e))
        return {"ok": False, "message": "This HEIC photo could not be read."}


# [patch-anyimage] Pillow turns any image format (TIFF, HEIC, JPEG 2000, TGA, ...) into a JPEG
def _any_to_jpeg(raw):
    import io
    from PIL import Image, ImageOps
    try:                                                   # HEIC/HEIF support is optional
        from pillow_heif import register_heif_opener
        register_heif_opener()
    except Exception:
        pass
    img = Image.open(io.BytesIO(raw))
    try:
        img.seek(0)                                        # animated GIF/WebP/TIFF: first frame only
    except Exception:
        pass
    img = ImageOps.exif_transpose(img)                     # keep phone photos upright
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")                         # transparent PNG/GIF: put it on white, not black
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        img = bg
    else:
        img = img.convert("RGB")
    img.thumbnail((UPLOAD_MAX_SIDE, UPLOAD_MAX_SIDE))
    out = io.BytesIO()
    img.save(out, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()


@eel.expose
def convert_image(data):
    if importlib.util.find_spec("PIL") is None:
        return {"ok": False, "message": "Image support is not installed. Restart python app.py with internet."}
    try:
        import gevent                                      # real thread, so the video does not freeze
        raw = base64.b64decode(str(data).split(",", 1)[-1])
        def attempt():                                     # catch inside the thread: no scary traceback
            try:
                return True, _any_to_jpeg(raw)
            except Exception as e:
                return False, repr(e)

        ok, value = gevent.get_hub().threadpool.apply(attempt)
        if ok:
            return {"ok": True, "image": value}
        print("[image]", value)
        return {"ok": False, "message": "This file could not be read as an image."}
    except Exception as e:
        print("[image]", repr(e))
        return {"ok": False, "message": "This file could not be read as an image."}


@eel.expose
def register_face_from_images(name, images):
    """Register a person from 1-3 uploaded photos (base64 / data-URL strings)."""
    global _up_rec
    name = safe_name(name)
    if not name:
        return {"ok": False, "message": "Type a name first (letters, numbers, spaces).", "notes": []}
    if not isinstance(images, (list, tuple)) or not images:
        return {"ok": False, "message": "Choose 1 to 3 photos first.", "notes": []}
    images = list(images)[:UPLOAD_MAX_IMAGES]

    feats, notes, thumb, thumb_score = [], [], None, -1.0
    with _up_lock:
        if _up_rec is None:
            _up_rec = cv2.FaceRecognizerSF.create(REC_MODEL, "")
        for i, data in enumerate(images, 1):
            try:
                img = _decode_upload(data)
            except Exception:
                img = None
            if img is None or img.size == 0:
                notes.append(f"Photo {i}: could not be read as an image.")
                continue
            h, w = img.shape[:2]
            sc = UPLOAD_MAX_SIDE / max(h, w)
            if sc < 1:
                img = cv2.resize(img, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
                h, w = img.shape[:2]
            det = cv2.FaceDetectorYN.create(DET_MODEL, "", (w, h), 0.8, 0.3, 500)
            _, faces = det.detect(img)
            if faces is None or len(faces) == 0:             # second try, more forgiving
                det.setScoreThreshold(0.6)
                _, faces = det.detect(img)
            if faces is None or len(faces) == 0:
                notes.append(f"Photo {i}: no face found.")
                continue
            faces = sorted(faces, key=lambda f: float(f[2]) * float(f[3]), reverse=True)
            f = faces[0]
            if min(f[2], f[3]) < UPLOAD_MIN_FACE:
                notes.append(f"Photo {i}: the face is too small. Use a closer photo.")
                continue
            if len(faces) > 1:
                notes.append(f"Photo {i}: several faces found, the largest one was used.")
            aligned = _up_rec.alignCrop(img, f)
            feat = _up_rec.feature(aligned).reshape(-1).astype(np.float32)
            who, sim = identify(feat)
            if who not in ("Unknown", name):
                notes.append(f"Photo {i}: looks like {who}, who is already registered.")
            feats.append(feat)
            if float(f[14]) > thumb_score:                    # keep the most confident face as the thumbnail
                thumb, thumb_score = aligned, float(f[14])

    if not feats:
        return {"ok": False, "message": "No usable face in the photos. Use clear, front-facing photos of one person.",
                "notes": notes}

    arr = np.vstack(feats).astype(np.float32)
    with db_lock:
        if name in db:
            arr = np.vstack([db[name], arr])[-MAX_SAMPLES:]
        db[name] = arr
    os.makedirs(FACES_DIR, exist_ok=True)
    np.save(fpath(name, ".npy"), arr)
    cv2.imwrite(fpath(name, ".jpg"), thumb)
    state["people_ver"] += 1
    notes_q.put(f"Registered {name} from {len(feats)} photo(s).")
    msg = f"Registered {name} from {len(feats)} of {len(images)} photo(s)."
    return {"ok": True, "message": msg, "used": len(feats), "total": len(images), "notes": notes}


@eel.expose
def cancel_enroll():
    state["enroll"] = None
    return True


@eel.expose
def delete_face(name):
    name = safe_name(name)
    with db_lock:
        removed = db.pop(name, None) is not None
    for ext in (".npy", ".jpg"):
        if os.path.exists(fpath(name, ext)):
            os.remove(fpath(name, ext))
    state["people_ver"] += 1
    return removed


@eel.expose
def list_people():
    with db_lock:
        items = [(n, len(a)) for n, a in sorted(db.items())]
    out = []
    for n, k in items:
        p, thumb = fpath(n, ".jpg"), ""
        if os.path.exists(p):
            with open(p, "rb") as fh:
                thumb = base64.b64encode(fh.read()).decode("ascii")
        out.append({"name": n, "samples": k, "thumb": thumb})
    return out


@eel.expose
def set_confidence(value):
    state["conf"] = max(0.3, min(0.95, float(value)))
    return state["conf"]


@eel.expose
def set_detection(enabled):
    state["detect"] = bool(enabled)
    if not enabled:
        state["enroll"] = None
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
        alarm = state["alarm"] and not state["muted"] and now > state["silence_until"]
        if alarm or now < state["test_until"]:
            if bz:
                bz.play(Tone(frequency=BUZZER_FREQ))
            time.sleep(0.25)
            if bz:
                bz.stop()
            time.sleep(0.15)
        else:
            time.sleep(0.1)
    if bz:
        bz.stop()


# ------------------------------------------------------------------ THREAD 4: offline voice
_speak_proc = None
GRAMMAR = json.dumps(sorted(set(
    ("who is this that there what do you see how many faces face people person known unknown "
     "stranger intruder register enroll new me cancel list stop silence quiet alarm buzzer a an the any").split()
) | {"[unk]"}))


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
            rec = KaldiRecognizer(model, 16000, GRAMMAR)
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
        if not data:
            state["voice_status"], state["voice_on"] = "error: microphone not available (check arecord -l)", False
            proc.terminate()
            proc.wait()
            proc = None
            continue
        if time.time() < state["speaking_until"] or (_speak_proc is not None and _speak_proc.poll() is None):
            continue                                    # do not listen to our own voice
        if rec.AcceptWaveform(data):
            text = json.loads(rec.Result()).get("text", "").replace("[unk]", "").strip()
            if text:
                heard_q.put(text)
    if proc:
        proc.terminate()


@eel.expose
def set_voice(flag):
    state["voice_on"] = bool(flag)
    if flag:
        state["voice_status"] = "starting"
    return state["voice_status"]


@eel.expose
def speak(text):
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
    words = json.loads(GRAMMAR)                            # [patch-voice] only words the model knows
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
    load_db()
    eel.init("web")
    for fn in (capture_loop, process_loop, buzzer_loop, voice_loop):
        threading.Thread(target=fn, daemon=True).start()
    SCHEME = enable_https()   # [patch-mic] start
    fetch_model_if_missing()
    load_voice()
    print_urls(SCHEME)
    # [patch.mjs] no browser auto-open, reachable from the whole network
    eel.start("index.html", mode=None, host="0.0.0.0", port=PORT, close_callback=on_close)
