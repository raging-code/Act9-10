#!/usr/bin/env node
/**
 * patch.mjs - fixes for Act9-10 (Object_Detection + Facial_recog)
 *
 *   1. Missing models  -> downloads models/detect.tflite + models/labelmap.txt (Object_Detection)
 *                         and the two .onnx files (Facial_recog) if they are not there yet.
 *   2. No auto-open    -> the browser is never launched; the app listens on 0.0.0.0 and prints
 *                         the http://<ip>:8000 links in the terminal (open them from any device
 *                         on the same network).
 *   3. Closing a tab   -> no longer stops the camera/detector (important when several devices
 *                         connect). Stop the app with Ctrl+C.
 *   4. Camera search   -> only probes real USB cameras (via /sys/class/video4linux) instead of
 *                         opening /dev/video0-31, which hung ~10 s per Pi 5 codec/ISP node.
 *   5. Camera dropdown -> the page's "list cameras" call no longer brute-force opens /dev/video0-31
 *                         (that froze the whole web server for minutes on a Pi 5).
 *   6. V4L2 backend    -> the webcam is opened with V4L2 instead of GStreamer (no GStreamer warnings,
 *                         MJPG / resolution settings are honoured).
 *   7. Friendly error  -> clear message instead of a traceback when a model file is missing.
 *   8. Fewer false hits-> (Object_Detection) tiny boxes are ignored and a detection is only shown /
 *                         counted / alarmed when it appears in 3 of the last 5 frames.
 *  11. Honest badge   -> (Object_Detection page) the corner badge showed "SSD-MobileNet" no matter
 *                         what; it now shows the model that is really installed.
 *  12. Confidence 60%  -> default minimum confidence 0.55 -> 0.60 (change with --conf=NN, 10-95).
 *                         The slider on the page still overrides it.
 *  10. Better model   -> (Object_Detection) installs EfficientDet-Lite (more accurate than the old
 *                         2018 SSD MobileNet). Choose with:  node patch.mjs --model=lite0|lite1|lite2|ssd
 *                         (default lite1; lite0 = fastest, lite2 = most accurate, ssd = the old model).
 *   9. Matching colours-> (Object_Detection page) foreign objects are red in the side panel too,
 *                         like their box on the video (they were purple/green before).
 *
 * Usage (Node 18+), from the folder that contains Facial_recog/ and Object_Detection/:
 *     node patch.mjs
 * Safe to run more than once. Originals are saved as app.py.bak.
 */
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const MARK = "# [patch.mjs]";

const COCO_ZIP =
  "https://storage.googleapis.com/download.tensorflow.org/models/tflite/coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip";
const ONNX = [
  "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
  "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
];

const CORAL = "https://raw.githubusercontent.com/google-coral/test_data/master";
const EFFDET = {
  lite0: "efficientdet_lite0_320_ptq.tflite", // fastest
  lite1: "efficientdet_lite1_384_ptq.tflite", // default: better accuracy, still real-time class
  lite2: "efficientdet_lite2_448_ptq.tflite", // most accurate, slowest
};
const argModel = (process.argv.find((a) => a.startsWith("--model=")) || "").split("=")[1];
const MODEL = argModel || "lite1";
const NAMES = { lite0: "EfficientDet-Lite0", lite1: "EfficientDet-Lite1", lite2: "EfficientDet-Lite2", ssd: "SSD-MobileNet" };
const argConf = Number((process.argv.find((a) => a.startsWith("--conf=")) || "").split("=")[1]);
const CONF = Number.isFinite(argConf) && argConf >= 10 && argConf <= 95 ? Math.round(argConf) : 60;
if (MODEL !== "ssd" && !EFFDET[MODEL]) {
  console.error(`Unknown --model=${MODEL}. Use one of: lite0, lite1, lite2, ssd`);
  process.exit(1);
}

// ---------------------------------------------------------------- helpers
const log = (...a) => console.log(...a);
const ok = (m) => log(`  [ok]   ${m}`);
const skip = (m) => log(`  [skip] ${m}`);
const warn = (m) => log(`  [WARN] ${m}`);

function findProjectRoot() {
  const candidates = [process.cwd(), HERE, path.join(HERE, "Act9-10-main"), path.join(process.cwd(), "Act9-10-main")];
  for (const c of candidates) {
    if (fs.existsSync(path.join(c, "Object_Detection", "app.py")) || fs.existsSync(path.join(c, "Facial_recog", "app.py")))
      return c;
  }
  return null;
}

async function download(url, dest) {
  const res = await fetch(url, { redirect: "follow" });
  if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
  fs.writeFileSync(dest, Buffer.from(await res.arrayBuffer()));
}

function unzip(zipFile, outDir) {
  try {
    execFileSync("unzip", ["-o", "-q", zipFile, "-d", outDir], { stdio: "inherit" });
  } catch {
    execFileSync("python3", ["-m", "zipfile", "-e", zipFile, outDir], { stdio: "inherit" });
  }
}

function findFile(dir, name) {
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) {
      const r = findFile(p, name);
      if (r) return r;
    } else if (e.name === name) return p;
  }
  return null;
}

/** Edit a file with a list of [description, fn(text) -> newText|null]. Backs up once. */
function patchFile(file, steps) {
  let text = fs.readFileSync(file, "utf8");
  const original = text;
  for (const [what, fn] of steps) {
    const out = fn(text);
    if (out === "already") skip(`${what} (already patched)`);
    else if (out === null) warn(`${what}: expected code not found - not changed`);
    else {
      text = out;
      ok(what);
    }
  }
  if (text !== original) {
    if (!fs.existsSync(file + ".bak")) fs.writeFileSync(file + ".bak", original);
    fs.writeFileSync(file, text);
  }
}

// ---------------------------------------------------------------- python snippets
const URL_HELPERS = `${MARK} lan-urls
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


def print_urls():
    print("")
    print("=" * 60)
    print(" Web app is running. Open one of these links in a browser:")
    print(f"   This device : http://localhost:{PORT}/index.html")
    for ip in lan_ips():
        print(f"   Other device: http://{ip}:{PORT}/index.html   (same network)")
    print(" Stop with Ctrl+C.")
    print("=" * 60, flush=True)


`;

const NEW_ON_CLOSE = `def on_close(page, sockets):
    ${MARK} closing a browser tab must not stop the camera/detector
    pass`;

const NEW_START = `    print_urls()
    ${MARK} no browser auto-open, reachable from the whole network
    eel.start("index.html", mode=None, host="0.0.0.0", port=PORT, close_callback=on_close)`;

const NEW_FIND_CAMERA = `${MARK} usb-camera-search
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


`;

const NEW_LIST_CAMERAS = `def list_cameras(max_test=32):
    ${MARK} list-cameras
    found = [state["cam_index"]]            # the capture thread already holds this one
    for i in _camera_nodes():               # real capture devices only (read from sysfs, no probing)
        if i not in found:
            found.append(i)
    return sorted(found)`;

const NEW_CONFIRM = `${MARK} confirm-filter
from collections import deque
CONFIRM_WINDOW, CONFIRM_HITS = 5, 3    # a detection must show up in 3 of the last 5 frames
MIN_BOX_FRAC = 0.01                    # ignore boxes smaller than 1% of the frame
_hist = deque(maxlen=CONFIRM_WINDOW)


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def confirm(dets, frame_area):
    """Drop tiny boxes and one-frame ghosts: keep a detection only if the same label was seen
    at roughly the same place in enough of the recent frames."""
    dets = [d for d in dets
            if (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) >= MIN_BOX_FRAC * frame_area]
    _hist.append(dets)
    return [d for d in dets
            if sum(any(p["label"] == d["label"] and _iou(p["box"], d["box"]) > 0.3 for p in past)
                   for past in _hist) >= CONFIRM_HITS]


`;

// ---------------------------------------------------------------- shared patch steps (both apps)
function commonSteps() {
  return [
    [
      "print LAN links + no browser auto-open (host 0.0.0.0)",
      (t) => {
        if (t.includes(`${MARK} lan-urls`)) return "already";
        const re =
          /    try:\n        eel\.start\("index\.html", size=\(1280, 820\), port=PORT, close_callback=on_close\)\n    except EnvironmentError:\n        print\(f"Open http:\/\/localhost:\{PORT\}\/index\.html in your browser"\)\n        eel\.start\("index\.html", mode=None, port=PORT, close_callback=on_close\)/;
        if (!re.test(t)) return null;
        t = t.replace(re, () => NEW_START);
        // helpers go right above `if __name__ == "__main__":`
        return t.replace(/\nif __name__ == "__main__":/, () => `\n${URL_HELPERS}if __name__ == "__main__":`);
      },
    ],
    [
      "closing a browser tab no longer stops the app",
      (t) => {
        if (t.includes(`${MARK} closing a browser tab`)) return "already";
        const re = /def on_close\(page, sockets\):\n    state\["running"\] = False/;
        return re.test(t) ? t.replace(re, () => NEW_ON_CLOSE) : null;
      },
    ],
    [
      "camera search only probes real USB cameras",
      (t) => {
        if (t.includes(`${MARK} usb-camera-search`)) return "already";
        const re = /def find_camera\(prefer=0, max_index=32\):[\s\S]*?\n\n\n(?=def capture_loop)/;
        return re.test(t) ? t.replace(re, () => NEW_FIND_CAMERA) : null;
      },
    ],
    [
      "camera dropdown no longer probes /dev/video0-31 (was freezing the server)",
      (t) => {
        if (t.includes(`${MARK} list-cameras`)) return "already";
        const re = /def list_cameras\(max_test=32\):[\s\S]*?    return sorted\(found\)/;
        return re.test(t) ? t.replace(re, () => NEW_LIST_CAMERAS) : null;
      },
    ],
    [
      "open the webcam with the V4L2 backend (not GStreamer)",
      (t) => {
        if (t.includes(`${MARK} v4l2-open`)) return "already";
        const old = 'cap = cv2.VideoCapture(state["cam_index"])';
        if (!t.includes(old)) return null;
        return t.replace(
          old,
          () => `cap = cv2.VideoCapture(state["cam_index"], cv2.CAP_V4L2 if os.name != "nt" else cv2.CAP_ANY)  ${MARK} v4l2-open`
        );
      },
    ],
  ];
}

// ---------------------------------------------------------------- main
const root = findProjectRoot();
if (!root) {
  console.error("Could not find Object_Detection/ or Facial_recog/. Run this from the folder that contains them:\n  node patch.mjs");
  process.exit(1);
}
log(`Project folder: ${root}\n`);

// ---- Object_Detection
const od = path.join(root, "Object_Detection");
if (fs.existsSync(path.join(od, "app.py"))) {
  log("Object_Detection");
  fs.mkdirSync(path.join(od, "models"), { recursive: true });
  const det = path.join(od, "models", "detect.tflite");
  const lab = path.join(od, "models", "labelmap.txt");
  const marker = path.join(od, "models", ".installed-model");
  const wanted = MODEL;
  const installed = fs.existsSync(marker) ? fs.readFileSync(marker, "utf8").trim() : fs.existsSync(det) ? "ssd" : null;

  if (installed === wanted && fs.existsSync(det) && fs.existsSync(lab)) {
    skip(`model "${wanted}" already installed`);
  } else {
    try {
      // keep the old SSD model so `--model=ssd` can switch back without downloading
      const bakDet = path.join(od, "models", "detect_ssd.tflite");
      const bakLab = path.join(od, "models", "labelmap_ssd.txt");
      if (installed === "ssd" && fs.existsSync(det) && fs.existsSync(lab) && !fs.existsSync(bakDet)) {
        fs.copyFileSync(det, bakDet);
        fs.copyFileSync(lab, bakLab);
      }
      if (wanted === "ssd") {
        if (fs.existsSync(bakDet) && fs.existsSync(bakLab)) {
          fs.copyFileSync(bakDet, det);
          fs.copyFileSync(bakLab, lab);
        } else {
          log("  downloading COCO SSD MobileNet model (~4 MB)...");
          const tmp = fs.mkdtempSync(path.join(od, ".dl-"));
          const zip = path.join(tmp, "model.zip");
          await download(COCO_ZIP, zip);
          unzip(zip, tmp);
          const d = findFile(tmp, "detect.tflite");
          const l = findFile(tmp, "labelmap.txt");
          if (!d || !l) throw new Error("detect.tflite / labelmap.txt not found inside the zip");
          fs.copyFileSync(d, det);
          fs.copyFileSync(l, lab);
          fs.rmSync(tmp, { recursive: true, force: true });
        }
      } else {
        const file = EFFDET[wanted];
        log(`  downloading EfficientDet-${wanted} (${file})...`);
        const tmpModel = det + ".part";
        await download(`${CORAL}/${file}`, tmpModel);
        const resLabels = await fetch(`${CORAL}/coco_labels.txt`);
        if (!resLabels.ok) throw new Error(`HTTP ${resLabels.status} for coco_labels.txt`);
        // this label file marks unused COCO slots as "n/a"; the app skips "???" so use that
        const labels = (await resLabels.text())
          .split("\n").map((x) => x.trim()).filter(Boolean)
          .map((x) => (x === "n/a" ? "???" : x));
        fs.renameSync(tmpModel, det);
        fs.writeFileSync(lab, labels.join("\n") + "\n");
      }
      fs.writeFileSync(marker, wanted + "\n");
      ok(`model "${wanted}" installed (models/detect.tflite + models/labelmap.txt)`);
    } catch (e) {
      warn(`model install failed: ${e.message}`);
      warn("the previous model files were left in place");
    }
  }
  patchFile(path.join(od, "app.py"), [
    ...commonSteps(),
    [
      "ignore tiny boxes + require 3 of 5 frames before showing a detection",
      (t) => {
        if (t.includes(`${MARK} confirm-filter`)) return "already";
        const re = /(# -+ THREAD 2: detect \+ encode\n)/;
        if (!re.test(t)) return null;
        return t.replace(re, (m) => NEW_CONFIRM + m);
      },
    ],
    [
      "use the filter in the detection loop",
      (t) => {
        if (t.includes(`${MARK} confirm-use`)) return "already";
        const old = 'cached = detect(frame, state["conf"])';
        if (!t.includes(old)) return null;
        return t.replace(
          old,
          () => `cached = confirm(detect(frame, state["conf"]), frame.shape[0] * frame.shape[1])  ${MARK} confirm-use`
        );
      },
    ],
    [
      `default minimum confidence ${CONF}%`,
      (t) => {
        const re = /"conf": 0\.\d+,/;
        if (!re.test(t)) return null;
        const want = `"conf": ${CONF / 100},`;
        return t.match(re)[0] === want ? "already" : t.replace(re, () => want);
      },
    ],
    [
      "friendly error when a model file is missing",
      (t) => {
        if (t.includes(`${MARK} model-check`)) return "already";
        const needle = "with open(LABELS_PATH) as f:";
        if (!t.includes(needle)) return null;
        return t.replace(
          needle,
          () =>
            `${MARK} model-check\nfor _p in (MODEL_PATH, LABELS_PATH):\n    if not os.path.isfile(_p):\n        raise SystemExit(f"Missing model file: {_p}\\nRun:  node patch.mjs   (downloads the default COCO model)")\n${needle}`
        );
      },
    ],
  ]);
  const html = path.join(od, "web", "index.html");
  if (fs.existsSync(html)) {
    const RED = "#ff3c3c";
    const active = fs.existsSync(marker) ? fs.readFileSync(marker, "utf8").trim() : MODEL;
    patchFile(html, [
      [
        "corner badge shows the model that is really installed",
        (t) => {
          const re = /<div class="hud model">[^<]*<\/div>/;
          if (!re.test(t)) return null;
          const want = `<div class="hud model">${NAMES[active] || active}</div>`;
          return t.match(re)[0] === want ? "already" : t.replace(re, () => want);
        },
      ],
      [
        `default confidence slider ${CONF}%`,
        (t) => {
          const reIn = /(id="conf" min="10" max="95" value=")\d+(")/;
          const reVal = /(<span id="conf-val">)\d+(%<\/span>)/;
          if (!reIn.test(t) || !reVal.test(t)) return null;
          const out = t.replace(reIn, (m, a, b) => a + CONF + b).replace(reVal, (m, a, b) => a + CONF + b);
          return out === t ? "already" : out;
        },
      ],
      [
        "side panel shows foreign objects in red (same as the box on the video)",
        (t) => {
          if (t.includes("[patch.mjs] foreign-colour")) return "already";
          const a = "$('top-det').style.color = col(top.cls);";
          const b = "{ n: 0, cls: x.cls }";
          const c = "col(counts[k].cls)";
          if (!t.includes(a) || !t.includes(b) || !t.includes(c)) return null;
          return t
            .replace(a, () => `$('top-det').style.color = top.foreign ? '${RED}' : col(top.cls); /* [patch.mjs] foreign-colour */`)
            .replace(b, () => "{ n: 0, cls: x.cls, foreign: x.foreign }")
            .replace(c, () => `(counts[k].foreign ? '${RED}' : col(counts[k].cls))`);
        },
      ],
    ]);
  }
  log("");
}

// ---- Facial_recog
const fr = path.join(root, "Facial_recog");
if (fs.existsSync(path.join(fr, "app.py"))) {
  log("Facial_recog");
  fs.mkdirSync(path.join(fr, "models"), { recursive: true });
  for (const url of ONNX) {
    const dest = path.join(fr, "models", path.basename(url));
    if (fs.existsSync(dest) && fs.statSync(dest).size > 100000) {
      skip(`${path.basename(url)} already present`);
      continue;
    }
    try {
      log(`  downloading ${path.basename(url)}...`);
      await download(url, dest);
      ok(`${path.basename(url)} installed`);
    } catch (e) {
      warn(`download failed: ${e.message}`);
    }
  }
  patchFile(path.join(fr, "app.py"), commonSteps());
  log("");
}

log("Done. Now run one app at a time:");
log("  cd Object_Detection   (or Facial_recog)");
log("  python app.py");
log("Then open the printed http://<ip>:8000/index.html link on any device on your network.");
