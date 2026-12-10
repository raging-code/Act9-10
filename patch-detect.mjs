#!/usr/bin/env node
// patch-detect.mjs: better object detection in Object_Detection (partly out-of-frame, tilted, small objects).
//
// What was wrong (found in Object_Detection/app.py):
//  1. The post-processed model path (your EfficientDet-Lite) STRETCHED the 640x480 frame to a square. That squashes
//     every object, and tilted or cut-off objects stop matching what the model learned.
//  2. Nothing surrounded the frame, so an object cut by the frame edge looked "chopped" to the model.
//  3. The confirm filter wanted 3 of the last 5 frames and dropped every box under 1% of the frame, which kills
//     partial objects at the edges (they are small and flicker). The default confidence of 60% was also high.
//
// What this patch does:
//  - Letterbox (keeps the aspect ratio) plus a gray margin around the frame, so edge objects look continuous.
//    Boxes are mapped back and clamped to the frame.
//  - A second inference pass per frame on a variant of the image (mirrored, tilted +15, tilted -15, cycling), merged
//    with per-class NMS. This helps tilted objects. It switches itself off if the frame rate falls under 3 fps.
//  - Confirm filter: 2 of the last 5 frames (was 3), and boxes touching the frame edge may be smaller (0.2%, was 1%).
//  - Default confidence 45% (was 60%), both in app.py and in the slider in index.html. Change with --conf=NN.
//  - Optional: --model=lite0|lite1|lite2 downloads a different EfficientDet-Lite. lite2 is the most accurate but slowest.
//
// Switches (environment variables, no code edits):
//   DETECT_TTA=off      one pass only (fastest)       DETECT_PAD=0.12   gray margin (0 to 0.4)
//   DETECT_TILT=15      tilt angle of the extra pass  DETECT_LEGACY=1   old detection code
//
// Run in the repo root:  node patch-detect.mjs [--model=lite2] [--conf=45]     Safe to run twice.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));
const MARK = "[patch-detect]";
const arg = (n) => (process.argv.find((a) => a.startsWith(`--${n}=`)) || "").split("=")[1];
const argConf = Number(arg("conf"));
const CONF = Number.isFinite(argConf) && argConf >= 10 && argConf <= 95 ? Math.round(argConf) : 45;
const MODEL = arg("model");
const CORAL = "https://raw.githubusercontent.com/google-coral/test_data/master";
const EFFDET = {
  lite0: "efficientdet_lite0_320_ptq.tflite",
  lite1: "efficientdet_lite1_384_ptq.tflite",
  lite2: "efficientdet_lite2_448_ptq.tflite",
};
if (MODEL && !EFFDET[MODEL]) {
  console.error(`Unknown --model=${MODEL}. Use lite0, lite1 or lite2.`);
  process.exit(1);
}

const NEW_DETECT = String.raw`# [patch-detect] begin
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


def detect(frame, conf_thr):
    if not DETECT_LEGACY and not _new_failed[0]:
        try:
            return _detect_new(frame, conf_thr)
        except Exception as e:
            _new_failed[0] = True                                # never spam the log: use the old code from now on
            print("[detect] new detection failed, using the old code:", repr(e), flush=True)
    return detect_raw(frame, conf_thr) if RAW else detect_post(frame, conf_thr)
# [patch-detect] end
`;

const CONFIRM_HELPER = String.raw`def _big_enough(d, frame_area):                             # [patch-detect] partial objects at the frame edge may be smaller
    if d["label"] == "unknown object":
        return True
    x1, y1, x2, y2 = d["box"]
    area = (x2 - x1) * (y2 - y1)
    fw, fh = _FRAME_WH
    at_edge = x1 <= 3 or y1 <= 3 or x2 >= fw - 3 or y2 >= fh - 3
    return area >= (0.002 if at_edge else MIN_BOX_FRAC) * frame_area


def confirm(dets, frame_area):`;

let problems = 0;
function patch(file, steps) {
  const name = path.relative(root, file);
  if (!fs.existsSync(file)) { console.log(`[WARN] ${name} not found`); problems++; return; }
  const raw = fs.readFileSync(file, "utf8"), crlf = raw.includes("\r\n");
  let t = raw.replace(/\r\n/g, "\n");
  if (t.includes(`${MARK} begin`)) { console.log(`[skip] ${name} (already patched)`); return; }
  const missing = steps.filter(([find, , optional]) => !optional && !find.test(t));
  if (missing.length) {
    console.log(`[WARN] ${name}: expected code not found - not changed`);
    missing.forEach(([find]) => console.log("         missing: " + find));
    problems++;
    return;
  }
  for (const [find, make] of steps) t = t.replace(find, typeof make === "function" ? make : () => make);
  fs.writeFileSync(file, crlf ? t.replace(/\n/g, "\r\n") : t);
  console.log(`[ok]   ${name}`);
}

async function installModel() {
  const dir = path.join(root, "Object_Detection", "models");
  const det = path.join(dir, "detect.tflite");
  const lab = path.join(dir, "labelmap.txt");
  const marker = path.join(dir, ".installed-model");
  if (!fs.existsSync(lab)) { console.log("[WARN] models/labelmap.txt missing: run node patch.mjs first"); problems++; return; }
  if (fs.existsSync(marker) && fs.readFileSync(marker, "utf8").trim() === MODEL && fs.existsSync(det)) {
    console.log(`[skip] model ${MODEL} already installed`);
    return;
  }
  try {
    console.log(`  downloading EfficientDet-${MODEL} (${EFFDET[MODEL]})...`);
    const res = await fetch(`${CORAL}/${EFFDET[MODEL]}`, { redirect: "follow" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const buf = Buffer.from(await res.arrayBuffer());
    if (buf.length < 1_000_000) throw new Error("downloaded file is too small");
    fs.writeFileSync(det + ".part", buf);
    fs.renameSync(det + ".part", det);
    fs.writeFileSync(marker, MODEL + "\n");
    console.log(`[ok]   model ${MODEL} installed (models/detect.tflite)`);
  } catch (e) {
    fs.rmSync(det + ".part", { force: true });
    console.log(`[WARN] model download failed: ${e.message}. The previous model was left in place.`);
    problems++;
  }
}

const od = path.join(root, "Object_Detection");
console.log("Object_Detection");

patch(path.join(od, "app.py"), [
  [/def detect\(frame, conf_thr\):\n    return detect_raw\(frame, conf_thr\) if RAW else detect_post\(frame, conf_thr\)\n/, NEW_DETECT],
  [/CONFIRM_WINDOW, CONFIRM_HITS = 5, 3 [^\n]*\n/, "CONFIRM_WINDOW, CONFIRM_HITS = 5, 2    # a detection must show up in 2 of the last 5 frames  [patch-detect]\n"],
  [/def confirm\(dets, frame_area\):/, CONFIRM_HELPER],
  [
    /    dets = \[d for d in dets\n            if d\["label"\] == "unknown object" or \(d\["box"\]\[2\] - d\["box"\]\[0\]\) \* \(d\["box"\]\[3\] - d\["box"\]\[1\]\) >= MIN_BOX_FRAC \* frame_area\][^\n]*\n/,
    "    dets = [d for d in dets if _big_enough(d, frame_area)]    # [patch-detect]\n",
  ],
  [/"conf": 0\.\d+,/, `"conf": ${CONF / 100},`, true],
]);

const html = path.join(od, "web", "index.html");
if (fs.existsSync(html)) {
  const t = fs.readFileSync(html, "utf8");
  const out = t
    .replace(/(id="conf" min="10" max="95" value=")\d+(")/, (m, a, b) => a + CONF + b)
    .replace(/(<span id="conf-val">)\d+(%<\/span>)/, (m, a, b) => a + CONF + b);
  if (out !== t) { fs.writeFileSync(html, out); console.log(`[ok]   web/index.html (slider default ${CONF}%)`); }
  else console.log("[skip] web/index.html (slider already set)");
}

if (MODEL) await installModel();

console.log(problems ? `\nFinished with ${problems} warning(s).` : `
Done. Next:
  git add -A && git commit -m "Better detection" && git push
On the Pi: git pull, then run python app.py in Object_Detection.
If the video feels slow:  DETECT_TTA=off python app.py   (one pass per frame)
If tilted objects still fail:  DETECT_TILT=25 python app.py`);
