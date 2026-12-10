#!/usr/bin/env node
/**
 * patch-register.mjs - two new "register" features for Act9-10
 *
 *   Object_Detection
 *     A "Manually registered items" panel on the dashboard. Type the name of a foreign
 *     object, press Register, and it is listed (with date/time) in its own list.
 *     Items are saved to Object_Detection/registered_items.json, so they survive restarts
 *     and show up on every device that has the page open. Each item has a Remove button.
 *
 *   Facial_recog
 *     "Or register from photos" inside the existing Register block. Pick 1-3 photos of one
 *     person, type the name, press "Register from photos". Every photo is analysed with the
 *     same YuNet + SFace models as the live camera and stored in the same face database.
 *     The live-camera registration is untouched (this is an additional option).
 *
 *   Object_Detection - unknown objects
 *     The COCO model only knows 80 object types, so a paintbrush, a loose part, a bag... was
 *     invisible (never boxed, never "foreign"). A "Learn empty scene" button memorises the empty
 *     view; afterwards anything new that the model cannot name is boxed in red as "unknown object",
 *     listed for verification and sounds the buzzer. Pending items get a "Register" button so
 *     you can type a name for them.
 *
 * Usage (Node 18+), from the folder that contains Facial_recog/ and Object_Detection/:
 *     node patch-register.mjs
 *
 * Safe to run more than once (already-patched parts are skipped). It does not need
 * patch.mjs to have been run, and it does not download anything.
 * Originals are saved once as app.py.pre-register.bak / index.html.pre-register.bak.
 * To undo: copy each .pre-register.bak back over its file.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const PY = "# [patch-register]";
const HTML = "[patch-register]";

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

/** Apply [description, fn(text) -> newText | "already" | null] steps. Backs the file up once. */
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
    const bak = file + ".pre-register.bak";
    if (!fs.existsSync(bak)) fs.writeFileSync(bak, original);
    fs.writeFileSync(file, text);
  }
}

/** Insert `block` right before the first match of `re`; one replacement, no $-pattern surprises. */
function insertBefore(t, re, block) {
  return re.test(t) ? t.replace(re, (m) => block + m) : null;
}

// =====================================================================================
//  Object_Detection
// =====================================================================================
const OD_BACKEND = `${PY} register-items-backend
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


`;

const OD_PANEL = `  <!-- ${HTML} register-items-panel -->
  <section class="lower" style="grid-template-columns:1fr">
    <div class="panel">
      <div class="h">Manually registered items <span id="reg-count">0 registered</span></div>
      <div class="hint">Found a foreign object? Type its name and register it. It is saved and listed here for everyone using the dashboard.</div>
      <div class="row-in">
        <input id="reg-item-input" aria-label="Foreign object name" placeholder="e.g. screwdriver, unknown bag" maxlength="40" autocomplete="off">
        <button class="btn go" id="reg-item-btn" style="padding:9px 16px">Register</button>
      </div>
      <div class="hint" id="reg-item-msg" aria-live="polite" style="min-height:16px"></div>
      <ul class="fo-list" id="reg-list" style="max-height:260px"><li class="empty" style="display:block;border:none;padding:0">No items registered yet.</li></ul>
    </div>
  </section>

`;

const OD_SCRIPT = `/* ${HTML} register-items-script */
let regVer = -1;
async function loadRegistered() {
  try {
    const list = await eel.list_registered()();
    $('reg-count').innerText = list.length + ' registered';
    $('reg-list').innerHTML = list.length ? list.map(it => \`
      <li>
        <div><span class="nm">\${esc(it.name)}</span> <span class="meta">\${esc(it.time)}</span></div>
        <div class="fo-btns"><span class="tag verified">Foreign</span><button class="mini" data-reg-del="\${it.id}">Remove</button></div>
      </li>\`).join('') : '<li class="empty" style="display:block;border:none;padding:0">No items registered yet.</li>';
  } catch (e) { console.error(e); }
}
async function registerItem() {
  const input = $('reg-item-input'), msg = $('reg-item-msg');
  const name = input.value.trim();
  if (!name) { msg.innerText = "Type the item's name first."; input.focus(); return; }
  $('reg-item-btn').disabled = true;
  try {
    const r = await eel.register_item(name)();
    msg.innerText = r.message;
    msg.style.color = r.ok ? 'var(--lime)' : '#ffb3b3';
    if (r.ok) { input.value = ''; regVer = -1; loadRegistered(); }
  } catch (e) { msg.innerText = 'Could not register: ' + e; msg.style.color = '#ffb3b3'; }
  $('reg-item-btn').disabled = false;
}
$('reg-item-btn').addEventListener('click', registerItem);
$('reg-item-input').addEventListener('keydown', e => { if (e.key === 'Enter') registerItem(); });
$('reg-list').addEventListener('click', e => {
  const id = e.target.dataset && e.target.dataset.regDel;
  if (id && confirm('Remove this registered item?')) eel.delete_registered(+id)().then(loadRegistered);
});
loadRegistered();

`;

// =====================================================================================
//  Facial_recog
// =====================================================================================
const FR_BACKEND = `${PY} face-upload-backend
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
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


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


`;

const FR_CSS = `/* ${HTML} face-upload-css */
.up-box{margin-top:16px;padding-top:14px;border-top:1px solid var(--line)}
.up-thumbs{display:flex;gap:10px;flex-wrap:wrap;margin:10px 0 4px}
.up-thumbs:empty{display:none}
.up-thumbs figure{position:relative;width:64px;height:64px;margin:0}
.up-thumbs img{width:64px;height:64px;border-radius:8px;object-fit:cover;border:1px solid var(--line);background:#000}
.up-thumbs button{position:absolute;top:-6px;right:-6px;width:20px;height:20px;line-height:1;padding:0;border-radius:50%;cursor:pointer;font-size:13px;border:1px solid rgba(255,107,107,.6);background:#2a1214;color:#ffb3b3}
.btn:disabled{opacity:.5;cursor:not-allowed}
`;

const FR_PANEL = `
        <!-- ${HTML} face-upload-panel -->
        <div class="up-box">
          <div class="h" style="font-size:15px">Or register from photos <span id="up-state">0 / 3</span></div>
          <div class="hint">Upload 1 to 3 clear photos of one person (face looking at the camera works best).</div>
          <input type="file" id="up-files" accept="image/*" multiple hidden>
          <div class="btnrow" style="margin-bottom:6px"><button class="btn" id="up-pick">Choose photos</button></div>
          <div class="up-thumbs" id="up-thumbs"></div>
          <div class="row-in">
            <input id="up-name" aria-label="Name for the uploaded photos" placeholder="Full name" maxlength="30" autocomplete="off">
            <button class="btn go" id="up-btn" style="padding:9px 16px" disabled>Register from photos</button>
          </div>
          <div class="hint" id="up-msg" aria-live="polite" style="min-height:16px"></div>
        </div>`;

const FR_SCRIPT = `/* ${HTML} face-upload-script */
const UP_MAX = 3;
let upFiles = [];                                   // [{file, url}]
function upRender() {
  $('up-thumbs').innerHTML = upFiles.map((f, i) =>
    \`<figure><img alt="Photo \${i + 1}" src="\${f.url}"><button type="button" data-up-del="\${i}" aria-label="Remove photo \${i + 1}">×</button></figure>\`).join('');
  $('up-state').innerText = upFiles.length + ' / ' + UP_MAX;
  $('up-btn').disabled = upFiles.length === 0;
}
function upMsg(text, good) {
  $('up-msg').innerText = text;
  $('up-msg').style.color = good === undefined ? '' : good ? 'var(--lime)' : '#ffb3b3';
}
function upAdd(files) {
  let skipped = 0;
  for (const file of files) {
    if (!file.type.startsWith('image/')) { skipped++; continue; }
    if (upFiles.length >= UP_MAX) { upMsg('Only ' + UP_MAX + ' photos can be used. Remove one to add another.', false); break; }
    upFiles.push({ file, url: URL.createObjectURL(file) });
  }
  if (skipped) upMsg(skipped + ' file(s) skipped: not an image.', false);
  upRender();
}
/* shrink in the browser first: phone photos are several MB and the face only needs ~1000 px */
function upToDataUrl(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file), img = new Image();
    img.onload = () => {
      const s = Math.min(1, 1024 / Math.max(img.naturalWidth, img.naturalHeight));
      const c = document.createElement('canvas');
      c.width = Math.round(img.naturalWidth * s); c.height = Math.round(img.naturalHeight * s);
      c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
      URL.revokeObjectURL(url);
      resolve(c.toDataURL('image/jpeg', 0.9));
    };
    img.onerror = () => { URL.revokeObjectURL(url); reject(new Error(file.name + ' could not be opened (try a JPG or PNG)')); };
    img.src = url;
  });
}
async function upSubmit() {
  const name = $('up-name').value.trim();
  if (!name) { upMsg('Type a name first.', false); $('up-name').focus(); return; }
  if (!upFiles.length) { upMsg('Choose 1 to 3 photos first.', false); return; }
  $('up-btn').disabled = true; $('up-pick').disabled = true;
  upMsg('Analysing ' + upFiles.length + ' photo(s)…');
  try {
    const images = [];
    for (const f of upFiles) images.push(await upToDataUrl(f.file));
    const r = await eel.register_face_from_images(name, images)();
    upMsg([r.message].concat(r.notes || []).join(' '), r.ok);
    if (r.ok) {
      upFiles.forEach(f => URL.revokeObjectURL(f.url));
      upFiles = []; $('up-name').value = ''; upRender(); peopleVer = -1;
    }
  } catch (e) { upMsg('Could not register: ' + (e.message || e), false); }
  $('up-pick').disabled = false; $('up-btn').disabled = upFiles.length === 0;
}
$('up-pick').addEventListener('click', () => $('up-files').click());
$('up-files').addEventListener('change', e => { upMsg(''); upAdd([...e.target.files]); e.target.value = ''; });
$('up-thumbs').addEventListener('click', e => {
  const i = e.target.dataset && e.target.dataset.upDel;
  if (i === undefined) return;
  URL.revokeObjectURL(upFiles[+i].url); upFiles.splice(+i, 1); upMsg(''); upRender();
});
$('up-btn').addEventListener('click', upSubmit);
$('up-name').addEventListener('keydown', e => { if (e.key === 'Enter') upSubmit(); });

`;


// ---------------------------------------------------------------- unknown objects (Object_Detection)
const OD_UNKNOWN_CORE = `${PY} unknown-objects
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


`;

const OD_UNKNOWN_API = `@eel.expose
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


`;
const OD_UNKNOWN = OD_UNKNOWN_CORE + OD_UNKNOWN_API;

const OD_UNKNOWN_BTN = `<button class="btn" id="bg-btn">Learn empty scene</button>
        <div class="hint" id="bg-hint" style="flex-basis:100%;margin:0">Unknown objects: point the camera at the empty area and press Learn empty scene. Anything new that the model cannot name is then boxed in red.</div>`;

const OD_UNKNOWN_SCRIPT = `/* ${HTML} unknown-objects-script */
function updateBg(st) {
  const b = $('bg-btn');
  if (!b || st === undefined) return;
  b.innerText = st === 'learning' ? 'Learning… keep the view empty' : st === 'ready' ? 'Re-learn empty scene' : 'Learn empty scene';
  b.disabled = st === 'learning';
  $('bg-hint').innerText = st === 'ready'
    ? 'Empty scene learned. New objects the model cannot name appear as "unknown object" (red box). Press Re-learn if you move the camera or the furniture.'
    : st === 'learning' ? 'Learning the empty scene…'
    : 'Unknown objects: point the camera at the empty area and press Learn empty scene. Anything new that the model cannot name is then boxed in red.';
}
$('bg-btn').addEventListener('click', () => eel.learn_background()().then(m => { $('bg-hint').innerText = m; }));
function registerEvent(id) {
  const e = events.find(v => v.id === id);
  if (!e) return;
  const name = prompt('Name this foreign object:', e.label === 'unknown object' ? '' : e.label);
  if (!name || !name.trim()) return;
  eel.register_item(name.trim())().then(r => {
    botSay(r.message);
    if (r.ok) resolveEvent(id, 'verified');
  });
}

`;


const OD_BG_BLOCK = `
      <div class="blk" id="bg-blk"><!-- ${HTML} unknown-objects-top -->
        <div class="h">Unknown objects <span id="bg-state">Off</span></div>
        <button class="btn go" id="bg-btn-top" style="width:100%">Learn empty scene</button>
        <div class="hint" id="bg-hint-top" style="margin:8px 0 0">Step out of view and clear the objects you want to catch, press this (or click the badge on the video), then bring them back.</div>
      </div>`;

const OD_BG_HUD = `
        <div class="hud" id="bg-hud" style="bottom:14px;left:14px;color:#ffd27a">Unknown-object detection OFF: press "Learn empty scene"</div><!-- ${HTML} unknown-objects-hud -->`;

const OD_BG_SCRIPT = `/* ${HTML} unknown-objects-top-script */
function updateBgTop(st) {
  if (st === undefined) return;
  const hud = $('bg-hud'), top = $('bg-btn-top');
  $('bg-state').innerText = st === 'ready' ? 'On' : st === 'learning' ? 'Learning' : 'Off';
  $('bg-state').style.color = st === 'ready' ? 'var(--lime)' : '';
  top.innerText = st === 'learning' ? 'Learning… keep the view empty' : st === 'ready' ? 'Re-learn empty scene' : 'Learn empty scene';
  top.disabled = st === 'learning';
  hud.innerText = st === 'ready' ? 'Unknown-object detection ON'
    : st === 'learning' ? 'Learning the empty scene… keep the view clear'
    : 'Unknown-object detection OFF: press "Learn empty scene"';
  hud.style.color = st === 'ready' ? 'var(--lime)' : '#ffd27a';
}
$('bg-btn-top').addEventListener('click', () => eel.learn_background()().then(m => { $('bg-hint-top').innerText = m; }));

`;


const OD_ALERT_HUD = `
        <div class="hud" id="alert-hud" hidden style="top:52px;left:50%;transform:translateX(-50%);background:rgba(255,40,40,.88);color:#fff;font-size:14px;letter-spacing:.3px;border-color:#ff8080;white-space:nowrap"></div><!-- ${HTML} foreign-alert-hud -->`;

const OD_ALERT_SCRIPT = `/* ${HTML} foreign-alert-script */
function updateAlertHud(dets) {
  const hud = $('alert-hud');
  if (!hud) return;
  const names = [...new Set((dets || []).filter(x => x.foreign).map(x => x.label))];
  hud.hidden = names.length === 0;
  if (names.length) hud.innerText = '⚠ FOREIGN OBJECT: ' + names.join(', ');
}
$('bg-hud').style.cursor = 'pointer';
$('bg-hud').title = 'Click to learn the empty scene';
$('bg-hud').addEventListener('click', () => eel.learn_background()().then(m => { $('bg-hint-top').innerText = m; }));

`;

// =====================================================================================
//  main
// =====================================================================================
const root = findProjectRoot();
if (!root) {
  console.error("Could not find Object_Detection/ or Facial_recog/. Run this from the folder that contains them:\n  node patch-register.mjs");
  process.exit(1);
}
log(`Project folder: ${root}\n`);

// ---- Object_Detection
const od = path.join(root, "Object_Detection");
if (fs.existsSync(path.join(od, "app.py"))) {
  log("Object_Detection  (register a foreign item by name)");
  patchFile(path.join(od, "app.py"), [
    [
      "backend: register_item / list_registered / delete_registered (saved to registered_items.json)",
      (t) => {
        if (t.includes(`${PY} register-items-backend`)) return "already";
        return insertBefore(t, /# -+ THREAD 3: buzzer\n/, OD_BACKEND);
      },
    ],
    [
      "page is told when the list changes (works on every connected device)",
      (t) => {
        if (t.includes(`${PY} register-items-version`)) return "already";
        const old = '"allowed": sorted(state["allowed"]),';
        if (!t.includes(old)) return null;
        return t.replace(old, () => `${old}\n            "registered_ver": _reg_ver[0],   ${PY} register-items-version`);
      },
    ],
    [
      "unknown objects: learn the empty scene, box anything new the model cannot name",
      (t) => {
        if (t.includes(`${PY} unknown-objects`)) return "already";
        return insertBefore(t, /# -+ THREAD 2: detect \+ encode\n/, OD_UNKNOWN);
      },
    ],
    [
      "unknown objects: use them in the detection loop",
      (t) => {
        if (t.includes(`${PY} unknown-use`)) return "already";
        const a = 'confirm(detect(frame, state["conf"]), frame.shape[0] * frame.shape[1])';
        const b = 'cached = detect(frame, state["conf"])';
        if (t.includes(a)) return t.replace(a, () => 'confirm(_with_unknown(frame, detect(frame, state["conf"])), frame.shape[0] * frame.shape[1])').replace("# [patch.mjs] confirm-use", () => `# [patch.mjs] confirm-use ${PY} unknown-use`);
        if (t.includes(b)) return t.replace(b, () => `cached = _with_unknown(frame, detect(frame, state["conf"]))  ${PY} unknown-use`);
        return null;
      },
    ],
    [
      "unknown objects: send the learning status to the page",
      (t) => {
        if (t.includes(`${PY} unknown-status`)) return "already";
        const re = /( +)("allowed": sorted\(state\["allowed"\]\),)/;
        if (!re.test(t)) return null;
        return t.replace(re, (m, sp, rest) => `${sp}"bg": _bg_status(),   ${PY} unknown-status\n${m}`);
      },
    ],
    [
      "unknown objects v2: compare in colour (red brush on a dark mat) + detect small objects (coin)",
      (t) => {
        if (t.includes("UNKNOWN_COLOUR_DIFF")) return "already";
        const re = /# \[patch-register\] unknown-objects\n[\s\S]*?(?=@eel\.expose\ndef learn_background)/;
        return re.test(t) ? t.replace(re, () => OD_UNKNOWN_CORE) : null;
      },
    ],
    [
      "unknown objects v3: objects held in front of a person (skin and body ignored)",
      (t) => {
        if (t.includes("UNKNOWN_SKIN") || t.includes("UNKNOWN_CHROMA")) return "already";
        const re = /# \[patch-register\] unknown-objects\n[\s\S]*?(?=@eel\.expose\ndef learn_background)/;
        return re.test(t) ? t.replace(re, () => OD_UNKNOWN_CORE) : null;
      },
    ],
    [
      "unknown objects v4: no false boxes on your face/shirt + learn only when nobody is in view",
      (t) => {
        if (t.includes("UNKNOWN_CHROMA")) return "already";
        const re = /# \[patch-register\] unknown-objects\n[\s\S]*?(?=@eel\.expose\ndef learn_background)/;
        return re.test(t) ? t.replace(re, () => OD_UNKNOWN_CORE) : null;
      },
    ],
    [
      "unknown objects are never dropped for being small (coin)",
      (t) => {
        if (t.includes(`${PY} unknown-min-size`)) return "already";
        if (!t.includes("def confirm(")) return "already";          // no size filter in this copy of app.py
        const old = 'if (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) >= MIN_BOX_FRAC * frame_area]';
        if (!t.includes(old)) return null;
        return t.replace(old, () => `if d["label"] == "unknown object" or (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) >= MIN_BOX_FRAC * frame_area]  ${PY} unknown-min-size`);
      },
    ],
  ]);
  const html = path.join(od, "web", "index.html");
  if (fs.existsSync(html)) {
    patchFile(html, [
      [
        'dashboard panel "Manually registered items"',
        (t) => {
          if (t.includes(`${HTML} register-items-panel`)) return "already";
          return insertBefore(t, /  <footer class="foot">/, OD_PANEL);
        },
      ],
      [
        "script: register form, list and remove button",
        (t) => {
          if (t.includes(`${HTML} register-items-script`)) return "already";
          return insertBefore(t, /loadCameras\(\);\nloop\(\);\n<\/script>/, OD_SCRIPT);
        },
      ],
      [
        'button "Learn empty scene" in the Foreign object watch panel',
        (t) => {
          if (t.includes('id="bg-btn"')) return "already";
          const old = '<button class="btn" id="test-btn">Test buzzer</button>';
          return t.includes(old) ? t.replace(old, () => old + "\n        " + OD_UNKNOWN_BTN) : null;
        },
      ],
      [
        'script: bg button + "Register" on pending foreign objects',
        (t) => {
          if (t.includes(`${HTML} unknown-objects-script`)) return "already";
          return insertBefore(t, /loadCameras\(\);\nloop\(\);\n<\/script>/, OD_UNKNOWN_SCRIPT);
        },
      ],
      [
        "pending items get a Register button",
        (t) => {
          if (t.includes("registerEvent(${e.id})")) return "already";
          const old = "onclick=\"resolveEvent(${e.id},'dismissed')\">Dismiss</button>";
          return t.includes(old) ? t.replace(old, () => old + "<button class=\"mini\" onclick=\"registerEvent(${e.id})\">Register</button>") : null;
        },
      ],
      [
        "big Learn-empty-scene button under the Camera settings",
        (t) => {
          if (t.includes(`${HTML} unknown-objects-top -->`)) return "already";
          const re = /(<input type="range" id="conf"[^>]*>\n      <\/div>)/;
          return re.test(t) ? t.replace(re, (m) => m + OD_BG_BLOCK) : null;
        },
      ],
      [
        "status badge on the video (ON / OFF)",
        (t) => {
          if (t.includes(`${HTML} unknown-objects-hud`)) return "already";
          const re = /(<div class="hud model">[^<]*<\/div>)/;
          return re.test(t) ? t.replace(re, (m) => m + OD_BG_HUD) : null;
        },
      ],
      [
        "script for the new button + badge",
        (t) => {
          if (t.includes(`${HTML} unknown-objects-top-script`)) return "already";
          return insertBefore(t, /loadCameras\(\);\nloop\(\);\n<\/script>/, OD_BG_SCRIPT);
        },
      ],
      [
        "page shows the learning status",
        (t) => {
          if (t.includes(`${HTML} unknown-objects-hook`)) return "already";
          const old = "function render(d) {\n";
          return t.includes(old) ? t.replace(old, () => `${old}  updateBg(d.bg); /* ${HTML} unknown-objects-hook */\n`) : null;
        },
      ],
      [
        "page updates the new button + badge",
        (t) => {
          if (t.includes("updateBgTop(d.bg)")) return "already";
          const old = "updateBg(d.bg);";
          return t.includes(old) ? t.replace(old, () => "updateBg(d.bg); updateBgTop(d.bg);") : null;
        },
      ],
      [
        "red FOREIGN OBJECT banner on the video",
        (t) => {
          if (t.includes(`${HTML} foreign-alert-hud`)) return "already";
          const re = /(<div class="hud model">[^<]*<\/div>)/;
          return re.test(t) ? t.replace(re, (m) => m + OD_ALERT_HUD) : null;
        },
      ],
      [
        "script for the banner + clickable ON/OFF badge",
        (t) => {
          if (t.includes(`${HTML} foreign-alert-script`)) return "already";
          return insertBefore(t, /loadCameras\(\);\nloop\(\);\n<\/script>/, OD_ALERT_SCRIPT);
        },
      ],
      [
        "banner follows the detections",
        (t) => {
          if (t.includes("updateAlertHud(dets);")) return "already";
          const old = "  handleForeign(d, dets);\n";
          return t.includes(old) ? t.replace(old, () => old + "  updateAlertHud(dets);\n") : null;
        },
      ],
      [
        "panel text follows the status (no more stuck 'Learning...')",
        (t) => {
          if (t.includes("[patch-register] unknown-hint-sync")) return "already";
          const old = "  top.disabled = st === 'learning';\n";
          if (!t.includes(old)) return null;
          return t.replace(old, () => old + "  $('bg-hint-top').innerText = st === 'ready' ? 'Empty scene learned. Re-learn if you move the camera.' /* [patch-register] unknown-hint-sync */\n    : st === 'learning' ? 'Step out of view. Learning starts once nobody is in the picture.'\n    : 'Press the button, then step out of view. Anything new the model cannot name gets a red box.';\n");
        },
      ],
      [
        "keep the list in sync with the server",
        (t) => {
          if (t.includes(`${HTML} register-items-hook`)) return "already";
          const old = "function render(d) {\n";
          if (!t.includes(old)) return null;
          return t.replace(
            old,
            () => `${old}  if (d.registered_ver !== undefined && d.registered_ver !== regVer) { regVer = d.registered_ver; loadRegistered(); } /* ${HTML} register-items-hook */\n`
          );
        },
      ],
    ]);
  } else warn("Object_Detection/web/index.html not found");
  log("");
}

// ---- Facial_recog
const fr = path.join(root, "Facial_recog");
if (fs.existsSync(path.join(fr, "app.py"))) {
  log("Facial_recog  (register a face from 1-3 uploaded photos)");
  patchFile(path.join(fr, "app.py"), [
    [
      "backend: register_face_from_images (YuNet + SFace, same database as the live camera)",
      (t) => {
        if (t.includes(`${PY} face-upload-backend`)) return "already";
        return insertBefore(t, /@eel\.expose\ndef cancel_enroll\(\):/, FR_BACKEND);
      },
    ],
  ]);
  const html = path.join(fr, "web", "index.html");
  if (fs.existsSync(html)) {
    patchFile(html, [
      [
        "styles for the photo picker",
        (t) => {
          if (t.includes(`${HTML} face-upload-css`)) return "already";
          return insertBefore(t, /<\/style>/, FR_CSS);
        },
      ],
      [
        'upload UI inside the "Register new face" block (live camera method is kept)',
        (t) => {
          if (t.includes(`${HTML} face-upload-panel`)) return "already";
          // the hint line is the last thing in the block; the new UI goes between it and the block's closing </div>
          const re = /(<div class="hint" style="margin-top:8px">One person in frame\.[^<]*<\/div>)(\n      <\/div>)/;
          if (!re.test(t)) return null;
          return t.replace(re, (m, hint, close) => hint + FR_PANEL + close);
        },
      ],
      [
        "script: choose / preview / remove photos and register",
        (t) => {
          if (t.includes(`${HTML} face-upload-script`)) return "already";
          return insertBefore(t, /loadCameras\(\);\nloop\(\);\n<\/script>/, FR_SCRIPT);
        },
      ],
    ]);
  } else warn("Facial_recog/web/index.html not found");
  log("");
}

log("Done. Restart the app you changed (one at a time):");
log("  cd Object_Detection   (or Facial_recog)");
log("  python app.py");
