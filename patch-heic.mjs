#!/usr/bin/env node
// patch-heic.mjs: accept .heic / .heif photos (iPhone) for face registration.
// Run in the project folder:  node patch-heic.mjs      Safe to run twice. Needs patch-register.mjs applied first.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));

const BACKEND = String.raw`# [patch-heic] browsers cannot open HEIC, so the Pi turns it into a JPEG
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


`;

const ADD = String.raw`const upIsHeic = f => /\.(heic|heif)$/i.test(f.name) || /^image\/hei[cf]/i.test(f.type);   /* [patch-heic] */
async function upConvert(entry) {
  try {
    const data = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(new Error('could not read the file'));
      reader.readAsDataURL(entry.file);
    });
    const r = await eel.convert_heic(data)();
    if (!r.ok) throw new Error(r.message);
    entry.url = entry.jpeg = r.image;
  } catch (e) {
    upFiles = upFiles.filter(f => f !== entry);
    upMsg(entry.file.name + ': ' + (e.message || e), false);
  }
  upRender();
}
function upAdd(files) {
  let skipped = 0;
  for (const file of files) {
    const heic = upIsHeic(file);
    if (!heic && !file.type.startsWith('image/')) { skipped++; continue; }
    if (upFiles.length >= UP_MAX) { upMsg('Only ' + UP_MAX + ' photos can be used. Remove one to add another.', false); break; }
    const entry = { file, url: heic ? '' : URL.createObjectURL(file) };
    upFiles.push(entry);
    if (heic) upConvert(entry);
  }
  if (skipped) upMsg(skipped + ' file(s) skipped: not an image.', false);
  upRender();
}
`;

let problems = 0;
function patch(file, steps) {
  const name = path.relative(root, file);
  if (!fs.existsSync(file)) { console.log(`[WARN] ${name} not found`); problems++; return; }
  const raw = fs.readFileSync(file, "utf8"), crlf = raw.includes("\r\n");
  let t = raw.replace(/\r\n/g, "\n");
  if (t.includes("[patch-heic]")) { console.log(`[skip] ${name} (already patched)`); return; }
  if (!steps.every(([find]) => find.test(t))) { console.log(`[WARN] ${name}: expected code not found - not changed`); problems++; return; }
  for (const [find, make] of steps) t = t.replace(find, make);
  fs.writeFileSync(file, crlf ? t.replace(/\n/g, "\r\n") : t);
  console.log(`[ok]   ${name}`);
}

patch(path.join(root, "Facial_recog", "app.py"), [
  [/ +\("vosk", "vosk", False, None\),[^\n]*\n/, (m) => m + '    ("pillow_heif", "pillow-heif", False, None),  # HEIC photos\n'],
  [/@eel\.expose\ndef register_face_from_images\(/, (m) => BACKEND + m],
]);
patch(path.join(root, "Facial_recog", "web", "index.html"), [
  [/id="up-files" accept="image\/\*"/, () => 'id="up-files" accept="image/*,.heic,.heif"'],
  [/function upAdd\(files\) \{[\s\S]*?\n\}\n/, () => ADD],
  [/`<figure><img alt="Photo \$\{i \+ 1\}" src="\$\{f\.url\}">/,
    () => "`<figure>${f.url ? `<img alt=\"Photo ${i + 1}\" src=\"${f.url}\">` : '<span class=\"hint\">Converting…</span>'}"],
  [/\$\('up-btn'\)\.disabled = upFiles\.length === 0;\n\}/, () => "$('up-btn').disabled = upFiles.length === 0 || upFiles.some(f => !f.url);\n}"],
  [/for \(const f of upFiles\) images\.push\(await upToDataUrl\(f\.file\)\);/, () => "for (const f of upFiles) images.push(f.jpeg || await upToDataUrl(f.file));"],
  [/if \(!upFiles\.length\) \{ upMsg\('Choose 1 to 3 photos first\.', false\); return; \}\n/,
    (m) => m + "  if (upFiles.some(f => !f.url)) { upMsg('Still converting a photo. Try again in a moment.', false); return; }\n"],
]);
console.log(problems ? `\nFinished with ${problems} warning(s).` : "\nDone. Commit, push, pull on the Pi, then run python app.py in Facial_recog with internet.");
