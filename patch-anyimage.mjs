#!/usr/bin/env node
// patch-anyimage.mjs: Facial_recog photo upload accepts ANY image type.
//  - file picker lists every common image extension (jpg, png, gif, webp, bmp, avif, svg, ico, tif, heic, jp2, ...)
//  - files whose browser MIME type is empty (e.g. .jfif, .tif, .heic on Windows/Linux) are no longer rejected
//  - formats a browser cannot open (TIFF, HEIC, JPEG 2000, TGA, PPM, ...) are converted to JPEG by the Pi (Pillow)
//  - if the browser fails to open any image, the Pi tries it as a fallback
// Run in the repo root:  node patch-anyimage.mjs      Safe to run twice. Needs patch-register.mjs and patch-heic.mjs applied first.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));

const ACCEPT =
  "image/*,.jpg,.jpeg,.jfif,.pjpeg,.pjp,.png,.apng,.gif,.webp,.bmp,.dib,.avif,.svg,.ico,.cur,.tif,.tiff,.heic,.heif,.hif,.jp2,.j2k,.jpx,.jxl,.ppm,.pgm,.pbm,.pnm,.tga,.pcx,.dds,.icns";

// ---------------------------------------------------------------- backend (Python)
const BACKEND = String.raw`# [patch-anyimage] Pillow turns any image format (TIFF, HEIC, JPEG 2000, TGA, ...) into a JPEG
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


`;

// ---------------------------------------------------------------- frontend (JS)
const FRONT = String.raw`/* [patch-anyimage] any image type */
const UP_EXT = /\.(jpe?g|jfif|pjpeg|pjp|png|apng|gif|webp|bmp|dib|avif|svgz?|ico|cur|tiff?|heic|heif|hif|jp2|j2k|jpx|jxl|ppm|pgm|pbm|pnm|tga|pcx|dds|icns)$/i;
const UP_BROWSER = /\.(jpe?g|jfif|pjpeg|pjp|png|apng|gif|webp|bmp|dib|avif|svgz?|ico|cur)$/i;   // browsers open these themselves
const upIsImage = f => /^image\//i.test(f.type) || UP_EXT.test(f.name);
const upNeedsServer = f => upIsHeic(f) || /^image\/(tiff?|jp2|jpx|jxl|x-tga|x-portable|x-pcx|vnd\.ms-dds|x-icns)/i.test(f.type)
  || (!UP_BROWSER.test(f.name) && !/^image\/(jpeg|png|gif|webp|bmp|avif|svg\+xml|x-icon|vnd\.microsoft\.icon|apng)$/i.test(f.type));
function upReadDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error('could not read the file'));
    reader.readAsDataURL(file);
  });
}
async function upServerConvert(file) {
  const r = await eel.convert_image(await upReadDataUrl(file))();
  if (!r.ok) throw new Error(file.name + ': ' + r.message);
  return r.image;
}
`;

const ADD_FN = String.raw`function upAdd(files) {
  let skipped = 0;
  for (const file of files) {
    if (!upIsImage(file)) { skipped++; continue; }
    if (upFiles.length >= UP_MAX) { upMsg('Only ' + UP_MAX + ' photos can be used. Remove one to add another.', false); break; }
    const server = upNeedsServer(file);
    const entry = { file, url: server ? '' : URL.createObjectURL(file) };
    upFiles.push(entry);
    if (server) upConvert(entry);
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
  if (t.includes("[patch-anyimage]")) { console.log(`[skip] ${name} (already patched)`); return; }
  const missing = steps.filter(([find]) => !find.test(t));
  if (missing.length) {
    console.log(`[WARN] ${name}: expected code not found - not changed`);
    missing.forEach(([find]) => console.log("         missing: " + find));
    problems++;
    return;
  }
  for (const [find, make] of steps) t = t.replace(find, make);
  fs.writeFileSync(file, crlf ? t.replace(/\n/g, "\r\n") : t);
  console.log(`[ok]   ${name}`);
}

patch(path.join(root, "Facial_recog", "app.py"), [
  // Pillow is needed for conversion (pillow-heif already pulls it in, this makes it explicit)
  [/ +\("pillow_heif", "pillow-heif", False, None\),[^\n]*\n/,
    (m) => '    ("PIL", "pillow", False, None),                 # any image format (TIFF, ...)\n' + m],
  // convert_image() goes right before the register function
  [/@eel\.expose\ndef register_face_from_images\(/, (m) => BACKEND + m],
  // if OpenCV cannot decode an upload, let Pillow try before giving up
  [/    return cv2\.imdecode\(np\.frombuffer\(raw, np\.uint8\), cv2\.IMREAD_COLOR\)\n/,
    () => `    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:                                  # [patch-anyimage] odd format: let Pillow convert it
        img = cv2.imdecode(np.frombuffer(base64.b64decode(_any_to_jpeg(raw).split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
    return img
`],
]);

patch(path.join(root, "Facial_recog", "web", "index.html"), [
  // 1. file picker
  [/id="up-files" accept="[^"]*"/, () => `id="up-files" accept="${ACCEPT}"`],
  // 2. helpers go right after upIsHeic (defined by patch-heic)
  [/(const upIsHeic = [^\n]*\n)/, (m) => m + FRONT],
  // 3. new upAdd
  [/function upAdd\(files\) \{[\s\S]*?\n\}\n/, () => ADD_FN],
  // 4. conversion uses the generic backend function
  [/eel\.convert_heic\(data\)\(\)/, () => "eel.convert_image(data)()"],
  // 5. if the browser cannot open an image, the Pi tries it
  [/f\.jpeg \|\| await upToDataUrl\(f\.file\)/, () => "f.jpeg || await upToDataUrl(f.file).catch(() => upServerConvert(f.file))"],
]);

console.log(problems
  ? `\nFinished with ${problems} warning(s).`
  : "\nDone. Commit, push, pull on the Pi, then run python app.py in Facial_recog with internet (installs pillow once).");
