// Image pipeline - runs entirely in the browser (OpenCV.js + MediaPipe + ONNX Runtime Web).
//   analyze()  : load photo, person mask (background model), face landmarks, auto-orient
//   prepare()  : blemish fix, airbrush, dark-skin exposure, white background, heal/inpaint
//   render()   : straighten, scale + crop to the selected document spec, tone adjustments
import { FaceDetector, FaceLandmarker, FilesetResolver, ImageSegmenter } from "../vendor/mediapipe/vision_bundle.mjs";
import * as ort from "../vendor/ort/ort.wasm.min.mjs";

export const DPI = 300;
const MAX_SIDE = 2000;
const FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
  152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
const EYE_A = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246];
const EYE_B = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398];
const BROW_A = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107];
const BROW_B = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336];
const LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185];
const NOSTRILS = [48, 64, 98, 97, 2, 326, 327, 294, 278, 219, 439];
const CHIN = 152, FOREHEAD = 10, NOSE_TIP = 1;
const IRIS_A = [468, 469, 470, 471, 472], IRIS_B = [473, 474, 475, 476, 477];

export class PhotoError extends Error {}

// ------------------------------------------------------------------ model loading
let cv = null, landmarker = null, detector = null, partsModel = null, segSession = null;
const base = new URL("../", import.meta.url).href;

// NB: the OpenCV.js module object is "thenable" - never return/await it directly or the promise
// machinery keeps re-resolving it forever. Assign it to the module variable instead.
async function waitForCv() {
  for (let i = 0; i < 900; i++) {
    const c = window.cv;
    if (c && c.Mat && c.inpaint) {
      cv = c;
      // reserve working memory once (enough for a large photo), so the heap never has to move mid-step
      try { const big = new cv.Mat(9000, 9000, cv.CV_32FC1); big.delete(); } catch { /* low-memory device: grow on demand */ }
      return;
    }
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new PhotoError("Image library failed to load - reload the page.");
}

export async function loadModels(progress = () => {}) {
  if (cv && landmarker && detector && partsModel && segSession) return;
  progress("Loading image tools…");
  await waitForCv();
  progress("Loading face model…");
  const fileset = await FilesetResolver.forVisionTasks(base + "vendor/mediapipe/wasm");
  landmarker = await FaceLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: base + "models/face_landmarker.task", delegate: "CPU" },
    runningMode: "IMAGE", numFaces: 2, minFaceDetectionConfidence: 0.4,
  });
  detector = await FaceDetector.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: base + "models/face_detector.tflite", delegate: "CPU" },
    runningMode: "IMAGE", minDetectionConfidence: 0.5,
  });
  partsModel = await ImageSegmenter.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: base + "models/selfie_multiclass.tflite", delegate: "CPU" },
    runningMode: "IMAGE", outputConfidenceMasks: true, outputCategoryMask: false,
  });
  progress("Loading background model…");
  ort.env.wasm.wasmPaths = base + "vendor/ort/";
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
  // the model is stored in 3 parts (< 25 MB each, so it can be uploaded through GitHub's website)
  const parts = await Promise.all([0, 1, 2].map(async (i) => {
    const r = await fetch(base + `models/u2net_human_seg_q8.onnx.part${i}`);
    if (!r.ok) throw new PhotoError("Background model file missing - check the models folder was uploaded.");
    return new Uint8Array(await r.arrayBuffer());
  }));
  const model = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  parts.reduce((off, p) => { model.set(p, off); return off + p.length; }, 0);
  segSession = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
  progress("");
}

// ------------------------------------------------------------------ small helpers
function tracker() {
  const list = [];
  const t = (m) => { list.push(m); return m; };
  t.free = () => { for (const m of list) { try { m.delete(); } catch { /* already freed */ } } list.length = 0; };
  return t;
}
const oddK = (v, lo = 3, hi = 255) => { let k = Math.max(lo, Math.min(hi, Math.round(v))); return k % 2 ? k : k + 1; };

export function matToCanvas(mat, canvas = document.createElement("canvas")) { cv.imshow(canvas, mat); return canvas; }

function canvasToRgbMat(canvas) {
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const rgba = cv.matFromImageData(ctx.getImageData(0, 0, canvas.width, canvas.height));
  const rgb = new cv.Mat(); cv.cvtColor(rgba, rgb, cv.COLOR_RGBA2RGB); rgba.delete();
  return rgb;
}

async function fileToCanvas(blob) {
  let bmp;
  try { bmp = await createImageBitmap(blob, { imageOrientation: "from-image" }); }
  catch { throw new PhotoError("Could not read this image. Use JPG or PNG (iPhone HEIC: export as JPG)."); }
  const s = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height));
  const c = document.createElement("canvas");
  c.width = Math.round(bmp.width * s); c.height = Math.round(bmp.height * s);
  const g = c.getContext("2d", { willReadFrequently: true });
  g.imageSmoothingQuality = "high"; g.drawImage(bmp, 0, 0, c.width, c.height); bmp.close?.();
  return c;
}

// ------------------------------------------------------------------ segmentation (u2net_human_seg)
// Returns a FLOAT mask (CV_32F, 0..1) at the size of `rgb`, enlarged smoothly from the model's 320x320 output.
async function personMaskF(rgb) {
  const t = tracker();
  const S = 320;
  const small = t(new cv.Mat()); cv.resize(rgb, small, new cv.Size(S, S), 0, 0, cv.INTER_AREA);
  const d = small.data; let mx = 0; for (let i = 0; i < d.length; i++) if (d[i] > mx) mx = d[i];
  mx = mx || 1;
  const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
  const x = new Float32Array(3 * S * S);
  for (let i = 0, p = 0; i < S * S; i++, p += 3)
    for (let c = 0; c < 3; c++) x[c * S * S + i] = (d[p + c] / mx - mean[c]) / std[c];
  const out = await segSession.run({ [segSession.inputNames[0]]: new ort.Tensor("float32", x, [1, 3, S, S]) });
  const pred = out[segSession.outputNames[0]].data;
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < S * S; i++) { if (pred[i] < lo) lo = pred[i]; if (pred[i] > hi) hi = pred[i]; }
  const m = t(new cv.Mat(S, S, cv.CV_32F)), MD = m.data32F;
  for (let i = 0; i < S * S; i++) MD[i] = (pred[i] - lo) / (hi - lo || 1);
  const full = new cv.Mat(); cv.resize(m, full, new cv.Size(rgb.cols, rgb.rows), 0, 0, cv.INTER_CUBIC);
  const F = full.data32F; for (let i = 0; i < F.length; i++) F[i] = F[i] < 0 ? 0 : F[i] > 1 ? 1 : F[i];
  t.free();
  return full;
}

// Second, close-up model pass on the head and shoulders (more detail for hair and face edges), blended in softly.
async function headPassF(rgb, aF, lm, faceW) {
  const ys = lm.map((p) => p[1]), xs = lm.map((p) => p[0]);
  const cx = (Math.min(...xs) + Math.max(...xs)) / 2;
  const x0 = Math.max(0, Math.round(cx - faceW * 1.1)), x1 = Math.min(rgb.cols, Math.round(cx + faceW * 1.1));
  const y0 = Math.max(0, Math.round(Math.min(...ys) - faceW * 0.9)), y1 = Math.min(rgb.rows, Math.round(Math.max(...ys) + faceW * 0.7));
  const w = x1 - x0, h = y1 - y0;
  // only worth it when the head area is much bigger than the model's 320 px input, and not most of the photo
  if (Math.min(w, h) < 480 || w * h > rgb.cols * rgb.rows * 0.6) return;
  const crop = rgb.roi(new cv.Rect(x0, y0, w, h)).clone();
  const m = await personMaskF(crop); crop.delete();
  // it may only refine the EDGE zone of the main mask - never erase the solid inside or add far-away blobs
  const W = aF.cols, H = aF.rows;
  const zone = new cv.Mat(H, W, cv.CV_8UC1);
  const A = aF.data32F; let ZD = zone.data;
  for (let i = 0; i < W * H; i++) ZD[i] = A[i] > 0.03 && A[i] < 0.97 ? 255 : 0;
  const kz = Math.max(5, Math.round(faceW * 0.08)) | 1;
  const se = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(kz, kz)); cv.dilate(zone, zone, se); se.delete();
  cv.GaussianBlur(zone, zone, new cv.Size(0, 0), kz / 4);
  ZD = zone.data;
  const A2 = aF.data32F, M2 = m.data32F;
  const fx = w * 0.12, fy = h * 0.12;
  for (let y = 0; y < h; y++) {
    const wy = Math.min(1, (y0 === 0 ? 1e9 : y) / fy, (y1 === rgb.rows ? 1e9 : h - 1 - y) / fy);
    for (let x = 0; x < w; x++) {
      const i = (y + y0) * W + x + x0;
      const wt = Math.min(wy, (x0 === 0 ? 1e9 : x) / fx, (x1 === rgb.cols ? 1e9 : w - 1 - x) / fx) * (ZD[i] / 255);
      if (wt <= 0) continue;
      A2[i] = A2[i] * (1 - wt) + M2[y * w + x] * wt;
    }
  }
  zone.delete(); m.delete();
}

/** manual background brush: edits = [{mask (source space), mode: "erase"|"restore"}] applied over the auto mask */
export function applyAlphaEdits(a, edits) {
  a.alpha0.copyTo(a.alpha);
  const A = a.alpha.data;
  for (const { mask, mode } of edits) {
    const soft = new cv.Mat(); cv.GaussianBlur(mask, soft, new cv.Size(0, 0), 1.2);
    const S = soft.data;
    for (let i = 0; i < A.length; i++) {
      const w = S[i] / 255; if (!w) continue;
      A[i] = Math.round(mode === "erase" ? A[i] * (1 - w) : A[i] + (255 - A[i]) * w);
    }
    soft.delete();
  }
  a.crownCache.clear();
}


// Colour guided filter (He et al.): snaps the soft model mask to the real edges of the photo using all three
// colour channels (blonde hair vs bright sky differ in colour even when brightness is similar). Small radius,
// so it follows hair edges without streaks. Input/output: CV_32F 0..1.
function guidedMatte(rgb, pF, r, eps) {
  const t = tracker();
  const W = rgb.cols, H = rgb.rows, N = W * H, ks = new cv.Size(2 * r + 1, 2 * r + 1);
  const I = t(new cv.Mat()); rgb.convertTo(I, cv.CV_32FC3, 1 / 255);
  const ch = t(new cv.MatVector()); cv.split(I, ch);
  const R = t(ch.get(0)), G = t(ch.get(1)), B = t(ch.get(2));
  // NB: read .data32F views only after ALL allocations - a memory resize invalidates earlier views
  const boxM = (m) => { const o = t(new cv.Mat()); cv.boxFilter(m, o, -1, ks); return o; };
  const mul = (a, b) => { const o = t(new cv.Mat()); cv.multiply(a, b, o); return o; };
  const bR = boxM(R), bG = boxM(G), bB = boxM(B), bP = boxM(pF);
  const bRP = boxM(mul(R, pF)), bGP = boxM(mul(G, pF)), bBP = boxM(mul(B, pF));
  const bRR = boxM(mul(R, R)), bRG = boxM(mul(R, G)), bRB = boxM(mul(R, B)), bGG = boxM(mul(G, G)), bGB = boxM(mul(G, B)), bBB = boxM(mul(B, B));
  const aR = t(new cv.Mat(H, W, cv.CV_32F)), aG = t(new cv.Mat(H, W, cv.CV_32F)), aB = t(new cv.Mat(H, W, cv.CV_32F)), bb = t(new cv.Mat(H, W, cv.CV_32F));
  const mR = bR.data32F, mG = bG.data32F, mB = bB.data32F, mP = bP.data32F, mRP = bRP.data32F, mGP = bGP.data32F, mBP = bBP.data32F;
  const mRR = bRR.data32F, mRG = bRG.data32F, mRB = bRB.data32F, mGG = bGG.data32F, mGB = bGB.data32F, mBB = bBB.data32F;
  const AR = aR.data32F, AG = aG.data32F, AB = aB.data32F, BB = bb.data32F;
  for (let i = 0; i < N; i++) {
    const r0 = mR[i], g0 = mG[i], b0 = mB[i], p0 = mP[i];
    const cr = mRP[i] - r0 * p0, cg = mGP[i] - g0 * p0, cb = mBP[i] - b0 * p0;
    const s11 = mRR[i] - r0 * r0 + eps, s12 = mRG[i] - r0 * g0, s13 = mRB[i] - r0 * b0;
    const s22 = mGG[i] - g0 * g0 + eps, s23 = mGB[i] - g0 * b0, s33 = mBB[i] - b0 * b0 + eps;
    // inverse of the symmetric 3x3 covariance
    const i11 = s22 * s33 - s23 * s23, i12 = s13 * s23 - s12 * s33, i13 = s12 * s23 - s13 * s22;
    const i22 = s11 * s33 - s13 * s13, i23 = s12 * s13 - s11 * s23, i33 = s11 * s22 - s12 * s12;
    const det = s11 * i11 + s12 * i12 + s13 * i13;
    const ar = (i11 * cr + i12 * cg + i13 * cb) / det, ag = (i12 * cr + i22 * cg + i23 * cb) / det, ab = (i13 * cr + i23 * cg + i33 * cb) / det;
    AR[i] = ar; AG[i] = ag; AB[i] = ab; BB[i] = p0 - ar * r0 - ag * g0 - ab * b0;
  }
  const QR = boxM(aR), QG = boxM(aG), QB = boxM(aB), Qb = boxM(bb);
  const out = new cv.Mat(H, W, cv.CV_32F);
  const qR = QR.data32F, qG = QG.data32F, qB = QB.data32F, qb = Qb.data32F, O = out.data32F, Rd = R.data32F, Gd = G.data32F, Bd = B.data32F;
  for (let i = 0; i < N; i++) { const q = qR[i] * Rd[i] + qG[i] * Gd[i] + qB[i] * Bd[i] + qb[i]; O[i] = q < 0 ? 0 : q > 1 ? 1 : q; }
  t.free();
  return out;
}

const smoothstep = (lo, hi, v) => { const x = (v - lo) / (hi - lo); return x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x); };

// Keep the person (largest solid region) and fade out stray specks - with a soft border, never a hard cut.
function keepLargestF(aF) {
  const t = tracker();
  const W = aF.cols, H = aF.rows, N = W * H;
  const bin = t(new cv.Mat(H, W, cv.CV_8UC1)), A = aF.data32F;
  const BD = bin.data; for (let i = 0; i < N; i++) BD[i] = A[i] > 0.5 ? 255 : 0;
  const lab = t(new cv.Mat()), stats = t(new cv.Mat()), cent = t(new cv.Mat());
  const n = cv.connectedComponentsWithStats(bin, lab, stats, cent, 8, cv.CV_32S);
  if (n > 2) {
    let keep = 1, best = 0;
    for (let i = 1; i < n; i++) { const ar = stats.intAt(i, cv.CC_STAT_AREA); if (ar > best) { best = ar; keep = i; } }
    const blob = t(new cv.Mat(H, W, cv.CV_8UC1)); const L = lab.data32S;
    let OD = blob.data; for (let i = 0; i < N; i++) OD[i] = L[i] === keep ? 255 : 0;
    const k = Math.max(9, Math.round(Math.max(W, H) * 0.012)) | 1;
    const se = t(cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(k, k))); cv.dilate(blob, blob, se);
    cv.GaussianBlur(blob, blob, new cv.Size(0, 0), k / 4);
    OD = blob.data; const AA = aF.data32F;
    for (let i = 0; i < N; i++) AA[i] *= OD[i] / 255;
  }
  t.free();
}

/** float mask -> soft edge zone (pixels within `rad` px of the transition), as CV_8UC1 */
function edgeZone(a8, rad) {
  const t = tracker();
  const W = a8.cols, H = a8.rows, N = W * H;
  const z = new cv.Mat(H, W, cv.CV_8UC1);
  const ZZ = z.data, AA = a8.data;
  for (let i = 0; i < N; i++) ZZ[i] = AA[i] > 4 && AA[i] < 251 ? 255 : 0;
  const k = 2 * Math.max(1, Math.round(rad)) + 1;
  const se = t(cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(k, k))); cv.dilate(z, z, se);
  t.free();
  return z;
}

// In the edge zone only: pixels whose colour matches the background behind them are background.
// The decision is smoothed over neighbouring pixels, so it never leaves holes or speckles.
function cleanEdgeSoft(rgb, a8, bgEst, rad) {
  const t = tracker();
  const W = rgb.cols, H = rgb.rows, N = W * H;
  const zone = t(edgeZone(a8, rad));
  const wbg = t(cv.Mat.zeros(H, W, cv.CV_32F));
  const D = rgb.data, B = bgEst.data, ZD = zone.data, Wb = wbg.data32F;
  for (let i = 0, p = 0; i < N; i++, p += 3) {
    if (!ZD[i]) continue;
    const d = Math.hypot(D[p] - B[p], D[p + 1] - B[p + 1], D[p + 2] - B[p + 2]);
    Wb[i] = d >= 34 ? 0 : d <= 10 ? 1 : (34 - d) / 24;
  }
  cv.GaussianBlur(wbg, wbg, new cv.Size(0, 0), 1.2);
  const Wb2 = wbg.data32F, A2 = a8.data, ZD2 = zone.data;
  for (let i = 0; i < N; i++) if (ZD2[i] && Wb2[i] > 0.001) A2[i] = Math.round(A2[i] * (1 - Math.min(1, Wb2[i])));
  t.free();
}

// Smooth estimate of what the background looked like behind every pixel (from nearby background pixels)
function estimateBackground(rgb, alpha, coarseOnly = false) {
  const t = tracker();
  const W = rgb.cols, H = rgb.rows, s = Math.min(1, 360 / Math.max(W, H));
  const sw = Math.max(1, Math.round(W * s)), sh = Math.max(1, Math.round(H * s));
  const small = t(new cv.Mat()), as = t(new cv.Mat());
  cv.resize(rgb, small, new cv.Size(sw, sh), 0, 0, cv.INTER_AREA); cv.resize(alpha, as, new cv.Size(sw, sh), 0, 0, cv.INTER_AREA);
  const num = t(new cv.Mat(sh, sw, cv.CV_32FC3)), den = t(new cv.Mat(sh, sw, cv.CV_32F));
  let gr = 0, gg = 0, gb = 0, gn = 0;
  const AS = as.data, DN = den.data32F, NM = num.data32F, SM = small.data;
  for (let i = 0, p = 0; i < sw * sh; i++, p += 3) {
    const u = 1 - AS[i] / 255, w = u * u * u * u;          // only trust clear background
    DN[i] = w;
    for (let c = 0; c < 3; c++) NM[p + c] = SM[p + c] * w;
    if (w > 0.9) { gr += SM[p]; gg += SM[p + 1]; gb += SM[p + 2]; gn++; }
  }
  // two scales: a close-range estimate (follows shadows on the wall right up to the outline) wherever enough
  // wall is nearby, and a wide one elsewhere; average background far inside the person.
  const blur = (sig) => { const nB = t(new cv.Mat()), dB = t(new cv.Mat());
    cv.GaussianBlur(num, nB, new cv.Size(0, 0), sig); cv.GaussianBlur(den, dB, new cv.Size(0, 0), sig); return [nB, dB]; };
  const [nF, dF] = blur(Math.max(1.5, Math.max(sw, sh) * 0.012));
  const [nC, dC] = blur(Math.max(3, Math.max(sw, sh) * 0.05));
  const g = gn ? [gr / gn, gg / gn, gb / gn] : [255, 255, 255];
  const est = t(new cv.Mat(sh, sw, cv.CV_8UC3)), ED = est.data;
  const DF = dF.data32F, DC = dC.data32F, NF = nF.data32F, NC = nC.data32F;
  for (let i = 0, p = 0; i < sw * sh; i++, p += 3) {
    const df = DF[i], dc = DC[i];
    const kf = coarseOnly ? 0 : Math.min(1, df / 0.08), kc = Math.min(1, dc / 0.02);
    for (let c = 0; c < 3; c++) {
      const coarse = dc > 1e-6 ? (NC[p + c] / dc) * kc + g[c] * (1 - kc) : g[c];
      const fine = df > 1e-6 ? NF[p + c] / df : coarse;
      ED[p + c] = Math.round(fine * kf + coarse * (1 - kf));
    }
  }
  const full = new cv.Mat(); cv.resize(est, full, new cv.Size(W, H), 0, 0, cv.INTER_LINEAR);
  t.free();
  return full;
}

// Shadows cast on the wall next to the person: same colour as the wall, just darker, smooth (no texture),
// and they fade SOFTLY into the lit wall. Hair has texture; shoulders, clothes and hair edges meet the wall
// with a SHARP edge. Only patches that pass all of these tests are cleared - never the face.
function removeShadows(rgb, alpha, bgEst, lm, faceW) {
  const t = tracker();
  const W = rgb.cols, H = rgb.rows, N = W * H;
  // luminance, its local texture and edge strength
  const Y = t(new cv.Mat(H, W, cv.CV_32F)), Yb = t(new cv.Mat(H, W, cv.CV_32F));
  const YD = Y.data32F, YBD = Yb.data32F, D = rgb.data, B = bgEst.data;
  for (let i = 0, p = 0; i < N; i++, p += 3) { YD[i] = 0.299 * D[p] + 0.587 * D[p + 1] + 0.114 * D[p + 2]; YBD[i] = 0.299 * B[p] + 0.587 * B[p + 1] + 0.114 * B[p + 2]; }
  const Ys = t(new cv.Mat()); cv.GaussianBlur(Y, Ys, new cv.Size(0, 0), 1.2);
  const k = 7, ks = new cv.Size(k, k);
  const m1 = t(new cv.Mat()), m2 = t(new cv.Mat()), Y2 = t(new cv.Mat()); cv.multiply(Y, Y, Y2);
  cv.boxFilter(Y, m1, -1, ks); cv.boxFilter(Y2, m2, -1, ks);
  const gx = t(new cv.Mat()), gy = t(new cv.Mat()); cv.Sobel(Ys, gx, cv.CV_32F, 1, 0, 3); cv.Sobel(Ys, gy, cv.CV_32F, 0, 1, 3);
  // protect the face (and a margin around it)
  // (a slightly enlarged face oval, drawn directly - much faster than growing the outline pixel by pixel)
  const face = t(cv.Mat.zeros(H, W, cv.CV_8UC1));
  const ov = FACE_OVAL.map((i) => lm[i]), ocx = ov.reduce((a, p) => a + p[0], 0) / ov.length, ocy = ov.reduce((a, p) => a + p[1], 0) / ov.length;
  const grow = faceW * 0.125;
  fillPolys(face, [ov.map(([x, y]) => { const dx = x - ocx, dy = y - ocy, d = Math.hypot(dx, dy) || 1; return [x + (dx / d) * grow, y + (dy / d) * grow]; })], 255);
  // shadow candidates
  const cand = t(cv.Mat.zeros(H, W, cv.CV_8UC1)), C = cand.data;
  const FD = face.data, M1 = m1.data32F, M2 = m2.data32F, YD2 = Y.data32F, YB2 = Yb.data32F, AD = alpha.data, D2 = rgb.data, B2 = bgEst.data;
  for (let i = 0, p = 0; i < N; i++, p += 3) {
    if (AD[i] === 0 || FD[i]) continue;
    const y = YD2[i], yb = YB2[i]; if (yb < 40) continue;
    const ratio = y / yb; if (ratio < 0.35 || ratio > 0.97) continue;              // darker than the wall, not black
    const s1 = D2[p] + D2[p + 1] + D2[p + 2] + 1, s2 = B2[p] + B2[p + 1] + B2[p + 2] + 1;
    const dc = Math.abs(D2[p] / s1 - B2[p] / s2) + Math.abs(D2[p + 1] / s1 - B2[p + 1] / s2) + Math.abs(D2[p + 2] / s1 - B2[p + 2] / s2);
    if (dc > 0.06) continue;                                                       // same colour as the wall
    const mu = M1[i], sd = Math.sqrt(Math.max(0, M2[i] - mu * mu));
    if (sd > 10) continue;                                                         // smooth (hair is textured)
    C[i] = 255;
  }
  const labs = t(new cv.Mat()), stats = t(new cv.Mat()), cent = t(new cv.Mat());
  const n = cv.countNonZero(cand) ? cv.connectedComponentsWithStats(cand, labs, stats, cent, 8, cv.CV_32S) : 0;
  if (n > 1) {
    // per patch: how much of its outline touches clear background, and how sharp that boundary is
    const touch = new Float64Array(n), gsum = new Float64Array(n), border = new Float64Array(n);
    const L = labs.data32S, GX = gx.data32F, GY = gy.data32F, AD3 = alpha.data;
    for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
      const i = y * W + x, l = L[i]; if (!l) continue;
      let edge = false, bgN = false;
      if (L[i - 1] !== l) { edge = true; if (AD3[i - 1] < 30) bgN = true; }
      if (L[i + 1] !== l) { edge = true; if (AD3[i + 1] < 30) bgN = true; }
      if (L[i - W] !== l) { edge = true; if (AD3[i - W] < 30) bgN = true; }
      if (L[i + W] !== l) { edge = true; if (AD3[i + W] < 30) bgN = true; }
      if (!edge) continue;
      border[l]++;
      if (bgN) { touch[l]++; gsum[l] += Math.hypot(GX[i], GY[i]); }
    }
    const minA = Math.max(20, (faceW * 0.02) ** 2), keep = new Uint8Array(n);
    for (let l = 1; l < n; l++) {
      if (stats.intAt(l, cv.CC_STAT_AREA) < minA || touch[l] < 8) continue;
      const frac = touch[l] / border[l], g = gsum[l] / touch[l];
      if (frac >= 0.12 && g < 18) keep[l] = 1;                                     // attached to the wall, soft edge
    }
    let any = false;
    const sh = t(cv.Mat.zeros(H, W, cv.CV_8UC1));
    let SH = sh.data;
    for (let i = 0; i < N; i++) if (keep[L[i]]) { SH[i] = 255; any = true; }
    if (any) {
      cv.GaussianBlur(sh, sh, new cv.Size(0, 0), 1.5);
      SH = sh.data; const AD4 = alpha.data;
      for (let i = 0; i < N; i++) if (SH[i]) AD4[i] = Math.round(AD4[i] * (1 - SH[i] / 255));
      // bgEst under a removed shadow: use the shadowed wall itself so the white fill is clean
    }
  }
  t.free();
  return alpha;
}

// The last few pixels of the outline: wall-coloured but darker than the lit wall = shadow on the wall -> clear it.
// (Skin has a different colour; dark hair/beards are far darker than a shadow.) Smoothed, edge zone only.
function shadowRimSoft(rgb, a8, rad) {
  const t = tracker();
  const W = rgb.cols, H = rgb.rows, N = W * H;
  const lit = t(estimateBackground(rgb, a8, true));                           // the wall as if fully lit
  const zone = t(edgeZone(a8, rad));
  const ws = t(cv.Mat.zeros(H, W, cv.CV_32F));
  const D = rgb.data, A = a8.data, L = lit.data, ZD = zone.data, Ws = ws.data32F;
  for (let i = 0, p = 0; i < N; i++, p += 3) {
    if (!ZD[i] || !A[i]) continue;
    const y = 0.299 * D[p] + 0.587 * D[p + 1] + 0.114 * D[p + 2], yl = 0.299 * L[p] + 0.587 * L[p + 1] + 0.114 * L[p + 2];
    if (yl < 60) continue;
    const ratio = y / yl; if (ratio < 0.45 || ratio > 1.02) continue;
    const s1 = D[p] + D[p + 1] + D[p + 2] + 1, s2 = L[p] + L[p + 1] + L[p + 2] + 1;
    const dc = Math.abs(D[p] / s1 - L[p] / s2) + Math.abs(D[p + 1] / s1 - L[p + 1] / s2) + Math.abs(D[p + 2] / s1 - L[p + 2] / s2);
    Ws[i] = 1 - smoothstep(0.02, 0.06, dc);
  }
  cv.GaussianBlur(ws, ws, new cv.Size(0, 0), 1.2);
  const W2 = ws.data32F, A2 = a8.data;
  for (let i = 0; i < N; i++) if (W2[i] > 0.001) A2[i] = Math.round(A2[i] * (1 - Math.min(1, W2[i])));
  t.free();
}

// Coloured rim: near the outline a pixel can still be part old background (blue wall on white hair, cheek, collar).
// Compare it with the person's own colour just inside the edge and the background's colour just outside: how far it
// sits between the two is its share of background, and that share is taken out of the mask (the compositing step
// then replaces exactly that much with white). Plain white walls leave no visible rim, so they are left alone.
function removeEdgeTint(rgb, a8, bgEst, faceW) {
  const t = tracker();
  const W = rgb.cols, H = rgb.rows, N = W * H, R = Math.max(2, Math.round(faceW * 0.014));
  const inner = t(new cv.Mat()), solid = t(new cv.Mat());
  cv.threshold(a8, solid, 200, 255, cv.THRESH_BINARY);
  const kr = t(cv.Mat.ones(2 * R + 1, 2 * R + 1, cv.CV_8U)); cv.erode(solid, inner, kr, new cv.Point(-1, -1), 1, cv.BORDER_REPLICATE);
  const num = t(new cv.Mat(H, W, cv.CV_32FC3)), den = t(new cv.Mat(H, W, cv.CV_32F)), share = t(cv.Mat.zeros(H, W, cv.CV_32F));
  const idx = [], own = [];                               // edge pixels and the person's own colour next to them
  { const NM = num.data32F, DN = den.data32F, I = inner.data, D = rgb.data;
    for (let i = 0, p = 0; i < N; i++, p += 3) { const w = I[i] ? 1 : 0; DN[i] = w; NM[p] = D[p] * w; NM[p + 1] = D[p + 1] * w; NM[p + 2] = D[p + 2] * w; } }
  const sg = new cv.Size(0, 0); cv.GaussianBlur(num, num, sg, R * 0.9); cv.GaussianBlur(den, den, sg, R * 0.9);
  { const NM = num.data32F, DN = den.data32F, I = inner.data, D = rgb.data, B = bgEst.data, A = a8.data, S = share.data32F;
    for (let i = 0, p = 0; i < N; i++, p += 3) {
      if (I[i] || !A[i] || DN[i] < 0.02) continue;
      const br = B[p], bg = B[p + 1], bb = B[p + 2], mx = Math.max(br, bg, bb), mn = Math.min(br, bg, bb);
      const matters = Math.min(1, Math.max((mx - mn - 14) / 30, (185 - mx) / 60)); if (matters <= 0) continue;
      const fr = NM[p] / DN[i], fg = NM[p + 1] / DN[i], fb = NM[p + 2] / DN[i];
      const vr = br - fr, vg = bg - fg, vb = bb - fb, len = vr * vr + vg * vg + vb * vb; if (len < 1600) continue;
      const q = ((D[p] - fr) * vr + (D[p + 1] - fg) * vg + (D[p + 2] - fb) * vb) / len;
      const near = 1 - smoothstep(0.15, 0.5, DN[i]);     // full effect at the very edge, none further in
      S[i] = Math.min(1, Math.max(0, (q - 0.12) / 0.88)) * matters * near;
      if (near > 0.02) { const y = (fr * 77 + fg * 150 + fb * 29) / 256; idx.push(i); own.push(fr - y, fg - y, fb - y, near * matters); }
    } }
  cv.GaussianBlur(share, share, sg, 0.8);
  const S = share.data32F, A = a8.data;
  for (let i = 0; i < N; i++) if (S[i] > 0.01) A[i] = Math.min(A[i], Math.round(255 * (1 - S[i])));
  t.free();
  return { idx: Uint32Array.from(idx), own: Float32Array.from(own) };
}

// Flyaway hairs and curls that stand alone against a plain wall. The mask models are too coarse for single strands,
// so they are found directly: thin marks darker than the wall immediately around them, close to dark hair. Each
// strand's mask is how dark it is between wall and hair, and the wall colour right beside it is stored with it, so
// compositing gives the clean strand on white - no grey haze. On a textured background this is skipped.
function recoverStrands(rgb, a8, bgEst, lm, faceW) {
  const t = tracker(), W = rgb.cols, H = rgb.rows, N = W * H;
  try {
    const g = t(new cv.Mat()), g8 = t(new cv.Mat()), wall = t(new cv.Mat()), wallRgb = t(new cv.Mat());
    cv.cvtColor(rgb, g, cv.COLOR_RGB2GRAY); cv.GaussianBlur(g, g8, new cv.Size(0, 0), Math.max(0.5, faceW / 900));
    const k = Math.max(5, Math.round(faceW * 0.028)) | 1;
    const ke = t(cv.Mat.ones(k, k, cv.CV_8U));               // square: separable, much faster
    cv.morphologyEx(g8, wall, cv.MORPH_CLOSE, ke);
    // dark hair, and how plain the wall is
    const oy = FACE_OVAL.map((i) => lm[i][1]), ox = FACE_OVAL.map((i) => lm[i][0]);
    const yMax = Math.min(H, Math.round(lm[CHIN][1] + faceW * 0.45)), faceTop = Math.min(...oy), fl = Math.min(...ox), fr = Math.max(...ox);
    const hair = t(cv.Mat.zeros(H, W, cv.CV_8UC1)), hist = new Uint32Array(256), noise = new Uint32Array(256); let nh = 0, nn = 0;
    {
      const G = g8.data, C = wall.data, A = a8.data, B = bgEst.data, HD = hair.data;
      for (let y = 0; y < yMax; y++) for (let x = 0; x < W; x++) {
        const i = y * W + x;
        if (A[i] > 230) {
          const inFace = y > faceTop && x > fl && x < fr;
          if (!inFace && G[i] < 95 && G[i] < B[i * 3 + 1] * 0.5) { HD[i] = 255; hist[G[i]]++; nh++; }
        } else if (A[i] < 3) { noise[C[i] - G[i]]++; nn++; }
      }
    }
    if (nh < faceW * faceW * 0.01 || nn < 500) return 0;
    const pct = (h, n, f) => { let c = 0; for (let v = 0; v < 256; v++) { c += h[v]; if (c >= n * f) return v; } return 255; };
    const dark = pct(hist, nh, 0.5), grain = pct(noise, nn, 0.8);
    if (DEBUG) console.log("[ppg] strands: hair", dark, "wall grain", grain);
    if (grain > 9) return 0;                                                 // patterned wall / outdoors
    // area around the hair, worked out on a small copy (fast)
    const q = Math.min(1, 100 / faceW), near = t(new cv.Mat()), hs = t(new cv.Mat());
    cv.resize(hair, hs, new cv.Size(Math.max(1, Math.round(W * q)), Math.max(1, Math.round(H * q))), 0, 0, cv.INTER_AREA);
    cv.threshold(hs, hs, 200, 255, cv.THRESH_BINARY);
    const kn = Math.round(faceW * q * 0.13) * 2 + 1, kk = t(cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(kn, kn)));
    cv.morphologyEx(hs, hs, cv.MORPH_OPEN, t(cv.Mat.ones(2, 2, cv.CV_8U))); cv.dilate(hs, hs, kk); cv.resize(hs, near, new cv.Size(W, H), 0, 0, cv.INTER_NEAREST);
    if (settled) for (const z of settled) { const Q = near.data; for (let y = 0, i = 0; y < z.h; y++) for (let x = 0; x < z.w; x++, i++) if (z.d[i]) Q[(y + z.y0) * W + x + z.x0] = 0; }
    // strong + connected weaker marks, long enough to be a hair
    const lo = Math.max(7, grain * 2 + 2), hi = lo * 1.8, cand = t(cv.Mat.zeros(H, W, cv.CV_8UC1));
    { const G = g8.data, C = wall.data, R = near.data, A = a8.data, D = cand.data; for (let i = 0; i < N; i++) if (R[i] && (A[i] > 200 || C[i] - G[i] > lo)) D[i] = 255; }
    const lab = t(new cv.Mat()), st = t(new cv.Mat()), ce = t(new cv.Mat());
    const n = cv.connectedComponentsWithStats(cand, lab, st, ce, 8, cv.CV_32S);
    const rim = t(new cv.Mat()), er = Math.max(2, Math.round(faceW * 0.008)); cv.threshold(a8, rim, 230, 255, cv.THRESH_BINARY);
    cv.morphologyEx(rim, rim, cv.MORPH_OPEN, ke); cv.dilate(rim, rim, t(cv.Mat.ones(2 * er + 1, 2 * er + 1, cv.CV_8U)));   // solid outline: already smooth
    const peak = new Uint8Array(n), L = lab.data32S, S = st.data32S;
    { const G = g8.data, C = wall.data; for (let i = 0; i < N; i++) if (L[i]) { const d = C[i] - G[i]; if (d > peak[L[i]]) peak[L[i]] = d; } }
    const okC = new Uint8Array(n), minLen = faceW * 0.03;
    for (let c = 1; c < n; c++) okC[c] = peak[c] > hi && Math.max(S[c * 5 + 2], S[c * 5 + 3]) > minLen ? 1 : 0;
    cv.morphologyEx(rgb, wallRgb, cv.MORPH_CLOSE, t(cv.Mat.ones(k, k, cv.CV_8U))); cv.GaussianBlur(wallRgb, wallRgb, new cv.Size(0, 0), k * 0.3);
    const soft = t(new cv.Mat()); cv.GaussianBlur(rgb, soft, new cv.Size(0, 0), Math.max(1, faceW * 0.003));
    const K = clothing, isCloth = (i) => { if (!K) return false; const x = i % W - K.x0, y = ((i / W) | 0) - K.y0; return x >= 0 && y >= 0 && x < K.w && y < K.h ? K.d[y * K.w + x] > 0.25 : y >= K.h * 0.85; };
    let count = 0;
    const G = g.data, C = wall.data, A = a8.data, B = bgEst.data, V = wallRgb.data, R = near.data, rgbD = soft.data, E = rim.data;
    for (let i = 0; i < N; i++) {
      if (!R[i] || A[i] > 230 || C[i] < dark + 50) continue;
      // is this just wall seen between strands (same tint as the wall, any shade)?
      const p = i * 3, f = (rgbD[p] + rgbD[p + 1] + rgbD[p + 2]) / (B[p] + B[p + 1] + B[p + 2] + 1);
      const off = Math.abs(rgbD[p] - B[p] * f) + Math.abs(rgbD[p + 1] - B[p + 1] * f) + Math.abs(rgbD[p + 2] - B[p + 2] * f);
      const notWall = f > 0.5 && f < 1.15 ? Math.min(1, Math.max(0, (off - 14) / 14)) : 1;
      if (!L[i] || !okC[L[i]]) {
        if (A[i] && !E[i] && C[i] - G[i] <= lo && !isCloth(i)) A[i] = Math.round(A[i] * notWall);      // clear the haze
        continue;
      }
      if (A[i] > 200) continue;
      const v = Math.round(255 * Math.min(1, Math.max(0, C[i] - G[i] - grain * 0.7) / (C[i] - dark)));
      if (v < 6 || (v <= A[i] && (E[i] || notWall > 0))) continue;
      A[i] = v; B[p] = V[p]; B[p + 1] = V[p + 1]; B[p + 2] = V[p + 2]; count++;
    }
    return count;
  } finally { t.free(); }
}

// Loose bits that are not attached to the person: dust-like specks, and pale patches such as the shadow of an
// earring on the wall. Dark pieces (earrings) and thin lines (single hairs) stay.
function dropLooseBits(rgb, a8, bgEst, faceW) {
  for (const level of [90, 14]) {                            // 90: patches joined to the person only by faint haze
    const t = tracker(), m = t(new cv.Mat()), lab = t(new cv.Mat()), st = t(new cv.Mat()), ce = t(new cv.Mat());
    cv.threshold(a8, m, level, 255, cv.THRESH_BINARY);
    const n = cv.connectedComponentsWithStats(m, lab, st, ce, 8, cv.CV_32S);
    if (n > 2) {
      const sum = new Float64Array(n), wt = new Float64Array(n), S = st.data32S, drop = new Uint8Array(n); let any = false;
      let big = 1; for (let c = 2; c < n; c++) if (S[c * 5 + 4] > S[big * 5 + 4]) big = c;
      { const L = lab.data32S, D = rgb.data, B = bgEst.data, A = a8.data;
        for (let i = 0, p = 0; i < L.length; i++, p += 3) if (L[i] && L[i] !== big) { const w = A[i]; wt[L[i]] += w; sum[L[i]] += w * (D[p] + D[p + 1] + D[p + 2]) / (B[p] + B[p + 1] + B[p + 2] + 1); } }
      for (let c = 1; c < n; c++) if (c !== big) {
        const len = Math.max(S[c * 5 + 2], S[c * 5 + 3]), pale = sum[c] / wt[c], thick = S[c * 5 + 4] / len;
        const speck = level === 14 && ((len < faceW * 0.03 && pale > 0.35) || len < faceW * 0.02), patch = pale > 0.58 && thick > faceW * 0.007;
        if (speck || patch) { drop[c] = 1; any = true; }
        if (DEBUG && len > faceW * 0.05) console.log("[ppg] loose", level, len, "pale", pale.toFixed(2), "thick", thick.toFixed(1), "at", S[c * 5], S[c * 5 + 1], drop[c]);
      }
      if (any) {                                             // include the soft halo around each dropped patch
        const X = t(cv.Mat.zeros(a8.rows, a8.cols, cv.CV_8UC1)); { const L = lab.data32S, Y = X.data; for (let i = 0; i < L.length; i++) if (drop[L[i]]) Y[i] = 255; }
        if (level > 14) cv.dilate(X, X, t(cv.Mat.ones(9, 9, cv.CV_8U)));
        const L = lab.data32S, Y = X.data, A = a8.data; for (let i = 0; i < L.length; i++) if (Y[i] && (!L[i] || drop[L[i]])) A[i] = 0;
      }
    }
    t.free();
  }
}

// Colour of the room light, read from the wall. Only trusted when the wall really is (nearly) white or grey.
function wallLight(rgb, a8) {
  const D = rgb.data, A = a8.data, N = A.length, st = Math.max(1, Math.floor(N / 60000)), px = [];
  for (let i = 0; i < N; i += st) if (A[i] < 3) px.push([D[i * 3], D[i * 3 + 1], D[i * 3 + 2]]);
  if (px.length < 500) return null;
  px.sort((p, q) => (q[0] + q[1] + q[2]) - (p[0] + p[1] + p[2]));
  const lit = px.slice(Math.floor(px.length * 0.1), Math.floor(px.length * 0.6));      // skip glare and shadows
  const m = [0, 1, 2].map((c) => lit.reduce((q, p) => q + p[c], 0) / lit.length), g = (m[0] + m[1] + m[2]) / 3;
  const sd = Math.sqrt(lit.reduce((q, p) => q + ((p[0] + p[1] + p[2]) / 3 - g) ** 2, 0) / lit.length);
  const cast = (Math.max(...m) - Math.min(...m)) / g;
  if (DEBUG) console.log('[ppg] wall', Math.round(g), 'spread', sd.toFixed(1), 'tint', cast.toFixed(2));
  const plain = g > 100 && sd <= 24 && cast < 0.2;                                    // studio-like wall of any light colour
  if (g < 130 || g > 250 || sd > 22 || cast > 0.12) return { gain: null, cast, plain };                       // painted or uneven wall
  return { gain: m.map((v) => 1 + (Math.min(1.12, Math.max(0.88, g / v)) - 1) * 0.5), cast, plain };     // half: the paint may be slightly cream itself
}

// Shadows in the pockets under the ears and beside the neck. They are often as dark as skin and tinted brown by
// light bouncing off it, so no fixed colour rule can tell them apart - and the main model counts them as person.
//  1. A second model that labels hair / skin / clothes / accessories / background looks at a close-up of the face
//     and neck. Spots the main model kept but this one does not recognise as a person are the shadow SAMPLES.
//     No samples -> nothing to do: photos without such shadows are left exactly as they are.
//  2. From those samples the shadow's colours are learned from this very photo (GrabCut), against the colours of
//     the ear, jaw, neck and collar next to it, and the rest of the shadow is cut out along the real edge.
// It can only remove, only below mid-ear, and never hair, clothes, accessories or the inside of the face.
const PARTS = 512;
let settled = null;                                        // areas already decided to be shadow: no hairs to look for there
let clothing = null;                                       // where the parts model sees clothes (close-up area)
function clearNeckShadows(rgb, a8, lm, faceW) {
  const W = rgb.cols, H = rgb.rows; clothing = null; settled = null;
  const ox = FACE_OVAL.map((i) => lm[i][0]), oy = FACE_OVAL.map((i) => lm[i][1]);
  const cx = (Math.min(...ox) + Math.max(...ox)) / 2, cy = (Math.min(...oy) + Math.max(...oy)) / 2;
  const side = Math.round(faceW * 1.6), X = Math.round(cx - side / 2), Y = Math.round(lm[CHIN][1] - faceW * 1.3);
  const x0 = Math.max(0, X), y0 = Math.max(0, Y), w = Math.min(W, X + side) - x0, h = Math.min(H, Y + side) - y0;
  if (w < 40 || h < 40) return 0;
  const t = tracker(); let removed = 0;
  try {
    const crop = t(rgb.roi(new cv.Rect(x0, y0, w, h)).clone());
    const c = document.createElement("canvas"); c.width = c.height = PARTS;
    const g = c.getContext("2d"), k = PARTS / side; g.imageSmoothingQuality = "high";
    g.fillStyle = "#eee"; g.fillRect(0, 0, PARTS, PARTS);
    g.drawImage(matToCanvas(crop), (x0 - X) * k, (y0 - Y) * k, w * k, h * k);
    const res = partsModel.segment(c), mw = res.confidenceMasks[0].width, mh = res.confidenceMasks[0].height;
    const F = res.confidenceMasks.map((q) => q.getAsFloat32Array().slice()); res.close();
    const back = (vals) => {                               // model square -> crop pixels
      const m = t(new cv.Mat(mh, mw, cv.CV_32F)); m.data32F.set(vals);
      const big = t(new cv.Mat()); cv.resize(m, big, new cv.Size(side, side), 0, 0, cv.INTER_LINEAR);
      return t(big.roi(new cv.Rect(x0 - X, y0 - Y, w, h)).clone());
    };
    const mHair = back(F[1]), mCloth = back(F[4]), mOther = back(F[5]), mPerson = back(F[1].map((v, i) => v + F[2][i] + F[3][i] + F[4][i]));
    { const near = t(new cv.Mat()), r = Math.max(3, Math.round(faceW * 0.02)) | 1; cv.dilate(mCloth, near, t(cv.Mat.ones(r, r, cv.CV_8U))); clothing = { x0, y0, w, h, d: near.data32F.slice() }; }
    const lab = t(new cv.Mat()); cv.cvtColor(crop, lab, cv.COLOR_RGB2Lab);
    const before = t(a8.roi(new cv.Rect(x0, y0, w, h)).clone());
    const face = t(cv.Mat.zeros(h, w, cv.CV_8UC1));
    fillPolys(face, [FACE_OVAL.map((i) => [cx + (lm[i][0] - cx) * 0.88 - x0, cy + (lm[i][1] - cy) * 0.97 - y0])], 255);
    // the wall's own warmth: shadows beside skin are clearly warmer than the wall; grey or white clothing is not
    let wb = 0, wn = 0; { const L = lab.data, A = a8.data; for (let y = 0; y < h; y += 3) for (let x = 0; x < w; x += 3) if (A[(y + y0) * W + x + x0] < 3) { wb += L[(y * w + x) * 3 + 2] - 128; wn++; } }
    wb = wn > 50 ? wb / wn : 0;
    const cheek = [50, 280, 205, 425].map((i) => { const x = Math.min(w - 1, Math.max(0, Math.round(lm[i][0] - x0))), y = Math.min(h - 1, Math.max(0, Math.round(lm[i][1] - y0))); return lab.data[(y * w + x) * 3]; }).sort((p, q) => p - q);
    if (cheek[1] < 140) {                                    // darker skin: a pale cream fringe can only be lit-up shadow
      const fr = t(cv.Mat.zeros(h, w, cv.CV_32F)), yE = Math.round((lm[234][1] + lm[454][1]) / 2 - y0), lim = cheek[1] + 40;
      { const L = lab.data, P = fr.data32F, FD = face.data, Hr = mHair.data32F, C = mCloth.data32F, O = mOther.data32F;
        for (let y = Math.max(0, yE); y < h; y++) for (let x = 0; x < w; x++) {
          const i = y * w + x, l = L[i * 3], a = L[i * 3 + 1] - 128, b = L[i * 3 + 2] - 128;
          if (Math.abs(x + x0 - cx) > 0.66 * faceW || FD[i] || Hr[i] > 0.5 || C[i] > 0.25 || O[i] > 0.6 || l < lim || a > 12 || b < wb + 2.5 || b < a * 1.15) continue;
          P[i] = 1;
        } }
      cv.GaussianBlur(fr, fr, new cv.Size(0, 0), Math.max(0.8, faceW * 0.002));
      const P = fr.data32F, A = a8.data;
      for (let i = 0; i < P.length; i++) if (P[i] > 0.05) { const j = (((i / w) | 0) + y0) * W + (i % w) + x0; const v = Math.round(A[j] * (1 - smoothstep(0.15, 0.7, P[i]))); if (A[j] > 127 && v <= 127) removed++; A[j] = v; }
    }
    for (const [xa, xb, ear] of [[0, cx - 0.28 * faceW - x0, lm[234][1]], [cx + 0.28 * faceW - x0, w, lm[454][1]]]) {
      const rx = Math.max(0, Math.round(xa)), ry = Math.max(0, Math.round(ear - 0.12 * faceW - y0)), rw = Math.min(w, Math.round(xb)) - rx, rh = h - ry;
      if (rw < 12 || rh < 12) continue;
      const seed = t(new cv.Mat(rh, rw, cv.CV_8UC1)), core = t(new cv.Mat(rh, rw, cv.CV_8UC1)), keep = t(new cv.Mat(rh, rw, cv.CV_8UC1));
      {
        const A = a8.data, P = mPerson.data32F, O = mOther.data32F, Hr = mHair.data32F, C = mCloth.data32F, L = lab.data, FD = face.data;
        const SD = seed.data, CD = core.data, KD = keep.data;
        for (let y = 0, q = 0; y < rh; y++) for (let x = 0; x < rw; x++, q++) {
          const i = (y + ry) * w + x + rx, a = L[i * 3 + 1] - 128, b = L[i * 3 + 2] - 128, l = L[i * 3];
          const tan = l > 50 && l < 225 && a < 14 && b > -3 && b < 45 && b >= a * 1.15 && b > wb + 3.5;       // possible shadow colour
          const accessory = O[i] > 0.6 || (O[i] > 0.35 && !tan);
          SD[q] = A[(y + ry + y0) * W + x + rx + x0] > 200 && P[i] < 0.6 && !FD[i] && !accessory && tan ? 255 : 0;
          CD[q] = P[i] > 0.93 ? 255 : 0;
          KD[q] = FD[i] || Hr[i] > 0.6 || C[i] > 0.6 || accessory ? 255 : 0;
        }
      }
      const k3 = t(cv.Mat.ones(3, 3, cv.CV_8U)); cv.morphologyEx(seed, seed, cv.MORPH_OPEN, k3);
      const ns = cv.countNonZero(seed) / (faceW * faceW);
      if (ns < 0.0004 || ns > 0.12) continue;                // no shadow here / far too big to be one
      const ck = Math.max(3, Math.round(faceW * 0.05));
      cv.erode(core, core, t(cv.Mat.ones(ck, ck, cv.CV_8U)), new cv.Point(-1, -1), 1, cv.BORDER_REPLICATE);
      const sc = Math.min(1, 300 / faceW), sz = new cv.Size(Math.max(8, Math.round(rw * sc)), Math.max(8, Math.round(rh * sc)));
      const tri = t(new cv.Mat(rh, rw, cv.CV_8UC1));
      {
        const A = a8.data, P = mPerson.data32F, SD = seed.data, CD = core.data, KD = keep.data, TD = tri.data;
        for (let y = 0, q = 0; y < rh; y++) for (let x = 0; x < rw; x++, q++)
          TD[q] = SD[q] || A[(y + ry + y0) * W + x + rx + x0] < 40 ? cv.GC_BGD : CD[q] || KD[q] ? cv.GC_FGD
            : P[(y + ry) * w + x + rx] < 0.7 ? cv.GC_PR_BGD : cv.GC_PR_FGD;
      }
      const small = t(new cv.Mat()), tm = t(new cv.Mat());
      cv.resize(t(crop.roi(new cv.Rect(rx, ry, rw, rh))), small, sz, 0, 0, cv.INTER_AREA);
      cv.resize(tri, tm, sz, 0, 0, cv.INTER_NEAREST);
      { let fg = 0, bg = 0; const T = tm.data; for (let i = 0; i < T.length; i++) (T[i] & 1) ? fg++ : bg++; if (fg < 20 || bg < 20) continue; }
      cv.grabCut(small, tm, new cv.Rect(0, 0, 1, 1), t(new cv.Mat()), t(new cv.Mat()), 3, cv.GC_INIT_WITH_MASK);
      const fgS = t(new cv.Mat(tm.rows, tm.cols, cv.CV_32F));
      { const T = tm.data, G = fgS.data32F; for (let i = 0; i < G.length; i++) G[i] = T[i] & 1; }   // (probable) person = 1
      {                                                      // never clear anything that is not warmer than the wall
        const sl = t(new cv.Mat()); cv.cvtColor(small, sl, cv.COLOR_RGB2Lab); cv.GaussianBlur(sl, sl, new cv.Size(3, 3), 0);
        const cool = t(new cv.Mat(tm.rows, tm.cols, cv.CV_8UC1));
        { const L = sl.data, K = cool.data; for (let i = 0; i < K.length; i++) K[i] = L[i * 3 + 2] - 128 < wb + 2.5 ? 255 : 0; }
        const ks = Math.max(3, Math.round(faceW * sc * 0.016)); cv.morphologyEx(cool, cool, cv.MORPH_OPEN, t(cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(ks, ks))));   // real areas, not the blend along an edge
        const K = cool.data, G = fgS.data32F; for (let i = 0; i < G.length; i++) if (K[i]) G[i] = 1;
      }
      const fg = t(new cv.Mat()); cv.resize(fgS, fg, new cv.Size(rw, rh), 0, 0, cv.INTER_LINEAR);
      cv.GaussianBlur(fg, fg, new cv.Size(0, 0), Math.max(1, faceW * 0.009), 0, cv.BORDER_REPLICATE);   // smooth cut line
      const A = a8.data, G = fg.data32F, FD = face.data;
      for (let y = 0, q = 0; y < rh; y++) {
        const z = Math.min(1, y / (0.08 * faceW));           // ease in around mid-ear
        for (let x = 0; x < rw; x++, q++) {
          if (FD[(y + ry) * w + x + rx]) continue;
          const i = (y + ry + y0) * W + x + rx + x0, f = 1 - (1 - smoothstep(0.35, 0.8, G[q])) * z * (1 - smoothstep(0.62, 0.72, Math.abs(x + rx + x0 - cx) / faceW));   // fades out over the shoulders
          if (f < 1 && A[i]) { if (A[i] > 127 && A[i] * f <= 127) removed++; A[i] = Math.round(A[i] * f); }
        }
      }
    }
    if (removed) snapToSkinEdge(crop, a8, before, { x0, y0, w, h, cx: cx - x0, yEar: Math.min(lm[234][1], lm[454][1]) - y0, faceW, hair: mHair, cloth: mCloth, other: mOther, face });
  } finally { t.free(); }
  return removed;
}

// The cut found above is approximate. Skin and the shadow beside it can be equally dark, but their tint differs:
// in the shadow yellow clearly exceeds red, on skin the two are close. Both values are measured in this photo, then
// the cut is moved to the line where the tint switches: leftover slivers go, skin that was cut too deep comes back.
function snapToSkinEdge(crop, a8, before, o) {
  const t = tracker(), { x0, y0, w, h, cx, yEar, faceW } = o, W = a8.cols, N = w * h;
  try {
    const sm = t(new cv.Mat()), lab = t(new cv.Mat());
    cv.medianBlur(crop, sm, 5); cv.GaussianBlur(sm, sm, new cv.Size(0, 0), Math.max(0.8, faceW * 0.0022)); cv.cvtColor(sm, lab, cv.COLOR_RGB2Lab);
    const ya = Math.max(0, Math.round(yEar)), now = t(a8.roi(new cv.Rect(x0, y0, w, h)).clone());
    for (const sideSign of [-1, 1]) {
      const inZone = (x, y) => { const d = (x - cx) * sideSign; return y >= ya && d > 0.2 * faceW && d < 0.66 * faceW; };
      const gone = t(cv.Mat.zeros(h, w, cv.CV_8UC1));
      { const G = gone.data, B = before.data, A = now.data; for (let y = ya, i = ya * w; y < h; y++) for (let x = 0; x < w; x++, i++) if (inZone(x, y) && B[i] > 200 && A[i] < 40) G[i] = 255; }
      if (cv.countNonZero(gone) < faceW * faceW * 0.0006) continue;
      const r = Math.max(3, Math.round(faceW * 0.045)), ring = t(new cv.Mat()); cv.dilate(gone, ring, t(cv.Mat.ones(2 * r + 1, 2 * r + 1, cv.CV_8U)));
      const L = lab.data, G = gone.data, R = ring.data, B = before.data, A = now.data, H = o.hair.data32F, C = o.cloth.data32F, O = o.other.data32F, F = o.face.data;
      const keep = (i) => F[i] || H[i] > 0.6 || C[i] > 0.3 || O[i] > 0.6;
      const tint = (i) => L[i * 3 + 2] - L[i * 3 + 1];      // yellow minus red
      const ds = [], dk = [], lk = [];
      for (let y = ya, i = ya * w; y < h; y++) for (let x = 0; x < w; x++, i++) {
        if (G[i]) ds.push(tint(i)); else if (R[i] && A[i] > 250 && H[i] < 0.4 && C[i] < 0.2) { dk.push(tint(i)); lk.push(L[i * 3]); }
      }
      if (ds.length < 50 || dk.length < 50) continue;
      const q = (v, f) => v.sort((a, b) => a - b)[Math.floor((v.length - 1) * f)];
      const shadow = q(ds, 0.6), skin = q(dk, 0.4), light = q(lk, 0.9);
      if (DEBUG) console.log("[ppg] jaw", sideSign, "tint shadow", shadow, "skin", skin, "skin light", light);
      if (shadow - skin < 4) continue;                       // tints too close: keep the first cut
      const thr = skin + (shadow - skin) * 0.5;
      const like = t(cv.Mat.zeros(h, w, cv.CV_8UC1)), K = like.data;
      for (let y = ya, i = ya * w; y < h; y++) for (let x = 0; x < w; x++, i++) if (inZone(x, y) && !keep(i) && (tint(i) > thr || L[i * 3] > light + 30)) K[i] = 255;
      cv.morphologyEx(like, like, cv.MORPH_OPEN, t(cv.Mat.ones(3, 3, cv.CV_8U)));
      // spread from the background inwards, only through shadow-like pixels
      const seen = new Uint8Array(N), stack = [], M = like.data;
      for (let y = ya, i = ya * w; y < h; y++) for (let x = 0; x < w; x++, i++) if (M[i] && (B[i] < 60 || G[i])) { seen[i] = 1; stack.push(i); }
      while (stack.length) { const i = stack.pop(), x = i % w; for (const n of [x ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w]) if (n >= 0 && n < N && M[n] && !seen[n]) { seen[n] = 1; stack.push(n); } }
      // person = not reached; bring back only solid areas, not crumbs
      const person = t(new cv.Mat(h, w, cv.CV_8UC1)); { const P = person.data; for (let i = 0; i < N; i++) P[i] = B[i] > 127 && !seen[i] ? 255 : 0; }
      const ko = Math.max(3, Math.round(faceW * 0.014)) | 1, solid = t(new cv.Mat());
      cv.morphologyEx(person, solid, cv.MORPH_OPEN, t(cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(ko, ko))));
      { const l2 = t(new cv.Mat()), st = t(new cv.Mat()), ce = t(new cv.Mat()), n = cv.connectedComponentsWithStats(solid, l2, st, ce, 4, cv.CV_32S); let big = 1; for (let c = 2; c < n; c++) if (st.data32S[c * 5 + 4] > st.data32S[big * 5 + 4]) big = c; const D = l2.data32S, S = solid.data; for (let i = 0; i < N; i++) if (D[i] !== big) S[i] = 0; }
      const m = t(new cv.Mat());
      cv.GaussianBlur(solid, solid, new cv.Size(0, 0), Math.max(1, faceW * 0.011), 0, cv.BORDER_REPLICATE); cv.threshold(solid, solid, 127, 255, cv.THRESH_BINARY);   // a jaw is a smooth line: take out ripples
      { const c = t(new cv.Mat()); cv.dilate(gone, c, t(cv.Mat.ones(5, 5, cv.CV_8U))); (settled ||= []).push({ x0, y0, w, h, d: c.data.slice() }); }
      solid.convertTo(m, cv.CV_32F, 1 / 255); cv.GaussianBlur(m, m, new cv.Size(0, 0), Math.max(1, faceW * 0.0035), 0, cv.BORDER_REPLICATE);
      const V = m.data32F, G2 = gone.data, R2 = ring.data, B2 = before.data, N2 = now.data, L2 = lab.data, H2 = o.hair.data32F, C2 = o.cloth.data32F, O2 = o.other.data32F, F2 = o.face.data, D = a8.data;
      for (let y = ya, i = ya * w; y < h; y++) for (let x = 0; x < w; x++, i++) {
        if (!inZone(x, y) || !R2[i] || F2[i] || H2[i] > 0.6 || C2[i] > 0.3 || O2[i] > 0.6) continue;
        const v = Math.min(B2[i], Math.round(255 * smoothstep(0.3, 0.8, V[i]))), z = Math.min(1, (y - ya) / (0.04 * faceW));
        D[(y + y0) * W + x + x0] = Math.round(N2[i] * (1 - z) + v * z);
      }
    }
  } finally { t.free(); }
}

function bodyEdgeF(aF) {
  // number of 90deg clockwise turns so the shoulders (widest mask part) sit at the bottom
  const h = aF.rows, w = aF.cols, A = aF.data32F, bh = Math.max(1, h >> 3), bw = Math.max(1, w >> 3);
  const cov = (y0, y1, x0, x1) => { let c = 0; for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) c += A[y * w + x] > 0.5; return c / ((y1 - y0) * (x1 - x0)); };
  const c = { 0: cov(h - bh, h, 0, w), 2: cov(0, bh, 0, w), 1: cov(0, h, 0, bw), 3: cov(0, h, w - bw, w) };
  let best = 0; for (const k of [1, 2, 3]) if (c[k] > c[best]) best = k;
  return best;
}

function rotateQuarter(mat, k) {
  if (!k) return mat;
  const out = new cv.Mat();
  cv.rotate(mat, out, k === 1 ? cv.ROTATE_90_CLOCKWISE : k === 2 ? cv.ROTATE_180 : cv.ROTATE_90_COUNTERCLOCKWISE);
  mat.delete(); return out;
}

function detectLandmarks(rgb) {
  const canvas = matToCanvas(rgb);
  const res = landmarker.detect(canvas);
  if (!res.faceLandmarks || !res.faceLandmarks.length) return null;
  const faces = res.faceLandmarks.map((f) => f.map((p) => [p.x * rgb.cols, p.y * rgb.rows]));
  const span = (f) => { const xs = f.map((p) => p[0]), ys = f.map((p) => p[1]); return (Math.max(...xs) - Math.min(...xs)) * (Math.max(...ys) - Math.min(...ys)); };
  faces.sort((a, b) => span(b) - span(a));
  return { lm: faces[0], n: faces.length };
}

// Find the face: the face DETECTOR (any size, with a confidence score) locates it - on the whole photo, then on
// overlapping zoomed tiles if the face is small - and the landmark model is then run on a crop around that face.
function detectBoxes(mat, x0 = 0, y0 = 0) {
  const res = detector.detect(matToCanvas(mat));
  return (res.detections || []).map((d) => ({ x: d.boundingBox.originX + x0, y: d.boundingBox.originY + y0, w: d.boundingBox.width, h: d.boundingBox.height, score: d.categories?.[0]?.score ?? 0 }));
}

function findFace(rgb, aF) {
  const W = rgb.cols, H = rgb.rows, A = aF.data32F;
  const onPerson = (b) => { const cx = Math.round(b.x + b.w / 2), cy = Math.round(b.y + b.h / 2); return cx >= 0 && cy >= 0 && cx < W && cy < H && A[cy * W + cx] > 0.5; };
  let boxes = detectBoxes(rgb);
  if (!boxes.some((b) => b.score >= 0.7 && onPerson(b))) {
    for (const f of [0.5, 0.33]) {                     // zoomed, overlapping tiles
      const side = Math.round(Math.min(W, H) * f * 1.4), step = Math.round(side / 2);
      for (let y = 0; y < H - step / 2; y += step) for (let x = 0; x < W - step / 2; x += step) {
        const x0 = Math.min(x, Math.max(0, W - side)), y0 = Math.min(y, Math.max(0, H - side));
        const w = Math.min(side, W - x0), h = Math.min(side, H - y0);
        const crop = rgb.roi(new cv.Rect(x0, y0, w, h)).clone();
        boxes.push(...detectBoxes(crop, x0, y0)); crop.delete();
      }
      if (boxes.some((b) => b.score >= 0.7 && onPerson(b))) break;
    }
  }
  // keep faces that sit on the person mask; merge duplicates from overlapping tiles; most confident first
  if (DEBUG) console.log("[ppg] face boxes", JSON.stringify(boxes.map((b) => ({ x: b.x | 0, y: b.y | 0, w: b.w | 0, s: +b.score.toFixed(2), on: onPerson(b) }))));
  boxes = boxes.filter((b) => b.score >= 0.5 && onPerson(b)).sort((a, b) => (b.score - a.score) || (b.w * b.h - a.w * a.h));
  const uniq = [];
  for (const b of boxes) if (!uniq.some((u) => Math.abs(u.x + u.w / 2 - b.x - b.w / 2) < u.w * 0.5 && Math.abs(u.y + u.h / 2 - b.y - b.h / 2) < u.h * 0.5)) uniq.push(b);
  if (!uniq.length) return detectLandmarks(rgb);       // last resort: landmark model on the whole photo
  const b = uniq[0];
  // landmarks on a crop where the face fills the frame (accurate for small faces too)
  const side = Math.round(Math.max(b.w, b.h) * 2.6), cx = b.x + b.w / 2, cy = b.y + b.h / 2;
  const x0 = Math.max(0, Math.round(cx - side / 2)), y0 = Math.max(0, Math.round(cy - side / 2));
  const x1 = Math.min(W, x0 + side), y1 = Math.min(H, y0 + side);
  const crop = rgb.roi(new cv.Rect(x0, y0, x1 - x0, y1 - y0)).clone();
  const got = detectLandmarks(crop); crop.delete();
  if (!got) return detectLandmarks(rgb);
  return { lm: got.lm.map((p) => [p[0] + x0, p[1] + y0]), n: uniq.length };
}

// A face found the right way up sits on the person, with the body (shoulders) below it rather than above.
// (The face model reads upside-down faces as upright garbage, so this check catches wrong orientations.)
function plausibleUpright(lm, aF) {
  const W = aF.cols, H = aF.rows, A = aF.data32F;
  // eyes must be roughly level (no usable photo is tilted more than 45 degrees)
  const ea = lm[468], eb = lm[473];
  if (Math.abs(Math.atan2(eb[1] - ea[1], eb[0] - ea[0])) > Math.PI / 4) return false;
  const fx = (lm[1][0] | 0), fy = (lm[1][1] | 0);
  if (fx < 0 || fy < 0 || fx >= W || fy >= H || A[fy * W + fx] < 0.5) return false;
  const top = Math.min(...lm.map((p) => p[1])), bottom = lm[152][1];
  let above = 0, below = 0;
  for (let y = 0; y < H; y += 2) for (let x = 0; x < W; x += 2) {
    if (A[y * W + x] < 0.5) continue;
    if (y < top) above++; else if (y > bottom) below++;
  }
  return below >= above * 0.6;
}

// ------------------------------------------------------------------ stage 1
const WORK_FACE = 560;          // working resolution: ~560 px across the face (sharp enough for any document)

export async function analyze(blob, quarterTurns = null) {
  let T0 = performance.now(); const tl = (n) => { if (DEBUG) { const t1 = performance.now(); console.log(`[ppg] ${n} ${Math.round(t1 - T0)}ms`); T0 = t1; } };
  const canvas = await fileToCanvas(blob);
  const rgb0 = canvasToRgbMat(canvas); tl("load");
  const aF0 = await personMaskF(rgb0); tl("model");
  // orientation: try the photo as it is first, then the orientation the body suggests, then the rest
  const order = quarterTurns !== null ? [((quarterTurns % 4) + 4) % 4] : [...new Set([0, bodyEdgeF(aF0), 1, 2, 3])];
  let rgb = null, aF = null, found = null, k = 0;
  for (const kk of order) {
    const r = kk ? rotateQuarter(rgb0.clone(), kk) : rgb0.clone();
    const a = kk ? rotateQuarter(aF0.clone(), kk) : aF0.clone();
    const f = findFace(r, a);
    if (f && (quarterTurns !== null || plausibleUpright(f.lm, a))) { rgb = r; aF = a; found = f; k = kk; break; }
    r.delete(); a.delete();
  }
  rgb0.delete(); aF0.delete(); tl("face");
  if (!found) throw new PhotoError("No face detected. Use a clear, front-facing photo.");
  // the cut-out model reads sideways people poorly: once the photo is upright, cut out again
  if (k) { aF.delete(); aF = await personMaskF(rgb); tl("model (upright)"); }
  let { lm, n } = found;
  const ovalW = () => { const xs = FACE_OVAL.map((i) => lm[i][0]); return Math.max(...xs) - Math.min(...xs); };
  let faceW = ovalW();
  // work at ~560 px across the face: big phone photos get much faster, small ones are not blown up
  const sc = Math.min(1, WORK_FACE / faceW);
  if (sc < 0.98) {
    const size = new cv.Size(Math.round(rgb.cols * sc), Math.round(rgb.rows * sc));
    const r2 = new cv.Mat(); cv.resize(rgb, r2, size, 0, 0, cv.INTER_AREA); rgb.delete(); rgb = r2;
    const a2 = new cv.Mat(); cv.resize(aF, a2, size, 0, 0, cv.INTER_AREA); aF.delete(); aF = a2;
    lm = lm.map((p) => [p[0] * sc, p[1] * sc]); faceW = ovalW();
  }
  const snap = (name, m) => { if (DEBUG) { const v = new cv.Mat(); if (m.type() === cv.CV_32F) m.convertTo(v, cv.CV_8U, 255); else m.copyTo(v); (self.PPG_STAGES ||= {})[name] = matToCanvas(v).toDataURL("image/png"); v.delete(); } };
  snap("1_model", aF);
  tl("scale"); await headPassF(rgb, aF, lm, faceW); snap("2_headpass", aF); tl("headpass");
  // edges: colour guided filter, then a gentle contrast curve (no hard thresholds anywhere)
  const rad = Math.max(2, Math.round(faceW * 0.012));
  const g = guidedMatte(rgb, aF, rad, 4e-4); aF.delete(); aF = g;
  const AF = aF.data32F; for (let i = 0; i < AF.length; i++) AF[i] = smoothstep(0.1, 0.9, AF[i]);
  keepLargestF(aF); snap("3_refined", aF); tl("guided");
  let alpha = new cv.Mat(); aF.convertTo(alpha, cv.CV_8U, 255); aF.delete();
  let bgEst = estimateBackground(rgb, alpha); tl("bgEst");
  const zr = Math.max(2, Math.round(faceW * 0.01));
  cleanEdgeSoft(rgb, alpha, bgEst, zr); snap("4_cleanedge", alpha); tl("cleanEdge");
  alpha = removeShadows(rgb, alpha, bgEst, lm, faceW); snap("5_shadows", alpha); tl("shadows");
  shadowRimSoft(rgb, alpha, zr); snap("6_rim", alpha); tl("rim");
  const cleared = clearNeckShadows(rgb, alpha, lm, faceW); snap("7_neck", alpha); tl("neck shadows");
  if (DEBUG) console.log("[ppg] neck shadow px cleared", cleared);
  // the cleared shadow is now known background: re-measure it, so edge pixels lose the shadow's tint as well
  if (cleared) { bgEst.delete(); bgEst = estimateBackground(rgb, alpha); }
  const rim = removeEdgeTint(rgb, alpha, bgEst, faceW); snap("8_tint", alpha); tl("edge tint");
  const light = wallLight(rgb, alpha);
  const strands = light && light.plain ? recoverStrands(rgb, alpha, bgEst, lm, faceW) : 0; snap("9_strands", alpha); tl("strands");
  if (light && light.plain) dropLooseBits(rgb, alpha, bgEst, faceW);
  if (DEBUG) console.log("[ppg] strand px", strands);
  const warnings = [];
  if (k && quarterTurns === null) warnings.push(`Photo was sideways/upside-down - auto-rotated ${k * 90}°.`);
  if (n > 1) warnings.push("More than one face found - using the largest one.");
  if (faceW < 180) warnings.push("Face is small in this photo; print quality may be low. Move the camera closer.");
  return { rgb, alpha, alpha0: alpha.clone(), bgEst, light, rim, lm, faceW, warnings, quarterTurns: k, crownCache: new Map() };
}

export function freeAnalysis(a) {
  if (!a) return;
  a.rgb.delete(); a.alpha.delete(); a.alpha0.delete(); a.bgEst.delete(); if (a.skin) a.skin.delete();
  if (a.blemishBase) Object.values(a.blemishBase).forEach((m) => m.delete());
}

// ------------------------------------------------------------------ stage 2: retouch
function faceRoi(a) {
  const xs = a.lm.map((p) => p[0]), ys = a.lm.map((p) => p[1]);
  const pad = a.faceW * 0.15;
  const x0 = Math.max(0, Math.floor(Math.min(...xs) - pad)), y0 = Math.max(0, Math.floor(Math.min(...ys) - pad));
  const x1 = Math.min(a.rgb.cols, Math.ceil(Math.max(...xs) + pad)), y1 = Math.min(a.rgb.rows, Math.ceil(Math.max(...ys) + pad));
  return new cv.Rect(x0, y0, x1 - x0, y1 - y0);
}

function polyMat(points) { return cv.matFromArray(points.length, 1, cv.CV_32SC2, points.flatMap((p) => [Math.round(p[0]), Math.round(p[1])])); }

function fillPolys(mask, polys, val) {
  const mv = new cv.MatVector(); const mats = polys.map(polyMat); mats.forEach((m) => mv.push_back(m));
  cv.fillPoly(mask, mv, new cv.Scalar(val)); mats.forEach((m) => m.delete()); mv.delete();
}

function hull(points) {
  const m = polyMat(points), h = new cv.Mat(); cv.convexHull(m, h, false, true);
  const pts = []; for (let i = 0; i < h.rows; i++) pts.push([h.data32S[i * 2], h.data32S[i * 2 + 1]]);
  m.delete(); h.delete(); return pts;
}

// skin mask for the face ROI (ROI coordinates); texture gate keeps beards and hair out
function skinMask(a, roi, roiRgb) {
  const t = tracker();
  const off = (idx) => idx.map((i) => [a.lm[i][0] - roi.x, a.lm[i][1] - roi.y]);
  const m = cv.Mat.zeros(roi.height, roi.width, cv.CV_8UC1);
  fillPolys(m, [off(FACE_OVAL)], 255);
  const holes = t(cv.Mat.zeros(roi.height, roi.width, cv.CV_8UC1));
  fillPolys(holes, [EYE_A, EYE_B, BROW_A, BROW_B, LIPS, NOSTRILS].map((g) => hull(off(g))), 255);
  const k = oddK(a.faceW * 0.035);
  const se = t(cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(k, k)));
  cv.dilate(holes, holes, se);
  { const MD = m.data, HD = holes.data; for (let i = 0; i < MD.length; i++) if (HD[i]) MD[i] = 0; }
  cv.erode(m, m, se);
  // texture gate (computed at reduced resolution - it is a smooth map anyway)
  const sc = Math.min(1, 300 / a.faceW);
  const sw = Math.max(1, Math.round(roi.width * sc)), shh = Math.max(1, Math.round(roi.height * sc));
  const small = t(new cv.Mat()); cv.resize(roiRgb, small, new cv.Size(sw, shh), 0, 0, cv.INTER_AREA);
  const gray = t(new cv.Mat()); cv.cvtColor(small, gray, cv.COLOR_RGB2GRAY);
  const L = t(new cv.Mat()); gray.convertTo(L, cv.CV_32F);
  const Lb = t(new cv.Mat()); cv.GaussianBlur(L, Lb, new cv.Size(0, 0), Math.max(1, 2.0 * sc));
  const hp2 = t(new cv.Mat(L.rows, L.cols, cv.CV_32F));
  { const HP = hp2.data32F, LD = L.data32F, LBD = Lb.data32F; for (let i = 0; i < HP.length; i++) { const v = LD[i] - LBD[i]; HP[i] = v * v; } }
  const texS = t(new cv.Mat()); cv.GaussianBlur(hp2, texS, new cv.Size(0, 0), Math.max(1.5, (a.faceW / 40) * sc));
  const tex = t(new cv.Mat()); cv.resize(texS, tex, new cv.Size(roi.width, roi.height), 0, 0, cv.INTER_LINEAR);
  const inside = []; { const MD = m.data, TD = tex.data32F; for (let i = 0; i < MD.length; i += 7) if (MD[i]) inside.push(Math.sqrt(TD[i])); }
  if (inside.length) {
    inside.sort((x, y) => x - y);
    const ref = inside[Math.floor(inside.length * 0.3)], hi = ref * 2.4, span = Math.max(ref * 1.2, 1e-3);
    const T = tex.data32F, D = m.data;
    for (let i = 0; i < D.length; i++) {
      if (!D[i]) continue;
      const g = (hi - Math.sqrt(T[i])) / span;
      D[i] = g >= 1 ? D[i] : g <= 0 ? 0 : Math.round(D[i] * g);
    }
  }
  cv.GaussianBlur(m, m, new cv.Size(0, 0), Math.max(1.5, a.faceW * 0.02));
  t.free();
  return m;
}

// local "background" of L (lightness) and A (redness) - median at reduced resolution, cached per photo
function blemishBase(a, img) {
  if (a.blemishBase) return a.blemishBase;
  const t = tracker();
  const lab = t(new cv.Mat()); cv.cvtColor(img, lab, cv.COLOR_RGB2Lab);
  const ch = t(new cv.MatVector()); cv.split(lab, ch);
  const L = ch.get(0), A = ch.get(1); t(ch.get(2));
  const sc = Math.min(1, 300 / a.faceW), size = new cv.Size(Math.max(1, Math.round(img.cols * sc)), Math.max(1, Math.round(img.rows * sc)));
  const k = oddK((a.faceW / 14) * sc, 5, 41);
  const med = (src) => {
    const sm = t(new cv.Mat()), md = t(new cv.Mat()), up = new cv.Mat();
    cv.resize(src, sm, size, 0, 0, cv.INTER_AREA); cv.medianBlur(sm, md, k);
    cv.resize(md, up, new cv.Size(img.cols, img.rows), 0, 0, cv.INTER_LINEAR); return up;
  };
  a.blemishBase = { L, A, Lm: med(L), Am: med(A) };
  t.free();
  return a.blemishBase;
}

function fixBlemishes(a, img, smask, strength) {
  if (strength <= 0) return;
  const faceW = a.faceW;
  const t = tracker();
  const { L, A, Lm, Am } = blemishBase(a, img);
  const thrD = 22 - 12 * strength, thrR = 12 - 6 * strength;
  const cand = t(new cv.Mat(L.rows, L.cols, cv.CV_8UC1));
  for (let i = 0; i < cand.data.length; i++)
    cand.data[i] = smask.data[i] > 160 && ((Lm.data[i] - L.data[i] > thrD) || (A.data[i] - Am.data[i] > thrR)) ? 255 : 0;
  const lab2 = t(new cv.Mat()), stats = t(new cv.Mat()), cent = t(new cv.Mat());
  const n = cv.connectedComponentsWithStats(cand, lab2, stats, cent, 8, cv.CV_32S);
  const maxArea = (faceW * (0.02 + 0.02 * strength)) ** 2;
  const keep = new Uint8Array(n);
  for (let i = 1; i < n; i++) {
    const ar = stats.intAt(i, cv.CC_STAT_AREA), bw = stats.intAt(i, cv.CC_STAT_WIDTH), bh = stats.intAt(i, cv.CC_STAT_HEIGHT);
    keep[i] = ar >= 2 && ar <= maxArea && Math.max(bw, bh) < 3.5 * Math.max(1, Math.min(bw, bh)) ? 1 : 0;
  }
  const spots = t(new cv.Mat(L.rows, L.cols, cv.CV_8UC1)); let any = false;
  const lb = lab2.data32S, SP = spots.data; for (let i = 0; i < lb.length; i++) { const v = keep[lb[i]] ? 255 : 0; SP[i] = v; if (v) any = true; }
  if (any) {
    const se = t(cv.Mat.ones(5, 5, cv.CV_8U)); cv.dilate(spots, spots, se);
    const out = t(new cv.Mat()); cv.inpaint(img, spots, out, 5, cv.INPAINT_TELEA); out.copyTo(img);
  }
  t.free();
}

function airbrush(img, smask, faceW, strength) {
  if (strength <= 0) return;
  const t = tracker();
  // smooth at reduced resolution (fast in the browser); fine texture is added back from the original below
  const sc = Math.min(1, 320 / faceW);
  const sigmaS = Math.max(2, (faceW / 45) * sc);
  const small = t(new cv.Mat()); cv.resize(img, small, new cv.Size(Math.max(1, Math.round(img.cols * sc)), Math.max(1, Math.round(img.rows * sc))), 0, 0, cv.INTER_AREA);
  const sm2 = t(new cv.Mat()); cv.bilateralFilter(small, sm2, oddK(sigmaS * 2, 5, 15), 18 + 22 * strength, sigmaS, cv.BORDER_DEFAULT);
  const smooth = t(new cv.Mat()); cv.resize(sm2, smooth, new cv.Size(img.cols, img.rows), 0, 0, cv.INTER_LINEAR);
  const blur = t(new cv.Mat()); cv.GaussianBlur(img, blur, new cv.Size(0, 0), 0.8);
  const a = Math.min(1, strength * 1.4), D = img.data, S = smooth.data, B = blur.data, M = smask.data;
  for (let i = 0, p = 0; i < M.length; i++, p += 3) {
    const w = (M[i] / 255) * a; if (!w) continue;
    for (let c = 0; c < 3; c++) {
      const skin = S[p + c] + 0.6 * (D[p + c] - B[p + c]);        // keep fine grain so skin isn't plastic
      D[p + c] = Math.max(0, Math.min(255, Math.round(D[p + c] * (1 - w) + skin * w)));
    }
  }
  t.free();
}

function skinExposure(img, roi, smaskRoi, alpha, mode) {
  // gentle lift for darker skin so features read clearly, without washing out the tone.
  // Works on luma and scales R,G,B by the same gain, so hue and skin tone are preserved.
  if (mode === "off") return null;
  const t = tracker();
  const D = img.data, n = img.rows * img.cols, cols = img.cols;
  const Y = t(new cv.Mat(img.rows, cols, cv.CV_8UC1)), Yd = Y.data;
  for (let i = 0, p = 0; i < n; i++, p += 3) Yd[i] = (D[p] * 77 + D[p + 1] * 150 + D[p + 2] * 29) >> 8;
  const vals = [], SMR = smaskRoi.data;
  for (let y = 0; y < roi.height; y += 2) for (let x = 0; x < roi.width; x += 2)
    if (SMR[y * roi.width + x] > 128) vals.push(Yd[(y + roi.y) * cols + x + roi.x]);
  if (!vals.length) { t.free(); return null; }
  vals.sort((p, q) => p - q);
  const med = vals[vals.length >> 1];
  // thresholds in luma terms (dark-skin faces typically measure below ~105)
  if (mode === "auto" && med >= 105) { t.free(); return null; }
  const target = med < 120 ? med + Math.max(0, 120 - med) * 0.45 : med + 6;
  let gamma = Math.log(Math.max(target, 1) / 255) / Math.log(Math.max(med, 1) / 255);
  gamma = Math.min(1, Math.max(0.72, gamma));
  const lut = new Float32Array(256);
  for (let i = 0; i < 256; i++) lut[i] = Math.pow(i / 255, gamma) * 255;
  const Yg = t(new cv.Mat(img.rows, cols, cv.CV_8UC1));
  const YG = Yg.data; for (let i = 0; i < n; i++) YG[i] = Math.min(255, Math.round(lut[Yd[i]]));
  const clahe = new cv.CLAHE(1.6, new cv.Size(8, 8)); const Yc = t(new cv.Mat()); clahe.apply(Yg, Yc); clahe.delete();
  const W = alpha.data, YG2 = Yg.data, YC2 = Yc.data;
  for (let i = 0, p = 0; i < n; i++, p += 3) {
    const w = W[i] / 255; if (!w) continue;
    const y0 = Math.max(1, Yd[i]), ny = YG2[i] * 0.7 + YC2[i] * 0.3;
    const gain = 1 + (Math.min(3, ny / y0) - 1) * w;
    D[p] = Math.min(255, D[p] * gain); D[p + 1] = Math.min(255, D[p + 1] * gain); D[p + 2] = Math.min(255, D[p + 2] * gain);
  }
  t.free();
  return `Skin exposure lifted (face brightness ${Math.round(med)} → ~${Math.round(target)}).`;
}

/** returns {img (RGB mat, white bg), ext (extended img), extAlpha, notes}. Caller frees with freePrepared. */
const DEBUG = (() => { try { return localStorage.getItem("ppg.debug") === "1"; } catch { return false; } })();
let _t0 = 0; const lap = (n) => { if (!DEBUG) return; const t1 = performance.now(); if (n) console.log(`[ppg] ${n} ${Math.round(t1 - _t0)}ms`); _t0 = t1; };

export function prepare(a, s, healMask) {
  const t = tracker();
  const notes = []; lap();
  const img = a.rgb.clone();
  const roi = faceRoi(a);
  const roiImg = t(img.roi(roi));
  if (!a.skin) a.skin = skinMask(a, roi, roiImg);          // depends only on the photo: cache it
  const sm = a.skin; lap("skinMask");
  const work = t(roiImg.clone());
  fixBlemishes(a, work, sm, s.blemish); lap("blemish");
  airbrush(work, sm, a.faceW, s.airbrush); lap("airbrush");
  work.copyTo(roiImg);
  const note = skinExposure(img, roi, sm, a.alpha, s.darkSkin); lap("exposure");
  if (note) notes.push(note);
  if (s.removeBg) {
    // matting equation: pixel = a*person + (1-a)*background  ->  swap the background part for pure white.
    // This also removes the old background's colour from hair and edge pixels (no blue/green fringe).
    const D = img.data, A = a.alpha.data, B = a.bgEst.data;
    const wb = s.studio && a.light && a.light.gain && a.light.cast > 0.015 ? a.light.gain : null;
    if (wb) {                                             // neutral colours: the wall is the white reference
      for (let i = 0, p = 0; i < A.length; i++, p += 3) if (A[i]) for (let c = 0; c < 3; c++) { D[p + c] = Math.min(255, D[p + c] * wb[c]); }
      notes.push("Room-light colour cast removed (measured from the wall).");
    }
    const g0 = wb ? wb[0] : 1, g1 = wb ? wb[1] : 1, g2 = wb ? wb[2] : 1, bw = [g0, g1, g2];
    for (let i = 0, p = 0; i < A.length; i++, p += 3) {
      const al = A[i]; if (al === 255) continue;
      if (al === 0) { D[p] = D[p + 1] = D[p + 2] = 255; continue; }
      // a pixel that is x % person can be at most x % dark: whatever is darker is wall shadow showing through
      const u = 1 - al / 255, floor = 255 - al;
      for (let c = 0; c < 3; c++) D[p + c] = Math.max(floor, Math.min(255, D[p + c] + u * (255 - Math.min(255, B[p + c] * bw[c]))));
    }
    // rim: keep each edge pixel's brightness, but give it the person's own colour instead of the old wall's
    const { idx, own } = a.rim;
    for (let n = 0, o = 0; n < idx.length; n++, o += 4) {
      const i = idx[n], al = A[i] / 255; if (!al) continue;
      const p = i * 3, w = own[o + 3], y = (D[p] * 77 + D[p + 1] * 150 + D[p + 2] * 29) / 256;
      for (let c = 0; c < 3; c++) D[p + c] = Math.max(255 - A[i], Math.min(255, D[p + c] * (1 - w) + (y + own[o + c] * al) * w));
    }
  }
  if (healMask) {
    const out = t(new cv.Mat()); cv.inpaint(img, healMask, out, Math.max(3, Math.round(a.faceW / 60)), cv.INPAINT_TELEA); out.copyTo(img);
  }
  t.free(); lap("composite+heal");
  const { ext, extAlpha } = extendBody(img, a.alpha); lap("extendBody");
  return { img, ext, extAlpha, notes, removeBg: s.removeBg, studio: s.studio };
}
export function freePrepared(p) { if (!p) return; p.img.delete(); p.ext.delete(); p.extAlpha.delete(); }

function extendBody(img, alpha) {
  // Below the end of the photo, continue the clothing by mirroring it (keeps its real texture and colour);
  // only a few millimetres of this are ever visible, because the framing avoids it where the rules allow.
  const h = alpha.rows, w = alpha.cols, H2 = h * 2;
  const ext = new cv.Mat(H2, w, cv.CV_8UC3, new cv.Scalar(255, 255, 255));
  const extA = cv.Mat.zeros(H2, w, cv.CV_8UC1);
  const top = new cv.Rect(0, 0, w, h);
  let r = ext.roi(top); img.copyTo(r); r.delete(); r = extA.roi(top); alpha.copyTo(r); r.delete();
  const A = alpha.data, E = ext.data, EA = extA.data;
  const band = Math.max(4, Math.round(h * 0.12));        // mirror a band of clothing back and forth
  for (let x = 0; x < w; x++) {
    let last = -1;
    for (let y = h - 1; y >= h * 0.8; y--) if (A[y * w + x] > 200) { last = y; break; }
    if (last < 0) continue;
    const e = Math.max(0, last - 2);                     // skip the soft last rows
    for (let y = e + 1; y < H2; y++) {
      const m = (y - e) % (2 * band), q = Math.max(0, e - (m < band ? m : 2 * band - m)), src = q * w + x, dst = y * w + x;
      const ok = A[src] > 200, sp = (ok ? src : e * w + x) * 3, d = dst * 3;
      E[d] = E[sp]; E[d + 1] = E[sp + 1]; E[d + 2] = E[sp + 2]; EA[dst] = 255;
    }
  }
  return { ext, extAlpha: extA };
}

// ------------------------------------------------------------------ stage 3: geometry + crop
export const mm2px = (mm) => (mm / 25.4) * DPI;

function rotMatrix(cx, cy, angleDeg) {   // same as cv2.getRotationMatrix2D(center, angle, 1)
  const a = (angleDeg * Math.PI) / 180, al = Math.cos(a), be = Math.sin(a);
  return [[al, be, (1 - al) * cx - be * cy], [-be, al, be * cx + (1 - al) * cy]];
}
const apply = (M, p) => [M[0][0] * p[0] + M[0][1] * p[1] + M[0][2], M[1][0] * p[0] + M[1][1] * p[1] + M[1][2]];
const mean = (pts) => [pts.reduce((s, p) => s + p[0], 0) / pts.length, pts.reduce((s, p) => s + p[1], 0) / pts.length];

function crownY(a, R, angle, cx, halfBand, foreheadY) {
  const key = angle.toFixed(2) + ":" + Math.round(cx);
  if (a.crownCache.has(key)) return a.crownCache.get(key);
  const t = tracker();
  const Rm = t(cv.matFromArray(2, 3, cv.CV_64F, R.flat()));
  const ar = t(new cv.Mat());
  cv.warpAffine(a.alpha, ar, Rm, new cv.Size(a.alpha.cols, a.alpha.rows), cv.INTER_NEAREST, cv.BORDER_CONSTANT, new cv.Scalar(0));
  const w = ar.cols, x0 = Math.max(0, Math.floor(cx - halfBand)), x1 = Math.min(w, Math.floor(cx + halfBand));
  let row = -1;
  const AR = ar.data;
  outer: for (let y = 0; y < ar.rows; y++) for (let x = x0; x < x1; x++) if (AR[y * w + x] > 127) { row = y; break outer; }
  t.free();
  const v = row >= 0 && row < foreheadY ? row : null;
  a.crownCache.set(key, v);
  return v;
}

export function computeTransform(a, spec, adj) {
  const W = Math.round(mm2px(spec.width_mm)), H = Math.round(mm2px(spec.height_mm));
  const el = mean(IRIS_A.map((i) => a.lm[i])), er = mean(IRIS_B.map((i) => a.lm[i]));
  const roll = adj.auto_straighten ? (Math.atan2(er[1] - el[1], er[0] - el[0]) * 180) / Math.PI : 0;
  const angle = roll - adj.rotate;
  const R = rotMatrix((el[0] + er[0]) / 2, (el[1] + er[1]) / 2, angle);
  const lmR = a.lm.map((p) => apply(R, p));
  const chinY = lmR[CHIN][1];
  const ovalX = FACE_OVAL.map((i) => lmR[i][0]); const xl = Math.min(...ovalX), xr = Math.max(...ovalX), cx = (xl + xr) / 2;
  const foreheadY = lmR[FOREHEAD][1];
  const est = foreheadY - 0.28 * (chinY - foreheadY);
  let crown = crownY(a, R, angle, cx, (xr - xl) * 0.3, foreheadY);
  if (crown === null) crown = est;
  const crownCut = crown <= 1;
  if (crownCut) crown = Math.min(crown, est);
  const headSrc = chinY - crown;
  if (DEBUG) console.log("[ppg] transform", JSON.stringify({ faceW: Math.round(a.faceW), nose: lmR[NOSE_TIP].map(Math.round), chinY: Math.round(chinY), crown: Math.round(crown), foreheadY: Math.round(foreheadY), size: [a.rgb.cols, a.rgb.rows] }));
  const eyeSrcY = (mean(IRIS_A.map((i) => lmR[i]))[1] + mean(IRIS_B.map((i) => lmR[i]))[1]) / 2;
  // Framing: the middle of the allowed range - unless the photo ends too high on the chest. Then use the room the
  // rules leave (a slightly larger head, eyes slightly lower) so real clothing fills the frame, not invented cloth.
  const place = (u) => {                                // u: 0 = ideal framing .. 1 = limit of the allowed range
    const hMid = (spec.head_min_mm + spec.head_max_mm) / 2, hTop = Math.max(hMid, spec.head_max_mm - 0.6);
    const s = (mm2px(hMid + (hTop - hMid) * u) / headSrc) * adj.zoom;
    let ty;
    if (spec.eye_min_mm != null) {
      const eMid = (spec.eye_min_mm + spec.eye_max_mm) / 2, eLow = Math.min(eMid, spec.eye_min_mm + 0.5);
      ty = H - mm2px(eMid + (eLow - eMid) * u) - s * eyeSrcY;
    } else ty = (H - s * headSrc) * (0.42 + 0.13 * u) - s * crown;   // a little more room under the chin than above
    return { s, ty };
  };
  // where the bottom edge of the photo lands (highest point of it inside the frame)
  const bl = apply(R, [0, a.rgb.rows]), br = apply(R, [a.rgb.cols, a.rgb.rows]);
  const bottomAt = ({ s, ty }) => {
    const at = (X) => { const x = (X - W / 2) / s + cx, f = Math.min(1, Math.max(0, (x - bl[0]) / (br[0] - bl[0] || 1))); return s * (bl[1] + (br[1] - bl[1]) * f) + ty; };
    return Math.min(at(0), at(W));
  };
  let fit = 0;
  while (fit < 1 && bottomAt(place(fit)) < H) fit = Math.min(1, fit + 0.05);
  let { s, ty } = place(fit);
  const missing = Math.max(0, H - bottomAt({ s, ty }));  // still short at the limit: rows without real clothing
  let tx = W / 2 - s * cx;
  tx += (adj.shift_x / 100) * W; ty += (adj.shift_y / 100) * H;
  const M = [[s * R[0][0], s * R[0][1], s * R[0][2] + tx], [s * R[1][0], s * R[1][1], s * R[1][2] + ty]];
  const px2mm = 25.4 / DPI;
  const crownO = s * crown + ty, chinO = s * chinY + ty, eyeO = s * eyeSrcY + ty;
  const headMm = (chinO - crownO) * px2mm, eyeMm = (H - eyeO) * px2mm;
  const r1 = (v) => Math.round(v * 10) / 10;
  return {
    M, W, H,
    meas: {
      head_mm: r1(headMm), eye_mm: r1(eyeMm),
      head_ok: spec.head_min_mm - 0.3 <= headMm && headMm <= spec.head_max_mm + 0.3,
      eye_ok: spec.eye_min_mm == null ? null : spec.eye_min_mm - 0.3 <= eyeMm && eyeMm <= spec.eye_max_mm + 0.3,
      crown_px: crownO, chin_px: chinO, eye_px: eyeO,
      auto_rotation: r1(roll), head_turn: (lmR[NOSE_TIP][0] - cx) / Math.max(1, xr - xl), crown_cut: crownCut, missing_mm: r1(missing * px2mm),
    },
  };
}

function tone(img, mask, adj) {
  const { brightness: b, contrast: c, saturation: sa, warmth: wa } = adj;
  if (!b && !c && !sa && !wa) return;
  const D = img.data, M = mask ? mask.data : null, k = 1 + c / 100, ks = 1 + sa / 100;
  for (let i = 0, p = 0; i < img.rows * img.cols; i++, p += 3) {
    const w = M ? M[i] / 255 : 1; if (!w) continue;
    let r = D[p], g = D[p + 1], bl = D[p + 2];
    r += b * 1.2; g += b * 1.2; bl += b * 1.2;
    r = (r - 128) * k + 128; g = (g - 128) * k + 128; bl = (bl - 128) * k + 128;
    if (sa) { const gr = (r + g + bl) / 3; r = gr + (r - gr) * ks; g = gr + (g - gr) * ks; bl = gr + (bl - gr) * ks; }
    r += wa * 0.35; bl -= wa * 0.35;
    const cl = (v) => Math.max(0, Math.min(255, v));
    D[p] = D[p] * (1 - w) + cl(r) * w; D[p + 1] = D[p + 1] * (1 - w) + cl(g) * w; D[p + 2] = D[p + 2] * (1 - w) + cl(bl) * w;
  }
}

/** returns {img: RGB mat (caller deletes), M, W, H, meas} */
// Light finishing sharpen at print size: brightness only (no colour noise), person only (no halo on the outline).
function finishSharpen(img, mask) {
  const t = tracker(), g = t(new cv.Mat()), b = t(new cv.Mat());
  cv.cvtColor(img, g, cv.COLOR_RGB2GRAY); cv.GaussianBlur(g, b, new cv.Size(0, 0), 1.1);
  let inner = null;
  if (mask) { inner = t(new cv.Mat()); cv.erode(mask, inner, t(cv.Mat.ones(5, 5, cv.CV_8U)), new cv.Point(-1, -1), 1, cv.BORDER_REPLICATE); cv.GaussianBlur(inner, inner, new cv.Size(0, 0), 1.2, 0, cv.BORDER_REPLICATE); }
  const D = img.data, G = g.data, B = b.data, M = inner ? inner.data : null;
  for (let i = 0, p = 0; i < G.length; i++, p += 3) {
    let d = G[i] - B[i]; d = Math.abs(d) < 1.5 ? 0 : d - Math.sign(d) * 1.5;           // leave smooth skin alone
    d = Math.max(-14, Math.min(14, d * 0.55)) * (M ? M[i] / 255 : 1); if (!d) continue;
    for (let c = 0; c < 3; c++) D[p + c] = Math.max(0, Math.min(255, D[p + c] + d));
  }
  t.free();
}

/** renders the final photo */
export function render(a, prep, spec, adj) {
  const t = tracker();
  const { M, W, H, meas } = computeTransform(a, spec, adj);
  // When the photo is being shrunk, render at 2-3x the final size and shrink with area averaging:
  // smooth, clean edges instead of the jagged steps a direct resample leaves.
  const scale = Math.hypot(M[0][0], M[1][0]);
  const ss = scale < 0.85 ? Math.min(3, Math.ceil(1 / scale)) : 1;
  const Ms = M.map((row) => row.map((v) => v * ss));
  const Mm = t(cv.matFromArray(2, 3, cv.CV_64F, Ms.flat()));
  const big = new cv.Size(W * ss, H * ss), fin = new cv.Size(W, H);
  const interp = ss > 1 ? cv.INTER_LINEAR : cv.INTER_CUBIC;
  let out = new cv.Mat();
  let am = null;
  if (prep.removeBg) {
    cv.warpAffine(prep.ext, out, Mm, big, interp, cv.BORDER_CONSTANT, new cv.Scalar(255, 255, 255, 255));
    am = t(new cv.Mat()); cv.warpAffine(prep.extAlpha, am, Mm, big, cv.INTER_LINEAR, cv.BORDER_CONSTANT, new cv.Scalar(0));
  } else {
    cv.warpAffine(prep.img, out, Mm, big, interp, cv.BORDER_REPLICATE, new cv.Scalar());
  }
  if (ss > 1) {
    const o2 = new cv.Mat(); cv.resize(out, o2, fin, 0, 0, cv.INTER_AREA); out.delete(); out = o2;
    if (am) { const a2 = t(new cv.Mat()); cv.resize(am, a2, fin, 0, 0, cv.INTER_AREA); am = a2; }
  }
  if (prep.studio) finishSharpen(out, am);
  tone(out, am, adj);
  t.free();
  return { img: out, M, W, H, meas };
}

function invert(M) {
  const [[a, b, c], [d, e, f]] = M, det = a * e - b * d;
  return [[e / det, -b / det, (b * f - c * e) / det], [-d / det, a / det, (c * d - a * f) / det]];
}

/** brush strokes / boxes drawn on the output photo (0..1 coords) -> mask in source image space */
export function strokesToMask(a, M, W, H, strokes) {
  const Mi = invert(M), scale = Math.sqrt(Math.abs(Mi[0][0] * Mi[1][1] - Mi[0][1] * Mi[1][0]));
  const mask = cv.Mat.zeros(a.alpha.rows, a.alpha.cols, cv.CV_8UC1);
  const white = new cv.Scalar(255);
  for (const st of strokes) {
    if (st.type === "box") {
      const c = [[st.x0 * W, st.y0 * H], [st.x1 * W, st.y0 * H], [st.x1 * W, st.y1 * H], [st.x0 * W, st.y1 * H]].map((p) => apply(Mi, p));
      const ctr = mean(c);
      const ax = Math.hypot(c[1][0] - c[0][0], c[1][1] - c[0][1]) / 2, ay = Math.hypot(c[3][0] - c[0][0], c[3][1] - c[0][1]) / 2;
      const ang = (Math.atan2(c[1][1] - c[0][1], c[1][0] - c[0][0]) * 180) / Math.PI;
      cv.ellipse(mask, new cv.Point(Math.round(ctr[0]), Math.round(ctr[1])), new cv.Size(Math.max(1, Math.round(ax * 1.1)), Math.max(1, Math.round(ay * 1.1))), ang, 0, 360, white, -1);
    } else {
      const pts = st.points.map((p) => apply(Mi, [p[0] * W, p[1] * H]));
      const r = Math.max(1, Math.round((st.radius || 0.02) * W * scale));
      for (let i = 0; i < pts.length; i++) {
        const p = new cv.Point(Math.round(pts[i][0]), Math.round(pts[i][1]));
        cv.circle(mask, p, r, white, -1);
        if (i) cv.line(mask, new cv.Point(Math.round(pts[i - 1][0]), Math.round(pts[i - 1][1])), p, white, 2 * r, cv.LINE_AA);
      }
    }
  }
  return mask;
}

// ------------------------------------------------------------------ output helpers
export function setJpegDpi(buf, dpi = DPI) {
  // canvas JPEGs carry a JFIF header with 1:1 aspect only; write 300 dpi so printers use actual size
  const b = new Uint8Array(buf);
  if (b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff && b[3] === 0xe0 && b[6] === 0x4a && b[7] === 0x46 && b[8] === 0x49 && b[9] === 0x46) {
    b[13] = 1; b[14] = dpi >> 8; b[15] = dpi & 255; b[16] = dpi >> 8; b[17] = dpi & 255;
  }
  return b;
}

export async function canvasToJpeg(canvas, quality = 0.95) {
  const blob = await new Promise((r) => canvas.toBlob(r, "image/jpeg", quality));
  return new Blob([setJpegDpi(await blob.arrayBuffer())], { type: "image/jpeg" });
}

export function getCv() { return cv; }
