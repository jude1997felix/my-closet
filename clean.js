// Worker: finds the garment in a photo and returns how solid each pixel is (0-255). Runs on the device; the photo is not uploaded.
import {pipeline, RawImage} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.4.0/dist/transformers.min.js';

const GARMENT = ['Upper-clothes', 'Skirt', 'Pants', 'Dress', 'Belt', 'Scarf'], SKIN = ['Left-arm', 'Right-arm', 'Face', 'Hair', 'Left-leg', 'Right-leg'];

async function model(step, task, name, revision) {
  return pipeline(task, name, {revision, dtype: 'q8', device: 'wasm',
    progress_callback: p => { if (p.status === 'progress' && p.file.endsWith('.onnx')) postMessage({step, progress: Math.round(p.progress)}); }});
}

// Step 2: remove hands, people and real hangers, which step 1 sees as part of the item.
async function keepGarment(image, alpha) {
  const k = Math.min(1, 512 / Math.max(image.width, image.height)), w = Math.round(image.width * k), h = Math.round(image.height * k), n = w * h;
  const parts = await model(2, 'image-segmentation', 'Xenova/segformer_b2_clothes', 'cb6ac44e641faa309f29561c1afe08d87ef52631');
  const found = await parts(await image.clone().resize(w, h));
  await parts.dispose();
  const garment = new Uint8Array(n), skin = new Uint8Array(n);
  for (const {label, mask} of found) {
    const to = GARMENT.includes(label) ? garment : SKIN.includes(label) ? skin : null;
    if (to) for (let i = 0; i < n; i++) if (mask.data[i]) to[i] = 1;
  }
  const at = i => alpha[Math.min(image.height - 1, (i / w | 0) / k | 0) * image.width + Math.min(image.width - 1, (i % w) / k | 0)] > 128;
  let item = 0, cloth = 0, hands = 0;
  for (let i = 0; i < n; i++) if (at(i)) { item++; cloth += garment[i]; hands += skin[i]; }
  let keep = new Float32Array(n);
  if (cloth > item * .4) {
    // Everything reachable from the photo's edge without crossing cloth is outside. Prints and logos are enclosed, so they stay.
    const outside = new Uint8Array(n), queue = [];
    const visit = i => { if (!outside[i] && !garment[i]) { outside[i] = 1; queue.push(i); } };
    for (let x = 0; x < w; x++) { visit(x); visit(n - 1 - x); }
    for (let y = 0; y < h; y++) { visit(y * w); visit(y * w + w - 1); }
    while (queue.length) { const i = queue.pop(), x = i % w; if (x) visit(i - 1); if (x < w - 1) visit(i + 1); if (i >= w) visit(i - w); if (i < n - w) visit(i + w); }
    // Grow by 1px so step 1's finer edge decides the outline, but never back over a hand.
    for (let i = 0; i < n; i++) if (!outside[i]) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const x = i % w + dx, y = (i / w | 0) + dy, j = y * w + x;
      if (x >= 0 && y >= 0 && x < w && y < h && !(outside[j] && skin[j])) keep[j] = 1;
    }
  } else if (hands < item * .4) for (let i = 0; i < n; i++) keep[i] = 1 - skin[i]; // shoes, bags, hats: only remove hands
  else return;
  for (let y = 0; y < image.height; y++) for (let x = 0; x < image.width; x++) {
    const fx = Math.min(w - 1.001, x * k), fy = Math.min(h - 1.001, y * k), a = fx | 0, b = fy | 0, u = fx - a, v = fy - b, i = b * w + a;
    alpha[y * image.width + x] *= (keep[i] * (1 - u) + keep[i + 1] * u) * (1 - v) + (keep[i + w] * (1 - u) + keep[i + w + 1] * u) * v;
  }
}

onmessage = async ({data: {pixels, width, height}}) => {
  try {
    const image = new RawImage(pixels, width, height, 4).rgb();
    const cut = await model(1, 'background-removal', 'onnx-community/ormbg-ONNX', '034e2d884afbab897e10e78fc5bb566b29533fd6');
    postMessage({working: 'Scanning your garment…'});
    const out = [await cut(image.clone())].flat()[0];
    await cut.dispose(); // one model in memory at a time
    const alpha = new Uint8ClampedArray(width * height);
    for (let i = 0; i < alpha.length; i++) alpha[i] = out.data[i * 4 + 3];
    postMessage({working: 'Removing hands and hangers…'});
    try { await keepGarment(image, alpha); } catch (e) { console.error(e); } // step 1's result is still usable
    postMessage({alpha});
  } catch (e) { postMessage({error: e.message}); }
};
