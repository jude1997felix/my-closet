// Worker: finds the garment in a photo and returns how solid each pixel is (0-255). Runs on the device; the photo is not uploaded.
import {pipeline, RawImage} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.4.0/dist/transformers.min.js';
onmessage = async ({data: {pixels, width, height}}) => {
  try {
    const cut = await pipeline('background-removal', 'onnx-community/ormbg-ONNX', {
      revision: '034e2d884afbab897e10e78fc5bb566b29533fd6', dtype: 'q8', device: 'wasm',
      progress_callback: p => { if (p.status === 'progress' && p.file.endsWith('.onnx')) postMessage({progress: Math.round(p.progress)}); },
    });
    postMessage({working: true});
    const out = [await cut(new RawImage(pixels, width, height, 4).rgb())].flat()[0];
    const alpha = new Uint8ClampedArray(width * height);
    for (let i = 0; i < alpha.length; i++) alpha[i] = out.data[i * 4 + 3];
    postMessage({alpha});
  } catch (e) { postMessage({error: e.message}); }
};
