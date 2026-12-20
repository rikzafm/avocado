'use strict';

const crypto = require('crypto');
const fs = require('fs');
const ort = require('onnxruntime-node');
const sharp = require('sharp');

const EXPECTED_LABELS = ['Matang', 'Mentah', 'TerlaluMatang'];
const SUPPORTED_FORMATS = new Set(['jpeg', 'png', 'webp']);
const MAX_PIXELS = 25_000_000;
const INPUT_SIZE = 224;
const TTA_SCALES = [1.0, 0.95, 0.9];

let session = null;
let inputName = null;
let outputName = null;
let labels = null;
let version = null;
let queue = Promise.resolve();

class ImageValidationError extends Error {
  constructor(message) {
    super(message);
    this.name = 'ImageValidationError';
    this.statusCode = 422;
  }
}

function enqueue(fn) {
  const run = queue.then(fn, fn);
  queue = run.catch(() => {});
  return run;
}

/**
 * Load the ONNX model and labels file, and compute the version tag.
 */
async function init({ modelPath, labelsPath }) {
  if (session) {
    return;
  }
  const rawLabels = fs
    .readFileSync(labelsPath, 'utf8')
    .replace(/^\uFEFF/, '')
    .trim()
    .split(/\r?\n/);

  if (
    rawLabels.length !== EXPECTED_LABELS.length ||
    rawLabels.some((label, idx) => label !== EXPECTED_LABELS[idx])
  ) {
    throw new Error(`Unexpected labels.txt contents: ${JSON.stringify(rawLabels)}`);
  }

  const modelBytes = fs.readFileSync(modelPath);
  const hash = crypto.createHash('sha256').update(modelBytes).digest('hex').slice(0, 12);

  session = await ort.InferenceSession.create(modelPath, {
    executionProviders: ['cpu'],
  });
  inputName = session.inputNames[0];
  outputName = session.outputNames[0];
  labels = rawLabels;
  version = `ONNX-TTA100-95-90-${hash}`;
}

function getVersion() {
  if (!version) {
    throw new Error('Inference engine has not been initialized.');
  }
  return version;
}

function getLabels() {
  if (!labels) {
    throw new Error('Inference engine has not been initialized.');
  }
  return labels.slice();
}

async function decodeAndNormalize(buffer) {
  let meta;
  try {
    meta = await sharp(buffer, { limitInputPixels: false }).metadata();
  } catch {
    throw new ImageValidationError('Foto tidak dapat dibaca. Gunakan JPG, PNG, atau WebP.');
  }

  if (!meta || !SUPPORTED_FORMATS.has(meta.format) || !meta.width || !meta.height) {
    throw new ImageValidationError('Foto tidak dapat dibaca. Gunakan JPG, PNG, atau WebP.');
  }

  if ((meta.pages && meta.pages > 1) || meta.width * meta.height > MAX_PIXELS) {
    throw new ImageValidationError('Pilih foto diam hingga 25 megapiksel.');
  }

  try {
    const { data, info } = await sharp(buffer, { limitInputPixels: false })
      .rotate()
      .flatten({ background: { r: 255, g: 255, b: 255 } })
      .removeAlpha()
      .toColorspace('srgb')
      .raw()
      .toBuffer({ resolveWithObject: true });

    if (info.channels !== 3) {
      throw new Error(`Expected 3 RGB channels, got ${info.channels}`);
    }
    return { rgbData: data, width: info.width, height: info.height };
  } catch (err) {
    if (err instanceof ImageValidationError) {
      throw err;
    }
    throw new ImageValidationError('Foto tidak dapat dibaca. Gunakan JPG, PNG, atau WebP.');
  }
}

async function runSingleView(rgbData, width, height, scale) {
  let pipeline = sharp(rgbData, {
    raw: { width, height, channels: 3 },
  });

  if (scale !== 1.0) {
    const left = Math.round((width * (1 - scale)) / 2);
    const top = Math.round((height * (1 - scale)) / 2);
    const cropWidth = width - 2 * left;
    const cropHeight = height - 2 * top;
    if (cropWidth > 0 && cropHeight > 0) {
      pipeline = pipeline.extract({
        left,
        top,
        width: cropWidth,
        height: cropHeight,
      });
    }
  }

  const resized = await pipeline
    .resize(INPUT_SIZE, INPUT_SIZE, {
      fit: 'fill',
      kernel: sharp.kernel.linear,
    })
    .raw()
    .toBuffer();

  // Model rescales raw RGB [0..255] internally.
  const floatData = new Float32Array(resized.length);
  for (let i = 0; i < resized.length; i += 1) {
    floatData[i] = resized[i];
  }

  const tensor = new ort.Tensor('float32', floatData, [1, INPUT_SIZE, INPUT_SIZE, 3]);
  const outputs = await session.run({ [inputName]: tensor });
  return Array.from(outputs[outputName].data);
}

/**
 * Analyze an uploaded photo buffer with 3-view center-crop TTA and produce a JPEG preview.
 */
function analyze(buffer) {
  if (!session) {
    return Promise.reject(new Error('Inference engine has not been initialized.'));
  }

  return enqueue(async () => {
    const { rgbData, width, height } = await decodeAndNormalize(buffer);

    const viewScores = [];
    for (const scale of TTA_SCALES) {
      viewScores.push(await runSingleView(rgbData, width, height, scale));
    }

    const numClasses = labels.length;
    const avg = new Array(numClasses).fill(0);
    for (const view of viewScores) {
      for (let c = 0; c < numClasses; c += 1) {
        avg[c] += view[c] / viewScores.length;
      }
    }

    const sum = avg.reduce((acc, v) => acc + v, 0);
    if (!avg.every(Number.isFinite) || Math.abs(sum - 1) > 0.001) {
      throw new Error('Invalid model output');
    }

    const previewBuffer = await sharp(rgbData, {
      raw: { width, height, channels: 3 },
    })
      .resize(640, 640, {
        fit: 'inside',
        withoutEnlargement: true,
      })
      .jpeg({ quality: 85 })
      .toBuffer();

    return {
      scores: avg,
      previewBuffer,
    };
  });
}

module.exports = {
  init,
  analyze,
  getVersion,
  getLabels,
  ImageValidationError,
};
