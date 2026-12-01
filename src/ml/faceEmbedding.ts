// src/ml/faceEmbedding.ts
import {
  loadTensorflowModel,
  type TensorflowModel,
} from "react-native-fast-tflite";
import { Asset } from "expo-asset";
// SDK 54+: legacy API. On older SDKs change to: import * as FileSystem from "expo-file-system";
import * as FileSystem from "expo-file-system/legacy";

const INPUT_SIZE = 112;
const EMBEDDING_SIZE = 192;
const EXPECTED_INPUT_VALUES = INPUT_SIZE * INPUT_SIZE * 3; // 37632

type PreprocessMode = "neg1_1" | "0_1" | "raw_uint8";
const PREPROCESS_MODE: PreprocessMode = "neg1_1";

// eslint-disable-next-line @typescript-eslint/no-var-requires
const MODEL_ASSET = require("../../assets/models/mobilefacenet.tflite");

let modelPromise: Promise<TensorflowModel> | null = null;

// ============================================================
// MODEL FILE RESOLUTION
// fast-tflite on Android does `new URL(...)` on the string it gets, so
// in release builds (where require() resolves to a bare resource name
// like "assets_models_mobilefacenet") it crashes. We copy the model to
// a real file:// path and load from there.
// ============================================================
async function resolveModelUri(): Promise<string> {
  const asset = Asset.fromModule(MODEL_ASSET);
  await asset.downloadAsync();

  const isUrl = (u?: string | null): u is string =>
    !!u && /^(file|http|https):\/\//.test(u);

  // 1) Already a proper file:// URL (typical after downloadAsync)
  if (asset.localUri && asset.localUri.startsWith("file://")) {
    return asset.localUri;
  }

  // 2) Dev server http(s) URL: works as-is
  if (isUrl(asset.uri) && asset.uri.startsWith("http")) {
    return asset.uri;
  }

  // 3) Copy to cache so we have a guaranteed file:// path
  const dest = `${FileSystem.cacheDirectory}mobilefacenet.tflite`;
  const info = await FileSystem.getInfoAsync(dest);
  if (info.exists && (info as any).size > 0) return dest;

  const source = asset.localUri ?? asset.uri;
  if (!source) throw new Error("Model asset has no uri");

  if (source.startsWith("http")) {
    const res = await FileSystem.downloadAsync(source, dest);
    return res.uri;
  }
  await FileSystem.copyAsync({ from: source, to: dest });
  return dest;
}

async function loadFromBestSource(): Promise<TensorflowModel> {
  const errors: string[] = [];

  // Attempt 1: resolved file:// / http URL
  try {
    const uri = await resolveModelUri();
    console.log("[FE] loading model from", uri);
    return await loadTensorflowModel({ url: uri }, []);
  } catch (e) {
    errors.push(`resolved-uri: ${(e as Error)?.message}`);
    console.warn("[FE] attempt 1 failed:", (e as Error)?.message);
  }

  // Attempt 2: native Android assets folder
  // (needs android/app/src/main/assets/mobilefacenet.tflite)
  try {
    console.log("[FE] loading model from android_asset");
    return await loadTensorflowModel(
      { url: "file:///android_asset/mobilefacenet.tflite" },
      [],
    );
  } catch (e) {
    errors.push(`android_asset: ${(e as Error)?.message}`);
    console.warn("[FE] attempt 2 failed:", (e as Error)?.message);
  }

  // Attempt 3: raw require (works in dev builds)
  try {
    return await loadTensorflowModel(MODEL_ASSET, []);
  } catch (e) {
    errors.push(`require: ${(e as Error)?.message}`);
  }

  throw new Error(errors.join(" | "));
}

// ============================================================
// MODEL LOADING
// ============================================================
export async function getModel(): Promise<TensorflowModel> {
  if (modelPromise) return modelPromise;

  modelPromise = (async () => {
    try {
      const model = await loadFromBestSource();

      const input = model.inputs?.[0], output = model.outputs?.[0];
      if (model.inputs.length !== 1 || model.outputs.length !== 1 || input?.dataType !== 'float32' || output?.dataType !== 'float32' || input.shape.join(',') !== '1,112,112,3' || output.shape.reduce((a,b)=>a*b,1) !== EMBEDDING_SIZE) {
        throw new Error('Face model format is incompatible with the enrolled templates. Install the correct 112×112 / 192-float model.');
      }

      try {
        const inputs = (model as any).inputs;
        const outputs = (model as any).outputs;
        // Logged unconditionally so you can verify in release builds
        console.log("[FE] model loaded", JSON.stringify({ inputs, outputs }));

        if (inputs?.[0] && Array.isArray(inputs[0].shape)) {
          const [batch, h, w, c] = inputs[0].shape;
          if (h !== INPUT_SIZE || w !== INPUT_SIZE || c !== 3) {
            console.warn(
              `[FE] input shape mismatch: expected [1,${INPUT_SIZE},${INPUT_SIZE},3] got [${batch},${h},${w},${c}]`,
            );
          }
        }
        if (outputs?.[0] && Array.isArray(outputs[0].shape)) {
          const outShape = outputs[0].shape;
          const outLen = outShape[outShape.length - 1];
          if (outLen !== EMBEDDING_SIZE) {
            console.warn(
              `[FE] output length ${outLen} !== ${EMBEDDING_SIZE}. Update EMBEDDING_SIZE or re-export the model.`,
            );
          }
        }
      } catch (metaErr) {
        if (__DEV__) console.warn("[FE] model metadata unavailable:", metaErr);
      }

      return model;
    } catch (err) {
      modelPromise = null; // allow retry
      console.error("[FE] model load FAILED:", err);
      throw new Error(
        `Failed to load face model. ${(err as Error)?.message ?? "Unknown error"}`,
      );
    }
  })();

  return modelPromise;
}

/** Eagerly load the model (call in App.tsx so it warms up before first scan). */
export function preloadModel(): void {
  getModel().catch((e) => console.warn("[FE] preload failed:", e));
}

// ============================================================
// PREPROCESSING
// ============================================================
export function preprocess(rgbUint8: Uint8Array): Float32Array | Uint8Array {
  if (!rgbUint8 || rgbUint8.length !== EXPECTED_INPUT_VALUES) {
    throw new Error(
      `[preprocess] expected ${EXPECTED_INPUT_VALUES} values, got ${rgbUint8?.length}`,
    );
  }

  if (PREPROCESS_MODE === "raw_uint8") {
    return new Uint8Array(rgbUint8);
  }

  const out = new Float32Array(rgbUint8.length);
  if (PREPROCESS_MODE === "neg1_1") {
    for (let i = 0; i < rgbUint8.length; i++) {
      out[i] = (rgbUint8[i] - 127.5) / 127.5;
    }
  } else {
    for (let i = 0; i < rgbUint8.length; i++) {
      out[i] = rgbUint8[i] / 255;
    }
  }
  return out;
}

// ============================================================
// EMBEDDING
// ============================================================
export async function embedFace(
  preprocessed: Float32Array | Uint8Array,
): Promise<Float32Array> {
  const model = await getModel();

  const inputBuffer: ArrayBuffer = preprocessed.buffer.slice(
    preprocessed.byteOffset,
    preprocessed.byteOffset + preprocessed.byteLength,
  ) as ArrayBuffer;

  const outputs = await model.run([inputBuffer]);

  const out = outputs?.[0];
  if (!out) throw new Error("Model returned empty output");

  const raw = toFloat32(out);

  if (raw.length !== EMBEDDING_SIZE) {
    throw new Error(`Model output length ${raw.length} !== ${EMBEDDING_SIZE}`);
  }

  let sumSq = 0;
  for (let i = 0; i < raw.length; i++) {
    const v = raw[i];
    if (!Number.isFinite(v)) {
      throw new Error("Degenerate embedding — check preprocessing mode.");
    }
    sumSq += v * v;
  }
  if (sumSq <= 1e-8) {
    throw new Error("Degenerate embedding — check preprocessing mode.");
  }

  return l2Normalize(raw);
}

function toFloat32(out: unknown): Float32Array {
  if (out instanceof Float32Array) return new Float32Array(out);
  if (out instanceof ArrayBuffer) return new Float32Array(out.slice(0));
  if (ArrayBuffer.isView(out)) {
    const view = out as ArrayBufferView;
    return new Float32Array(
      view.buffer.slice(view.byteOffset, view.byteOffset + view.byteLength),
    );
  }
  if (out && typeof (out as any).byteLength === "number") {
    const anyOut = out as any;
    if (anyOut.buffer instanceof ArrayBuffer) {
      return new Float32Array(
        anyOut.buffer.slice(
          anyOut.byteOffset ?? 0,
          (anyOut.byteOffset ?? 0) + anyOut.byteLength,
        ),
      );
    }
  }
  throw new Error(`Unexpected model output type: ${typeof out}`);
}

// ============================================================
// NORMALISATION
// ============================================================
export function l2Normalize(vec: Float32Array): Float32Array {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) sumSq += vec[i] * vec[i];

  if (!Number.isFinite(sumSq) || sumSq <= 0) {
    throw new Error("l2Normalize: degenerate vector");
  }

  const norm = Math.sqrt(sumSq);
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] / norm;
  return out;
}

export function embeddingToArray(emb: Float32Array): number[] {
  return Array.from(emb);
}

export const FACE_EMBEDDING_CONFIG = {
  inputSize: INPUT_SIZE,
  embeddingSize: EMBEDDING_SIZE,
};
