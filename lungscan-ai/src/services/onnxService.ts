import * as ort from "onnxruntime-web";

// Configure ORT WASM to be loaded from CDN (matching installed version).
// This avoids needing to copy .wasm files into /public.
ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ort.env.versions.common}/dist/`;
// Use multiple threads when available; SharedArrayBuffer required for >1.
ort.env.wasm.numThreads = 1;

export const CLASS_NAMES = ["Benign", "Malignant", "Normal"] as const;
export type ClassName = (typeof CLASS_NAMES)[number];

export interface InferenceResult {
  predictedIndex: number;
  predictedClass: ClassName;
  probabilities: number[]; // length 3
  inferenceMs: number;
}

const MODEL_URL = "/ensemble.onnx";
const EXTERNAL_DATA_URL = "/ensemble.onnx.data";

let sessionPromise: Promise<ort.InferenceSession> | null = null;

export function loadModel(): Promise<ort.InferenceSession> {
  if (sessionPromise) return sessionPromise;

  sessionPromise = (async () => {
    // Fetch the external data file explicitly to avoid Emscripten virtual file system errors
    let externalDataBuffer: Uint8Array | undefined = undefined;
    try {
      const response = await fetch(EXTERNAL_DATA_URL);
      if (response.ok) {
        externalDataBuffer = new Uint8Array(await response.arrayBuffer());
      } else {
        // eslint-disable-next-line no-console
        console.warn(`[onnx] external data file not found at ${EXTERNAL_DATA_URL}. If the model requires it, inference will fail.`);
      }
    } catch (e) {
      // eslint-disable-next-line no-console
      console.warn(`[onnx] Failed to fetch external data file:`, e);
    }

    // Try fastest backends first, fall back gracefully.
    const tryProviders: ort.InferenceSession.ExecutionProviderConfig[][] = [
      ["webgpu", "wasm"],
      ["webgl", "wasm"],
      ["wasm"],
    ];

    let lastError: unknown = null;
    for (const providers of tryProviders) {
      try {
        const sessionOptions: ort.InferenceSession.SessionOptions = {
          executionProviders: providers,
          graphOptimizationLevel: "all",
        };

        if (externalDataBuffer) {
          sessionOptions.externalData = [
            {
              data: externalDataBuffer,
              path: "ensemble.onnx.data", // Must match the name referenced in ensemble.onnx
            },
          ];
        }

        const session = await ort.InferenceSession.create(MODEL_URL, sessionOptions);
        // eslint-disable-next-line no-console
        console.info("[onnx] session created with providers:", providers);
        return session;
      } catch (err) {
        lastError = err;
        // eslint-disable-next-line no-console
        console.warn("[onnx] failed providers", providers, err);
      }
    }
    throw lastError instanceof Error
      ? lastError
      : new Error("Không thể tạo phiên suy luận ONNX");
  })();

  return sessionPromise;
}

function softmax(logits: Float32Array | number[]): number[] {
  const arr = Array.from(logits);
  const max = Math.max(...arr);
  const exps = arr.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

export async function runInference(inputTensorData: Float32Array): Promise<InferenceResult> {
  const session = await loadModel();
  const inputName = session.inputNames[0];
  const tensor = new ort.Tensor("float32", inputTensorData, [1, 3, 224, 224]);

  const feeds: Record<string, ort.Tensor> = { [inputName]: tensor };
  const start = performance.now();
  const outputMap = await session.run(feeds);
  const elapsed = performance.now() - start;

  const outputName = session.outputNames[0];
  const outTensor = outputMap[outputName];
  const raw = outTensor.data as Float32Array;

  // Heuristic: if outputs look like probabilities (sum ~ 1, all in [0,1]) skip softmax.
  const arr = Array.from(raw).slice(0, 3);
  const sum = arr.reduce((a, b) => a + b, 0);
  const inRange = arr.every((v) => v >= 0 && v <= 1);
  const probs = inRange && Math.abs(sum - 1) < 0.05 ? arr : softmax(arr);

  let maxI = 0;
  for (let i = 1; i < probs.length; i++) if (probs[i] > probs[maxI]) maxI = i;

  return {
    predictedIndex: maxI,
    predictedClass: CLASS_NAMES[maxI],
    probabilities: probs,
    inferenceMs: elapsed,
  };
}
