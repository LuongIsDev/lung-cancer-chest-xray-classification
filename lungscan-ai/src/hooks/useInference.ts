import { useCallback, useEffect, useState } from "react";
import { loadModel, runInference, type InferenceResult } from "@/services/onnxService";
import { preprocessImage } from "@/utils/preprocessImage";

type ModelStatus = "idle" | "loading" | "ready" | "error";

export function useInference() {
  const [modelStatus, setModelStatus] = useState<ModelStatus>("idle");
  const [modelError, setModelError] = useState<string | null>(null);
  const [isInferring, setIsInferring] = useState(false);
  const [result, setResult] = useState<InferenceResult | null>(null);
  const [inferError, setInferError] = useState<string | null>(null);

  // Load model once at app startup, reuse session.
  useEffect(() => {
    let cancelled = false;
    setModelStatus("loading");
    loadModel()
      .then(() => {
        if (!cancelled) setModelStatus("ready");
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setModelStatus("error");
        setModelError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const predict = useCallback(async (file: File) => {
    setInferError(null);
    setIsInferring(true);
    try {
      const tensor = await preprocessImage(file);
      const r = await runInference(tensor);
      setResult(r);
      return r;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setInferError(msg);
      throw err;
    } finally {
      setIsInferring(false);
    }
  }, []);

  const reset = useCallback(() => {
    setResult(null);
    setInferError(null);
  }, []);

  return {
    modelStatus,
    modelError,
    isInferring,
    result,
    inferError,
    predict,
    reset,
  };
}
