// ImageNet preprocessing — must match training pipeline.
const IMG_SIZE = 224;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

/**
 * Loads an image file/URL, resizes to 224x224, converts to RGB,
 * normalizes with ImageNet stats, and returns a Float32Array of
 * shape [1, 3, 224, 224] in CHW order.
 */
export async function preprocessImage(source: File | string): Promise<Float32Array> {
  const url = typeof source === "string" ? source : URL.createObjectURL(source);
  try {
    const img = await loadImage(url);
    const canvas = document.createElement("canvas");
    canvas.width = IMG_SIZE;
    canvas.height = IMG_SIZE;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) throw new Error("2D canvas context unavailable");

    // Fill black to ensure full RGB coverage for transparent PNGs.
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, IMG_SIZE, IMG_SIZE);
    ctx.drawImage(img, 0, 0, IMG_SIZE, IMG_SIZE);

    const { data } = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE);

    const out = new Float32Array(1 * 3 * IMG_SIZE * IMG_SIZE);
    const plane = IMG_SIZE * IMG_SIZE;

    for (let i = 0; i < plane; i++) {
      const r = data[i * 4] / 255;
      const g = data[i * 4 + 1] / 255;
      const b = data[i * 4 + 2] / 255;
      out[i] = (r - MEAN[0]) / STD[0];
      out[plane + i] = (g - MEAN[1]) / STD[1];
      out[2 * plane + i] = (b - MEAN[2]) / STD[2];
    }
    return out;
  } finally {
    if (typeof source !== "string") URL.revokeObjectURL(url);
  }
}

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Failed to load image"));
    img.src = url;
  });
}
