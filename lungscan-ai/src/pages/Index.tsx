import { useEffect, useState } from "react";
import { Activity, Cpu } from "lucide-react";
import { ImageUpload } from "@/components/ImageUpload";
import { ResultDisplay } from "@/components/ResultDisplay";
import { useInference } from "@/hooks/useInference";

const Index = () => {
  const {
    modelStatus,
    modelError,
    isInferring,
    result,
    inferError,
    predict,
    reset,
  } = useInference();

  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [currentFile, setCurrentFile] = useState<File | null>(null);

  // Cleanup blob URL on change/unmount.
  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleImageSelected = async (file: File, url: string) => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(url);
    setCurrentFile(file);
    reset();
    try {
      await predict(file);
    } catch {
      /* error captured in hook state */
    }
  };

  const handleClear = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(null);
    setCurrentFile(null);
    reset();
  };

  const statusLabel =
    modelStatus === "loading"
      ? "Đang tải mô hình..."
      : modelStatus === "ready"
      ? "Mô hình đã sẵn sàng"
      : modelStatus === "error"
      ? "Tải mô hình thất bại"
      : "Đang chờ";

  return (
    <div className="relative min-h-screen overflow-hidden">
      {/* Decorative background */}
      <div className="pointer-events-none absolute inset-0 bg-grid opacity-40" />
      <div
        className="pointer-events-none absolute inset-x-0 top-0 h-[600px]"
        style={{ background: "var(--gradient-glow)" }}
      />

      <div className="relative mx-auto max-w-7xl px-4 py-10 sm:px-6 sm:py-14 lg:px-8">
        {/* Header */}
        <header className="mb-12 flex flex-col items-start justify-between gap-6 sm:flex-row sm:items-center">
          <div className="flex items-center gap-3">
            <div className="relative flex h-11 w-11 items-center justify-center rounded-xl bg-primary/10 ring-1 ring-primary/30">
              <Activity className="h-5 w-5 text-primary" />
              <div className="absolute inset-0 animate-pulse-glow rounded-xl bg-primary/10" />
            </div>
            <div>
              <p className="font-mono text-[10px] uppercase tracking-[0.25em] text-primary">
                Pulmo · Chẩn đoán AI
              </p>
              <h1 className="font-display text-2xl font-bold tracking-tight sm:text-3xl">
                Phân loại <span className="glow-text">X-quang Ung thư Phổi</span>
              </h1>
            </div>
          </div>

          <div className="flex items-center gap-2 rounded-full border border-border bg-card/60 px-4 py-2 backdrop-blur">
            <Cpu className="h-3.5 w-3.5 text-primary" />
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                modelStatus === "ready"
                  ? "bg-success"
                  : modelStatus === "loading"
                  ? "bg-warning animate-pulse"
                  : modelStatus === "error"
                  ? "bg-destructive"
                  : "bg-muted-foreground"
              }`}
            />
            <span className="font-mono text-xs uppercase tracking-wider text-muted-foreground">
              {statusLabel}
            </span>
          </div>
        </header>

        {/* Hero subtitle */}
        <div className="mb-10 max-w-2xl animate-fade-in-up">
          <p className="text-base leading-relaxed text-muted-foreground sm:text-lg">
            Suy luận ngay trên trình duyệt với mô hình{" "}
            <span className="text-foreground">ResNet-50 + EfficientNet-B3</span> ensemble
            (soft-voting) được xuất sang ONNX. Dự đoán{" "}
            <span className="text-benign">Lành tính</span>,{" "}
            <span className="text-malignant">Ác tính</span>, hoặc{" "}
            <span className="text-normal">Bình thường</span> từ ảnh X-quang ngực — không cần
            máy chủ, dữ liệu không rời khỏi thiết bị của bạn.
          </p>
        </div>

        {/* Model load error banner */}
        {modelStatus === "error" && (
          <div className="mb-6 rounded-xl border border-destructive/30 bg-destructive/5 p-4 text-sm text-muted-foreground">
            <p className="font-medium text-destructive">Tải mô hình thất bại.</p>
            <p className="mt-1">
              Hãy đảm bảo tệp <code className="font-mono text-foreground">public/ensemble.onnx</code>{" "}
              tồn tại và có thể truy cập.
            </p>
            {modelError && (
              <p className="mt-2 break-words font-mono text-xs">{modelError}</p>
            )}
          </div>
        )}

        {/* Main grid */}
        <main className="grid gap-6 lg:grid-cols-2">
          <ImageUpload
            onImageSelected={handleImageSelected}
            previewUrl={previewUrl}
            isInferring={isInferring}
            disabled={modelStatus !== "ready"}
            onClear={handleClear}
          />
          <ResultDisplay
            result={result}
            isInferring={isInferring}
            hasImage={!!currentFile}
            error={inferError}
          />
        </main>

        {/* Footer */}
        <footer className="mt-14 flex flex-col items-center gap-2 border-t border-border pt-6 text-center">
          <p className="font-mono text-[11px] uppercase tracking-[0.2em] text-muted-foreground">
            100% Phía người dùng · ONNX Runtime Web
          </p>
          <p className="text-xs text-muted-foreground">
            Bản demo nghiên cứu — không sử dụng cho mục đích lâm sàng.
          </p>
        </footer>
      </div>
    </div>
  );
};

export default Index;
