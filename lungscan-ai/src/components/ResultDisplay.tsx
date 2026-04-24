import { motion } from "framer-motion";
import { Activity, AlertTriangle, CheckCircle2, Sparkles } from "lucide-react";
import { CLASS_NAMES, type InferenceResult } from "@/services/onnxService";
import { cn } from "@/lib/utils";

interface ResultDisplayProps {
  result: InferenceResult | null;
  isInferring: boolean;
  hasImage: boolean;
  error: string | null;
}

const CLASS_META: Record<
  (typeof CLASS_NAMES)[number],
  {
    color: string;
    bg: string;
    ring: string;
    barFrom: string;
    barTo: string;
    icon: typeof CheckCircle2;
    description: string;
  }
> = {
  Benign: {
    color: "text-benign",
    bg: "bg-benign/10",
    ring: "ring-benign/30",
    barFrom: "from-benign/80",
    barTo: "to-benign",
    icon: CheckCircle2,
    description: "Phát hiện bất thường không phải ung thư.",
  },
  Malignant: {
    color: "text-malignant",
    bg: "bg-malignant/10",
    ring: "ring-malignant/30",
    barFrom: "from-malignant/80",
    barTo: "to-malignant",
    icon: AlertTriangle,
    description: "Phát hiện dấu hiệu ung thư — cần được xem xét lâm sàng.",
  },
  Normal: {
    color: "text-normal",
    bg: "bg-normal/10",
    ring: "ring-normal/30",
    barFrom: "from-normal/80",
    barTo: "to-normal",
    icon: Activity,
    description: "Không phát hiện bất thường đáng kể.",
  },
};

const CLASS_DISPLAY_NAMES: Record<(typeof CLASS_NAMES)[number], string> = {
  Benign: "Lành tính",
  Malignant: "Ác tính",
  Normal: "Bình thường",
};

export function ResultDisplay({ result, isInferring, hasImage, error }: ResultDisplayProps) {
  return (
    <div className="glass-card relative overflow-hidden rounded-2xl p-6 sm:p-8">
      <div className="mb-6 flex items-center justify-between">
        <div>
          <h2 className="font-display text-xl font-semibold tracking-tight">
            Dự đoán của AI
          </h2>
          <p className="mt-1 text-sm text-muted-foreground">
            Ensemble ResNet-50 + EfficientNet-B3 · ONNX runtime
          </p>
        </div>
        <div className="flex items-center gap-2 rounded-full border border-border bg-secondary/40 px-3 py-1.5">
          <span className={cn("h-2 w-2 rounded-full", isInferring ? "bg-warning animate-pulse" : "bg-success")} />
          <span className="font-mono text-xs uppercase tracking-wider text-muted-foreground">
            {isInferring ? "Đang tính toán" : "Sẵn sàng"}
          </span>
        </div>
      </div>

      {error ? (
        <ErrorState message={error} />
      ) : !hasImage ? (
        <EmptyState />
      ) : !result ? (
        <PendingState isInferring={isInferring} />
      ) : (
        <ResultBody result={result} />
      )}
    </div>
  );
}

function EmptyState() {
  return (
    <div className="flex h-[420px] flex-col items-center justify-center gap-4 rounded-xl border border-dashed border-border bg-secondary/20 text-center">
      <div className="flex h-14 w-14 items-center justify-center rounded-full bg-primary/10 ring-1 ring-primary/20">
        <Sparkles className="h-6 w-6 text-primary" />
      </div>
      <div>
        <p className="font-display text-base font-medium">Đang chờ đầu vào</p>
        <p className="mt-1 max-w-xs text-sm text-muted-foreground">
          Tải lên ảnh X-quang ngực để nhận dự đoán chẩn đoán dựa trên xác suất.
        </p>
      </div>
    </div>
  );
}

function PendingState({ isInferring }: { isInferring: boolean }) {
  return (
    <div className="flex h-[420px] flex-col items-center justify-center gap-3">
      <div className="relative flex h-16 w-16 items-center justify-center">
        <div className="absolute inset-0 animate-pulse-glow rounded-full bg-primary/20" />
        <div className="relative h-3 w-3 rounded-full bg-primary" />
      </div>
      <p className="font-mono text-xs uppercase tracking-widest text-muted-foreground">
        {isInferring ? "Đang trong quá trình suy luận" : "Đang chuẩn bị dữ liệu"}
      </p>
    </div>
  );
}

function ErrorState({ message }: { message: string }) {
  return (
    <div className="flex h-[420px] flex-col items-center justify-center gap-3 rounded-xl border border-destructive/30 bg-destructive/5 p-6 text-center">
      <AlertTriangle className="h-8 w-8 text-destructive" />
      <div>
        <p className="font-display text-base font-medium text-destructive">Suy luận thất bại</p>
        <p className="mt-1 max-w-md break-words text-sm text-muted-foreground">{message}</p>
      </div>
    </div>
  );
}

function ResultBody({ result }: { result: InferenceResult }) {
  const meta = CLASS_META[result.predictedClass];
  const Icon = meta.icon;
  const topProb = result.probabilities[result.predictedIndex];

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4 }}
      className="space-y-6"
    >
      {/* Headline result */}
      <div className={cn("rounded-xl border border-border p-5 ring-1", meta.bg, meta.ring)}>
        <div className="flex items-center gap-4">
          <div className={cn("flex h-12 w-12 items-center justify-center rounded-full bg-background/40", meta.color)}>
            <Icon className="h-6 w-6" />
          </div>
          <div className="flex-1">
            <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-muted-foreground">
              Kết quả dự đoán
            </p>
            <p className={cn("font-display text-2xl font-bold tracking-tight", meta.color)}>
              {CLASS_DISPLAY_NAMES[result.predictedClass]}
            </p>
          </div>
          <div className="text-right">
            <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-muted-foreground">
              Độ tin cậy
            </p>
            <p className={cn("font-display text-2xl font-bold tabular-nums", meta.color)}>
              {(topProb * 100).toFixed(2)}%
            </p>
          </div>
        </div>
        <p className="mt-3 text-sm text-muted-foreground">{meta.description}</p>
      </div>

      {/* Per-class probability bars */}
      <div className="space-y-4">
        <div className="flex items-center justify-between">
          <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-muted-foreground">
            Xác suất các lớp
          </p>
          <p className="font-mono text-[11px] text-muted-foreground">
            {result.inferenceMs.toFixed(0)} ms
          </p>
        </div>

        {CLASS_NAMES.map((name, i) => {
          const m = CLASS_META[name];
          const p = result.probabilities[i];
          const isTop = i === result.predictedIndex;
          return (
            <div key={name} className="space-y-1.5">
              <div className="flex items-center justify-between text-sm">
                <span
                  className={cn(
                    "font-medium",
                    isTop ? m.color : "text-muted-foreground",
                  )}
                >
                  {CLASS_DISPLAY_NAMES[name]}
                </span>
                <span
                  className={cn(
                    "font-mono tabular-nums",
                    isTop ? m.color : "text-muted-foreground",
                  )}
                >
                  {(p * 100).toFixed(2)}%
                </span>
              </div>
              <div className="h-2.5 overflow-hidden rounded-full bg-secondary/60">
                <motion.div
                  initial={{ width: 0 }}
                  animate={{ width: `${p * 100}%` }}
                  transition={{ duration: 0.8, ease: [0.22, 1, 0.36, 1], delay: i * 0.08 }}
                  className={cn("h-full rounded-full bg-gradient-to-r", m.barFrom, m.barTo)}
                />
              </div>
            </div>
          );
        })}
      </div>

      {/* Disclaimer */}
      <div className="rounded-lg border border-warning/20 bg-warning/5 p-3">
        <p className="text-xs text-muted-foreground">
          <span className="font-semibold text-warning">Tuyên bố miễn trừ trách nhiệm:</span> Kết quả này được tạo ra
          bởi một mô hình nghiên cứu và không phải là chẩn đoán y tế. Luôn tham khảo ý kiến của bác sĩ
          chẩn đoán hình ảnh có chuyên môn.
        </p>
      </div>
    </motion.div>
  );
}
