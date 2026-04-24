import { useCallback, useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Upload, ImageIcon, X, Loader2 } from "lucide-react";
import { cn } from "@/lib/utils";

interface ImageUploadProps {
  onImageSelected: (file: File, previewUrl: string) => void;
  previewUrl: string | null;
  isInferring: boolean;
  disabled?: boolean;
  onClear: () => void;
}

export function ImageUpload({
  onImageSelected,
  previewUrl,
  isInferring,
  disabled,
  onClear,
}: ImageUploadProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleFile = useCallback(
    (file: File) => {
      if (!file.type.startsWith("image/")) return;
      const url = URL.createObjectURL(file);
      onImageSelected(file, url);
    },
    [onImageSelected],
  );

  const onDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setIsDragging(false);
      const file = e.dataTransfer.files?.[0];
      if (file) handleFile(file);
    },
    [handleFile],
  );

  return (
    <div className="glass-card rounded-2xl p-6 sm:p-8">
      <div className="mb-5 flex items-center justify-between">
        <div>
          <h2 className="font-display text-xl font-semibold tracking-tight">
            Đầu vào X-quang Ngực
          </h2>
          <p className="mt-1 text-sm text-muted-foreground">
            Tải lên ảnh X-quang (JPG / PNG). Ảnh sẽ được thay đổi kích thước thành 224×224 trước khi suy luận.
          </p>
        </div>
        {previewUrl && (
          <button
            type="button"
            onClick={onClear}
            className="rounded-full border border-border p-2 text-muted-foreground transition-colors hover:border-destructive/40 hover:text-destructive"
            aria-label="Xóa ảnh"
          >
            <X className="h-4 w-4" />
          </button>
        )}
      </div>

      <input
        ref={inputRef}
        type="file"
        accept="image/png,image/jpeg,image/jpg"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) handleFile(file);
          e.target.value = "";
        }}
      />

      <AnimatePresence mode="wait">
        {!previewUrl ? (
          <motion.button
            key="dropzone"
            type="button"
            disabled={disabled}
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={() => inputRef.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={onDrop}
            className={cn(
              "group relative flex aspect-square w-full flex-col items-center justify-center overflow-hidden rounded-xl border-2 border-dashed transition-all duration-300",
              "border-border bg-secondary/30 hover:border-primary/50 hover:bg-secondary/50",
              isDragging && "border-primary bg-primary/5",
              disabled && "cursor-not-allowed opacity-50",
            )}
          >
            <div className="bg-grid absolute inset-0 opacity-30" />
            <div className="relative z-10 flex flex-col items-center gap-4 text-center">
              <div className="flex h-16 w-16 items-center justify-center rounded-full bg-primary/10 ring-1 ring-primary/20 transition-transform group-hover:scale-110">
                <Upload className="h-7 w-7 text-primary" />
              </div>
              <div>
                <p className="font-display text-base font-medium">
                  Kéo thả ảnh X-quang vào đây
                </p>
                <p className="mt-1 text-sm text-muted-foreground">
                  hoặc nhấp để chọn tệp · PNG, JPG
                </p>
              </div>
            </div>
          </motion.button>
        ) : (
          <motion.div
            key="preview"
            initial={{ opacity: 0, scale: 0.98 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0 }}
            className="relative aspect-square w-full overflow-hidden rounded-xl border border-border bg-black"
          >
            <img
              src={previewUrl}
              alt="Ảnh X-quang ngực đã tải lên"
              className="h-full w-full object-contain"
            />

            {/* Scanline overlay during inference */}
            {isInferring && (
              <>
                <div className="absolute inset-0 scanline pointer-events-none" />
                <div className="pointer-events-none absolute inset-x-0 top-0 h-24 animate-scan bg-gradient-to-b from-primary/40 via-primary/10 to-transparent" />
                <div className="absolute inset-0 flex items-center justify-center bg-background/60 backdrop-blur-sm">
                  <div className="flex flex-col items-center gap-3">
                    <Loader2 className="h-8 w-8 animate-spin text-primary" />
                    <p className="font-mono text-xs uppercase tracking-widest text-primary">
                      Đang thực hiện suy luận...
                    </p>
                  </div>
                </div>
              </>
            )}

            {/* Corner decorations */}
            {[
              "top-2 left-2 border-t-2 border-l-2",
              "top-2 right-2 border-t-2 border-r-2",
              "bottom-2 left-2 border-b-2 border-l-2",
              "bottom-2 right-2 border-b-2 border-r-2",
            ].map((c, i) => (
              <div
                key={i}
                className={cn("pointer-events-none absolute h-4 w-4 border-primary/70", c)}
              />
            ))}
          </motion.div>
        )}
      </AnimatePresence>

      {previewUrl && !isInferring && (
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          className="mt-4 inline-flex w-full items-center justify-center gap-2 rounded-lg border border-border bg-secondary/40 px-4 py-2.5 text-sm font-medium text-foreground transition-colors hover:border-primary/40 hover:bg-secondary"
        >
          <ImageIcon className="h-4 w-4" />
          Chọn ảnh khác
        </button>
      )}
    </div>
  );
}
