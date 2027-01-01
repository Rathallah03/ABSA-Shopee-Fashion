import { useCallback, useEffect, useMemo, useState } from "react";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  AlertCircleIcon,
  Clock01Icon,
  CpuIcon,
  Delete02Icon,
  GridTableIcon,
  GridViewIcon,
  SentIcon,
  Tick02Icon,
} from "@hugeicons/core-free-icons";
import { Badge } from "@/components/arc/badge/badge";
import { Button } from "@/components/arc/button/button";
import { CopyButton } from "@/components/arc/copy-button/copy-button";
import SegmentedControl from "@/components/arc/segmented-control/segmented-control";
import { ThemeSwitch, type Theme } from "@/components/arc/theme-switch/theme-switch";
import { ThinkingShimmer } from "@/components/agents/loading-states/thinking-shimmer";
import { NumberTicker } from "@/components/ui/number-ticker";
import { ModelCardsGrid } from "@/components/ModelCardsGrid";
import { ComparisonMatrix } from "@/components/ComparisonMatrix";
import type { HealthResponse, HistoryEntry, PredictResponse, PresetItem } from "@/types";

const DEFAULT_PRESETS: PresetItem[] = [
  {
    id: "multi-aspek",
    tag: "1. Multi-aspek",
    description: "Pujian bahan & warna sekaligus keluhan ukuran",
    text: "Bahannya adem, warnanya cantik, tapi ukurannya kekecilan.",
  },
  {
    id: "implisit",
    tag: "2. Implisit",
    description: "Keluhan ukuran tanpa kata sifat eksplisit di aspek lain",
    text: "Kekecilan, kakiku 43.",
  },
  {
    id: "sarkasme",
    tag: "3. Negasi / sarkasme",
    description: "Kata positif yang dibalik oleh penegasian di akhir",
    text: "Bagus banget... NOT.",
  },
];

function buildSummaryText(result: PredictResponse): string {
  const lines = [
    `Ulasan: "${result.cleaned_text}"`,
    `Latensi: ${result.latency_ms.toFixed(0)} ms (${result.device})`,
    "",
  ];
  for (const m of result.models) {
    const aspects = m.aspects
      .map((a) => `${a.label}=${a.prediction_label}(${a.confidence.toFixed(1)}%)`)
      .join(", ");
    lines.push(`${m.name} [${m.role}]: ${aspects}`);
  }
  return lines.join("\n");
}

export default function App() {
  const [theme, setTheme] = useState<Theme>("light");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [text, setText] = useState("");
  const [activePresetId, setActivePresetId] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [viewMode, setViewMode] = useState<string>("cards");
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [runId, setRunId] = useState(0);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setInterval> | undefined;
    const loadHealth = () => {
      fetch("/api/health")
        .then((res) => (res.ok ? res.json() : null))
        .then((data: HealthResponse | null) => {
          if (cancelled || !data) return;
          setHealth(data);
          if (data.status === "ready" && timer) {
            clearInterval(timer);
            timer = undefined;
          }
        })
        .catch(() => {
          // Fallback preset tetap tersedia jika health check belum merespons
        });
    };
    timer = setInterval(loadHealth, 5000);
    loadHealth();
    return () => {
      cancelled = true;
      if (timer) clearInterval(timer);
    };
  }, []);

  const presets = useMemo(() => {
    if (health?.presets && health.presets.length > 0) {
      return health.presets.map((p, idx) => ({
        ...p,
        tag: `${idx + 1}. ${p.tag}`,
      }));
    }
    return DEFAULT_PRESETS;
  }, [health]);

  const runPrediction = useCallback(async (rawInput: string, presetId: string | null = null) => {
    const trimmed = rawInput.trim();
    if (!trimmed) {
      setError("Teks ulasan masih kosong. Ketik ulasan produk fesyen atau pilih salah satu contoh uji di bawah.");
      setResult(null);
      return;
    }

    setError(null);
    setIsLoading(true);
    setActivePresetId(presetId);

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: trimmed }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data?.detail || "Gagal menjalankan inferensi model.");
      }

      const typed = data as PredictResponse;
      setResult(typed);
      setRunId((n) => n + 1);
      setHistory((prev) => {
        const filtered = prev.filter((item) => item.result.cleaned_text !== typed.cleaned_text);
        const now = new Date().toLocaleTimeString("id-ID", {
          hour: "2-digit",
          minute: "2-digit",
          second: "2-digit",
        });
        return [{ id: `${Date.now()}`, timestamp: now, result: typed }, ...filtered].slice(0, 6);
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Terjadi kesalahan saat menghubungi server lokal.");
    } finally {
      setIsLoading(false);
    }
  }, []);

  const handleClear = () => {
    setText("");
    setActivePresetId(null);
    setError(null);
    setResult(null);
  };

  const handleThemeChange = (next: Theme) => {
    if (typeof document !== "undefined" && "startViewTransition" in document) {
      const doc = document as Document & {
        startViewTransition?: (cb: () => void) => void;
      };
      const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      if (!prefersReduced && doc.startViewTransition) {
        doc.startViewTransition(() => setTheme(next));
        return;
      }
    }
    setTheme(next);
  };

  const shortDevice = useMemo(() => {
    if (!health?.device) return "Memeriksa perangkat...";
    return health.device
      .replace("GPU: NVIDIA GeForce ", "")
      .replace(" Laptop GPU", "");
  }, [health]);

  const copyPayload = useMemo(() => (result ? buildSummaryText(result) : ""), [result]);

  return (
    <div className="min-h-screen bg-[var(--background)] text-[var(--foreground)] transition-colors duration-200">
      <div className="mx-auto max-w-[1160px] px-4 py-6 sm:px-6 lg:px-8">
        {/* Header */}
        <header className="border-b-2 border-[var(--foreground)] pb-4">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
            <div className="min-w-0">
              <h1 className="font-display text-[26px] font-medium leading-[1.2] tracking-[-0.015em] text-[var(--foreground)] sm:text-[32px]">
                Analisis Sentimen Berbasis Aspek Ulasan Fesyen Shopee
              </h1>
              <p className="mt-1.5 text-[14px] text-[var(--text-secondary)]">
                Perbandingan 3 model Ensemble 5-Fold (TF-IDF + LogReg, IndoBERT 124,5M, IndoBERTweet) pada 6 aspek produk. Inferensi berjalan lokal di server, tanpa API eksternal.
              </p>
            </div>

            <div className="flex shrink-0 items-center gap-2.5 self-start sm:pt-1">
              <Badge
                size="md"
                tone={health?.status === "ready" ? "success" : "neutral"}
                icon={<HugeiconsIcon icon={CpuIcon} size={14} strokeWidth={1.75} aria-hidden="true" />}
              >
                {health?.status === "ready" ? `Lokal · ${shortDevice}` : "Menghubungkan..."}
              </Badge>
              <ThemeSwitch
                theme={theme}
                iconOnly
                label={theme === "light" ? "Aktifkan mode gelap" : "Aktifkan mode terang"}
                onThemeChange={(next) => handleThemeChange(next)}
              />
            </div>
          </div>
        </header>

        {/* Main Workspace */}
        <main className="mt-6 space-y-6">
          {/* Review Composer */}
          <section className="editorial-card p-5" aria-label="Input ulasan Shopee">
            <div className="flex items-baseline justify-between gap-2">
              <label
                htmlFor="review-input"
                className="text-[14px] font-medium text-[var(--foreground)]"
              >
                Teks ulasan Shopee
              </label>
              <span className="text-[12px] tabular-nums text-[var(--text-muted)]">
                {text.length} karakter · Ctrl+Enter untuk prediksi
              </span>
            </div>

            <textarea
              id="review-input"
              rows={3}
              value={text}
              onChange={(e) => {
                setText(e.target.value);
                if (activePresetId) setActivePresetId(null);
              }}
              onKeyDown={(e) => {
                if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && !isLoading) {
                  e.preventDefault();
                  void runPrediction(text, activePresetId);
                }
              }}
              placeholder="Ketik atau tempel ulasan produk fesyen Shopee di sini..."
              className="mt-2.5 w-full resize-y rounded-[10px] border border-[var(--border)] bg-[var(--surface-subtle)] px-4 py-3 text-[15px] leading-relaxed text-[var(--foreground)] placeholder:text-[var(--text-muted)] transition-colors focus:border-[var(--accent)] focus:bg-[var(--surface)]"
            />

            <div className="mt-3.5 flex flex-wrap items-center gap-3">
              <Button
                type="button"
                variant="primary"
                size="lg"
                loading={isLoading}
                onClick={() => void runPrediction(text, activePresetId)}
                className="min-w-[180px]"
              >
                <HugeiconsIcon icon={SentIcon} size={16} strokeWidth={1.75} aria-hidden="true" />
                {isLoading ? "Memproses 3 model..." : "Prediksi 3 Model"}
              </Button>

              <Button
                type="button"
                variant="secondary"
                size="lg"
                disabled={isLoading || (!text && !result && !error)}
                onClick={handleClear}
              >
                <HugeiconsIcon icon={Delete02Icon} size={16} strokeWidth={1.75} aria-hidden="true" />
                Bersihkan
              </Button>
            </div>

            {/* 3 Preset Uji Cepat */}
            <div className="mt-5 border-t border-[var(--border)] pt-4">
              <p className="text-[12px] font-medium text-[var(--text-secondary)]">
                Contoh uji cepat (klik untuk mengisi dan langsung memprediksi):
              </p>
              <div className="mt-2.5 grid grid-cols-1 gap-2.5 md:grid-cols-3">
                {presets.map((preset) => {
                  const isActive = activePresetId === preset.id;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      disabled={isLoading}
                      onClick={() => {
                        setText(preset.text);
                        void runPrediction(preset.text, preset.id);
                      }}
                      className={
                        isActive
                          ? "flex h-full flex-col justify-between rounded-[10px] border border-[var(--accent)] bg-[var(--accent-soft)] px-3.5 py-3 text-left transition-colors"
                          : "flex h-full flex-col justify-between rounded-[10px] border border-[var(--border)] bg-[var(--surface-subtle)] px-3.5 py-3 text-left transition-colors hover:border-[var(--border-strong)] hover:bg-[var(--surface-muted)]"
                      }
                    >
                      <div>
                        <span className="text-[12px] font-medium text-[var(--link-accent)]">
                          {preset.tag}
                        </span>
                        <p className="mt-1 text-[13px] font-medium leading-snug text-[var(--foreground)]">
                          "{preset.text}"
                        </p>
                      </div>
                      <p className="mt-2 text-[11px] leading-snug text-[var(--text-muted)]">
                        {preset.description}
                      </p>
                    </button>
                  );
                })}
              </div>
            </div>
          </section>

          {/* Loading State (beUI ThinkingShimmer + Structural Skeleton) */}
          {isLoading && (
            <section
              className="space-y-4"
              role="status"
              aria-live="polite"
              aria-label="Sedang menjalankan inferensi"
            >
              <div className="editorial-card flex items-center justify-between gap-3 px-5 py-3.5">
                <ThinkingShimmer className="text-[14px] text-[var(--foreground)]">
                  Menjalankan inferensi 3 model ensemble 5-fold (10 checkpoint FP16)...
                </ThinkingShimmer>
                <span className="text-[12px] text-[var(--text-muted)]">
                  {shortDevice}
                </span>
              </div>

              <div className="grid grid-cols-1 gap-4 md:grid-cols-3" aria-hidden="true">
                {[0, 1, 2].map((idx) => (
                  <div
                    key={idx}
                    className={
                      idx === 2
                        ? "editorial-card-primary p-5 space-y-4"
                        : "editorial-card p-5 space-y-4"
                    }
                  >
                    <div className="h-5 w-40 animate-pulse rounded bg-[var(--surface-muted)]" />
                    <div className="h-3.5 w-56 animate-pulse rounded bg-[var(--surface-muted)]" />
                    <div className="space-y-3 pt-2">
                      {[0, 1, 2, 3, 4, 5].map((r) => (
                        <div key={r} className="space-y-1.5">
                          <div className="flex justify-between">
                            <div className="h-4 w-20 animate-pulse rounded bg-[var(--surface-muted)]" />
                            <div className="h-4 w-16 animate-pulse rounded bg-[var(--surface-muted)]" />
                          </div>
                          <div className="h-2 w-full animate-pulse rounded-full bg-[var(--surface-muted)]" />
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </section>
          )}

          {/* Error State */}
          {!isLoading && error && (
            <section
              className="editorial-card border-[var(--danger)] bg-[var(--danger-soft)] px-5 py-4"
              role="alert"
              aria-live="assertive"
            >
              <div className="flex items-start gap-3">
                <HugeiconsIcon
                  icon={AlertCircleIcon}
                  size={20}
                  strokeWidth={1.75}
                  className="mt-0.5 shrink-0 text-[var(--danger)]"
                  aria-hidden="true"
                />
                <div className="min-w-0">
                  <h2 className="text-[15px] font-medium text-[var(--danger-ink)]">
                    Tidak dapat memproses ulasan
                  </h2>
                  <p className="mt-1 text-[13px] text-[var(--danger-ink)]">
                    {error}
                  </p>
                </div>
              </div>
            </section>
          )}

          {/* Empty State */}
          {!isLoading && !error && !result && (
            <section
              className="editorial-card px-6 py-7"
              role="status"
              aria-live="polite"
            >
              <h2 className="font-display text-[20px] font-medium text-[var(--foreground)]">
                Belum ada ulasan yang dianalisis
              </h2>
              <p className="mt-1.5 max-w-[70ch] text-[14px] text-[var(--text-secondary)]">
                Ketik ulasan produk fesyen Shopee pada kotak di atas atau pilih salah satu dari 3 contoh uji cepat, lalu tekan tombol <strong>Prediksi 3 Model</strong> untuk membandingkan hasil ensemble 5-fold secara berdampingan.
              </p>

              <div className="mt-5 grid grid-cols-1 gap-3 border-t border-[var(--border)] pt-4 sm:grid-cols-3">
                <div className="rounded-[10px] border border-[var(--border)] bg-[var(--surface-subtle)] px-4 py-3">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[13px] font-medium text-[var(--foreground)]">
                      TF-IDF + LogReg
                    </span>
                    <Badge size="sm" tone="neutral" variant="outline">
                      Baseline
                    </Badge>
                  </div>
                  <p className="mt-1 text-[12px] tabular-nums text-[var(--text-secondary)]">
                    Gold Macro-F1: <strong>0,6862</strong> · Baseline Klasik
                  </p>
                </div>

                <div className="rounded-[10px] border border-[var(--border)] bg-[var(--surface-subtle)] px-4 py-3">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[13px] font-medium text-[var(--foreground)]">
                      IndoBERT (124,5M)
                    </span>
                    <Badge size="sm" tone="neutral" variant="outline">
                      Pembanding
                    </Badge>
                  </div>
                  <p className="mt-1 text-[12px] tabular-nums text-[var(--text-secondary)]">
                    Gold Macro-F1: <strong>0,6983</strong> · CV Silver 0,8579
                  </p>
                </div>

                <div className="rounded-[10px] border border-[var(--accent-border)] bg-[var(--accent-soft)] px-4 py-3">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[13px] font-medium text-[var(--foreground)]">
                      IndoBERTweet (110,6M)
                    </span>
                    <Badge size="sm" color="amber">
                      Model Utama
                    </Badge>
                  </div>
                  <p className="mt-1 text-[12px] tabular-nums text-[var(--text-secondary)]">
                    Gold Macro-F1: <strong>0,7430</strong> (p = 0,0104 vs LogReg)
                  </p>
                </div>
              </div>
            </section>
          )}

          {/* Prediction Result State */}
          {!isLoading && !error && result && (
            <div className="space-y-4">
              {/* Meta & View Switcher Strip */}
              <div
                className="editorial-card flex flex-col gap-3 px-5 py-3.5 md:flex-row md:items-center md:justify-between"
                role="status"
                aria-live="polite"
              >
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2 text-[13px] text-[var(--foreground)]">
                    <span className="font-medium">
                      Selesai dalam{" "}
                      <NumberTicker
                        key={`lat-${runId}`}
                        value={Math.round(result.latency_ms)}
                        className="tracking-normal text-inherit dark:text-inherit"
                      />{" "}
                      ms
                    </span>
                    <span className="text-[var(--text-muted)]">·</span>
                    <span className="text-[var(--text-secondary)]">{result.device}</span>
                    <span className="text-[var(--text-muted)]">·</span>
                    {result.disagreements.length > 0 ? (
                      <Badge size="sm" color="amber">
                        Beda prediksi pada {result.disagreements.length} aspek
                      </Badge>
                    ) : (
                      <Badge
                        size="sm"
                        tone="success"
                        icon={<HugeiconsIcon icon={Tick02Icon} size={12} strokeWidth={2} aria-hidden="true" />}
                      >
                        Ketiga model sepakat pada 6 aspek
                      </Badge>
                    )}
                  </div>

                  <p className="text-[12px] text-[var(--text-muted)]">
                    Netral berarti aspek tidak disebut pada ulasan.
                    {result.mojibake_fixed && (
                      <>
                        {" "}
                        Mojibake dipulihkan menjadi: "{result.cleaned_text}"
                      </>
                    )}
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-2.5">
                  <SegmentedControl
                    label="Mode tampilan hasil"
                    value={viewMode}
                    onValueChange={setViewMode}
                    options={[
                      {
                        value: "cards",
                        label: "3 Kartu Model",
                        accessory: (
                          <HugeiconsIcon icon={GridViewIcon} size={14} strokeWidth={1.75} aria-hidden="true" />
                        ),
                      },
                      {
                        value: "matrix",
                        label: "Matriks 6×3",
                        accessory: (
                          <HugeiconsIcon icon={GridTableIcon} size={14} strokeWidth={1.75} aria-hidden="true" />
                        ),
                      },
                    ]}
                  />
                  <CopyButton value={copyPayload} label="Salin ringkasan" />
                </div>
              </div>

              {viewMode === "cards" ? (
                <ModelCardsGrid
                  models={result.models}
                  disagreements={result.disagreements}
                  runId={runId}
                />
              ) : (
                <ComparisonMatrix
                  models={result.models}
                  disagreements={result.disagreements}
                />
              )}
            </div>
          )}

          {/* Session History */}
          {history.length > 0 && (
            <section
              className="editorial-card px-5 py-4"
              aria-label="Riwayat uji sesi ini"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <HugeiconsIcon
                    icon={Clock01Icon}
                    size={15}
                    strokeWidth={1.75}
                    className="text-[var(--text-muted)]"
                    aria-hidden="true"
                  />
                  <h2 className="text-[13px] font-medium text-[var(--foreground)]">
                    Riwayat uji sesi ini ({history.length})
                  </h2>
                </div>
                <span className="text-[12px] text-[var(--text-muted)]">
                  Klik untuk membuka kembali hasil
                </span>
              </div>

              <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
                {history.map((entry) => {
                  const primary =
                    entry.result.models.find((m) => m.is_primary) ?? entry.result.models[0];
                  const isCurrent = result?.cleaned_text === entry.result.cleaned_text;
                  return (
                    <button
                      key={entry.id}
                      type="button"
                      onClick={() => {
                        setText(entry.result.raw_text);
                        setResult(entry.result);
                        setError(null);
                        setRunId((n) => n + 1);
                      }}
                      className={
                        isCurrent
                          ? "flex flex-col justify-between rounded-[10px] border border-[var(--accent)] bg-[var(--accent-soft)] px-3.5 py-2.5 text-left transition-colors"
                          : "flex flex-col justify-between rounded-[10px] border border-[var(--border)] bg-[var(--surface-subtle)] px-3.5 py-2.5 text-left transition-colors hover:bg-[var(--surface-muted)]"
                      }
                    >
                      <p className="line-clamp-1 text-[13px] font-medium text-[var(--foreground)]">
                        "{entry.result.cleaned_text}"
                      </p>
                      <div className="mt-1.5 flex items-center justify-between text-[11px] tabular-nums text-[var(--text-muted)]">
                        <span>
                          {primary.mentioned_count}/6 aspek · {entry.result.disagreements.length} beda
                        </span>
                        <span>{entry.timestamp}</span>
                      </div>
                    </button>
                  );
                })}
              </div>
            </section>
          )}
        </main>

        {/* Footer */}
        <footer className="mt-8 border-t border-[var(--border)] pt-4 text-[12px] text-[var(--text-muted)]">
          Proyek Research Presentation I-Smile 2027 (Raihan Athallah).
        </footer>
      </div>
    </div>
  );
}
