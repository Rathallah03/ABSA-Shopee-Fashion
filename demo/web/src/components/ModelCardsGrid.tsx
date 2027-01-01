import { Badge } from "@/components/arc/badge/badge";
import { NumberTicker } from "@/components/ui/number-ticker";
import { AspectIcon } from "@/components/AspectIcon";
import { StackedProbabilityBar } from "@/components/ProbabilityBar";
import type { AspectKey, ModelPrediction, SentimentLabel } from "@/types";

function sentimentTone(label: SentimentLabel): "success" | "danger" | "neutral" {
  if (label === "positif") return "success";
  if (label === "negatif") return "danger";
  return "neutral";
}

export function ModelCardsGrid({
  models,
  disagreements,
  runId,
}: {
  models: ModelPrediction[];
  disagreements: AspectKey[];
  runId: number;
}) {
  const disagreeSet = new Set(disagreements);

  return (
    <section
      className="grid grid-cols-1 gap-4 md:grid-cols-3"
      aria-label="Perbandingan hasil 3 model ensemble"
    >
      {models.map((model) => (
        <article
          key={model.id}
          className={
            model.is_primary
              ? "editorial-card-primary flex flex-col overflow-hidden"
              : "editorial-card flex flex-col overflow-hidden"
          }
          aria-label={`Hasil prediksi ${model.name}`}
        >
          <div
            className={
              model.is_primary
                ? "border-b border-[var(--accent-border)] bg-[var(--accent-soft)] px-5 py-4"
                : "border-b border-[var(--border)] bg-[var(--surface-subtle)] px-5 py-4"
            }
          >
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <h2 className="font-display text-[20px] font-medium leading-tight text-[var(--foreground)]">
                  {model.name}{" "}
                  <span className="font-sans text-[13px] font-normal text-[var(--text-muted)]">
                    ({model.params})
                  </span>
                </h2>
              </div>
              <Badge
                size="sm"
                color={model.is_primary ? "amber" : undefined}
                tone={model.is_primary ? undefined : "neutral"}
                variant={model.is_primary ? "soft" : "outline"}
              >
                {model.role}
              </Badge>
            </div>

            <p className="mt-1.5 text-[12px] leading-snug text-[var(--text-secondary)]">
              {model.subtitle}
            </p>

            <div className="mt-3 flex items-center justify-between text-[12px] text-[var(--text-secondary)]">
              <span>Aspek terdeteksi (non-netral)</span>
              <span className="font-medium tabular-nums text-[var(--foreground)]">
                {model.mentioned_count} dari 6
              </span>
            </div>
          </div>

          <div className="divide-y divide-[var(--border)] px-5">
            {model.aspects.map((asp) => {
              const isDisagreed = disagreeSet.has(asp.key);
              return (
                <div
                  key={asp.key}
                  className={
                    isDisagreed
                      ? "-mx-5 bg-[color-mix(in_oklab,var(--accent-soft)_55%,transparent)] px-5 py-3.5"
                      : "py-3.5"
                  }
                >
                  <div className="mb-2 flex items-center justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-2">
                      <AspectIcon
                        aspect={asp.key}
                        size={15}
                        className="shrink-0 text-[var(--text-muted)]"
                      />
                      <span className="text-[14px] font-medium text-[var(--foreground)]">
                        {asp.label}
                      </span>
                      {isDisagreed && (
                        <span
                          className="rounded px-1.5 py-0.5 text-[10px] font-medium text-[var(--link-accent)] bg-[var(--accent-soft)] border border-[var(--accent-border)]"
                          title="Prediksi berbeda antar model pada aspek ini"
                        >
                          Beda
                        </span>
                      )}
                    </div>

                    <div className="flex shrink-0 items-center gap-2">
                      <Badge size="sm" tone={sentimentTone(asp.prediction)}>
                        {asp.prediction_label}
                      </Badge>
                      <span className="min-w-[44px] text-right text-[13px] font-medium tabular-nums text-[var(--foreground)]">
                        <NumberTicker
                          key={`${runId}-${model.id}-${asp.key}`}
                          value={asp.confidence}
                          decimalPlaces={1}
                          className="tracking-normal text-inherit dark:text-inherit"
                        />
                        %
                      </span>
                    </div>
                  </div>

                  <StackedProbabilityBar aspect={asp} />
                </div>
              );
            })}
          </div>
        </article>
      ))}
    </section>
  );
}
