import { Badge } from "@/components/arc/badge/badge";
import { AspectIcon } from "@/components/AspectIcon";
import type { AspectKey, ModelPrediction, SentimentLabel } from "@/types";

function sentimentTone(label: SentimentLabel): "success" | "danger" | "neutral" {
  if (label === "positif") return "success";
  if (label === "negatif") return "danger";
  return "neutral";
}

export function ComparisonMatrix({
  models,
  disagreements,
}: {
  models: ModelPrediction[];
  disagreements: AspectKey[];
}) {
  const disagreeSet = new Set(disagreements);
  const aspects = models[0]?.aspects ?? [];

  return (
    <section
      className="editorial-card overflow-hidden"
      aria-label="Matriks perbandingan 6 aspek kali 3 model"
    >
      <div className="overflow-x-auto">
        <table className="w-full min-w-[680px] border-collapse text-left">
          <thead>
            <tr className="border-b border-[var(--border)] bg-[var(--surface-subtle)]">
              <th
                scope="col"
                className="w-[180px] px-5 py-3.5 text-[13px] font-medium text-[var(--text-secondary)]"
              >
                Aspek Produk
              </th>
              {models.map((m) => (
                <th
                  key={m.id}
                  scope="col"
                  className={
                    m.is_primary
                      ? "bg-[var(--accent-soft)] px-5 py-3.5 text-[13px] font-medium text-[var(--foreground)]"
                      : "px-5 py-3.5 text-[13px] font-medium text-[var(--foreground)]"
                  }
                >
                  <div className="flex items-center gap-2">
                    <span>{m.name}</span>
                    <Badge
                      size="sm"
                      color={m.is_primary ? "amber" : undefined}
                      tone={m.is_primary ? undefined : "neutral"}
                      variant={m.is_primary ? "soft" : "outline"}
                    >
                      {m.role}
                    </Badge>
                  </div>
                  <div className="mt-0.5 text-[11px] font-normal text-[var(--text-muted)]">
                    Gold Macro-F1 {m.gold_macro_f1}
                  </div>
                </th>
              ))}
            </tr>
          </thead>

          <tbody className="divide-y divide-[var(--border)]">
            {aspects.map((asp, rowIdx) => {
              const isDisagreed = disagreeSet.has(asp.key);
              return (
                <tr
                  key={asp.key}
                  className={
                    isDisagreed
                      ? "bg-[color-mix(in_oklab,var(--accent-soft)_45%,transparent)]"
                      : ""
                  }
                >
                  <th scope="row" className="px-5 py-4 align-middle font-normal">
                    <div className="flex items-center gap-2.5">
                      <AspectIcon
                        aspect={asp.key}
                        size={16}
                        className="shrink-0 text-[var(--text-muted)]"
                      />
                      <div>
                        <div className="text-[14px] font-medium text-[var(--foreground)]">
                          {asp.label}
                        </div>
                        {isDisagreed && (
                          <div className="mt-0.5 text-[11px] font-medium text-[var(--link-accent)]">
                            Beda antar model
                          </div>
                        )}
                      </div>
                    </div>
                  </th>

                  {models.map((m) => {
                    const cell = m.aspects[rowIdx];
                    return (
                      <td
                        key={`${m.id}-${asp.key}`}
                        className={
                          m.is_primary
                            ? "bg-[color-mix(in_oklab,var(--accent-soft)_35%,transparent)] px-5 py-4 align-middle"
                            : "px-5 py-4 align-middle"
                        }
                      >
                        <div className="flex items-center justify-between gap-2">
                          <Badge size="sm" tone={sentimentTone(cell.prediction)}>
                            {cell.prediction_label}
                          </Badge>
                          <span className="text-[13px] font-medium tabular-nums text-[var(--foreground)]">
                            {cell.confidence.toFixed(1)}%
                          </span>
                        </div>
                        <div className="mt-2 flex h-1.5 w-full overflow-hidden rounded-full bg-[var(--surface-muted)]">
                          {cell.probs.positif > 0.2 && (
                            <div
                              className="h-full bg-[var(--success)]"
                              style={{ width: `${cell.probs.positif}%` }}
                            />
                          )}
                          {cell.probs.negatif > 0.2 && (
                            <div
                              className="h-full bg-[var(--danger)]"
                              style={{ width: `${cell.probs.negatif}%` }}
                            />
                          )}
                          {cell.probs.netral > 0.2 && (
                            <div
                              className="h-full bg-[var(--neutral-bar)]"
                              style={{ width: `${cell.probs.netral}%` }}
                            />
                          )}
                        </div>
                        <div className="mt-1 text-[11px] tabular-nums text-[var(--text-muted)]">
                          +{cell.probs.positif.toFixed(0)}% / -{cell.probs.negatif.toFixed(0)}% / ={cell.probs.netral.toFixed(0)}%
                        </div>
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
