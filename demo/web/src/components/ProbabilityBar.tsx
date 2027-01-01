import type { AspectPrediction } from "@/types";

export function StackedProbabilityBar({ aspect }: { aspect: AspectPrediction }) {
  const { positif, negatif, netral } = aspect.probs;

  return (
    <div className="space-y-1.5">
      <div
        className="flex h-2 w-full overflow-hidden rounded-full bg-[var(--surface-muted)]"
        role="img"
        aria-label={`Distribusi probabilitas ${aspect.label}: Positif ${positif.toFixed(1)}%, Negatif ${negatif.toFixed(1)}%, Netral ${netral.toFixed(1)}%`}
      >
        {positif > 0.2 && (
          <div
            className="h-full bg-[var(--success)] transition-[width] duration-300"
            style={{ width: `${positif}%` }}
            title={`Positif ${positif.toFixed(1)}%`}
          />
        )}
        {negatif > 0.2 && (
          <div
            className="h-full bg-[var(--danger)] transition-[width] duration-300"
            style={{ width: `${negatif}%` }}
            title={`Negatif ${negatif.toFixed(1)}%`}
          />
        )}
        {netral > 0.2 && (
          <div
            className="h-full bg-[var(--neutral-bar)] transition-[width] duration-300"
            style={{ width: `${netral}%` }}
            title={`Netral ${netral.toFixed(1)}%`}
          />
        )}
      </div>

      <div className="flex items-center justify-between text-[11px] tabular-nums text-[var(--text-muted)]">
        <span className={aspect.prediction === "positif" ? "font-medium text-[var(--success-ink)]" : ""}>
          Pos {positif.toFixed(1)}%
        </span>
        <span className={aspect.prediction === "negatif" ? "font-medium text-[var(--danger-ink)]" : ""}>
          Neg {negatif.toFixed(1)}%
        </span>
        <span className={aspect.prediction === "netral" ? "font-medium text-[var(--text-secondary)]" : ""}>
          Net {netral.toFixed(1)}%
        </span>
      </div>
    </div>
  );
}
