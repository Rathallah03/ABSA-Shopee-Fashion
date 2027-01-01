import { HugeiconsIcon } from "@hugeicons/react";
import {
  Award01Icon,
  FeatherIcon,
  Layers01Icon,
  PaintBoardIcon,
  RulerIcon,
  TShirtIcon,
} from "@hugeicons/core-free-icons";
import type { AspectKey } from "@/types";

const ASPECT_ICON_MAP = {
  kualitas: Award01Icon,
  bahan: TShirtIcon,
  ukuran: RulerIcon,
  desain: Layers01Icon,
  warna: PaintBoardIcon,
  kenyamanan: FeatherIcon,
} as const;

export function AspectIcon({
  aspect,
  size = 16,
  className,
}: {
  aspect: AspectKey;
  size?: number;
  className?: string;
}) {
  return (
    <HugeiconsIcon
      icon={ASPECT_ICON_MAP[aspect]}
      size={size}
      strokeWidth={1.75}
      className={className}
      aria-hidden="true"
    />
  );
}
