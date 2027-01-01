export type SentimentLabel = "positif" | "negatif" | "netral";

export type AspectKey =
  | "kualitas"
  | "bahan"
  | "ukuran"
  | "desain"
  | "warna"
  | "kenyamanan";

export interface AspectPrediction {
  key: AspectKey;
  label: string;
  prediction: SentimentLabel;
  prediction_label: string;
  confidence: number;
  probs: {
    positif: number;
    negatif: number;
    netral: number;
  };
}

export interface ModelPrediction {
  id: "indoberttweet" | "indobert" | "logreg";
  name: string;
  params: string;
  role: string;
  is_primary: boolean;
  gold_macro_f1: string;
  subtitle: string;
  mentioned_count: number;
  aspects: AspectPrediction[];
}

export interface PredictResponse {
  raw_text: string;
  cleaned_text: string;
  mojibake_fixed: boolean;
  latency_ms: number;
  device: string;
  disagreements: AspectKey[];
  models: ModelPrediction[];
}

export interface PresetItem {
  id: string;
  tag: string;
  description: string;
  text: string;
}

export interface HealthResponse {
  status: string;
  offline: boolean;
  device: string;
  cuda: boolean;
  aspects: { key: AspectKey; label: string }[];
  presets: PresetItem[];
}

export interface HistoryEntry {
  id: string;
  timestamp: string;
  result: PredictResponse;
}
