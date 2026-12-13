export interface TokenContribution {
  token: string;
  weight: number;
}

export interface PredictResponse {
  text: string;
  probability: number;
  toxicity_score: number;
  is_toxic: boolean;
  label: "SAFE" | "WARNING" | "TOXIC" | "HIGHLY TOXIC";
  color: string;
  action: string;
  suggestion: string;
  confidence: number;
  tokens: {
    positive: TokenContribution[];
    negative: TokenContribution[];
  };
}

export interface BatchRow {
  comment_text: string;
  probability: number;
  toxicity_score: number;
  is_toxic: boolean;
  label: string;
  action: string;
  color: string;
}

export interface BatchResponse {
  count: number;
  results: BatchRow[];
}

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export async function predictText(
  text: string,
  threshold: number
): Promise<PredictResponse> {
  const res = await fetch(`${API_BASE}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, threshold }),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Prediction failed");
  }
  return res.json();
}

export async function predictBatchCsv(
  file: File,
  threshold: number
): Promise<BatchResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(
    `${API_BASE}/predict/batch?threshold=${encodeURIComponent(threshold)}`,
    {
      method: "POST",
      body: formData,
    }
  );

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Batch prediction failed");
  }
  return res.json();
}
