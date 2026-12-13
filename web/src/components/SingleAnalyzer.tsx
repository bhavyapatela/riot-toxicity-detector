"use client";

import { useState } from "react";
import { motion, AnimatePresence } from "motion/react";
import { AlertCircle, ShieldAlert, ShieldCheck } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Textarea } from "@/components/ui/textarea";
import { Slider } from "@/components/ui/slider";
import { Badge } from "@/components/ui/badge";
import { Progress } from "@/components/ui/progress";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { predictText, PredictResponse } from "@/lib/api";

const SAMPLE_COMMENTS = [
  "gg well played everyone, great teamwork!",
  "You are an idiot, uninstall the game right now.",
  "Stop feeding or I will report you.",
  "Nice shot! Keep it up.",
];

interface SingleAnalyzerProps {
  threshold: number;
  onThresholdChange: (val: number) => void;
  onResult: (res: PredictResponse | null) => void;
}

export function SingleAnalyzer({
  threshold,
  onThresholdChange,
  onResult,
}: SingleAnalyzerProps) {
  const [text, setText] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);

  async function handleRun(inputText?: string) {
    const target = (inputText ?? text).trim();
    if (!target) {
      setError("Please enter a comment to analyze.");
      return;
    }

    setLoading(true);
    setError(null);
    try {
      const data = await predictText(target, threshold);
      setResult(data);
      onResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to run detection");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      <Card className="border-white/10 bg-[#0f1923]/75 backdrop-blur-xl">
        <CardHeader className="pb-3">
          <CardTitle className="text-base font-semibold text-[#ece8e1]">
            Analyze Comment
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-5">
          <Textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Paste a chat message or comment to evaluate toxicity..."
            className="min-h-[120px] resize-y border-white/15 bg-[#060a0e]/80 text-[#ece8e1] placeholder:text-[#ece8e1]/40 focus-visible:ring-[#ff4655]"
          />

          <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex-1 space-y-2 sm:max-w-xs">
              <div className="flex items-center justify-between text-xs text-[#ece8e1]/75">
                <span>Decision Threshold</span>
                <span className="font-mono font-semibold text-[#ff4655]">
                  {threshold.toFixed(2)}
                </span>
              </div>
              <Slider
                value={[threshold]}
                min={0.1}
                max={0.9}
                step={0.05}
                onValueChange={(vals) => onThresholdChange(vals[0])}
                className="cursor-pointer"
              />
            </div>

            <Button
              onClick={() => handleRun()}
              disabled={loading}
              className="bg-[#ff4655] font-semibold text-white shadow-[0_0_20px_rgba(255,70,85,0.35)] hover:bg-[#ff4655]/90"
            >
              {loading ? "Analyzing..." : "Run Detection"}
            </Button>
          </div>

          <div className="space-y-2 pt-1">
            <p className="text-xs font-medium text-[#ece8e1]/55">
              Quick Samples
            </p>
            <div className="flex flex-wrap gap-2">
              {SAMPLE_COMMENTS.map((sample) => (
                <button
                  key={sample}
                  type="button"
                  onClick={() => {
                    setText(sample);
                    handleRun(sample);
                  }}
                  className="rounded-lg border border-white/10 bg-white/[0.03] px-3 py-1.5 text-left text-xs text-[#ece8e1]/80 transition hover:border-[#ff4655]/50 hover:bg-white/[0.07]"
                >
                  {sample}
                </button>
              ))}
            </div>
          </div>

          {error && (
            <Alert variant="destructive" className="border-red-500/40 bg-red-950/40">
              <AlertCircle className="h-4 w-4" />
              <AlertTitle>Error</AlertTitle>
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          )}
        </CardContent>
      </Card>

      <AnimatePresence mode="wait">
        {result && (
          <motion.div
            key={result.text + result.probability}
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            transition={{ duration: 0.25 }}
          >
            <Card className="border-white/10 bg-[#0f1923]/80 backdrop-blur-xl">
              <CardContent className="space-y-5 p-6">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-3">
                    {result.is_toxic ? (
                      <ShieldAlert
                        className="h-6 w-6"
                        style={{ color: result.color }}
                      />
                    ) : (
                      <ShieldCheck
                        className="h-6 w-6"
                        style={{ color: result.color }}
                      />
                    )}
                    <div>
                      <p className="text-xs text-[#ece8e1]/60 uppercase">
                        Verdict
                      </p>
                      <p
                        className="text-lg font-bold"
                        style={{ color: result.color }}
                      >
                        {result.label} — {result.action}
                      </p>
                    </div>
                  </div>
                  <Badge
                    variant="outline"
                    className="border-white/15 bg-white/5 px-3 py-1 font-mono text-xs text-[#ece8e1]"
                  >
                    p = {(result.probability * 100).toFixed(1)}%
                  </Badge>
                </div>

                <div className="space-y-1.5">
                  <div className="flex justify-between text-xs text-[#ece8e1]/65">
                    <span>Toxicity Probability</span>
                    <span>{Math.round(result.probability * 100)}%</span>
                  </div>
                  <Progress
                    value={result.probability * 100}
                    className="h-2 bg-white/10"
                  />
                </div>

                <Alert className="border-white/10 bg-[#060a0e]/70 text-[#ece8e1]">
                  <AlertTitle className="text-xs font-semibold uppercase tracking-wider text-[#ece8e1]/70">
                    Moderation Guidance
                  </AlertTitle>
                  <AlertDescription className="text-sm text-[#ece8e1]/90">
                    {result.suggestion}
                  </AlertDescription>
                </Alert>

                {(result.tokens.positive.length > 0 ||
                  result.tokens.negative.length > 0) && (
                  <div className="grid gap-4 pt-1 sm:grid-cols-2">
                    <div className="space-y-2">
                      <p className="text-xs font-semibold tracking-wider text-red-400 uppercase">
                        Toxic Drivers
                      </p>
                      <div className="flex flex-wrap gap-1.5">
                        {result.tokens.positive.length > 0 ? (
                          result.tokens.positive.map((t) => (
                            <Badge
                              key={t.token}
                              variant="outline"
                              className="border-red-500/30 bg-red-500/10 font-mono text-xs text-red-300"
                            >
                              {t.token} (+{t.weight.toFixed(2)})
                            </Badge>
                          ))
                        ) : (
                          <span className="text-xs text-[#ece8e1]/45">
                            None detected
                          </span>
                        )}
                      </div>
                    </div>

                    <div className="space-y-2">
                      <p className="text-xs font-semibold tracking-wider text-emerald-400 uppercase">
                        Safe Drivers
                      </p>
                      <div className="flex flex-wrap gap-1.5">
                        {result.tokens.negative.length > 0 ? (
                          result.tokens.negative.map((t) => (
                            <Badge
                              key={t.token}
                              variant="outline"
                              className="border-emerald-500/30 bg-emerald-500/10 font-mono text-xs text-emerald-300"
                            >
                              {t.token} ({t.weight.toFixed(2)})
                            </Badge>
                          ))
                        ) : (
                          <span className="text-xs text-[#ece8e1]/45">
                            None detected
                          </span>
                        )}
                      </div>
                    </div>
                  </div>
                )}
              </CardContent>
            </Card>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
