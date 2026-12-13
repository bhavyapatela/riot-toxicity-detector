"use client";

import { motion } from "motion/react";
import { Card, CardContent } from "@/components/ui/card";

interface MetricGridProps {
  score: number | null;
  label: string | null;
  action: string | null;
  confidence: number | null;
  color: string | null;
}

export function MetricGrid({
  score,
  label,
  action,
  confidence,
  color,
}: MetricGridProps) {
  const accent = color || "#ece8e1";
  const items = [
    {
      title: "Toxicity Score",
      value: score !== null ? `${score} / 10` : "—",
      accent,
    },
    {
      title: "Classification",
      value: label || "—",
      accent,
    },
    {
      title: "Recommended Action",
      value: action || "—",
      accent: "#ece8e1",
    },
    {
      title: "Model Confidence",
      value: confidence !== null ? `${Math.round(confidence * 100)}%` : "—",
      accent: "#ece8e1",
    },
  ];

  return (
    <div className="mb-8 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
      {items.map((item, idx) => (
        <motion.div
          key={item.title}
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.3, delay: idx * 0.05 }}
        >
          <Card className="border-white/10 bg-[#0f1923]/70 backdrop-blur-xl transition-colors hover:border-white/20">
            <CardContent className="p-5">
              <p className="text-xs font-semibold tracking-wider text-[#ece8e1]/55 uppercase">
                {item.title}
              </p>
              <p
                className="mt-2 text-2xl font-bold tracking-tight"
                style={{ color: item.accent }}
              >
                {item.value}
              </p>
            </CardContent>
          </Card>
        </motion.div>
      ))}
    </div>
  );
}
