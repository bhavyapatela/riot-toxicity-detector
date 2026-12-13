"use client";

import { useState } from "react";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { HeroHeader } from "@/components/HeroHeader";
import { MetricGrid } from "@/components/MetricGrid";
import { SingleAnalyzer } from "@/components/SingleAnalyzer";
import { BatchAnalyzer } from "@/components/BatchAnalyzer";
import { PredictResponse } from "@/lib/api";

export default function Home() {
  const [threshold, setThreshold] = useState(0.5);
  const [latestResult, setLatestResult] = useState<PredictResponse | null>(null);

  return (
    <div
      className="min-h-screen bg-cover bg-fixed bg-center"
      style={{
        backgroundImage:
          "linear-gradient(180deg, rgba(6,10,14,0.86), rgba(6,10,14,0.96)), url('/assets/splash.jpg')",
      }}
    >
      <main className="mx-auto max-w-6xl px-4 pb-16 sm:px-6 lg:px-8">
        <HeroHeader />

        <MetricGrid
          score={latestResult?.toxicity_score ?? null}
          label={latestResult?.label ?? null}
          action={latestResult?.action ?? null}
          confidence={latestResult?.confidence ?? null}
          color={latestResult?.color ?? null}
        />

        <Tabs defaultValue="single" className="space-y-6">
          <TabsList className="border border-white/10 bg-[#0f1923]/80 p-1 backdrop-blur-md">
            <TabsTrigger
              value="single"
              className="data-[state=active]:bg-[#ff4655] data-[state=active]:text-white"
            >
              Single Comment
            </TabsTrigger>
            <TabsTrigger
              value="batch"
              className="data-[state=active]:bg-[#ff4655] data-[state=active]:text-white"
            >
              Batch CSV
            </TabsTrigger>
          </TabsList>

          <TabsContent value="single">
            <SingleAnalyzer
              threshold={threshold}
              onThresholdChange={setThreshold}
              onResult={setLatestResult}
            />
          </TabsContent>

          <TabsContent value="batch">
            <BatchAnalyzer threshold={threshold} />
          </TabsContent>
        </Tabs>
      </main>
    </div>
  );
}
