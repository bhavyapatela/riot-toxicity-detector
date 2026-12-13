"use client";

import { useState } from "react";
import { Download, Upload, AlertCircle } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Badge } from "@/components/ui/badge";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { BatchRow, predictBatchCsv } from "@/lib/api";

interface BatchAnalyzerProps {
  threshold: number;
}

export function BatchAnalyzer({ threshold }: BatchAnalyzerProps) {
  const [file, setFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [rows, setRows] = useState<BatchRow[]>([]);

  async function handleUpload() {
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const data = await predictBatchCsv(file, threshold);
      setRows(data.results);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Batch scoring failed");
    } finally {
      setLoading(false);
    }
  }

  function handleDownloadCsv() {
    if (rows.length === 0) return;
    const header = "comment_text,probability,toxicity_score,is_toxic,label,action";
    const lines = rows.map((r) => {
      const escaped = `"${r.comment_text.replace(/"/g, '""')}"`;
      return `${escaped},${r.probability},${r.toxicity_score},${r.is_toxic},${r.label},${r.action}`;
    });
    const blob = new Blob([[header, ...lines].join("\n")], {
      type: "text/csv;charset=utf-8;",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "toxicity_predictions.csv";
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <Card className="border-white/10 bg-[#0f1923]/75 backdrop-blur-xl">
      <CardHeader className="pb-3">
        <CardTitle className="text-base font-semibold text-[#ece8e1]">
          Batch CSV Scoring
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-5">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
          <input
            type="file"
            accept=".csv"
            onChange={(e) => setFile(e.target.files?.[0] || null)}
            className="block w-full text-xs text-[#ece8e1]/75 file:mr-4 file:rounded-md file:border-0 file:bg-white/10 file:px-4 file:py-2 file:text-xs file:font-semibold file:text-[#ece8e1] hover:file:bg-white/20"
          />
          <Button
            onClick={handleUpload}
            disabled={!file || loading}
            className="bg-[#ff4655] font-semibold text-white hover:bg-[#ff4655]/90"
          >
            <Upload className="mr-2 h-4 w-4" />
            {loading ? "Scoring..." : "Score CSV"}
          </Button>
        </div>

        <p className="text-xs text-[#ece8e1]/55">
          Required column: <code className="text-[#ece8e1]/85">comment_text</code>
        </p>

        {error && (
          <Alert variant="destructive" className="border-red-500/40 bg-red-950/40">
            <AlertCircle className="h-4 w-4" />
            <AlertTitle>Error</AlertTitle>
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}

        {rows.length > 0 && (
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <p className="text-xs text-[#ece8e1]/70">
                Scored {rows.length} comments
              </p>
              <Button
                variant="outline"
                size="sm"
                onClick={handleDownloadCsv}
                className="border-white/15 bg-white/5 text-xs text-[#ece8e1] hover:bg-white/10"
              >
                <Download className="mr-2 h-3.5 w-3.5" />
                Export CSV
              </Button>
            </div>

            <div className="max-h-[380px] overflow-auto rounded-lg border border-white/10">
              <Table>
                <TableHeader>
                  <TableRow className="border-white/10 hover:bg-transparent">
                    <TableHead className="text-[#ece8e1]/70">Comment</TableHead>
                    <TableHead className="text-[#ece8e1]/70">Score</TableHead>
                    <TableHead className="text-[#ece8e1]/70">Label</TableHead>
                    <TableHead className="text-[#ece8e1]/70">Action</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {rows.slice(0, 100).map((row, idx) => (
                    <TableRow key={idx} className="border-white/10">
                      <TableCell className="max-w-md truncate text-xs text-[#ece8e1]/90">
                        {row.comment_text}
                      </TableCell>
                      <TableCell className="font-mono text-xs text-[#ece8e1]">
                        {row.toxicity_score}/10
                      </TableCell>
                      <TableCell>
                        <Badge
                          variant="outline"
                          style={{
                            borderColor: `${row.color}55`,
                            color: row.color,
                          }}
                          className="text-[11px]"
                        >
                          {row.label}
                        </Badge>
                      </TableCell>
                      <TableCell className="text-xs text-[#ece8e1]/75">
                        {row.action}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
