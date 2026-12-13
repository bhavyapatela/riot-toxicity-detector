"use client";

import Image from "next/image";
import { motion } from "motion/react";

export function HeroHeader() {
  return (
    <header className="relative pt-6 pb-8 text-center">
      <div className="mb-6 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="relative h-8 w-8 overflow-hidden rounded-md border border-white/15 bg-black/40 shadow-[0_0_12px_rgba(255,70,85,0.25)]">
            <Image
              src="/assets/riot_logo.jpg"
              alt="Riot Logo"
              fill
              className="object-cover"
            />
          </div>
          <span className="text-xs font-semibold tracking-[0.22em] text-[#ece8e1]/70 uppercase">
            Riot Moderation Suite
          </span>
        </div>
        <span className="rounded-full border border-white/10 bg-white/[0.04] px-3 py-1 text-xs font-medium text-[#ece8e1]/70 backdrop-blur-md">
          TF-IDF + Logistic Regression
        </span>
      </div>

      <motion.div
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.45, ease: "easeOut" }}
      >
        <h1 className="text-4xl font-extrabold tracking-tight text-[#ece8e1] uppercase sm:text-5xl">
          Toxicity Detector
        </h1>
        <motion.div
          animate={{ width: [150, 250, 150], opacity: [0.6, 1, 0.6] }}
          transition={{ duration: 2, repeat: Infinity, ease: "easeInOut" }}
          className="mx-auto mt-3 mb-4 h-1 rounded-full bg-[#ff4655] shadow-[0_0_16px_rgba(255,70,85,0.65)]"
        />
        <p className="mx-auto max-w-xl text-sm text-[#ece8e1]/70">
          Real-time chat &amp; comment toxicity scoring, token-level attribution,
          and batch CSV moderation.
        </p>
      </motion.div>
    </header>
  );
}
