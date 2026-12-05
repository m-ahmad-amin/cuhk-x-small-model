import { useEffect, useRef } from "react";
import { ArrowRight, ArrowUpRight } from "lucide-react";
import type { AnalysisResult, SampleItem } from "../types";

interface HomePageProps {
  samples: SampleItem[];
  selectedModel: string;
  onOpenDemo: (mode?: "upload" | "webcam" | "samples") => void;
  onResultReady: (res: AnalysisResult) => void;
}

const TOTAL_FRAMES = 60;
const POSE_FRAMES = Array.from(
  { length: TOTAL_FRAMES },
  (_, i) => `/hero-frames/frame_${String(i).padStart(3, "0")}.webp`
);

function drawCover(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement,
  cw: number,
  ch: number
) {
  const iw = img.naturalWidth || 1;
  const ih = img.naturalHeight || 1;
  if (cw < 768) {
    const targetH = ch * 0.62;
    const ratio = targetH / ih;
    const dw = iw * ratio;
    const dh = ih * ratio;
    const dx = (cw - dw) * 0.52;
    const dy = ch - dh;
    ctx.drawImage(img, dx, dy, dw, dh);
    return;
  }
  const baseRatio = Math.max(cw / iw, ch / ih);
  const dw = iw * baseRatio;
  const dh = ih * baseRatio;
  const dx = (cw - dw) * 0.54;
  const dy = (ch - dh) * 0.14;
  ctx.drawImage(img, dx, dy, dw, dh);
}

export function HomePage({ onOpenDemo }: HomePageProps) {
  const trackRef = useRef<HTMLElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const images: HTMLImageElement[] = POSE_FRAMES.map((src) => {
      const img = new Image();
      img.src = src;
      return img;
    });

    let currentProgress = 0;
    let rafId = 0;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    const resizeCanvas = () => {
      const parent = canvas.parentElement;
      if (!parent) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = parent.clientWidth;
      const h = parent.clientHeight;
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
    };

    const renderFrame = (progress: number) => {
      resizeCanvas();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cw = canvas.width / dpr;
      const ch = canvas.height / dpr;

      ctx.save();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = "#7fb4cb";
      ctx.fillRect(0, 0, cw, ch);

      const clamped = Math.min(Math.max(progress, 0), 1);
      const targetIdx = Math.round(clamped * (images.length - 1));
      let frameImg = images[targetIdx];
      if (!frameImg || !frameImg.complete || frameImg.naturalWidth === 0) {
        frameImg = images.find((img) => img.complete && img.naturalWidth > 0) ?? frameImg;
      }
      if (frameImg && frameImg.complete && frameImg.naturalWidth > 0) {
        drawCover(ctx, frameImg, cw, ch);
      }
      ctx.restore();
    };

    const tick = () => {
      const track = trackRef.current;
      let target = 0;
      if (track && !reduced) {
        const rect = track.getBoundingClientRect();
        const scrollable = Math.max(track.offsetHeight - window.innerHeight * 0.85, 1);
        target = Math.min(Math.max(-rect.top / scrollable, 0), 1);
      }

      currentProgress += (target - currentProgress) * 0.18;
      renderFrame(currentProgress);

      if (Math.abs(target - currentProgress) > 0.001) {
        rafId = window.requestAnimationFrame(tick);
      } else {
        rafId = 0;
      }
    };

    const scheduleTick = () => {
      if (!rafId) {
        rafId = window.requestAnimationFrame(tick);
      }
    };

    images.forEach((img) => {
      img.onload = () => renderFrame(currentProgress);
    });
    renderFrame(0);

    window.addEventListener("scroll", scheduleTick, { passive: true });
    window.addEventListener("resize", scheduleTick, { passive: true });
    return () => {
      window.removeEventListener("scroll", scheduleTick);
      window.removeEventListener("resize", scheduleTick);
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, []);

  return (
    <div className="bg-white">
      <section ref={trackRef} className="relative h-[165vh] w-full bg-[#7fb4cb]">
        <div className="sticky top-0 h-screen min-h-[580px] w-full overflow-hidden bg-[#7fb4cb]">
          <div className="relative mx-auto h-full max-w-6xl px-4 sm:px-6">
            <canvas
              ref={canvasRef}
              className="pointer-events-none absolute inset-0 h-full w-full"
            />
            <div className="pointer-events-none absolute inset-y-0 left-0 w-16 bg-gradient-to-r from-[#7fb4cb] to-transparent sm:w-40" />
            <div className="pointer-events-none absolute inset-y-0 right-0 w-16 bg-gradient-to-l from-[#7fb4cb] to-transparent sm:w-40" />
            <div className="pointer-events-none absolute inset-x-0 bottom-0 h-48 bg-gradient-to-t from-[#7fb4cb]/90 via-[#7fb4cb]/45 to-transparent lg:hidden" />

            <div className="relative z-10 grid h-full grid-cols-1 justify-between gap-4 pt-28 pb-8 sm:gap-8 sm:pb-10 lg:grid-cols-12 lg:py-14 lg:pt-28">
              <div className="flex flex-col justify-between lg:col-span-5">
                <div className="pt-10 sm:pt-6">
                  <h1 className="text-3xl font-semibold tracking-tight text-slate-900 sm:text-5xl lg:leading-[1.08]">
                    Daily Care,
                    <span className="block">Completely Private.</span>
                  </h1>

                  <div className="mt-5 flex flex-wrap items-center gap-3 sm:mt-7">
                    <button
                      type="button"
                      onClick={() => onOpenDemo("upload")}
                      className="rounded-lg bg-slate-900 px-5 py-2.5 text-sm font-medium text-white shadow-sm transition hover:bg-slate-800"
                    >
                      Get Started
                    </button>
                    <a
                      href="#how-it-works"
                      className="rounded-lg bg-white/60 px-5 py-2.5 text-sm font-medium text-slate-900 backdrop-blur-sm transition hover:bg-white/80"
                    >
                      How It Works
                    </a>
                  </div>
                </div>

                <div className="mt-10 max-w-xs space-y-3 sm:mt-16">
                  {(
                    [
                      ["Upload a Clip", "upload"],
                      ["5s Webcam Test", "webcam"],
                      ["Sample Dataset Clips", "samples"],
                    ] as const
                  ).map(([label, mode]) => (
                    <button
                      key={mode}
                      type="button"
                      onClick={() => onOpenDemo(mode)}
                      className="group flex w-full items-center justify-between border-b border-slate-900/25 pb-2 text-left text-sm font-medium text-slate-900 transition hover:border-slate-900"
                    >
                      <span>{label}</span>
                      <ArrowUpRight className="h-4 w-4 opacity-75 transition group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:opacity-100" />
                    </button>
                  ))}
                </div>
              </div>

              <div className="hidden flex-col items-start justify-start pt-2 sm:flex sm:pt-6 lg:col-span-4 lg:col-start-9 lg:items-end">
                <div className="max-w-xs text-left">
                  <p className="text-sm leading-relaxed text-slate-800">
                    Recognize 40 everyday actions, from drinking water and taking medicine to gentle
                    stretching, using depth silhouettes only.
                  </p>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      <section id="how-it-works" className="mx-auto max-w-6xl px-4 py-24 sm:px-6">
        <div className="grid gap-12 lg:grid-cols-12">
          <div className="lg:col-span-4">
            <h2 className="text-3xl font-semibold tracking-tight text-slate-900">
              Built for care, not surveillance.
            </h2>
            <p className="mt-4 text-base leading-relaxed text-slate-600">
              Monitor daily routines and safety without storing faces, clothing, or normal camera
              video.
            </p>
          </div>

          <div className="divide-y divide-slate-200 border-t border-b border-slate-200 lg:col-span-7 lg:col-start-6">
            {[
              {
                title: "Elderly & Assisted Living",
                desc: "Detect hydration, meals, and medication routines while flagging prolonged lying-down events.",
              },
              {
                title: "Home Rehab & Mobility",
                desc: "Track posture transitions and exercises like stretching and squats with exportable CSV logs.",
              },
              {
                title: "Runs Locally Under 40 MB",
                desc: "Compact 3D CNN processes depth silhouettes on modest hardware with zero RGB stored.",
              },
            ].map((item) => (
              <div key={item.title} className="py-6">
                <h3 className="text-lg font-medium text-slate-900">{item.title}</h3>
                <p className="mt-1.5 text-sm leading-relaxed text-slate-600">{item.desc}</p>
              </div>
            ))}
          </div>
        </div>

        <div className="mt-16 flex flex-col items-start justify-between gap-6 rounded-2xl bg-[#7fb4cb]/20 px-6 py-8 sm:mt-20 sm:flex-row sm:items-center sm:px-8 sm:py-10">
          <div>
            <h3 className="text-xl font-semibold tracking-tight text-slate-900 sm:text-2xl">
              Try it with your own clip.
            </h3>
            <p className="mt-1 text-sm text-slate-600">
              Upload an .mp4 or .npy clip, run a 5-second webcam test, or pick a dataset sample.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onOpenDemo("upload")}
            className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-slate-900 px-5 py-3 text-sm font-medium text-white transition hover:bg-slate-800 sm:w-auto"
          >
            Open Live Demo
            <ArrowRight className="h-4 w-4" />
          </button>
        </div>
      </section>
    </div>
  );
}
