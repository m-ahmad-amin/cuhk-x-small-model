import type { ActivityClass } from "../types";

interface ModelPrivacyViewProps {
  classes: ActivityClass[];
  categories: string[];
}

export function ModelPrivacyView({ classes, categories }: ModelPrivacyViewProps) {
  return (
    <div className="bg-gradient-to-b from-[#CBE2EE] via-[#EEF5F9] via-45% to-white">
      <section className="w-full pt-32 pb-8 sm:pt-28 sm:pb-10">
        <div className="mx-auto max-w-6xl px-4 sm:px-6">
          <h1 className="text-3xl font-semibold tracking-tight text-slate-900 sm:text-5xl">
            Model &amp; Privacy
          </h1>
          <p className="mt-3 max-w-xl text-sm leading-relaxed text-slate-700 sm:text-base">
            How CareSense recognizes 40 everyday actions without storing normal camera video.
          </p>
        </div>
      </section>

      <section className="mx-auto max-w-6xl space-y-16 px-4 pb-20 sm:px-6">
        <div className="divide-y divide-slate-200 rounded-2xl border border-slate-200 bg-white px-6 sm:px-8">
          {[
            {
              title: "No RGB Video Stored",
              desc: "Depth sensor clips and uploaded videos are converted into blurred motion silhouettes for inference and discarded immediately.",
            },
            {
              title: "Under 40 MB Edge Model",
              desc: "Trained from scratch on the CUHK-X dataset using a compact 3D residual network that runs locally without cloud video streaming.",
            },
            {
              title: "40 Everyday Activities",
              desc: "Covers personal care, meals, medication, posture changes (standing, sitting, lying down), household tasks, and exercises.",
            },
          ].map((item) => (
            <div
              key={item.title}
              className="grid gap-2 py-6 sm:grid-cols-12 sm:items-baseline sm:gap-8"
            >
              <h2 className="text-base font-medium text-slate-900 sm:col-span-4">{item.title}</h2>
              <p className="text-sm leading-relaxed text-slate-600 sm:col-span-8">{item.desc}</p>
            </div>
          ))}
        </div>

        <div>
          <h2 className="text-xl font-semibold tracking-tight text-slate-900">
            Supported Activities ({classes.length})
          </h2>
          <div className="mt-6 grid gap-6 md:grid-cols-2">
            {categories.map((cat) => (
              <div
                key={cat}
                className="rounded-2xl border border-slate-200 bg-white p-6"
              >
                <h3 className="text-sm font-semibold text-slate-900">{cat}</h3>
                <div className="mt-4 flex flex-wrap gap-2">
                  {classes
                    .filter((c) => c.category === cat)
                    .map((c) => (
                      <span
                        key={c.id}
                        className="rounded-full bg-slate-100 px-3 py-1 text-xs text-slate-700"
                      >
                        {c.name}
                      </span>
                    ))}
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
}
