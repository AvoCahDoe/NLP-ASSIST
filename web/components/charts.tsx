"use client";

import { type PointerEvent, useState } from "react";

const W = 420, H = 240, LEFT = 50, RIGHT = 78, TOP = 12, BOTTOM = 44;

export type Serie = { name: string; values: number[]; tone: "train" | "val" };

/** Graduations rondes entre le minimum et le maximum. */
function ticks(low: number, high: number): number[] {
  const span = high - low || Math.abs(high) || 1;
  const power = 10 ** Math.floor(Math.log10(span / 4));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => span / s <= 5) ?? 10 * power;
  const first = Math.floor(low / step), last = Math.ceil(high / step);
  return Array.from({ length: last - first + 1 }, (_, i) => (first + i) * step);
}

/** Courbe d'apprentissage : une ou deux séries sur le même axe, valeurs au survol. */
export function LineChart({ title, x, xLabel, series, format, kept }: {
  title: string; x: number[]; xLabel: string; series: Serie[]; format: (v: number) => string; kept?: number;
}) {
  const [at, setAt] = useState<number | null>(null);
  const all = series.flatMap((s) => s.values);
  const grid = ticks(Math.min(...all), Math.max(...all));
  const low = grid[0], high = grid[grid.length - 1];
  const spread = x[x.length - 1] - x[0];
  const px = (v: number) => LEFT + (spread ? (v - x[0]) / spread : 0.5) * (W - LEFT - RIGHT);
  const py = (v: number) => TOP + (1 - (v - low) / (high - low)) * (H - TOP - BOTTOM);
  const last = x.length - 1;
  const ends = series.map((s) => py(s.values[last]));
  if (ends.length === 2 && Math.abs(ends[0] - ends[1]) < 17) {
    const middle = (ends[0] + ends[1]) / 2, up = ends[0] <= ends[1] ? 0 : 1;
    ends[up] = middle - 8.5;
    ends[1 - up] = middle + 8.5;
  }
  const move = (e: PointerEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const pointer = ((e.clientX - box.left) / box.width) * W;
    setAt(x.reduce((best, v, i) => (Math.abs(px(v) - pointer) < Math.abs(px(x[best]) - pointer) ? i : best), 0));
  };
  const every = Math.ceil(x.length / 7);
  return (
    <figure className="chart">
      <figcaption>{title}</figcaption>
      <div className="chart-box">
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${title}. ${series.map((s) => `${s.name} : ${format(s.values[last])} à la fin`).join(", ")}.`}
          onPointerMove={move} onPointerDown={move} onPointerLeave={() => setAt(null)}>
          {grid.map((g) => (
            <g key={g}>
              <line className="grid" x1={LEFT} x2={W - RIGHT} y1={py(g)} y2={py(g)} />
              <text className="y" x={LEFT - 8} y={py(g) + 4}>{format(g)}</text>
            </g>
          ))}
          {x.map((v, i) => i % every === 0 && <text key={v} x={px(v)} y={H - BOTTOM + 18}>{v.toLocaleString("fr-FR")}</text>)}
          <text x={(LEFT + W - RIGHT) / 2} y={H - 4}>{xLabel}</text>
          {kept !== undefined && <line className="kept" x1={px(kept)} x2={px(kept)} y1={TOP} y2={H - BOTTOM} />}
          {at !== null && <line className="cross" x1={px(x[at])} x2={px(x[at])} y1={TOP} y2={H - BOTTOM} />}
          {series.map((s, i) => (
            <g key={s.name} className={s.tone}>
              <polyline points={s.values.map((v, j) => `${px(x[j])},${py(v)}`).join(" ")} />
              <circle cx={px(x[at ?? last])} cy={py(s.values[at ?? last])} r={4.5} />
              <text className="end" x={W - RIGHT + 10} y={ends[i] + 4}>{s.name}</text>
            </g>
          ))}
        </svg>
        {at !== null && (
          <div className="tooltip" style={{ insetInlineStart: `${(px(x[at]) / W) * 100}%` }} data-side={at > last / 2 ? "left" : "right"}>
            <b>{xLabel} {x[at].toLocaleString("fr-FR")}</b>
            {series.map((s) => <span key={s.name} className={s.tone}><i />{s.name} : {format(s.values[at])}</span>)}
          </div>
        )}
      </div>
    </figure>
  );
}

const RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"];

/** Matrice de confusion : ligne = classe réelle, colonne = classe prédite. La couleur suit la part de la ligne. */
export function Confusion({ title, labels, data }: { title: string; labels: string[]; data: number[][] }) {
  const small = labels.length > 2;
  return (
    <figure className="chart">
      <figcaption>{title}</figcaption>
      <div className="scroll">
        <table className={small ? "confusion small" : "confusion"}>
          <thead>
            <tr><th scope="col">Réel \ Prédit</th>{labels.map((l) => <th key={l} scope="col">{l}</th>)}</tr>
          </thead>
          <tbody>
            {data.map((row, i) => {
              const total = Math.max(1, row.reduce((a, b) => a + b, 0));
              return (
                <tr key={labels[i]}>
                  <th scope="row">{labels[i]}</th>
                  {row.map((v, j) => {
                    const part = v / total;
                    const step = v === 0 ? 0 : Math.min(6, 1 + Math.floor(part * 5.999));
                    const text = part.toLocaleString("fr-FR", { style: "percent", maximumFractionDigits: 1, minimumFractionDigits: 1 });
                    return (
                      <td key={labels[j]} style={{ background: RAMP[step], color: step >= 4 ? "#ffffff" : undefined }}
                        title={`Réel ${labels[i]}, prédit ${labels[j]} : ${v.toLocaleString("fr-FR")} (${text} de la ligne)`}>
                        <b>{small ? text : v.toLocaleString("fr-FR")}</b>
                        <small>{small ? v.toLocaleString("fr-FR") : text}</small>
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </figure>
  );
}
