import React, { useEffect, useState } from 'react';
import { ColorLayer, SemanticMeta } from '../types';
import { Tex } from './Tex';
import { HEAT_STEPS } from './SpaceVisualizer';

interface MetricsPanelProps {
  /** Shown inside the workbench panel instead of floating over the viewport. */
  docked?: boolean;
  meta: SemanticMeta | null;
  metricK: number;
  colorLayer: ColorLayer;
  probeEnabled: boolean;
  error: string | null;
  loading: boolean;
}

const CATEGORY_LABELS: Record<string, string> = {
  content_noun: 'content noun',
  content_verb: 'content verb',
  function_word: 'function word',
};

/** Fixed decimals; signed values get a spaced sign: "+ 0.022", "− 0.007". */
export const fmt = (v: number, signed = false) =>
  signed ? `${v < 0 ? '−' : '+'} ${Math.abs(v).toFixed(3)}` : v.toFixed(3);

// Same frame as the navigation HUD (BottomHUD): ivory card, black rule, 4px radius, hard shadow.
const DOCK = 'relative font-sans text-[#111111]';
const FLOAT = 'absolute bottom-[16px] right-[16px] z-40 bg-white/95 border border-[#111111] rounded-[4px] shadow-[3px_3px_0px_rgba(0,0,0,1)] font-sans text-[#111111]';
// The 2D Silhouette is still computed and served (silhouette_projected_2d); the panel reports only
// the 3D value, which matches the space being viewed. Set to true to show both.
const SHOW_SILHOUETTE_2D = false;

const NOTE = 'mb-2 border border-[#b45309] bg-[#fffbeb] rounded-[3px] px-2 py-1 text-[11px] text-[#78350f]';

const Swatch: React.FC<{ color: string; label: string; opacity?: number }> = ({ color, label, opacity = 1 }) => (
  <span className="flex items-center gap-1.5">
    <span className="inline-block w-2.5 h-2.5 rounded-full" style={{ background: color, opacity }} />
    {label}
  </span>
);

/** Loading ellipsis that steps 0 → 1 → 2 → 3 dots and back to 0 (no fading). */
const SteppingDots: React.FC = () => {
  const [n, setN] = useState(0);
  useEffect(() => {
    const id = setInterval(() => setN((k) => (k + 1) % 4), 400);
    return () => clearInterval(id);
  }, []);
  // fixed width so the text does not shift as dots appear
  return <span className="inline-block w-[1.2em] text-left">{'.'.repeat(n)}</span>;
};

/** Co-ranking curves for the current (model, algorithm) and the active colour legend. */
export const MetricsPanel: React.FC<MetricsPanelProps> = ({ meta, metricK, colorLayer, probeEnabled, error, loading, docked }) => {
  const CARD = docked ? DOCK : FLOAT;
  if (loading) {
    return (
      <div className={`${CARD} max-w-[360px] px-4 py-2.5 text-[12px]`}>
        Computing projection and co-ranking metrics<SteppingDots />
      </div>
    );
  }
  if (error) {
    return (
      <div className={`${CARD} max-w-[360px] px-4 py-2.5 text-[12px] text-[#7f1d1d]`}>
        <b>No data.</b> {error}
      </div>
    );
  }
  if (!meta?.metrics) return null;

  // The reported K values, plus the slider's K when it is not one of them
  const rows = [...meta.metrics];
  if (!rows.some((m) => m.K === metricK)) {
    const extra = meta.metrics_all?.find((m) => m.K === metricK);
    if (extra) rows.push(extra);
    rows.sort((a, b) => a.K - b.K);
  }

  const isomapComponents = meta.diagnostics?.knn_graph_components as number | undefined;
  const isomapRemoved = (meta.diagnostics?.removed_words as string[] | undefined) ?? [];
  const q = meta.quality;
  const kDensity = meta.K_main ?? 10;
  const density = q?.density.find((d) => d.K === kDensity) ?? q?.density[0];

  return (
    <div data-region="metrics" className={`${CARD} ${docked ? 'w-[400px]' : 'w-[360px]'} px-4 py-2.5 text-[12px] pointer-events-auto`}>
      {meta.dataset_frozen === false && (
        <div className={NOTE}>
          {meta.model_key?.startsWith('ext-') ? 'Imported dataset' : 'Provisional dataset'}: {meta.dataset_note ?? 'not frozen'}.
        </div>
      )}
      {meta.reduced_sample && (
        <div className={NOTE}>
          Reduced sample (<Tex tex={`N = ${meta.total_tokens}`} />): indicators may show greater variability.
        </div>
      )}

      <div className={`flex justify-between font-bold uppercase border-b border-[#111111] pb-1 mb-1.5 ${docked ? "font-serif text-[12.5px] tracking-[0.5px]" : "text-[11px] tracking-wide"}`}>
        <span>Co-ranking (Lee &amp; Verleysen, 2009)</span>
        <Tex className="normal-case font-normal" tex={`N = ${meta.total_tokens}`} />
      </div>
      {/* first/last cells are padded so the highlighted K row has breathing room */}
      <table className="w-full font-times-numbers text-[12.5px] [&_td]:py-px [&_td:first-child]:pl-1.5 [&_th:first-child]:pl-1.5 [&_td:last-child]:pr-1.5 [&_th:last-child]:pr-1.5">
        <thead>
          <tr className="text-left text-[#555]">
            <th className="font-normal"><Tex tex="K" /></th>
            <th className="font-normal text-right" title="Trustworthiness M_T(K)"><Tex tex="M_T" /></th>
            <th className="font-normal text-right" title="Continuity M_C(K)"><Tex tex="M_C" /></th>
            <th className="font-normal text-right" title="Overall quality Q_NX(K)"><Tex tex="Q_{NX}" /></th>
            <th className="font-normal text-right" title="Behaviour B_NX(K) = U_X − U_N; > 0 intrusive, < 0 extrusive"><Tex tex="B_{NX}" /></th>
          </tr>
        </thead>
        <tbody>
          {rows.map((m) => (
            <tr key={m.K} className={m.K === metricK ? 'font-bold bg-[#f4f4f5]' : ''}>
              <td>{m.K}</td>
              <td className="text-right">{fmt(m.trustworthiness)}</td>
              <td className="text-right">{fmt(m.continuity)}</td>
              <td className="text-right">{fmt(m.Q_NX)}</td>
              <td className="text-right">{fmt(m.B_NX, true)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {(SHOW_SILHOUETTE_2D
        ? [
            ['Silhouette, reference partition: 3D projection', meta.silhouette_projected],
            ['Silhouette, reference partition: 2D projection', meta.silhouette_projected_2d],
          ]
        : [['Silhouette, reference partition', meta.silhouette_projected]]
      ).map(([label, value]) => (
        <div key={label as string} className="mt-1 flex justify-between text-[11px]">
          <span title="Complementary measure of class separation in the projected space (Rousseeuw, 1987)">
            {label}
          </span>
          <span className="font-times-numbers">{typeof value === 'number' ? fmt(value, true) : 'n/a'}</span>
        </div>
      ))}
      {q && (
        <div className="mt-1.5 pt-1 border-t border-dashed border-[#cccccc] text-[11px] grid grid-cols-[1fr_auto] gap-x-2">
          <span title="Davies & Bouldin (1979): within-category scatter over between-centroid distance; lower is better separated">
            Davies–Bouldin, reference partition
          </span>
          <span className="font-times-numbers">{q.davies_bouldin === null ? 'n/a' : fmt(q.davies_bouldin)}</span>
          <span title="Scale-normalised stress over all pairs (Smelser, Miller & Kobourov, 2024); 0 = scaled isometry, lower is better">
            Stress (scale-normalised)
          </span>
          <span className="font-times-numbers">{fmt(q.stress_sn)}</span>
          <span title="Spearman correlation between original and projected pairwise distances; higher keeps the global arrangement">
            Distance correlation (Spearman)
          </span>
          <span className="font-times-numbers">{fmt(q.distance_spearman, true)}</span>
          {density && (
            <>
              <span title="Pearson correlation of log local radius (mean squared distance to the K nearest neighbours), original vs projection (Narayan, Berger & Cho, 2021)">
                Density preservation <Tex tex={`(K = ${density.K})`} />
              </span>
              <span className="font-times-numbers">{fmt(density.density_pearson, true)}</span>
            </>
          )}
        </div>
      )}
      {isomapComponents !== undefined && isomapComponents > 1 && (
        <div className="mt-1 text-[11px] text-[#78350f]">
          Isomap k-NN graph has {isomapComponents} components; {isomapRemoved.length} point(s) outside the
          giant component were left out of this projection and its metrics (Tenenbaum et al., 2000, note 19)
          {isomapRemoved.length > 0 ? `: ${isomapRemoved.slice(0, 8).join(', ')}${isomapRemoved.length > 8 ? ', …' : ''}` : ''}.
        </div>
      )}

      <div className="mt-2 pt-1.5 border-t border-dashed border-[#cccccc] text-[11px] flex flex-col gap-1">
        {colorLayer === 'heat' ? (
          <>
            <span className="font-bold">Behaviour map: local contribution to <Tex tex={`B_{NX}\\ (K = ${metricK})`} /></span>
            {/* the 7 steps of the map; larger |value| also draws a larger dot */}
            <div className="grid grid-cols-7 gap-px">
              {HEAT_STEPS.map((step) => (
                <div key={step.color} className="h-2.5" style={{ background: step.color }} />
              ))}
            </div>
            <div className="grid grid-cols-7 text-center font-times-numbers text-[10px]">
              {HEAT_STEPS.map((step) => <span key={step.color}>{step.label}</span>)}
            </div>
            <div className="flex justify-between text-[10px] text-[#555]">
              <span>extrusive</span><span>neutral</span><span>intrusive</span>
            </div>
          </>
        ) : (
          <div className="flex gap-3 flex-wrap">
            {Object.entries(meta.category_colors ?? {}).map(([cat, color]) => (
              <Swatch key={cat} color={color} label={CATEGORY_LABELS[cat] ?? cat} />
            ))}
          </div>
        )}
        {probeEnabled && (
          <div className="flex gap-3 flex-wrap">
            <Swatch color="#009E73" label="true" />
            <Swatch color="#D55E00" label="false" />
            <Swatch color="#0072B2" label="missing" opacity={0.6} />
            <span className="text-[#555]"><Tex tex={`K = ${metricK}`} /> neighbours of target</span>
          </div>
        )}
      </div>
    </div>
  );
};
