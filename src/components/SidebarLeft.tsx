import React from 'react';
import { IconControls } from './icons';
import { Algorithm, ColorLayer, ExternalDataset, ModelKey } from '../types';
import type { PerfSample } from './SpaceVisualizer';
import { Dropdown } from './Dropdown';
import { Tex } from './Tex';
import { KSlider } from './KSlider';

interface SidebarLeftProps {
  modelName: string;
  modelKey: ModelKey;
  onModelKeyChange: (key: ModelKey) => void;
  /** datasets imported from the TF Embedding Projector */
  externals: ExternalDataset[];
  onImportClick: () => void;
  projectionType: Algorithm;
  onProjectionTypeChange: (type: Algorithm) => void;
  colorLayer: ColorLayer;
  onColorLayerChange: (layer: ColorLayer) => void;
  metricK: number;
  /** largest K the server precomputed (the slider's upper bound) */
  kMax: number;
  onMetricKChange: (k: number) => void;
  probeEnabled: boolean;
  onProbeEnabledChange: (val: boolean) => void;
  perf: PerfSample | null;
  embeddingDim: number;
  totalTokens: number;
  fps: number;
  coords: { x: number; y: number; z: number };
  currentFilter: 'all' | 'positive' | 'negative';
  onFilterChange: (filter: 'all' | 'positive' | 'negative') => void;
  cameraMode: 'perspective' | 'parallel' | 'twopoint';
  onCameraModeChange: (mode: 'perspective' | 'parallel' | 'twopoint') => void;
  fov: number;
  onFovChange: (fov: number) => void;
  onApplyPreset: (preset: 'front' | 'top' | 'side' | 'iso') => void;
  showXAxis: boolean;
  onShowXAxisChange: (val: boolean) => void;
  showYAxis: boolean;
  onShowYAxisChange: (val: boolean) => void;
  showZAxis: boolean;
  onShowZAxisChange: (val: boolean) => void;
  showGridPlanes: boolean;
  onShowGridPlanesChange: (val: boolean) => void;
  showPlaneBackground: boolean;
  onShowPlaneBackgroundChange: (val: boolean) => void;
  mouseSensitivity: number;
  onMouseSensitivityChange: (val: number) => void;
  showBottomHud: boolean;
  onShowBottomHudChange: (val: boolean) => void;
  status?: "STABLE" | "COMPUTING" | "LOADING" | "OFFLINE";
}

export const SidebarLeft: React.FC<SidebarLeftProps> = ({
  modelName,
  modelKey,
  onModelKeyChange,
  externals,
  onImportClick,
  projectionType,
  onProjectionTypeChange,
  colorLayer,
  onColorLayerChange,
  metricK,
  kMax,
  onMetricKChange,
  probeEnabled,
  onProbeEnabledChange,
  perf,
  embeddingDim,
  totalTokens,
  fps,
  coords,
  currentFilter,
  onFilterChange,
  cameraMode,
  onCameraModeChange,
  fov,
  onFovChange,
  onApplyPreset,
  showXAxis,
  onShowXAxisChange,
  showYAxis,
  onShowYAxisChange,
  showZAxis,
  onShowZAxisChange,
  showGridPlanes,
  onShowGridPlanesChange,
  showPlaneBackground,
  onShowPlaneBackgroundChange,
  mouseSensitivity,
  onMouseSensitivityChange,
  showBottomHud,
  onShowBottomHudChange,
  status,
}) => {
  return (
    <aside className="w-full h-full bg-[#fcfcfc] flex flex-col p-[18px] overflow-y-auto shrink-0 select-none font-sans text-[#111111]">
      <div className="flex flex-col gap-[14px]">
        {/* Manifold Properties Section */}
        <div>
          <span className="block font-serif text-[14px] font-bold uppercase tracking-[0.5px] border-b border-[#111111] pb-[4px] mb-[10px] text-black">
            Manifold Properties
          </span>
          
          <div className="flex flex-col gap-2.5">
            {/* <div className="text-[13px] flex justify-between items-center text-[#111111]">
              <span className="font-serif">Status</span>
              <span className={`font-times-numbers text-[13.5px] font-semibold ${
                status === "LOADING" ? "text-[#FFA500] animate-pulse" :
                status === "COMPUTING" ? "text-[#0000FF] animate-pulse" :
                status === "OFFLINE" ? "text-[#F00000]" : "text-emerald-700 font-bold"
              }`}>
                {status || "STABLE"}
              </span>
            </div> */}
            
            <div className="text-[13px] flex flex-col gap-1">
              <div className="flex items-center gap-1.5 font-serif">
                <Tex tex="\mathcal{M}" />
                <span className="text-[#111111]">(Model Architecture)</span>
              </div>
              <span className="font-times-numbers text-[14px] font-semibold text-black break-all">
                {modelName}
              </span>
            </div>

            <div className="text-[13px] flex justify-between items-center">
              <div className="flex items-center gap-1.5 font-serif">
                <Tex tex="\mathbb{R}^n" />
                <span className="text-[#111111]">(Dimensions)</span>
              </div>
              <span className="font-times-numbers text-[14px] font-semibold text-black">{embeddingDim}</span>
            </div>

            <div className="text-[13px] flex justify-between items-center">
              <div className="flex items-center gap-1.5 font-serif">
                <Tex tex="\mathcal{V}_c" />
                <span className="text-[#111111]">(Lexical items N)</span>
              </div>
              <span className="font-times-numbers text-[14px] font-semibold text-black">{totalTokens}</span>
            </div>

            <div className="text-[13px] flex justify-between items-center">
              <span className="font-serif">Refresh Rate</span>
              <span className="font-times-numbers text-[14px] font-semibold text-black">{fps > 0 ? fps.toFixed(1) : 'n/a'}</span>
            </div>

            {/* Engineering profiling (plan 8.4) (not a scientific result) */}
            {[
              ['Frame Time', perf ? `${perf.frameTimeMs.toFixed(2)} ms` : 'n/a'],
              ['Reticle Loop', perf ? `${perf.selectionLoopMs.toFixed(3)} ms` : 'n/a'],
              ['Draw Calls', perf ? String(perf.drawCalls) : 'n/a'],
              ['Geometries', perf ? String(perf.geometries) : 'n/a'],
              ['Rendered Labels', perf ? String(perf.visibleLabels) : 'n/a'],
            ].map(([label, value]) => (
              <div key={label} className="text-[13px] flex justify-between items-center">
                <span className="font-serif">{label}</span>
                <span className="font-times-numbers text-[14px] font-semibold text-black">{value}</span>
              </div>
            ))}

            <div className="text-[13px] flex justify-between items-center">
              <div className="flex items-center gap-1.5 font-serif">
                <Tex tex="x" />
                <span className="text-[#111111]">Coordinate</span>
              </div>
              <span className="font-times-numbers text-[14px] font-semibold text-black">{coords.x.toFixed(2)}</span>
            </div>

            <div className="text-[13px] flex justify-between items-center">
              <div className="flex items-center gap-1.5 font-serif">
                <Tex tex="y" />
                <span className="text-[#111111]">Coordinate</span>
              </div>
              <span className="font-times-numbers text-[14px] font-semibold text-black">{coords.y.toFixed(2)}</span>
            </div>

            <div className="text-[13px] flex justify-between items-center">
              <div className="flex items-center gap-1.5 font-serif">
                <Tex tex="z" />
                <span className="text-[#111111]">Coordinate</span>
              </div>
              <span className="font-times-numbers text-[14px] font-semibold text-black">{coords.z.toFixed(2)}</span>
            </div>
          </div>
        </div>

        {/* Experiment selection: model x algorithm, colour layer and K */}
        <div className="pt-2 border-t border-dashed border-[#cccccc] grid grid-cols-2 gap-2 w-full">
          <div className="min-w-0">
            <span className="block text-xs font-bold text-[#111111] tracking-wide mb-1.5">Model:</span>
            <Dropdown
              ariaLabel="Model"
              value={modelKey}
              onChange={onModelKeyChange}
              options={[
                { value: 'gpt2', label: 'GPT-2 (124M)', text: 'GPT-2 124M (OpenAI): openai-community/gpt2' },
                { value: 'qwen', label: 'Qwen 2.5 0.5B', text: 'Qwen 2.5 0.5B base (Alibaba): Qwen/Qwen2.5-0.5B' },
                { value: 'gemma', label: 'Gemma 2B', text: 'Gemma 2B v1 (Google): google/gemma-2b' },
                { value: 'olmo', label: 'OLMo 1B', text: 'OLMo 1B (AI2): allenai/OLMo-1B-hf' },
                { value: 'smollm2', label: 'SmolLM2 360M', text: 'SmolLM2 360M (Hugging Face): HuggingFaceTB/SmolLM2-360M' },
                { value: 'bloom', label: 'BLOOM 560M', text: 'BLOOM 560M (BigScience): bigscience/bloom-560m' },
                ...externals.map((e) => ({
                  value: e.key,
                  label: `Imported: ${e.name}`,
                  text: `Imported: ${e.name}: ${e.N} × ${e.dim}`,
                })),
              ]}
            />
          </div>
          <div className="min-w-0">
            <span className="block text-xs font-bold text-[#111111] tracking-wide mb-1.5">Projection:</span>
            <Dropdown
              ariaLabel="Projection"
              align="right"
              value={projectionType}
              onChange={onProjectionTypeChange}
              options={[
                { value: 'umap', label: 'UMAP', text: 'UMAP' },
                { value: 'tsne', label: 't-SNE (perplexity 5)', text: 't-SNE, perplexity 5 (frozen)' },
                { value: 'tsne_p30', label: 't-SNE (perplexity 30)', text: 't-SNE, perplexity 30 (library default)' },
                { value: 'pca', label: 'PCA (centered)', text: 'PCA (centered)' },
                { value: 'isomap', label: 'Isomap', text: 'Isomap' },
                { value: 'pca_nc', label: 'PCA-NC (ablation)', text: 'PCA-NC (ablation)' },
                ...(externals.find((e) => e.key === modelKey)?.bookmarks ?? []).map((b) => ({
                  value: b.id,
                  label: `Bookmark: ${b.label}`,
                  text: `Projector bookmark: ${b.label} (${b.kind}, ${b.dims}D, measured as given)`,
                })),
              ]}
            />
          </div>
          <button
            type="button"
            onClick={onImportClick}
            className="col-span-2 flex items-center justify-center bg-white border border-[#111111] rounded-sm h-[29px] px-1 optical-center text-center cursor-pointer font-medium transition-all duration-75 text-[10px] text-[#111111] hover:bg-slate-50 shadow-[0_1.5px_0_0_#111111] active:translate-y-[1.5px] active:shadow-none"
          >
            <span className="cap-box">Import from TF Embedding Projector…</span>
          </button>
          <div className="col-span-2 min-w-0">
            <span className="block text-xs font-bold text-[#111111] tracking-wide mb-1.5">Colour Layer:</span>
            <Dropdown
              ariaLabel="Colour layer"
              value={colorLayer}
              onChange={onColorLayerChange}
              options={[
                { value: 'category', label: 'Reference partition', text: 'Reference partition' },
                {
                  value: 'heat',
                  label: <>Behaviour <Tex tex="B_{NX,i}\ (K)" /></>,
                  text: 'Behaviour map B_NX,i(K)',
                },
              ]}
            />
          </div>
          <div className="col-span-2 min-w-0">
            <KSlider value={metricK} max={kMax} onChange={onMetricKChange} />
          </div>
          <button
            type="button"
            onClick={() => onProbeEnabledChange(!probeEnabled)}
            aria-pressed={probeEnabled}
            className={`col-span-2 flex items-center justify-center gap-1.5 bg-white border rounded-sm h-[33px] px-1 optical-center text-center cursor-pointer font-medium transition-all duration-75 text-[10px]
              ${probeEnabled ? 'bg-[#009E73]/10 border-[#009E73] text-[#007A5A] font-bold shadow-none translate-y-[1.5px]' : 'hover:bg-slate-50 shadow-[0_1.5px_0_0_#111111] translate-y-0 text-[#111111] border-[#111111]'}`}
          >
            <span className={`w-2 h-2 rounded-full ${probeEnabled ? 'bg-[#009E73]' : 'bg-slate-300'}`} />
            <span className="cap-box">Neighbourhood probing on reticle target</span>
          </button>
          <div className="col-span-2 min-w-0">
            <span className="block text-xs font-bold text-[#111111] tracking-wide mb-1.5">Quadrant Filter:</span>
            <Dropdown
              ariaLabel="Quadrant filter"
              value={currentFilter}
              onChange={onFilterChange}
              options={[
                { value: 'all', label: <Tex tex="\mathbb{R}^3" />, text: 'R³ (all octants)' },
                { value: 'positive', label: <Tex tex="\mathbb{R}^3_{+}" />, text: 'R³₊ (positive octant)' },
                { value: 'negative', label: <Tex tex="\mathbb{R}^3_{-}" />, text: 'R³₋ (negative octant)' },
              ]}
            />
          </div>
        </div>

        {/* Camera & Views Section */}
        <div className="mt-2.5 pt-2 border-t border-dashed border-[#cccccc]">
          <span className="block font-serif text-[14px] font-bold uppercase tracking-[0.5px] border-b border-[#111111] pb-[4px] mb-[10px] text-black">
            Camera & Optics
          </span>

          <div className="flex gap-1.5 justify-between mb-3.5">
            <button
              type="button"
              onClick={() => onCameraModeChange('perspective')}
              className={`flex-1 flex flex-col items-center justify-start gap-1 bg-white border border-[#111111] rounded-sm pt-2 pb-1.5 px-1 text-center cursor-pointer font-medium transition-all duration-75 text-[9px] text-[#111111] leading-tight
                ${cameraMode === 'perspective' ? 'bg-[#eaeaea] shadow-none font-bold translate-y-[1.5px]' : 'hover:bg-slate-50 shadow-[0_1.5px_0_0_#111111] translate-y-0'}`}
            >
              <svg viewBox="0 0 24 24" fill="none" className="w-5 h-5 text-[#111111]">
                <path fillRule="evenodd" clipRule="evenodd" d="M13.9661 3.61881C14.0068 3.60986 14.0485 3.60666 14.0901 3.60929L21.571 4.08216C21.6978 4.09017 21.8153 4.15179 21.8943 4.25174C21.9733 4.35168 22.0065 4.4806 21.9856 4.60651L20.8093 11.6996C20.7974 11.7718 20.7681 11.8399 20.7241 11.8982L13.9018 20.93C13.766 21.1099 13.5187 21.1611 13.3232 21.0498L5.51288 16.6048C5.41765 16.5506 5.3454 16.4633 5.30973 16.3593L2.01622 6.76004C1.97444 6.63828 1.98645 6.50438 2.0492 6.39209C2.11195 6.2798 2.21948 6.19982 2.34467 6.17231L13.9661 3.61881ZM14.0964 4.51364L3.02932 6.94536L6.10298 15.9039L13.4241 20.0705L19.9421 11.4414L21.0184 4.95118L14.0964 4.51364Z" fill="currentColor"></path>
                <path fillRule="evenodd" clipRule="evenodd" d="M12.9687 8.98852C13.0925 8.9824 13.1978 9.07829 13.2039 9.20271L13.764 20.6475C13.7701 20.772 13.6747 20.8778 13.5509 20.8839C13.4271 20.89 13.3218 20.7941 13.3157 20.6697L12.7556 9.22487C12.7495 9.10045 12.8449 8.99464 12.9687 8.98852Z" fill="currentColor"></path>
                <path fillRule="evenodd" clipRule="evenodd" d="M21.709 4.42406C21.7679 4.53364 21.7273 4.67049 21.6183 4.72972L13.0865 9.36491C13.0378 9.39138 12.981 9.39881 12.9272 9.38577L2.41858 6.84114C2.29809 6.81197 2.22395 6.69015 2.25298 6.56905C2.28201 6.44795 2.40322 6.37343 2.52371 6.40261L12.9487 8.92698L21.4048 4.3329C21.5139 4.27367 21.65 4.31448 21.709 4.42406Z" fill="currentColor"></path>
              </svg>
              <span className="h-[22px] flex items-center">Perspective</span>
            </button>
            <button
              type="button"
              onClick={() => onCameraModeChange('parallel')}
              className={`flex-1 flex flex-col items-center justify-start gap-1 bg-white border border-[#111111] rounded-sm pt-2 pb-1.5 px-1 text-center cursor-pointer font-medium transition-all duration-75 text-[9px] text-[#111111] leading-tight
                ${cameraMode === 'parallel' ? 'bg-[#eaeaea] shadow-none font-bold translate-y-[1.5px]' : 'hover:bg-slate-50 shadow-[0_1.5px_0_0_#111111] translate-y-0'}`}
            >
              <svg viewBox="0 0 24 24" fill="none" className="w-5 h-5 text-[#111111]">
                <path fillRule="evenodd" clipRule="evenodd" d="M14.1191 2.06575C14.2697 1.97756 14.456 1.97795 14.6063 2.06676L21.7622 6.29591C21.9095 6.38295 21.9999 6.5418 21.9999 6.71346V14.5609C21.9999 14.7335 21.9084 14.8932 21.7598 14.9798L9.83325 21.9344C9.68449 22.0212 9.50099 22.0217 9.3517 21.9359L2.24256 17.8477C2.09249 17.7614 1.99991 17.601 1.99991 17.4273V9.43891C1.99991 9.26653 2.09108 9.10713 2.23933 9.02035L14.1191 2.06575ZM2.96425 9.71731V17.1464L9.58954 20.9563L21.0356 14.2819V6.99053L14.3607 3.04566L2.96425 9.71731Z" fill="currentColor"></path>
                <path fillRule="evenodd" clipRule="evenodd" d="M9.49939 13.3403L21.3503 6.45678L21.5916 6.87617L9.49596 13.9018L2.45241 9.69409L2.69883 9.2777L9.49939 13.3403Z" fill="currentColor"></path>
                <path fillRule="evenodd" clipRule="evenodd" d="M9.25659 21.3275V13.621H9.73876V21.3275H9.25659Z" fill="currentColor"></path>
              </svg>
              <span className="h-[22px] flex items-center"><span>Parallel<br/>Projection</span></span>
            </button>
            <button
              type="button"
              onClick={() => onCameraModeChange('twopoint')}
              className={`flex-1 flex flex-col items-center justify-start gap-1 bg-white border border-[#111111] rounded-sm pt-2 pb-1.5 px-1 text-center cursor-pointer font-medium transition-all duration-75 text-[9px] text-[#111111] leading-tight
                ${cameraMode === 'twopoint' ? 'bg-[#eaeaea] shadow-none font-bold translate-y-[1.5px]' : 'hover:bg-slate-50 shadow-[0_1.5px_0_0_#111111] translate-y-0'}`}
            >
              <svg viewBox="0 0 24 24" fill="none" className="w-5 h-5 text-[#111111]">
                <path fillRule="evenodd" clipRule="evenodd" d="M8.52237 2.12056C8.67485 1.97679 8.89504 1.96013 9.06398 2.0796L21.7913 11.0796C21.9214 11.1716 22 11.3301 22 11.5002V20.5002C22 20.7625 21.8157 20.9802 21.5778 20.9989L8.85057 21.9989C8.81831 22.0014 8.78591 22.0002 8.7539 21.9952L2.39026 20.9952C2.16633 20.96 2 20.749 2 20.5002V8.50019C2 8.35422 2.05798 8.21555 2.15873 8.12056L8.52237 2.12056ZM8.85705 3.12208L2.90909 8.73015V20.0665L8.83431 20.9976L21.0909 20.0346V11.7732L8.85705 3.12208Z" fill="currentColor"></path>
                <path fillRule="evenodd" clipRule="evenodd" d="M8.59091 21.5002V2.50019H9.04546V21.5002H8.59091Z" fill="currentColor"></path>
              </svg>
              <span className="h-[22px] flex items-center"><span>Two-Point<br/>Perspective</span></span>
            </button>
          </div>

          {/* FOV Slider */}
          <div className="flex flex-col gap-1.5 mb-4">
            <div className="flex justify-between text-xs font-semibold text-[#111111]">
              <span className="flex items-center gap-1">
                <IconControls size={14} className="text-[#111111]" />
                Field of View (FOV)
              </span>
              <span className="font-times-numbers font-bold text-black text-[14px]">{fov}</span>
            </div>
            <input
              type="range"
              min="10"
              max="100"
              value={fov}
              onChange={(e) => onFovChange(parseFloat(e.target.value))}
              style={{
                background: `linear-gradient(to right, #111111 0%, #111111 ${((fov - 10) / 90) * 100}%, transparent ${((fov - 10) / 90) * 100}%, transparent 100%)`
              }}
              className="w-full appearance-none cursor-pointer custom-range"
            />
          </div>

          {/* Camera Presets Grid */}
          <div className="pt-2 border-t border-dashed border-[#cccccc]">
            <span className="block text-[11px] font-bold text-[#111111] uppercase tracking-wider mb-2">
              Viewing Align Preset angles:
            </span>
            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                onClick={() => onApplyPreset('front')}
                className="flex items-center justify-center gap-1.5 bg-white border border-[#111111] rounded-sm h-[33px] px-1 optical-center text-center cursor-pointer font-medium transition-all duration-75 text-[10px] text-[#111111] hover:bg-slate-50 shadow-[0_1.5px_0_0_#111111] active:translate-y-[1.5px] active:shadow-none"
              >
                <span className="cap-box">Front (XY)</span>
              </button>
              <button
                type="button"
                onClick={() => onApplyPreset('top')}
                className="flex items-center justify-center gap-1.5 bg-white border border-[#111111] rounded-sm h-[33px] px-1 optical-center text-center cursor-pointer font-medium transition-all duration-75 text-[10px] text-[#111111] hover:bg-slate-50 shadow-[0_1.5px_0_0_#111111] active:translate-y-[1.5px] active:shadow-none"
              >
                <span className="cap-box">Top (XZ)</span>
              </button>
              <button
                type="button"
                onClick={() => onApplyPreset('side')}
                className="flex items-center justify-center gap-1.5 bg-white border border-[#111111] rounded-sm h-[33px] px-1 optical-center text-center cursor-pointer font-medium transition-all duration-75 text-[10px] text-[#111111] hover:bg-slate-50 shadow-[0_1.5px_0_0_#111111] active:translate-y-[1.5px] active:shadow-none"
              >
                <span className="cap-box">Side (YZ)</span>
              </button>
              <button
                type="button"
                onClick={() => onApplyPreset('iso')}
                className="flex items-center justify-center gap-1.5 bg-white border border-[#111111] rounded-sm h-[33px] px-1 optical-center text-center cursor-pointer font-medium transition-all duration-75 text-[10px] text-[#111111] hover:bg-slate-50 shadow-[0_1.5px_0_0_#111111] active:translate-y-[1.5px] active:shadow-none"
              >
                <span className="cap-box">Isometric</span>
              </button>
            </div>
          </div>
        </div>

        {/* Visibility Toggles Section */}
        <div className="mt-2.5 pt-2 border-t border-dashed border-[#cccccc]">
          <span className="block font-serif text-[14px] font-bold uppercase tracking-[0.5px] border-b border-[#111111] pb-[4px] mb-[10px] text-black">
            Axes & Grid Visibility
          </span>

          <div className="flex flex-col gap-2">
            {/* Toggle Buttons Grid */}
            <div className="grid grid-cols-2 gap-1.5 mb-1.5">
              <button
                type="button"
                onClick={() => onShowXAxisChange(!showXAxis)}
                className={`flex items-center justify-center gap-1.5 bg-white border rounded-sm h-[33px] px-1 optical-center text-center cursor-pointer font-medium transition-all duration-75 text-[10px]
                  ${showXAxis ? 'bg-[#ff0000]/10 border-[#ff0000] text-[#cc0000] font-bold shadow-none translate-y-[1.5px]' : 'hover:bg-slate-50 shadow-[0_1.5px_0_0_#111111] translate-y-0 text-[#111111] border-[#111111]'}`}
              >
                <span className={`w-2 h-2 rounded-full ${showXAxis ? 'bg-[#ff0000]' : 'bg-slate-300'}`} />
                <span className="cap-box">X Axis</span>
              </button>

              <button
                type="button"
                onClick={() => onShowYAxisChange(!showYAxis)}
                className={`flex items-center justify-center gap-1.5 bg-white border rounded-sm h-[33px] px-1 optical-center text-center cursor-pointer font-medium transition-all duration-75 text-[10px]
                  ${showYAxis ? 'bg-[#00ff00]/10 border-[#00bb00] text-[#008800] font-bold shadow-none translate-y-[1.5px]' : 'hover:bg-slate-50 shadow-[0_1.5px_0_0_#111111] translate-y-0 text-[#111111] border-[#111111]'}`}
              >
                <span className={`w-2 h-2 rounded-full ${showYAxis ? 'bg-[#00bb00]' : 'bg-slate-300'}`} />
                <span className="cap-box">Y Axis</span>
              </button>

              <button
                type="button"
                onClick={() => onShowZAxisChange(!showZAxis)}
                className={`flex items-center justify-center gap-1.5 bg-white border rounded-sm h-[33px] px-1 optical-center text-center cursor-pointer font-medium transition-all duration-75 text-[10px]
                  ${showZAxis ? 'bg-[#0000ff]/10 border-[#0000ff] text-[#0000cc] font-bold shadow-none translate-y-[1.5px]' : 'hover:bg-slate-50 shadow-[0_1.5px_0_0_#111111] translate-y-0 text-[#111111] border-[#111111]'}`}
              >
                <span className={`w-2 h-2 rounded-full ${showZAxis ? 'bg-[#0000ff]' : 'bg-slate-300'}`} />
                <span className="cap-box">Z Axis</span>
              </button>

              <button
                type="button"
                onClick={() => onShowGridPlanesChange(!showGridPlanes)}
                className={`flex items-center justify-center gap-1.5 bg-white border rounded-sm h-[33px] px-1 optical-center text-center cursor-pointer font-medium transition-all duration-75 text-[10px]
                  ${showGridPlanes ? 'bg-[#111111]/15 border-[#111111] text-[#111111] font-bold shadow-none translate-y-[1.5px]' : 'hover:bg-slate-50 shadow-[0_1.5px_0_0_#111111] translate-y-0 text-[#111111] border-[#111111]'}`}
              >
                <span className={`w-2 h-2 rounded-full ${showGridPlanes ? 'bg-[#111111]' : 'bg-slate-300'}`} />
                <span className="cap-box">Planes Grid</span>
              </button>
            </div>

            <button
                type="button"
                onClick={() => onShowPlaneBackgroundChange(!showPlaneBackground)}
                className={`flex items-center justify-center gap-1.5 bg-white border rounded-sm h-[33px] px-1 optical-center text-center cursor-pointer font-medium transition-all duration-75 text-[10px] w-full
                  ${showPlaneBackground ? 'bg-[#111111]/15 border-[#111111] text-[#111111] font-bold shadow-none translate-y-[1.5px]' : 'hover:bg-slate-50 shadow-[0_1.5px_0_0_#111111] translate-y-0 text-[#111111] border-[#111111]'}`}
              >
                <span className={`w-2 h-2 rounded-full ${showPlaneBackground ? 'bg-[#111111]' : 'bg-slate-300'}`} />
                <span className="cap-box">Planes Background</span>
            </button>

          <div className="pt-2 border-t border-dashed border-[#cccccc]">
            <span className="block font-serif text-[12px] font-bold uppercase tracking-[0.5px] border-b border-[#111111] pb-[4px] mb-[6px] text-black">
              Sensitivity Aim
            </span>
            <div className="flex flex-col gap-1.5 mb-4 mt-2">
              <div className="flex justify-between text-xs font-semibold text-[#111111]">
                <span className="flex items-center gap-1">
                  Mouse Sensitivity
                </span>
                <span className="font-times-numbers font-bold text-black text-[14px]">{(mouseSensitivity * 1000).toFixed(1)}</span>
              </div>
              <input
                type="range"
                min="0.0005"
                max="0.01"
                step="0.0005"
                value={mouseSensitivity}
                onChange={(e) => onMouseSensitivityChange(parseFloat(e.target.value))}
                style={{
                  background: `linear-gradient(to right, #111111 0%, #111111 ${((mouseSensitivity - 0.0005) / 0.0095) * 100}%, transparent ${((mouseSensitivity - 0.0005) / 0.0095) * 100}%, transparent 100%)`
                }}
                className="w-full appearance-none cursor-pointer custom-range"
              />
            </div>
            
            <span className="block font-serif text-[12px] font-bold uppercase tracking-[0.5px] border-b border-[#111111] pb-[4px] mb-[6px] text-black pt-2">
              HUD Shortcuts
            </span>
            <button
                type="button"
                onClick={() => onShowBottomHudChange(!showBottomHud)}
                className={`flex items-center justify-center gap-1.5 bg-white border rounded-sm h-[33px] px-1 optical-center text-center cursor-pointer font-medium transition-all duration-75 text-[10px] w-full
                  ${showBottomHud ? 'bg-[#111111]/15 border-[#111111] text-[#111111] font-bold shadow-none translate-y-[1.5px]' : 'hover:bg-slate-50 shadow-[0_1.5px_0_0_#111111] translate-y-0 text-[#111111] border-[#111111]'}`}
              >
                <span className={`w-2 h-2 rounded-full ${showBottomHud ? 'bg-[#111111]' : 'bg-slate-300'}`} />
                <span className="cap-box">Bottom HUD (Press H)</span>
            </button>
          </div>
          </div>
        </div>
      </div>
    </aside>
  );
};
