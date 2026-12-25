import { useState, useCallback, useEffect, useRef } from 'react';
import { SidebarLeft } from './components/SidebarLeft';
import { SidebarRight } from './components/SidebarRight';
import { PerfSample, SpaceVisualizer } from './components/SpaceVisualizer';
import { BottomHUD } from './components/BottomHUD';
import { MetricsPanel } from './components/MetricsPanel';
import { ExportFigureDialog } from './components/ExportFigureDialog';
import { ErrorNotice, LoadError, classifyLoadError } from './components/ErrorNotice';
import type { FigureExporter } from './components/SpaceVisualizer';
import { Algorithm, ColorLayer, ExternalDataset, ModelKey, SemanticNode, SemanticSpace } from './types';
import { ImportDialog } from './components/ImportDialog';
import { Workbench } from './components/Workbench';

// Automation/deep-link URL parameters (?model=&algorithm=&k=&focus=&animate=),
// read once at module scope so every lazy initializer below sees the same
// parsed values without re-reading location.search per field.
const URL_PARAMS = (() => {
  try {
    return new URLSearchParams(window.location.search);
  } catch {
    return new URLSearchParams();
  }
})();
const urlModel = URL_PARAMS.get('model');
const urlAlgorithm = URL_PARAMS.get('algorithm');
const urlK = URL_PARAMS.get('k');
const urlFocusRaw = URL_PARAMS.get('focus');
const urlAnimate = URL_PARAMS.get('animate');
const urlZoom = URL_PARAMS.get('zoom');

/** Names for the editor tabs and the command box, in title case ("GPT-2 · t-SNE P5").
 *  Acronyms keep their own casing (t-SNE is written so by its authors). */
const ALG_TAB: Record<string, string> = {
  umap: 'UMAP', tsne: 't-SNE P5', tsne_p30: 't-SNE P30', pca: 'PCA', isomap: 'Isomap', pca_nc: 'PCA-NC',
};
const MODEL_TAB: Record<string, string> = {
  gpt2: 'GPT-2', qwen: 'Qwen 2.5', gemma: 'Gemma', olmo: 'OLMo', smollm2: 'SmolLM2', bloom: 'BLOOM',
};

const initialModelKey = (): ModelKey =>
  urlModel && /^(gpt2|qwen|gemma|olmo|smollm2|bloom|ext-.+)$/.test(urlModel) ? (urlModel as ModelKey) : 'qwen';
const initialProjectionType = (): Algorithm =>
  urlAlgorithm && /^(umap|tsne|tsne_p30|pca|isomap|pca_nc|bm\d+)$/.test(urlAlgorithm)
    ? (urlAlgorithm as Algorithm)
    : 'umap';
const initialMetricK = (): number => {
  const kNum = urlK ? parseInt(urlK, 10) : NaN;
  return Number.isFinite(kNum) && kNum > 0 ? kNum : 10;
};
/** Parsed once: the token to auto-frame once its dataset has loaded, if any. */
const urlFocusToken: string | number | null = urlFocusRaw
  ? (/^-?\d+$/.test(urlFocusRaw) ? parseInt(urlFocusRaw, 10) : urlFocusRaw)
  : null;
const urlFocusAnimate = urlAnimate !== 'false';
/** Multiplier on the auto-framed camera distance: <1 moves closer (bigger,
 *  more legible labels), >1 moves farther out. Undefined/invalid falls back
 *  to the default framing inside __focusCamera. */
const urlFocusZoom: number | undefined = (() => {
  const z = urlZoom ? parseFloat(urlZoom) : NaN;
  return Number.isFinite(z) && z > 0 ? z : undefined;
})();

// Exact camera pose (?camX=&camY=&camZ=&camRX=&camRY=&camRZ=), as an alternative to
// ?focus=: a shared link can either point at a token (re-framed via __focusCamera,
// approximate) or carry the precise position+rotation the sender actually had on
// screen (reproduced exactly, including free-fly views centred on no token at all).
// All six must be present and finite or none of them apply -- a partial pose isn't
// a meaningful camera state.
const urlCameraState: { x: number; y: number; z: number; rx: number; ry: number; rz: number } | undefined = (() => {
  const keys = ['camX', 'camY', 'camZ', 'camRX', 'camRY', 'camRZ'];
  const vals = keys.map((k) => {
    const raw = URL_PARAMS.get(k);
    return raw !== null ? parseFloat(raw) : NaN;
  });
  if (vals.some((v) => !Number.isFinite(v))) return undefined;
  const [x, y, z, rx, ry, rz] = vals;
  return { x, y, z, rx, ry, rz };
})();

export default function App() {
  // Render counter read by docs/bench_frontend.py (engineering telemetry, plan Sec. 8.4).
  (window as any).__ensyRenderCount = ((window as any).__ensyRenderCount ?? 0) + 1;
  const [activeNode, setActiveNode] = useState<SemanticNode | null>(null);
  const [cameraCoords, setCameraCoords] = useState({ x: 22, y: 16, z: 32 });
  const [initialCameraState, setInitialCameraState] = useState<{ x: number; y: number; z: number; rx: number; ry: number; rz: number } | undefined>(urlCameraState);
  const [fps, setFps] = useState(0);
  const [projectionType, setProjectionType] = useState<Algorithm>(initialProjectionType);
  const [modelKey, setModelKey] = useState<ModelKey>(initialModelKey);
  // Editor tabs: every (model, projection) pair opened in this session.
  const [tabs, setTabs] = useState<{ model: ModelKey; alg: Algorithm }[]>([]);
  useEffect(() => {
    setTabs((ts) => (ts.some((t) => t.model === modelKey && t.alg === projectionType)
      ? ts : [...ts, { model: modelKey, alg: projectionType }]));
  }, [modelKey, projectionType]);
  const [colorLayer, setColorLayer] = useState<ColorLayer>('category');
  const [metricK, setMetricK] = useState(initialMetricK);
  // Orbit mode (key O): the mouse rotates the projection about its centre, as in
  // the TF Embedding Projector, instead of starting first-person flight.
  const [orbitMode, setOrbitMode] = useState(false);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (e.repeat || e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return;
      if (t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return;
      if (e.code === 'KeyO') setOrbitMode((o) => !o);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);
  const [probeEnabled, setProbeEnabled] = useState(false);
  const [perf, setPerf] = useState<PerfSample | null>(null);
  const [loadError, setLoadError] = useState<LoadError | null>(null);
  // bumped to fetch the projection again (Retry, or the server coming back)
  const [reloadKey, setReloadKey] = useState(0);
  const [retryIn, setRetryIn] = useState<number | null>(null);
  const [currentFilter, setCurrentFilter] = useState<'all' | 'positive' | 'negative'>('all');
  const [cameraMode, setCameraMode] = useState<'perspective' | 'parallel' | 'twopoint'>('perspective');
  const [fov, setFov] = useState(30);
  const [cameraPreset, setCameraPreset] = useState<'front' | 'top' | 'side' | 'iso' | null>(null);
  const [showXAxis, setShowXAxis] = useState(true);
  const [showYAxis, setShowYAxis] = useState(true);
  const [showZAxis, setShowZAxis] = useState(true);
  const [showGridPlanes, setShowGridPlanes] = useState(true);
  const [showPlaneBackground, setShowPlaneBackground] = useState(true);
  const [mouseSensitivity, setMouseSensitivity] = useState(0.0015); // Default to 1.5
  const [showBottomHud, setShowBottomHud] = useState(true);
  const [isReady, setIsReady] = useState(false);
  // Settings persisted to localStorage. The camera pose is read from a ref so
  // that saving never depends on per-frame state (see handleCameraCoordsChange).
  const settingsRef = useRef<Record<string, unknown>>({});
  const latestCameraRef = useRef<{ x: number; y: number; z: number; rx: number; ry: number; rz: number } | null>(null);
  const persistSettings = useCallback(() => {
    try {
      localStorage.setItem('visualizerSettings', JSON.stringify({
        ...settingsRef.current,
        ...(latestCameraRef.current ? { cameraCoords: latestCameraRef.current } : {}),
      }));
    } catch {
      // storage full or disabled: settings simply are not restored next time
    }
  }, []);
  const [semanticSpace, setSemanticSpace] = useState<SemanticSpace | null>(null);
  const [status, setStatus] = useState<'STABLE' | 'COMPUTING' | 'LOADING' | 'OFFLINE'>('STABLE');
  // datasets imported from the TF Embedding Projector (kept by the server until it restarts)
  const [externals, setExternals] = useState<ExternalDataset[]>([]);
  const [importOpen, setImportOpen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [exporter, setExporter] = useState<FigureExporter | null>(null);

  useEffect(() => {
    fetch('/api/external')
      .then((r) => (r.ok ? r.json() : []))
      .then((list: ExternalDataset[]) => {
        setExternals(list);
        // a restored session may point at an import the server no longer has
        setModelKey((k) => (k.startsWith('ext-') && !list.some((e) => e.key === k) ? 'qwen' : k));
        setProjectionType((a) => (a.startsWith('bm') ? 'umap' : a));
      })
      .catch(() => setExternals([]));
  }, []);

  const changeModel = useCallback((key: ModelKey) => {
    setModelKey(key);
    // bookmarks belong to one imported dataset
    setProjectionType((a) => (a.startsWith('bm') ? 'umap' : a));
  }, []);

  const handleImported = useCallback((ds: ExternalDataset) => {
    setExternals((list) => [...list.filter((e) => e.key !== ds.key), ds]);
    setModelKey(ds.key);
    setProjectionType(ds.bookmarks.length > 0 ? ds.bookmarks[0].id : 'umap');
    setImportOpen(false);
  }, []);

  useEffect(() => {
    let active = true;
    const fetchProjection = async () => {
      setStatus('LOADING');
      let httpStatus: number | undefined;
      try {
        const res = await fetch(`/api/projection/${modelKey}/${projectionType}`);
        if (!res.ok) {
          httpStatus = res.status;
          const body = await res.json().catch(() => ({}));
          throw new Error(typeof body.detail === 'string' ? body.detail : res.statusText);
        }
        const json = await res.json();
        if (active) {
          setSemanticSpace(json);
          setLoadError(null);
          setStatus('STABLE');
        }
      } catch (err) {
        // No placeholder data: an unavailable backend must not look like a result.
        console.error('Failed to load projection:', err);
        if (active) {
          setStatus('OFFLINE');
          setSemanticSpace(null);
          setLoadError(classifyLoadError(err, httpStatus));
        }
      }
    };

    fetchProjection();
    return () => {
      active = false;
    };
  }, [projectionType, modelKey, reloadKey]);

  // While the server is unreachable, ask it every few seconds whether it is back,
  // and load the projection again as soon as it answers.
  useEffect(() => {
    if (loadError?.kind !== 'offline') { setRetryIn(null); return; }
    const PERIOD = 3;
    let left = PERIOD;
    setRetryIn(left);
    const id = window.setInterval(async () => {
      left -= 1;
      if (left > 0) { setRetryIn(left); return; }
      left = PERIOD;
      setRetryIn(0);
      const ok = await fetch('/api/health').then((r) => r.ok).catch(() => false);
      if (ok) setReloadKey((k) => k + 1);
      else setRetryIn(PERIOD);
    }, 1000);
    return () => window.clearInterval(id);
  }, [loadError]);

  // Automation/deep-link camera focus (?focus=&k=&animate=&zoom=): once a dataset
  // containing the requested token has loaded, aim the camera at its local
  // K-neighbourhood via SpaceVisualizer's __focusCamera (local-PCA auto-framing).
  // This reaches views that pointer-lock 6-DOF flight cannot script, so a test
  // run can drive the camera purely from the URL.
  useEffect(() => {
    // An exact ?cam*= pose in the URL takes priority over ?focus=: it's already
    // going to be applied once at scene setup via initialCameraState, and
    // re-framing on top of it here would immediately overwrite that exact pose
    // with an approximate one.
    if (urlFocusToken === null || !semanticSpace || urlCameraState) return;
    const hasToken = semanticSpace.nodes.some(
      (n) => n.label === urlFocusToken || n.token_id === urlFocusToken || n.id === urlFocusToken,
    );
    if (!hasToken) return;
    const focusCamera = (window as any).__focusCamera;
    if (typeof focusCamera !== 'function') return;
    focusCamera(urlFocusToken, metricK, urlFocusAnimate, urlFocusZoom);
  }, [semanticSpace, metricK]);

  useEffect(() => {
    try {
      const stored = localStorage.getItem('visualizerSettings');
      if (stored) {
        const p = JSON.parse(stored);
        if (p.currentFilter) setCurrentFilter(p.currentFilter);
        // A URL automation param for model/algorithm/K wins over the stored
        // session, so a deep link always lands on what it asked for.
        if (p.projectionType && !urlAlgorithm) setProjectionType(p.projectionType);
        if (p.modelKey && !urlModel) setModelKey(p.modelKey);
        if (p.colorLayer) setColorLayer(p.colorLayer);
        if (p.metricK && !urlK) setMetricK(p.metricK);
        if (p.probeEnabled !== undefined) setProbeEnabled(p.probeEnabled);
        if (p.cameraMode) setCameraMode(p.cameraMode);
        if (p.fov) setFov(p.fov);
        if (p.showXAxis !== undefined) setShowXAxis(p.showXAxis);
        if (p.showYAxis !== undefined) setShowYAxis(p.showYAxis);
        if (p.showZAxis !== undefined) setShowZAxis(p.showZAxis);
        if (p.showGridPlanes !== undefined) setShowGridPlanes(p.showGridPlanes);
        if (p.showPlaneBackground !== undefined) setShowPlaneBackground(p.showPlaneBackground);
        if (p.mouseSensitivity !== undefined) setMouseSensitivity(p.mouseSensitivity);
        if (p.showBottomHud !== undefined) setShowBottomHud(p.showBottomHud);
        if (p.cameraCoords && !urlCameraState) {
          // p.cameraCoords has x, y, z, rx, ry, rz. A URL pose wins over the
          // stored session, same as the model/algorithm/k params above.
          setInitialCameraState(p.cameraCoords);
        }
      }
    } catch (e) {
      console.error('Failed to load settings from local storage', e);
    }
    setIsReady(true);
  }, []);

  // Set up periodic save
  useEffect(() => {
    if (!isReady) return;
    
    // Save settings
    const saveState = {
      projectionType,
      modelKey,
      colorLayer,
      metricK,
      probeEnabled,
      currentFilter,
      cameraMode,
      fov,
      showXAxis,
      showYAxis,
      showZAxis,
      showGridPlanes,
      showPlaneBackground,
      mouseSensitivity,
      showBottomHud,
    };
    settingsRef.current = saveState;
    persistSettings();
  }, [
    isReady, currentFilter, cameraMode, fov, showXAxis, showYAxis, showZAxis,
    showGridPlanes, showPlaneBackground, mouseSensitivity, showBottomHud,
    projectionType, modelKey, colorLayer, metricK, probeEnabled
  ]);

  // 'H' toggles the bottom HUD (not while typing). Formulas are typeset by the
  // <Tex> component itself; there is no document-wide MathJax polling.
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key.toLowerCase() === 'h' && document.activeElement?.tagName !== 'INPUT' && document.activeElement?.tagName !== 'TEXTAREA') {
        setShowBottomHud(prev => !prev);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  const handleNodeHovered = useCallback((node: SemanticNode | null) => {
    // Keep reference and re-trigger state only on actual node selection changes
    setActiveNode((prev) => {
      const prevKey = prev?.id ?? prev?.token_id;
      const nextKey = node?.id ?? node?.token_id;
      if (prevKey === nextKey) return prev;
      return node;
    });
  }, []);

  // Refs mirroring the latest values of things the URL-sync settle-timer (below)
  // needs but can't close over fresh, since it's armed from inside a callback
  // that itself isn't re-created every render (handleCameraCoordsChange has an
  // empty dep array, unchanged from before, to keep it referentially stable for
  // SpaceVisualizer's per-frame call).
  const modelKeyRef = useRef(modelKey);
  const projectionTypeRef = useRef(projectionType);
  const metricKRef = useRef(metricK);
  const activeNodeRef = useRef(activeNode);
  useEffect(() => { modelKeyRef.current = modelKey; }, [modelKey]);
  useEffect(() => { projectionTypeRef.current = projectionType; }, [projectionType]);
  useEffect(() => { metricKRef.current = metricK; }, [metricK]);
  useEffect(() => { activeNodeRef.current = activeNode; }, [activeNode]);

  const lastCameraCoordsRef = useRef<{ x: number; y: number; z: number; rx: number; ry: number; rz: number } | null>(null);
  const cameraSettleTimerRef = useRef<number | undefined>(undefined);
  const shownCameraRef = useRef<{ x: number; y: number; z: number } | null>(null);
  const lastDisplayRef = useRef(0);

  // Keep the address bar in sync with where navigation (WASD, gamepad, orbit
  // steps, clicking a word) has actually landed, so the current view is always a
  // copy-pasteable link. Carries two things: the ?model=&algorithm=&k=&focus= shape
  // __focusCamera already reads on load (an approximate re-frame of the nearest
  // token), *and* the exact ?camX=&camY=&camZ=&camRX=&camRY=&camRZ= pose, so sharing
  // a link reproduces exactly what was on screen -- including a free-fly view
  // centred on no particular token, which ?focus= alone can't express.
  //
  // Fed every frame (via onCameraCoordsChange -> handleCameraCoordsChange), not
  // keyed off activeNode: the reticle's nearest token only changes when the
  // camera crosses into another token's neighbourhood, so an activeNode-keyed
  // sync would miss most free-fly motion and leave camX/camY/camZ stale. Instead
  // each incoming frame's coords are epsilon-compared against the last URL-written
  // pose, and a 500ms settle-timer is reset on every meaningful change -- so the
  // URL only commits once motion has actually paused, rather than thrashing at
  // 60fps. Uses replaceState (not pushState), so this never grows browser history
  // or wires up the Back button; it only ever updates the current entry in place.
  const DISPLAY_INTERVAL_MS = 100;
  const POS_EPSILON = 0.01;
  const ROT_EPSILON = 0.001;
  const handleCameraCoordsChange = useCallback((coords: { x: number; y: number; z: number; rx: number; ry: number; rz: number }) => {
    // Called by SpaceVisualizer on every rendered frame. The pose goes to a ref;
    // React state (only the X/Y/Z readout in the left sidebar uses it) is updated
    // at most DISPLAY_INTERVAL_MS apart and only when the readout would change.
    // Setting state here on every frame re-rendered the whole App tree 60 times a
    // second, which was the main cause of the viewer's sluggishness.
    latestCameraRef.current = coords;
    const now = performance.now();
    const shown = shownCameraRef.current;
    if (now - lastDisplayRef.current >= DISPLAY_INTERVAL_MS &&
        (!shown || Math.abs(coords.x - shown.x) >= 0.005 || Math.abs(coords.y - shown.y) >= 0.005 ||
         Math.abs(coords.z - shown.z) >= 0.005)) {
      lastDisplayRef.current = now;
      shownCameraRef.current = { x: coords.x, y: coords.y, z: coords.z };
      setCameraCoords(shownCameraRef.current);
    }

    const last = lastCameraCoordsRef.current;
    const changed =
      !last ||
      Math.abs(coords.x - last.x) > POS_EPSILON ||
      Math.abs(coords.y - last.y) > POS_EPSILON ||
      Math.abs(coords.z - last.z) > POS_EPSILON ||
      Math.abs(coords.rx - last.rx) > ROT_EPSILON ||
      Math.abs(coords.ry - last.ry) > ROT_EPSILON ||
      Math.abs(coords.rz - last.rz) > ROT_EPSILON;
    if (!changed) return;
    lastCameraCoordsRef.current = coords;

    if (cameraSettleTimerRef.current !== undefined) {
      window.clearTimeout(cameraSettleTimerRef.current);
    }
    cameraSettleTimerRef.current = window.setTimeout(() => {
      const settled = lastCameraCoordsRef.current;
      if (!settled) return;
      const params = new URLSearchParams();
      params.set('model', modelKeyRef.current);
      params.set('algorithm', projectionTypeRef.current);
      params.set('k', String(metricKRef.current));
      const node = activeNodeRef.current;
      const focusVal = node ? (node.label ?? node.token_id ?? node.id) : undefined;
      if (focusVal !== undefined) params.set('focus', String(focusVal));
      params.set('camX', settled.x.toFixed(4));
      params.set('camY', settled.y.toFixed(4));
      params.set('camZ', settled.z.toFixed(4));
      params.set('camRX', settled.rx.toFixed(4));
      params.set('camRY', settled.ry.toFixed(4));
      params.set('camRZ', settled.rz.toFixed(4));
      const newSearch = `?${params.toString()}`;
      if (newSearch !== window.location.search) {
        window.history.replaceState(null, '', `${window.location.pathname}${newSearch}`);
      }
      persistSettings(); // the settled pose is restored on the next visit
    }, 500);
  }, []);

  const handleFPSUpdate = useCallback((newFps: number) => {
    setFps(newFps);
  }, []);

  const handleCameraPresetApplied = useCallback(() => {
    setCameraPreset(null);
  }, []);

  // Front (XY) and Top (XZ) are flat reads of a plane: they switch to the parallel
  // camera and hide the depth axis (Z for XY, Y for XZ), which would otherwise be a
  // line pointing straight at the viewer. The next preset restores what they changed,
  // unless the user has since set the mode or that axis by hand.
  const presetRestoreRef = useRef<{ mode: typeof cameraMode; axis: 'y' | 'z'; axisWasOn: boolean } | null>(null);
  const applyPreset = useCallback((preset: 'front' | 'top' | 'side' | 'iso') => {
    const prev = presetRestoreRef.current;
    presetRestoreRef.current = null;
    if (prev) {
      setCameraMode(prev.mode);
      (prev.axis === 'z' ? setShowZAxis : setShowYAxis)(prev.axisWasOn);
    }
    if (preset === 'front' || preset === 'top') {
      const axis = preset === 'front' ? 'z' : 'y';
      presetRestoreRef.current = {
        mode: prev ? prev.mode : cameraMode,
        axis,
        axisWasOn: prev?.axis === axis ? prev.axisWasOn : axis === 'z' ? showZAxis : showYAxis,
      };
      setCameraMode('parallel');
      (axis === 'z' ? setShowZAxis : setShowYAxis)(false);
    }
    setCameraPreset(preset);
  }, [cameraMode, showYAxis, showZAxis]);
  const userCameraModeChange = useCallback((m: typeof cameraMode) => {
    presetRestoreRef.current = null;
    setCameraMode(m);
  }, []);
  const userShowYAxisChange = useCallback((v: boolean) => {
    if (presetRestoreRef.current?.axis === 'y') presetRestoreRef.current = null;
    setShowYAxis(v);
  }, []);
  const userShowZAxisChange = useCallback((v: boolean) => {
    if (presetRestoreRef.current?.axis === 'z') presetRestoreRef.current = null;
    setShowZAxis(v);
  }, []);

  const tabLabel = (m: ModelKey, a: Algorithm) => {
    const ext = externals.find((e) => e.key === m);
    const alg = ext?.bookmarks.find((b) => b.id === a)?.label ?? ALG_TAB[a as string] ?? a;
    return `${ext ? ext.name : MODEL_TAB[m] ?? m} \u00b7 ${alg}`;
  };
  const activeTabId = `${modelKey}|${projectionType}`;
  const commandParts = [tabLabel(modelKey, projectionType), `K = ${metricK}`, `N = ${semanticSpace?.meta?.total_tokens ?? '…'}`];

  return (
    <>
    <Workbench
      commandParts={commandParts}
      onImportClick={() => setImportOpen(true)}
      onExportClick={() => setExportOpen(true)}
      onNewTab={() => {
        // open the first projection of the current model that has no tab yet
        const order: Algorithm[] = ['umap', 'tsne', 'tsne_p30', 'pca', 'isomap', 'pca_nc'];
        const next = order.find((a) => !tabs.some((t) => t.model === modelKey && t.alg === a));
        if (next) setProjectionType(next);
      }}
      tabs={tabs.map((t) => ({ id: `${t.model}|${t.alg}`, label: tabLabel(t.model, t.alg) }))}
      activeTab={activeTabId}
      onSelectTab={(id) => {
        const [m, a] = id.split('|') as [ModelKey, Algorithm];
        if (m !== modelKey) changeModel(m);
        setProjectionType(a);
      }}
      onCloseTab={(id) => {
        setTabs((ts) => {
          const i = ts.findIndex((t) => `${t.model}|${t.alg}` === id);
          const rest = ts.filter((_, k) => k !== i);
          if (id === activeTabId && rest.length) {
            const next = rest[Math.max(0, i - 1)];
            if (next.model !== modelKey) changeModel(next.model);
            setProjectionType(next.alg);
          }
          return rest.length ? rest : ts;
        });
      }}
      left={
      <SidebarLeft
          modelName={semanticSpace?.meta?.model ?? 'n/a'}
          loadError={loadError}
          modelKey={modelKey}
          onModelKeyChange={changeModel}
          externals={externals}
          onImportClick={() => setImportOpen(true)}
          projectionType={projectionType}
          onProjectionTypeChange={setProjectionType}
          colorLayer={colorLayer}
          onColorLayerChange={setColorLayer}
          metricK={metricK}
          kMax={semanticSpace?.meta?.K_slider_max ?? 20}
          onMetricKChange={setMetricK}
          probeEnabled={probeEnabled}
          onProbeEnabledChange={setProbeEnabled}
          perf={perf}
          embeddingDim={semanticSpace?.meta?.embedding_dim ?? 0}
          totalTokens={semanticSpace?.meta?.total_tokens ?? 0}
          fps={fps}
          coords={cameraCoords}
          currentFilter={currentFilter}
          onFilterChange={setCurrentFilter}
          cameraMode={cameraMode}
          onCameraModeChange={userCameraModeChange}
          fov={fov}
          onFovChange={setFov}
          onApplyPreset={applyPreset}
          showXAxis={showXAxis}
          onShowXAxisChange={setShowXAxis}
          showYAxis={showYAxis}
          onShowYAxisChange={userShowYAxisChange}
          showZAxis={showZAxis}
          onShowZAxisChange={userShowZAxisChange}
          showGridPlanes={showGridPlanes}
          onShowGridPlanesChange={setShowGridPlanes}
          showPlaneBackground={showPlaneBackground}
          onShowPlaneBackgroundChange={setShowPlaneBackground}
          mouseSensitivity={mouseSensitivity}
          onMouseSensitivityChange={setMouseSensitivity}
          showBottomHud={showBottomHud}
          onShowBottomHudChange={setShowBottomHud}
          status={status}
        />
      }
      right={
      <SidebarRight
        activeNode={activeNode}
        nodes={semanticSpace?.nodes ?? null}
        metricK={metricK}
        probeEnabled={probeEnabled}
        modelKey={modelKey}
      />
      }
      editor={
        <>
        {isReady && (
          <SpaceVisualizer
            colorLayer={colorLayer}
            heatK={metricK}
            probeEnabled={probeEnabled}
            probeK={metricK}
            onPerfUpdate={setPerf}
            projectionType={projectionType}
            currentFilter={currentFilter}
            cameraMode={cameraMode}
            fov={fov}
            onNodeHovered={handleNodeHovered}
            onCameraCoordsChange={handleCameraCoordsChange}
            onFPSUpdate={handleFPSUpdate}
            cameraPreset={cameraPreset}
            onCameraPresetApplied={handleCameraPresetApplied}
            showXAxis={showXAxis}
            showYAxis={showYAxis}
            showZAxis={showZAxis}
            showGridPlanes={showGridPlanes}
            showPlaneBackground={showPlaneBackground}
            mouseSensitivity={mouseSensitivity}
            orbitMode={orbitMode}
            onExporterReady={setExporter}
            initialCameraState={initialCameraState}
            data={semanticSpace}
          />
        )}




        {loadError && status === 'OFFLINE' && (
          <div data-hud="load-error" className="absolute inset-0 z-30 flex items-center justify-center p-6 bg-[#fcfcfc]/80 overflow-auto">
            <ErrorNotice error={loadError}>
              <div className="flex items-center gap-3 mt-1.5">
                <button type="button" onClick={() => setReloadKey((k) => k + 1)}
                  className="h-[28px] px-3 flex items-center justify-center optical-center border border-[#b91c1c] rounded-[3px] bg-white text-[#b91c1c] text-[12px] font-bold hover:bg-[#b91c1c] hover:text-white">
                  <span className="cap-box">Retry now</span>
                </button>
                {loadError.kind === 'offline' && retryIn !== null && (
                  <span className="text-[11px] text-[#7f1d1d]">{retryIn > 0 ? `Checking again in ${retryIn} s` : 'Checking...'}</span>
                )}
              </div>
            </ErrorNotice>
          </div>
        )}

        {status === 'LOADING' && (
          // the cloud on screen still belongs to the previous tab until the new projection arrives
          <div data-hud="loading" className="ensy-delayed-fade absolute inset-0 z-30 flex items-center justify-center bg-white/60 pointer-events-none">
            <div className="bg-white border border-[#111111] rounded-[4px] shadow-[3px_3px_0px_rgba(0,0,0,1)] px-4 h-[34px] flex items-center font-sans text-[12px] optical-center">
              <span className="cap-box">Computing {tabLabel(modelKey, projectionType)}...</span>
            </div>
          </div>
        )}

        {showBottomHud && (
          <BottomHUD orbitMode={orbitMode} onOrbitModeChange={setOrbitMode} />
        )}
        </>
      }
      bottomTabs={[
        {
          id: 'metrics',
          label: 'Co-ranking Metrics',
          content: (
        <MetricsPanel
          docked
          meta={semanticSpace?.meta ?? null}
          metricK={metricK}
          colorLayer={colorLayer}
          probeEnabled={probeEnabled}
          error={loadError}
          loading={status === 'LOADING'}
        />
          ),
        },
      ]}
    />
    {importOpen && <ImportDialog onClose={() => setImportOpen(false)} onImported={handleImported} />}
    {exportOpen && (
      <ExportFigureDialog exporter={exporter} space={semanticSpace} colorLayer={colorLayer} metricK={metricK}
        defaultTitle={tabLabel(modelKey, projectionType)} fileStem={`ensy_${modelKey}_${projectionType}`}
        onClose={() => setExportOpen(false)} />
    )}
    </>
  );
}
