export interface Coords3D {
  x2d: number;
  y2d: number;
  x3d: number;
  y3d: number;
  z3d: number;
}

export interface Neighbor {
  label: string;
  cosine_similarity: number;
}

/** The four models of the paper, or a dataset imported from the TF Embedding Projector. */
export type ModelKey = 'gpt2' | 'qwen' | 'gemma2' | 'bert' | 'roberta' | 'modernbert' | `ext-${string}`;
/** ENSy's projections, or a Projector bookmark of an imported dataset (measured as given). */
export type Algorithm = 'umap' | 'tsne' | 'tsne_p30' | 'pca' | 'isomap' | 'pca_nc' | `bm${number}`;

/** A dataset imported from the TF Embedding Projector (GET /api/external). */
export interface ExternalDataset {
  key: `ext-${string}`;
  name: string;
  N: number;
  dim: number;
  label_column: string | null;
  partition_column: string | null;
  categories: string[];
  bookmarks: { id: `bm${number}`; label: string; kind: string; dims: number }[];
}
export type ColorLayer = 'category' | 'heat';

/** One step of a prepared camera walkthrough (see PresentationRemote.tsx). Drives the
 *  same __focusCamera auto-framing the ?focus= URL parameter uses, so a presenter can
 *  step through a scripted sequence of tokens with a gamepad instead of typing URLs.
 *  Scoped to the model/algorithm active when it was captured -- it is not applied if a
 *  different dataset is loaded when the step is reached. */
export interface PresentationStep {
  id: string;
  tokenId?: number;
  label: string;
  k?: number;
  zoom?: number;
}

export interface SemanticNode {
  id?: number;
  token_id: number;
  label: string;
  /** reference partition: content_noun | content_verb | function_word */
  cluster: string;
  color: string;
  coords: Coords3D;
  top5_neighbors: Neighbor[];
  /** node ids ordered by high-dimensional rank (rank 1..K_max) */
  hd_neighbors?: number[];
  /** node ids ordered by projected rank (rank 1..K_max) */
  ld_neighbors?: number[];
  /** B_NX,i(K) keyed by K */
  b_nx_local?: Record<string, number>;
}

export interface CorankingCurvePoint {
  K: number;
  N: number;
  trustworthiness: number;
  continuity: number;
  U_P: number;
  U_N: number;
  U_X: number;
  Q_NX: number;
  B_NX: number;
  LCMC: number;
  R_NX: number;
  B_TC: number;
}

export interface SemanticMeta {
  model: string;
  model_key?: ModelKey;
  algorithm?: Algorithm;
  params?: Record<string, unknown>;
  diagnostics?: Record<string, unknown>;
  embedding_dim: number;
  total_tokens: number;
  dataset_hash?: string;
  dataset_frozen?: boolean;
  dataset_note?: string | null;
  reduced_sample?: boolean;
  K_main?: number;
  K_curve?: number[];
  metrics?: CorankingCurvePoint[];
  /** Every K from 1 to K_slider_max (the viewer's K slider). */
  K_slider_max?: number;
  metrics_all?: CorankingCurvePoint[];
  silhouette_projected?: number;
  silhouette_projected_2d?: number;
  /** Scope measures beyond co-ranking (ensy/quality.py). */
  quality?: ProjectionQuality;
  category_colors?: Record<string, string>;
}

export interface ProjectionQuality {
  /** Scale-normalised stress (lower is better, 0..1). */
  stress_sn: number;
  stress_alpha: number;
  /** Spearman correlation of all pairwise distances (higher is better). */
  distance_spearman: number;
  /** Davies-Bouldin index of the reference partition (lower is better); null without a partition. */
  davies_bouldin: number | null;
  /** Pearson correlation of log local radius, original vs projection, per K. */
  density: { K: number; density_pearson: number }[];
}

export interface SemanticSpace {
  meta: SemanticMeta;
  nodes: SemanticNode[];
}

export interface ProbeSets {
  selected: number;
  K: number;
  true: Set<number>;
  false: Set<number>;
  missing: Set<number>;
}

/** Probe for node i: T = N_K ∩ n_K, F = n_K \ N_K, M = N_K \ n_K (plan 9.7). */
export function probeSets(node: SemanticNode, K: number): ProbeSets | null {
  if (node.id === undefined || !node.hd_neighbors || !node.ld_neighbors) return null;
  const hi = new Set(node.hd_neighbors.slice(0, K));
  const lo = new Set(node.ld_neighbors.slice(0, K));
  return {
    selected: node.id,
    K,
    true: new Set([...lo].filter((j) => hi.has(j))),
    false: new Set([...lo].filter((j) => !hi.has(j))),
    missing: new Set([...hi].filter((j) => !lo.has(j))),
  };
}
