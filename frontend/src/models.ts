// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

export type {
  Annotation,
  DashStyle,
  FilterEntry,
  GridMode,
  HoverMode,
  InterpMode,
  LegendPos,
  LineMode,
  MarkerSymbol,
  PlotConfig,
  ScaleType,
  Shape,
  YAxisConfig,
} from "./lib/generated/plot-config.generated";

export type {
  SettingsDictEntry,
  SettingsDictField,
  SettingsField,
  SettingsGetResponse,
  SettingsGroup,
  SettingsPanelState,
  SettingsSchema,
  SettingsSchemaNode,
  SettingsValueMetaEntry,
  SettingsWidget,
  SettingsWriteResponse,
} from "./lib/shell/settings-panel";
import type { SettingsPanelState } from "./lib/shell/settings-panel";
import type { ColumnMetadata } from "./lib/generated/column-metadata.generated";
import type { SignalSummary } from "./lib/shared/signal-description";
import type { VersusState } from "./lib/plot/config/profile";
import type { ThemeChoice } from "./lib/shell/theme";

export type { ColumnMetadata, TransformType } from "./lib/generated/column-metadata.generated";

// group_unit is not part of the backend model: the dojo router derives it from
// unit/dimension when it builds the manifest.
export type ColumnMeta = ColumnMetadata & { group_unit?: string };

// ---------------------------------------------------------------------------
// Backend API shapes
// ---------------------------------------------------------------------------

export interface TimelineBin {
  t: number;
  label: string;
  n_success: number;
  n_failed: number;
  n_error: number;
  n_running: number;
  n_pending: number;
}

export interface ChangelogSection {
  title: string | null;
  bullets: string[];
}

export interface ChangelogEntry {
  version: string;
  date: string | null;
  sections: ChangelogSection[];
  is_new: boolean;
}

// whether the entries reach the newest release, there is a newer one whose notes
// could not be fetched, or the server could not ask what the newest is
export type ChangelogStatus = "current" | "notes_unavailable" | "unchecked";

export interface ChangelogResponse {
  entries: ChangelogEntry[];
  installed_version: string;
  latest_version: string | null;
  update_available: boolean;
  show_whats_changed: boolean;
  is_localhost: boolean;
  status: ChangelogStatus | null;
  error: string | null;
}

export interface JobStatus {
  n_done: number;
  n_success: number;
  n_failed: number;
  n_error: number;
  n_remaining: number;
  n_trial: number;
  progress: number;
  success_tns: string[];
  failure_tns: string[];
  error_tns: string[];
  last_success_tn: number | null;
  last_failure_tn: number | null;
  last_error_tn: number | null;
  padding_style: string;
  throughput: string;
  avg_duration: string;
  elapsed: string;
  start_time: string;
  time_remaining: string;
  end_time: string;
  is_complete: boolean;
  timeline?: TimelineBin[];
  error?: string;
}

export interface StepStatus {
  started: string | null;
  elapsed: number | null;
}

// the settings a requirement was registered with. `every` is null for a check only at the end of a trial
export interface RequirementSettings {
  every: number | null;
  terminate_on_fail: boolean;
  terminate_on_pass: boolean;
  latch_on_fail: boolean;
  latch_on_pass: boolean;
}

export interface RequirementResult extends RequirementSettings {
  name: string;
  passed: boolean;
  message: string;
  decided_at: number;
}

export interface TrialStatus {
  trial_num: number;
  step: "pending" | "generating" | "solving" | "done";
  completion: "incomplete" | "success" | "failure" | "terminated" | "error";
  pending: StepStatus;
  generating: StepStatus;
  solving: StepStatus;
  requirements: RequirementResult[];
  requirements_passed: boolean | null;
  metrics: MetricResult[];
  // what an optimization's objective gave this trial, null for any other job or a trial with no score
  score?: number | null;
}

// a number measured at the end of a trial. `value` and the limits are already in `unit`
export interface MetricResult {
  name: string;
  value: number | null;
  unit: { name: string } | null;
  lower: number | null;
  upper: number | null;
  message: string;
}

// an input, metric, or requirement of the Mosaic's correlation matrix. `key` is unique, such as `input:mass`
export interface CorrelationColumn {
  key: string;
  kind: "input" | "metric" | "requirement";
  name: string;
  label: string;
  // of an input, which pickers list inputs under
  category?: string | null;
  unit: string | null;
  lower: number | null;
  upper: number | null;
  // whether it is an optimization's scores
  is_score?: boolean;
  // which way is better, as the metric declared it or the optimization searches for its scores
  direction?: "minimize" | "maximize" | null;
  // whether it holds numbers, which a categorical input's choices are not
  numeric?: boolean;
  // what it holds, which the pickers show beside its name
  description?: string | null;
}

// a conversion into `unit`. `converted = value * scale + offset`
export interface UnitConversion {
  unit: string;
  scale: number;
  offset: number;
}

// what a value recorded in one unit can be shown in. `dimension` picks the unit filter's groups to offer
export interface UnitConversions {
  dimension: string | null;
  conversions: UnitConversion[];
}

// by the unit a value was recorded in
export type MetricConversions = Record<string, UnitConversions>;

export interface Correlation {
  input: string;
  output: string;
  r: number;
  trials: number;
  // the size `r` has to reach to stand out from chance
  noise_floor: number;
}

export interface CorrelationReport {
  // why there is nothing to show, or empty
  reason: string;
  // what the matrix leaves out that a reader might look for, or empty
  note: string;
  inputs: CorrelationColumn[];
  outputs: CorrelationColumn[];
  pairs: Correlation[];
}

// the shapes of curve the Mosaic fits to a pair
export type FitKind = "linear" | "quadratic" | "cubic" | "exponential" | "logarithmic" | "power";

// a point every curve passes through
export interface FitPoint {
  x: number;
  y: number;
}

// each x, within the data, at which a curve is at a level such as a limit
export interface Crossing {
  level: string;
  y: number;
  x: number[];
}

export interface Fit {
  kind: FitKind;
  equation: string;
  // the equation as TeX
  tex: string;
  r2: number | null;
  adjusted_r2: number | null;
  // for a curve held to a point, the R² of the same curve without it
  free_r2: number | null;
  x: number[];
  y: number[];
  crossings: Crossing[];
}

export interface FitReport {
  fits: Fit[];
  // why each kind the data cannot take cannot be fitted
  unavailable: Partial<Record<FitKind, string>>;
}

// what one trial drew of an input
export interface InputDraw {
  trial: string;
  // the number drawn, in the unit the input was declared in, or a categorical input's choice
  value: number | string;
  z_score: number | null;
  percentile: number | null;
  // the nominal trial, which was not drawn at random
  nominal: boolean;
}

// an input's distribution, with nothing sampled, and what each trial drew of it
export interface InputDraws {
  column: CorrelationColumn;
  distribution: DistEntry;
  draws: InputDraw[];
}

// one trial's point on a pair's plot
export interface TrialPoint {
  trial: string;
  x: number;
  y: number;
  passed: boolean | null;
}

// the trials behind one cell of the matrix
export interface PairPoints {
  input: CorrelationColumn;
  output: CorrelationColumn;
  trials: string[];
  x: number[];
  y: number[];
  passed: boolean[] | null;
  // plotted and not counted, or null when the nominal trial lacks either value
  nominal: TrialPoint | null;
}

// how much one output depends on one input in any way, from 0 to 1
export interface AnyEffect {
  input: string;
  output: string;
  strength: number;
  p_value: number;
  trials: number;
  // whether unrelated columns would rarely reach this strength
  stands_out: boolean;
}

export interface AnyEffectReport {
  reason: string;
  pairs: AnyEffect[];
}

// one term of a rule of thumb, and the share explained with it and those before it
export interface RuleStep {
  term: string;
  tex: string;
  inputs: string[];
  explained: number;
}

// how much a rule's formula changes as an input goes from low to high, and the change in the leading input that does
// the same
export interface InputEffect {
  input: string;
  low: number;
  high: number;
  effect: number;
  matches: number | null;
}

export interface PassRule {
  condition: string;
  // the condition as TeX, in pieces it can be broken between
  tex: string[];
  right: number;
  trials: number;
  guessing: number;
  // for a pass or fail, the score above which the formula calls a trial a pass
  threshold: number | null;
}

export interface Rule {
  equation: string;
  // the whole formula as TeX, outcome included, in pieces it can be broken between
  tex: string[];
  // how the formula was found: the steps taken, in order, with the numbers of this search
  method: string[];
  scaling: boolean;
  explained: number;
  steps: RuleStep[];
  effects: InputEffect[];
  interactions: [string, string][];
  pass_rule: PassRule | null;
  measured: number[];
  predicted: number[];
  nominal_predicted: number | null;
}

export interface RuleReport {
  output: CorrelationColumn;
  reason: string;
  rule: Rule | null;
  trials: string[];
  passed: boolean[] | null;
  // at what the rule says of it across and what it measured up
  nominal: TrialPoint | null;
}

// inputs and how much of a metric's variation they explain together, from 0 to 1
export interface RankedGroup {
  // the last is the one the group loses least without, and so on back to the first
  inputs: CorrelationColumn[];
  // what the first explains, then the first two, and so on to the whole group
  shares: number[];
  trials: number;
  // whether the last input adds more than an unrelated one would be likely to
  beyond_chance: boolean;
}

// the groups of one size, as far as the search for them has come
export interface GroupRanking {
  reason: string;
  size: number;
  largest: number;
  // while searching, those of the search before, if there was one
  groups: RankedGroup[];
  searching: boolean;
  done: number;
  total: number;
  searched: number;
  possible: number;
  // whether every group of the size is tried, and not only those grown from the best smaller ones
  every: boolean;
}

// the pieces of the line along which a surface is at one value, none when it is not there among the trials
export interface Contour {
  level: string;
  value: number;
  x: number[][];
  y: number[][];
}

export interface SurfaceFit {
  equation: string;
  tex: string[];
  explained: number;
  contours: Contour[];
}

// a metric over two inputs
export interface TradeOff {
  first: CorrelationColumn;
  second: CorrelationColumn;
  output: CorrelationColumn;
  trials: string[];
  x: number[];
  y: number[];
  value: number[];
  passed: boolean[] | null;
  nominal: TrialPoint | null;
  nominal_value: number | null;
  surface: SurfaceFit | null;
}

// how often something happened over the trials, and the range its probability lies in
export interface Share {
  count: number;
  trials: number;
  probability: number;
  low: number;
  high: number;
}

// what a share of all possible trials stays under and over
export interface MetricBound {
  column: CorrelationColumn;
  limits_vary: boolean;
  under: number | null;
  over: number | null;
  trials: number;
  // ended trials the bound says nothing about
  left_out: number;
}

// a requirement is met, or is not: open while there are too few trials to tell, missed when they show it falls short
export type Verdict = "met" | "open" | "missed";

// a requirement's settings across a job's trials. `varies` names those that differ between trials, whose value
// here is the first's
export interface CheckSettings extends RequirementSettings {
  varies: string[];
}

export interface RequirementRate {
  checks: CheckSettings | null;
  requirement: string;
  passed: number;
  trials: number;
  pass_rate: number;
  // the least and the most the probability of passing is, each by itself at the confidence asked for
  lower_bound: number;
  upper_bound: number;
  // finished trials that gave the requirement no verdict
  no_verdict: number;
  // how many of `of_trials` could fail and still meet it. `of_trials` is `trials`, or when even all of those
  // passing would not meet it, the fewest that could
  of_trials: number;
  allowed: number;
  verdict: Verdict;
  // further trials that would meet it, for an open one, and how many of those may fail
  more: number | null;
  more_failures: number | null;
}

export interface RequirementsReport {
  reason: string;
  coverage: number;
  confidence: number;
  // the fewest failures the trials needed are planned around, and the fewest trials that can meet it with them
  allowed_failures: number;
  needed: number;
  // the random trials counted, and what could fail, as for a requirement
  trials: number;
  of_trials: number;
  allowed: number;
  errored: number;
  errors_fail: boolean;
  requirements: RequirementRate[];
}

export interface BoundsReport {
  reason: string;
  coverage: number;
  confidence: number;
  // the fewest trials a bound of this coverage takes
  needed: number;
  metrics: MetricBound[];
}

export interface MetricValues {
  column: CorrelationColumn;
  values: number[];
  nominal: number | null;
  // a value asked about, in the recorded unit, and the trials at or under it
  at: number | null;
  at_or_under: Share | null;
}

export interface TrialManifest {
  trials: string[];
}

export interface TrialMediaFile {
  name: string;
  fps: number | null;
  mtime: number;
}

export interface TrialMediaResponse {
  files: TrialMediaFile[];
}

export interface LogEntry {
  timestamp: number; // ms epoch
  level: string;
  pathname: string;
  lineno: number | null;
  message: string;
}

export interface TrialLogsResponse {
  filename: string | null;
  entries: LogEntry[];
}

// the signals of the open trial, shared with SensAI so it can check the names it uses
export type ColumnManifest = Pick<
  TrialDataResponse["columns"],
  "all" | "rotatable_vectors" | "available_quats"
> & {
  // what the signals that say are, so SensAI can search them by it
  column_metadata?: Record<string, SignalSummary>;
};

export interface TrialDataResponse {
  columns: {
    all: string[];
    rotatable_vectors: string[];
    available_quats: string[];
    column_metadata: Record<string, ColumnMeta>;
  };
  data: Record<string, number[]>;
  filter_errors?: string[];
}

// ---------------------------------------------------------------------------
// Filter stack (per-signal server-side transformations)
// ---------------------------------------------------------------------------

export interface FilterParamSchema {
  name: string;
  type:
    | "float"
    | "int"
    | "bool"
    | "string"
    | "col"
    | "quat_col"
    | "vec_col"
    | "select"
    // a value of the signal the filter's whereCol names
    | "col_value";
  // whether the box may be left blank
  nullable?: boolean;
  default: number | boolean | string | null;
  options?: string[];
  min?: number;
  max?: number;
  exclusive_min?: number;
  exclusive_max?: number;
}

export interface UnitGroup {
  label: string;
  units: string[];
  dimension?: string;
}

export interface FilterSchema {
  type: string;
  label: string;
  description: string;
  category?: string;
  params: FilterParamSchema[];
  unit_groups?: UnitGroup[];
}

// ---------------------------------------------------------------------------
// Distribution viewer
// ---------------------------------------------------------------------------

export type DistChartType =
  | "continuous"
  | "discrete"
  | "categorical"
  | "permutation"
  | "none";

export interface DistEntry {
  name: string;
  dist_type: string;
  category: string;
  units: string;
  nominal: number | null;
  nominal_label: string | null;
  sampled_value: number | null;
  sampled_values: number[] | null;
  sampled_labels: string[] | null;
  sampled_permutations: (string | number)[][] | null;
  z_score: number | null;
  percentile: number | null;
  is_discrete: boolean;
  chart_type: DistChartType;
  pdf_x: number[];
  pdf_y: number[];
  cdf_x: number[];
  cdf_y: number[];
  cat_labels: string[];
  cat_probs: number[];
  params: Record<string, string | number | boolean>;
}

export interface DistsResponse {
  entries: DistEntry[];
}

// PlotConfig and related types are generated from plot_config.py - see the
// re-exports at the top of this file and lib/generated/plot-config.generated.ts.

// ---------------------------------------------------------------------------
// Notification history
// ---------------------------------------------------------------------------

export interface NotificationEntry {
  id: number;
  message: string;
  type: "success" | "error" | "info";
  timestamp: number;
  read: boolean;
}

// ---------------------------------------------------------------------------
// Alpine store shape (used for typed store access across components)
// ---------------------------------------------------------------------------

export interface DojoStore extends SettingsPanelState {
  changelogOpen: boolean;
  changelogLoading: boolean;
  changelogError: string;
  changelogNotice: string;
  changelogEntries: ChangelogEntry[];
  changelogInstalledVersion: string;
  changelogLatestVersion: string | null;
  changelogUpdateAvailable: boolean;
  changelogShowWhatsChanged: boolean;
  fetchChangelog(): Promise<void>;
  openChangelog(): void;
  closeChangelog(): Promise<void>;
  jumpToChangelogVersion(version: string): void;
  setShowWhatsChanged(value: boolean): Promise<void>;

  isPageReady: boolean;
  isFullscreen: boolean;
  // the theme chosen in the picker (lib/shell/theme.ts)
  theme: ThemeChoice;
  setTheme(choice: ThemeChoice): void;
  overlayCount: number;
  // whether the page keeps room beside itself for the table of contents sidebar (lib/shell/toc.ts)
  tocDocked: boolean;
  // the same for SensAI's sidebar on the right (sensai.ts)
  sensaiDocked: boolean;
  // whether the page opened straight into an overlay that covers it (base.html), until that is closed
  pageCovered: boolean;
  // set by the trial viewer, null on every other page
  columnManifest: ColumnManifest | null;
  // versus mode as the trial viewer has it, which SensAI sends with a message
  // and changes through a reply; null on every other page
  versus: VersusState | null;
  // the number of the trial open in the trial viewer, which SensAI sends with a
  // message; null on every other page
  trialNum: number | null;
  // whether a quick tour is being offered or played
  readonly quickTour: boolean;
  // the tours with an offer not yet answered, and whether one is playing
  tourOffers: string[];
  tourPlaying: boolean;
  // whether the Signal Lab covers the trial viewer
  labOpen: boolean;
  loadStartTime: number;
  isComplete: boolean;
  isMuted: boolean;
  isAutoRefresh: boolean;
  isConnected: boolean;
  _wasConnected: boolean | null;
  _failedChecks: number;
  globalToast: {
    show: boolean;
    message: string;
    type: "success" | "error" | "info";
  };
  isSyncing: boolean;
  syncProgress: number;
  secondsSinceUpdate: number;
  lastUpdate: number | null;
  source: EventSource | null;

  showPhrase: boolean;
  loadingIndex: number;
  loadingInterval: ReturnType<typeof setInterval> | null;
  loadingPhrases: string[];

  notifications: NotificationEntry[];
  unreadCount: number;
  notifOpen: boolean;
  notifTick: number;

  // trial numbers with a failed/errored outcome, shared across every page
  // that colors something by trial status (mosaic tiles, the trial-viewer
  // versus-selector chips) so each doesn't independently re-derive it from
  // its own copy of the job status payload.
  failureTrialNums: number[];
  errorTrialNums: number[];

  init(): void;
  _installPlotlyLogCapture(): void;
  toast(message: string, type?: "success" | "error" | "info"): void;
  // true when the text was copied (a toast says so either way)
  copyText(text: string, successMsg?: string): Promise<boolean>;
  _setConnected(connected: boolean): void;
  _applyHealthCheck(ok: boolean): void;
  checkServerHealth(): Promise<void>;
  setPageReady(val: boolean, force?: boolean): void;
  startLoadingMessages(): void;
  stopLoadingMessages(): void;
  toggleFullscreen(): void;
  exitFullscreen(): void;
  toggleMute(): void;
  openLander(): Promise<void>;
  toggleAuto(): void;
  startGlobalSync(): void;
  stopGlobalSync(): void;
  startSync(): void;
  setSyncProgress(val: number): void;
  endSync(timestamp: number, isComplete: boolean): void;
  updateSync(timestamp: number, isComplete?: boolean): void;
  applyJobOutcomes(data: JobStatus | undefined): void;
  _saveNotifications(): void;
  addNotification(message: string, type: "success" | "error" | "info"): void;
  openNotifications(): void;
  clearNotifications(): void;
  copyNotification(entry: NotificationEntry): Promise<boolean>;
  dialog: {
    show: boolean;
    title: string;
    message: string;
    confirmLabel: string;
    cancelLabel: string;
    variant: "danger" | "warning" | "info";
    showInput: boolean;
    inputValue: string;
    inputPlaceholder: string;
    _resolve: ((v: unknown) => void) | null;
    holdMs: number;
    holding: boolean;
    _holdTimer: ReturnType<typeof setTimeout> | null;
    _resetTimer: ReturnType<typeof setTimeout> | null;
    _clearTimers(): void;
    pressConfirm(): void;
    releaseConfirm(): void;
    open(opts: {
      title: string;
      message: string;
      confirmLabel?: string;
      cancelLabel?: string;
      variant?: "danger" | "warning" | "info";
    }): Promise<boolean>;
    prompt(opts: {
      title: string;
      message?: string;
      confirmLabel?: string;
      cancelLabel?: string;
      variant?: "danger" | "warning" | "info";
      placeholder?: string;
      value?: string;
    }): Promise<string | null>;
    confirm(): void;
    cancel(): void;
  };
}
