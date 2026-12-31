// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import type {
  AnyEffectReport,
  BoundsReport,
  RequirementsReport,
  Contour,
  CorrelationColumn,
  CorrelationReport,
  Crossing,
  DojoStore,
  Fit,
  FitKind,
  FitPoint,
  FitReport,
  InputDraws,
  JobStatus,
  MetricBound,
  MetricConversions,
  MetricValues,
  PairPoints,
  GroupRanking,
  RuleReport,
  TradeOff,
  TrialManifest,
  UnitConversion,
  UnitGroup,
} from './models';
import {
  effectText,
  formulaText,
  loadRuleOutput,
  matchesText,
  passText,
  percentText,
  rangeText,
  RULE_HELP,
  ruleFigure,
  ruleOutputs,
  saveRuleOutput,
  togetherText,
} from './lib/mosaic/rules';
import { fetchWithTimeout, fetchWithRetry } from './lib/shared/loading/fetch-timeout';
import { trialOutcome } from './lib/trial/status';
import {
  anyEffectGrid,
  correlationGrid,
  hasPair,
  headingHeight,
  headingText,
  loadCategoryChoice,
  loadMatrixView,
  loadPairChoice,
  MATRIX_VIEWS,
  pairFigure,
  saveCategoryChoice,
  savePairChoice,
  saveMatrixView,
  VIEW_HELP,
  VIEW_NOTES,
  type GridRow,
  type MatrixView,
} from './lib/mosaic/correlations';
import {
  contourText,
  followSearch,
  groupBar,
  groupRows,
  groupTitle,
  groupTotal,
  groupWithoutLast,
  loadPairsChoice,
  loneGroupNote,
  MAX_GROUP_SIZE,
  openRow,
  PAIR_HELP,
  rankingNote,
  savePairsChoice,
  searchPercent,
  searchText,
  SHARE_COLORS,
  shareLegend,
  shownTarget,
  tradeOffFigure,
  tradeOffQuery,
  typedTarget,
  withTarget,
  type GroupRow,
} from './lib/mosaic/input-pairs';
import {
  atText,
  boundChip,
  boundHelp,
  boundsQuery,
  boundText,
  CHIP_TITLES,
  convertBound,
  convertValues,
  histogramFigure,
  limitText,
  loadBoundsChoice,
  saveBoundsChoice,
  SHARE_HELP,
  shareInput,
  trialsText,
  typedFailures,
  typedShare,
  valuesQuery,
  withValue,
} from './lib/mosaic/metric-bounds';
import {
  allowedText,
  countedText,
  errorsText,
  failedText,
  leastText,
  moreText,
  passedText,
  passesNeededText,
  requirementHelp,
  requirementsQuery,
  totals,
  verdictOf,
} from './lib/mosaic/requirements';
import { settingRows } from './lib/shared/metrics/requirement-settings';
import { showMath } from './lib/shared/markdown/math';
import { rememberPlace } from './lib/shell/scroll-place';
import {
  bestFits,
  crossingText,
  FIT_COLUMN_HELP,
  FIT_KINDS,
  fitLabel,
  fitQuery,
  loadFitChoices,
  pairKey,
  r2Text,
  shownPin,
  toggleKind,
  typedPin,
  withFits,
  withPin,
} from './lib/mosaic/curve-fits';
import {
  conversionFor,
  convertColumn,
  convertPair,
  fetchUnitGroups,
  loadMetricUnits,
  metricUnitGroups,
  pickMetricUnit,
  withConversions,
} from './lib/shared/metrics/units';
import { themeColor, themeColorAlpha } from './lib/shell/theme-colors';
import {
  arrangeTrials,
  defaultView,
  enteredTrial,
  gridColumns,
  isFiltered,
  loadView,
  OUTCOMES,
  saveView,
  TILES_PER_PAGE,
  toggledOutcomes,
  trialNumber,
  valueText,
  type GridData,
  type GridView,
  type Outcome,
  type TrialValues,
} from './lib/mosaic/trial-grid';
import { firstPage, pageOf, pageRange, paginate, type Page } from './lib/mosaic/pagination';
import { DOUBLE_CLICK_MS, singleClick } from './lib/plot/single-click';
import { FIELD_HELP } from './lib/mosaic/field-help';
import { signalTipAt, type SignalTip } from './lib/shared/signal-description';
import {
  directionOf,
  loadParetoChoice,
  pairedValues,
  paretoFigure,
  paretoFront,
  paretoSummary,
  saveParetoChoice,
  type Direction,
} from './lib/mosaic/pareto';
import {
  generationFigure,
  generationStats,
  generationSummary,
  hasGenerations,
} from './lib/mosaic/generation-stats';
import {
  SCORE_LABEL,
  scoreFigure,
  scoreHistogramFigure,
  scoresInView,
  scoreSummary,
  scoreZoomAfter,
  type ScoreColors,
  type ScoreHistory,
  type ScoreView,
  type ScoreZoom,
} from './lib/mosaic/score-history';
import {
  DEFAULT_STRETCHES,
  defaultWindow,
  loadTrendChoice,
  MAX_STRETCHES,
  rollingMean,
  saveTrendChoice,
  stretchRow,
  stretchTrends,
  TREND_HELP,
  typedStretches,
  typedWindow,
  type StretchRow,
} from './lib/mosaic/score-trend';
import {
  barAt,
  BY_VALUE,
  chartClicked,
  clickedLimits,
  inputBars,
  inputRows,
  DRAW_HELP,
  INPUT_VIEW_KEY,
  isCategorical,
  loadInputPick,
  NO_LIMITS,
  saveInputPick,
  statText,
  tilesView,
  zoomAfter,
  zoomedView,
  type ChartClick,
  type InputBar,
  type InputRow,
  type Zoom,
} from './lib/mosaic/input-draws';
import { revealSection } from './lib/shell/toc';
import { goTo } from './lib/shell/leave';
import {
  categoryFacet,
  categoryGroups,
  paretoGroups,
  sortGroups,
  type CategoryFacet,
  type ColumnGroup,
} from './lib/mosaic/column-groups';
import { toggleFacet } from './lib/trial/dist-table';

// where the page's scroll position is kept for a reload
const PLACE_KEY = 'mojo:mosaic-scroll';

const PAIR_CHART_ID = 'correlation-pair-chart';
const TRADE_OFF_CHART_ID = 'trade-off-chart';
const HISTOGRAM_CHART_ID = 'metric-histogram-chart';
const HISTOGRAM_PANEL_ID = 'metric-histogram-panel';
const RULE_CHART_ID = 'rule-chart';
const INPUT_CHART_ID = 'input-draws-chart';
const SCORE_CHART_ID = 'score-history-chart';
const SCORE_HISTOGRAM_CHART_ID = 'score-histogram-chart';
const SCORE_GENERATIONS_CHART_ID = 'score-generations-chart';
const PARETO_CHART_ID = 'pareto-chart';

const scoreColors = (): ScoreColors => ({
  text: themeColor('chart-text'),
  grid: themeColor('chart-grid-major'),
  point: themeColor('correlation-up'),
  best: themeColor('best-score'),
  average: themeColor('warning'),
  trend: themeColor('chart-text'),
  band: themeColorAlpha('warning', 0.25),
  bar: themeColor('correlation-up'),
  tooltipBg: themeColor('chart-tooltip-bg'),
  tooltipFont: themeColor('chart-tooltip-font'),
});
const TRIALS_SECTION = '[data-toc="Available Trials"]';

// a clicked point. a trial's has its name as customdata, or begins it with that
interface ChartPoint {
  customdata?: string | [string, number];
  x?: unknown;
}

// the chart's element with the event methods Plotly adds to it
type PlotElement = HTMLElement & {
  on(event: 'plotly_click', handler: (event: { points: ChartPoint[] }) => void): void;
  on(event: 'plotly_relayout', handler: (event: Record<string, unknown>) => void): void;
  on(event: 'plotly_doubleclick', handler: () => void): void;
  removeAllListeners?(event: string): void;
};

// a double-click zooms a chart back out, and its first click must not leave the page
const pointClick = singleClick();

function openTrial(point: ChartPoint) {
  const data = point.customdata;
  const trial = Array.isArray(data) ? data[0] : data;
  if (!trial) return;
  pointClick.click(() => {
    goTo(`/mosaic/${encodeURIComponent(trial)}`);
  });
}

// draws a figure into the element `id`, where clicking a trial's point opens the trial unless `clicked` says else
async function drawChart(
  id: string,
  figure: () => { traces: object[]; layout: object } | null,
  clicked: (point: ChartPoint) => void = openTrial,
  relaid?: (event: Record<string, unknown>) => void,
) {
  // plotly is large, so the page fetches it when the first chart is opened
  const { default: Plotly } = await import('./lib/plot/plotly');
  // the chart's box has a width only once alpine has shown it
  await new Promise((resolve) => requestAnimationFrame(resolve));
  const el = document.getElementById(id) as PlotElement | null;
  const drawn = el && figure();
  if (!el || !drawn) return;
  const config = { displayModeBar: false, responsive: true, doubleClickDelay: DOUBLE_CLICK_MS };
  await Plotly.react(el, drawn.traces, drawn.layout, config);
  el.removeAllListeners?.('plotly_click');
  el.on('plotly_click', (event) => {
    const point = event.points[0];
    if (point) clicked(point);
  });
  el.removeAllListeners?.('plotly_doubleclick');
  el.on('plotly_doubleclick', () => pointClick.doubleClick());
  if (!relaid) return;
  el.removeAllListeners?.('plotly_relayout');
  el.on('plotly_relayout', relaid);
}

async function readJson<T>(url: string): Promise<T> {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  return (await resp.json()) as T;
}

function mosaic() {
  return {
    trials: [] as string[],
    loading: true,
    // how the tiles are narrowed and ordered, the job's columns they can be by, and the values read of those
    view: loadView(),
    columns: [] as CorrelationColumn[],
    columnValues: {} as Record<string, TrialValues>,
    columnsRead: false,
    outcomeChoices: OUTCOMES,
    // counts the picks of each kind, so one whose values arrive after a later pick is passed over
    _picks: { sort: 0, failed: 0 },
    correlations: null as CorrelationReport | null,
    correlationSort: null as string | null,
    correlationCategories: loadCategoryChoice(),
    selectedPair: null as PairPoints | null,
    // the unit picked for each metric, shared with the trial page, and the unit filter's groups and conversions
    metricUnits: loadMetricUnits(),
    unitGroups: [] as UnitGroup[],
    metricConversions: {} as MetricConversions,
    // the curves picked for the pairs, the open pair's fits, and its point as typed
    fitChoices: loadFitChoices(),
    fitReport: null as FitReport | null,
    pinInput: { x: '', y: '' },
    _fitRequest: 0,
    _loadingCorrelations: false,
    // what the matrix measures, and any effect once it has been asked for
    matrixView: loadMatrixView(),
    anyEffects: null as AnyEffectReport | null,
    // the input pairs of one metric, or bigger groups, and the map of the open pair
    pairsChoice: loadPairsChoice(),
    pairRanking: null as GroupRanking | null,
    pairRankingMetric: '',
    // the last pairs ranked, whose names a bigger group's rows show while it is searched for
    pairStart: null as { metric: string; ranking: GroupRanking } | null,
    pairError: '',
    pickedGroup: null as string | null,
    tradeOff: null as TradeOff | null,
    targetInput: '',
    // whether each requirement is shown to pass often enough
    requirements: null as RequirementsReport | null,
    // the bounds on the metrics, and the values of the one whose histogram is open
    boundsChoice: loadBoundsChoice(),
    bounds: null as BoundsReport | null,
    histogram: null as MetricValues | null,
    // the probability, confidence and metric value as typed
    boundsInput: { coverage: '', confidence: '', failures: '', value: '' },
    // the outcome whose rule of thumb is shown, and the rule
    ruleOutput: loadRuleOutput(),
    ruleReport: null as RuleReport | null,
    // the input whose draws are shown, what was drawn of it, and how its table is filtered and ordered
    inputPick: loadInputPick(),
    inputDraws: null as InputDraws | null,
    // the distribution's parameters, as the trial page writes them
    inputParams: '',
    inputView: loadView(INPUT_VIEW_KEY),
    // an optimization's scores, what the history chart is zoomed to and how many times that was dropped
    scores: null as ScoreHistory | null,
    scoreZoom: null as ScoreZoom | null,
    _scoreResets: 0,
    // the metric shown, how many trials each average is over and how many stretches the rates are of, the window as
    // typed, and the rate of each stretch drawn last
    trendChoice: loadTrendChoice(),
    windowText: loadTrendChoice().window?.toString() ?? '',
    stretchesText: loadTrendChoice().stretches.toString(),
    maxStretches: MAX_STRETCHES,
    stretchRows: [] as StretchRow[],
    trendHelp: TREND_HELP,
    fieldHelp: FIELD_HELP,
    // the tooltip over a column in the pickers, as the signal pickers have, or null once dismissed
    columnTip: null as SignalTip | null,
    // the two metrics of the Pareto front and the direction the user picked for any, and how many trials are on it
    pareto: loadParetoChoice(),
    paretoText: '',
    drawHelp: DRAW_HELP,
    // the page shown of the tiles and of the table, with what each listed when it was picked
    tilePager: firstPage(),
    inputPager: firstPage(),
    // what its chart is zoomed to, how many times the zoom was dropped, and the click that may begin a double-click
    inputZoom: null as Zoom | null,
    _zoomResets: 0,
    _chartClick: null as ChartClick | null,
    byValue: BY_VALUE,
    // counts the requests of each kind, so an answer overtaken by a later one is passed over
    _requests: { effects: 0, ranking: 0, tradeOff: 0, requirements: 0, bounds: 0, histogram: 0, rule: 0, input: 0 },

    async init() {
      const place = rememberPlace(PLACE_KEY);
      await this.refreshTiles();
      (Alpine.store('dojo') as DojoStore).startGlobalSync();

      // $store.dojo's own SSE handler already applies trial outcomes for
      // this event -- see startGlobalSync() in store.ts
      window.addEventListener('mojo-data-updated', () => {
        void this.refreshTiles(false);
        void this.refreshTable();
      });

      // the default probability and confidence may have changed
      window.addEventListener('mojo-settings-saved', () => void this.refreshShares());

      // plotly takes its colors when it draws, so a theme toggle redraws the open charts
      new MutationObserver(() => {
        void this.drawPair();
        void this.drawTradeOff();
        void this.drawHistogram();
        void this.drawRule();
        void this.drawInput();
        void this.drawScores();
        void this.drawPareto();
      }).observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });

      this.loading = false;
      const ready = () => (Alpine.store('dojo') as DojoStore).setPageReady(true);
      if (place.saved === null) {
        ready();
        // reads every trial, so the page does not wait for it
        void this.refreshTable(() => this.loadJobStatus());
        return;
      }
      // a reload keeps the loading screen up until what was on the page is back, and opens at the same place
      try {
        await this.refreshTable(() => this.loadJobStatus());
        await place.restore();
      } finally {
        ready();
      }
    },

    // the tiles' outcomes, and whether the job is done
    async loadJobStatus() {
      try {
        const statusResp = await fetchWithTimeout('/monitor/api/status/job');
        const statusData = (await statusResp.json()) as JobStatus;
        if (statusData && !statusData.error) {
          const store = Alpine.store('dojo') as DojoStore;
          store.updateSync(Date.now(), statusData.is_complete);
          store.applyJobOutcomes(statusData);
        }
      } catch (e) {
        console.warn('Global bootstrap failed for Mosaic.', e);
      }
    },

    // what comes from the job's table. The columns go first, as the dropdowns wait for them, and anything `afterColumns` asks for starts once they are in
    async refreshTable(afterColumns: () => Promise<void> = () => Promise.resolve()) {
      await this.refreshColumns();
      const other = afterColumns();
      await this.refreshCorrelations();
      await Promise.all([
        other,
        this.refreshInput(),
        this.refreshRequirements(),
        this.refreshAnyEffects(),
        this.refreshRule(),
        this.refreshPairs(),
        this.refreshBounds(),
        this.refreshScores(),
        this.drawPareto(),
      ]);
    },

    // the Pareto front

    // what it can compare: the metrics, the score first, and the numeric inputs, for a design choice that trades against a
    // metric. an input has no direction of its own, so the user picks it
    paretoGroups(): ColumnGroup[] {
      return paretoGroups(
        this.scoreColumns(),
        this.inputColumns().filter((c) => c.numeric !== false),
      );
    },

    paretoColumns(): CorrelationColumn[] {
      return this.paretoGroups().flatMap((group) => group.columns);
    },

    // the two it shows: the ones picked, else the first two the job has
    paretoPair(): [CorrelationColumn | undefined, CorrelationColumn | undefined] {
      const columns = this.paretoColumns();
      const x = columns.find((c) => c.key === this.pareto.x) ?? columns[0];
      const y = columns.find((c) => c.key === this.pareto.y && c.key !== x?.key) ?? columns.find((c) => c.key !== x?.key);
      return [x, y];
    },

    paretoDirection(column: CorrelationColumn | undefined): Direction {
      return directionOf(column?.key ?? '', column?.direction, this.pareto);
    },

    async pickPareto(which: 'x' | 'y', column: CorrelationColumn) {
      this.pareto = saveParetoChoice({ ...this.pareto, [which]: column.key });
      await this.drawPareto();
    },

    async setParetoDirection(column: CorrelationColumn | undefined, direction: Direction) {
      if (!column) return;
      this.pareto = saveParetoChoice({ ...this.pareto, directions: { ...this.pareto.directions, [column.key]: direction } });
      await this.drawPareto();
    },

    async drawPareto() {
      const [cx, cy] = this.paretoPair();
      if (!cx || !cy) return;
      await Promise.all([cx, cy].filter((c) => !this.columnValues[c.key]).map((c) => this.loadValues(c.key)));
      const xs = this.columnValues[cx.key];
      const ys = this.columnValues[cy.key];
      if (!xs || !ys) return;
      const converting = (column: CorrelationColumn) => {
        const to = this.columnConversion(column);
        return to ? (value: number) => value * to.scale + to.offset : undefined;
      };
      const data = pairedValues(Object.keys(xs), xs, ys, converting(cx), converting(cy));
      const dx = this.paretoDirection(cx);
      const dy = this.paretoDirection(cy);
      const front = paretoFront(data.x.map((x, i) => ({ x, y: data.y[i]! })), dx, dy);
      this.paretoText = paretoSummary(data, front);
      const axes = { xLabel: this.scoreLabel(cx), yLabel: this.scoreLabel(cy), dx, dy };
      await drawChart(PARETO_CHART_ID, () => paretoFigure(data, front, axes, scoreColors()), openTrial);
    },

    // an optimization's scores

    async refreshScores() {
      const column = this.trendChoice.column;
      try {
        const query = column === null ? '' : `?column=${encodeURIComponent(column)}`;
        this.scores = await readJson<ScoreHistory | null>(`/mosaic/api/scores${query}`);
      } catch (e) {
        console.error('Could not load the scores:', e);
        // a metric this job no longer has: show the score instead
        if (column !== null && e instanceof Error && e.message === 'HTTP 404') {
          this.trendChoice = saveTrendChoice({ ...this.trendChoice, column: null });
          await this.refreshScores();
        }
        return;
      }
      await this.drawScores();
    },

    // the metrics the history can show, the score first
    scoreColumns(): CorrelationColumn[] {
      const metrics = this.columns.filter((column) => column.kind === 'metric');
      return [...metrics.filter((column) => column.is_score), ...metrics.filter((column) => !column.is_score)];
    },

    // how a metric is named in the list and on the axis: the score by that name, a metric by its label in the unit picked
    scoreLabel(column: CorrelationColumn | undefined): string {
      return !column || column.is_score ? SCORE_LABEL : this.columnLabel(column.key);
    },

    shownScoreLabel(): string {
      return this.scoreLabel(this.columns.find((column) => column.key === this.scores?.column));
    },

    async pickScoreColumn(column: CorrelationColumn) {
      this.trendChoice = saveTrendChoice({ ...this.trendChoice, column: column.is_score ? null : column.key });
      this.scoreZoom = null;
      this._scoreResets++;
      await this.refreshScores();
    },

    // what the history shows, a metric in the unit picked for it
    shownScores(): ScoreHistory | null {
      const history = this.scores;
      if (!history || history.is_score) return history;
      const to = this.columnConversion(this.columns.find((column) => column.key === history.column));
      if (!to) return history;
      return { ...history, scores: history.scores.map((value) => value * to.scale + to.offset) };
    },

    // the trials each average is over: the one typed, else the trials of a generation when the sampler has them, else
    // a thirtieth of the trials
    scoreWindow(): number {
      return this.trendChoice.window ?? this.scores?.generation_size ?? defaultWindow(this.scores?.scores.length ?? 0);
    },

    // whether the sampler's generations are known, which is when the generations are plotted
    hasGenerations(): boolean {
      return this.scores !== null && hasGenerations(this.scores);
    },

    generationText(): string {
      const history = this.shownScores();
      return history ? generationSummary(generationStats(history, this.scoreZoom), history.generation_size) : '';
    },

    setScoreWindow() {
      const typed = typedWindow(this.windowText);
      if (typed === undefined) {
        this.windowText = this.trendChoice.window?.toString() ?? '';
        return;
      }
      this.trendChoice = saveTrendChoice({ ...this.trendChoice, window: typed });
      void this.drawScores();
    },

    setStretches() {
      const typed = typedStretches(this.stretchesText);
      if (typed === undefined) {
        this.stretchesText = this.trendChoice.stretches.toString();
        return;
      }
      const stretches = typed ?? DEFAULT_STRETCHES;
      this.stretchesText = stretches.toString();
      this.trendChoice = saveTrendChoice({ ...this.trendChoice, stretches });
      void this.drawScores();
    },

    // the rolling average and the stretches of the trials in view, whose rates the table lists
    scoreView(history: ScoreHistory): ScoreView {
      const window = this.scoreWindow();
      const stretches = stretchTrends(
        history.numbers,
        history.scores,
        window,
        this.trendChoice.stretches,
        this.scoreZoom?.x ?? null,
      );
      this.stretchRows = stretches.map(stretchRow);
      return { label: this.shownScoreLabel(), average: rollingMean(history.numbers, history.scores, window), stretches };
    },

    async drawScores() {
      const history = this.shownScores();
      if (!history) return;
      const view = this.scoreView(history);
      await drawChart(
        SCORE_CHART_ID,
        () => scoreFigure(history, scoreColors(), this._scoreResets, view),
        openTrial,
        (event) => {
          this.scoreZoom = scoreZoomAfter(this.scoreZoom, event);
          void this.drawScores();
        },
      );
      await this.drawScoreHistogram();
      await this.drawGenerations();
    },

    async drawGenerations() {
      const history = this.shownScores();
      await drawChart(
        SCORE_GENERATIONS_CHART_ID,
        () => {
          if (!history || !hasGenerations(history)) return null;
          const stats = generationStats(history, this.scoreZoom);
          return generationFigure(history, stats, scoreColors(), this.shownScoreLabel(), this._scoreResets);
        },
        () => {},
      );
    },

    async drawScoreHistogram() {
      const history = this.shownScores();
      await drawChart(SCORE_HISTOGRAM_CHART_ID, () =>
        history ? scoreHistogramFigure(history, this.scoreZoom, scoreColors(), this.shownScoreLabel()) : null,
      );
    },

    scoreSummaryText(): string {
      const history = this.shownScores();
      return history ? scoreSummary(history, scoresInView(history, this.scoreZoom)) : '';
    },

    resetScoreZoom() {
      this.scoreZoom = null;
      this._scoreResets++;
      void this.drawScores();
    },

    async refreshColumns() {
      try {
        const resp = await fetch('/mosaic/api/trials/columns');
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        this.columns = (await resp.json()) as CorrelationColumn[];
        await Promise.all([this.view.sort, this.view.failed].map((key) => this.loadValues(key)));
      } catch (e) {
        console.error('Could not load the columns:', e);
      } finally {
        this.columnsRead = true;
      }
    },

    // whether a remembered sort or filter is still waiting for the values it needs
    waiting(): boolean {
      return !this.columnsRead && (this.view.sort !== '' || this.view.failed !== '');
    },

    // a remembered key may name a column this job lacks, which is then passed over
    async loadValues(key: string) {
      const column = this.columns.find((c) => c.key === key);
      if (!column) return;
      try {
        const query = new URLSearchParams({ column: key });
        const resp = await fetch(`/mosaic/api/trials/values?${query.toString()}`);
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const values = (await resp.json()) as TrialValues;
        this.columnValues = { ...this.columnValues, [key]: values };
        const found = await withConversions(this.metricConversions, [column.unit]);
        // merged, since another load may have added its own meanwhile
        this.metricConversions = { ...this.metricConversions, ...found };
      } catch (e) {
        console.error(`Could not load the values of ${key}:`, e);
      }
    },

    setView(change: Partial<GridView>) {
      this.view = { ...this.view, ...change };
      saveView(this.view);
    },

    resetView() {
      this._picks.sort++;
      this._picks.failed++;
      this.view = defaultView();
      saveView(this.view);
    },

    // whether there is anything for a reset to undo
    viewChanged(): boolean {
      return isFiltered(this.view) || this.view.sort !== '' || this.view.descending;
    },

    // applies a pick once its values are here, so the grid goes straight from the old view to the new one
    async pick(kind: 'sort' | 'failed', key: string, change: Partial<GridView>) {
      const pick = ++this._picks[kind];
      const loading = this.loadValues(key);
      // values read before are used at once, and refreshed behind
      if (!this.columnValues[key]) await loading;
      if (pick === this._picks[kind]) this.setView(change);
    },

    async sortBy(key: string) {
      // limits belong to the column they were typed for
      await this.pick('sort', key, { sort: key, ...NO_LIMITS });
    },

    async showFailing(key: string) {
      await this.pick('failed', key, { failed: key });
    },

    toggleOutcome(outcome: Outcome) {
      this.setView({ outcomes: toggledOutcomes(this.view.outcomes, outcome) });
    },

    outcomeOf(): (trial: string) => Outcome {
      const store = Alpine.store('dojo') as DojoStore;
      // plain copies, since a search of alpine's own array tracks every element of it
      const errors = [...store.errorTrialNums];
      const failures = [...store.failureTrialNums];
      return (trial) => trialOutcome(trialNumber(trial), errors, failures);
    },

    // counts every trial unless given those to count
    outcomeCount(outcome: Outcome, trials?: string[]): number {
      const outcomeOf = this.outcomeOf();
      return (trials ?? this.trials).filter((trial) => outcomeOf(trial) === outcome).length;
    },

    // the conversion into the unit picked for a column, which only a metric can have
    columnConversion(column: CorrelationColumn | undefined): UnitConversion | null {
      if (column?.kind !== 'metric') return null;
      return conversionFor(this.metricConversions, column.unit, this.metricUnits[column.name]);
    },

    // empty for a key this job has no column of
    columnLabel(key: string): string {
      const column = this.columns.find((c) => c.key === key);
      if (!column) return '';
      // a requirement's label reads "passes ...", for the matrix. the filter here shows those failing it
      return column.kind === 'requirement' ? column.name : convertColumn(column, this.columnConversion(column)).label;
    },

    // shows `column`'s name and description beside the row the pointer is over
    showColumnTip(event: Event, column: CorrelationColumn) {
      const row = (event.currentTarget as HTMLElement).getBoundingClientRect();
      this.columnTip = signalTipAt(
        row,
        { width: window.innerWidth, height: window.innerHeight },
        this.scoreLabel(column),
        column.description ?? undefined,
        '',
        true,
      );
    },

    // the same for the column with this key, or nothing for a key that is none, such as the option that filters nothing
    showTipForKey(event: Event, key: string) {
      const column = this.columns.find((c) => c.key === key);
      if (column) this.showColumnTip(event, column);
    },

    // the pointer left the row: the tip stays long enough to be moved onto
    hideColumnTip() {
      if (this.columnTip) this.columnTip.open = false;
    },

    dismissColumnTip() {
      this.columnTip = null;
    },

    sortGroups(): ColumnGroup[] {
      return sortGroups(this.columns);
    },

    inputGroups(): ColumnGroup[] {
      return categoryGroups(this.inputColumns());
    },

    requirementOptions() {
      const requirements = this.columns.filter((c) => c.kind === 'requirement');
      return [{ key: '', label: 'Not filtered' }, ...requirements.map((c) => ({ key: c.key, label: c.name }))];
    },

    // whether the sorted column holds numbers, which can be limited
    canLimit(): boolean {
      return Object.values(this.columnValues[this.view.sort] ?? {}).some((value) => typeof value === 'number');
    },

    // a column's values, a metric's in the unit picked for it
    shownValues(key: string): TrialValues | undefined {
      const values = this.columnValues[key];
      const to = this.columnConversion(this.columns.find((c) => c.key === key));
      if (!values || !to) return values;
      return Object.fromEntries(
        Object.entries(values).map(([trial, v]) => [trial, typeof v === 'number' ? v * to.scale + to.offset : v]),
      );
    },

    gridData(): GridData {
      return {
        outcomeOf: this.outcomeOf(),
        sorted: this.shownValues(this.view.sort),
        verdicts: this.columnValues[this.view.failed],
      };
    },

    shownTrials(): string[] {
      return arrangeTrials(this.trials, this.view, this.gridData());
    },

    // the page of the shown trials, which starts over when the view changes
    tilePage(): Page<string> {
      return paginate(this.shownTrials(), pageOf(this.tilePager, JSON.stringify(this.view)), TILES_PER_PAGE);
    },

    showTilePage(page: number) {
      this.tilePager = { page, key: JSON.stringify(this.view) };
    },

    // each trial of the page with its outcome and, when sorted by a column, its value there
    tiles() {
      if (this.waiting()) return [];
      const data = this.gridData();
      return this.tilePage().items.map((trial) => ({
        trial,
        outcome: data.outcomeOf(trial),
        value: data.sorted ? valueText(data.sorted[trial]) : null,
      }));
    },

    // sized by every trial's name, so filtering does not shift the columns
    gridColumns(): string {
      return gridColumns(this.trials);
    },

    openEntered() {
      const trial = enteredTrial(this.shownTrials(), this.view.search);
      if (trial) goTo(`/mosaic/${encodeURIComponent(trial)}`);
    },

    async refreshTiles(showLoading = true) {
      if (showLoading) this.loading = true;
      try {
        const resp = await fetchWithRetry('/mosaic/api/trials');
        const data = (await resp.json()) as TrialManifest;
        this.trials = data.trials ?? [];
      } catch (e) {
        console.error('Mosaic refresh failed:', e);
      } finally {
        if (showLoading) this.loading = false;
      }
    },

    // the input distributions

    statText,
    valueText,

    inputColumns(): CorrelationColumn[] {
      return this.columns.filter((c) => c.kind === 'input');
    },

    // the input picked if this job has it, else the first
    shownInput(): CorrelationColumn | undefined {
      const inputs = this.inputColumns();
      return inputs.find((c) => c.key === this.inputPick) ?? inputs[0];
    },

    async pickInput(key: string) {
      if (key === this.shownInput()?.key) return;
      this.inputPick = saveInputPick(key);
      this.inputView = { ...this.inputView, ...NO_LIMITS };
      saveView(this.inputView, INPUT_VIEW_KEY);
      this.dropZoom();
      await this.refreshInput();
    },

    // another input's draws stay until the new ones arrive, since a page that shrinks in between scrolls away
    async refreshInput() {
      const column = this.shownInput();
      const request = ++this._requests.input;
      if (!column) {
        this.inputDraws = null;
        return;
      }
      try {
        const query = new URLSearchParams({ column: column.key });
        // the chart's code is fetched on first use, as plotly is
        const [found, { paramsHtml }] = await Promise.all([
          readJson<InputDraws>(`/mosaic/api/inputs/draws?${query.toString()}`),
          import('./lib/mosaic/input-figure'),
        ]);
        if (request !== this._requests.input) return;
        if (found.column.key !== this.inputDraws?.column.key) this.dropZoom();
        this.inputDraws = found;
        this.inputParams = paramsHtml(found.distribution);
      } catch (e) {
        console.error('Could not load the draws of the input:', e);
        if (request === this._requests.input && this.inputDraws?.column.key !== column.key) this.inputDraws = null;
        return;
      }
      await this.drawInput();
    },

    categoricalInput(): boolean {
      return this.inputDraws !== null && isCategorical(this.inputDraws);
    },

    inputBars(): InputBar[] {
      return this.inputDraws ? inputBars(this.inputDraws) : [];
    },

    // the trials the table can list: those with a tile that drew the input
    inputTrials(): string[] {
      const drew = new Set(this.inputDraws?.draws.map((draw) => draw.trial));
      return this.trials.filter((trial) => drew.has(trial));
    },

    inputRows(): InputRow[] {
      if (!this.inputDraws) return [];
      return inputRows(this.trials, this.inputDraws, this.inputView, this.outcomeOf(), this.inputZoom);
    },

    // the rows of the page of the table, which starts over when the input, its filter or the chart's zoom changes
    inputPage(): Page<InputRow> {
      const key = JSON.stringify([this.shownInput()?.key, this.inputView, this.inputZoom]);
      return paginate(this.inputRows(), pageOf(this.inputPager, key));
    },

    showInputPage(page: number) {
      const key = JSON.stringify([this.shownInput()?.key, this.inputView, this.inputZoom]);
      this.inputPager = { page, key };
    },

    pageRange,

    setInputView(change: Partial<GridView>) {
      this.inputView = { ...this.inputView, ...change };
      saveView(this.inputView, INPUT_VIEW_KEY);
      // the chart shows the limits, and nothing else of the view
      if (['min', 'max', 'choice'].some((key) => key in change)) void this.drawInput();
    },

    resetInputView() {
      this.dropZoom();
      this.setInputView(defaultView());
    },

    inputViewChanged(): boolean {
      const { sort, descending } = this.inputView;
      return this.inputZoom !== null || isFiltered(this.inputView) || sort !== '' || descending;
    },

    // the chart keeps its zoom through a redraw until it is told that this one was dropped
    dropZoom() {
      this.inputZoom = null;
      this._zoomResets++;
    },

    resetInputZoom() {
      this.dropZoom();
      void this.drawInput();
    },

    toggleInputOutcome(outcome: Outcome) {
      this.setInputView({ outcomes: toggledOutcomes(this.inputView.outcomes, outcome) });
    },

    // a heading clicked again reverses its order
    sortInputRows(sort: string) {
      this.setInputView({ sort, descending: this.inputView.sort === sort && !this.inputView.descending });
    },

    clickInputBar(x: unknown) {
      const bar = barAt(this.inputBars(), x);
      if (bar) this.setInputView(clickedLimits(this.inputView, bar));
    },

    clickInputChart(x: unknown) {
      const bar = barAt(this.inputBars(), x);
      if (!bar) return;
      const { limits, click } = chartClicked(this.inputView, bar, this._chartClick, Date.now());
      this._chartClick = click;
      this.setInputView(limits);
    },

    // gives the tiles the table's filter, so they show the same trials
    async showInTiles() {
      const column = this.shownInput();
      if (!column || !this.inputDraws) return;
      const view = zoomedView(this.inputView, this.inputDraws, this.inputZoom);
      await this.pick('sort', column.key, tilesView(view, column.key));
      const tiles = document.querySelector<HTMLElement>(TRIALS_SECTION);
      if (tiles) revealSection(tiles);
    },

    async drawInput() {
      if (!this.inputDraws) return;
      const { inputFigure, themeDistColors } = await import('./lib/mosaic/input-figure');
      await drawChart(
        INPUT_CHART_ID,
        () => {
          if (!this.inputDraws) return null;
          const colors = {
            ...themeDistColors(document.documentElement.classList.contains('dark')),
            sampled: themeColor('drawn'),
            nominal: themeColor('drawn-nominal'),
            text: themeColor('chart-text'),
            grid: themeColor('chart-grid-major'),
            picked: themeColor('ink-muted'),
            tooltipBg: themeColor('chart-tooltip-bg'),
            tooltipFont: themeColor('chart-tooltip-font'),
          };
          return inputFigure(this.inputDraws, this.inputView, colors, this._zoomResets);
        },
        (point) => this.clickInputChart(point.x),
        (event) => {
          this.inputZoom = zoomAfter(this.inputZoom, event);
        },
      );
    },

    async refreshCorrelations() {
      if (this._loadingCorrelations) return;
      this._loadingCorrelations = true;
      try {
        const resp = await fetch('/mosaic/api/correlations');
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        this.correlations = (await resp.json()) as CorrelationReport;
        await this.loadUnits(this.correlations.outputs.map((output) => output.unit));
        // the open pair is read again, and a fresh page brings back the one last open if this job has it
        const open = this.selectedPair;
        const last = open ? { input: open.input.key, output: open.output.key } : loadPairChoice();
        if (last && (open || hasPair(this.correlations, last))) await this.selectPair(last.input, last.output);
      } catch (e) {
        console.error('Could not load the correlations:', e);
      } finally {
        this._loadingCorrelations = false;
      }
    },

    // the matrix's outputs, each metric labeled in the unit picked for it
    shownOutputs(): CorrelationColumn[] {
      return (this.correlations?.outputs ?? []).map((output) =>
        convertColumn(output, conversionFor(this.metricConversions, output.unit, this.metricUnits[output.name])),
      );
    },

    headingText,

    headingHeight(): string {
      return headingHeight(this.shownOutputs());
    },

    correlationFacet(): CategoryFacet {
      return categoryFacet(this.correlations?.inputs ?? [], this.correlationCategories);
    },

    toggleCorrelationCategory(category: string) {
      const { picked, options } = this.correlationFacet();
      this.pickCorrelationCategories(toggleFacet(picked, options, category));
    },

    pickCorrelationCategories(choice: string[] | null) {
      this.correlationCategories = saveCategoryChoice(choice);
    },

    correlationRows(): GridRow[] {
      if (!this.correlations) return [];
      const report = { ...this.correlations, inputs: this.correlationFacet().inputs, outputs: this.shownOutputs() };
      if (this.matrixView === 'trend') return correlationGrid(report, this.correlationSort);
      return this.anyEffects?.pairs.length ? anyEffectGrid(report, this.anyEffects.pairs, this.correlationSort) : [];
    },

    matrixViews: MATRIX_VIEWS,
    viewHelp: VIEW_HELP,
    viewNotes: VIEW_NOTES,

    async setMatrixView(view: MatrixView) {
      this.matrixView = saveMatrixView(view);
      await this.refreshAnyEffects();
    },

    // measured only while the matrix shows it, since it takes longer than a rank correlation
    async refreshAnyEffects() {
      if (this.matrixView !== 'any' || !this.correlations?.pairs.length) return;
      const request = ++this._requests.effects;
      try {
        const report = await readJson<AnyEffectReport>('/mosaic/api/correlations/any-effect');
        if (request === this._requests.effects) this.anyEffects = report;
      } catch (e) {
        console.error('Could not measure what the inputs affect:', e);
      }
    },

    anyEffectStatus(): string {
      if (this.matrixView !== 'any') return '';
      return this.anyEffects ? this.anyEffects.reason : 'Measuring...';
    },

    async loadUnits(units: (string | null)[]) {
      if (this.unitGroups.length === 0 && units.some((unit) => unit)) this.unitGroups = await fetchUnitGroups();
      const found = await withConversions(this.metricConversions, units);
      // merged, since another load may have added its own meanwhile
      this.metricConversions = { ...this.metricConversions, ...found };
    },

    // the unit filter's groups to offer a value recorded in `recorded`
    unitMenu(recorded: string | null | undefined): UnitGroup[] {
      return metricUnitGroups(this.unitGroups, this.metricConversions, recorded);
    },

    hasUnitMenu(recorded: string | null | undefined): boolean {
      return this.unitMenu(recorded).some((group) => group.units.some((unit) => unit !== recorded));
    },

    // shows a metric in another unit, in every view of it
    async pickUnit(name: string, recorded: string | null | undefined, unit: string) {
      if (!recorded) return;
      this.metricUnits = pickMetricUnit(this.metricUnits, name, unit, recorded);
      this.showPin();
      this.showTarget();
      this.showBoundsInput();
      await Promise.all([this.refreshFits(), this.refreshRule(), this.refreshTradeOff(), this.drawHistogram()]);
    },

    // formulas are typeset with KaTeX, as SensAI's replies are
    showMath(element: HTMLElement, tex: string) {
      void showMath(element, tex);
    },

    // the rules of thumb

    ruleHelp: RULE_HELP,
    formulaText,
    percentText,
    passText,
    togetherText,
    effectText,
    rangeText,
    matchesText,

    ruleColumns(): CorrelationColumn[] {
      return ruleOutputs(this.correlations?.outputs ?? []);
    },

    // the outcome a rule is shown for: the remembered one, or the first
    ruledColumn(): CorrelationColumn | undefined {
      const columns = this.ruleColumns();
      return columns.find((column) => column.key === this.ruleOutput) ?? columns[0];
    },

    ruleColumnLabel(column: CorrelationColumn | undefined): string {
      return column ? headingText(this.shownColumn(column) as CorrelationColumn) : '';
    },

    // the shown rule stays until the new one arrives, as the histogram does
    async pickRuleOutput(key: string) {
      this.ruleOutput = saveRuleOutput(key);
      await this.refreshRule();
    },

    async refreshRule() {
      const column = this.ruledColumn();
      if (!column) return;
      const request = ++this._requests.rule;
      try {
        const query = new URLSearchParams({ output: column.key });
        const unit = this.conversionOf(column)?.unit;
        if (unit) query.set('unit', unit);
        const report = await readJson<RuleReport>(`/mosaic/api/rules?${query.toString()}`);
        if (request !== this._requests.rule) return;
        this.ruleReport = report;
      } catch (e) {
        console.error('Could not find a rule:', e);
        if (request === this._requests.rule && this.ruleReport?.output.key !== column.key) this.ruleReport = null;
        return;
      }
      await this.drawRule();
    },

    async drawRule() {
      if (!this.ruleReport?.rule) return;
      await drawChart(RULE_CHART_ID, () =>
        this.ruleReport
          ? ruleFigure(this.ruleReport, {
              font: themeColor('chart-text'),
              grid: themeColor('chart-grid-major'),
              pass: themeColor('correlation-up'),
              fail: themeColor('correlation-down'),
              limit: themeColor('correlation-down'),
              line: themeColor('chart-text'),
              nominal: themeColor('nominal'),
              tooltipBg: themeColor('chart-tooltip-bg'),
              tooltipFont: themeColor('chart-tooltip-font'),
            })
          : null,
      );
    },

    // from the unit a metric was recorded in to the one picked for it
    conversionOf(column: CorrelationColumn | undefined): UnitConversion | null {
      return column ? conversionFor(this.metricConversions, column.unit, this.metricUnits[column.name]) : null;
    },

    pairConversion(): UnitConversion | null {
      return this.conversionOf(this.selectedPair?.output);
    },

    // the open pair with its metric in the unit picked for it
    shownPair(): PairPoints | null {
      return this.selectedPair ? convertPair(this.selectedPair, this.pairConversion()) : null;
    },

    pairPinKey(): string | null {
      const pair = this.selectedPair;
      return pair ? pairKey(pair.input.name, pair.output.name) : null;
    },

    // the point the open pair's curves are held to, in the recorded unit
    currentPin(): FitPoint | null {
      const key = this.pairPinKey();
      return (key ? this.fitChoices.pins[key] : undefined) ?? null;
    },

    showPin() {
      const pin = this.currentPin();
      const shown = pin && shownPin(pin, this.pairConversion());
      this.pinInput = shown
        ? { x: String(shown.x), y: String(Number(shown.y.toPrecision(10))) }
        : { x: '', y: '' };
    },

    async holdTo(pin: FitPoint | null) {
      const key = this.pairPinKey();
      if (!key) return;
      this.fitChoices = withPin(this.fitChoices, key, pin);
      this.showPin();
      await this.refreshFits();
    },

    async applyPin() {
      const pin = typedPin(this.pinInput.x, this.pinInput.y, this.pairConversion());
      // half a point stays as typed until the other half is there
      if (pin !== undefined) await this.holdTo(pin);
    },

    async pinNominal() {
      const nominal = this.selectedPair?.nominal;
      if (nominal) await this.holdTo({ x: nominal.x, y: nominal.y });
    },

    fitButtons() {
      return FIT_KINDS.map(({ kind, label, term, form }) => {
        const reason = this.fitReport?.unavailable[kind] ?? '';
        return {
          kind,
          label,
          term,
          reason,
          active: this.fitChoices.kinds.includes(kind),
          title: `${label}: ${reason || form}`,
        };
      });
    },

    async toggleFit(kind: FitKind) {
      this.fitChoices = toggleKind(this.fitChoices, kind);
      await this.refreshFits();
    },

    fits(): Fit[] {
      return this.fitReport?.fits ?? [];
    },

    fitLabel,
    r2Text,
    fitHelp: FIT_COLUMN_HELP,

    isBestFit(fit: Fit, score: 'r2' | 'adjusted_r2'): boolean {
      return bestFits(this.fits(), score).has(fit.kind);
    },

    reaches(crossing: Crossing): string {
      return crossingText(crossing, this.selectedPair?.input.name ?? 'x');
    },

    // fits the open metric again and draws it. a requirement's passes and fails take no curve
    async refreshFits() {
      const pair = this.selectedPair;
      const request = ++this._fitRequest;
      let report: FitReport | null = null;
      if (pair?.output.kind === 'metric') {
        const query = fitQuery(
          pair.input.key,
          pair.output.key,
          this.fitChoices.kinds,
          this.currentPin() ?? undefined,
          this.pairConversion()?.unit ?? null,
        );
        try {
          const resp = await fetch(`/mosaic/api/correlations/fits?${query.toString()}`);
          if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
          report = (await resp.json()) as FitReport;
        } catch (e) {
          console.error('Could not fit the pair:', e);
        }
      }
      // a later request holds the newer choices
      if (request !== this._fitRequest) return;
      this.fitReport = report;
      await this.drawPair();
    },

    // a second click on the sorted column goes back to the strongest against any output
    sortCorrelations(output: string) {
      this.correlationSort = this.correlationSort === output ? null : output;
    },

    isSelectedPair(input: string, output: string): boolean {
      return this.selectedPair?.input.key === input && this.selectedPair.output.key === output;
    },

    closePair() {
      this.selectedPair = null;
      savePairChoice(null);
    },

    async selectPair(input: string, output: string) {
      const query = new URLSearchParams({ source: input, output });
      const open = this.pairPinKey();
      try {
        const resp = await fetch(`/mosaic/api/correlations/pair?${query.toString()}`);
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        this.selectedPair = (await resp.json()) as PairPoints;
      } catch (e) {
        console.error('Could not load the pair:', e);
        this.selectedPair = null;
        return;
      }
      savePairChoice({ input, output });
      // a reload of the open pair keeps what is being typed
      if (this.pairPinKey() !== open) {
        this.fitReport = null;
        this.showPin();
      }
      await this.refreshFits();
    },

    async drawPair() {
      if (!this.selectedPair) return;
      await drawChart(PAIR_CHART_ID, () => {
        const points = this.shownPair();
        if (!points) return null;
        const scatter = pairFigure(points, {
          font: themeColor('chart-text'),
          grid: themeColor('chart-grid-major'),
          pass: themeColor('correlation-up'),
          fail: themeColor('correlation-down'),
          limit: themeColor('correlation-down'),
          nominal: themeColor('nominal'),
          tooltipBg: themeColor('chart-tooltip-bg'),
          tooltipFont: themeColor('chart-tooltip-font'),
        });
        const pin = this.currentPin();
        return withFits(scatter, this.fitReport, pin && shownPin(pin, this.pairConversion()), points.input.name, {
          fits: Object.fromEntries(FIT_KINDS.map(({ kind }) => [kind, themeColor(`fit-${kind}`)])) as Record<FitKind, string>,
          pin: themeColor('chart-text'),
        });
      });
    },

    // the input pairs

    pairHelp: PAIR_HELP,
    shareColors: SHARE_COLORS,
    shareLegend,
    groupBar,
    groupTitle,
    groupTotal,
    groupWithoutLast,
    searchPercent,
    searchText,
    rankingNote,

    metricColumns(): CorrelationColumn[] {
      return (this.correlations?.outputs ?? []).filter((output) => output.kind === 'metric');
    },

    showsPairs(): boolean {
      return this.metricColumns().length > 0 && (this.correlations?.inputs.length ?? 0) >= 2;
    },

    // the metric the pairs are ranked for: the remembered one, or the first
    pairsMetric(): CorrelationColumn | undefined {
      const metrics = this.metricColumns();
      return metrics.find((column) => column.key === this.pairsChoice.metric) ?? metrics[0];
    },

    shownColumn(column: CorrelationColumn | undefined): CorrelationColumn | undefined {
      return column && convertColumn(column, this.conversionOf(column));
    },

    async pickPairsMetric(key: string) {
      this.pairsChoice = savePairsChoice({ ...this.pairsChoice, metric: key });
      this.showTarget();
      await this.refreshPairs();
    },

    pairSizes(): number[] {
      const largest = Math.min(this.correlations?.inputs.length ?? 2, MAX_GROUP_SIZE);
      return Array.from({ length: Math.max(largest - 1, 1) }, (_, i) => i + 2);
    },

    // how many inputs a group has: the remembered count, or as many as the job has
    pairSize(): number {
      return Math.min(this.pairsChoice.size, this.pairSizes().at(-1) ?? 2);
    },

    async pickPairsSize(size: number) {
      this.pairsChoice = savePairsChoice({ ...this.pairsChoice, size });
      await this.refreshPairs();
    },

    readGroups(metric: string, size: number): Promise<GroupRanking> {
      const query = new URLSearchParams({ output: metric, size: String(size) });
      return readJson<GroupRanking>(`/mosaic/api/pairs?${query.toString()}`);
    },

    showGroups(metric: string, ranking: GroupRanking) {
      this.pairRanking = ranking;
      this.pairRankingMetric = metric;
      this.pairError = '';
      if (ranking.size === 2 && ranking.groups.length > 0) this.pairStart = { metric, ranking };
    },

    async refreshPairs() {
      const metric = this.pairsMetric();
      if (!metric || !this.showsPairs()) return;
      const request = ++this._requests.ranking;
      const size = this.pairSize();
      try {
        const ranking = await this.readGroups(metric.key, size);
        if (request !== this._requests.ranking) return;
        this.showGroups(metric.key, ranking);
      } catch (e) {
        console.error('Could not rank the input pairs:', e);
        // what is shown may be of the metric picked before
        if (request === this._requests.ranking) {
          this.pairRanking = null;
          this.tradeOff = null;
        }
        return;
      }
      // a long search carries on without holding up whatever asked for the page's statistics
      if (this.pairRanking?.searching) void this.followPairs(metric.key, size, request);
      // a reload keeps what is being typed
      if (!this.tradeOff) this.showTarget();
      await this.refreshTradeOff();
    },

    async followPairs(metric: string, size: number, request: number) {
      const wanted = () => request === this._requests.ranking;
      try {
        // pairs are quick, so a bigger group's rows have names to show while it is searched for
        if (size > 2 && this.pairRanking?.groups.length === 0 && this.pairStart?.metric !== metric) {
          await followSearch(
            () => this.readGroups(metric, 2),
            wanted,
            (ranking) => (this.pairStart = ranking.groups.length > 0 ? { metric, ranking } : this.pairStart),
          );
        }
        await followSearch(
          () => this.readGroups(metric, size),
          wanted,
          (ranking) => this.showGroups(metric, ranking),
        );
      } catch (e) {
        console.error('Could not finish searching the inputs:', e);
        if (wanted() && this.pairRanking) {
          this.pairRanking = { ...this.pairRanking, searching: false };
          this.pairError = e instanceof Error ? e.message : String(e);
        }
      }
    },

    pairRows(): GroupRow[] {
      const start = this.pairStart?.metric === this.pairRankingMetric ? this.pairStart?.ranking : null;
      return groupRows(this.pairRanking, start ?? null);
    },

    pairStatus(): string {
      if (this.pairError) return this.pairError;
      return this.pairRanking ? this.pairRanking.reason : 'Fitting...';
    },

    pairNote(): string {
      return loneGroupNote(this.pairRanking?.groups ?? []);
    },

    // the open map's inputs, when this job has both
    openInputs(): [string, string] | null {
      const inputs = this.pairsChoice.inputs;
      const known = new Set(this.correlations?.inputs.map((column) => column.key));
      return inputs && inputs.every((key) => known.has(key)) ? inputs : null;
    },

    isOpenRow(row: GroupRow): boolean {
      return openRow(this.pairRows(), this.openInputs(), this.pickedGroup) === row.key;
    },

    // the map is of a group's first two inputs
    async openMap(row: GroupRow) {
      const [first, second] = row.inputs;
      if (!first || !second) return;
      this.pickedGroup = row.key;
      this.pairsChoice = savePairsChoice({
        ...this.pairsChoice,
        metric: this.pairsMetric()?.key ?? null,
        inputs: [first.key, second.key],
      });
      this.showTarget();
      await this.refreshTradeOff();
    },

    closeMap() {
      this.pairsChoice = savePairsChoice({ ...this.pairsChoice, inputs: null });
      this.tradeOff = null;
    },

    currentTarget(): number | undefined {
      const name = this.pairsMetric()?.name;
      return name === undefined ? undefined : this.pairsChoice.targets[name];
    },

    showTarget() {
      const target = this.currentTarget();
      this.targetInput =
        target === undefined ? '' : String(Number(shownTarget(target, this.conversionOf(this.pairsMetric())).toPrecision(10)));
    },

    async holdTarget(target: number | null) {
      const name = this.pairsMetric()?.name;
      if (name === undefined) return;
      this.pairsChoice = withTarget(this.pairsChoice, name, target);
      this.showTarget();
      await this.refreshTradeOff();
    },

    async applyTarget() {
      const target = typedTarget(this.targetInput, this.conversionOf(this.pairsMetric()));
      if (target !== undefined) await this.holdTarget(target);
    },

    async targetNominal() {
      const shown = this.tradeOff?.nominal_value;
      if (shown === null || shown === undefined) return;
      const to = this.conversionOf(this.pairsMetric());
      await this.holdTarget(to ? (shown - to.offset) / to.scale : shown);
    },

    async refreshTradeOff() {
      const metric = this.pairsMetric();
      const inputs = this.openInputs();
      const request = ++this._requests.tradeOff;
      if (!metric || !inputs) {
        this.tradeOff = null;
        return;
      }
      try {
        const unit = this.conversionOf(metric)?.unit ?? null;
        const query = tradeOffQuery(metric.key, inputs, this.currentTarget(), unit);
        const found = await readJson<TradeOff>(`/mosaic/api/pairs/trade-off?${query.toString()}`);
        if (request !== this._requests.tradeOff) return;
        this.tradeOff = found;
      } catch (e) {
        console.error('Could not draw the trade-off:', e);
        if (request === this._requests.tradeOff) this.tradeOff = null;
        return;
      }
      await this.drawTradeOff();
    },

    contourText(contour: Contour): string {
      return contourText(contour, this.tradeOff?.output.unit ?? null);
    },

    async drawTradeOff() {
      if (!this.tradeOff) return;
      await drawChart(TRADE_OFF_CHART_ID, () =>
        this.tradeOff
          ? tradeOffFigure(this.tradeOff, {
              font: themeColor('chart-text'),
              grid: themeColor('chart-grid-major'),
              limit: themeColor('correlation-down'),
              target: themeColor('chart-text'),
              guide: themeColor('chart-text'),
              nominal: themeColor('nominal'),
              low: themeColor('correlation-down'),
              high: themeColor('correlation-up'),
              tooltipBg: themeColor('chart-tooltip-bg'),
              tooltipFont: themeColor('chart-tooltip-font'),
            })
          : null,
      );
    },

    // the requirements

    leastText,
    moreText,
    countedText,
    passedText,
    passesNeededText,
    failedText,
    allowedText,
    totals,
    verdictOf,
    errorsText,
    requirementSettingRows: settingRows,
    shareHelp: SHARE_HELP,

    requirementHelp() {
      return requirementHelp(this.requirements);
    },

    async refreshRequirements() {
      const request = ++this._requests.requirements;
      const first = this.requirements === null;
      try {
        const query = requirementsQuery(this.boundsChoice).toString();
        const report = await readJson<RequirementsReport>(`/mosaic/api/requirements?${query}`);
        if (request !== this._requests.requirements) return;
        this.requirements = report;
      } catch (e) {
        console.error('Could not judge the requirements:', e);
        return;
      }
      // a reload keeps what is being typed
      if (first) this.showBoundsInput();
    },

    async countErrors(errorsFail: boolean) {
      this.boundsChoice = saveBoundsChoice({ ...this.boundsChoice, errorsFail });
      await this.refreshRequirements();
    },

    // the metric bounds

    limitText,
    boundChip,
    chipTitles: CHIP_TITLES,
    boundText,
    trialsText,

    boundHelp() {
      const found = this.bounds;
      return found
        ? boundHelp(found.coverage, found.confidence, found.needed)
        : { under: '', over: '', trials: '', at: '' };
    },

    // writes into the boxes what the requirements and the bounds are for
    showBoundsInput() {
      // a job without metrics, or without requirements, has its shares from the other
      const found = this.bounds?.metrics.length ? this.bounds : (this.requirements ?? this.bounds);
      const value = this.currentValue();
      const to = this.conversionOf(this.openBound()?.column);
      const failures = this.boundsChoice.failures ?? this.requirements?.allowed_failures;
      this.boundsInput = {
        coverage: found ? shareInput(this.boundsChoice.coverage ?? found.coverage) : '',
        confidence: found ? shareInput(this.boundsChoice.confidence ?? found.confidence) : '',
        failures: failures === undefined ? '' : String(failures),
        value: value === undefined ? '' : String(Number(shownTarget(value, to).toPrecision(10))),
      };
    },

    // a number box hands back a number once typed in
    async applyFailures() {
      const failures = typedFailures(String(this.boundsInput.failures));
      // what is not yet a count stays as typed
      if (failures === undefined) return;
      this.boundsChoice = saveBoundsChoice({ ...this.boundsChoice, failures });
      await this.refreshShares();
    },

    async applyShare(which: 'coverage' | 'confidence') {
      const share = typedShare(this.boundsInput[which]);
      // what is not yet a percentage stays as typed
      if (share === undefined) return;
      this.boundsChoice = saveBoundsChoice({ ...this.boundsChoice, [which]: share });
      await this.refreshShares();
    },

    async resetShares() {
      this.boundsChoice = saveBoundsChoice({ ...this.boundsChoice, coverage: null, confidence: null, failures: null });
      await this.refreshShares();
    },

    // everything judged by the probability and confidence
    async refreshShares() {
      await Promise.all([this.refreshRequirements(), this.refreshBounds()]);
      this.showBoundsInput();
    },

    async refreshBounds() {
      const request = ++this._requests.bounds;
      const first = this.bounds === null;
      try {
        const report = await readJson<BoundsReport>(`/mosaic/api/bounds?${boundsQuery(this.boundsChoice).toString()}`);
        await this.loadUnits(report.metrics.map((bound) => bound.column.unit));
        if (request !== this._requests.bounds) return;
        this.bounds = report;
      } catch (e) {
        console.error('Could not bound the metrics:', e);
        return;
      }
      // a reload keeps what is being typed
      if (first) this.showBoundsInput();
      await this.refreshHistogram();
    },

    // each metric's bounds in the unit picked for it
    shownBounds(): MetricBound[] {
      return (this.bounds?.metrics ?? []).map((bound) => convertBound(bound, this.conversionOf(bound.column)));
    },

    // the recorded bound of the open histogram, when this job has its metric
    openBound(): MetricBound | undefined {
      return this.bounds?.metrics.find((bound) => bound.column.key === this.boundsChoice.metric);
    },

    // another metric's histogram stays until the new one arrives, since a page that shrinks in between scrolls away
    async toggleHistogram(key: string) {
      const metric = this.boundsChoice.metric === key ? null : key;
      this.boundsChoice = saveBoundsChoice({ ...this.boundsChoice, metric });
      this.showBoundsInput();
      await this.refreshHistogram();
      // moves only when the plot is not already on screen
      if (metric !== null) {
        document.getElementById(HISTOGRAM_PANEL_ID)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
      }
    },

    // the value asked about for the open metric, in the recorded unit
    currentValue(): number | undefined {
      const name = this.openBound()?.column.name;
      return name === undefined ? undefined : this.boundsChoice.values[name];
    },

    async holdValue(value: number | null) {
      const name = this.openBound()?.column.name;
      if (name === undefined) return;
      this.boundsChoice = withValue(this.boundsChoice, name, value);
      this.showBoundsInput();
      await this.refreshHistogram();
    },

    async applyValue() {
      const value = typedTarget(this.boundsInput.value, this.conversionOf(this.openBound()?.column));
      if (value !== undefined) await this.holdValue(value);
    },

    atText(): string {
      return this.histogram ? atText(convertValues(this.histogram, this.conversionOf(this.histogram.column))) : '';
    },

    async refreshHistogram() {
      const bound = this.openBound();
      const request = ++this._requests.histogram;
      if (!bound) {
        this.histogram = null;
        return;
      }
      try {
        const query = valuesQuery(bound.column.key, this.currentValue(), this.bounds?.confidence ?? 0.95);
        const found = await readJson<MetricValues>(`/mosaic/api/bounds/values?${query.toString()}`);
        if (request !== this._requests.histogram) return;
        this.histogram = found;
      } catch (e) {
        console.error('Could not load the metric:', e);
        if (request === this._requests.histogram && this.histogram?.column.key !== bound.column.key) this.histogram = null;
        return;
      }
      await this.drawHistogram();
    },

    async drawHistogram() {
      if (!this.histogram) return;
      await drawChart(HISTOGRAM_CHART_ID, () => {
        const bound = this.openBound();
        if (!this.histogram || !bound || !this.bounds || this.histogram.column.key !== bound.column.key) return null;
        const to = this.conversionOf(bound.column);
        return histogramFigure(convertValues(this.histogram, to), convertBound(bound, to), this.bounds.coverage, {
          font: themeColor('chart-text'),
          grid: themeColor('chart-grid-major'),
          bar: themeColor('correlation-up'),
          limit: themeColor('correlation-down'),
          bound: themeColor('chart-text'),
          nominal: themeColor('nominal'),
          asked: themeColor('asked'),
          tooltipBg: themeColor('chart-tooltip-bg'),
          tooltipFont: themeColor('chart-tooltip-font'),
        });
      });
    },
  };
}

window.mosaic = mosaic;
