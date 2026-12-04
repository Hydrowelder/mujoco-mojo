import type {
  CorrelationColumn,
  CorrelationReport,
  Crossing,
  DojoStore,
  Fit,
  FitKind,
  FitPoint,
  FitReport,
  JobStatus,
  MetricConversions,
  PairPoints,
  TrialManifest,
  UnitConversion,
  UnitGroup,
} from './models';
import { fetchWithTimeout, fetchWithRetry } from './lib/fetch-timeout';
import { trialOutcome } from './lib/trial-status';
import {
  correlationGrid,
  hasPair,
  headingHeight,
  headingText,
  loadPairChoice,
  pairFigure,
  savePairChoice,
  type GridRow,
} from './lib/correlations';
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
} from './lib/curve-fits';
import {
  conversionFor,
  convertColumn,
  convertPair,
  fetchUnitGroups,
  loadMetricUnits,
  metricUnitGroups,
  pickMetricUnit,
  withConversions,
} from './lib/metric-units';
import { themeColor } from './lib/theme-colors';

const PAIR_CHART_ID = 'correlation-pair-chart';

// the chart's element with the event methods Plotly adds to it
type PlotElement = HTMLElement & {
  on(event: string, handler: (event: { points: { customdata: string }[] }) => void): void;
  removeAllListeners?(event: string): void;
};

function mosaic() {
  return {
    trials: [] as string[],
    loading: true,
    correlations: null as CorrelationReport | null,
    correlationSort: null as string | null,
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

    async init() {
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

      await this.refreshTiles();
      (Alpine.store('dojo') as DojoStore).startGlobalSync();

      // $store.dojo's own SSE handler already applies trial outcomes for
      // this event -- see startGlobalSync() in store.ts
      window.addEventListener('mojo-data-updated', () => {
        void this.refreshTiles(false);
        void this.refreshCorrelations();
      });

      // plotly takes its colors when it draws, so a theme toggle redraws the pair
      new MutationObserver(() => void this.drawPair()).observe(document.documentElement, {
        attributes: true,
        attributeFilter: ['class'],
      });

      this.loading = false;
      (Alpine.store('dojo') as DojoStore).setPageReady(true);
      // reads every trial, so the page does not wait for it
      void this.refreshCorrelations();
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

    async refreshCorrelations() {
      if (this._loadingCorrelations) return;
      this._loadingCorrelations = true;
      try {
        const resp = await fetch('/mosaic/api/correlations');
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        this.correlations = (await resp.json()) as CorrelationReport;
        const units = this.correlations.outputs.map((output) => output.unit);
        if (this.unitGroups.length === 0 && units.some((unit) => unit)) this.unitGroups = await fetchUnitGroups();
        this.metricConversions = await withConversions(this.metricConversions, units);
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

    correlationRows(): GridRow[] {
      if (!this.correlations) return [];
      return correlationGrid({ ...this.correlations, outputs: this.shownOutputs() }, this.correlationSort);
    },

    // from the unit the open pair's metric was recorded in to the one picked for it
    pairConversion(): UnitConversion | null {
      const output = this.selectedPair?.output;
      return output ? conversionFor(this.metricConversions, output.unit, this.metricUnits[output.name]) : null;
    },

    // the open pair with its metric in the unit picked for it
    shownPair(): PairPoints | null {
      return this.selectedPair ? convertPair(this.selectedPair, this.pairConversion()) : null;
    },

    // the unit filter's groups to offer the open pair's metric, and none for a requirement
    pairUnitMenu(): UnitGroup[] {
      return metricUnitGroups(this.unitGroups, this.metricConversions, this.selectedPair?.output.unit);
    },

    hasPairUnitMenu(): boolean {
      const recorded = this.selectedPair?.output.unit;
      return this.pairUnitMenu().some((group) => group.units.some((unit) => unit !== recorded));
    },

    async pickPairUnit(unit: string) {
      const output = this.selectedPair?.output;
      if (!output?.unit) return;
      this.metricUnits = pickMetricUnit(this.metricUnits, output.name, unit, output.unit);
      this.showPin();
      await this.refreshFits();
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
      // plotly is large, so the page fetches it when the first pair is opened
      const { default: Plotly } = await import('./lib/plotly');
      // the chart's box has a width only once alpine has shown it
      await new Promise((resolve) => requestAnimationFrame(resolve));
      const el = document.getElementById(PAIR_CHART_ID) as PlotElement | null;
      const points = this.shownPair();
      if (!el || !points) return;
      const scatter = pairFigure(points, {
        font: themeColor('chart-text'),
        grid: themeColor('chart-grid-major'),
        pass: themeColor('correlation-up'),
        fail: themeColor('correlation-down'),
        limit: themeColor('correlation-down'),
        nominal: themeColor('chart-text'),
        tooltipBg: themeColor('chart-tooltip-bg'),
        tooltipFont: themeColor('chart-tooltip-font'),
      });
      const pin = this.currentPin();
      const { traces, layout } = withFits(
        scatter,
        this.fitReport,
        pin && shownPin(pin, this.pairConversion()),
        points.input.name,
        {
          fits: Object.fromEntries(FIT_KINDS.map(({ kind }) => [kind, themeColor(`fit-${kind}`)])) as Record<FitKind, string>,
          pin: themeColor('chart-text'),
        },
      );
      await Plotly.react(el, traces, layout, { displayModeBar: false, responsive: true });
      el.removeAllListeners?.('plotly_click');
      el.on('plotly_click', (event) => {
        const trial = event.points[0]?.customdata;
        if (trial) window.location.href = `/mosaic/${encodeURIComponent(trial)}`;
      });
    },

    // same "primary button" base every tile gets, with the border swapped
    // same badge-success/-failure/-error classes monitor.html's own
    // success/failed/error trial grids use (a translucent tinted
    // background + colored border/text, not a solid fill) -- this grid is
    // effectively those three sections merged into one, so it should look
    // identical rather than inventing its own similar-but-different style.
    // Reads trial outcomes from $store.dojo rather than keeping its own
    // copy (see applyJobOutcomes() in store.ts).
    tileClass(trial: string): string {
      const tn = Number(trial.split('_').pop() ?? '0');
      const store = Alpine.store('dojo') as DojoStore;
      return `badge-${trialOutcome(tn, store.errorTrialNums, store.failureTrialNums)}`;
    },
  };
}

window.mosaic = mosaic;
