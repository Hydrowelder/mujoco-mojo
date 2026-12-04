import type {
  CorrelationColumn,
  CorrelationReport,
  DojoStore,
  JobStatus,
  MetricConversions,
  PairPoints,
  TrialManifest,
  UnitGroup,
} from './models';
import { fetchWithTimeout, fetchWithRetry } from './lib/fetch-timeout';
import { trialOutcome } from './lib/trial-status';
import { correlationGrid, headingHeight, headingText, pairFigure, type GridRow } from './lib/correlations';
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
        const open = this.selectedPair;
        if (open) await this.selectPair(open.input.key, open.output.key);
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

    // the open pair with its metric in the unit picked for it
    shownPair(): PairPoints | null {
      const points = this.selectedPair;
      if (!points) return null;
      const { output } = points;
      return convertPair(points, conversionFor(this.metricConversions, output.unit, this.metricUnits[output.name]));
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
      await this.drawPair();
    },

    // a second click on the sorted column goes back to the strongest against any output
    sortCorrelations(output: string) {
      this.correlationSort = this.correlationSort === output ? null : output;
    },

    isSelectedPair(input: string, output: string): boolean {
      return this.selectedPair?.input.key === input && this.selectedPair.output.key === output;
    },

    async selectPair(input: string, output: string) {
      const query = new URLSearchParams({ source: input, output });
      try {
        const resp = await fetch(`/mosaic/api/correlations/pair?${query.toString()}`);
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        this.selectedPair = (await resp.json()) as PairPoints;
      } catch (e) {
        console.error('Could not load the pair:', e);
        this.selectedPair = null;
        return;
      }
      await this.drawPair();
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
      const { traces, layout } = pairFigure(points, {
        font: themeColor('chart-text'),
        grid: themeColor('chart-grid-major'),
        pass: themeColor('correlation-up'),
        fail: themeColor('correlation-down'),
        limit: themeColor('correlation-down'),
        nominal: themeColor('chart-text'),
        tooltipBg: themeColor('chart-tooltip-bg'),
        tooltipFont: themeColor('chart-tooltip-font'),
      });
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
