// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the Mosaic's requirements: whether each one is met, the trials showing it passes at least as often as asked

import type { RequirementRate, RequirementsReport } from "../../models";
import { boundsQuery, percentText, type BoundsChoice } from "./metric-bounds";

// rounded down, so a lower bound never reads as reaching what it falls short of. the sliver added is for a share such
// as 0.57, whose product falls just under
export const leastText = (share: number): string => `${Math.floor(share * 1e6 + 1e-7) / 1e4}%`;

export function requirementHelp(report: RequirementsReport | null) {
  const asked = report ? percentText(report.coverage) : "your probability";
  const sure = report ? percentText(report.confidence) : "your";
  // the one-sided confidence whose bound is the low end of a two-sided range
  const twoSided = report ? ` For the low end of a two-sided range, set confidence to ${percentText((1 + report.confidence) / 2)}.` : "";
  return {
    trials: "The random trials that gave a verdict. Terminated trials count, and the nominal trial doesn't.",
    passed: "How many passed, and how many it takes: of these trials, or of the fewest that could meet it if that's more.",
    failed: "How many failed, and how many could while still meeting it, out of the same number as the passes.",
    atLeast: `The lowest share of all possible trials that pass, with ${sure} confidence, one-sided.${twoSided}`,
    verdict: `Met when "At least" reaches ${asked}, and not met otherwise.`,
    more: "How many more trials would meet it, and how many of those may fail. Falls short means the trials show it passes less often than asked, so don't expect more to help.",
    allow: "The fewest failures to plan the number of trials for. Each takes more trials, and if your trials already allow more, that stands.",
    errors: "An errored trial has no verdict. Counting it as a failure is the cautious choice.",
  };
}

const MET = { text: "met", chip: "badge-success" };
const NOT_MET = { text: "not met", chip: "badge-failure" };

// why one is not met is said beside it, by moreText
export const verdictOf = (rate: RequirementRate) => (rate.verdict === "met" ? MET : NOT_MET);

const count = (n: number): string => n.toLocaleString("en-US");

export const countedText = (rate: RequirementRate): string =>
  rate.no_verdict > 0 ? `${count(rate.trials)} (${count(rate.no_verdict)} with no verdict)` : count(rate.trials);

export const passedText = (rate: RequirementRate): string => `${count(rate.passed)} (${percentText(rate.pass_rate)})`;

export const failedText = (rate: RequirementRate): string => count(rate.trials - rate.passed);

// beside the passes: how many it takes, saying of how many when that is more trials than there are
export function passesNeededText(rate: RequirementRate): string {
  const text = `needs ${count(rate.of_trials - rate.allowed)}`;
  return rate.of_trials === rate.trials ? text : `${text} of ${count(rate.of_trials)}`;
}

// beside the failures
export const allowedText = (rate: RequirementRate): string => `${count(rate.allowed)} allowed`;

// how many requirements are met, green when all are, and what meeting one takes of all the trials counted
export function totals(report: RequirementsReport | null): { label: string; value: string; tone: string }[] {
  if (!report) return [];
  const { trials, of_trials, allowed, requirements } = report;
  const met = requirements.filter((rate) => rate.verdict === "met").length;
  const plain = "text-ink-strong";
  return [
    {
      label: "Requirements met",
      value: `${count(met)} of ${count(requirements.length)}`,
      tone: met === requirements.length ? "text-success-600 dark:text-success-400" : "text-danger-600 dark:text-danger-400",
    },
    { label: "Trials counted", value: count(trials), tone: plain },
    { label: "Passes needed", value: `${count(of_trials - allowed)} of ${count(of_trials)}`, tone: plain },
    { label: "Failures allowed", value: count(allowed), tone: plain },
  ];
}

export function moreText(rate: RequirementRate): string {
  if (rate.verdict === "missed") return "falls short";
  if (rate.more === null) return "";
  if (rate.more_failures) return `${count(rate.more)} more trials, ${count(rate.more_failures)} may fail`;
  return `${count(rate.more)} more ${rate.more === 1 ? "pass" : "passes"}`;
}

export function errorsText(report: RequirementsReport | null): string {
  if (!report || report.errored === 0) return "";
  return report.errored === 1 ? "Count the errored trial as a failure" : `Count the ${count(report.errored)} errored trials as failures`;
}

export function requirementsQuery(choice: BoundsChoice): URLSearchParams {
  const query = boundsQuery(choice);
  if (choice.errorsFail) query.set("errors_fail", "true");
  if (choice.failures !== null) query.set("allowed_failures", String(choice.failures));
  return query;
}
