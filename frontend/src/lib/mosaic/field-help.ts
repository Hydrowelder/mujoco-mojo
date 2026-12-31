// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// what each input of the Mosaic does, in a few words for its tooltip. the columns of the tables have their own, beside
// the code that fills them
export const FIELD_HELP = {
  between: "Lists only the trials whose value is between these. Leave one empty for no limit.",
  sort: "Orders the trials by this column.",
  failedRequirement: "Lists only the trials that failed this requirement.",
  show: "What the charts show: the score, or one of the metrics.",
  window: "How many trials each average takes. Empty is a generation when the sampler has them, else a thirtieth of the trials.",
  rates: "How many equal parts of the trials in view get a rate of change of their own.",
  input: "The input whose draws are shown against its distribution.",
  choice: "Lists only the trials that drew this choice.",
  categories: "Counts only the trials whose input is one of the picked categories.",
  outcome: "The metric or requirement the formula estimates.",
  metric: "The metric whose variation the inputs explain.",
  paretoAxis: "A metric or a numeric input for this axis. The score is a metric too.",
  paretoDirection: "Which way is better. A metric starts as its declared direction and an input as lower, and your pick is kept.",
};
