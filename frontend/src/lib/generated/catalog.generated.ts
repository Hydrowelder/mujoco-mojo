// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// ============================================================
// AUTO-GENERATED - do not edit manually.
// Source: src/mujoco_mojo/utils/layers/dojo/lab_graph.py
// Regenerate: python scripts/gen_ts_models.py
// ============================================================

// only tests import this. the page is handed the catalog by the server
import type { NodeSpec } from "../lab/editor/catalog";

export const LAB_CATALOG: NodeSpec[] = [
  {
    "type": "Signal/signal_in",
    "title": "Signal In",
    "tone": "src",
    "width": 240,
    "description": "Reads one signal of the trial.",
    "keywords": [],
    "inputs": [],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 0,
    "repeats": false,
    "bypass": false,
    "actions": [
      "open_lab"
    ],
    "settings": [
      {
        "name": "column",
        "description": "The exact name of the signal this node reads.",
        "default": "time",
        "choices": [],
        "choice_docs": {},
        "widget": "signal",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Signal/signal_out",
    "title": "Signal Out",
    "tone": "sink",
    "width": 200,
    "description": "Names the result as a new signal, which can then be plotted.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": false,
    "actions": [
      "plot"
    ],
    "settings": [
      {
        "name": "label",
        "description": "The name of the new signal, which must not contain `/`.",
        "default": "",
        "choices": [],
        "choice_docs": {},
        "widget": "text",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "unit",
        "description": "Concrete Pint unit string, e.g. `meter / second`. When `dimension` is also set, both must have the same dimensionality.",
        "default": "",
        "choices": [],
        "choice_docs": {},
        "widget": "text",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "dimension",
        "description": "Pint dimension expression for the physical quantity, e.g. `[length] / [time]`. Tags the quantity without committing to a concrete unit, which is the right choice for built-in signals since the modeling unit system isn't knowable.",
        "default": "",
        "choices": [],
        "choice_docs": {},
        "widget": "text",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "quantity",
        "description": "Free-form hint that separates quantities Pint cannot tell apart, e.g. `torque` versus energy.",
        "default": "",
        "choices": [],
        "choice_docs": {},
        "widget": "text",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "transform_type",
        "description": "How this signal's grouped `:x/:y/:z` or `:w/:x/:y/:z` components transform under `change_frame()`. Only set it for channels that are grouped into such a family.",
        "default": "",
        "choices": [
          "point",
          "vector",
          "quaternion",
          "scalar"
        ],
        "choice_docs": {
          "point": "a position, moved and rotated by a change of frame",
          "vector": "a velocity, force or direction, rotated but not moved by a change of frame",
          "quaternion": "an orientation, composed with the frame's",
          "scalar": "a value a change of frame leaves as it is, such as an energy, distance or angle"
        },
        "widget": "choice",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "enumeration_map",
        "description": "Labels for an integer-coded signal, mapping each label to its code, e.g. `{\"IDLE\": 0, \"RUNNING\": 1}`. The column still holds the codes (as floats, like all telemetry); `convert_enums()` swaps them for labels and the Dojo shows the labels on the plot. Codes must be unique. Build it from an enum class with `ColumnMetadata.from_enum()`.",
        "default": "",
        "choices": [],
        "choice_docs": {},
        "widget": "text",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "description",
        "description": "Free-text explanation of what this column holds, e.g. `Torque the PD controller commands at the elbow, before the actuator's gear ratio`. It tells apart columns whose names look alike. An empty string means no description.",
        "default": "",
        "choices": [],
        "choice_docs": {},
        "widget": "text",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Signal/constant",
    "title": "Constant",
    "tone": "math",
    "width": 180,
    "description": "A number, the same at every sample.",
    "keywords": [],
    "inputs": [],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 0,
    "repeats": false,
    "bypass": false,
    "actions": [],
    "settings": [
      {
        "name": "value",
        "description": "The value of every sample.",
        "default": 0.0,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": null,
        "max": null,
        "step": 0.1,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Signal/variable",
    "title": "Variable",
    "tone": "math",
    "width": 220,
    "description": "A value of the trial, the same at every sample: its number, a named value or a metric.",
    "keywords": [],
    "inputs": [],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 0,
    "repeats": false,
    "bypass": false,
    "actions": [],
    "settings": [
      {
        "name": "name",
        "description": "`Trial/number`, `Named/<name>` or `Metric/<name>`.",
        "default": "Trial/number",
        "choices": [],
        "choice_docs": {},
        "widget": "variable",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Smoothing/low_pass",
    "title": "Low Pass",
    "tone": "filt",
    "width": 200,
    "description": "Applies a 1st-order Exponential Moving Average (EMA) to smooth the signal.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "alpha",
        "description": "Smoothing factor (0 < alpha <= 1). Lower values result in heavier smoothing.",
        "default": 0.1,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": 0.001,
        "max": 1.0,
        "step": 0.01,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Smoothing/high_pass",
    "title": "High Pass",
    "tone": "filt",
    "width": 200,
    "description": "Removes low-frequency drift or steady-state offsets.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "alpha",
        "description": "Smoothing factor used for the underlying low-pass component.",
        "default": 0.1,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": 0.001,
        "max": 1.0,
        "step": 0.01,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Smoothing/rolling_mean",
    "title": "Rolling Mean",
    "tone": "filt",
    "width": 200,
    "description": "Applies a sliding window average to the signal.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "window",
        "description": "Size of the sliding window in samples.",
        "default": 10,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": 1.0,
        "max": null,
        "step": 1.0,
        "precision": 0
      },
      {
        "name": "center",
        "description": "If True, centers the window on the current sample to minimize phase lag.",
        "default": true,
        "choices": [],
        "choice_docs": {},
        "widget": "toggle",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Smoothing/median",
    "title": "Median",
    "tone": "filt",
    "width": 200,
    "description": "Applies a sliding window median filter.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "window",
        "description": "Size of the sliding window in samples.",
        "default": 10,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": 1.0,
        "max": null,
        "step": 1.0,
        "precision": 0
      }
    ],
    "offered": true
  },
  {
    "type": "Smoothing/savitzky_golay",
    "title": "Savitzky-Golay",
    "tone": "filt",
    "width": 200,
    "description": "Applies a Savitzky-Golay smoothing filter by fitting a polynomial to the data.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "window",
        "description": "Number of samples in the sliding window; must be an odd integer.",
        "default": 11,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": 3.0,
        "max": null,
        "step": 2.0,
        "precision": 0
      },
      {
        "name": "order",
        "description": "The order of the polynomial used to fit the samples.",
        "default": 2,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": 1.0,
        "max": null,
        "step": 1.0,
        "precision": 0
      }
    ],
    "offered": true
  },
  {
    "type": "Smoothing/gaussian",
    "title": "Gaussian",
    "tone": "filt",
    "width": 200,
    "description": "Smooths the signal with a Gaussian of a width in seconds, which adds no lag or ringing.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "width",
        "description": "The standard deviation of the Gaussian in seconds. A sample is mostly the average of those within about twice this far.",
        "default": 0.05,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": 0.0001,
        "max": null,
        "step": 0.01,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Smoothing/hampel",
    "title": "Hampel",
    "tone": "filt",
    "width": 200,
    "description": "Replaces each outlier, such as a one-sample spike, with the median of the samples around it.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "window",
        "description": "Number of samples around each one that its median and spread are taken over.",
        "default": 7,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": 3.0,
        "max": null,
        "step": 1.0,
        "precision": 0
      },
      {
        "name": "sigmas",
        "description": "How many scaled median absolute deviations from the median a sample has to be to count as an outlier.",
        "default": 3.0,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": 0.1,
        "max": null,
        "step": 0.5,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Smoothing/detrend",
    "title": "Detrend",
    "tone": "filt",
    "width": 200,
    "description": "Removes a straight line, or a polynomial, fitted to the signal over time, such as a slow drift.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "order",
        "description": "The degree of the polynomial: 0 removes the mean, 1 a line, 2 a parabola.",
        "default": 1,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": 0.0,
        "max": 10.0,
        "step": 1.0,
        "precision": 0
      }
    ],
    "offered": true
  },
  {
    "type": "Arithmetic/scale",
    "title": "Scale",
    "tone": "filt",
    "width": 200,
    "description": "Applies a linear transformation: (value * factor) + offset.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "factor",
        "description": "Multiplicative gain applied to the signal.",
        "default": 1.0,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": null,
        "max": null,
        "step": 0.1,
        "precision": null
      },
      {
        "name": "offset",
        "description": "Additive constant applied after scaling.",
        "default": 0.0,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": null,
        "max": null,
        "step": 0.1,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Arithmetic/absolute_value",
    "title": "Absolute Value",
    "tone": "filt",
    "width": 200,
    "description": "Rectifies the signal by taking the magnitude of every sample.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": true
  },
  {
    "type": "Arithmetic/log",
    "title": "Log",
    "tone": "math",
    "width": 200,
    "description": "Applies a logarithm to the signal. Defaults to natural log (base e).",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "base",
        "description": "Logarithm base. Use e (2.718...) for natural log, 2 for log2, 10 for log10.",
        "default": 2.718281828459045,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": 1e-09,
        "max": null,
        "step": 0.1,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Arithmetic/exp",
    "title": "Exp",
    "tone": "math",
    "width": 200,
    "description": "Raises a base to the power of each signal sample. Defaults to e^x.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "base",
        "description": "The base to exponentiate. Use e (2.718...) for the natural exponential.",
        "default": 2.718281828459045,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": 1e-09,
        "max": null,
        "step": 0.1,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Arithmetic/power",
    "title": "Power",
    "tone": "math",
    "width": 200,
    "description": "Raises each signal sample to a fixed exponent. Supports fractional exponents (e.g. 0.5 for sqrt).",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "exponent",
        "description": "The power to raise each sample to. Use 0.5 for square root, 1/3 for cube root.",
        "default": 2.0,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": null,
        "max": null,
        "step": 0.1,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Trigonometry/trig",
    "title": "Trig",
    "tone": "trig",
    "width": 200,
    "description": "Applies a trigonometric or angle-conversion function to the signal.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "func",
        "description": "The trig function to apply.",
        "default": "sin",
        "choices": [
          "sin",
          "cos",
          "tan",
          "asin",
          "acos",
          "atan",
          "sinh",
          "cosh",
          "tanh",
          "degrees",
          "radians"
        ],
        "choice_docs": {
          "sin": "sine",
          "cos": "cosine",
          "tan": "tangent",
          "asin": "inverse sine (arcsin)",
          "acos": "inverse cosine (arccos)",
          "atan": "inverse tangent (arctan)",
          "sinh": "hyperbolic sine",
          "cosh": "hyperbolic cosine",
          "tanh": "hyperbolic tangent",
          "degrees": "radians converted to degrees",
          "radians": "degrees converted to radians"
        },
        "widget": "choice",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Comparison/sign",
    "title": "Sign",
    "tone": "comp",
    "width": 200,
    "description": "Returns the sign of each sample: 1 for positive, -1 for negative, 0 for zero.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": true
  },
  {
    "type": "Comparison/compare",
    "title": "Compare",
    "tone": "comp",
    "width": 180,
    "description": "1 where a is greater than, less than or equal to b, as the operator says, else 0.",
    "keywords": [
      "if",
      "greater",
      "less",
      "equal",
      "threshold",
      "condition",
      "test"
    ],
    "inputs": [
      "a",
      "b"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 2,
    "repeats": false,
    "bypass": false,
    "actions": [],
    "settings": [
      {
        "name": "operator",
        "description": "How a is compared with b: gt (>), gte (>=), lt (<), lte (<=), eq (==) or neq (!=).",
        "default": "gt",
        "choices": [
          "gt",
          "gte",
          "lt",
          "lte",
          "eq",
          "neq"
        ],
        "choice_docs": {
          "gt": "a is greater than b",
          "gte": "a is greater than or equal to b",
          "lt": "a is less than b",
          "lte": "a is less than or equal to b",
          "eq": "a equals b",
          "neq": "a does not equal b"
        },
        "widget": "choice",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Bounding/clip",
    "title": "Clip",
    "tone": "filt",
    "width": 200,
    "description": "Clamps the signal values within a specified range.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "min",
        "description": "Optional lower bound; values below this will be set to min.",
        "default": null,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "max",
        "description": "Optional upper bound; values above this will be set to max.",
        "default": null,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Bounding/deadband",
    "title": "Deadband",
    "tone": "filt",
    "width": 200,
    "description": "Suppresses noise around zero by forcing values below a threshold to zero.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "threshold",
        "description": "Magnitude threshold; values where abs(x) <= threshold are set to 0.",
        "default": 0.01,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": 0.0,
        "max": null,
        "step": 0.001,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Bounding/wrap",
    "title": "Wrap",
    "tone": "filt",
    "width": 200,
    "description": "Keeps circular data (like Euler angles or radians) within a specific range.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "lb",
        "description": "Lower boundary for the wrap operation.",
        "default": -3.141592653589793,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": null,
        "max": null,
        "step": 0.1,
        "precision": null
      },
      {
        "name": "ub",
        "description": "Upper boundary for the wrap operation.",
        "default": 3.141592653589793,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": null,
        "max": null,
        "step": 0.1,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Bounding/taring",
    "title": "Taring",
    "tone": "util",
    "width": 200,
    "description": "Offsets the entire signal so that the first sample is zero.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": true
  },
  {
    "type": "Bounding/normalize",
    "title": "Normalize",
    "tone": "util",
    "width": 200,
    "description": "Rescales the signal to the range [0, 1].",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": true
  },
  {
    "type": "Bounding/round",
    "title": "Round",
    "tone": "util",
    "width": 200,
    "description": "Quantizes the signal to a fixed number of decimal places.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "method",
        "description": "Rounding method: round (nearest), floor (toward -inf), or ceil (toward +inf).",
        "default": "round",
        "choices": [
          "round",
          "floor",
          "ceil"
        ],
        "choice_docs": {
          "round": "to the nearest value",
          "floor": "down, to the value below",
          "ceil": "up, to the value above"
        },
        "widget": "choice",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "decimals",
        "description": "Number of decimal places to round to (only used when method is 'round').",
        "default": 0,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": 0.0,
        "max": null,
        "step": 1.0,
        "precision": 0
      }
    ],
    "offered": true
  },
  {
    "type": "Bounding/trim",
    "title": "Trim",
    "tone": "comp",
    "width": 220,
    "description": "Keeps the signal from start to end, in seconds, and where the condition equals a value or is not zero. The rest is missing.",
    "keywords": [],
    "inputs": [
      "signal",
      "condition"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "start",
        "description": "The first time kept, in seconds. Leave blank to keep from the beginning.",
        "default": null,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "end",
        "description": "The last time kept, in seconds. Leave blank to keep to the end.",
        "default": null,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "equals",
        "description": "The value of where_col that keeps a sample. Leave blank to keep those where it is not zero.",
        "default": null,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Logic/select",
    "title": "Select",
    "tone": "comp",
    "width": 180,
    "description": "An if/else for each sample: `then` where the condition is not zero, and `else` where it is zero.",
    "keywords": [
      "if",
      "else",
      "then",
      "conditional",
      "ternary",
      "choose",
      "switch",
      "branch"
    ],
    "inputs": [
      "condition",
      "then",
      "else"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 3,
    "repeats": false,
    "bypass": false,
    "actions": [],
    "settings": [],
    "offered": true
  },
  {
    "type": "Logic/match",
    "title": "Match",
    "tone": "comp",
    "width": 220,
    "description": "A match/case for each sample: the first signal after the selector where the selector equals the first case, the next where it equals the second, and so on, else `otherwise`.",
    "keywords": [
      "case",
      "switch",
      "mode",
      "state",
      "lookup",
      "choose",
      "enum"
    ],
    "inputs": [
      "selector",
      "a",
      "b"
    ],
    "outputs": [
      "signal"
    ],
    "names": [
      "selector",
      "a",
      "b",
      "c",
      "d",
      "f",
      "g",
      "h",
      "i",
      "j",
      "k",
      "l",
      "m",
      "n",
      "o",
      "p",
      "q",
      "r",
      "s",
      "u",
      "v",
      "w",
      "x",
      "y",
      "z"
    ],
    "prefix": "x",
    "required": 3,
    "repeats": true,
    "bypass": false,
    "actions": [],
    "settings": [
      {
        "name": "cases",
        "description": "The values to look for, separated by commas. The first goes with the first signal after the selector, the second with the next, and so on, such as `0, 1, 2`.",
        "default": "0, 1",
        "choices": [],
        "choice_docs": {},
        "widget": "text",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "otherwise",
        "description": "What it gives where the selector matches no case. Missing when not set.",
        "default": null,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Logic/logic",
    "title": "Logic",
    "tone": "comp",
    "width": 200,
    "description": "1 where every input, any input or an odd number of inputs is not zero, as the operator says, else 0.",
    "keywords": [
      "and",
      "or",
      "xor",
      "boolean",
      "combine conditions"
    ],
    "inputs": [
      "a",
      "b"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 2,
    "repeats": true,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "operator",
        "description": "`and` is true where every input is, `or` where any is, and `xor` where an odd number are.",
        "default": "and",
        "choices": [
          "and",
          "or",
          "xor"
        ],
        "choice_docs": {
          "and": "true where every input is",
          "or": "true where any input is",
          "xor": "true where an odd number of the inputs are"
        },
        "widget": "choice",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Logic/not",
    "title": "Not",
    "tone": "comp",
    "width": 200,
    "description": "1 where the signal is zero, else 0.",
    "keywords": [
      "invert",
      "negate",
      "boolean",
      "flip"
    ],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": true
  },
  {
    "type": "Logic/timing",
    "title": "Timing",
    "tone": "comp",
    "width": 200,
    "description": "1 from the first time the signal is not zero, once it has been so for some seconds, or only when it turns so, as the mode says.",
    "keywords": [
      "latch",
      "debounce",
      "hold",
      "edge",
      "trigger",
      "delay"
    ],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "mode",
        "description": "`latch`: true from the first time the signal is. `held`: true once it has been true for `seconds`. `edge`: true only on the sample where it turns true.",
        "default": "latch",
        "choices": [
          "latch",
          "held",
          "edge"
        ],
        "choice_docs": {
          "latch": "true from the first time the signal is",
          "held": "true once the signal has been true for the seconds set, without a break",
          "edge": "true only on the sample where the signal turns true"
        },
        "widget": "choice",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "seconds",
        "description": "How long the signal has to stay true, for `held`.",
        "default": 0.0,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": 0.0,
        "max": null,
        "step": 1.0,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Statistics/over_time",
    "title": "Over Time",
    "tone": "math",
    "width": 200,
    "description": "Reduces one signal over the whole trial to one value, the same at every sample. It does not combine several signals, which across_signals does.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "statistic",
        "description": "What to take of the signal over the whole trial.",
        "default": "mean",
        "choices": [
          "mean",
          "median",
          "min",
          "max",
          "standard_deviation",
          "mode",
          "first",
          "last"
        ],
        "choice_docs": {
          "mean": "the average of the whole trial",
          "median": "the middle value of the trial",
          "min": "the smallest value of the trial",
          "max": "the largest value of the trial, such as a peak",
          "standard_deviation": "how far the values spread from their mean",
          "mode": "the most common value",
          "first": "the value at the first sample",
          "last": "the value at the last sample, such as a final value"
        },
        "widget": "choice",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Statistics/across_signals",
    "title": "Across Signals",
    "tone": "math",
    "width": 200,
    "description": "Combines two or more signals into one, such as their mean, sample by sample.",
    "keywords": [],
    "inputs": [
      "x0",
      "x1"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 2,
    "repeats": true,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "statistic",
        "description": "What to take of the inputs at each time step. `norm` is the length of the vector they make.",
        "default": "mean",
        "choices": [
          "mean",
          "sum",
          "median",
          "min",
          "max",
          "standard_deviation",
          "norm"
        ],
        "choice_docs": {
          "mean": "the average of the inputs at each time step",
          "sum": "the inputs added together at each time step",
          "median": "the middle of the inputs at each time step",
          "min": "the smallest of the inputs at each time step",
          "max": "the largest of the inputs at each time step",
          "standard_deviation": "how far the inputs spread from their mean at each time step",
          "norm": "the length of the vector the inputs make, such as a speed from its components"
        },
        "widget": "choice",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Statistics/rolling_stat",
    "title": "Rolling Statistic",
    "tone": "filt",
    "width": 200,
    "description": "Measures how much a signal is moving over a sliding window: its root mean square or its standard deviation.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "statistic",
        "description": "rms is the root mean square of the window, std its standard deviation.",
        "default": "rms",
        "choices": [
          "rms",
          "std"
        ],
        "choice_docs": {
          "rms": "the root mean square over the window, which follows the size of an oscillation",
          "std": "the standard deviation over the window, which follows how much the signal varies"
        },
        "widget": "choice",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "window",
        "description": "Size of the sliding window in samples.",
        "default": 10,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": 2.0,
        "max": null,
        "step": 1.0,
        "precision": 0
      },
      {
        "name": "center",
        "description": "If True, centers the window on the current sample.",
        "default": true,
        "choices": [],
        "choice_docs": {},
        "widget": "toggle",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Ordering/sort",
    "title": "Sort",
    "tone": "math",
    "width": 200,
    "description": "Sorts the signal's values in ascending or descending order.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "descending",
        "description": "Whether to sort in descending order.",
        "default": false,
        "choices": [],
        "choice_docs": {},
        "widget": "toggle",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Ordering/reverse",
    "title": "Reverse",
    "tone": "math",
    "width": 200,
    "description": "Reverses the order of the signal's values without changing their order of occurrence in time.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": true
  },
  {
    "type": "Vector/rotation",
    "title": "Rotation",
    "tone": "calc",
    "width": 220,
    "description": "Rotates a 3D vector component into a reference frame using a quaternion column. Its input has to be a signal itself, ending in :x, :y or :z.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "quat_col",
        "description": "Base name of the quaternion column group (e.g. 'Bodies/hand/xquat'). Leave unset together with an `origin_col` for a pure translation with no rotation.",
        "default": "",
        "choices": [],
        "choice_docs": {},
        "widget": "quaternion",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "invert",
        "description": "If True, transforms world-to-local (invert the quaternion rotation; with no `quat_col`, subtracts `origin_col` instead of adding it).",
        "default": true,
        "choices": [],
        "choice_docs": {},
        "widget": "toggle",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "origin_col",
        "description": "Base name of a position column group giving this frame's origin in world coordinates (e.g. 'Bodies/hand/xpos'). Only needed for position-type vectors, which need translating as well as rotating; leave unset for free vectors (velocity, angular velocity, force, etc.) that have no origin to translate against.",
        "default": "",
        "choices": [],
        "choice_docs": {},
        "widget": "origin",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Vector/translation",
    "title": "Translation",
    "tone": "calc",
    "width": 220,
    "description": "Translates a 3D vector by adding or subtracting another position column group - a reference-frame origin, a second point for a displacement, etc. Its input has to be a signal itself, ending in :x, :y or :z.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "origin_col",
        "description": "Base name of the position column group to add or subtract (e.g. 'Bodies/hand/xpos').",
        "default": "",
        "choices": [],
        "choice_docs": {},
        "widget": "origin",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "subtract",
        "description": "If True, subtracts origin_col (v - origin); if False, adds it (v + origin).",
        "default": true,
        "choices": [],
        "choice_docs": {},
        "widget": "toggle",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Arithmetic/expression",
    "title": "Expression",
    "tone": "math",
    "width": 220,
    "description": "One line of math over its inputs a, b, c and so on and the time t, in place of several arithmetic nodes.",
    "keywords": [],
    "inputs": [
      "a",
      "b"
    ],
    "outputs": [
      "signal"
    ],
    "names": [
      "a",
      "b",
      "c",
      "d",
      "f",
      "g",
      "h",
      "i",
      "j",
      "k",
      "l",
      "m",
      "n",
      "o",
      "p",
      "q",
      "r",
      "s",
      "u",
      "v",
      "w",
      "x",
      "y",
      "z"
    ],
    "prefix": "x",
    "required": 0,
    "repeats": true,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "expression",
        "description": "Math over the inputs, named a, b, c, d, f and so on in order (not e) and by any new name the user gave one, and t for time, such as `sqrt(a^2 + b^2) / c`. It takes + - * / % ^, one comparison at a time, pi, e and functions such as sin, sqrt, abs, min and max.",
        "default": "a",
        "choices": [],
        "choice_docs": {},
        "widget": "text",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Arithmetic/add",
    "title": "Add  (a + b)",
    "tone": "math",
    "width": 140,
    "description": "a + b.",
    "keywords": [],
    "inputs": [
      "a",
      "b"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 2,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": true
  },
  {
    "type": "Arithmetic/subtract",
    "title": "Subtract  (a - b)",
    "tone": "math",
    "width": 140,
    "description": "a - b.",
    "keywords": [],
    "inputs": [
      "a",
      "b"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 2,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": true
  },
  {
    "type": "Arithmetic/multiply",
    "title": "Multiply  (a × b)",
    "tone": "math",
    "width": 140,
    "description": "a * b.",
    "keywords": [],
    "inputs": [
      "a",
      "b"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 2,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": true
  },
  {
    "type": "Arithmetic/divide",
    "title": "Divide  (a ÷ b)",
    "tone": "math",
    "width": 140,
    "description": "a / b.",
    "keywords": [],
    "inputs": [
      "a",
      "b"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 2,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": true
  },
  {
    "type": "Calculus/derivative",
    "title": "Derivative",
    "tone": "calc",
    "width": 160,
    "description": "Computes the numerical rate of change using central differences. Of signal with respect to wrt, which is time unless given.",
    "keywords": [],
    "inputs": [
      "signal",
      "wrt"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": true
  },
  {
    "type": "Calculus/integral",
    "title": "Integral",
    "tone": "calc",
    "width": 160,
    "description": "Computes the area under the signal using the trapezoidal rule. Of signal over wrt, which is time unless given.",
    "keywords": [],
    "inputs": [
      "signal",
      "wrt"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": true
  },
  {
    "type": "Frequency/frequency_filter",
    "title": "Frequency Filter",
    "tone": "filt",
    "width": 200,
    "description": "Keeps or removes the frequencies of a signal above, below or between cutoffs given in Hz.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [
      {
        "name": "mode",
        "description": "What it does: low_pass keeps the frequencies below the cutoff, high_pass those above it, band_pass those between the cutoff and the upper edge, and band_stop removes them.",
        "default": "low_pass",
        "choices": [
          "low_pass",
          "high_pass",
          "band_pass",
          "band_stop"
        ],
        "choice_docs": {
          "low_pass": "keeps the frequencies below the cutoff and removes the ones above",
          "high_pass": "keeps the frequencies above the cutoff and removes the ones below",
          "band_pass": "keeps the frequencies between the cutoff and the upper edge",
          "band_stop": "removes the frequencies between the cutoff and the upper edge, such as a notch for a hum"
        },
        "widget": "choice",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "cutoff",
        "description": "The cutoff in Hz, or the lower edge of a band.",
        "default": 5.0,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": 0.001,
        "max": null,
        "step": 0.5,
        "precision": null
      },
      {
        "name": "upper",
        "description": "The upper edge of a band in Hz. A low or high pass does not use it.",
        "default": 20.0,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": 0.001,
        "max": null,
        "step": 0.5,
        "precision": null
      },
      {
        "name": "order",
        "description": "How steeply it cuts off, where a higher order is steeper and rings more.",
        "default": 4,
        "choices": [],
        "choice_docs": {},
        "widget": "number",
        "min": 1.0,
        "max": 10.0,
        "step": 1.0,
        "precision": 0
      },
      {
        "name": "zero_phase",
        "description": "If True, filters forwards and backwards so the result is not delayed, which doubles the steepness. If False, filters once, which delays the signal as a filter running in the simulation does.",
        "default": true,
        "choices": [],
        "choice_docs": {},
        "widget": "toggle",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Frequency/fft",
    "title": "FFT",
    "tone": "calc",
    "width": 220,
    "description": "The amplitude and frequency of each wave in a signal, as two outputs.",
    "keywords": [
      "spectrum",
      "fourier",
      "fft",
      "frequency content",
      "dominant frequency"
    ],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "amplitude",
      "frequency"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": false,
    "actions": [],
    "settings": [
      {
        "name": "window",
        "description": "The taper put on the signal first, so that its cut ends do not smear the peaks.",
        "default": "hann",
        "choices": [
          "hann",
          "hamming",
          "blackman",
          "none"
        ],
        "choice_docs": {
          "hann": "a smooth taper, a good default",
          "hamming": "like hann, but it leaves a little of the signal at its ends",
          "blackman": "a stronger taper, with less leakage and wider peaks",
          "none": "no taper, so the cut ends of the signal can smear the peaks"
        },
        "widget": "choice",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "remove_mean",
        "description": "Takes the mean off first, so that a constant offset does not hide the low frequencies.",
        "default": true,
        "choices": [],
        "choice_docs": {},
        "widget": "toggle",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Display/inspector",
    "title": "Inspector",
    "tone": "util",
    "width": 360,
    "description": "Plots what is wired to it on the canvas, for the open trial, against time or whatever is wired to x. It makes nothing.",
    "keywords": [
      "plot",
      "graph",
      "chart",
      "view",
      "look at",
      "show a signal",
      "scope",
      "probe"
    ],
    "inputs": [
      "x",
      "signal"
    ],
    "outputs": [],
    "names": [],
    "prefix": "signal",
    "required": 0,
    "repeats": true,
    "bypass": false,
    "actions": [
      "expand"
    ],
    "settings": [
      {
        "name": "title",
        "description": "A title over the plot.",
        "default": "",
        "choices": [],
        "choice_docs": {},
        "widget": "hidden",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "show_legend",
        "description": "Whether each line is named.",
        "default": true,
        "choices": [],
        "choice_docs": {},
        "widget": "hidden",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "style",
        "description": "How each signal is drawn.",
        "default": "lines",
        "choices": [
          "lines",
          "points",
          "both"
        ],
        "choice_docs": {
          "lines": "each signal as a line",
          "points": "each signal as separate points",
          "both": "each signal as a line with its points marked"
        },
        "widget": "hidden",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "x_min",
        "description": "The left edge of the plot, or None to fit the data.",
        "default": null,
        "choices": [],
        "choice_docs": {},
        "widget": "hidden",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "x_max",
        "description": "The right edge of the plot, or None to fit the data.",
        "default": null,
        "choices": [],
        "choice_docs": {},
        "widget": "hidden",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "y_min",
        "description": "The bottom of the plot, or None to fit the data.",
        "default": null,
        "choices": [],
        "choice_docs": {},
        "widget": "hidden",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "y_max",
        "description": "The top of the plot, or None to fit the data.",
        "default": null,
        "choices": [],
        "choice_docs": {},
        "widget": "hidden",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "log_x",
        "description": "Whether x is on a log scale.",
        "default": false,
        "choices": [],
        "choice_docs": {},
        "widget": "hidden",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      },
      {
        "name": "log_y",
        "description": "Whether y is on a log scale.",
        "default": false,
        "choices": [],
        "choice_docs": {},
        "widget": "hidden",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Display/note",
    "title": "Note",
    "tone": "util",
    "width": 260,
    "description": "Words for whoever reads the lab, such as what a part of it is for. It changes nothing, and the Search labs box finds it.",
    "keywords": [
      "comment",
      "documentation",
      "annotation",
      "describe",
      "label",
      "readme",
      "explain"
    ],
    "inputs": [],
    "outputs": [],
    "names": [],
    "prefix": "x",
    "required": 0,
    "repeats": false,
    "bypass": false,
    "actions": [
      "edit_note"
    ],
    "settings": [
      {
        "name": "text",
        "description": "What this part of the lab is for or how it works, in plain sentences. It changes nothing.",
        "default": "",
        "choices": [],
        "choice_docs": {},
        "widget": "hidden",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Template/template_in",
    "title": "Template In",
    "tone": "tmpl",
    "width": 180,
    "description": "An input of a template, fed by what is wired to it where the template is used. Only for building a template.",
    "keywords": [],
    "inputs": [],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 0,
    "repeats": false,
    "bypass": false,
    "actions": [],
    "settings": [
      {
        "name": "label",
        "description": "The port's name, which no other input, or no other output, of the template may have.",
        "default": "",
        "choices": [],
        "choice_docs": {},
        "widget": "text",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Template/template_out",
    "title": "Template Out",
    "tone": "tmpl",
    "width": 180,
    "description": "An output of a template. Only for building a template.",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": false,
    "actions": [],
    "settings": [
      {
        "name": "label",
        "description": "The port's name, which no other input, or no other output, of the template may have.",
        "default": "",
        "choices": [],
        "choice_docs": {},
        "widget": "text",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Template/template_ref",
    "title": "Template",
    "tone": "tmpl",
    "width": 200,
    "description": "Runs a saved template as one node. Its inputs are the template's, in the order listed, and its second output is wired as name.1.",
    "keywords": [],
    "inputs": [],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 0,
    "repeats": true,
    "bypass": false,
    "actions": [
      "open_lab"
    ],
    "settings": [
      {
        "name": "name",
        "description": "The saved template's name, as it is listed.",
        "default": "",
        "choices": [],
        "choice_docs": {},
        "widget": "template",
        "min": null,
        "max": null,
        "step": null,
        "precision": null
      }
    ],
    "offered": true
  },
  {
    "type": "Trigonometry/sin",
    "title": "Sin",
    "tone": "trig",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Trigonometry/cos",
    "title": "Cos",
    "tone": "trig",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Trigonometry/tan",
    "title": "Tan",
    "tone": "trig",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Trigonometry/asin",
    "title": "Arcsin",
    "tone": "trig",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Trigonometry/acos",
    "title": "Arccos",
    "tone": "trig",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Trigonometry/atan",
    "title": "Arctan",
    "tone": "trig",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Trigonometry/sinh",
    "title": "Sinh",
    "tone": "trig",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Trigonometry/cosh",
    "title": "Cosh",
    "tone": "trig",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Trigonometry/tanh",
    "title": "Tanh",
    "tone": "trig",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Trigonometry/degrees",
    "title": "Degrees (rad→°)",
    "tone": "trig",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Trigonometry/radians",
    "title": "Radians (°→rad)",
    "tone": "trig",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Comparison/gt",
    "title": "Greater Than  (a > b)",
    "tone": "comp",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "a",
      "b"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 2,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Comparison/gte",
    "title": "Grt. or Equal  (a >= b)",
    "tone": "comp",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "a",
      "b"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 2,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Comparison/lt",
    "title": "Less Than  (a < b)",
    "tone": "comp",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "a",
      "b"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 2,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Comparison/lte",
    "title": "Less or Equal  (a <= b)",
    "tone": "comp",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "a",
      "b"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 2,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Comparison/eq",
    "title": "Equal  (a == b)",
    "tone": "comp",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "a",
      "b"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 2,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Comparison/neq",
    "title": "Not Equal  (a != b)",
    "tone": "comp",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "a",
      "b"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 2,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Statistics/stat_max",
    "title": "Max",
    "tone": "math",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Statistics/stat_min",
    "title": "Min",
    "tone": "math",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Statistics/stat_mean",
    "title": "Mean",
    "tone": "math",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Statistics/stat_median",
    "title": "Median",
    "tone": "math",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Statistics/stat_mode",
    "title": "Mode",
    "tone": "math",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Statistics/stat_standard_deviation",
    "title": "Standard Deviation",
    "tone": "math",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Statistics/stat_first",
    "title": "First",
    "tone": "math",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Statistics/stat_last",
    "title": "Last",
    "tone": "math",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "signal"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 1,
    "repeats": false,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  },
  {
    "type": "Arithmetic/norm",
    "title": "Norm  ‖x‖₂",
    "tone": "math",
    "width": 180,
    "description": "",
    "keywords": [],
    "inputs": [
      "x0",
      "x1"
    ],
    "outputs": [
      "signal"
    ],
    "names": [],
    "prefix": "x",
    "required": 2,
    "repeats": true,
    "bypass": true,
    "actions": [],
    "settings": [],
    "offered": false
  }
];
