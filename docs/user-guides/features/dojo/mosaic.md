<!--
SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>

SPDX-License-Identifier: Apache-2.0
-->

# Mosaic

!!! abstract

    The **Mosaic** tool is the heart of the Dojo. While the Monitor tells you that a job finished, Mosaic shows you how it performed. It is a high-performance telemetry viewer designed to handle massive datasets while staying very customizable.

---

## Choosing a Trial

Mosaic opens on a tile for every trial that wrote telemetry. The tiles are colored the way the [Monitor](monitor.md) colors outcomes (green for a success, red for a requirement failure, yellow for an error), so you can go straight to the trials worth a look. Click a tile to open that trial.

<figure markdown="span">
    ![Trial list](../../../assets/user-guides/mosaic/light/trial-list.webp#only-light){ width="85%" height="auto" }
    ![Trial list](../../../assets/user-guides/mosaic/dark/trial-list.webp#only-dark){ width="85%" height="auto" }
    <figcaption>The <b>Mosaic</b> landing page. Trials that failed a requirement or raised an error stand out from the successes.</figcaption>
</figure>

Each section of the page, the tiles included, collapses when you click its heading, and stays as you left it.

### Finding Trials

The controls above the tiles narrow and reorder them, and the tiles stay one grid:

- **Find a trial** keeps the trials whose name holds what you type. Press ++enter++ to open the trial with the number you typed, or the only one left.
- **Success**, **Failed** and **Error** show only the outcomes you pick, or all of them when you pick none.
- **Sort by** orders the tiles by trial number, by a [metric](../requirements/requirements.md) (an optimization's scores are listed with the metrics as `score`) or by what each trial drew of an input, and writes that value on each tile. The inputs are listed under their categories, and hovering a metric or input in any of the page's pickers shows its `comment` when it has one. The arrow beside it reverses the order. A trial with no value goes last.
- Below the grid, a job of more than 100 trials is paged, 100 tiles to a page, and the page starts over when you change the search, outcomes, sort or limits.
- **Between** appears when the tiles are sorted by a number, and keeps the values within the limits you type. Arithmetic works here too, such as `pi/2`. A metric is limited in the unit it is shown in.
- **Failed requirement** keeps the trials that failed the one you pick.

### Optimization

An optimization's Mosaic has an **Optimization** section with every trial's score against its number, a line of the best score found by then (the lowest, when the job minimizes), and a rolling average through the noise. A histogram below shows how the scores are spread. Drag across the history to zoom in on a range of trials, drag up or down for a range of scores, or drag a box for both. The histogram counts only the trials in view, and double-clicking zooms back out. Click a point to open its trial.

<figure markdown="span">
    ![Optimization section](../../../assets/user-guides/mosaic/light/optimization.webp#only-light){ width="85%" height="auto" }
    ![Optimization section](../../../assets/user-guides/mosaic/dark/optimization.webp#only-dark){ width="85%" height="auto" }
    <figcaption><b>Optimization</b> for a short study, with the rate of each third of its trials.</figcaption>
</figure>

The **Show** list swaps the score for any metric of the job, such as the goals a game ended with, in the unit you picked for it. A metric has no best line. **Trials per average** sets how many trials each average takes, and left empty it is a thirtieth of the trials. If the optimizer scores a whole generation on the same serves, a generation's worth of trials is the number to give it.

When the optimizer works in generations (`cmaes`, `nsgaii` and `nsgaiii`), the average defaults to the number of trials in a generation, and a chart under the histogram shows how each generation did: the middle half of its values, its median, and for the score its best. A generation is what the sampler itself recorded for each trial, so the chart is absent for any other sampler.

**Number of rates** splits the trials in view into that many equal stretches, draws a dashed line through each, and lists below the chart how much the value changes for every 100 trials in it, with how far off that could be. A stretch whose change is within the noise is marked no clear change. A line needs at least four averages, so a stretch with fewer says how many it had, and the fix is fewer stretches or a smaller average. The rates come from the averages and not from single trials, since trials that played the same serves are not independent of each other. Zoom in on a range of trials to see how fast the search was learning there.

### Pareto Front

The **Pareto Front** section plots every trial by two metrics, the score counting as one, and marks the trials on the front: those that no other trial matches on both metrics and beats on one. It shows when the job has a metric and one more metric or numeric input to compare it with. An input can be an axis for a design choice that trades against a metric, such as a wall thickness against strength. Pick what each axis shows, and which way is better for it. That starts as the direction a metric declared, or lower when it declared none and for an input, and your choice is kept. Click a point to open its trial.

<figure markdown="span">
    ![Pareto Front section](../../../assets/user-guides/mosaic/light/pareto-front.webp#only-light){ width="85%" height="auto" }
    ![Pareto Front section](../../../assets/user-guides/mosaic/dark/pareto-front.webp#only-dark){ width="85%" height="auto" }
    <figcaption>The <b>Pareto Front</b> of two metrics that pull against each other: less spin and more kinetic energy.</figcaption>
</figure>

### Input Distributions

<figure markdown="span">
    ![Input distributions section](../../../assets/user-guides/mosaic/light/input-distributions.webp#only-light){ width="85%" height="auto" }
    ![Input distributions section](../../../assets/user-guides/mosaic/dark/input-distributions.webp#only-dark){ width="85%" height="auto" }
    <figcaption><b>Input Distributions</b> for the stiffness of one spring, with what the trials drew under its distribution.</figcaption>
</figure>

**Input Distributions** shows what the trials drew of one input, picked from a list under their categories, as a histogram with the input's PDF or PMF and CDF over it as the trial page's [Distributions](trial-details.md#distributions) panel draws them. The nominal trial is left out of the histogram, since its value was chosen rather than drawn at random.

The table under the chart lists the trials with the value each drew and how far out it is, as a z-score or a percentile, 200 to a page. Drag across the histogram to zoom in and the table lists only the trials in view, until you double-click the chart to zoom back out. You can also narrow it by name, outcome and value, or click a bar to list just the trials in it. The tiles don't change until you press **Show in Available Trials**, which sorts them by that input and shows the same trials.

### Requirements

<figure markdown="span">
    ![Requirements section](../../../assets/user-guides/mosaic/light/requirements.webp#only-light){ width="85%" height="auto" }
    ![Requirements section](../../../assets/user-guides/mosaic/dark/requirements.webp#only-dark){ width="85%" height="auto" }
    <figcaption><b>Requirements</b> at 95% probability and confidence. Two requirements are met, and two need more passes.</figcaption>
</figure>

Type the **Probability** a requirement has to pass with and the **Confidence** you need, and each one is met or not met. **At least** is the lowest pass probability the trials support, one-sided, and a requirement is met when it reaches yours. For one that isn't, **To meet it** counts the passes still needed, or says it falls short. With no failures, 99% at 95% confidence takes 299 trials. Choose that number before you run, since adding trials until a requirement is met overstates the confidence.

It also shows the trials counted, and how many have to pass, or may fail, at your probability and confidence. Raise **Allow failures** to see what it takes to tolerate that many. For 99% at 95%, allowing none takes 299 trials, one takes 473 and two take 628. Errored trials have no verdict and are left out unless you count them as failures. The nominal trial is never counted.

If you have your own targets, set them as defaults in the Dojo's settings under **Statistics**, or in a project's `.mujoco-mojo/settings.toml`. The metric bounds, [post-processing](../../workflow/post-processing.md) and SensAI start from them too.

``` toml
[statistics]
pass_probability = 0.9973
confidence = 0.9
allowed_failures = 2
```

### Correlations

Under the tiles, a job with [metrics or requirements](../requirements/requirements.md) gets a matrix of the rank correlation of each numeric input drawn from a distribution with each of them, where a pass counts as 1 and a fail as 0. The inputs with the strongest correlation are at the top, and clicking a column heading sorts by that column. Where the inputs have more than one category, **Input categories** picks which of them the matrix lists, any number at once.

An optimization's design variables are not in the matrix, since the optimizer chooses them rather than drawing them at random. [Morph](morph.md) shows which of them mattered. An optimization that draws nothing from a distribution has no matrix.

Click a cell to plot its trials, with failures marked and a metric's limits drawn. Click a point in the plot that is displayed to open [that trial's detail page](trial-details.md#trial-execution).

**Any effect** switches the matrix to how much each output depends on each input in any way, which also finds what a rank correlation misses, such as a best value in the middle.

The correlations leave out errored trials, the metrics of trials a requirement terminated, and the nominal trial, since it was chosen rather than drawn at random. A cell's plot still shows the nominal trial, as a star. [Post-processing](../../workflow/post-processing.md#plot-what-you-measured) saves the same statistics as images and CSV files.

### Curve Fits

A metric's plot can also have fitted curves drawn over it, with their equations, R², and where they cross the metric's limits. **Through** forces them through a point, such as an intercept physics requires.

<figure markdown="span">
    ![Correlation matrix and a fitted pair](../../../assets/user-guides/mosaic/light/correlations.webp#only-light){ width="85%" height="auto" }
    ![Correlation matrix and a fitted pair](../../../assets/user-guides/mosaic/dark/correlations.webp#only-dark){ width="85%" height="auto" }
    <figcaption>The <b>Correlations</b> matrix with one cell open, its trials plotted against the metric's limit with a line fitted to them.</figcaption>
</figure>

### Rules of Thumb

<figure markdown="span">
    ![Rules of Thumb](../../../assets/user-guides/mosaic/light/rules-of-thumb.webp#only-light){ width="85%" height="auto" }
    ![Rules of Thumb](../../../assets/user-guides/mosaic/dark/rules-of-thumb.webp#only-dark){ width="85%" height="auto" }
    <figcaption>The rule of thumb for how fast a box is left spinning, and when trials pass its limit.</figcaption>
</figure>

For each metric, and each requirement without one, a short formula shows how the inputs work together, as a sum or a scaling law such as `stiffness^0.5 / mass^0.5`. It comes with what each input is worth against the strongest one and, where there are limits, the condition for passing and how many trials that condition gets right.

Terms (each input, its square and the product of each pair, or the factors of a scaling law) are added one at a time while each clearly beats chance. The rule is then tested on trials left out while fitting, so its figures show what to expect on a new trial. **How this was found**, under each rule, lists the steps of that search.

### Input Pairs

<figure markdown="span">
    ![Input Pairs](../../../assets/user-guides/mosaic/light/input-pairs.webp#only-light){ width="85%" height="auto" }
    ![Input Pairs](../../../assets/user-guides/mosaic/dark/input-pairs.webp#only-dark){ width="85%" height="auto" }
    <figcaption>The two spring strokes explain most of the spin together. Their trade-off map shows where trials stay within its limit.</figcaption>
</figure>

For each metric, the pairs of inputs that explain most of it together are ranked. **Inputs together** ranks groups of up to six instead. A bigger search takes longer, so the table shows its progress and fills in when it's done. Where there are too many groups to try them all, they're grown from the best smaller ones, and a last input that adds no more than chance would is marked. Click a row to map how its first two trade off, with lines at the metric's limits and at a value you type.

### Metric Bounds

<figure markdown="span">
    ![Metric Bounds](../../../assets/user-guides/mosaic/light/metric-bounds.webp#only-light){ width="85%" height="auto" }
    ![Metric Bounds](../../../assets/user-guides/mosaic/dark/metric-bounds.webp#only-dark){ width="85%" height="auto" }
    <figcaption><b>Metric Bounds</b> with one metric's histogram open, showing its limit and the values nearly all trials stay under and over.</figcaption>
</figure>

Every metric gets the values a share of all possible trials should stay under and over, at the same **Probability** and **Confidence** as the requirements. Open a metric and type a value to get the probability of landing under it, with its range. Higher shares take more trials, such as 299 for 99% at 95% confidence.

---

## The Trial Page

<figure markdown="span">
    ![Mosaic dashboard view](../../../assets/user-guides/mosaic/light/view.webp#only-light){ width="85%" height="auto" }
    ![Mosaic dashboard view](../../../assets/user-guides/mosaic/dark/view.webp#only-dark){ width="85%" height="auto" }
    <figcaption>A preview of the <b>Mosaic</b> page showing run results for <code>trial_00</code>. The header holds the trial navigation and the versus control, the selectors choose the signals, and the plot has its editing sidebar beside it.</figcaption>
</figure>

A trial page is built from, top to bottom:

1. The **header**: where you are, how to move to another trial, and versus mode.
2. The **plot tabs**: one tab for each plot you have open.
3. The **selectors**: which signals to plot, and how to transform them.
4. The **plot** and its sidebar.
5. The **trial details**: animation, distributions, status and logs (see [Trial Details](trial-details.md)).
6. The **JSON configuration** of the plot.

---

## Selection Ribbon

The top of the page is dedicated to Data Navigation and Signal Selection.

### Trial Navigation

- **Sequential Access:** Use the PREV and NEXT buttons (or ++ctrl+left++ and ++ctrl+right++, ++cmd+left++ and ++cmd+right++ on a Mac) to flip through trials like a slide deck.
- **The Warp Box:** Want to jump to a specific trial? Press ++slash++ to focus the box, type the number (or use ++up++ and ++down++), and hit ++enter++ (or click Warp). A small dot beside the number shows how that trial ended, so you know before you jump.
- **Back to All:** The link at the left returns to the list of trials. Beside the trial's name, the **Lab** button opens the [Signal Lab](signal-lab.md).
- **Shortcuts:** Hover the question mark for the list of keyboard shortcuts.

### Versus Mode

Toggle the **VS.** switch to overlay the current trial against other trials. This is essential for identifying outliers in a Monte Carlo run, and for comparing a failed trial with a good one. Click the pill to open its panel:

<figure markdown="span">
    ![Versus panel](../../../assets/user-guides/mosaic/light/versus.webp#only-light){ width="85%" height="auto" }
    ![Versus panel](../../../assets/user-guides/mosaic/dark/versus.webp#only-dark){ width="85%" height="auto" }
    <figcaption>The <b>versus</b> panel: a range of trials chosen with the slider, and a few more pinned by hand.</figcaption>
</figure>

- **Range:** drag either end of the slider, drag the filled bar to move the whole range without changing its width, or type the **START** and **END** trial numbers. **±10**, **±25** and **All** are presets around the current trial.
- **Pinned trials:** below the slider, every trial is a chip you can pin. A pinned trial is compared whether or not it is inside the range, which is how you compare against, say, the three trials that failed. A chip's color tells how that trial ended (hover it to read _Trial failed requirements_ or _Trial errored_). **Deselect All** clears the pins.
- **Apply:** the trials are loaded when you press **Apply**, since each one's data has to be fetched.

### Plot Tabs

A page can hold several plots at once, each with its own signals, filters, annotations and settings. Use the tab strip above the selectors:

<figure markdown="span">
    ![Plot tabs](../../../assets/user-guides/mosaic/light/plot-tabs.webp#only-light){ width="85%" height="auto" }
    ![Plot tabs](../../../assets/user-guides/mosaic/dark/plot-tabs.webp#only-dark){ width="85%" height="auto" }
    <figcaption>Three plots open, with <b>Reopen</b> to bring back a closed one.</figcaption>
</figure>

- **New** adds a tab, and **Duplicate** copies the tab you are on.
- **Double-click** a tab to rename it. A tab's name is the plot's title.
- **Drag** a tab to reorder them. Click while holding ++shift++ or ++ctrl++ to select several, and closing one of a selection closes them all.
- **Close** a tab with its **x** or a middle-click. **Reopen** brings back the one you closed last, in case it was an accident.

Your tabs are remembered by your browser, so a reload brings them back. [Profiles](#saved-profiles) and the [Share](#share-button) link carry them to somewhere else.

### Signal Selection (X and Y Axes)

-   **X-Axis:** Usually set to time, but you can map any telemetry signal to the X-axis to create phase-space plots (e.g., `velocity` vs. `position`). **X-Axis Filters** transform the x signal as well (one filter per stack here; use the Lab to chain more).
-   **Reference Frame:** Re-expresses vector signals (those ending in `:(x|y|z)`) relative to a frame instead of `world`. A frame is an orientation (a signal ending in `quat:(w|x|y|z)`), an origin (a position signal ending in `:(x|y|z)`), or both. An orientation alone only rotates, and an origin alone only translates.
    - Positions are translated and rotated. Other vectors, such as velocities and forces, are only rotated, and so is any signal not tagged as a position, such as custom signals and Signal Lab outputs.
    - Saved profiles and shared links that use the older single-signal frame reset to `world`.
-   **Y-Axes (Multi-Select):** You can overlay as many signals as you want. The button shows how many are selected, and opens a folder-style tree of the signals with a search box. Opening a folder that holds only one folder or signal opens straight down to it. With a reference frame other than `world` selected this list is automatically filtered to available vectors.
-   **Labeled Signals (Enums):** A signal that carries labels for its integer codes (an `enumeration_map`) is drawn as a step line on its own axis on the right, with the labels as the tick marks. Signals that share the same labels share one axis, and hovering shows the label next to the code. Filters and reference frames do not apply to these signals.
-   **Descriptions:** Hover a signal in the X-Axis, Y-Axes or Reference Frame list to see its full name and, if it has one, its description. The built-in signals describe themselves, and you can [describe your own](../mojo-dataframe/mojo-dataframe.md#metadata-units-tags-and-labels) to tell apart signals with similar names. A signal list's search box searches descriptions too, unless you turn off its tag button.
-   **Metadata:** The info button on a signal shows what Mojo recorded about it (its unit, dimension and tags). Where a unit is known, the Dojo offers the matching unit conversion as a quick filter.
-   **The Ribbon:** Selected signals appear as color-coded chips. Use the arrows on the chips to reorder them (hold ++shift++ to send one straight to the start or the end). The order in the ribbon determines the color mapping on the plot. You can also remove signals with the "x" button, or clear them all with **Deselect All**.

!!! tip "Pro Tip: Regex Filtering"

    The dropdowns aren't just lists; they are Regex-aware. You can use the segment buttons (like quat, ctrl, or sens) to quickly filter down hundreds of signals to just the ones you need. If you would rather not see the buttons, turn off `dojo.show_quick_filters`.

???+ info "The search box has two buttons"

    Every signal list's search box has two buttons at its right:

    - **`.*`** switches between a regular expression (the default, and what the segment buttons write) and plain text. In plain text no character is special, and each space-separated word only has to be part of the signal's name, so `box1 vel` finds `Bodies/box1/xvelp:x`. The segment buttons are hidden while it is on, since they write regular expressions.
    - **The tag** (on by default) also searches the signals' [descriptions](../mojo-dataframe/mojo-dataframe.md#metadata-units-tags-and-labels), along with their quantity and unit. In plain text each word of your search has to be in the name, or be the start of a word of the description, so `box1 angular` finds the angular velocity of `box1` even though its name never says so. In a regular expression the description is searched with the same expression as the name.

    Both are remembered by your browser and are the same in every signal list.

<figure markdown="span">
    ![Selector bar](../../../assets/user-guides/mosaic/light/selector-bar.webp#only-light){ width="85%" height="auto" }
    ![Selector bar](../../../assets/user-guides/mosaic/dark/selector-bar.webp#only-dark){ width="85%" height="auto" }
    <figcaption>The dropdown for <b>Y-Axes</b> is active. Two telemetry signals are selected, showing the translational and rotational kinetic energy.</figcaption>
</figure>

### Per-Signal Settings and Filters

Click a signal's name in the ribbon to open its settings. They apply to that one line, once you press **Apply Changes**:

- **Legend Label, Width, Opacity, Style and Marker** change how the line is drawn and named in the legend.
- **Filters** are a stack that runs in order on the signal before it is plotted: low pass, derivative, rolling mean, unit conversion, rotation and more. Add one from the menu, then set its parameters (a number box accepts arithmetic such as `180/pi` or `sqrt(2)`). You can reorder filters, switch one off without deleting it, duplicate it, or delete it. A **Trim** filter keeps the line only over a time range, or while another signal has a given value, such as while a requirement is failing.

<figure markdown="span">
    ![Signal settings](../../../assets/user-guides/mosaic/light/signal-config.webp#only-light){ width="40%" height="auto" }
    ![Signal settings](../../../assets/user-guides/mosaic/dark/signal-config.webp#only-dark){ width="40%" height="auto" }
    <figcaption>The settings of one signal, opened from its chip: how its line is drawn, and its filter stack.</figcaption>
</figure>

The filters are the same ones you can use in code with [`MojoDataFrame`](../mojo-dataframe/mojo-dataframe.md#filters), and the ones the [Signal Lab](signal-lab.md) offers as nodes.

---

## The Plot

The plot is Plotly: scroll to zoom, drag to pan, double-click to reset the view, and hover for the values. Drag the handle in the corner of the plot to resize it (hold ++shift++ to lock its aspect ratio). When a trial has an animation, a miniplayer can float over the plot (see [Trial Details](trial-details.md#animation)).

With **Plot Type** set to _polar_, the plot is drawn as a polar chart with the x signal as the angle, which suits headings and other angles. Notes and shapes are not available in polar mode.

<figure markdown="span">
    ![Polar plot](../../../assets/user-guides/mosaic/light/polar.webp#only-light){ width="60%" height="auto" }
    ![Polar plot](../../../assets/user-guides/mosaic/dark/polar.webp#only-dark){ width="60%" height="auto" }
    <figcaption>A polar plot of two spring tip speeds. A Scale filter of 180 on the X-axis turns the two second run into one full turn.</figcaption>
</figure>

---

## Sidebar

The sidebar provides many plot appearance configuration options.

### Share Button

This button opens a panel to share your plot. **Copy link to this tab** compacts the current plot (trial, selected data, plot appearance, etc.) into a link that you can send to others. Great for getting a second opinion, or sharing an interesting result! To bring someone else's link into your own session, paste it under **Add tab from link**, which adds it as a new tab beside what you already have open.

<figure markdown="span">
    ![Share panel](../../../assets/user-guides/mosaic/light/share.webp#only-light){ width="40%" height="auto" }
    ![Share panel](../../../assets/user-guides/mosaic/dark/share.webp#only-dark){ width="40%" height="auto" }
    <figcaption>The <b>share</b> panel, opened with the Share button at the top of the sidebar.</figcaption>
</figure>

### Plot Editor

Adjust the visual style of the plot. Hover the question mark beside any field for what it does, and use the small reset button that appears when a field differs from its default.

| Field                 | Options                                                                                                            |
| :-------------------- | :----------------------------------------------------------------------------------------------------------------- |
| **Gridlines**         | None, major or all.                                                                                                |
| **Mode**              | Lines, markers, or both.                                                                                           |
| **Interpolation**     | Linear, spline, or one of the step shapes (`hv`, `vh`, `hvh`, `vhv`).                                              |
| **Hover**             | How the tooltip groups values: unified on x or y, the closest point, the x or y value, or off.                     |
| **Legend**            | Below the plot, to its right, or hidden.                                                                           |
| **Show Spikes**       | Draws guide lines from the pointer to the axes.                                                                    |
| **Plot Type**         | Cartesian or polar.                                                                                                |
| **Max Points**        | Downsamples a long signal to at most this many points, so a plot of millions of samples stays smooth.              |
| **Display Units**     | Converts every signal with a known unit to a system: as logged, SI, CGS, FPS or IPS.                               |
| **X-Scale / Y-Scale** | Linear or logarithmic, with the base of the logarithm.                                                             |
| **X-Range / Y-Range** | The limits of each axis. Leave a limit empty for automatic. Arithmetic works here too, such as `-pi` or `sqrt(2)`. |
| **Equal Axes**        | Draws one unit the same length on both axes, so a path looks the shape it is. Both axes need the same scale.       |
| **Titles**            | The plot's title and the label of each axis.                                                                       |

**Reset to Defaults** at the bottom returns the plot to its starting appearance.

<figure markdown="span">
    ![Plot editor menu](../../../assets/user-guides/mosaic/light/plot-editor.webp#only-light){ width="40%" height="auto" }
    ![Plot editor menu](../../../assets/user-guides/mosaic/dark/plot-editor.webp#only-dark){ width="40%" height="auto" }
    <figcaption>The menu for <b>plot editor</b>, opened with the Plot button, is active. It shows the many dropdown options available to configure the layout of the plot area as well as the interaction behavior when hover over data.</figcaption>
</figure>

### Notes Editor

**Middle-click** anywhere on the plot to drop a persistent note at the exact data coordinates of your cursor. Notes are saved into the JSON config and help you flag specific events (like "Impact Start" or "Sensor Saturation"). The editor allows you to go back and edit the note's label. Press ++esc++ to cancel an in-progress note or close the panel.

???+ tip "Tip: Clickable Buttons"

    You can click on a note in the editor to "focus" on the note!

<figure markdown="span">
    ![Notes editor menu](../../../assets/user-guides/mosaic/light/notes-editor.webp#only-light){ width="85%" height="auto" }
    ![Notes editor menu](../../../assets/user-guides/mosaic/dark/notes-editor.webp#only-dark){ width="85%" height="auto" }
    <figcaption>The menu for <b>notes editor</b>, opened with the Notes button, lists two notes. Each is drawn on the plot at its coordinates.</figcaption>
</figure>

### Shapes Editor

To mark a time or a value with a vertical or horizontal line of your own, or to box a region of the plot, open **Shapes** in the plot's sidebar and pick a shape. Your mouse then becomes a placement tool. Clicking on the plot configures the placement of the shape. Press ++esc++ at any time to cancel placement.

- **V-Line:** Draws a vertical line on the plot. The abscissa of the mouse determines the abscissa of the line.
- **H-Line:** Draws a horizontal line on the plot. The ordinate of the mouse determines the ordinate of the line.
- **Rect:** Draws a rectangle on the plot. The abscissa and ordinate of the mouse determines one of the corners of the rectangle. Likewise, the second click determines the other corner.

Each new shape is automatically assigned the next color in the preset palette so overlapping shapes remain visually distinct. The shape editor includes a full color picker (identical to the signal color picker) for precise color control, a line style, and a label that is drawn beside the shape.

<figure markdown="span">
    ![Shapes editor menu](../../../assets/user-guides/mosaic/light/shapes-editor.webp#only-light){ width="85%" height="auto" }
    ![Shapes editor menu](../../../assets/user-guides/mosaic/dark/shapes-editor.webp#only-dark){ width="85%" height="auto" }
    <figcaption>The menu for <b>shapes editor</b>, opened with the Shapes button, holds a vertical line, a horizontal line and a rectangle, each with its label. The plot draws them.</figcaption>
</figure>

### Saved Profiles

Profiles save your complete workspace under a named key so you can restore a view instantly. A profile holds **every open plot tab**: each one's selected signals, axes, display settings, zoom, annotations and shapes.

Profiles are stored globally in your user data folder (`~/.local/share/mujoco-mojo/profiles/` on Linux) and are available across all workdirs, making it easy to share a standard analysis setup between projects.

<figure markdown="span">
    ![Saved profiles menu](../../../assets/user-guides/mosaic/light/profiles.webp#only-light){ width="40%" height="auto" }
    ![Saved profiles menu](../../../assets/user-guides/mosaic/dark/profiles.webp#only-dark){ width="40%" height="auto" }
    <figcaption>The <b>saved profiles</b> menu, opened with the Profiles button, with one profile saved in a folder.</figcaption>
</figure>

**Creating a profile**

Type a name in the save box and press **Save** or ++enter++ (++ctrl+s++ is the shortcut). To organize profiles into folders use a `folder/name` path, for example `arm-reach/baseline`. Folders are created automatically and the input field completes existing folder names with ++tab++.

**Loading a profile**

Click **Load** next to any profile in the list. Its plot tabs replace the open ones, and ++ctrl+z++ or ++cmd+z++ brings back what a tab held before. If there were more tabs than the profile has, **Reopen** brings back the others. If the profile references signals, axes, or reference frames that do not exist in the current trial, it still loads and a notice says which of them won't plot. Those profiles are marked with a warning icon in the list, and **Hide invalid** hides them.

**Searching and sorting profiles**

A search box filters the profile list by name (including folder path) as you type. **A-Z** and **Recent** sort it by name or by when it was changed, and clicking the active one again reverses the order.

### Undo/Redo

Every change to the plot configuration is tracked. Use the standard shortcuts (++ctrl+z++ / ++ctrl+y++ or ++cmd+z++ / ++cmd+shift+z++) to step through your edits.

### Export Options

Dojo provides a few basic export options to capture an image of the plot or save data from the configuration.

- **Capture Plot:** Image options for saving the plot appearance: SVG (a vector image that stays sharp at any size), a 1080p PNG, a high-DPI PNG, or a compressed 1080p JPG.
- **Filtered CSV:** A CSV file containing the data currently being plotted can be downloaded for a look at the raw data.
- **Config JSON:** Every plot tab is downloaded as one JSON file, in the same shape as a saved profile, so it can be reloaded at a later time.
- **Trendify Script:** A Python function that recreates the plot as [Trendify](https://github.com/Hydrowelder/trendify) records, copied to the clipboard to paste into a `post_process.py`. See [Post-Processing](../../workflow/post-processing.md#configuring-a-plot-in-dojo).
- **Column Manifest:** The list of the trial's signals, with which can be rotated and each one's metadata, as JSON, for a script or any other tool that needs to know what the trial recorded.
- **Chat History:** The conversation with [SensAI](sensai.md), when you have one.

<figure markdown="span">
    ![Export options menu](../../../assets/user-guides/mosaic/light/export-options.webp#only-light){ width="40%" height="auto" }
    ![Export options menu](../../../assets/user-guides/mosaic/dark/export-options.webp#only-dark){ width="40%" height="auto" }
    <figcaption>The menu for <b>export options</b>, opened with the Export button at the bottom of the sidebar.</figcaption>
</figure>

## The Configuration Editor

At the bottom of the page sits the **Configuration**, with two tabs: **JSON**, which you can edit, and **Trendify (Python)**, which is read only.

<figure markdown="span">
    ![Configuration on its Trendify tab](../../../assets/user-guides/mosaic/light/trendify-script.webp#only-light){ width="85%" height="auto" }
    ![Configuration on its Trendify tab](../../../assets/user-guides/mosaic/dark/trendify-script.webp#only-dark){ width="85%" height="auto" }
    <figcaption>The <b>Configuration</b> on its <b>Trendify (Python)</b> tab, which writes the plot as a function to paste into a <code>post_process.py</code>.</figcaption>
</figure>

Everything you do in the UI is mirrored in the JSON in real-time, from selecting axes, adding notes, changing colors.

- **Live Editing:** You can type directly into the JSON editor. If you have a specific list of 20 Y-axes you want to add, pasting them into the JSON is often faster than clicking 20 boxes.
- **Validation:** The editor features a Syntax Health indicator and description of any issues. A config that is valid JSON but does not fit the plot's schema is reported too, with where it goes wrong.

???+ tip "Tip: Drag and Drop"

    If you downloaded a Config JSON in the [export options menu](#export-options), you can drag and drop that file back on this page to reopen its plot tabs! It asks first if an open tab has unsaved changes.

---

!!! success

    You are now an expert with the Mosaic! Below the plot, the [Trial Details](trial-details.md) show how the trial ran. To build signals the run did not record, open the [Signal Lab](signal-lab.md), and to ask for any of this in plain language, try [SensAI](sensai.md).
