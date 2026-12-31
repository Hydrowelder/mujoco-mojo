<!--
SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>

SPDX-License-Identifier: Apache-2.0
-->

# Signal Lab

!!! abstract

    The **Signal Lab** builds new signals **after** a run has finished. You wire the signals you recorded through filters, arithmetic and frame changes on a canvas, and the result is a new signal you can plot, compare across trials and share, without touching your runtime script or running the job again.

---

## Opening the Lab

Press **Lab** beside the trial's name in the header of a [Mosaic](mosaic.md) trial page. The Lab covers the page as an overlay, with a toolbar across the top, a tab for each lab you have open, and a canvas. The **?** at the right of the toolbar lists the shortcuts. ++esc++ closes it, keeping your tabs as they are, unsaved changes included.

<figure markdown="span">
    ![Signal Lab](../../../assets/user-guides/signal-lab/light/overview.webp#only-light){ width="85%" height="auto" }
    ![Signal Lab](../../../assets/user-guides/signal-lab/dark/overview.webp#only-dark){ width="85%" height="auto" }
    <figcaption>The <b>Signal Lab</b> overlay with the <code>box1-speed</code> lab from the example below open: Signal In, Scale and Signal Out, an Inspector drawing the result and a Note, with the toolbar and the tabs above, and the list of saved labs on the left.</figcaption>
</figure>

---

## Building a graph

A lab is a graph. Signals flow from left to right through **nodes**, joined by wires. **Double-click** an empty spot of the canvas to add a node there, **scroll** to zoom and **drag** the background to pan. Drag from one node's output dot to another's input dot to wire them, or click one and then the other, and select a node and press ++delete++ to remove it.

The list that opens shows the nodes by group, with the groups down its left side to jump between, and for the one you point at, what it does, what inputs it takes and what its settings mean. Type to search by name or by what a node does. A choice such as `median` or `arcsin` finds the node already set to it, so does a word from what the choice does (`greater` finds **Compare** set to `gt`), and a node answers to other names too, so `if` finds **Select**. Where [a search model is chosen](../sensai/sensai.md#searching-your-signals), nodes close in meaning to what you typed are listed after those, under **RAG search**. Move with ++arrow-up++ and ++arrow-down++, and press ++enter++ to add. The canvas's right-click menu and the add button at its bottom left open the same list. Dropping a wire on empty canvas lets go of it, which is how you disconnect one. Hold ++shift++ as you drop it to open the list instead, and the new node is wired to it.

<figure markdown="span">
    ![Adding a node](../../../assets/user-guides/signal-lab/light/add-node.webp#only-light){ width="85%" height="auto" }
    ![Adding a node](../../../assets/user-guides/signal-lab/dark/add-node.webp#only-dark){ width="85%" height="auto" }
    <figcaption>The list of nodes searched for <code>greater</code>, which finds <b>Compare</b> set to <code>gt</code>, with what the node does and what each of its choices means on the right.</figcaption>
</figure>

Rest the pointer on the small **?** in a node's title bar and a note shows what the node does, what it takes, and each of its settings with its current value and, for a setting with choices, what the chosen one does. The note opens on the other side of the pointer when it would pass the edge of the window or a docked sidebar.

Every graph has the same two ends:

- **Signal In** picks one of the trial's signals as the start of a wire. Click its dropdown to search the signals the same way the Mosaic selectors do.
- **Signal Out** ends a wire and **names the new signal**. Give it a label (it becomes the signal's name and the y-axis label), and set the metadata of the result: its unit, dimension, quantity, transform type and description, so that the Dojo can convert units and change reference frames for it like any recorded signal.

Between them, the nodes are grouped like this:

| Group            | Nodes                                                                                                                                                                                           |
| :--------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Signal**       | Signal In, Signal Out, **Constant** (a number as a signal) and **Variable** (see [Variables](#variables)).                                                                                      |
| **Smoothing**    | Low Pass, High Pass, Rolling Mean, Median, Savitzky-Golay, **Gaussian**, **Hampel** and **Detrend**, with their parameters as widgets on the node.                                              |
| **Calculus**     | **Derivative** and **Integral**. Each has an optional second input, `wrt`, to differentiate or integrate with respect to another signal instead of time.                                        |
| **Arithmetic**   | **Expression** (see [Expressions](#expressions)), **Add**, **Subtract**, **Multiply** and **Divide** of two signals, and Scale, Absolute Value, Log, Exp and Power of one.                     |
| **Trigonometry** | **Trig**: sine, cosine, tangent, their inverses and hyperbolic forms, or a conversion between degrees and radians, as its function says.                                                        |
| **Comparison**   | **Compare**, which gives 1 where its operator holds between two signals and 0 elsewhere, and Sign.                                                                                              |
| **Bounding**     | Clip, Deadband, Wrap, Taring, Normalize, Round and **Trim** (see [Trimming](#trimming)).                                                                                                        |
| **Logic**        | **Select**, **Match**, **Logic**, **Not** and **Timing** (see [Conditions](#conditions)).                                                                                                       |
| **Statistics**   | **Over Time** reduces a signal to one value, such as its mean. **Across Signals** combines several at each step, or takes their norm. **Rolling Statistic** is a windowed RMS or deviation.     |
| **Ordering**     | Sort and Reverse.                                                                                                                                                                               |
| **Vector**       | **Rotation** (into the frame of an orientation, and optionally an origin) and **Translation** (add or subtract a position).                                                                     |
| **Frequency**    | **Frequency Filter** (low, high, band pass and band stop, set in Hz) and **FFT**, the amplitude and frequency of a signal's waves (see [Frequencies](#frequencies)).                            |
| **Display**      | **Inspector**, which plots what is wired to it on the canvas, and **Note**, which holds words for whoever reads the lab.                                                                        |
| **Template**     | Template In and Template Out, and each saved template as one node (see [Templates](#templates)).                                                                                                |

The single-signal nodes are the same filters that work in code on a [`MojoDataFrame`](../mojo-dataframe/mojo-dataframe.md#filters), so a graph you prove out here can be written down as a short script. A lab saved with the earlier one-per-function nodes still opens and runs.

### Inserting, pulling out and bypassing nodes

To put a node into a wire, drag it over the wire and let go once the wire lights up. This works for a node with nothing wired to its first input or from its first output. An Inspector or Signal Out dropped there takes a copy of the signal and leaves the wire as it was. To take a node out, hold ++shift++ as you start to drag it, and what fed it is joined to everything it fed. Removing a node that changes a signal joins the wires the same way.

To try a lab without one of its nodes, select it and press ++ctrl+slash++ (++cmd+slash++ on a Mac), or choose **Bypass** from its menu. A bypassed node is drawn faded and hands its first input straight on, with its wires and settings left as they are. Press the keys again to bring it back. Nodes that make something new, such as Compare, Select, FFT and templates, cannot be bypassed.

### Arranging the canvas

Right-click a node, a wire's middle dot, a frame's title or the empty canvas for what you can do there. A node can be renamed, colored, given another shape, collapsed to its title bar, or pinned so it cannot be moved by accident. A pinned frame keeps its place and size, and **Format** leaves it and the nodes inside it alone. Drag a node's bottom right corner to resize it, and double-click the corner to fit it to what it holds. ++alt++ and drag (++option++ on a Mac) drags out a copy. Several selected nodes can be lined up with **Align**.

A frame is a titled box for marking out part of a lab, added with **Add Frame** from the empty canvas's menu. Moving a frame takes the nodes inside it along, and holding ++ctrl++ (++cmd++ on a Mac) as you drag moves the frame alone. **Select nodes inside**, in a frame's title menu, selects what it holds, notes included. The same menu turns off **Snap to grid**, which is on to begin with. While on, things move and resize in steps of the grid, and saving puts every node and frame on it. The menu also shows or hides the minimap. The minimap draws the whole lab with the part on screen marked: click or drag on it to go there, and scroll over it to zoom about that spot.

### Expressions

An **Expression** node works out one line of math, such as `sqrt(a^2 + b^2) / c`, in place of several arithmetic nodes. Its inputs are named `a`, `b`, `c` and so on, a new one appearing as you wire the last (`e` is skipped, since it is the constant), and `t` is the trial's time, so `sin(2*pi*5*t)` needs nothing wired. To use a clearer name, double-click an input's dot, or right-click it and choose **Rename slot**: an input renamed `speed` can be written `speed` or still by its letter. A new name has no spaces and is not `t`, `pi`, `e`, another input's letter or the name of another input. It takes `+ - * / %`, powers with `^`, parentheses, `pi`, `e`, comparisons that give 1 or 0, and the functions the number boxes take, such as `abs`, `sqrt`, `atan2`, `min` and `max`. It is math only and cannot run code. A sample is missing where an input it reads is missing or the result is not a number, such as after dividing by zero.

### Variables

A **Variable** gives a value the trial has only one of, as a signal that holds it at every sample: the trial number, a named value such as a drawn input, or a metric. Press **Browse...** on the node to pick one, and the node shows its value for the trial in front of you. So a lab can take each trial's own drawn mass or release time into account. A value with a unit carries it into the result, and one a trial does not have is left missing rather than read as zero.

### Derivatives and integrals

A **Derivative** takes the rate from the samples on both sides of each one, and an **Integral** uses the trapezoidal rule. Both go by the trial's time unless a signal is wired to `wrt`. Against another signal, the derivative is missing wherever that signal is standing still, since there is no rate to give there. An integral adds nothing across a gap in its signal, so it holds its total until the signal comes back.

### Trimming

A **Trim** node keeps a signal only where you care about it: from `start` to `end` seconds, while whatever is wired to `condition` equals `equals`, or both. A box left empty is not applied, and with `equals` empty any value but zero counts. When the condition is a signal with named values, such as the result of a requirement checked during the run, you pick `equals` by name, so you can keep a signal only while the requirement is failing.

The samples outside become gaps and are not removed, so the result still lines up with time and every other signal, and the nodes after a Trim work on what is left. A plotted signal can be trimmed the same way with the **Trim** [filter](mosaic.md#per-signal-settings-and-filters), where `where_col` names the condition.

### Conditions

In these nodes a value is true when it is not zero, and a missing input gives a missing result. **Select** is an if/else for each sample: it gives `then` where `condition` is true and `else` where it is not. **Match** is a match/case: its first input is the selector, and the signals wired after it are `a`, `b`, `c` and so on. Its `cases` setting lists the values to look for, such as `0, 1, 2`, and it gives `a` where the selector equals the first, `b` where it equals the second, and so on. Where none matches it gives `otherwise`, or a missing sample if that is not set. A case needs a signal, so having more signals than cases is an error, while spare cases are ignored. **Logic** joins two or more signals with `and`, `or` or `xor`, the last true when an odd number of them are, and **Not** turns true into false and back.

**Timing** looks at a condition over time. `latch` stays true from the first time the condition is, `held` is true once the condition has been true for `seconds` without a break, and `edge` is true only on the sample where it turns true. A `latch` wired into a Trim's `condition` keeps everything after first contact.

### Looking at signals

Wire a signal into an **Inspector** to see it on the canvas without saving the lab or plotting it. It takes as many signals as you like, one line each, and redraws as you change the nodes ahead of it, so you can tune a filter while watching what it does. Drag a corner of the node to make it larger. The signals are drawn against time, or against whatever you wire into `x`.

<figure markdown="span">
    ![An Inspector](../../../assets/user-guides/signal-lab/light/inspector.webp#only-light){ width="85%" height="auto" }
    ![An Inspector](../../../assets/user-guides/signal-lab/dark/inspector.webp#only-dark){ width="85%" height="auto" }
    <figcaption>An <b>Inspector</b> drawing the acceleration of <code>box1</code> and the same signal after a <b>Gaussian</b>, with a <b>Note</b> beside it.</figcaption>
</figure>

**Expand** on an Inspector opens a large plot you can zoom and hover, beside its title, legend, line or point style, axis ranges and log scales. A range left empty fits the data. These are saved with the lab.

An Inspector only runs while its lab is open. When the lab's outputs are plotted or read by another lab, the Inspectors and whatever feeds only them are left out, so a signal that is only inspected is not needed there.

For a quick look without adding a node, rest the pointer on the dot in the middle of a wire. A small plot of the signal on it appears with its smallest and largest values and its unit. Pressing the dot still opens the wire's menu.

### Frequencies

An **FFT** node shows which frequencies a signal holds, which is a quick way to choose a filter's cutoff. It has two outputs, `amplitude` and `frequency`, where each amplitude is that of a sine at the frequency beside it, in the signal's own unit. Its `window` reduces the leakage of a peak into its neighbors, and `remove_mean` drops the offset that would otherwise dominate the first frequencies. Wiring `amplitude` into an Inspector draws it against frequency.

<figure markdown="span">
    ![An FFT](../../../assets/user-guides/signal-lab/light/spectrum.webp#only-light){ width="85%" height="auto" }
    ![An FFT](../../../assets/user-guides/signal-lab/dark/spectrum.webp#only-dark){ width="85%" height="auto" }
    <figcaption>An <b>FFT</b> of the rotational kinetic energy of <code>box1</code>, with its <code>amplitude</code> wired to an Inspector.</figcaption>
</figure>

To put a spectrum on the main plot, wire each output into its own **Signal Out**, such as `amp` and `freq`, and save the lab. Then pick `Lab/<lab name>/freq` for the X axis and `Lab/<lab name>/amp` for the Y axis. A spectrum has about half as many rows as the trial, and the rest are left empty, so its rows do not line up with time.

A **Frequency Filter** acts on what the FFT shows. Its `mode` is low pass, high pass, band pass or band stop, and its `cutoff` is in hertz (the lower edge of a band, with `upper` as the top). It is a Butterworth filter of the chosen `order`, and the sample rate comes from the trial's time. With `zero_phase` on, the signal is filtered forward and backward, so a peak stays where it was; turn it off to get the lag a filter running on a robot would have. A cutoff at or above half the sample rate is refused, with the rate in the message, and a gap in the signal is left as it is.

The other smoothing nodes need no cutoff. **Gaussian** blurs over a `width` in seconds, with no lag or ringing. **Hampel** replaces a sample that is several scaled median deviations from its neighbors, which removes single spikes. **Detrend** subtracts a polynomial fitted to the signal, to remove a drift.

---

## Building a graph with SensAI

With [SensAI](../sensai/sensai.md) set up, you can describe the signal you want in the [chat](sensai.md) instead of wiring it yourself, such as _low-pass the x velocity of box1, integrate it and call it smoothed position_. SensAI builds the lab in a new tab. It can also change the lab in the tab you have open (_add a low-pass before the integral_), leaving the other nodes as they are. SensAI sees where each node sits on the canvas, so you can say _remove the filter above the subtraction_, and it sees the signals and filters of your open plots, so you can build from one (_subtract the filtered curve I plotted from box speed_). If a signal you name is in neither the trial nor a plot, it says which one it could not find and builds nothing in its place.

The lab changes in front of you as SensAI works, one step for each edit it makes, and ++ctrl+z++ takes the whole message back at once. If you press Stop, or the message runs into `sensai.max_requests`, the nodes it had already added stay. The plot edits of SensAI appear the same way.

The reply has an **Open in Signal Lab** button, which opens the Lab if it is closed and switches to that tab. Nothing is saved until you press **Save**, and ++ctrl+z++ in the Lab takes a change back. Asking SensAI to undo only takes back plot changes. If you edit the tab while SensAI is working, its result goes to a new tab so your edit is kept.

After each change SensAI runs the lab on the open trial and reads what came out, so it can fix a result that is all zeros or flat, or tell you about it. It also fills in the unit of each Signal Out from the signals the lab reads, so the derivative of a position in `m` comes out in `m/s`. No value is converted: if you add a signal in `m` to one in `mm`, the numbers are added as they are and the output gets no unit.

You can also ask what is wrong with a lab, such as _why is this output flat?_ or _are any of my saved labs broken?_ SensAI checks the open lab, or saved ones, for the same [problems](#problems) the Lab marks, and changes nothing unless you ask. It can only change the lab you have open, so to fix a saved one it copies it first.

SensAI can copy a lab, the open one or a saved one, into a new tab exactly as it is, with its nodes in the same places. Ask for _a version of arm/speed with a low-pass_ and it makes the copy and then changes that, leaving the original alone. A copy is a lab of its own, so its outputs are named after the copy. Press **Save** on the new tab to keep it.

SensAI can make [templates](#templates) too. Ask it to _turn this lab into a template_ and it copies the open lab into a new tab, with its signals as **Template In** nodes and its outputs as **Template Out** nodes. Time is still read from the trial, and a lab that feeds a signal straight into a Rotation or Translation cannot be made into a template. Press **Save** on the new tab, and from then on you can ask for it by name, such as _run my smoothed-speed template on box2_.

SensAI names each new lab and template, following the [folders](#saving-and-using-a-lab) and names you already use, or you can say what you want, such as _call it tip_speed in the arm folder_. It never takes the name of a saved lab, so it adds a number if the one you asked for is in use. The tab shows the last part of the name, and the folder is made when you save. A lab that is already saved keeps its name, which only you can change in the **Saved labs** list.

SensAI can move saved labs and folders too. Ask it to _move box_accelerations into a boxes_model folder_ and press **Move** under its reply, on a trial's page. Nothing moves until you do, and it then moves as if you had [dragged it](#saving-and-using-a-lab) there yourself.

SensAI can build with the open trial's [variables](#variables) too, such as _multiply box1's velocity by its drawn mass_. It finds them by name or description, and by meaning where your [signals are searched that way](../sensai/sensai.md#searching-your-signals).

SensAI does not save labs or plot their outputs. It can add an FFT, or an Inspector to look at a signal, but it cannot read a spectrum. To turn this off, set `sensai.features.lab` to `false`.

---

## The toolbar

| Button          | What it does                                                                            |
| :-------------- | :-------------------------------------------------------------------------------------- |
| **Save**        | Saves the lab you are on (++ctrl+s++, ++cmd+s++ on a Mac).                              |
| **Revalidate**  | Checks again that every signal the lab reads exists in this trial.                      |
| **Copy script** | Copies the lab as Python (see [Copying a lab as a script](#copying-a-lab-as-a-script)). |
| **Lineage**     | Shows what the lab is built from and what uses it.                                      |
| **Find**        | Searches the open lab's nodes (++ctrl+f++, ++cmd+f++ on a Mac).                         |

The three round buttons at the bottom left of the canvas add a node, zoom to show the whole graph (++ctrl+shift+f++, ++cmd+shift+f++ on a Mac) and lay the nodes out in tidy columns (++shift+alt+f++, ++shift+option+f++ on a Mac).

Turn on the `dojo.format_lab_on_save` setting to have a lab formatted each time you save it.

The round list button in the bottom left corner shows or hides the **Saved labs** list, which is where labs are made, opened and organized.

++ctrl+z++ and ++ctrl+y++ undo and redo, as everywhere in the Dojo (++cmd+z++ and ++cmd+shift+z++ on a Mac). In the Lab they also take back what you did in the **Saved labs** list: making, copying, renaming, moving, deleting and restoring labs and folders. Whatever you changed last, in the list or on the canvas, is undone first. This history lasts until you reload the page.

### Problems

The Lab keeps working when something is off: a signal the trial does not have reads as zeros, and a node that cannot work passes its input through unchanged. So it checks the lab on the trial in front of you as you build it, and marks each node that has a problem with a **!**. A warning button with their number appears on the toolbar, and pressing a problem in its list takes you to the node.

It reports inputs that are not wired, outputs with no name, signals the trial does not have, nodes that could not work, units that do not agree, and outputs that are all zeros, flat or have missing values. An output can be all zeros or flat for a good reason, such as the speed of a body at rest.

<figure markdown="span">
    ![Problems](../../../assets/user-guides/signal-lab/light/problems.webp#only-light){ width="85%" height="auto" }
    ![Problems](../../../assets/user-guides/signal-lab/dark/problems.webp#only-dark){ width="85%" height="auto" }
    <figcaption>A lab that reads a signal the trial does not have and has a node with nothing wired to it. Both nodes are marked, and the warning button lists them.</figcaption>
</figure>

### Tabs

The Lab keeps several labs open at once as tabs, which you can drag to reorder. Labs work like files: you make one in the **Saved labs** list, and the copy button on a tab saves a copy beside it (`speed` becomes `speed_copy`) and opens that. A tab is named after its lab, with its folders only when two open labs share a name, and is marked while it has changes you have not saved. The Lab remembers your open tabs, so a reload picks up where you left off.

A tab you close can be brought back with **Reopen**, which shows beside the tabs once one has been closed, or with ++shift+alt+t++ (with Option for Alt on a Mac), since the browser keeps ++ctrl+shift+t++ for its own tabs. It returns to where it was, with the changes you had not saved, and the last ten closed tabs are kept until you leave the page. A tab with no name and nothing in it is not kept.

### Finding a node

In a large lab, **Find** (++ctrl+f++, or ++cmd+f++ on a Mac) opens a search box over the nodes. It matches a node's name, its kind, and what it is set to, such as the signal a **Signal In** reads, the label of a **Signal Out** or the text of an **Expression**, and every word you type has to be in one of them. The arrow keys move through the list and ++enter++ or a click selects the node and centers the canvas on it. The browser's own find is used instead while you are typing in a box.

<figure markdown="span">
    ![Find](../../../assets/user-guides/signal-lab/light/find.webp#only-light){ width="85%" height="auto" }
    ![Find](../../../assets/user-guides/signal-lab/dark/find.webp#only-dark){ width="85%" height="auto" }
    <figcaption><b>Find</b> searched for <code>speed</code>, which matches the label of a Signal Out and the words of a Note.</figcaption>
</figure>

---

## Saving and using a lab

To start a lab, press the new lab button at the top of the **Saved labs** list, or the one on a folder to make it in that folder. Type a name where it appears and press ++enter++, and the empty lab is saved and opened. From then on **Save**, or ++ctrl+s++, saves your changes.

A tab with no name yet, such as the blank one left after closing every tab, asks for one on its first save at the top of the list, where `folder/name` puts it in a folder (for example `arm/tip-speed`). Saved labs live in your user data folder (`~/.local/share/mujoco-mojo/lab/` on Linux), so they are available for every job.

A lab can be saved from somewhere else while you have it open, such as from a second browser tab. A tab with no changes of its own reloads it. A tab you have edited keeps your version and asks before saving over the other one, and to take the other one instead you close the tab and open the lab again.

**Plot on chart** on a Signal Out saves the lab if it needs it, adds that output to the Y axes of the plot and closes the Lab. A lab with no name asks for one first, after which you press it again.

A saved lab's outputs become **signals of the trial**. Close the Lab and open the Y-axes dropdown: the new signals are listed under `Lab/<lab name>/<label>`, next to the ones the run recorded, and you can plot them, filter them, and put them in a [profile](mosaic.md#saved-profiles) like any other. They are computed when the plot is drawn, so a lab applies to **every** trial that has the signals it reads, and you can flip between trials and [compare them in versus mode](mosaic.md#versus-mode) with no extra step.

!!! note "Lab signals are not stored in your data"

    A lab's outputs live in the Dojo only. They are not written into `telemetry.parquet`, so a script that reads the file with [`MojoDataFrame`](../mojo-dataframe/mojo-dataframe.md) will not see them. To use one in a script, [copy the lab as Python](#copying-a-lab-as-a-script).

### Copying a lab as a script

**Copy script** in the toolbar copies the open lab as a Python function, `<lab>_signals`, that adds the lab's outputs to a trial's data as `Lab/<lab name>/<label>` and their metadata to the column metadata. Each node becomes one statement that calls what the Lab calls, so the script gives the same values. A lab with no name yet cannot be copied, since its signals are named after it.

def box1_speed_signals(
    df: mojo.utils.MojoDataFrame,
    column_metadata: dict[str, mojo.utils.ColumnMetadata],
) -> tuple[mojo.utils.MojoDataFrame, dict[str, mojo.utils.ColumnMetadata]]:
    """The signals of the Signal Lab `box1-speed`, added to `df` as `Lab/box1-speed/<label>`."""
    signal_in_1 = df["Bodies/box1/xpos:x"].cast(float)
    frequency_filter_2 = mojo.utils.filters.FrequencyFilter(cutoff=8.0).filtered(
        signal_in_1, df
    )
    derivative_3 = mojo.utils.filters.calculus.derivative(
        frequency_filter_2,
        time=df["time"],
    )
    df = df.with_columns(
        derivative_3.alias("Lab/box1-speed/speed"),
    )
    column_metadata = {
        **column_metadata,
        "Lab/box1-speed/speed": mojo.utils.ColumnMetadata.validated(
            {"unit": "meter / second", "quantity": "speed"},
        ),
    }
    return df, column_metadata



Paste it into a `post_process.py` that has `import mujoco_mojo as mojo`, and call it on a trial's data, with the metadata you have:

column_metadata: dict[str, mojo.utils.ColumnMetadata] = {}
df, column_metadata = box1_speed_signals(df, column_metadata)

# the lab's output is a column like any other
print(df["Lab/box1-speed/speed"].max())
print(column_metadata["Lab/box1-speed/speed"].unit)

A lab that reads another lab's output comes with that lab's function, called first. Nodes that only show something, such as an Inspector, are left out. A Variable node is refused for now, since a script is not given the trial's values, and so is a lab with an input that is not wired or a node with a setting that is not valid. The message names the node. A signal the lab reads that the data does not have is an error in the script, where the Lab would read zeros.

A plot of a lab's output in the Dojo needs no copying: its [Trendify script](../../workflow/post-processing.md#configuring-a-plot-in-dojo) includes the functions of the labs it plots, so the script runs on its own.

The **Saved labs** list on the left marks each one as a `lab` or a `tmpl` (template). Rest the pointer on the info icon of one to see when it was last edited and what it reads and makes. Drag the list's right edge to make it wider. The refresh button at its top reads the labs and folders again, for ones made or changed somewhere else.

Click a lab to look at it. Its tab is in _italics_, and the next lab you click takes its place, so looking around does not pile up tabs. It stays once you edit or save it, when you double-click it, or when you drag it onto the canvas or the tabs instead of clicking.

To make a folder before there is a lab to put in it, press the folder button at the top of the list, or the same button on a folder to make one inside it. Type the name where it appears and press ++enter++, or ++escape++ to leave it. A folder stays until you delete it, which its **×** does once no labs are left inside.

The pencil on a lab or a folder renames it in the same way, as does ++f2++ on a row you have clicked, and ++delete++ deletes it. A deleted lab is listed under **Recently deleted** at the foot of the list for 7 days, where **Restore** puts it back.
Drag a lab or a folder onto another folder to move it there, or onto the empty part of the list to move it to the top. Renaming or moving a lab changes the names of its signals, so the saved labs and [profiles](mosaic.md#saved-profiles) that use them are updated too, as are the tabs and plots you have open. A script or a shared link that names the old signals is not.

The list also flags the labs that cannot run on the trial in front of you:

- A lab is **valid** only when every signal it reads exists in this trial. A lab that needs a signal you did not record is marked in amber, with the signals it is missing, and so is its tab when it is open. **Hide invalid** hides them, except the ones you have open.
- A lab can read the outputs of another lab, and the Dojo works out the order. Two labs that read each other are flagged as a **circular dependency**.
- **A-Z** and **Recent** sort the list by name or by when it was changed, and clicking the active one again reverses the order.

---

## Lineage

Labs build on one another: a Signal In can read another lab's output, and a graph can hold a template. Such a Signal In, and every template node, has an **Open lab** button that opens the lab behind it.

**Lineage** in the toolbar draws the whole chain for the lab you are on. **Built from** lists the labs and templates it takes from, and what those take from in turn. **Used by** lists the saved labs built on it, which are the ones a change here reaches. Press a name to open that lab.

<figure markdown="span">
    ![Lineage](../../../assets/user-guides/signal-lab/light/lineage.webp#only-light){ width="85%" height="auto" }
    ![Lineage](../../../assets/user-guides/signal-lab/dark/lineage.webp#only-dark){ width="85%" height="auto" }
    <figcaption>The lineage of <code>box1-speed</code>: it reads no other lab, and <code>checks/speed-limit</code> is built on its output.</figcaption>
</figure>

A template node holds a copy of the template as it was when you picked it, so pick it again to take in later changes.

---

### Groups

To tidy a busy lab, select some nodes: hold ++ctrl++ (++cmd++ on a Mac) and drag a box around them on the canvas, or ++shift++ and click each one. Then right-click one of them and choose **Group**, press the **Group nodes** button at the bottom left, or press ++ctrl+g++ (++cmd+g++ on a Mac). The nodes become one **Group** node with an input for each signal that came in and an output for each wire that left, and it keeps the wires it had. The group is saved in the lab's own file, so it needs no name and nothing else to save. Signal Outs and Inspectors stay outside a group, since they make a lab's outputs and show its signals.

To change what is inside, choose **Ungroup** from its menu, or press ++ctrl+shift+g++, edit the nodes where they are and group them again. A group counts for everything a lab does with its nodes: it runs, gets its units and is written out by **Copy script** like the nodes it holds.

### Notes

A **Note** node holds a few sentences for whoever reads the lab next, such as what a part of it is for or why a cutoff was chosen. Put one beside the nodes it is about. Double-click it, or press **Edit text**, to write in it, save with ++ctrl+s++ (++cmd+s++ on a Mac), and it grows to show what you wrote. A note can hold math between dollar signs, such as `$\omega = 2\pi f$` in a sentence, or between double ones for a formula on a line of its own. It shows as typed for a moment the first time, while the math is drawn. A note can also hold a [mermaid](https://mermaid.js.org/) diagram, written between a `` ```mermaid `` line and a `` ``` `` line. Math and diagrams need an internet connection, or [your own copies](dojo.md#offline-first-reliability) of the libraries that draw them, and without either the note shows what you typed. Nothing is wired to a note and it changes nothing the lab makes. Arranging the nodes, including when the setting that does it on save is on, leaves notes where you put them.

**Find** reads a note's text, and so does the **Search labs** box of the saved labs list, so typing a word from a note finds the lab that holds it, including a note inside a group. SensAI can add a note when you ask it to document a lab.

## Templates

A lab with **Template In** and **Template Out** nodes is a **template**: instead of reading named signals, it takes inputs and gives outputs through those ports. Once saved, a template appears in the **Template** group as a single node, so a chain of filters you use again and again, such as _remove the offset, then smooth, then differentiate_, becomes one box you can drop into any graph. A template can contain other templates.

Templates are marked `tmpl` in the saved-lab list.

---

## An example

To plot the speed of `box1` in centimeters per second:

1. Press **Lab**. Add a **Signal In** and choose `Bodies/box1/xvelp:m`, the magnitude of its velocity in meters per second.
2. Add an **Arithmetic > Scale** node and set its factor to `100`.
3. Add a **Signal Out** and label it `speed_cm_s`.
4. Wire **In** to the scale, and the scale to **Out**.
5. Press **Save**, type `box1-speed` in the list and press ++enter++, then close the Lab.
6. Open the Y-axes dropdown and choose `Lab/box1-speed/speed_cm_s`.

---

!!! success

    You can now make the signal your analysis needs, even when the run did not record it. To do the same in a script, continue to [MojoDataFrame](../mojo-dataframe/mojo-dataframe.md).
