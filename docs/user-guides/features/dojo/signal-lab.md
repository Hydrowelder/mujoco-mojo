# Signal Lab

!!! abstract

    The **Signal Lab** builds new signals **after** a run has finished. You wire the signals you recorded through filters, arithmetic and frame changes on a canvas, and the result is a new signal you can plot, compare across trials and share, without touching your runtime script or running the job again.

---

## Opening the Lab

Press **Lab** beside the trial's name in the header of a [Mosaic](mosaic.md) trial page. The Lab covers the page as an overlay, with a toolbar across the top, a tab for each lab you have open, a canvas, and a status bar of shortcuts at the bottom. ++esc++ closes it, keeping your tabs as they are, unsaved changes included.

<figure markdown="span">
    ![Signal Lab](../../../assets/user-guides/light-signal-lab.jpg#only-light){ width="85%" height="auto" }
    ![Signal Lab](../../../assets/user-guides/dark-signal-lab.jpg#only-dark){ width="85%" height="auto" }
    <figcaption>The <b>Signal Lab</b> overlay with the <code>box1-speed</code> lab from the example below open: Signal In, Scale and Signal Out, with the toolbar above and the lab's tab.</figcaption>
</figure>

---

## Building a graph

A lab is a graph. Signals flow from left to right through **nodes**, joined by wires. **Double-click** an empty spot of the canvas to add a node there, **scroll** to zoom and **drag** the background to pan. Drag from one node's output dot to another's input dot to wire them, and select a node and press ++delete++ to remove it.

The list that opens shows the nodes by group, and for the one you point at, what it does, what inputs it takes and what its settings mean. Type to search by name or by what a node does. A choice such as `median` or `arcsin` finds the node already set to it. Move with ++arrow-up++ and ++arrow-down++, and press ++enter++ to add. Right-click **Add Node** and the **Add** button open the same list, and so does dragging a wire onto empty canvas, which also wires the new node to it.

Every graph has the same two ends:

- **Signal In** picks one of the trial's signals as the start of a wire. Click its dropdown to search the signals the same way the Mosaic selectors do.
- **Signal Out** ends a wire and **names the new signal**. Give it a label (it becomes the signal's name and the y-axis label), and set the metadata of the result: its unit, dimension, quantity, transform type and description, so that the Dojo can convert units and change reference frames for it like any recorded signal.

Between them, the nodes are grouped like this:

| Group            | Nodes                                                                                                                                                                                           |
| :--------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Signal**       | Signal In, Signal Out, and **Constant** (a number as a signal).                                                                                                                                 |
| **Smoothing**    | Low Pass, High Pass, Rolling Mean, Median and Savitzky-Golay, with their parameters as widgets on the node.                                                                                     |
| **Calculus**     | **Derivative** and **Integral**. Each has an optional second input, `wrt`, to differentiate or integrate with respect to another signal instead of time.                                        |
| **Arithmetic**   | **Add**, **Subtract**, **Multiply** and **Divide** of two signals, and Scale, Absolute Value, Log, Exp and Power of one.                                                                       |
| **Trigonometry** | **Trig**: sine, cosine, tangent, their inverses and hyperbolic forms, or a conversion between degrees and radians, as its function says.                                                        |
| **Comparison**   | **Compare**, which gives 1 where its operator holds between two signals and 0 elsewhere, and Sign.                                                                                              |
| **Bounding**     | Clip, Deadband, Wrap, Taring, Normalize and Round.                                                                                                                                              |
| **Statistics**   | **Over Time** reduces one signal to a single value, such as its mean. **Across Signals** combines several at each time step: mean, sum, median and so on, or the norm (the length of a vector). |
| **Ordering**     | Sort and Reverse.                                                                                                                                                                               |
| **Vector**       | **Rotation** (into the frame of an orientation, and optionally an origin) and **Translation** (add or subtract a position).                                                                     |
| **Template**     | Template In and Template Out, and each saved template as one node (see [Templates](#templates)).                                                                                                |

The single-signal nodes are the same filters that work in code on a [`MojoDataFrame`](../mojo-dataframe/mojo-dataframe.md#filters), so a graph you prove out here can be written down as a short script. A lab saved with the earlier one-per-function nodes still opens and runs.

---

## Building a graph with SensAI

With [SensAI](../sensai/sensai.md) set up, you can describe the signal you want in the [chat](sensai.md) instead of wiring it yourself, such as _low-pass the x velocity of box1, integrate it and call it smoothed position_. SensAI builds the lab in a new tab. It can also change the lab in the tab you have open (_add a low-pass before the integral_), leaving the other nodes as they are. SensAI sees where each node sits on the canvas, so you can say _remove the filter above the subtraction_, and it sees the signals and filters of your open plots, so you can build from one (_subtract the filtered curve I plotted from box speed_). If a signal you name is in neither the trial nor a plot, it says which one it could not find and builds nothing in its place.

The lab changes in front of you as SensAI works, one step for each edit it makes, and ++ctrl+z++ takes the whole message back at once. If you press Stop, or the message runs into `sensai.max_requests`, the nodes it had already added stay. The plot edits of SensAI appear the same way.

The reply has an **Open in Signal Lab** button, which opens the Lab if it is closed and switches to that tab. Nothing is saved until you press **Save**, and ++ctrl+z++ in the Lab takes a change back. Asking SensAI to undo only takes back plot changes. If you edit the tab while SensAI is working, its result goes to a new tab so your edit is kept.

SensAI does not save labs, plot their outputs or build templates. To turn this off, set `sensai.features.lab` to `false`.

---

## The toolbar

| Button      | What it does                                                       |
| :---------- | :----------------------------------------------------------------- |
| **Add**     | Opens the list of nodes, and adds one in the middle of the canvas. |
| **Refresh** | Checks again that every signal the lab reads exists in this trial. |
| **Fit**     | Zooms the canvas to show the whole graph (++ctrl+shift+f++).       |
| **Arrange** | Lays the nodes out in tidy columns (++ctrl+shift+a++).             |
| **Lineage** | Shows what the lab is built from and what uses it.                 |
| **Clear**   | Empties the canvas.                                                |
| **Save**    | Saves the lab under the name in the box beside it (++ctrl+s++).    |
| **Load**    | Opens a saved lab in a new tab.                                    |

++ctrl+z++ and ++ctrl+y++ undo and redo, as everywhere in the Dojo (++cmd+z++ and ++cmd+shift+z++ on a Mac).

### Tabs

Like the plots, the Lab keeps several graphs open at once as tabs: **New** starts a blank one, **Duplicate** copies the one you are on, and you can drag the tabs to reorder them. A tab is named by the name you save its lab under, and it is marked while it has changes you have not saved. The Lab remembers your open tabs, so a reload picks up where you left off.

---

## Saving and using a lab

Type a name in the box beside **Save** and press **Save**. Use `folder/name` to keep labs in folders (for example `arm/tip-speed`), and ++tab++ completes the folder names. Saved labs live in your user data folder (`~/.local/share/mujoco-mojo/lab/` on Linux), so they are available for every job.

**Plot on chart** on a Signal Out saves the lab if it needs it, adds that output to the Y axes of the plot and closes the Lab. A lab needs a name first.

A saved lab's outputs become **signals of the trial**. Close the Lab and open the Y-axes dropdown: the new signals are listed under `Lab/<lab name>/<label>`, next to the ones the run recorded, and you can plot them, filter them, and put them in a [profile](mosaic.md#saved-profiles) like any other. They are computed when the plot is drawn, so a lab applies to **every** trial that has the signals it reads, and you can flip between trials and [compare them in versus mode](mosaic.md#versus-mode) with no extra step.

!!! note "Lab signals are not stored in your data"

    A lab's outputs live in the Dojo only. They are not written into `telemetry.parquet`, so a script that reads the file with [`MojoDataFrame`](../mojo-dataframe/mojo-dataframe.md) will not see them. To keep one, express the same steps in code.

The **Load** list shows each saved lab with when it changed, and flags the ones that cannot run on the trial in front of you:

- A lab is **valid** only when every signal it reads exists in this trial. A lab that needs a signal you did not record is marked, with the signals it is missing. **Hide invalid** hides them.
- A lab can read the outputs of another lab, and the Dojo works out the order. Two labs that read each other are flagged as a **circular dependency**.
- **A-Z** and **Recent** sort the list by name or by when it was changed, and clicking the active one again reverses the order.

---

## Lineage

Labs build on one another: a Signal In can read another lab's output, and a graph can hold a template. Such a Signal In, and every template node, has an **Open lab** button that opens the lab behind it.

**Lineage** in the toolbar draws the whole chain for the lab you are on. **Built from** lists the labs and templates it takes from, and what those take from in turn. **Used by** lists the saved labs built on it, which are the ones a change here reaches. Press a name to open that lab.

A template node holds a copy of the template as it was when you picked it, so pick it again to take in later changes.

---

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
5. Name the lab `box1-speed` and press **Save**, then close the Lab.
6. Open the Y-axes dropdown and choose `Lab/box1-speed/speed_cm_s`.

---

!!! success

    You can now make the signal your analysis needs, even when the run did not record it. To do the same in a script, continue to [MojoDataFrame](../mojo-dataframe/mojo-dataframe.md).
