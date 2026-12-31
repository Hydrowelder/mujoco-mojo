<!--
SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>

SPDX-License-Identifier: Apache-2.0
-->

# Dojo Dashboard

!!! abstract

    The **Dojo Dashboard** is where your data is mastered. It is a high-performance, web-based analytics suite designed from the ground up to turn raw simulation results into actionable insights.

    Far from being a simple static viewer, Dojo is a **collaborative platform**. It features a responsive design (mobile-ready), native light/dark mode support, and built-in security for sharing your progress with colleagues across a network.

---

## Getting Started

Dojo is launched via the CLI and points directly at your specified workdir. It reads the internal `job_status.json` to understand the context of your simulation.

### The CLI Command

To start the dashboard, simply provide the path to your work directory:

``` bash linenums="0"
mujoco-mojo dojo ./mojo-models
```

| Argument     | Shortcut | Default         | Description                                                                                               |
| :----------- | :------- | :-------------- | :-------------------------------------------------------------------------------------------------------- |
| `workdir`    | _N/A_    | **Required**    | The workspace directory containing the simulation results.                                                |
| `--host`     | `-h`     | `127.0.0.1`[^1] | The IP address to serve the dashboard on.                                                                 |
| `--port`     | `-p`     | `8000`[^1]      | The port number for the web server. If it's already in use, the next free port is selected automatically. |
| `--password` | `-pw`    | _None_[^1]      | Enables Basic Auth protection.                                                                            |
| `--n-proc`   | `-np`    | `1`[^1]         | Processes used for background status file processing.                                                     |

---

## The Page Frame

Every page of the Dojo shares the same frame, so you always know where you are and how the job is doing.

[^1]: Reads from your settings ([`mujoco-mojo settings show`](../../../reference/cli.md#mujoco-mojo-settings-show)) if you've set one; the value shown is the out-of-the-box default.

<figure markdown="span">
    ![Dojo toolbar](../../../assets/user-guides/dojo/light/page-frame.webp#only-light){ width="85%" height="auto" }
    ![Dojo toolbar](../../../assets/user-guides/dojo/dark/page-frame.webp#only-dark){ width="85%" height="auto" }
    <figcaption>The header of every page: the tool tabs, the toolbar, and the job's owner and workdir.</figcaption>
</figure>

**Toolbar:** From left to right:

| Control            | What it does                                                                                                                   |
| :----------------- | :----------------------------------------------------------------------------------------------------------------------------- |
| **Auto** / **Off** | Turns the live updates on or off. With them on, the page follows the job as trials finish.                                     |
| Speaker            | Mutes or unmutes the completion chime. The Dojo starts muted, and your browser remembers the choice.                           |
| Theme buttons      | Light theme, follow the system, or dark theme.                                                                                 |
| Bell               | The notification history, with a badge for messages you have not read.                                                         |
| Gear               | The [settings panel](#settings).                                                                                               |
| Arrows             | Fullscreen, which gives the page the whole window. ++esc++ leaves it. `dojo.default_to_fullscreen` starts every page that way. |

**Job card:** Under the toolbar, the **Owner** who started the job and the **Workdir** it ran in. Click either to copy it. The workdir copies as the path of `job_status.json`, which an editor such as VS Code can jump straight to.

**Footer:** A pill shows **Live** (green) while the Dojo is connected to its server and **Down** (red) when it is not, with how long ago the last update arrived, or **Final Data** once the job is done. Beside it, the installed version opens the [What's Changed](#whats-changed) window, and the sparkle button at the bottom right opens [SensAI](sensai.md) when it is enabled.

On a page with more than one section, a table of contents runs down the left side, with a link to this documentation at its foot. Click a section to jump to it, which also expands it if it was collapsed. The list button at the bottom left hides the contents and brings them back, and your browser remembers your choice. Fullscreen remembers a choice of its own. In narrow windows they start hidden, and the button then opens them over the page, and they close after a jump, a click elsewhere or ++esc++.

Once you scroll down any page, an arrow button appears at the bottom left that takes you back to the top.

---

## Design Philosophy

Dojo isn't just a local tool; it is designed for the modern, distributed engineering workflow.

### Data Sharing and Collaboration

Dojo is built on a "Share First" principle. By serving the dashboard on your local network, anyone with the URL can view the live progress of a Monte Carlo run.

- **The Host Flag:** To make Dojo shareable or viewable on a mobile device, launch with `--host 0.0.0.0`. Mojo will automatically detect your local IP and provide a "Mobile URL" in the terminal.
- **Password:** `--password` (or the `dojo.password` setting) makes the Dojo ask for a password, with any username. It keeps out someone who stumbles onto the port, but the Dojo serves plain HTTP, so anyone who can read the network traffic can read the password too, and nothing limits how often it can be guessed. Only use `--host 0.0.0.0` on a network you trust, and never on a server open to the internet. To reach the Dojo from another computer otherwise, leave it at the default host and forward the port over SSH (`ssh -L <port>:127.0.0.1:<port> you@server`), which encrypts the connection.
- **Read-only settings:** the settings panel can only be changed from the machine running the Dojo. Anyone else who opens it sees the settings but cannot edit them.

### Responsive and Universal UI

Dojo is fully responsive. Whether you are checking a 10,000-trial run from a 4K monitor in the lab or on your phone during a boring meeting, the UI adapts.

- **Light/Dark Mode:** The dashboard automatically respects your system's theme settings, ensuring that your telemetry plots and 3D mosaics look beautiful in any environment.
- **Mobile-Optimized:** Navigation and "Individual Trial" views are designed to be touch-friendly, allowing you to scrub through simulation data effortlessly.

### Offline-First Reliability

Dojo is a **zero-dependency** suite. All assets, scripts (including Plotly.js), and styles are bundled locally within the package, apart from the two libraries that draw diagrams and math (below).

- **Air-Gapped Support:** Dojo does not require an internet connection or external CDNs to function. This guarantees that your visualization tools will work perfectly on isolated compute clusters or in secure lab environments. The two exceptions are mermaid diagrams (in SensAI replies and Signal Lab notes) and `$...$` math in plot labels and Signal Lab notes: the library that draws each is fetched from the jsDelivr CDN (unless you set another address, below) the first time it is needed, and without it they show as typed. SensAI also asks the CDN whether it is there when you send a message, so that the model is only offered diagrams when they can be drawn.
- **Low Latency:** Because all resources are served locally, the interface remains snappy and responsive regardless of your network's external bandwidth.

The Dojo runs only Mermaid 12.4.1 and MathJax 3.2.2, and checks each file's hash before it does. To fetch them from somewhere else, such as a mirror inside your network, set `dojo.cdn.mermaid_url` or `dojo.cdn.mathjax_url`, in the settings panel or a settings file:

```toml
[dojo.cdn]
mermaid_url = "https://mirror.example.com/mermaid/mermaid.min.js"
```

The server has to serve that same file and allow cross-origin requests. The `dojo.cdn` group also has `mujoco_url`, the folder holding `mujoco.js` and `mujoco.wasm` from MuJoCo 4.2.0.

To use these without a connection, download the files on a machine that has one:

```bash
curl --create-dirs -o mermaid/mermaid.min.js https://cdn.jsdelivr.net/npm/mermaid@12.4.1/dist/mermaid.min.js
curl --create-dirs -o mathjax/tex-svg.js https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg.js
curl --create-dirs -o mujoco/mujoco.js https://cdn.jsdelivr.net/npm/@mujoco/mujoco@4.2.0/mujoco.js
curl --create-dirs -o mujoco/mujoco.wasm https://cdn.jsdelivr.net/npm/@mujoco/mujoco@4.2.0/mujoco.wasm
```

Then put those folders in the `libraries` folder of Mojo's data folder (`~/.local/share/mujoco-mojo/libraries` on Linux) on the machine running the Dojo, or in any folder you name with `dojo.library_folder`, such as one a team shares:

```text
libraries/
├── mermaid/
│   └── mermaid.min.js
├── mathjax/
│   └── tex-svg.js
└── mujoco/
    ├── mujoco.js
    └── mujoco.wasm
```

Reload the page and the Dojo takes them from there. It only runs the versions above, so download them again if an upgrade of Mojo changes these addresses.

---

## Tools Overview

Dojo is split into environments depending on your current needs:

### Monitor

**Real-Time Oversight.** Designed for use while a job is actively running.

- **Live Tracking:** Dynamic progress bars and color-coded status cards.
- **Success/Failure/Error Analytics:** Every trial is a success, a requirement failure or an error, with a timeline of how the job progressed.
- **Deep-Linking:** One-click navigation from a status card directly to the trial's telemetry.

### Mosaic

**Advanced Telemetry Analysis.** Designed for deep-dives and regression testing.

- **Hardware-Accelerated:** Smooth interaction with millions of data points via Plotly.js.
- **Dynamic Versus Mode:** Overlay current telemetry against previous trials for instant regression testing.
- **State Persistence:** Share your exact view configuration (zoom, filters, selected signals) via a single compressed URL.
- **Trial Details:** The trial's animation, where its random draws fell in their [distributions](trial-details.md#distributions), its [requirements](trial-details.md#trial-execution) and its [logs](trial-details.md#logs), below the plot.
- **[Signal Lab](signal-lab.md):** Build new signals from the ones you recorded, after the run, with a graph of filters.

### Morph

**Optimization History.** Appears only for [optimization](../optimization/optimization.md) jobs that saved their study. [Morph](morph.md) embeds Optuna Dashboard so you can study how the search converged.

### SensAI

**An Assistant for the Dashboard.** Ask about your job, change your plot, or find out how to do something in Mojo, in plain language, in the [SensAI chat](sensai.md). [SensAI](../sensai/sensai.md) is optional and needs a language model of your choice.

---

## Settings

The gear in the toolbar opens the settings panel, an editor for your global settings file (`~/.config/mujoco-mojo/settings.toml` on Linux). It reads the same settings as [`mujoco-mojo settings`](../../../reference/cli.md#mujoco-mojo-settings), so a change made here applies to the command line too.

<figure markdown="span">
    ![Settings panel](../../../assets/user-guides/dojo/light/settings-panel.webp#only-light){ width="85%" height="auto" }
    ![Settings panel](../../../assets/user-guides/dojo/dark/settings-panel.webp#only-dark){ width="85%" height="auto" }
    <figcaption>The settings panel, opened with the gear in the toolbar, with its sections on the left and the description of the field under the mouse at the bottom.</figcaption>
</figure>

- **Sections and search:** the left side lists a section for each group of settings (general, visualization, Dojo, Reloaded, SensAI, run and SLURM). The search box filters every section by the name and the description of a setting.
- **Hints:** hover over or edit a field and the bar at the bottom of the panel describes it, including the values it accepts.
- **Widgets that fit the setting:** a switch for a yes/no setting, a list for a choice, a masked box for a password or a key, a color field that accepts a name or a hex value, and an editable list for entries such as the SensAI models.
- **Reset:** every field that differs from its default has a small button to put it back. **Restore Defaults** at the top resets them all.
- **Save:** changes are only written when you press **Save**, and **Cancel** discards them. A field with an invalid value is highlighted and blocks saving until you fix it.

!!! note "Project settings"

    A project can have its own `.mujoco-mojo/settings.toml`, which takes priority over the global file. The panel edits the global file. Write to the project file with [`mujoco-mojo settings set --project KEY VALUE`](../../../reference/cli.md#mujoco-mojo-settings-set) or edit it by hand.

---

## Quick Tour

The first time you open the Monitor, the Mosaic, the trial viewer, or the Signal Lab on the machine running the Dojo, a card offers a quick tour of it. The tour opens by saying what the page is for and what it will cover. It is hands-on where there is something to do, such as ticking a signal or adding a node, and moves on as you do, stopping to show you what changed. **Next** and **Back** move without doing a step, and **Stop** or ++esc++ ends the tour, which you confirm by holding **Stop** if there are steps still to come. In the Signal Lab, a step goes on only once you have done what it asks, and it says so when you pick another node, signal, or wire. A tour asks before you follow something to another page, since that would end it, and you hold **Leave** to go. The Monitor's tour starts with what the pages share: the top bar, the sidebar, the footer, and SensAI.

Each tour is shown on a small demo job, so there is always something to see: 20 trials of two boxes pushed apart by springs, with requirements, metrics, a video, and a trial that errored. The demo runs in the background on one core the first time the Dojo starts with a tour still to offer. While the tour plays, your browser is shown the demo in place of your job, and your plot and Signal Lab tabs are set aside. When it ends you are back on your own page as you left it. Profiles and labs you save during a tour are kept.

The graduation cap in the top bar, or in the Signal Lab's toolbar, plays the tour again. Finishing a tour turns off its setting (`dojo.offer_monitor_tour`, `dojo.offer_mosaic_tour`, `dojo.offer_trial_viewer_tour`, or `dojo.offer_signal_lab_tour`), and **Don't ask again** turns off all of them. Morph has no tour, since it is a third-party dashboard.

---

## What's Changed

The version in the footer opens a window that lists the release notes, newest first, with a menu of versions on the left. A badge on the button pulses when a newer release exists. The window opens by itself the first time you launch after an update, when the changelog has entries you have not seen, and those entries are marked **New**. Turn that off from inside the window, or with `dojo.show_whats_changed`.

The Dojo asks PyPI for the newest release and shows the release notes bundled with your install. When there is a newer release, it fetches that release's notes from the jsDelivr CDN. If either cannot be reached, the window says that it may be missing releases.

---

!!! success

    Dojo is now live! Now that you have the interface running, move on to the [**Monitor**](monitor.md) tool to learn how to track your job's progress in real-time.
