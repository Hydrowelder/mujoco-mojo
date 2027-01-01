<!--
SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>

SPDX-License-Identifier: Apache-2.0
-->

<!--
SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>

SPDX-License-Identifier: Apache-2.0
-->

# Changelog

<!-- the format is based on Keep a Changelog: https://keepachangelog.com/en/1.1.0/ -->

## [Unreleased]

### Added

- Full MJCF coverage: every element of MuJoCo's schema has a class, and `Mujoco.from_xml` reads them, following `<include>`
- Support for [MuJoCo 4.2.0](https://mujoco.readthedocs.io/en/stable/changelog.html#version-4-2-0-december-16-2026)
- Function paths
    - A generator, runtime or objective can be named by its file (`path/to/sim.py:generate`) or as `module:function`, as well as by a dotted path
    - Reloaded's Functions pane checks a path as you type and completes it with Tab, as does the overrides path
- Models
    - `Mesh.new_from_cad` makes a mesh from a STEP, IGES or BREP file, or an OpenCASCADE shape, with the new `cad` extra
    - A geom's `can_collide_with` tells whether its collision masks let it collide with another
    - `Color.random_between` picks a color between two or three others, the same one for the same `seed`
    - `<default>` classes are built with `Default` in `Mujoco.defaults`, and `Mujoco.from_xml` reads them
    - `Replicate` repeats what it holds with a growing offset and rotation
    - `Custom` holds numbers, texts, and tuples in `Mujoco.customs`, and `Mujoco.from_xml` reads them
    - A body, frame, or replicate takes `child_order`, the order to write its children in
    - `mojo.required()` returns an optional value, such as an element's `name`, and raises if it is `None`
- Plugins
    - `Mesh` takes an engine `plugin`, `GeomSDF` takes the `mesh` it needs, and a `Plugin` takes `configs`, so a signed distance field geom can be built and configured
    - A trial whose model names an engine plugin saves `plugins.json`, with the plugin names, the MuJoCo version, and the plugin libraries and packages that were loaded
    - `Mujoco.plugin_libraries` lists the plugin libraries a model needs, `load_plugin_libraries()` loads them, and the `general.load_plugin_libraries` setting loads them when a model is compiled
- Proximity
    - `calc_time` gives how long a pair's latest calculation took, and `request` can log it
    - A `CONVEX_HULL` `coarse_method` with a `coarse_dist_max`, so a surface method only runs once the hulls are close
    - A `CAD_TO_CAD` method measures the CAD shapes two meshes were made from, exact but much slower
    - A volume can be a `Body`, for a shape made of several meshes
    - `name` names a pair, and `label` writes text at the middle of its clearance line
- SensAI
    - SensAI builds a new signal in the Signal Lab from a description of it, changes the lab that is open, makes and uses templates, checks labs for problems, and offers to move saved labs
    - Its lab and plot edits appear as it makes them, and stay when you stop it
    - It draws mermaid diagrams in its replies, as do Signal Lab notes, with mermaid fetched from a CDN
    - A Continue button on its reply goes on after a message runs out of model requests
    - Its tutorials can point at one choice of a dropdown or list, such as a video or a category
    - A setting, `search_signals`, to find a trial's signals by meaning with the search model, separate from the docs search, which also adds a RAG search section to the signal pickers
- Signal Lab
    - Nodes
        - An Expression node works out one line of math over its inputs
        - Select, Logic, Not, and Timing nodes
        - A Match node picks the signal whose case matches a selector
        - A Note node documents a lab in markdown with math, and the Search labs box finds its words
        - A Variable node gives the trial number, a named value or a metric as a signal
        - An Inspector node plots the signals wired to it on the canvas, with an Expand button for a large plot
        - An FFT node gives the amplitude and frequency of a signal, to inspect or plot
        - A Signal Out node can put its signal on the plot
        - Nodes can be bypassed (Ctrl+/), dropped onto a wire, and pulled out with Shift+drag
    - Editor
        - The Add Node list is searchable, by meaning too with a search model, and shows each node's description, inputs, and settings
        - Resting on a node's ? icon shows what it does
        - Ctrl+G groups the selected nodes into one, and Ctrl+Shift+G ungroups it
        - It shows a lab's lineage, and opens the lab behind a signal or template
        - Resting on the middle of a wire plots the signal on it
        - It marks the nodes that have problems and lists them, and warns before a save replaces a lab that changed somewhere else
        - A lab can be copied as Python, and a plot's Trendify script includes the labs it uses
        - A minimap, snap to grid (on by default), and a double-click on a node's corner to fit it to its contents
- Filters
    - Frequency filters set in Hz (low, high, band pass, band stop), and Gaussian, Hampel, Detrend, and Rolling RMS or standard deviation filters, in plots, `MojoDataFrame`, and the Signal Lab
    - A Trim filter and Signal Lab node keep a signal only over a time range or while a condition holds
- Post-processing
    - `mojo.utils.post_processing.TrialData` reads everything a trial saved at once and makes its input histogram and output statistics records, and the `post_process.py` that `init` writes and a plot's Trendify script take it
- `VideoRecorder` records an animated `.webp`, which the Dojo plays and scrubs
- `VideoRecorder.snapshot` takes `image_quality` for `.jpg`, `.webp` and `.avif` files, and `lossless` for `.webp`
- Added gravity to Dojo
- A `dojo.cdn` settings group sets where mermaid, MathJax, and MuJoCo's WebAssembly are fetched from
- Credit for MuJoCo's documentation in the MJCF docstrings (CC BY 4.0) and for the Utah Teapot, with a license on every file

### Changed

- **Breaking:** `Mujoco.worldbody` is always a `WorldBody`, empty until you add to it, so it can no longer be `None`
- Proximity
    - **Breaking:** `Proximity`'s `algorithm` is renamed `fine_method`
    - **Breaking:** `Proximity`'s `pair_name` is replaced by `name`
    - **Breaking:** `ProximityType` and `prox_type` values are renumbered from 0, 1, 3, 4 to 0, 1, 2, 3
- Spatial tendons
    - **Breaking:** `Spatial`'s `sites`, `geoms`, and `pulleys` are replaced by `path`, which keeps them in the order the tendon passes them
- Signal Lab
    - A new node editor of the Dojo's own replaces LiteGraph, smaller to load, themed like the rest of the Dojo, and opening saved labs as before
    - Labs work like files in a sidebar, where they are made (in place of the New tab button), renamed, put in folders and dragged between them (all of which Ctrl+Z undoes), and a clicked lab previews in an italic tab
    - The trigonometry, comparison, and statistics nodes are merged into one node of each kind, plus Across Signals for statistics over several signals
    - The Arrange button is now Format (Shift+Alt+F) and Refresh is now Revalidate, the shortcuts are in a tooltip, the Clear button is gone, deleted labs can be restored for 7 days, and the new `dojo.format_lab_on_save` setting formats on each save
    - The canvas, nodes, and menus follow the light theme
    - It has the theme selector
    - Reloaded saves its conversations, and a picker in SensAI's pane goes on with one, the Dojo's included
- Dojo
    - The whole page changes theme at one speed
    - Page loading should be snappier
    - Pages are smaller, as the comments in their templates are no longer sent
    - The table of contents starts open in fullscreen too, and SensAI starts open and pinned except on small screens
    - The sidebars' contents drop into place as a page loads, and SensAI's chats slide across when you switch tabs
    - SensAI's chats are saved as they go, so leaving the page keeps what there was of a reply
    - A danger confirmation is confirmed by holding its button or Enter, and the button fills as you hold
    - The library that draws `$...$` math is fetched from a CDN, or taken from your own copy in the folder named by `dojo.library_folder`
    - Notifications are centered over the page or the Signal Lab's canvas, clear of the sidebars
- Models
    - `freejoints` of `Body` and `Frame` takes one `FreeJoint` as well as a list
    - A model's XML lists each element's attributes and child elements in the order of MuJoCo's XML reference (not the children of `actuator`, `sensor`, `equality` and `tendon`, where the order sets ids)
- Speed
    - Clearance lines, traces, and load arrows are only worked out on the steps that draw them
    - Loads, telemetry requests, and the joint and actuator runtime accessors are up to twice as fast per step, and `SignalManager.post_many` and `post_vector` post a group of columns in one call
- The downloads are smaller: the wheel no longer carries the Dojo's TypeScript sources and tests, nor the source archive the docs' images and videos
- A SensAI `base_url` must be a full web address, starting with `http://` or `https://`
- A locally built docs site loads its images from the jsDelivr CDN, so browsers keep them instead of asking GitHub again after five minutes
- Derivative and Integral, in filters and the Signal Lab, use central differences and the trapezoidal rule, a derivative against a signal that is standing still is missing there, and an integral adds nothing across a gap, so results differ slightly

### Removed

- **Breaking:** the `mesh-decomp` extra, since CoACD now comes with the `cad` extra

### Fixed

- Proximity
    - `VERTEX_TO_FACE` and `FACE_TO_FACE` no longer rebuild their meshes every step, which made `FACE_TO_FACE` far slower
    - `CONVEX_HULL` past `dist_max` gives the hull distance and its points, not `dist_max` with the bounding sphere points
    - Reading a pair between steps no longer makes the next step log the old distance
    - A geom, site or body can be measured against one of another kind with the same name
- Signal Lab
    - A lab is no longer called circular when a lab it reads just can't run on the trial
    - Long chains of labs run much faster
    - A color chosen for a node is no longer lost when its lab is reopened
    - Derivative and Integral with nothing wired to `wrt` use the trial's time instead of assuming a 1 ms step, so saved labs give different values
- Filters
    - Derivative and Integral use their `wrt_col` signal even when it isn't plotted, instead of assuming a 1 ms step
    - A missing sample is no longer read as zero, or as the first or last value of a signal
- Dojo
    - Pages no longer jump in width or show half-drawn controls while they load
    - Refreshing with the Signal Lab open no longer shows it out of place before it jumps to fill the window
    - The Monitor no longer shows a partly loaded job while its status is being re-read
    - SensAI's resize handle no longer thins beside your messages
    - Closing a SensAI chat no longer dates it as just used
    - Escape in a text box leaves the box instead of closing the Signal Lab or leaving fullscreen
    - A failed SensAI reply no longer leaves its connection open, which raised an error when the Dojo closed
    - A distribution parameter just under 1000 is no longer listed as 1
    - SensAI no longer offers a tutorial that only opens a panel already open
    - SensAI's tutorials point at the trial, signal or node you ask about, not the first of its kind
    - A saved profile that can't be loaded is marked in the list, and its error says only what is wrong
    - Loading a profile can be undone, so it no longer discards unsaved plots
    - As a page loads, SensAI shows a spinner until its messages are drawn, then scrolls to where you were without jumping
    - The distribution chart popup no longer opens underneath a docked SensAI
    - The Monitor's card tooltips no longer open underneath the table of contents
    - A screen reader now says how wide a sidebar is on its resize handle
    - The outlines inside correlation cells and tabs are drawn in their own color instead of gray
    - The Mosaic's Pareto front takes the new colors when the theme changes
    - The update check asks PyPI, so it no longer fails when GitHub's raw file host returns a 503
    - A page squeezed between both sidebars has the same margins in fullscreen as out of it
    - The settings panel is usable on a phone's screen
- Models
    - Euler angles converted in Python to or from another orientation or `eulerseq` follow MuJoCo's convention instead of its opposite, so those results change
    - An `AxisAngle` in degrees is written correctly for a radian compiler, and `with_angle` no longer changes the original
    - Force loads are evaluated at each stage of an RK4 step, so loads that depend on position, velocity, or time are integrated to fourth order, not first
    - `FreeJoint`'s `align` and an adhesion actuator's `nsample`, `interp` and `delay` are written to the XML, where they were dropped
    - A `Plugin` with only an `instance` is accepted, where it was refused as having neither
    - `Mujoco.from_xml` reads shortened arrays such as `gear="1"`, spatial tendon paths, repeated `<worldbody>` elements, and lists of whole numbers
    - `Mujoco.from_xml` keeps the order of actuators, sensors, tendons, and equalities, so their ids match the file's and keyframe `ctrl` drives the right actuators
    - `Mujoco.from_xml` keeps the order of bodies, frames, and attaches where it sets ids, so keyframe `qpos` poses the right joints
    - A later `visual`, `option`, or other settings section that sets a value back to its default still overrides the earlier one
    - A `compiler` that leaves `angle` or `eulerseq` unset no longer conflicts with one that sets it
    - A primitive geom fitted to a mesh needs no `size`, an actuator accepts a `tendon` or `cranksite`, and a frame sensor needs no `reftype`
    - A `FlexComp` no longer writes `flatskin="false"` unless you set it
    - A single number for a field such as a flex's `yield` no longer crashes when the XML is written
    - An actuator's `actdim` and a set `actuatorgroupdisable` are written in a form MuJoCo accepts
    - A `FlexComp`'s `origin="0 0 0"` is written when you set it, as a 3D mesh flexcomp needs
    - A texture loaded from a file takes `hflip`, `vflip`, and `nchannel`
    - A wedge mesh accepts a `fov_theta` of 90
    - `Mujoco.from_xml` accepts a root element that names its XML schema
- Files
    - Trials no longer overwrite each other's files in the shared `assets` folder
    - Another process can no longer read a half written settings or asset file
- Reloaded applies the Studio `show_view_gizmo` setting
- The type stub instructions cover all of MuJoCo Studio
- An `HField` can be created

### Security

- Security patches
- A backslash in a plot's unit or label is shown as written in the Dojo, and no longer reaches MathJax as a TeX command
- Releases
    - The release workflow's token is read-only by default, and only the publish job can write
    - PyPI releases carry a signed attestation of the workflow that built them
- **Breaking:** the browser viewer of `reloaded` and `examples run` listened on every network interface, with no authentication, and now listens on this machine only; `--host 0.0.0.0` (or `general.default_host`) opens it to the network
- The Dojo's `--password` did not cover the embedded Optuna dashboard, which anyone who could reach the port could read and change
- The rest of the package now follows the flake8-bandit security rules (Ruff's `S` rules)
    - XML that defines entities is refused
    - Arguments and paths written into SLURM scripts are quoted

## [2.9.0] - 2026-12-14

### Added

- Optimization
    - An optimization now records each trial's score, which the Mosaic sorts by and correlates with the inputs, the trial viewer shows, and SensAI reads (`get_trial_scores`)
    - A trial also records the generation that proposed it, for the `cmaes`, `nsgaii` and `nsgaiii` samplers
    - Added `population_size` to `OptimizerConfig` for those samplers
- Metrics and requirements
    - Metrics can be checked live like requirements, posting their value and verdict to telemetry
    - Added `rm.last_value` and `rt.load_metrics` to read metrics during a run and from an objective
    - Metrics can declare which way is better (`direction`), which the Dojo starts from
    - Metrics and requirements take a `comment`, which is their function's docstring when none is given, and the Mosaic's pickers show it as markdown, and an input's, when you hover a column
- Dojo table of contents
    - The sidebar can be resized by dragging its edge, and its text is larger
- Dojo Mosaic
    - Added an Optimization section, with the score history or any metric, a rolling average, the rate of change of each stretch of trials, a histogram of the values in view, and how each generation did for the generational samplers
    - Added a Pareto Front of any two metrics, which starts from each metric's direction
- Dojo quick tours
    - The Monitor, Mosaic, trial viewer, and Signal Lab each offer a tour on the first visit, replayed from their cap button
- Dojo trial viewer
    - Added an **Equal Axes** option to the Plot Editor
    - The plot typesets `$...$` math in its titles, signal labels, notes, and shape labels, and the notes and shapes lists, signal chips, and plot tabs show that math too
- SensAI
    - Added `mujoco-mojo mcp`, which lets assistants such as Claude Code use SensAI's docs and job tools
    - Docs and API search can match by meaning, once you choose an embedding model or bring your own (`sensai.search_model`)
    - Reloaded and the Dojo index the docs for it in the background, with a progress bar, and offer a model if you have none (`sensai.prompt_to_index`)
    - Both show whether SensAI is using basic or RAG search
    - SensAI in the Dojo knows which page you are on, so it can answer what a feature "on this page" does
    - Chats are saved in your user data folder, so closed ones can be opened again and continued from any job
    - Added Tutorial Mode, a Show me button under a how-to answer that points out each control to click
- Simulation and visualization
    - Added audio to `VideoRecorder` from files or arrays, timed to the video or the simulation, and `motor_sound` to motor and servo actuators
    - Added width scales for proximity clearance lines and tracer trails (`visualization.clearance_line_width_scale` and `trace_line_width_scale`, `Proximity.width_scale`)
    - Added `ActuatorGroupControl`, which drives several actuators from one call and still logs each one's control separately
- Reports and tools
    - Added the seed, run ID, versions, recorded metrics, and more to the runtime report
    - Added the `general.html_report` setting, which also writes the runtime report as an HTML page styled like the Dojo
- Added an `overrides` command and an editable path in the Values pane to Reloaded to change the file of named values without a restart

### Changed

- **Breaking:** `Tracer`'s `width` is now `width_scale`, a multiple of the default width
- Optimization
    - `OptimizerConfig` now has the same defaults as `mujoco-mojo run optimization`, so a study is saved to the workdir unless `storage=False`
    - With `n_proc` above 1, candidates are now scored in separate processes, where they ran as threads that took turns
    - A trial with `evals_per_trial` above 1 now keeps the mean of its evaluations' metrics, and fails a requirement that failed in any of them, where it kept the last one's
- Dojo table of contents
    - In fullscreen the sidebar moves the page aside when you open it, and remembers that separately
- Dojo Mosaic
    - Fills its dropdowns much sooner on large jobs, and a refresh only reads the trials that changed
    - Tiles are paged 100 at a time and the input table 200
- Dojo trial viewer
    - **Config JSON** now downloads every plot tab, not only the open one, and dropping the file on the page reopens them
    - Versus mode keeps its loaded trials when turned off, so turning it back on is immediate
    - The distribution chart now opens from an icon at the end of each row
    - Plot units are written with exponents, such as kg·m²/s²
- SensAI
    - The Dojo's chat is now a resizable sidebar on the right instead of a floating window
    - A tool call opens to show its whole request and result
- Simulation and visualization
    - Abstract MJCF classes such as `GeomBase` and `SensorBase` can no longer be created directly
    - Sped up the runtime loop: loads, vector magnitudes, signal recording (no extra forward pass on steps it skips) and video frame labels do less work
- Reports and tools
    - Folded long lists of trials in the runtime report, and fixed its doubled rules and its warning for an unfinished job
    - Sped up the Dojo: it starts faster without SensAI in use, and opening a trial or the Mosaic no longer redoes its media and correlation work
    - `mujoco-mojo init` now puts its shell scripts in a `scripts/` folder
    - The docs' copyright year stays current

### Fixed

- Optimization
    - Fixed resuming an optimization: `n_trial` is now the total, a trial a stopped run left running is closed, and the nominal trial's folder is kept
    - Fixed a resumed job losing the time of its earlier runs, and `watch-workdir` rewriting the start time of a job the runner runs itself
    - Fixed an optimization crashing with `database is locked` while the Dojo was reading its study
    - Fixed the time remaining counting only one of each trial's `evals_per_trial` runs, and being too short when a local job's processes sit idle while it chooses candidates
    - Fixed the `cmaes` sampler failing because the `optimize` extra did not install `cmaes`
    - Fixed Monte Carlo and optimization trials being held to real time
    - Fixed the values an optimization chose being saved as uncategorized, without their display name or comment
- Metrics and requirements
    - Requirements and metrics are now checked at the end of a run that records no signals (`signal_manager = None`), where they were skipped
    - Fixed a requirement with `every` below 1 crashing mid-run, it is now refused when added
- Dojo Mosaic
    - Fixed showing an input declared in degrees or percent in radians or as a fraction, and its z-score with it
- Dojo trial viewer
    - Fixed versus lines keeping another plot tab's filters after switching tabs
    - Fixed the distribution tooltip reappearing over the plot
    - Fixed naming recorded units on its axes after a refresh with another display unit system
- Dojo
    - Fixed hiding trials that saved no telemetry from the Mosaic, Monitor, and trial viewer
    - Fixed failing to start on an optimization job that did not save its study
    - Fixed repeatedly losing its connection on large jobs, and not resuming live updates afterward
    - Fixed saving a plot profile or Signal Lab failing when the data folder is behind a symlink
- Simulation and visualization
    - Fixed proximity clearance lines and tracer trails showing black in the browser viewer
    - Fixed a visualization color given as a custom hex code raising `KeyError`
- Reports and tools
    - Fixed the Dojo's plots keeping their old width when fullscreen was toggled
    - Fixed the Dojo logging 404s for lazily loaded scripts in the browser console
    - Fixed the Trendify Script leaving the units out of the axis titles
    - Fixed `watch-workdir` reporting a SLURM job as incomplete before its last trial results had appeared

### Security

- SensAI
    - Fixed any machine that could reach the Dojo being able to chat with SensAI and change its settings

## [2.8.7] - 2026-12-06

### Added

- Added support for [MuJoCo 4.1.0](https://mujoco.readthedocs.io/en/stable/changelog.html#version-4-1-0-december-1-2026)
- Added `mujoco_mojo.utils.post_processing.input_histograms.generate_records`, a [Trendify](https://github.com/Hydrowelder/trendify) record generator that plots each input's draws with its nominal and ideal PDF or PMF, and tables them
    - Takes arguments to choose the inputs, bins, colors, renderer, grid, figure size, and tag prefix
    - Plots a categorical input as a bar for each choice, and gives a discrete input that reaches over 100 integers bars that hold several
    - Warns about what looks wrong, such as a name that matches no input, unless `warn=False`
- Added metrics, numbers measured at the end of a trial with `rm.metric`, with optional units and pass/fail limits
    - Added `mujoco_mojo.utils.post_processing.output_statistics.generate_records`, a Trendify record generator for the correlations, histograms, and pass rates of a job's metrics and requirements, and an optimization's objective score
    - Added `mujoco_mojo.utils.job_table.read_job_table`, which reads a job into a table of its trials' inputs, metrics, and requirements
    - Added a correlation matrix to the Dojo's trial list, where a cell opens a plot of its trials
    - A metric's plot there can overlay fitted curves, with R², where each reaches the limits, and an optional point they pass through
    - Added rules of thumb, a short formula for how inputs work together on each metric and requirement and when trials pass
    - Added an any effect view of the matrix, and a ranking of input pairs or larger groups with maps of their trade-offs
    - Added a met or not met verdict for each requirement, with the trials it takes for the failures you allow, and percentile bounds on each metric, at a probability and confidence you choose, with defaults in the new `[statistics]` settings
    - Post-processing plots all of these too
    - The Dojo's trial page and Reloaded show each metric's value and limits with its requirements, and metrics can be shown in other units
- Added input distributions to the Dojo's trial list, with a histogram and a table of each input's draws
- `mujoco-mojo init` writes `post_process.py` and `post_process.sh` to plot a job's inputs and results with Trendify
- SensAI
    - Added a Stop button to the Dojo's chat, and `sensai stop` to Reloaded
    - Knows which trial is open in the Dojo's trial viewer
    - Reports a job's metrics and which inputs they correlate with
    - Looks up classes and arguments the guides don't cover in the Python API, and writes how-to answers in the style of the docs
- Video labels
    - `VideoRecorder.frame_label` can return a list of labels
    - Labels can be placed by name, such as `top_right`, where labels sharing a name stack, or pinned to a body, site, geom or point with `follow`
    - A followed label can have a leader line to its target, and `keep_in_frame` stops it being cut off
    - Added bold, italic, monospace, letter outlines, border width, rounded corners, line spacing, justification, rotation and opacity
    - Added `VideoRecorder.frame_overlay` to draw anything else on a frame
    - Long lines wrap, with `max_width` to set how wide a label may be
    - Text between dollar signs is drawn as an equation
- Added Trendify Script to the Dojo's export options, a Python function that recreates the open plot as Trendify records
    - The configuration at the bottom of the page has a read-only Trendify (Python) tab with the same function
    - SensAI can write the plot as a Trendify script
    - Added `PlotConfig.to_trendify_script`, which writes it
- Added a Functions pane to Reloaded to change the generator, runtime, and objective, or add and remove the runtime and objective, without a restart
- Added a table of contents to the Dojo, a collapsible sidebar that jumps to a section of the page and links to the docs, and a back to top button
- The Mosaic's trial tiles can be searched, filtered by outcome, requirement, or value, and sorted by a metric or an input
- Added a new foosball example
- Docs updates
    - Documented the `examples` extra
    - Added setting a body's velocity during a run to the Keyframes guide
    - Added a Post-Processing guide, linked from the Running Jobs and Init guides

### Changed

- Video labels
    - The default font is now DejaVu, which has Greek letters and math symbols
    - A label with no position now goes to the `top_left`, and default sizes grow with frames taller than 480 pixels
    - Misspelled label keys are warned about, and a label's box keeps its height whatever its letters
    - Labels draw much faster on large frames
- The berthing and tennis racket examples start from keys in their models instead of setting their start in code
    - Berthing's start poses are keys named `home_<name>`, so Reloaded's key dropdown and a MuJoCo viewer's key picker switch between them
    - The tennis racket's spin is its initial key, `spin`

### Fixed

- SensAI
    - Fixed a model provider's error showing as its raw response
    - Fixed saying no job was loaded when asked about signals with no trial open
- Trials that end early
    - Fixed named values added during a runtime being lost when a requirement ended the trial early or the runtime raised
    - Fixed optimization treating a trial that `terminate_on_pass` ended as failed, and aborting when the nominal trial ended early
    - Fixed distribution tables not being written when every trial ended early or raised
- Video labels
    - Fixed a label off the edge of the frame stopping the run or painting over the picture
    - Fixed transparent text and border colors drawing opaque
- `MojoDataFrame.with_filter_map` and `with_filters` now apply rotations, translations, and other filters that read more than their own column, and skip a filter that is switched off
- Fixed the Dojo's Chat History export showing the Config JSON description
- Fixed Reloaded keeping the old copy of a module that is imported only for its values, such as `US`

### Security

- Security patches

## [2.8.6] - 2026-11-29

### Added

- Added SensAI to Reloaded: the `sensai` command answers questions about using Mojo from the docs
    - Answers show in a pane that swaps with the log (Tab switches), and SensAI remembers the conversation
- SensAI, in the Dojo and in Reloaded
    - Summarizes a long conversation once it fills `sensai.compact_at` of the context window
    - Shows how full the context window is, with a button to summarize the conversation
    - Each `sensai.models` entry can set `context_window`, for a model Mojo cannot look up, such as one served by Ollama
    - Added `sensai.features` to turn off any of SensAI's specialists (docs, job status, signals, plot)
- Added a Reloaded window to Reloaded's Studio viewer, with the terminal's commands and settings, speeds faster than real time, and pausing at a time or step
- Added an Args pane to Reloaded to add, edit, and remove `--arg` and `--kwarg` values without a restart
    - Shows the type each value is read as, and colors its parts by type
    - Added the `arg`, `kwarg`, and `args` commands
- Added a Requirements pane to Reloaded that follows each requirement live and shows its verdict once the run ends
- Added a Values pane to Reloaded, a table per category, with `pin` and `unpin` commands, to hold a named value in place of its draw
- Added `--objective` to `mujoco-mojo reloaded`, which scores every run beside the score before it
- Reloaded suggests the command meant for a typo, and says under the command line when a command fails, whichever pane shows
- The docs examples now ship with Mojo in `mujoco_mojo.examples`, and run offline
    - Added `mujoco-mojo examples list` and `examples run`, which opens an example in Reloaded and logs where its source is
    - Added the `examples` extra, which installs `mink` for the berthing example
- Docs updates
    - Added a tennis racket theorem example guide, with its model to open in MuJoCo Live
    - Added a Custom Signals guide
    - Added a Keyframes guide
- The licenses of the Dojo's bundled JavaScript packages now ship with Mojo (`THIRD_PARTY_LICENSES.md`) and are on the docs' About page
- Added `Mujoco.from_xml`, which reads a model from MJCF text or a file
- Added key states (`JointState`, `FreeBodyState`, `ActuatorState`, `MocapState`), which set a `Key` by naming what it sets instead of by position in `qpos`
    - `Key.initial` starts every run from that key
    - Added a `key` command and key dropdown to Reloaded, which pick the key every run starts from

### Changed

- **Breaking:** A Reloaded command ending in `?` no longer explains it, since questions for `sensai` end that way. Use `explain <cmd>`
- SensAI, in the Dojo and in Reloaded
    - Its settings moved from `dojo.sensai` to their own `sensai` section; old settings files still load
    - The settings panel explains each field of a SensAI model, and shows `sensai.compact_at` as a percentage
    - Updated pydantic-ai to 2.75.0, and added pydantic-ai-harness to the `sensai` extra
- Docs updates
    - Each feature guide is now in a folder of its own, which changes its address on the docs site
- Dojo compresses what it sends, so its pages load faster over a slow connection
- Dojo loads its code editor and the Signal Lab's node editor only when they are first used, so every page loads less
- Settings, saved profiles and labs, and caches moved from `~/.mujoco-mojo` to the platform's standard folders, and existing files are moved there once

### Fixed

- SensAI, in the Dojo and in Reloaded
    - Fixed the Dojo chat losing its routing rules after the first message
- Fixed requirements never being checked in Reloaded; each run's results now show in the log and are recorded with the trial
- Fixed Reloaded not saving the named values a runtime adds
- Fixed `Body.set_initial_velocity` spinning a rotated body about the wrong axis, and crashing on a body without a free joint
- Fixed unit system conversions
    - `with_unit_system` turned an angle in degrees into radians, which the Dojo's display unit system did too
    - The Dojo's display unit system labeled a converted custom signal with the unit it was recorded in
- Fixed links in Reloaded's log being hard to ctrl+click

## [2.8.5] - 2026-11-24

### Changed

- Turned contacts back on in the berthing example, with the arm's own parts kept from colliding with each other

### Fixed

- Fixed the browser viewer being reported as unavailable with MuJoCo 4.0.1

## [2.8.4] - 2026-11-22

### Added

- Added a `description` to `ColumnMetadata`, which the built-in signals fill in, to tell apart columns with similar names
- The Dojo's signal selectors show a signal's description when you hover it, and the Signal Lab's Signal In node shows it
- SensAI can now look up a job's input distributions and what each trial drew, and compare the trials that drew an input far from its mean
- The signal lists' search box can now switch between a regular expression and plain text, and search signal descriptions too
- Added `reloaded.studio` settings for which panels Studio shows when it opens
- Added `Proximity.active`, which switches a pair off so it is no longer measured, drawn or logged
- Added `VideoRecorder.unregister_from_rm`, which takes a recorder back out of the runtime manager
- Added `Joint.qpos_address` and `Joint.dof_address`, which say where a joint is in `qpos` and `qvel`
- Added Proximity, Video Recording and Equality Constraints guides, and a berthing example guide with its model to open in MuJoCo Live

### Changed

- **Breaking:** `VideoRecorder`'s `fps` is now `frame_rate`, which is frames per unit of simulation time, since a unit of time is not always a second
- SensAI's signal search now also matches the descriptions of signals

### Deprecated

- Setting an attribute MuJoCo has deprecated (`Light.directional`, `Size.njmax`, `Size.nconmax`, `Size.nstack`, `Statistic.meaninertia`, `Compiler.settotalmass`) now gives a `DeprecationWarning`, and logs it

### Fixed

- Fixed SensAI showing a reply the model cut off as if it were whole, with no error
- Fixed SensAI chats going out of step between browser tabs: a question asked in one tab is now in the others, and what you ask in a second tab knows what you asked in the first
- Fixed Reloaded's log pane not showing what the first model generation logged
- Fixed a `VideoRecorder` with a `recording_trigger` that turns on late starting with a burst of near-identical frames
- Fixed a `CONVEX_HULL` `Proximity` logging and drawing nearest points of zero when the two volumes are further apart than `dist_max`

## [2.8.3] - 2026-11-17

### Added

- Added a MojoDataFrame guide, which links to the API reference, where `MojoDataFrame` and its loaders are now documented
- Added `select_requirement` to the `.mojo` namespace of a `MojoDataFrame`
- SensAI can now answer questions about the settings
- Updated the Dojo guides for the Monitor's errors and timeline, and added guides for Trial Details, the Signal Lab, SensAI, and Morph

### Changed

- The guides now link the classes, methods and commands they name to the API and command line references
- The Dojo now ships with the Roboto font, so it looks the same on every machine

### Removed

- **Breaking:** `MojoDataFrame.from_metadata` is gone. Use `MojoDataFrame.read_parquet(path, n_rows=0)`, which reads the same frame with no rows

### Fixed

- Fixed the Monitor's trials per minute, time remaining, and ETA for SLURM jobs, which assumed one trial ran at a time
- Fixed the Monitor's trial timeline showing a finished trial as running only while it was still going
- Fixed versus mode not drawing the other trials' lines after pressing Apply
- Fixed a console error each time the Shapes Editor closed
- Fixed the boxes and springs docs example failing with "clean_workdir and resume are mutually exclusive"

## [2.8.1] - 2026-11-09

### Added

- Each `dojo.sensai.models` entry now has its own `base_url`, so a model can go through a gateway or proxy
- SensAI's Anthropic provider now accepts `ANTHROPIC_AUTH_TOKEN` when `ANTHROPIC_API_KEY` is not set

### Changed

- The What's Changed window now falls back to a saved or bundled changelog when GitHub can't be reached

### Removed

- **Breaking:** `dojo.sensai.base_url` is gone. Set `base_url` on each Ollama model in `dojo.sensai.models` instead

## [2.8.0] - 2026-11-08

### Added

- Added support for [MuJoCo 4.0.0](https://mujoco.readthedocs.io/en/stable/changelog.html#version-4-0-0-november-6-2026)
- `reloaded` now shows your model in MuJoCo Studio, either in its own window (`-ui studio`) or in a web browser (`-ui web`), which also works over SSH. The classic viewer is still there as `-ui opengl`
- `reloaded` now has a new terminal screen, with a status bar, a log you can copy from, and new `pause`, `step`, `speed` , and `explain` commands
- The job status and runtime report now list the `--arg` and `--kwarg` values a job ran with
- Added MuJoCo Mojo documentation to the distribution
- Added `mujoco-mojo docs build`, `docs serve` and `docs list` to build the documentation site for your installed version, browse it locally and see which are built (similar to `cargo doc`)
- SensAI
    - Added a new guide agent for explaining how to user MuJoCo Mojo
    - Expanded tools for job status querying
    - Now includes tabs for multiple chats
    - Each reply lists the tool calls that produced it, live while it works and under the reply afterward
    - Can now show other trials in versus mode, such as the ones that failed a requirement
    - Added the `dojo.sensai.max_requests` and `dojo.sensai.max_versus_trials` settings

### Changed

- `reloaded` now opens the browser viewer by default when your MuJoCo build can serve it, and the classic OpenGL viewer when it cannot
- Updated `Inertial.from_random` to use `stochas` transations instead of the more complex hand-rolled random draw method

### Removed

- **Breaking:** The `viser` and `mjviser` viewers are gone. A settings file that still names one now opens the browser viewer
- **Breaking:** The `reloaded` install extra is gone, because everything it installed is now included with Mojo

### Fixed

- Fixed a GLFW "context in use" warning, and a possible crash, when a run that recorded video finished
- SensAI
    - Fixed bugs when using SensAI to edit plot configs
- Fixed `Visual(rgba=VisualRGBA(...))` raising a `TypeError`

## [2.7.1] - 2026-10-26

### Added

- Added support for [MuJoCo 3.17.0](https://mujoco.readthedocs.io/en/stable/changelog.html#version-3-17-0-october-22-2026)
- Added `ColumnMetadata.enumeration_map` and `ColumnMetadata.from_enum()` to label integer-coded signals
- Added `df.mojo.convert_enums()` to swap those codes for their labels
- The Dojo plots labeled signals on a right-hand axis named by their labels, and shows the label in the tooltip

### Changed

- Proximity types, requirement results (`PASS`/`FAIL`), and `insidesite` sensors are now labeled
- `watch-workdir` now starts a SLURM job's clock when its first trial begins, not when the wizard started
- Declining to submit in the SLURM wizard now also prints the `watch-workdir` command

### Security

- Security patches

## [2.7.0] - 2026-10-18

### Added

- Added support for [MuJoCo 3.16.0](https://mujoco.readthedocs.io/en/stable/changelog.html#version-3-16-0-october-14-2026)
- Added `--padding` to `run single`, so SLURM workers name trial folders like the rest of the job (`trial_007`, not `trial_7`)
- Added `MojoRunner.submit_slurm` and `SlurmConfig` to submit a SLURM job from Python without prompts; the wizard now uses them
- Added `mujoco-mojo run watch-workdir` (also offered by the SLURM wizard), which keeps a job's `job_status.json` and runtime report current and exits when every trial is done

### Changed

- **Breaking:** `--arg` and `--kwarg` replace `--gen-arg`, `--gen-kwarg`, `--run-arg`, and `--run-kwarg`. They go to the generator, runtime, and objective, and each function gets only the keywords it accepts
- **Breaking:** `MojoRunner` takes `args` and `kwargs` instead of the four `gen_`/`run_` arguments
- The project settings file is now found by searching parent directories, like uv, so it applies from subdirectories
- The SLURM wizard prints the settings files it read and the lines it adds to the submission script
- SLURM submissions now save the job id in `job_status.json`
- `WorldBody` now raises if given `freejoints`, which MuJoCo rejects in the world body
- Change static type checking to use `ty`

### Fixed

- Fixed asset bundling ignoring the compiler's `meshdir`, `texturedir`, `assetdir`, and `strippath`, and crashing when one was a `DepPath`
- Command-line `true` and `false` now parse as bools (lowercase `false` used to be a truthy string)
- Fixed SLURM memory sizes with decimals (`123.4G` was read as 123 MB)
- Fixed SLURM `days-hours` time limits (`1-12` was read as 1 day and 12 minutes)

## [2.6.15] - 2026-10-13

### Changed

- The Dojo no longer needs the Cairo system library (`libcairo`) to start. Without it, the raster favicons used by Safari, iOS, and bookmarks are skipped with a warning
- Lowered the minimum `tomlkit` version to 0.15.0

### Fixed

- Fixed `ModelProvider.env_var_name`, and with it the settings schema written whenever settings are saved, raising when the optional `pydantic-ai` package isn't installed

### Security

- Security patches

## [2.6.14] - 2026-10-06

### Added

- Added support for [MuJoCo 3.15.0](https://mujoco.readthedocs.io/en/stable/changelog.html#version-3-15-0-october-5-2026)
- Added `cg_x`, `cg_y`, and `cg_z` to `Inertial`, and `x`, `y`, and `z` to `Pos`

### Changed

- **Breaking:** `read_column_metadata()` is now `MojoDataFrame.read_column_metadata()`
- The `time` column is now tagged with the `scalar` `transform_type`, like the other built-in signals
- Added missing return type annotations across the package, so `get_logger` now returns a `logging.Logger` instead of an unknown type

### Security

- Security patches

## [2.6.13] - 2026-09-30

### Added

- Added support for [MuJoCo 3.14.0](https://mujoco.readthedocs.io/en/stable/changelog.html#version-3-14-0-september-22-2026)
    - Added the `ipc` flag to `<option><flag>`

### Fixed

- `reloaded`'s `workdir/stochas` directory is now cleared before each reload's regeneration - it previously only overwrote files for the distributions that still existed, so a dropped distribution category/type, or a reload producing no distributions at all, could leave stale CSV tables or a stale `dists.json` behind

## [2.6.12] - 2026-09-29

### Added

- Added `Light.set_active()`/`enable()`/`disable()`/`is_active()`, matching the existing pattern on `EqualityBase`
- Added `Body.rt_qvel()`: the free joint's raw `mjData.qvel` slice, for the cases where MuJoCo's own (lin, ang) / mixed-frame convention is wanted instead of `rt_spatial_vel`'s
- Added a "What's Changed" button to the Dojo footer showing the installed version, with a modal listing the live changelog, a pulsing badge when a newer release is available, and a setting to auto-open it on updates

### Fixed

- `EqualityBase.set_active()` now updates the tracked `active` field, not just the live `mjData.eq_active` - it previously went stale after a runtime toggle, so saving the model back to XML wrote the wrong value
- Fixed Dojo requiring `pydantic-ai` (the `sensai` extra) to start at all; SensAI is now an optional feature that disables itself with a warning when it isn't installed

## [2.6.11] - 2026-09-20

### Added

- Added `transform_type` (`point`/`vector`/`quaternion`/`scalar`) metadata to built-in signals. `scalar` marks a frame-independent value, and a group tagged `scalar` is left untouched by `change_frame()` and is not offered for rotation in the Dojo (for example three independent angles named `:x/:y/:z`) (#94)
- Added `change_frame()`, which translates positions, rotates vectors, and composes quaternions according to their `transform_type` (#92, #94)
- Added `ColumnMetadata`, a typed model for signal metadata. The metadata helpers now return it instead of dicts (combine them with `|`), while `request(metadata=...)` still accepts dicts
- Added metadata fields (unit, dimension, quantity, transform type) to the Lab's Signal Out node
- Added `Column`, a model of a telemetry column's name parts and metadata. A name part containing `/` or `:` now raises (#97)
- Added `PoseQuat.from_row(row, "Sites/A")`, `df.mojo.pose_at()`, and `df.mojo.pose_arrays()` to read a pose from telemetry (#95)
- Added `df.mojo.select(*columns)` and `df.mojo.columns` for selecting by `Column` (#97)
- Added a Column Manifest export to the Mosaic export menu

### Changed

- **Breaking:** `SignalManager.post(value, column)` and `track(getter, column)` now take a `Column` in place of `category`, `subgroups`, `attr`, and `metadata`. Build the `Column` once, since `post` runs every timestep (#97)
- `RotationFilter` now raises on a missing quaternion column or a zero/NaN quaternion, instead of returning unrotated data or NaN (#93)
- Dojo reference frames are now an orientation and an origin, chosen with two dropdowns, so positions are translated as well as rotated. Saved profiles using the old single-signal frame are no longer accepted (#92)
- The typed selectors (`select_body`, ...) now match names literally and include an object's scalar channels (#97)

### Removed

- Removed `with_rotation` in favor of `change_frame`, which rotated every vector-shaped column, including positions, without translating them (#92)

### Fixed

- Fixed the return type annotation of `rotatable_columns` (#96)

### Security

- Security patches

## [2.6.10] - 2026-09-11

### Added

- Added a new option for the rotation filter that will also perform a reference frame translation after the rotation
- Added support for skipping the rotation entirely in the rotation filter, for a pure translation (leave the quaternion column unset and only set the origin column)
- Added a standalone Translation filter (adds or subtracts another position column) for use outside the rotation filter, e.g. computing a displacement between two points; the rotation filter now uses the same math internally for its own translation option

## [2.6.9] - 2026-09-10

### Added

- Added support for [MuJoCo 3.13.0](https://mujoco.readthedocs.io/en/stable/changelog.html#version-3-13-0-september-8-2026)
- Added changelog

### Security

- Fixed transitive dependency issue warned by Dependabot

## [2.6.8] - 2026-09-09

### Added

- Added a new example for the user guide based on my thesis research
- Dojo Updates:
    - Added SensAI feature, which adds a chatbot to Dojo
        - This feature is still considered experimental
    - Added a system to allow multiple plots to be open at once via tabs, like in the Lab
    - Added a settings editor and upgraded folder-like elements to use a folder navigation system
- Settings Updates:
    - Updated to add lots of new CLI settings
    - Settings now allow for project-specific settings

### Changed

- Dojo Updates:
    - Lots of style improvements and deep integration with tooltip helpers
    - Reworked Dojo to use a better color system (mainly helpful for development)
- Settings Updates:
    - Replaced the original Slurm overrides JSON file
    - Project settings now take priority over Global settings
- Updated the `Frame` class so it is actually useful
- Significant improvement to cold start time

### Removed

- Removed many obsolete dependencies
    - Fixed Dependabot warnings

### Fixed

- Fixed asset bundling to use a folder structure, preventing files with the same name from being overwritten
    - Added an option to symlink instead of copy on POSIX systems
- Fixes for reloaded recording telemetry

## [2.6.7] - 2026-08-26

### Added

- Partial compatibility with MuJoCo v3.12.0
    - Added Orientation and PID actuators
    - Removed VND texture support
    - Updated DCMotor definition

### Changed

- Updated defaults
- Updated developer MJCF schema checking tool to use the new schema published by MuJoCo developers

### Fixed

- Fixed mesh builtins
- Typing fixes and missing attrs

## [2.6.6] - 2026-08-11

### Fixed

- Fixed lost unit system

### Security

- Fixed Dependabot warnings

## [2.6.3] - 2026-07-26

### Added

- Added an option to quickly relaunch Reloaded in case the viewer crashes
- Added more flexibility to the Slurm submission script to allow users to define global and per-job overrides using settings and/or a JSON file

### Changed

- Cached Tracer's per-segment `LineConfig` objects instead of rebuilding the whole trail on every render call

### Fixed

- Fixed a bug with face-to-face proximity not clipping to zero
- Fixes for macOS unit tests

## [2.6.0] - 2026-07-03

### Added

- Added requirements feature allowing for automatic run analysis to alert users to specification failures
    - Allows for latching to prevent re-evaluation when it doesn't matter
- Added pinned trials option in Dojo
- Added downsampling, bulk unit conversions, and metadata display to Dojo
- Added model unit system feature
    - Telemetry signals now have a metadata option to include extra information about each column
    - Includes info for dimensional analysis and automatic unit conversion
    - Dojo now shows units (if known) and automatically hints a unit conversion in the quick filter if it's known
- Loads can now have their lengths and widths scaled independently for force and torque

### Changed

- Moved rotation feature calculations from `DataFrame` to `RotationFilter`

### Fixed

- Fixed a bug where `reset_rng` worked backwards

## [2.5.7] - 2026-06-26

### Added

- Added Coulomb joint friction
- Added new requests for actuators and joints

### Changed

- Model config name is no longer required. It will not be written by default.
- Renamed `ActuatorLoad` to `ActuatorControl`
- MP4 and WebM videos are now streamed to disk rather than saved in the frame buffer, which saves memory
- Ensured FFmpeg is installed for CI

### Fixed

- Fixed a bug where the `SignalManager` buffer did not flush due to a Windows file lock
    - `SignalManager` now writes partial Parquet files (up to 8 MB/user defined)
    - When `close()` is called (such as when a runtime manager context closes), the partials are read back in and stitched together

## [2.5.6] - 2026-06-24

### Changed

- Improved labeling for video recording
- Updated test to use EGL mode for rendering during tests

### Removed

- Removed ballscrew. Added loads to `__all__`

### Fixed

- Added missing `__init__` imports

## [2.4.5] - 2026-06-23

### Added

- Added tracer mode so you can see how a site/traceable type moves through the sim
- Added `RuntimeManager` and `SignalManager` context managers system
    - Updated docs to reflect this
- Added actuator loads

### Changed

- Now writing stochas folder in Reloaded too

### Fixed

- Fixed a bug where a missing signal manager just raised an error

## [2.4.4] - 2026-06-21

### Added

- Added caching for proximities within a single timestep
- Added a developer tool to periodically check the official XML reference documentation to compare against the `mjcf` module objects. Caught a bunch of errors right off the bat.
- Added a check to warn the user if the video recorder requests a higher resolution than the offscreen renderer is configured for

### Fixed

- Fixes for when named values are lists instead of single values
- Fixed a Windows bug where running `dojo.sh` prevented workdir cleanup on a rerun
- Added additional checks to make sure XML attributes are always present. Fixed missing `Joint` and other classes missing attributes list

## [2.4.3] - 2026-06-16

### Added

- Added a distribution viewer to see where a given trial's named values fit within the distribution
    - Now reports the stochas distributions in the workdir along with the categorical tables for report generation

### Fixed

- Fixed missing `AnyDist`

## [2.4.1] - 2026-06-14

### Added

- Added warning when proximity calculations are being discarded (potentially by accident, as the calculation is expensive)
- `Inertial` now has an option to avoid resetting the RNG

### Changed

- Updates for Reloaded to allow early termination, printing Dojo, and better dark mode for viser

### Fixed

- Slurm submission fixes and added throttle argument

## [2.3.10] - 2026-06-13

### Added

- Added plot resizing handle
- Added schema validation, better marker behavior, and better shape/note editing
- Added new filters: `First`, `Last`, `Sort`, and `Reverse`
- Added the rotation filter as an option in the signal Lab

### Changed

- Dojo no longer writes to the job status file

### Fixed

- Fixed bugs where rotations didn't work

## [2.3.9] - 2026-06-12

### Added

- Added JSON logging for each trial
- Added logs section in trial viewer

## [2.3.8] - 2026-06-12

### Added

- Added UUID to prevent Dojo from hanging on to old job status files
- Added a command to allow tracking a single float easily
- Added triangle inequality check to `Inertial`

### Changed

- Upgraded `VideoRecorder` to allow for different playback speeds, recording triggers, frame labels, and max frames
    - Now closes the MuJoCo Renderer when the `RuntimeManager` context manager closes
- Updated images on the docs site. Added a new section to README

### Fixed

- Prevented unpicklable parameters from being serialized when leaving multiprocessing
- Fixed the `select_attribute()` method so that it actually selects attributes

## [2.3.7] - 2026-06-09

### Added

- Added matrix rain and new logo print

### Fixed

- Bug fix for dynamically reloading imported packages

## [2.3.6] - 2026-06-07

### Added

- Added new statistics filter (min, max, mean, etc.)

### Changed

- Updated Reloaded to work more like the regular runner to prevent drift

### Fixed

- Rewrote the Signal Lab's dirty-state and undo system to fix bugs where unsaved-change detection was wrong or stuck

## [2.3.5] - 2026-06-03

### Added

- Added request options for contact forces
- Added Pose Context to allow elements to be added anywhere in the kinematic tree. Now also supports friction forces/torques

## [2.3.4] - 2026-06-01

### Fixed

- Fixed paths for Windows

## [2.3.3] - 2026-05-31

### Added

- Added visualization configuration and fixed some load bugs

### Changed

- Converted to `MjState` for `MjModel` and `MjData`
- Updated to use `UserData` class in loads instead of hodgepoged callable args

## [2.3.2] - 2026-05-30

### Added

- Added tabs to Lab so you can edit multiple labs at a time
- Added ability to save a lab as a template to be used later as a single node
    - Allows complex filters to be reused in different scenarios and single units of complex groups to be tested more easily

## [2.3.1] - 2026-05-29

### Added

- Added settings that are saved to `~/.mujoco-mojo/settings.toml`
- Added an animation viewer to Dojo
    - Shows frame markers on plot
    - Includes playback speed options
- Added trial status to trial viewer
- Added `watchfiles` to enable auto-refreshing on file saves in Reloaded

## [2.3.0] - 2026-05-24

### Added

- Added a basic signal editor called Lab to Dojo
    - This new feature allows you to create custom signals **after** a run has completed
    - Uses a graph system to connect filters and signals together
    - Allows plotting of the new signal (note that these are in-memory only, not persisted to the DataFrame)
    - Includes auto-arrange and fit view
- Can now integrate or differentiate with respect to a signal rather than just Riemann integration
- Added option to apply filters to the X-axis
- Added polar chart option in trial viewer
- Added fullscreen button to all Dojo pages

### Changed

- Fixed double click, added Plotly notifications, improved shape editor with color selector, added better keyboard shortcuts, and improved profile saving (validation, session sharing, directories)

### Fixed

- Fixed DataFrame namespace so you can chain methods without losing type hints

## [2.2.3] - 2026-05-20

### Added

- Added an `init` command to start fresh projects
- Updated docs to include an API reference

### Changed

- Now renumbering trial numbers on a trial expansion

## [2.2.2] - 2026-05-19

### Added

- Added profile saving for configurations that users like and want to persist between sessions
- Added a notification history and more toast messages

### Changed

- Unapplied changes are stored in a draft state
- Refactored Dojo to use TypeScript, a semantic CSS design system, and template partials

## [2.2.1] - 2026-05-17

### Added

- Added the ability to create custom meshes using `trimesh`. Also added constructors for frustums and boxes

## [2.2.0] - 2026-05-10

### Added

- Added a new proximity system to determine minimum distance between geometries
    - Also supports concave hulls (not used for contacts)
- Added support for proximity visualization in Reloaded

### Changed

- Significant performance improvement for `SignalManager`
    - Switched to a contiguous memory buffer for signal recording and cached column names to avoid string composition on every loop
    - Dropped support for Pydantic models in recording to increase speed

### Fixed

- Fixes for thread safety

## [2.1.1] - 2026-05-02

### Added

- Added Hatch as a dev dependency
- Added support for Python 3.14 and MuJoCo v3.8.0

## [2.1.0] - 2026-05-02

### Added

- Added a new DataFrame wrapper for supercharged data analysis
    - Works as a namespace with Polars, allowing for Mojo methods while avoiding having to cast back to a `MojoFrame` every time
- Added a `UnitFilter`, which allows users to easily switch column units
- Added Savitzky-Golay (savgol) filter

### Changed

- Simplified `MojoFrame` so it includes the method to create a new instance from itself

## [2.0.4] - 2026-05-01

### Added

- Completed the tennis racket theorem example
- Added a method to walk through bodies recursively

### Changed

- Refined nomenclature
- Fully renamed `ResultManager` to `SignalManager` to prevent confusion with `RuntimeManager`
- Assets will only copy when changed

### Fixed

- Fixes to the `rt_inertia_world` method

## [2.0.3] - 2026-04-29

### Added

- Added the ability to run a Reloaded session from a model config file

### Changed

- Handoff data is serialized using the new `mojo.UserData` class

## [2.0.1] - 2026-04-20

### Added

- Support for new stochas distributions

## [2.0.0] - 2026-04-19

### Added

- Added optimization toolkit
- Added user guide and new arguments for optimizer
- Added the ability to view `optuna-dashboard` inside Dojo

### Changed

- Additional stability for thread-safe operations

## [1.7.6] - 2026-04-17

### Added

- Added a method to create an orientation from a rotation object
- Updated to match MuJoCo v3.7.0 and updated dependency
    - Added DCMotor to actuator class
    - Added support for DCMotor

### Changed

- Switched to using Parquet instead of DuckDB for signal outputs

## [1.7.5] - 2026-04-16

### Added

- Added resolution download options for plots
- Built basic line editor dropdown

## [1.7.4] - 2026-04-13

### Added

- Added a chip to Dojo to indicate whether a live connection is present
- Added new matrix types and improved the initial velocity setter

### Changed

- Converted `Mesh` to a discriminated union type

## [1.7.2] - 2026-04-12

### Added

- Added user guides on how to use MuJoCo Mojo to the docs

### Fixed

- Fixed asset links to be relative instead of absolute

## [1.7.1] - 2026-04-11

### Added

- Added load arrows to the `mjviser` viewer
    - _Note: They appear to be centered at the wrong location due to the world origin being misplaced._
- Force and torque arrows now appear in the OpenGL viewer (same as when rendering a video)
- Added playback speed options to Reloaded
    - Incorporated runtime into Reloaded. Users can now playback generation and runtime in the viewer
- Added option to use `MjViewer` for the web viewer (in case X11 is unavailable)

## [1.7.0] - 2026-04-10

### Added

- Added `mujoco-mojo reloaded`, allowing you to run a script that automatically reloads a view of your model while you edit
- Added ability to change the reference frame for valid quaternions in Dojo

### Changed

- Defaults to returning a quaternion instead of a full rotation matrix

## [1.6.0] - 2026-04-08

### Added

- Dojo updates:
    - Added password protection option for the site as well as an error page
- Added toggle option for equalities to allow simple runtime modification
- Added Geom output options

### Changed

- Dojo updates:
    - Added polish to shapes by showing the active mode on the button, adding a cancel button, and adding a label option

## [1.5.0] - 2026-04-05

### Added

- Added a shape and annotation configurer to Dojo
- Added undo/redo feature to Dojo trial viewer
- Added unit tests
- Added coordinate system tools expanding both `Pose` and `Orientations`

### Changed

- Improved formatting and highlighting of errors in JSON
- Static typing no longer requires as many `np.asarray` checks

## [1.3.5] - 2026-04-03

### Added

- Added a system for outputting simulation data
- Added a new system for using custom forcing functions without needing to edit MuJoCo buffers
- Added support for a new video recording feature
- Added helper methods for generating custom inertia from random draws, addition, and subtraction
- Added a method to set the initial velocity condition of bodies
- Added a method to get the runtime center of mass of multiple bodies
- Added a method to use defined cameras as "recorders" at runtime
- New dashboard features:
    - Renamed dashboard to `Dojo`
    - `Mosaic`: Plot result data in an interactive viewer
    - Added ability to add filters or plot against many trials at once
    - Added buttons for easier customization
    - Uses a JSON format as the source of truth for simple saving and detailed editing
    - Plot views can be shared with other users via a web URL
    - Mobile support
    - Keyboard shortcuts for easier navigation
    - Confetti!
- Added color utilities
- Added ability to submit jobs with Slurm

### Changed

- Updated to new stochas package
- Theming updates to dashboard
- Dashboard performance improvements

### Fixed

- Fixed logging on Windows

## [1.1.0] - 2026-03-03

### Added

- Added a basic dashboard to monitor job execution status
- Added a system to perform Monte Carlo studies with parallel execution support
- Added a run summary file that can be used as a lightweight alternative to the dashboard
- Added a method to decompose a mesh into multiple meshes, allowing non-convex volumes to be used
- Added option to run specific trial numbers
- Added dependency asset handling via `DepPath`
    - Dependency assets now have an option to remap their location to a shared asset folder
    - Allows multiple trials to pull from the same dependency location to save storage space while keeping the workdir portable
- Added `mjtObj` attribute to named classes

### Changed

- Updated CLI to use `typer`
- Raised exceptions now include tracebacks

### Fixed

- Fixed XML generation so tuples export correctly
- Fixed `resume` functionality (previously the registry was overwritten with only finished runs, omitting runs lacking a status file)
- Fixed local time zone conversion differences between Windows and Linux handling
    - Dashboard and reports now use time zone abbreviations
- Fixed job status updating and querying

## [1.0.0] - 2026-02-04

### Added

- Initial release of `mujoco-mojo` with support for nearly the full MJCF definition
- Generates XML files using Pydantic classes for type safety
- Serialized XML is compact because default values are ignored (relying on MuJoCo default behavior)
- Documented objects to describe how MuJoCo interprets them

[Unreleased]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.9.0...HEAD
[2.9.0]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.8.7...v2.9.0
[2.8.7]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.8.6...v2.8.7
[2.8.6]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.8.5...v2.8.6
[2.8.5]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.8.4...v2.8.5
[2.8.4]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.8.3...v2.8.4
[2.8.3]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.8.1...v2.8.3
[2.8.1]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.8.0...v2.8.1
[2.8.0]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.7.1...v2.8.0
[2.7.1]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.7.0...v2.7.1
[2.7.0]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.6.15...v2.7.0
[2.6.15]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.6.14...v2.6.15
[2.6.14]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.6.13...v2.6.14
[2.6.13]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.6.12...v2.6.13
[2.6.12]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.6.11...v2.6.12
[2.6.11]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.6.10...v2.6.11
[2.6.10]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.6.9...v2.6.10
[2.6.9]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.6.8...v2.6.9
[2.6.8]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.6.7...v2.6.8
[2.6.7]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.6.6...v2.6.7
[2.6.6]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.6.3...v2.6.6
[2.6.3]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.6.0...v2.6.3
[2.6.0]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.5.7...v2.6.0
[2.5.7]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.5.6...v2.5.7
[2.5.6]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.4.5...v2.5.6
[2.4.5]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.4.4...v2.4.5
[2.4.4]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.4.3...v2.4.4
[2.4.3]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.4.1...v2.4.3
[2.4.1]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.3.10...v2.4.1
[2.3.10]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.3.9...v2.3.10
[2.3.9]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.3.8...v2.3.9
[2.3.8]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.3.7...v2.3.8
[2.3.7]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.3.6...v2.3.7
[2.3.6]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.3.5...v2.3.6
[2.3.5]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.3.4...v2.3.5
[2.3.4]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.3.3...v2.3.4
[2.3.3]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.3.2...v2.3.3
[2.3.2]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.3.1...v2.3.2
[2.3.1]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.3.0...v2.3.1
[2.3.0]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.2.3...v2.3.0
[2.2.3]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.2.2...v2.2.3
[2.2.2]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.2.1...v2.2.2
[2.2.1]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.2.0...v2.2.1
[2.2.0]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.1.1...v2.2.0
[2.1.1]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.1.0...v2.1.1
[2.1.0]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.0.4...v2.1.0
[2.0.4]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.0.3...v2.0.4
[2.0.3]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.0.1...v2.0.3
[2.0.1]: https://github.com/Hydrowelder/mujoco-mojo/compare/v2.0.0...v2.0.1
[2.0.0]: https://github.com/Hydrowelder/mujoco-mojo/compare/v1.7.6...v2.0.0
[1.7.6]: https://github.com/Hydrowelder/mujoco-mojo/compare/v1.7.5...v1.7.6
[1.7.5]: https://github.com/Hydrowelder/mujoco-mojo/compare/v1.7.4...v1.7.5
[1.7.4]: https://github.com/Hydrowelder/mujoco-mojo/compare/v1.7.2...v1.7.4
[1.7.2]: https://github.com/Hydrowelder/mujoco-mojo/compare/v1.7.1...v1.7.2
[1.7.1]: https://github.com/Hydrowelder/mujoco-mojo/compare/v1.7.0...v1.7.1
[1.7.0]: https://github.com/Hydrowelder/mujoco-mojo/compare/v1.6.0...v1.7.0
[1.6.0]: https://github.com/Hydrowelder/mujoco-mojo/compare/v1.5.0...v1.6.0
[1.5.0]: https://github.com/Hydrowelder/mujoco-mojo/compare/v1.3.5...v1.5.0
[1.3.5]: https://github.com/Hydrowelder/mujoco-mojo/compare/v1.1.0...v1.3.5
[1.1.0]: https://github.com/Hydrowelder/mujoco-mojo/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/Hydrowelder/mujoco-mojo/releases/tag/v1.0.0
