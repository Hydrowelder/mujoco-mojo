<!--
SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>

SPDX-License-Identifier: Apache-2.0
-->

# SensAI

!!! abstract

    **SensAI** is an optional assistant that answers in plain language, using a language model that you choose and provide a key for. It works in two places:

    - **The Dojo:** the [SensAI chat](../dojo/sensai.md) on every page answers questions about your job and its trials, changes your plot, compares trials in [versus mode](../dojo/mosaic.md#versus-mode), and explains how to use Mojo.
    - **Reloaded:** the [`sensai` command](../reloaded/reloaded.md#asking-sensai) answers how to use Mojo from the docs, in a pane that swaps with the log, and follows on from your last few questions.

    SensAI is still **experimental**. It is an AI assistant and can make mistakes, so please verify its answers and any changes it makes before relying on them. It is not a code assistant: it reads the Mojo docs, the docstrings of Mojo's Python API and, in the Dojo, the job and plot you have open, but never your project's code. Nothing is sent anywhere until you turn it on.

    Where the guides do not cover something, such as an argument of a model element, SensAI looks it up in the Python API of the version of Mojo you have installed.

    Other assistants, such as Claude Code, can [use SensAI's docs and job tools](#using-it-from-another-assistant) too.

---

## Setting it up

SensAI needs the `sensai` extra, and a model.

**1. Install the extra.**

``` bash linenums="0"
uv add "mujoco-mojo[sensai]"      # or: pip install "mujoco-mojo[sensai]"
```

**2. Turn it on and name a model.** The easiest way is the Dojo's [settings panel](../dojo/dojo.md#settings) (the gear in its toolbar): open **SensAI**, switch **Enabled** on and add an entry under **Models**. You can also set it in your global settings file (`~/.config/mujoco-mojo/settings.toml` on Linux):

``` toml
[sensai]
enabled = true
models = [
    { provider = "Google", model_name = "gemini-3.5-flash-lite" },
]
```

!!! info "Settings under `[dojo.sensai]`"

    SensAI's settings used to be under `[dojo.sensai]`. A settings file or environment variable that still uses that name is read as before, and Mojo moves the table to `[sensai]` the next time it saves the file.

**3. Give the provider your key** in the environment variable that provider reads. The best place for it is a `.env` file in your project, which Mojo reads for you every time it starts:

``` bash linenums="0"
# .env
GOOGLE_API_KEY="..."
```

Then start the Dojo or [Reloaded](../reloaded/reloaded.md) as usual. Both read the same settings and key:

``` bash linenums="0"
mujoco-mojo dojo ./mojo-models
```

Mojo looks for the `.env` from where it is installed and upward, not from the folder you run the command in, so it finds the one in the project that holds your virtual environment. If Mojo is installed somewhere else, such as a tool install, put the file in a folder above that install, or set the variable in your shell instead. Add `.env` to your `.gitignore`, so the key is never committed.

To use a key for one session only, set it in your shell before you start the Dojo or Reloaded. A variable set in the shell takes priority over the `.env`:

``` bash linenums="0"
export GOOGLE_API_KEY="..."
mujoco-mojo dojo ./mojo-models
```

SensAI reads the key from the environment and never stores it in the settings file.

### Choosing models

`models` is a list, and the order matters: SensAI tries the first entry, and **falls back** to the next when a model cannot answer, for example when you hit a free tier's rate limit. Each entry has:

| Field            | Meaning                                                                                                                                                                      |
| :--------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `provider`       | Who serves the model. One of the providers below.                                                                                                                            |
| `model_name`     | That provider's own name for the model, such as `gemini-3.5-flash-lite`.                                                                                                     |
| `base_url`       | Optional. Send this entry's requests to this address instead of the provider's usual one, for example a gateway or a proxy. Ollama needs one.                                |
| `context_window` | Optional. This model's context window in tokens, for a model whose window Mojo cannot look up, such as most served by Ollama. See [long conversations](#long-conversations). |

The Provider menu in the settings panel shows the variable for each choice.

???+ example "Example: A local model with Ollama, and a cloud model as a backup"

    Ollama has no default address, so give each Ollama entry its own `base_url`, and the context window it serves the model with:

    ``` toml
    [sensai]
    enabled = true
    models = [
        { provider = "Ollama", model_name = "llama3.1", base_url = "http://localhost:11434/v1", context_window = 8192 },
        { provider = "Google", model_name = "gemini-3.5-flash-lite" },
    ]
    ```

???+ info "Anthropic with a bearer token"

    Anthropic is usually reached with `ANTHROPIC_API_KEY`. If your organization uses a gateway that expects a bearer token, set `ANTHROPIC_AUTH_TOKEN` instead, and SensAI sends it as an `Authorization: Bearer` header. When both are set, the key is used. Put the gateway's address in the entry's `base_url`, or in `ANTHROPIC_BASE_URL`.

A provider whose client does not accept a `base_url` (not every one does) refuses the setting with an error that names the provider, rather than quietly sending your requests somewhere else.

### Limits

Two settings keep a message from running away:

| Setting                    | Default | What it limits                                                                                                                                       |
| :------------------------- | :------ | :--------------------------------------------------------------------------------------------------------------------------------------------------- |
| `sensai.max_requests`      | 12      | The most model requests one message may make. A message that goes over is stopped with an error that names this setting, and your edits so far stay. |
| `sensai.max_versus_trials` | 50      | The most trials one message may add to [versus mode](../dojo/mosaic.md#versus-mode), since each one loads its data. Ask again to add the next batch. |

A message that stops at the request limit has a **Continue** button on its reply. It sends a new message, with a request limit of its own, that asks SensAI to go on from where it left off. `max_requests` limits each question in Reloaded the same way.

### Long conversations

The conversation so far goes with every message, in the Dojo's [chat](../dojo/sensai.md#the-chat-sidebar) and in [Reloaded](../reloaded/reloaded.md#asking-sensai), so a long one fills the model's context window. Once it fills `sensai.compact_at` of the window (80% by default), SensAI first summarizes its earlier part with the same model, keeping your first question and the latest few as they are, and goes on from the summary.

Both show how much of the window the conversation takes up, with a way to summarize it on demand: under the Dojo chat's message box, with a **Compact** button, and at the bottom edge of Reloaded's SensAI pane, where clicking **compact** does what `sensai compact` does. The number counts everything that goes with each message, not only the conversation: SensAI's own instructions and tool definitions too, as your model's provider counted them for the last answer, so it shows once SensAI has answered. A `~` before it means the window is a guess (see below).

What SensAI reads while working out one answer, such as a page of the docs, is not in the number, since it is dropped once the answer is in. It does take room while SensAI works, so with a small window, set Compact At low enough to leave a few thousand tokens free.

With several models, the smallest window among them counts. For a model whose window Mojo cannot look up, such as most models served by Ollama, set `context_window` on its entry to the window it is served with (Ollama's `num_ctx`); without one, Mojo assumes 200,000 tokens and a smaller model can run out of room before SensAI summarizes.

### Choosing what it can do

SensAI hands each request to a specialist, and you can switch any of them off under `[sensai.features]` (**SensAI > Features** in the settings panel). One that is off is not offered to SensAI at all, and SensAI tells you it is turned off when you ask for it.

| Setting                      | What SensAI can do with it                                                                                                                 |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `sensai.features.docs`       | Answer how to use Mojo, what a class or setting does and what changed in a release, from the docs and Python API that ship with Mojo.      |
| `sensai.features.job_status` | Answer questions about the job: progress, timing, errors and logs, each trial's inputs, its metrics, and which inputs move them.           |
| `sensai.features.signals`    | Say which signals the open trial recorded.                                                                                                 |
| `sensai.features.plot`       | Read and change the trial viewer's plot, load saved plot profiles, compare trials in versus mode, and write the plot as a Trendify script. |
| `sensai.features.lab`        | Build a new signal as a lab in the [Signal Lab](../dojo/signal-lab.md#building-a-graph-with-sensai), or change the lab that is open.       |
| `sensai.features.tutorial`   | Add a Show me button to a how-to answer in the Dojo, which points out each control to click.                                               |

All six are on by default. Reloaded only uses `docs`, so with that one off, its `sensai` command says so and asks nothing.

``` toml
[sensai.features]
plot = false
```

---

## Using it from another assistant

An assistant that speaks the [Model Context Protocol](https://modelcontextprotocol.io) (MCP), such as Claude Code, can use SensAI's docs and job tools itself. It can then look up how to use your installed version of Mojo, and report on a job's progress, errors, logs, requirements, metrics and correlations with the same numbers the Dojo shows. The tools only read, and they cannot change your plot.

Install the `sensai` extra as above, then register the `mujoco-mojo mcp` command with your assistant. With Claude Code in a `uv` project, run this from the project's folder:

``` bash linenums="0"
claude mcp add mujoco-mojo -- uv run mujoco-mojo mcp
```

Most other assistants take the same command in a JSON file:

``` json
{
    "mcpServers": {
        "mujoco-mojo": {
            "command": "uv",
            "args": ["run", "mujoco-mojo", "mcp"]
        }
    }
}
```

Then ask about a job by its working folder, such as "why did the trials in `./workdir` fail?". You need no Dojo running, and no model, key or `[sensai]` setting, since your assistant does the thinking. What the tools return, which can include trial logs, goes to the model behind that assistant.

---

## Searching the docs and API

SensAI and `mujoco-mojo mcp` search the docs and Python API by matching words. With an embedding model they match what you mean instead, so a question about filming a run finds the video recording guide, and one about how slippery a surface is finds the element with a `friction` attribute. The Python API they search includes every MJCF element and its attributes. This is off until you choose a model, and Mojo downloads and runs none before that. If your organization has a policy on AI models, check that it allows the one you pick.

The recommended model is IBM's Granite, a download of about 200 MB that runs on your own processor, so nothing is sent anywhere to be searched. Choose it from the **Search Model** menu in the settings panel, or in your settings file:

``` toml
[sensai]
search_model = "granite-embedding-small-english-r2"
```

Once a model is chosen, Reloaded and the Dojo download it and index the docs and API as they start, and index again whenever Mojo is upgraded. It takes a minute or two in the background, and searches fall back to basic search until done. The top of the Dojo's chat window and the bottom of Reloaded's SensAI pane say which you have, `Basic search` or the more powerful `RAG search`. To do it ahead of time, such as before going offline, run:

``` bash linenums="0"
mujoco-mojo docs index
```

Both are kept in the `search` folder of Mojo's cache (`~/.cache/mujoco-mojo/search` on Linux), which you can copy to a machine with no connection. Keep them, since every search uses the model too, to compare your question with the index. After an upgrade, only the text that changed is indexed again.

Indexing started by Reloaded or the Dojo runs in a process of its own, so it carries on if you close them, and logs to `search-index.log` in Mojo's state folder (`~/.local/state/mujoco-mojo` on Linux).

If SensAI is on and `search_model` is not set, both ask at launch whether to use Granite, which a yes saves as your choice. The Dojo only asks a browser on the machine it runs on. To stop being asked, choose **Don't ask again**, set `search_model = "none"`, or turn the question off:

``` toml
[sensai]
prompt_to_index = false
```

### Choosing another model

The **Search Model** menu gives each one's size and license. The other models Mojo can download are `snowflake-arctic-embed-s`, `snowflake-arctic-embed-xs`, `nomic-embed-text-v1.5` and `embeddinggemma-300m`. The last is much larger, and comes under [Google's Gemma terms of use](https://ai.google.dev/gemma/terms) and not an open source license. To go back to matching words, set `search_model = "none"`.

### Searching your signals

The same model can find a trial's signals by meaning, so the plot and lab agents find `Bodies/box1/xvelp:x` when asked for a speed, and report a signal that is not there instead of settling for another. The lab agent searches the trial's named values and metrics the same way. This is on once you have chosen a model, but it has a switch of its own, since the docs hold nothing of yours and your signals' names and descriptions do. They are sent to the model, which is a provider's server if you chose one. To keep the model to the docs:

``` toml
[sensai]
search_signals = false
```

The signals that have every word of a search come first, and a few more that RAG search finds follow, marked as such. Each signal is embedded once and kept in memory, so opening another trial embeds only its signals the last did not have, and a lab saved since is picked up too. Nothing is written to disk. The signals are embedded when you open the trial, so searches by meaning work once that is done. It takes a few seconds with Granite, and until then searches match words. The top of the Dojo's chat window says `indexing signals...` while that goes on and `+ signals` once it is done (it only asks every few seconds, so the first can be missed), and `mojo.log` records when it is done. SensAI has to be on, since a model is only used for what you turned on.

The signal pickers of the trial viewer (the x-axis, the y-axes, the reference frame and the Signal Lab's pickers) use it too, as does the list a [Variable node](../dojo/signal-lab.md#variables) picks from. Once you stop typing, a **RAG search** section appears under the matches for what you typed, listing the signals it finds for what you mean, such as `how fast` finding a speed. A signal the regular search shows can be in both. The cutoff for what counts as close was set with Granite, so another model may find too much or too little.

### Using your own model

A model you have in a folder, such as one you fine-tuned, needs `tokenizer.json` and an ONNX file:

``` toml
[sensai]
search_model = "folder"

[sensai.search_folder]
path = "~/models/my-embedder"
pooling = "first"
```

The model's card says whether it pools by the `first` token or the `mean` of them, and whether it expects a `query_prefix` or `passage_prefix`. Set `onnx_file` if the ONNX file is not `onnx/model.onnx` or `model.onnx`, and `max_tokens` to the most the model reads at once. The folder has to hold the files themselves and not links, as a Hugging Face cache does, so download a model with `hf download <repo> --local-dir <folder>`.

You can also use an embedding model from a provider, such as one served by Ollama on your own machine:

``` toml
[sensai]
search_model = "provider"

[sensai.search_provider]
provider = "Ollama"
model_name = "granite-embedding"
base_url = "http://localhost:11434/v1"
```

The provider reads its key from the same environment variable as for chat, though not every provider offers embedding models. Your searches and the text of the docs are sent to it. It takes `query_prefix` and `passage_prefix` too.

Run `mujoco-mojo docs index` after setting up your own model, which shows what is wrong if it cannot be used. A search only logs that and matches words instead. If the model behind a provider's name changes, delete the `indexes` folder inside the search folder.

!!! info "Intel Macs"

    ONNX Runtime has no release for Intel Macs, so there searches match words, unless you use a provider.

---

!!! tip "Getting a good answer"

    Ask for one thing at a time, and name what you are asking about. If SensAI stops with an error about the number of requests, raise `sensai.max_requests` or split the question. For questions about a job or a plot, the [SensAI chat](../dojo/sensai.md) guide has more tips.
