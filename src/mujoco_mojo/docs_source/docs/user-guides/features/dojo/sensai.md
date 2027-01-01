<!--
SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>

SPDX-License-Identifier: Apache-2.0
-->

# SensAI Chat

!!! abstract

    The **SensAI chat** is [SensAI](../sensai/sensai.md) in the Dojo. Ask it about your job (_which trial took the longest?_), what your trials were sampled from (_what is the wind speed drawn from?_), what they [measured](../requirements/requirements.md#metrics) and what moves it (_what drives the touchdown speed?_), tell it to change your plot (_plot the x position of box2 and make it red_), ask for the plot as a Trendify script (_give me the code for this plot_), have it [build a new signal](signal-lab.md#building-a-graph-with-sensai) (_integrate the x velocity of box1_) or to compare trials in [versus mode](mosaic.md#versus-mode) (_compare the trials where wind speed was 2 or more standard deviations out_), ask what a trial recorded, ask how to do something in Mojo (_how do I add a requirement?_), or ask what a setting does (_how do I start the Dojo in fullscreen?_). It answers in plain language, using the same data the Dojo shows you.

    [Set SensAI up](../sensai/sensai.md#setting-it-up) first, and a sparkle button appears at the bottom right of every Dojo page. SensAI can make mistakes, so please verify its answers and any changes it makes before relying on them.

---

## The chat sidebar

Press the sparkle button to open the chat, a sidebar down the right of the window. The page stays where it is while it has room beside the sidebar and moves over only as far as it needs to, so opening the chat does not shuffle a plot that already fits. Drag the sidebar's left edge to make it wider or narrower, or double-click the edge to put its width back. In a window narrower than 80 rem there is no room beside the page, so the chat opens over it instead. Once SensAI is turned on, the chat starts open and pinned on the machine running the Dojo, except in narrow windows (mobile), and your browser remembers when you close or unpin it.

Type and press ++enter++ (++shift+enter++ for a new line). While it works, the chat shows what it is doing, and the reply follows. SensAI knows which page you are on, so you can ask what a feature "on this page" does, and on a trial's page which trial you are looking at, so you can ask why "this trial" failed.

<figure markdown="span">
    ![SensAI chat](../../../assets/user-guides/sensai/light/chat.webp#only-light){ width="60%" height="auto" }
    ![SensAI chat](../../../assets/user-guides/sensai/dark/chat.webp#only-dark){ width="60%" height="auto" }
    <figcaption>The <b>SensAI</b> sidebar, with an answer and the tool calls that produced it.</figcaption>
</figure>

- **Tabs:** each tab is its own conversation, titled with the start of its first message. Add one with **+**, rename it by double-clicking its title, and close it with its **x**, which is how you clear a chat. Up to eight can be open.
- **Saved chats:** the Dojo saves each chat as it goes, in your user data folder (`~/.local/share/mujoco-mojo/sensai/` on Linux), so it survives running a job again and you can continue it from any job. Leaving the page while a reply is being written saves what there was of it. Your browser remembers only which tabs are open, so clearing its site data starts you with an empty chat. Closing a chat keeps it, and the clock button beside **+** lists the ones that are not open, with the job each was last about, to open again or delete. A long chat opens with its latest messages, and scrolling up brings in the ones before. [Reloaded](../reloaded/reloaded.md#asking-sensai) can continue these chats, and its own show up here.
- **Only from this machine:** as with the settings, only a browser on the machine running the Dojo can chat. Viewed over the network, the chat says so and offers to open `127.0.0.1`.
- **One at a time:** requests run in the order you sent them. While one chat waits, you can write in another, and each answer lands in the tab that asked, with a mark if you were looking elsewhere. Two plot edits running together would overwrite each other, which is why.
- **Pin:** shown only when the chat is over the page, in a narrow window. It keeps the chat open when you click elsewhere or press ++esc++, and unpinned, a click outside closes it. Beside the page the chat stays open until you close it with the sparkle button.
- **Show me:** ask how to do something and the answer may carry a **Show me** button. A question such as "can you show me how to change the line style?" changes nothing, so ask for the change itself, such as "make that line red", to have SensAI make it. It dims the page and rings one control at a time, with a line on what it does, and waits for you to click it, so you learn the way for next time. Nothing is clicked for you. **Skip** moves on and **Stop** or ++esc++ ends it. The button works on any page that has what the tour starts from, so a tour of the settings or the header works everywhere. A tour of something on the Monitor, the Mosaic or the Trial Viewer also works from another page: it first points you the way there and carries on once you arrive, asking you to open a trial when it needs one. Tutorial Mode is switched off with `sensai.features.tutorial`.
- **Tool calls:** every reply lists the calls behind it, such as what it asked the job report for or which signals it added, live while it works and as a closed _N tool calls_ line afterward. Click a call to see its request and its result. A call the server turned away is shown with its reason.
- **Copy and the model:** each message has a copy button, and hovering the row above a reply shows which of your models wrote it, which tells you when a fallback answered.
- **Long messages:** the latest stays open and older ones fold to a preview you can click open.
- **Context and Compact:** under the box, how much of the model's context window the chat takes up, and **Compact**, which summarizes it so far so SensAI goes on from the summary. SensAI also does that by itself once the chat grows long (see [long conversations](../sensai/sensai.md#long-conversations)).
- **Chat history:** the [export menu](mosaic.md#export-options) can download the conversation.

What the chat can do depends on which of SensAI's [features](../sensai/sensai.md#choosing-what-it-can-do) are on. Ask for one that is off and it tells you so.

---

!!! tip "Getting a good answer"

    Ask for one thing at a time, and name signals and trials the way the Dojo shows them, or say what a signal measures: SensAI also searches the [descriptions](../mojo-dataframe/mojo-dataframe.md#metadata-units-tags-and-labels) of the signals, so "the box's angular velocity" can find `Bodies/box1/xvelr:y`. The built-in signals describe themselves, and you can describe your own. A small model can pick the wrong edit; the server refuses an invalid one and the model gets a few tries, and if it still cannot, the plot stays as it was and you are told why. If a chat stops with an error about the number of requests, raise [`sensai.max_requests`](../sensai/sensai.md#limits) or split the ask.

---

!!! success

    SensAI is a shortcut to everything else in the Dojo, not a replacement for it. To do what it does by hand, see the [Mosaic](mosaic.md) and [Monitor](monitor.md) guides.
