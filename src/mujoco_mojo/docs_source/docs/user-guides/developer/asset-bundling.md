<!--
SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>

SPDX-License-Identifier: Apache-2.0
-->

# Asset Bundling

!!! abstract

    This is an informational chapter. MuJoCo Mojo performs everything described here automatically whenever your model is generated; the only thing you can configure yourself is the [copy-versus-symlink choice](#symlinking-instead-of-copying) below. This page just explains what happens under the hood so you understand how your meshes, textures, and other dependency files end up in your bundled model.

---

## The Problem

Your model's `DepPath` fields (see [Assets and Materials](../workflow/generate-script.md#assets-and-materials)) can point at files scattered across your filesystem, a mesh here, a texture there, possibly reused across several of your projects. Before your model can be shared or run elsewhere, every one of those files needs to be collected into one shared assets folder next to your model's XML.

Doing that naively runs into two problems:

- **Wasted work**: if the same file has already been bundled in a previous run, copying it again every time is slow and unnecessary.
- **Silent corruption**: if two different files happen to share the same filename, such as `textures/wood/texture.png` and `textures/steel/texture.png`, copying both into the same flat folder means the second one copied overwrites the first. Whichever geom referenced the file that lost would now **silently point at the wrong texture**.

## How Mojo Solves It

Mojo never decides file-by-file as it goes. Instead it works in clear phases: it scans the _entire_ model first, decides a destination for every dependency file up front (this is where any collisions get resolved), and only then starts copying. Deciding everything before touching disk is what lets it correctly spot a collision even when three or more files share a filename, not just two.

``` mermaid
flowchart TD
    A[Scan the whole model for DepPath files] --> B[Group all sources by basename]
    B --> C{Basename used by only one source?}
    C -->|Yes| D[Destination: plain filename]
    C -->|No| E[Hash every source with that basename]
    E --> F{Do they all share one hash?}
    F -->|Yes, true duplicates| D
    F -->|No, two or more distinct contents| G[One destination per distinct-content group, nested under its source folder name]
    D --> L{Destination already holds something else?}
    G --> L
    L -->|Yes| M[Move the destination into a subfolder named by a hash]
    L -->|No| H{Symlinking enabled? POSIX only}
    M --> H
    H -->|Yes| J[Symlink to the source, unless the link is already there]
    H -->|No| K[Copy the source, unless the same content is already there]
    J --> I[Model is updated to point at where each file ended up]
    K --> I
```

## Handling Filename Collisions

If two different source files share a filename but have different content, such as `textures/wood/texture.png` and `textures/steel/texture.png`, Mojo does not let one silently overwrite the other. Because every destination is decided before any copying starts, it can see the whole picture and nest the conflicting files under subfolders named after their original source directories, for example:

``` text linenums="0" title=""
assets/
├── wood/
│   └── texture.png
└── steel/
    └── texture.png
```

Both files are kept, both are copied correctly, and your model's geoms are updated to point at the right one. You never need to rename your source files or reorganize your project to avoid this.

## Files Already in the Folder

Every trial of a job bundles into the same assets folder, so a file of the same name with different content may already be there, for example when your generator builds a different mesh for each trial. Mojo never replaces it. The new file goes into a subfolder named by a hash, and only that trial's model points at it:

``` text linenums="0" title=""
assets/
├── part.obj
└── 7d793037a0760186574b0282f2f435e7/
    └── part.obj
```

The same applies to a folder left from an earlier run. Old files are not removed, so the models that use them still load what they were made with, and the folder can grow from run to run.

If your generator writes mesh files itself, give each trial its own path, such as a folder per trial number. Trials running in parallel that write the same file can still pick up each other's geometry.

## Avoiding Duplicate Copies

Once every destination is decided, Mojo copies exactly one file per unique destination, never one per source, so several `DepPath` fields that resolve to the same byte-identical file only ever trigger a single copy. That one remaining copy is still not guaranteed to happen: the copy phase checks the destination against what is already sitting in the assets folder, first by file size, then by content hash, and skips the copy entirely if it already matches. This means re-generating a model you have already bundled before is fast and does not churn your assets folder with redundant writes.

## Compiler Directories

The `compiler` element can set `meshdir`, `texturedir`, `assetdir`, and `strippath` to tell MuJoCo where to look for a relative file name. Mojo applies them while it looks for your files, the same way MuJoCo does:

- A mesh, height field, skin, or flexcomp file is looked up in `meshdir`, and a texture file in `texturedir`. `assetdir` supplies whichever of the two is not set, and a specific directory wins over `assetdir`.
- `strippath` drops any directory from the file name before the compiler directory is applied.
- An absolute file name is used as it is, and a relative compiler directory is relative to your working directory, like every `DepPath`.
- Sub-model files are not affected by these settings, in MuJoCo or in Mojo.

``` python
compiler = Compiler(meshdir=Path("meshes"))
mesh = Mesh(name=MeshName("part"), file=DepPath("part.stl"))  # found at ./meshes/part.stl
```

Bundled files are written with explicit paths relative to the XML. Once anything is bundled, Mojo therefore removes `meshdir`, `texturedir`, `assetdir`, and `strippath` from the compiler, because MuJoCo would put the directory in front of those paths a second time and look in the wrong place.

## Symlinking Instead of Copying

By default Mojo copies the actual bytes of every dependency file into the bundle. Setting `general.symlink = true` in your project settings switches the last step from a copy to a symlink pointing back at the original source file instead.

- **POSIX only.** This setting is only honored on Linux and macOS. Windows does not reliably allow unprivileged symlink creation, so the setting is silently ignored there and a normal copy is always made.
- **The trade-off.** A symlink is instant no matter how large the source file is, since there is no data to move and no hash to compute. In exchange, the bundle stops being self-contained and immutable: moving or sharing the bundle directory without also bringing its original source files leaves every link dangling, and editing a source file _after_ bundling silently changes every previously-bundled trial that still links to it.
- **The "already correct" check changes too.** Instead of comparing file size and content hash like the copy path does, Mojo only checks whether the destination is already a symlink pointing at exactly this source. If it is, nothing happens, and if nothing is there the link is made. Anything else, a plain file or a symlink to somewhere else, is left alone and the link goes into a subfolder, as described in [Files Already in the Folder](#files-already-in-the-folder).

!!! warning

    Only enable symlinking for source files you are not going to edit again, or for workflows where you always keep the bundle next to its original sources. A symlinked bundle is a view onto your source tree, not a snapshot of it.

---

!!! success

    You now know how Mojo turns a tree of scattered `DepPath` references into one assets folder: destinations are decided up front, true duplicates collapse to a single copy or link, genuine conflicts are nested by source folder, and a file already in the folder is never replaced, so nothing is silently overwritten.
