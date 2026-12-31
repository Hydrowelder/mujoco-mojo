# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Generate TypeScript types from the dojo's Pydantic models.

Run from the repo root:

    python scripts/gen_ts_models.py

Writes:
    frontend/src/lib/generated/plot-config.generated.ts (from plot_config.py: the models and PLOT_COLORS)
    frontend/src/lib/generated/column-metadata.generated.ts (from signal_metadata.py's ColumnMetadata)
    frontend/src/lib/generated/catalog.generated.ts (from lab_graph.py's editor_catalog)
    frontend/src/lib/generated/cdn.generated.ts (from cdn.py's CDN_LIBRARIES)
"""

from __future__ import annotations

import json
import re
import sys
import textwrap
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parent.parent
TS_OUT = ROOT / "frontend/src/lib/generated/plot-config.generated.ts"
TS_COLUMN_METADATA_OUT = TS_OUT.with_name("column-metadata.generated.ts")
TS_LAB_CATALOG_OUT = TS_OUT.with_name("catalog.generated.ts")
TS_CDN_OUT = TS_OUT.with_name("cdn.generated.ts")

# REUSE-IgnoreStart
# the first lines of every file written here
SPDX_HEADER = """\
// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

"""
# REUSE-IgnoreEnd

# ---------------------------------------------------------------------------
# JSON Schema → TypeScript converter
# ---------------------------------------------------------------------------


def _ref_name(ref: str) -> str:
    """The model's name in a schema reference: '#/$defs/FooBar' → 'FooBar'."""
    return ref.rsplit("/", 1)[-1]


def _schema_to_ts(
    node: dict[str, Any], defs: dict[str, Any], extra_unions: dict[str, str]
) -> str:
    """Recursively convert a JSON Schema node to a TypeScript type string."""
    if "$ref" in node:
        return _ref_name(node["$ref"])

    if "anyOf" in node:
        parts = [_schema_to_ts(s, defs, extra_unions) for s in node["anyOf"]]
        return " | ".join(parts)

    if "const" in node:
        return f'"{node["const"]}"'

    if "enum" in node:
        return " | ".join(f'"{v}"' for v in node["enum"])

    t = node.get("type")

    if t == "string":
        return "string"
    if t in ("number", "integer"):
        return "number"
    if t == "boolean":
        return "boolean"
    if t == "null":
        return "null"

    if t == "array":
        if "prefixItems" in node:
            items = [_schema_to_ts(s, defs, extra_unions) for s in node["prefixItems"]]
            return f"[{', '.join(items)}]"
        if "items" in node:
            items_node = node["items"]
            if "oneOf" in items_node and "discriminator" in items_node:
                refs = [
                    _ref_name(s["$ref"]) for s in items_node["oneOf"] if "$ref" in s
                ]
                # the open-ended filter union uses the FilterEntry alias; other
                # discriminated unions (e.g. Shape) get an explicit union type
                if refs and all(r.endswith("Filter") for r in refs):
                    return "FilterEntry[]"
                if refs:
                    return f"({' | '.join(refs)})[]"
            return f"{_schema_to_ts(items_node, defs, extra_unions)}[]"
        return "unknown[]"

    if t == "object":
        add_props = node.get("additionalProperties")
        props = node.get("properties", {})
        required = set(node.get("required", []))

        if add_props and not props:
            # Pure dict / Record
            if add_props is True or add_props == {}:
                return "Record<string, unknown>"
            return f"Record<string, {_schema_to_ts(add_props, defs, extra_unions)}>"

        # Inline object (rare — models surface as $defs, not inline)
        lines = _props_to_ts_lines(props, required, defs, extra_unions)
        if add_props is True:
            lines.append("  [key: string]: unknown;")
        body = "\n".join(lines)
        return "{\n" + body + "\n}"

    return "unknown"


def _to_const_name(name: str) -> str:
    """'DashStyle' -> 'DASH_STYLE'."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).upper()


def _singularize(name: str) -> str:
    """'shapes' -> 'Shape'."""
    base = name[:-1] if name.endswith("s") else name
    return base[0].upper() + base[1:]


def _props_to_ts_lines(
    props: dict[str, Any],
    required: set[str],
    defs: dict[str, Any],
    extra_unions: dict[str, str],
) -> list[str]:
    """Return one '  field?: Type;' string per property."""
    lines: list[str] = []
    for name, schema in props.items():
        # array of a non-filter discriminated union (e.g. Shape) -> named alias
        items_node = schema.get("items") if schema.get("type") == "array" else None
        if items_node and "oneOf" in items_node and "discriminator" in items_node:
            refs = [_ref_name(s["$ref"]) for s in items_node["oneOf"] if "$ref" in s]
            if refs and not all(r.endswith("Filter") for r in refs):
                union_name = _singularize(name)
                extra_unions[union_name] = " | ".join(refs)
                ts_type = f"{union_name}[]"
            else:
                ts_type = _schema_to_ts(schema, defs, extra_unions)
        else:
            ts_type = _schema_to_ts(schema, defs, extra_unions)
        opt = "" if name in required else "?"
        lines.append(f"  {name}{opt}: {ts_type};")
    return lines


# ---------------------------------------------------------------------------
# $defs → top-level TypeScript declarations
# ---------------------------------------------------------------------------


def _def_to_ts(
    name: str,
    schema: dict[str, Any],
    defs: dict[str, Any],
    extra_unions: dict[str, str],
) -> str:
    """Convert one $defs entry to a TypeScript type or interface block."""
    # StrEnum / Literal  →  export type Name = "a" | "b"; + runtime values array
    if "enum" in schema:
        values = " | ".join(f'"{v}"' for v in schema["enum"])
        values_arr = ", ".join(f'"{v}"' for v in schema["enum"])
        const_name = _to_const_name(name)
        return (
            f"export type {name} = {values};\n"
            f"export const {const_name}_VALUES: {name}[] = [{values_arr}];\n"
        )

    # BaseModel  →  export interface Name { ... }
    if schema.get("type") == "object":
        props = schema.get("properties", {})
        required = set(schema.get("required", []))
        lines = _props_to_ts_lines(props, required, defs, extra_unions)
        if schema.get("additionalProperties") is True:
            lines.append("  [key: string]: unknown;")
        body = "\n".join(lines) if lines else "  [key: string]: unknown;"
        return f"export interface {name} {{\n{body}\n}}\n"

    return f"// Unhandled $def: {name}\n"


def _top_level_interface(
    schema: dict[str, Any], defs: dict[str, Any], extra_unions: dict[str, str]
) -> str:
    """Generate the top-level model (PlotConfig) as an interface.

    Every property is treated as required here, deliberately ignoring the
    schema's own "required" list (unlike _def_to_ts, used for nested $defs
    like YAxisConfig/Annotation/Shape, which does honor it) - Pydantic's
    "required" answers "must this be supplied when *constructing* a
    PlotConfig", a validation-time concern, but the generated PlotConfig
    interface answers a different question: "does a real, in-hand
    PlotConfig object always have this". Those aren't the same thing once a
    field has a server-side default (e.g. so old saved profiles missing it
    still load) - trial-viewer.ts's own PlotConfig instances are always
    DEFAULT_CONFIG-seeded and therefore always fully populated regardless
    of which fields Pydantic could default on the way in, so marking a
    defaulted field optional here would be wrong: it'd tell every ordinary
    read site "this might be undefined" when it never actually is, not
    "the server may fill this in". Code that genuinely needs to represent a
    not-yet-complete config (parsing a saved/shared one that might predate
    a newer field) already opts into that explicitly with Partial<PlotConfig>
    at the specific call site, rather than this base type being partial by
    default.

    Returns:
        The TypeScript interface.

    """
    name = schema.get("title", "PlotConfig")
    desc = schema.get("description", "")
    props = schema.get("properties", {})
    required = set(props.keys())
    lines = _props_to_ts_lines(props, required, defs, extra_unions)
    body = "\n".join(lines)
    comment = f"/** {desc} */\n" if desc else ""
    return f"{comment}export interface {name} {{\n{body}\n}}\n"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Writes the TypeScript types generated from the Python models."""
    # Import inside main so sys.path manipulation is localised
    sys.path.insert(0, str(ROOT / "src"))
    from mujoco_mojo.utils.layers.dojo.plot_config import PLOT_COLORS, PlotConfig

    schema = PlotConfig.model_json_schema()
    defs: dict[str, Any] = schema.get("$defs", {})

    blocks: list[str] = []
    extra_unions: dict[str, str] = {}

    # FilterEntry is the structural base for every discriminated filter object;
    # emitted first so XAxisConfig/YAxisConfig can reference it.
    blocks.append(
        "/** a single filter in a filter stack — type-discriminated, open-ended properties. */\n"
        "export type FilterEntry = { type: string; enabled?: boolean; [key: string]: unknown };\n"
    )

    # Emit each $def in definition order
    for def_name, def_schema in defs.items():
        blocks.append(_def_to_ts(def_name, def_schema, defs, extra_unions))

    # Emit the top-level PlotConfig interface
    blocks.append(_top_level_interface(schema, defs, extra_unions))

    # Emit named unions discovered while walking properties (e.g. Shape)
    for union_name, union_body in extra_unions.items():
        blocks.append(f"export type {union_name} = {union_body};\n")

    # the signal color cycle, so the templates' `x-for="color in plotColors"` and
    # the next-color rule follow the one list in plot_config.py
    colors = "".join(f'  "{color}",\n' for color in PLOT_COLORS)
    blocks.append(
        "/** the colors a signal added to the plot takes, in order (PLOT_COLORS in plot_config.py). */\n"
        f"export const PLOT_COLORS: readonly string[] = [\n{colors}];\n"
    )

    # No baked-in JSON Schema document here (there used to be one, for
    # lib/trial/config/schema-validate.ts's additive client-side validation) - it was a
    # second, build-time-frozen copy of exactly what
    # /mosaic/api/plot-config-schema (routers/mosaic.py) already serves at
    # runtime, fetched once into plotConfigSchema for the Plot Editor's and
    # JSON editor's hover tooltips (trial-viewer.ts). validateConfig now
    # validates against that same fetched schema instead, so there's one
    # schema source, not two that could drift out of sync with each other
    # (only the regenerate-and-rebuild step regenerating one of them).

    header = textwrap.dedent("""\
        // ============================================================
        // AUTO-GENERATED - do not edit manually.
        // Source: src/mujoco_mojo/utils/layers/dojo/plot_config.py
        // Regenerate: python scripts/gen_ts_models.py
        // ============================================================

    """)

    output = SPDX_HEADER + header + "\n".join(blocks)
    TS_OUT.parent.mkdir(parents=True, exist_ok=True)
    TS_OUT.write_text(output, encoding="utf-8")
    print(f"Written → {TS_OUT.relative_to(ROOT)}")

    write_column_metadata_types()
    write_lab_catalog()
    write_cdn_libraries()


def write_cdn_libraries() -> None:
    """Emit the pinned CDN libraries the frontend fetches."""
    from mujoco_mojo.cdn import CDN_LIBRARIES

    header = textwrap.dedent("""\
        // ============================================================
        // AUTO-GENERATED - do not edit manually.
        // Source: src/mujoco_mojo/cdn.py
        // Regenerate: python scripts/gen_ts_models.py
        // ============================================================

    """)
    body = json.dumps(
        {name: library.model_dump() for name, library in CDN_LIBRARIES.items()},
        indent=2,
    )
    TS_CDN_OUT.write_text(
        f"{SPDX_HEADER}{header}export const CDN = {body} as const;\n", encoding="utf-8"
    )
    print(f"Written → {TS_CDN_OUT.relative_to(ROOT)}")


def write_lab_catalog() -> None:
    """Emit the Signal Lab's node catalog, which the editor's tests build nodes from."""
    from mujoco_mojo.utils.layers.dojo.lab_graph import editor_catalog

    header = textwrap.dedent("""\
        // ============================================================
        // AUTO-GENERATED - do not edit manually.
        // Source: src/mujoco_mojo/utils/layers/dojo/lab_graph.py
        // Regenerate: python scripts/gen_ts_models.py
        // ============================================================

        // only tests import this. the page is handed the catalog by the server
        import type { NodeSpec } from "../lab/editor/catalog";

    """)
    body = json.dumps(editor_catalog(), indent=2, ensure_ascii=False)
    TS_LAB_CATALOG_OUT.write_text(
        f"{SPDX_HEADER}{header}export const LAB_CATALOG: NodeSpec[] = {body};\n",
        encoding="utf-8",
    )
    print(f"Written → {TS_LAB_CATALOG_OUT.relative_to(ROOT)}")


def write_column_metadata_types() -> None:
    """Emit the ColumnMetadata interface (and the enums it references) the frontend uses for per-column metadata."""
    from mujoco_mojo.utils.signal_metadata import ColumnMetadata

    schema = ColumnMetadata.model_json_schema()
    defs: dict[str, Any] = schema.get("$defs", {})
    extra_unions: dict[str, str] = {}

    blocks = [
        _def_to_ts(name, def_schema, defs, extra_unions)
        for name, def_schema in defs.items()
    ]
    blocks.append(_def_to_ts("ColumnMetadata", schema, defs, extra_unions))

    header = textwrap.dedent("""\
        // ============================================================
        // AUTO-GENERATED - do not edit manually.
        // Source: src/mujoco_mojo/utils/signal_metadata.py (ColumnMetadata)
        // Regenerate: python scripts/gen_ts_models.py
        // ============================================================

    """)
    TS_COLUMN_METADATA_OUT.write_text(
        SPDX_HEADER + header + "\n".join(blocks), encoding="utf-8"
    )
    print(f"Written → {TS_COLUMN_METADATA_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
