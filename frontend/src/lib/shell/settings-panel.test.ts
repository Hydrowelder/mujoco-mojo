// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { beforeEach, describe, expect, it } from "vitest";

import { TEMPLATES_DIR } from "../../test-paths";
import {
  collapseColorAlias,
  createSettingsPanelState,
  dropdownStyle,
  fieldRangeMessage,
  filterSettingsSections,
  findSettingsField,
  findSettingsGroup,
  findSettingsListField,
  isFieldOutOfRange,
  isHexColor,
  listRowHint,
  looksLikeHttpUrl,
  nearestColorName,
  parseSettingsSchema,
  resolveColorHex,
  serializeSettings,
  type SettingsField,
  type SettingsGroup,
  type SettingsSchema,
} from "./settings-panel";

// shaped like the schema the Dojo serves from GET /settings (Pydantic's
// model_json_schema() plus the x-widget / x-icon / x-enum-descriptions
// extensions), cut down to one of each construct the parser handles
const schema: SettingsSchema = {
  type: "object",
  properties: {
    general: { $ref: "#/$defs/General" },
    dojo: { $ref: "#/$defs/Dojo" },
    tags: { type: "object", title: "Tags", additionalProperties: { type: "string" } },
  },
  $defs: {
    General: {
      type: "object",
      title: "General",
      description: "Options for every command.",
      "x-icon": '<path d="M0 0"/>',
      properties: {
        verbose: {
          type: "integer",
          title: "Verbosity",
          description: "How chatty.",
          minimum: 0,
          maximum: 3,
          default: 0,
        },
        default_host: { type: "string", default: "127.0.0.1" },
        debug: { type: "boolean", default: false },
        mode: { $ref: "#/$defs/Mode", description: "How to run." },
        chime: {
          anyOf: [{ type: "string", format: "uri" }, { type: "string", format: "path" }, { type: "null" }],
          title: "Chime",
        },
        limit: { anyOf: [{ type: "integer", minimum: 1 }, { type: "null" }], title: "Limit" },
        accent: { type: "string", "x-widget": "color", title: "Accent" },
        password: { type: "string", writeOnly: true },
        nested: { $ref: "#/$defs/Nested" },
      },
    },
    Nested: { type: "object", title: "Nested", properties: { depth: { type: "integer", title: "Depth" } } },
    Mode: {
      type: "string",
      title: "Mode",
      description: "A mode.",
      enum: ["fast", "slow"],
      "x-enum-descriptions": { fast: "Quick.", slow: "Careful." },
    },
    Dojo: {
      type: "object",
      title: "Dojo",
      properties: { models: { type: "array", title: "Models", items: { $ref: "#/$defs/ModelEntry" } } },
    },
    ModelEntry: {
      type: "object",
      title: "Model",
      properties: {
        name: { type: "string", title: "Name" },
        kind: { $ref: "#/$defs/Mode" },
        key: { type: "string", title: "Key", writeOnly: true },
      },
    },
  },
};

const values = () => ({
  general: {
    verbose: 2,
    default_host: "0.0.0.0",
    debug: true,
    mode: "slow",
    chime: "https://x.test/a.mp3",
    limit: null,
    accent: "EMERALD_500",
    password: "leaked",
    nested: { depth: 4 },
  },
  dojo: { models: [{ name: "gpt", kind: "fast", key: "****" }] },
  tags: { a: "1", n: 2, flag: true },
});

const valueMeta = { "general.chime": { is_url: true } };

const fieldOf = (group: SettingsGroup, key: string) => group.fields.find((f) => f.key === key)!;

let groups: SettingsGroup[];
let general: SettingsGroup;

beforeEach(() => {
  groups = parseSettingsSchema(schema, values(), valueMeta);
  general = groups[0]!;
});

describe("parseSettingsSchema", () => {
  it("makes one group per top-level property, in schema order", () => {
    expect(groups.map((g) => g.key)).toEqual(["general", "dojo", "tags"]);
  });

  it("reads a group's title, description and icon, falling back to the key", () => {
    expect(general).toMatchObject({
      path: "general",
      title: "General",
      description: "Options for every command.",
      icon: '<path d="M0 0"/>',
    });
    expect(groups[1]).toMatchObject({ title: "Dojo", description: "", icon: "" });
  });

  it("nests an object property as a subgroup with a dotted path", () => {
    expect(general.subgroups.map((s) => s.path)).toEqual(["general.nested"]);
    expect(general.subgroups[0]!.fields[0]).toMatchObject({ path: "general.nested.depth", value: 4 });
  });

  it("never renders a write-only property, even when the response carries its value", () => {
    expect(general.fields.map((f) => f.key)).not.toContain("password");
  });

  it("builds a dict group, inferring each entry's value type", () => {
    expect(groups[2]!.fields).toEqual([]);
    expect(groups[2]!.dictField?.entries).toEqual([
      { key: "a", valueType: "string", value: "1" },
      { key: "n", valueType: "number", value: 2 },
      { key: "flag", valueType: "boolean", value: true },
    ]);
  });

  it("copes with a response that has no values at all", () => {
    const empty = parseSettingsSchema(schema, {}, {});
    expect(fieldOf(empty[0]!, "verbose").value).toBeNull();
    expect(empty[1]!.listFields[0]!.items).toEqual([]);
    expect(empty[2]!.dictField?.entries).toEqual([]);
  });

  describe("field widgets", () => {
    it("reads an integer as a number with its bounds, default and description", () => {
      expect(fieldOf(general, "verbose")).toMatchObject({
        path: "general.verbose",
        title: "Verbosity",
        description: "How chatty.",
        widget: "number",
        value: 2,
        default: 0,
        minimum: 0,
        maximum: 3,
        nullable: false,
      });
    });

    it("falls back to the key for a missing title and to null for a missing default", () => {
      expect(fieldOf(general, "default_host")).toMatchObject({
        title: "default_host",
        widget: "text",
        value: "0.0.0.0",
        default: "127.0.0.1",
      });
      expect(fieldOf(general, "mode").default).toBeNull();
    });

    it("keeps a false default as false", () => {
      expect(fieldOf(general, "debug")).toMatchObject({ widget: "toggle", value: true, default: false });
    });

    it("reads an enum reference as a select, with the field's own description winning", () => {
      expect(fieldOf(general, "mode")).toMatchObject({
        widget: "select",
        title: "Mode",
        description: "How to run.",
        value: "slow",
        enumOptions: ["fast", "slow"],
        enumDescriptions: { fast: "Quick.", slow: "Careful." },
      });
    });

    it("reads an optional uri as a nullable url and takes isUrl from the server's metadata", () => {
      expect(fieldOf(general, "chime")).toMatchObject({ widget: "url", nullable: true, isUrl: true });
      const withoutMeta = parseSettingsSchema(schema, values(), {})[0]!;
      expect(fieldOf(withoutMeta, "chime").isUrl).toBe(false);
    });

    it("reads an optional number as nullable, taking the bound from the number branch", () => {
      expect(fieldOf(general, "limit")).toMatchObject({ widget: "number", nullable: true, minimum: 1, value: null });
    });

    it("reads an x-widget color as a nullable color", () => {
      expect(fieldOf(general, "accent")).toMatchObject({ widget: "color", nullable: true, value: "EMERALD_500" });
    });
  });

  describe("list fields", () => {
    const models = () => groups[1]!.listFields[0]!;

    it("builds a row per stored item and a blank template", () => {
      expect(models()).toMatchObject({ path: "dojo.models", key: "models", itemTitle: "Model" });
      expect(models().items).toHaveLength(1);
      expect(models().itemTemplate.map((f) => f.key)).toEqual(["name", "kind", "key"]);
    });

    it("gives each row its own synthetic paths, distinct from the template's", () => {
      const row = models().items[0]!.fields;
      expect(row[0]!.path).toMatch(/^dojo\.models\..+\.name$/);
      expect(row[0]!.path).not.toBe(models().itemTemplate[0]!.path);
      expect(models().itemTemplate[0]!.path).toBe("dojo.models.__template__.name");
    });

    it("masks a secret in a row but remembers the original", () => {
      const key = models().items[0]!.fields.find((f) => f.key === "key")!;
      expect(key).toMatchObject({ widget: "secret", value: "", secretOriginal: "****" });
    });
  });
});

describe("serializeSettings", () => {
  it("rebuilds the nested settings from the form state", () => {
    expect(serializeSettings(groups)).toEqual({
      general: {
        verbose: 2,
        default_host: "0.0.0.0",
        debug: true,
        mode: "slow",
        chime: "https://x.test/a.mp3",
        limit: null,
        accent: "EMERALD_500",
        nested: { depth: 4 },
      },
      dojo: { models: [{ name: "gpt", kind: "fast", key: "****" }] },
      tags: { a: "1", n: 2, flag: true },
    });
  });

  it("never sends back a write-only property that was not rendered", () => {
    expect(serializeSettings(groups).general).not.toHaveProperty("password");
  });

  it("turns an emptied nullable field into null, but leaves an emptied plain text field empty", () => {
    fieldOf(general, "chime").value = "";
    fieldOf(general, "limit").value = "";
    fieldOf(general, "default_host").value = "";
    expect(serializeSettings(groups).general).toMatchObject({ chime: null, limit: null, default_host: "" });
  });

  it("sends a typed secret, and the original mask when the input was left blank", () => {
    const key = groups[1]!.listFields[0]!.items[0]!.fields.find((f) => f.key === "key")!;
    expect(serializeSettings(groups).dojo).toEqual({ models: [expect.objectContaining({ key: "****" })] });
    key.value = "sk-new";
    expect(serializeSettings(groups).dojo).toEqual({ models: [expect.objectContaining({ key: "sk-new" })] });
  });

  it("reflects edits to dict entries and removed rows", () => {
    groups[2]!.dictField!.entries.splice(0, 1);
    groups[1]!.listFields[0]!.items.pop();
    const out = serializeSettings(groups);
    expect(out.tags).toEqual({ n: 2, flag: true });
    expect(out.dojo).toEqual({ models: [] });
  });
});

describe("lookups", () => {
  it("finds a field by its dotted path, including in subgroups and list rows", () => {
    expect(findSettingsField(groups, "general.verbose")).toBe(fieldOf(general, "verbose"));
    expect(findSettingsField(groups, "general.nested.depth")).toBe(general.subgroups[0]!.fields[0]);
    const rowField = groups[1]!.listFields[0]!.items[0]!.fields[0]!;
    expect(findSettingsField(groups, rowField.path)).toBe(rowField);
    expect(findSettingsField(groups, "general.nope")).toBeNull();
  });

  it("finds groups at any depth", () => {
    expect(findSettingsGroup(groups, "general")).toBe(general);
    expect(findSettingsGroup(groups, "general.nested")).toBe(general.subgroups[0]);
    expect(findSettingsGroup(groups, "nope")).toBeNull();
  });

  it("finds a list field by path", () => {
    expect(findSettingsListField(groups, "dojo.models")).toBe(groups[1]!.listFields[0]);
    expect(findSettingsListField(groups, "dojo.nope")).toBeNull();
  });
});

describe("range checks", () => {
  const numberField = (over: Partial<SettingsField> = {}): SettingsField => ({
    path: "x",
    key: "x",
    title: "X",
    description: "",
    widget: "number",
    default: 0,
    value: 1,
    nullable: false,
    isUrl: false,
    minimum: 0,
    maximum: 3,
    ...over,
  });

  it("flags a number outside its bounds, inclusive at the edges", () => {
    expect(isFieldOutOfRange(numberField({ value: 5 }))).toBe(true);
    expect(isFieldOutOfRange(numberField({ value: -1 }))).toBe(true);
    expect(isFieldOutOfRange(numberField({ value: 0 }))).toBe(false);
    expect(isFieldOutOfRange(numberField({ value: 3 }))).toBe(false);
  });

  it("checks only the bounds that exist", () => {
    expect(isFieldOutOfRange(numberField({ value: -50, minimum: undefined }))).toBe(false);
    expect(isFieldOutOfRange(numberField({ value: 50, maximum: undefined }))).toBe(false);
  });

  it("ignores fields that are not numbers or have no number yet", () => {
    expect(isFieldOutOfRange(numberField({ widget: "text", value: 99 }))).toBe(false);
    expect(isFieldOutOfRange(numberField({ value: null }))).toBe(false);
    expect(isFieldOutOfRange(numberField({ value: "9" }))).toBe(false);
  });

  it("words the message for whichever bounds exist", () => {
    expect(fieldRangeMessage(numberField())).toBe("Must be between 0 and 3");
    expect(fieldRangeMessage(numberField({ maximum: undefined }))).toBe("Must be at least 0");
    expect(fieldRangeMessage(numberField({ minimum: undefined }))).toBe("Must be at most 3");
    expect(fieldRangeMessage(numberField({ minimum: undefined, maximum: undefined }))).toBe("");
  });
});

describe("filterSettingsSections", () => {
  const fieldKeys = (list: SettingsGroup[]) => list.map((g) => g.fields.map((f) => f.key));

  it("passes the list through untouched for an empty or blank query", () => {
    expect(filterSettingsSections(groups, "")).toBe(groups);
    expect(filterSettingsSections(groups, "   ")).toBe(groups);
  });

  it("keeps only the matching fields of a group, case-insensitively and trimmed", () => {
    const out = filterSettingsSections(groups, "  VERB ");
    expect(out.map((g) => g.key)).toEqual(["general"]);
    expect(fieldKeys(out)).toEqual([["verbose"]]);
    expect(out[0]!.subgroups).toEqual([]);
  });

  it("matches on a field's description as well as its title and key", () => {
    expect(fieldKeys(filterSettingsSections(groups, "how to run"))).toEqual([["mode"]]);
    expect(fieldKeys(filterSettingsSections(groups, "default_host"))).toEqual([["default_host"]]);
  });

  it("returns a group whole when its own title or description matches", () => {
    const out = filterSettingsSections(groups, "general");
    expect(out).toHaveLength(1);
    expect(out[0]).toBe(general);
  });

  it("keeps a group alive for a match that is only in a subgroup", () => {
    const out = filterSettingsSections(groups, "depth");
    expect(out[0]!.fields).toEqual([]);
    expect(out[0]!.subgroups.map((s) => s.fields.map((f) => f.key))).toEqual([["depth"]]);
  });

  it("drops groups with no match and does not modify the originals", () => {
    expect(filterSettingsSections(groups, "zzz")).toEqual([]);
    filterSettingsSections(groups, "verb");
    expect(general.fields.length).toBeGreaterThan(1);
  });
});

describe("color helpers", () => {
  const choices = { EMERALD_500: "#10b981", RED_500: "#ef4444", BLUE_500: "#3b82f6" };

  describe("isHexColor", () => {
    it.each(["#10b981", "#10B981", "#000000"])("accepts %s", (value) => {
      expect(isHexColor(value)).toBe(true);
    });

    it.each(["#10b98", "10b981", "#10b98g", "#10b9811", "", "EMERALD_500"])("rejects %j", (value) => {
      expect(isHexColor(value)).toBe(false);
    });

    it.each([null, undefined, 5, {}])("rejects the non-string %j", (value) => {
      expect(isHexColor(value)).toBe(false);
    });
  });

  describe("resolveColorHex", () => {
    it("resolves a name in any case to its hex", () => {
      expect(resolveColorHex("EMERALD_500", choices)).toBe("#10b981");
      expect(resolveColorHex("emerald_500", choices)).toBe("#10b981");
    });

    it("uppercases a hex code", () => {
      expect(resolveColorHex("#abcdef", choices)).toBe("#ABCDEF");
    });

    it("returns null for blanks, unknown names and incomplete hex", () => {
      for (const value of [null, undefined, "", "nope", "#ABCDE"]) {
        expect(resolveColorHex(value, choices)).toBeNull();
      }
    });
  });

  describe("collapseColorAlias", () => {
    it("turns a hex that matches a named swatch into the name, ignoring case", () => {
      expect(collapseColorAlias("#10B981", choices)).toBe("EMERALD_500");
      expect(collapseColorAlias("#10b981", choices)).toBe("EMERALD_500");
    });

    it("uppercases a hex that matches no swatch", () => {
      expect(collapseColorAlias("#12345a", choices)).toBe("#12345A");
    });

    it("passes names, partial hex and empty values through unchanged", () => {
      expect(collapseColorAlias("EMERALD_500", choices)).toBe("EMERALD_500");
      expect(collapseColorAlias("#12", choices)).toBe("#12");
      expect(collapseColorAlias(null, choices)).toBeNull();
      expect(collapseColorAlias(undefined, choices)).toBeUndefined();
    });
  });

  describe("nearestColorName", () => {
    it("picks the closest swatch by RGB distance", () => {
      expect(nearestColorName("#ee4040", choices)).toBe("RED_500");
      expect(nearestColorName("#0000ff", choices)).toBe("BLUE_500");
    });

    it("returns the swatch itself for its own hex", () => {
      expect(nearestColorName("#10b981", choices)).toBe("EMERALD_500");
    });

    it("returns an empty string when there are no choices", () => {
      expect(nearestColorName("#ffffff", {})).toBe("");
    });
  });
});

describe("looksLikeHttpUrl", () => {
  it.each(["https://example.com/a.mp3", "http://localhost:8000", "HTTP://EXAMPLE.COM"])("accepts %s", (value) => {
    expect(looksLikeHttpUrl(value)).toBe(true);
  });

  it.each(["ftp://example.com/a.mp3", "/home/me/chime.mp3", "C:\\sounds\\chime.mp3", "mailto:a@b.c", "", "not a url"])(
    "rejects %j",
    (value) => {
      expect(looksLikeHttpUrl(value)).toBe(false);
    },
  );

  it.each([null, undefined, 5, {}])("rejects the non-string %j", (value) => {
    expect(looksLikeHttpUrl(value)).toBe(false);
  });
});

describe("listRowHint", () => {
  const list = () => parseSettingsSchema(schema, values(), valueMeta)[1]!.listFields[0]!;

  it("is the docstring of the row's own choice for the row around its fields", () => {
    const models = list();
    const row = models.items[0]!;
    row.fields.find((f) => f.widget === "select")!.value = "slow";

    expect(listRowHint(row, models)).toBe("Careful.");
  });

  it("follows the choice when it changes", () => {
    const models = list();
    const row = models.items[0]!;
    const choice = row.fields.find((f) => f.widget === "select")!;

    choice.value = "fast";
    expect(listRowHint(row, models)).toBe("Quick.");
    choice.value = "slow";
    expect(listRowHint(row, models)).toBe("Careful.");
  });

  it("falls back to the choice's own description when that option has no docstring", () => {
    const models = list();
    const row = models.items[0]!;
    const choice = row.fields.find((f) => f.widget === "select")!;
    choice.value = "unlisted";

    expect(listRowHint(row, models)).toBe(choice.description);
  });

  it("is a field's own description while that field is under the mouse or being edited", () => {
    const models = list();
    const row = models.items[0]!;
    const name = row.fields.find((f) => f.key === "name")!;
    name.description = "That provider's own name for the model.";

    expect(listRowHint(row, models, name)).toBe("That provider's own name for the model.");
  });

  it("is still the choice's docstring for the choice itself, and for a field with no description", () => {
    const models = list();
    const row = models.items[0]!;
    const choice = row.fields.find((f) => f.widget === "select")!;
    choice.value = "slow";
    const name = row.fields.find((f) => f.key === "name")!;
    name.description = "";

    expect(listRowHint(row, models, choice)).toBe("Careful.");
    expect(listRowHint(row, models, name)).toBe("Careful.");
  });

  it("is the list's description for a row with no choice in it", () => {
    const models = list();
    const row = { fields: models.items[0]!.fields.filter((f) => f.widget !== "select") };

    expect(listRowHint(row, models)).toBe(models.description);
  });
});

describe("dropdownStyle", () => {
  const trigger = { top: 100, bottom: 124, left: 40, width: 200 };
  const hintTop = 700;
  const viewport = 800;
  const px = (style: string, name: string) => Number(new RegExp(`${name}:(-?[\\d.]+)px`).exec(style)?.[1]);

  it("opens below the trigger, as tall as a list gets when there is room", () => {
    const style = dropdownStyle(trigger, hintTop, viewport);

    expect(style).toContain("position:fixed");
    expect(px(style, "top")).toBe(126);
    expect(px(style, "left")).toBe(40);
    expect(px(style, "width")).toBe(200);
    expect(px(style, "max-height")).toBe(240);
    expect(style).not.toContain("bottom:");
  });

  it("stops above the hint bar so it never covers it", () => {
    const low = { top: 480, bottom: 504, left: 40, width: 200 };
    const style = dropdownStyle(low, hintTop, viewport);

    expect(px(style, "top") + px(style, "max-height")).toBeLessThanOrEqual(hintTop);
    expect(px(style, "max-height")).toBeLessThan(240);
    expect(style).not.toContain("bottom:");
  });

  it("opens above the trigger when there is too little room below it", () => {
    const low = { top: 600, bottom: 624, left: 40, width: 200 };
    const style = dropdownStyle(low, hintTop, viewport);

    // its bottom edge sits just above the trigger, from the window's bottom edge
    expect(px(style, "bottom")).toBe(viewport - low.top + 2);
    expect(px(style, "max-height")).toBe(240);
  });

  it("sets top to auto when it opens above, since the dropdown's own class says top: 100%", () => {
    // a list with `top: 100%` and a `bottom` is placed from its top, off the bottom of the screen
    const low = { top: 600, bottom: 624, left: 40, width: 200 };

    expect(dropdownStyle(low, hintTop, viewport)).toContain("top:auto;bottom:");
  });

  it("is never taller than the room above when it opens there", () => {
    const low = { top: 150, bottom: 174, left: 40, width: 200 };
    const style = dropdownStyle(low, 190, viewport);

    expect(px(style, "max-height")).toBe(low.top - 8);
    expect(style).toContain("bottom:");
  });

  it("stays below when neither side has room but below has more", () => {
    const style = dropdownStyle({ top: 20, bottom: 44, left: 0, width: 100 }, 120, viewport);

    expect(style).toContain("top:");
    expect(style).not.toContain("bottom:");
  });
});

describe("a row added to a list", () => {
  const listSchema: SettingsSchema = {
    type: "object",
    properties: { sensai: { $ref: "#/$defs/SensAI" } },
    $defs: {
      SensAI: {
        type: "object",
        title: "SensAI",
        properties: { models: { type: "array", title: "Models", items: { $ref: "#/$defs/Entry" } } },
      },
      Entry: {
        type: "object",
        title: "Model",
        properties: {
          model_name: { type: "string", title: "Model Name" },
          retries: { type: "integer", title: "Retries", minimum: 1 },
          context_window: { anyOf: [{ type: "integer", minimum: 1 }, { type: "null" }], title: "Context Window" },
        },
      },
    },
  };

  it("starts an optional number empty and a required one at its minimum", () => {
    const state = createSettingsPanelState();
    state.settingsSections = parseSettingsSchema(listSchema, { sensai: { models: [] } }, {});
    state.addListItem("sensai.models");

    expect(serializeSettings(state.settingsSections)).toEqual({
      sensai: { models: [{ model_name: "", retries: 1, context_window: null }] },
    });
  });
});

describe("a setting stored as a fraction and edited as a percentage", () => {
  const percentSchema: SettingsSchema = {
    type: "object",
    properties: { sensai: { $ref: "#/$defs/SensAI" } },
    $defs: {
      SensAI: {
        type: "object",
        title: "SensAI",
        properties: {
          compact_at: {
            type: "number",
            title: "Compact At",
            minimum: 0.1,
            maximum: 1,
            default: 0.8,
            "x-widget": "percent",
          },
        },
      },
    },
  };
  const parse = (value: number) => parseSettingsSchema(percentSchema, { sensai: { compact_at: value } }, {});
  const field = (groups: SettingsGroup[]) => findSettingsField(groups, "sensai.compact_at")!;

  it("is shown in percent, with its bounds and default in percent too", () => {
    const shown = field(parse(0.75));
    expect(shown.widget).toBe("number");
    expect(shown.percent).toBe(true);
    expect([shown.value, shown.default, shown.minimum, shown.maximum]).toEqual([75, 80, 10, 100]);
  });

  it("shows a fraction that floating point cannot hold exactly as the percentage typed", () => {
    expect(field(parse(0.15)).value).toBe(15);
  });

  it("is saved as the fraction the setting holds", () => {
    const groups = parse(0.75);
    field(groups).value = 15;
    expect(serializeSettings(groups)).toEqual({ sensai: { compact_at: 0.15 } });
  });

  it("is checked and worded against its bounds in percent", () => {
    const shown = field(parse(0.75));
    shown.value = 5;
    expect(isFieldOutOfRange(shown)).toBe(true);
    expect(fieldRangeMessage(shown)).toBe("Must be between 10% and 100%");
    shown.value = 100;
    expect(isFieldOutOfRange(shown)).toBe(false);
  });

  it("leaves an ordinary number alone", () => {
    const verbose = findSettingsField(parseSettingsSchema(schema, values(), valueMeta), "general.verbose")!;
    expect(verbose.percent).toBeFalsy();
    expect(fieldRangeMessage(verbose)).toBe("Must be between 0 and 3");
  });
});

describe("the settings panel's markup", () => {
  const template = readFileSync(resolve(TEMPLATES_DIR, "partials/_settings_panel.html"), "utf-8");

  it("makes both kinds of select a settingsDropdown, which places its list and keeps it with its button", () => {
    expect(template.match(/x-data="settingsDropdown\(\)"/g)).toHaveLength(2);
    expect(template.match(/@click="toggle\(\)"/g)).toHaveLength(2);
    expect(template.match(/@scroll\.window\.capture="open && place\(\)"/g)).toHaveLength(2);
    expect(template.match(/@resize\.window="open && place\(\)"/g)).toHaveLength(2);
    expect(template).not.toContain("coords");
  });

  it("puts a % after the input of a percent setting, in a section and in a list row", () => {
    expect(template).toContain('<span x-show="{{ field_expr }}.percent"');
    expect(template).toContain('<span x-show="field.percent"');
  });

  it("marks the pane the lists scroll in, which hides a list whose button has scrolled out of it", () => {
    expect(template).toContain("<div data-settings-pane");
  });

  it("marks the hint bar for a list to measure its room from", () => {
    expect(template).toContain("<div data-settings-hint");
  });

  it("shows a list row's choice as the hint while the row is hovered or edited", () => {
    for (const event of ["@mouseenter", "@focusin"]) {
      expect(template).toContain(`${event}="$store.dojo.showSettingsHint($store.dojo.listRowHint(item, {{ list_expr }}))"`);
    }
    expect(template).toContain('@mouseleave="$store.dojo.hideSettingsHint()"');
  });

  it("shows a list row field's own description while it is hovered or edited, and its title in an empty number box", () => {
    expect(template).toContain(
      '@mouseenter="$store.dojo.showSettingsHint($store.dojo.listRowHint(item, {{ list_expr }}, field))"',
    );
    expect(template).toContain(
      '@focusin.stop="$store.dojo.showSettingsHint($store.dojo.listRowHint(item, {{ list_expr }}, field))"',
    );
    expect(template.match(/:placeholder="field\.title"/g)).toHaveLength(2);
  });

  it("draws a list row's number in the text fields' look, like the fields beside it", () => {
    const row = template.slice(template.indexOf("{% macro settings_list_rows"));
    const number = row.slice(row.indexOf("field.widget === 'number'"), row.indexOf("field.widget === 'toggle'"));
    expect(number).toContain('class="input-text w-full text-xs"');
    expect(number).not.toContain("input-number");
  });
});
