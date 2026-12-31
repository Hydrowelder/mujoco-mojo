# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The classes against the XML reference that ships with the installed MuJoCo.

An upgrade that adds an element or an attribute fails here until a class covers it or `scripts/mjcf_ignore.txt` says why not.
"""

import importlib
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def coverage() -> Iterator[SimpleNamespace]:
    scripts = str(Path(__file__).parents[2] / "scripts")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(scripts)
        checker = importlib.import_module("check_mjcf_spec_coverage")
        generator = importlib.import_module("gen_mjcf_reference_order")

        spec_by_name = checker.merge_by_bare_name(
            checker.parse_spec(generator.REFERENCE.read_text(encoding="utf-8"))
        )
        registry = checker.build_python_registry()
        yield SimpleNamespace(
            checker=checker,
            spec_by_name=spec_by_name,
            registry=registry,
            ignored=checker.load_ignore_file(),
        )


def test_every_element_of_the_reference_has_a_class(
    coverage: SimpleNamespace,
) -> None:
    missing = coverage.checker.find_unimplemented(
        set(coverage.spec_by_name), set(coverage.registry), coverage.ignored
    )

    assert not missing, (
        f"the reference has elements with no class: {missing}. Add a class, or add `unimplemented:<name>` to scripts/mjcf_ignore.txt with the reason"
    )


def test_every_class_is_an_element_of_the_reference(
    coverage: SimpleNamespace,
) -> None:
    extra = coverage.checker.find_untagged(
        set(coverage.spec_by_name), set(coverage.registry), coverage.ignored
    )

    assert not extra, (
        f"classes with a tag the reference does not have: {extra}. Remove it, or add `untagged:<tag>` to scripts/mjcf_ignore.txt with the reason"
    )


def test_every_attribute_of_the_reference_is_an_attribute_or_a_non_xml_field(
    coverage: SimpleNamespace,
) -> None:
    gaps = coverage.checker.find_coverage_gaps(
        coverage.spec_by_name, coverage.registry, coverage.ignored
    )

    assert not gaps, (
        f"the reference has attributes no class lists in `attributes` or `non_xml_fields`: { {k: sorted(v) for k, v in gaps.items()} }. Add each one to the classes of that tag, or add `coverage_gap:<tag>.<attr>` to scripts/mjcf_ignore.txt with the reason"
    )


def test_no_attribute_of_the_reference_is_kept_out_of_the_xml(
    coverage: SimpleNamespace,
) -> None:
    hidden = coverage.checker.find_hidden_attributes(
        coverage.spec_by_name, coverage.registry, coverage.ignored
    )

    assert not hidden, (
        f"the reference has attributes that a class lists in `non_xml_fields`, so they are never written: { {k: sorted(v) for k, v in hidden.items()} }. Move each to `attributes`, since `non_xml_fields` is for what the reference does not have, or add `non_xml_field:<tag>.<attr>` to scripts/mjcf_ignore.txt with the reason"
    )


def test_every_child_of_the_reference_has_a_field(coverage: SimpleNamespace) -> None:
    generator = importlib.import_module("gen_mjcf_reference_order")
    children = coverage.checker.spec_children(
        generator.REFERENCE.read_text(encoding="utf-8")
    )

    gaps = coverage.checker.find_child_gaps(
        children, coverage.registry, coverage.ignored
    )

    assert not gaps, (
        f"the reference has child elements that no class of the parent has a field for: {gaps}. Add the field to `children`, or add `child_gap:<parent>.<child>` to scripts/mjcf_ignore.txt with the reason"
    )


def test_no_ignore_entry_is_left_over(coverage: SimpleNamespace) -> None:
    """An entry stays behind once the thing it excused is fixed, and would then excuse the next one that breaks the same way."""
    checker = coverage.checker
    generator = importlib.import_module("gen_mjcf_reference_order")
    ignored = checker.load_ignore_file()
    names, tags = set(coverage.spec_by_name), set(coverage.registry)

    checker.find_unimplemented(names, tags, ignored)
    checker.find_untagged(names, tags, ignored)
    checker.find_coverage_gaps(coverage.spec_by_name, coverage.registry, ignored)
    checker.find_hidden_attributes(coverage.spec_by_name, coverage.registry, ignored)
    checker.find_child_gaps(
        checker.spec_children(generator.REFERENCE.read_text(encoding="utf-8")),
        coverage.registry,
        ignored,
    )
    # the other categories are checked by the script, which also lists them
    unused = checker.unused_ignores(
        ignored,
        [
            "unimplemented",
            "untagged",
            "coverage_gap",
            "non_xml_field",
            "no_attributes",
            "child_gap",
        ],
    )

    assert not unused, (
        f"entries in scripts/mjcf_ignore.txt that excuse nothing: {unused}. Delete them"
    )


def test_an_ignore_entry_that_excuses_nothing_is_reported(
    coverage: SimpleNamespace,
) -> None:
    checker = coverage.checker
    ignored = {"unimplemented": checker.IgnoreSet(["used", "left"])}
    assert "used" in ignored["unimplemented"]

    assert checker.unused_ignores(ignored) == ["unimplemented:left"]


def test_the_checks_notice_a_missing_child(coverage: SimpleNamespace) -> None:
    gaps = coverage.checker.find_child_gaps(
        {"body": ["geom", "not_an_element"]}, coverage.registry, coverage.ignored
    )

    assert gaps == {"body": ["not_an_element"]}


def test_the_checks_notice_an_attribute_kept_out_of_the_xml(
    coverage: SimpleNamespace,
) -> None:
    name = "geom"
    registry = {
        **coverage.registry,
        name: {**coverage.registry[name], "non_xml": {"size"}},
    }

    hidden = coverage.checker.find_hidden_attributes(
        coverage.spec_by_name, registry, coverage.ignored
    )

    assert hidden[name] == {"size"}


def test_the_checks_notice_a_missing_attribute(coverage: SimpleNamespace) -> None:
    """A check that cannot fail proves nothing, so take an attribute away from the registry and see it reported."""
    name = "geom"
    covered = coverage.registry[name]["covered"]
    registry = {
        **coverage.registry,
        name: {**coverage.registry[name], "covered": covered - {"size"}},
    }

    gaps = coverage.checker.find_coverage_gaps(
        coverage.spec_by_name, registry, coverage.ignored
    )

    assert gaps[name] == {"size"}
