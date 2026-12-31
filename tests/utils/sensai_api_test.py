# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for how SensAI's docs agent looks things up in the Python API of the installed package: what it lists, how a search ranks it, how a class or method is written out, and where it links."""

import griffe
import pytest

import mujoco_mojo
import mujoco_mojo.runtime
import mujoco_mojo.utils
from mujoco_mojo.meta import DOCS_SOURCE_DIR
from mujoco_mojo.utils.sensai.tools.api_catalog import (
    ApiEntry,
    api_entries,
    read_api,
    search_api,
)
from mujoco_mojo.utils.sensai.tools.docs_catalog import SITE_URL


def found(query: str) -> list[str]:
    return [e.name for e in search_api(query)]


class TestWhatIsListed:
    @pytest.mark.parametrize(
        ("exporter", "short"),
        [
            (mujoco_mojo, "mojo"),
            (mujoco_mojo.utils, "mojo.utils"),
            (mujoco_mojo.runtime, "rt"),
        ],
    )
    def test_every_exported_class_and_function_can_be_read_by_its_short_name(
        self, exporter: object, short: str
    ) -> None:
        missing = [
            name
            for name in getattr(exporter, "__all__")
            if isinstance(getattr(exporter, name), type)
            and not read_api(f"{short}.{name}").startswith(f"{short}.{name} (")
            # a name two of the packages export goes by the first one's
            and not any(e.name.endswith(f".{name}") for e in api_entries())
        ]

        assert missing == []

    def test_every_entry_can_be_read(self) -> None:
        for entry in api_entries():
            assert read_api(entry.name).startswith(f"{entry.name} ("), entry.name

    def test_the_insides_of_the_dashboard_and_the_examples_are_left_out(self) -> None:
        paths = [e.path for e in api_entries()]

        assert not [
            p
            for p in paths
            if p.startswith(
                (
                    "mujoco_mojo.utils.layers",
                    "mujoco_mojo.utils.sensai",
                    "mujoco_mojo.examples",
                    "mujoco_mojo.templates",
                )
            )
        ]

    def test_nothing_private_is_listed(self) -> None:
        assert not [
            e.name for e in api_entries() if e.name.rsplit(".", 1)[-1][0] == "_"
        ]


class TestSearching:
    def test_a_class_is_found_by_the_words_its_name_joins(self) -> None:
        assert found("accelerometer sensor")[0] == "mojo.SensorAccelerometer"

    def test_a_class_ranks_above_its_own_methods(self) -> None:
        assert found("normal distribution")[0] == "mojo.NormalDistribution"

    def test_a_name_spelled_out_in_a_question_comes_up_first(self) -> None:
        hits = found("what is the path argument used for in with_unit_system?")

        assert "mujoco_mojo.utils.dataframe.MojoNamespace.with_unit_system" in hits[:2]

    def test_a_method_is_found_by_what_it_does(self) -> None:
        assert "mojo.Body.set_initial_velocity" in found("free joint initial velocity")

    @pytest.mark.parametrize("query", ["", "how do I", "zzzqqq"])
    def test_nothing_to_go_on_gives_nothing(self, query: str) -> None:
        assert search_api(query) == []


class TestReading:
    def test_a_class_lists_its_arguments_inherited_ones_included(self) -> None:
        text = read_api("mojo.SensorAccelerometer")

        assert text.startswith(
            "mojo.SensorAccelerometer (class)\nimport mujoco_mojo as mojo\n"
        )
        assert "Writes the MJCF element <accelerometer>." in text
        assert "- site: SiteName (required)\n    Site defining" in text
        assert "- name: SensorName | None = None\n    Name of the sensor." in text

    def test_a_base_class_says_which_classes_to_create(self) -> None:
        text = read_api("GeomBase")

        lead = "A base class, not one to create. Create one of these instead: "
        assert lead in text
        named = text.split(lead)[1].split("\n")[0].split(", ")
        assert {"mojo.GeomBox", "mojo.GeomSphere"} <= set(named)
        # ahead of the docstring, which a long class has cut short
        assert lead in read_api("GeomBase", limit=800)

    def test_a_class_that_others_extend_names_them(self) -> None:
        assert "Subclasses, which have what is here too: mojo.WorldBody" in read_api(
            "mojo.Body"
        )

    def test_a_root_class_does_not_list_nearly_everything(self) -> None:
        text = read_api("mujoco_mojo.mjcf.xml_model.XMLModel")

        assert "Create one of these" not in text
        assert "Subclasses, which have" not in text

    def test_a_class_variable_is_not_an_argument(self) -> None:
        text = read_api("mojo.SensorAccelerometer")

        assert "compiler_asset_dir" not in text
        assert "non_xml_fields" not in text

    def test_a_default_is_shown_without_the_field_around_it(self) -> None:
        text = read_api("mojo.Sensor")

        assert "- accelerometers: list[SensorAccelerometer] = list()" in text
        assert "Field(" not in text

    def test_a_method_comes_with_its_signature_and_docstring(self) -> None:
        text = read_api("mujoco_mojo.utils.dataframe.MojoNamespace.with_unit_system")

        assert "from mujoco_mojo.utils.dataframe import MojoNamespace" in text
        assert (
            "def with_unit_system(target: UnitSystem, *, path: Path | str | None = None"
            in text
        )
        assert "path: Path to the parquet file to read column metadata from." in text

    def test_a_runtime_class_is_written_the_way_the_docs_import_it(self) -> None:
        text = read_api("rt.RuntimeManager.step")

        assert "import mujoco_mojo.runtime as rt" in text
        assert "def step(state: MjState" in text

    def test_one_argument_of_a_class_can_be_read(self) -> None:
        text = read_api("mojo.Body.pose")

        assert text.startswith("mojo.Body.pose (value)")
        assert "pose: AnyPose" in text

    def test_an_enum_lists_its_members(self) -> None:
        assert "- CAPSULE = 'capsule': A capsule" in read_api("mojo.GeomType")

    def test_a_distribution_of_stochas_is_read_like_one_of_mojos_own(self) -> None:
        text = read_api("mojo.NormalDistribution")

        assert "- mu: float (required)\n    Mean value" in text
        assert "https://hydrowelder.github.io/stochas/" in text

    @pytest.mark.parametrize(
        "written",
        [
            "mojo.SensorAccelerometer",
            "SensorAccelerometer",
            "`mojo.SensorAccelerometer()`",
            "mujoco_mojo.SensorAccelerometer",
            "sensoraccelerometer",
        ],
    )
    def test_a_name_is_accepted_however_a_model_writes_it(self, written: str) -> None:
        assert read_api(written).startswith("mojo.SensorAccelerometer (class)")

    def test_a_method_the_class_lacks_points_to_the_one_that_has_it(self) -> None:
        text = read_api("MojoDataFrame.with_unit_system")

        assert "mojo.utils.MojoDataFrame has no `with_unit_system`" in text
        assert "mujoco_mojo.utils.dataframe.MojoNamespace.with_unit_system" in text

    def test_a_member_nothing_has_is_answered_with_what_the_class_has(self) -> None:
        text = read_api("rt.SignalManager.nope")

        assert "rt.SignalManager has no `nope`. It has: export_path" in text

    def test_a_name_two_things_have_is_answered_with_both(self) -> None:
        text = read_api("generate_records")

        assert (
            "mujoco_mojo.utils.post_processing.output_statistics.generate_records"
            in text
        )
        assert (
            "mujoco_mojo.utils.post_processing.input_histograms.generate_records"
            in text
        )

    def test_a_name_that_is_not_there_is_answered_with_the_closest(self) -> None:
        text = read_api("SensorAcelerometer")

        assert "There is nothing called 'SensorAcelerometer'" in text
        assert "mojo.SensorAccelerometer" in text

    def test_a_long_class_is_cut_with_how_to_read_one_member(self) -> None:
        text = read_api("mojo.Body", limit=600)

        assert len(text) < 1200
        assert 'read_api(name="mojo.Body.member")' in text


class TestLinks:
    def test_a_class_of_the_reference_links_to_its_anchor(self) -> None:
        assert (
            f"Link: {SITE_URL}reference/mujoco_mojo/runtime/load/"
            "#mujoco_mojo.runtime.load.PointToPointForce\n"
        ) in read_api("rt.PointToPointForce")

    def test_what_has_no_docstring_links_to_its_page(self) -> None:
        """The reference gives it no anchor."""
        # made up here, since any real class may be given a docstring
        entry = ApiEntry(
            name="mojo.Bare",
            path="mujoco_mojo.bare.Bare",
            module="mujoco_mojo.bare",
            kind="class",
            import_line="import mujoco_mojo as mojo",
            target=griffe.Class("Bare"),
        )

        assert entry.link == f"{SITE_URL}reference/mujoco_mojo/bare/"

    def test_a_model_element_links_to_its_source(self) -> None:
        """The site's reference leaves `mjcf` out, so a link there would go nowhere."""
        text = read_api("mojo.SensorAccelerometer")

        assert "https://github.com/Hydrowelder/mujoco-mojo/blob/" in text
        assert "src/mujoco_mojo/mjcf/mujoco_attr/sensor_attr/accelerometer.py#L" in text

    def test_the_reference_still_leaves_the_model_elements_out(self) -> None:
        config = (DOCS_SOURCE_DIR / "mkdocs.yml").read_text(encoding="utf-8")

        assert '- "mujoco_mojo.mjcf.*"' in config
