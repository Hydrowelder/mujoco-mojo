# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""There are a lot of sensors. It would take a large amount of time to make them all by hand. So this script helps to template a file to copy many times."""

from pathlib import Path


def make_sensors() -> None:
    """Writes a starting file for each sensor that has none."""
    # template_text = Path(__file__).with_name("sensor_template.py.tmpl").read_text()

    sensor_attr_folder = (
        Path.cwd() / "src" / "mujoco_mojo" / "mjcf" / "mujoco_attr" / "sensor_attr"
    )
    if not sensor_attr_folder.is_dir():
        raise NotADirectoryError(sensor_attr_folder)

    paths = [
        sensor_attr_folder / p
        for p in Path(__file__).with_name("filestomake.txt").read_text().splitlines()
    ]

    # for testing I throw out all but two
    # paths = [paths[0], paths[1]]
    for_init = []
    for path in paths:
        name = path.stem

        # t = Template(template_text)
        # output = t.substitute(
        #     name_pascal=name.capitalize(),
        #     name_lower=name.lower(),
        # )
        # path.write_text(output)

        for_init.append({"name": name, "obj_name": f"Sensor{name.capitalize()}"})

    # write __init__.py
    init_top_str = ""
    init_all_str = "__all__=[\n"

    import_str = ""
    for init in for_init:
        init_top_str += f"from .{init['name']} import {init['obj_name']}\n"
        init_all_str += f'"{init["obj_name"]}",\n'

        # make it faster to bulk import
        import_str += f"from mujoco_mojo.mjcf.mujoco_attr.sensor_attr.{init['name']} import {init['obj_name']}\n"

    init_all_str += "\n]"

    # init_str = init_top_str + init_all_str
    # paths[0].with_stem("__init__").write_text(init_str)

    print(import_str)


raise Exception(
    "This script has been cofigured to automatically error since I have already used it. Running it runs the risk of overwriting a tremendous amount of work.",
)

make_sensors()  # NOSONAR(S1763) this code is intentionally not reachable for the reason stated above. Elected to keep it since it may be helpful at a later date.
