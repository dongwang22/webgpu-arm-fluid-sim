# Franka Emika Panda model

[`panda_links.bin`](panda_links.bin) and [`panda_manifest.json`](panda_manifest.json)
are derived from the [Franka Emika Panda model in MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda),
based on [Franka Emika's robot description](https://github.com/frankaemika/franka_ros/tree/develop/franka_description).
These two files are distributed under the [Apache License 2.0](LICENSE-Panda.txt).

This project’s [conversion script](../bake_panda_assets.py) selects the visual
meshes for `link0` through `link7`, triangulates faces and deduplicates vertices.
It packs the geometry into a binary buffer and records the link, material,
color and index range for each part in the JSON manifest.
