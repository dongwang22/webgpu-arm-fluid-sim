"""Bake the MuJoCo Menagerie Panda visual meshes into the browser's assets directory."""
import argparse
import array
import json
import math
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_SOURCE = PROJECT_DIR.parent / "mujoco-arm-lbm-dem" / "franka_emika_panda"
OUT_DIR = PROJECT_DIR / "assets"


def parse_obj(path: Path):
    pos = []
    norm = []
    verts = []
    idx = []
    vmap = {}
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("v "):
                p = line.split()
                pos.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("vn "):
                p = line.split()
                norm.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("f "):
                toks = line.split()[1:]
                poly = []
                for t in toks:
                    parts = t.split("/")
                    vi = int(parts[0]) - 1
                    ni = int(parts[2]) - 1 if len(parts) >= 3 and parts[2] else -1
                    p = pos[vi]
                    n = norm[ni] if 0 <= ni < len(norm) else (0.0, 0.0, 1.0)
                    key = (round(p[0], 5), round(p[1], 5), round(p[2], 5), round(n[0], 3), round(n[1], 3), round(n[2], 3))
                    id_ = vmap.get(key)
                    if id_ is None:
                        id_ = len(verts) // 8
                        verts.extend((p[0], p[1], p[2], n[0], n[1], n[2], 0.0, 0.0))
                        vmap[key] = id_
                    poly.append(id_)
                for k in range(1, len(poly) - 1):
                    idx.extend((poly[0], poly[k], poly[k + 1]))

    if not norm and idx:
        nv = len(verts) // 8
        acc = [[0.0, 0.0, 0.0] for _ in range(nv)]
        for t in range(0, len(idx), 3):
            a, b, c = idx[t], idx[t + 1], idx[t + 2]
            ax, ay, az = verts[a * 8], verts[a * 8 + 1], verts[a * 8 + 2]
            bx, by, bz = verts[b * 8], verts[b * 8 + 1], verts[b * 8 + 2]
            cx, cy, cz = verts[c * 8], verts[c * 8 + 1], verts[c * 8 + 2]
            ux, uy, uz = bx - ax, by - ay, bz - az
            vx, vy, vz = cx - ax, cy - ay, cz - az
            nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
            for k in (a, b, c):
                acc[k][0] += nx
                acc[k][1] += ny
                acc[k][2] += nz
        for k in range(nv):
            nx, ny, nz = acc[k]
            l = math.hypot(nx, ny, nz) or 1.0
            verts[k * 8 + 3] = nx / l
            verts[k * 8 + 4] = ny / l
            verts[k * 8 + 5] = nz / l
    return verts, idx


def bake(source_dir: Path):
    tree = ET.parse(source_dir / "panda.xml")
    root = tree.getroot()

    mats = {}
    for m in root.findall("./asset/material"):
        mats[m.attrib["name"]] = [float(x) for x in m.attrib["rgba"].split()]

    meshes_file = {}
    for m in root.findall("./asset/mesh"):
        f = m.attrib["file"]
        name = m.attrib.get("name", Path(f).stem)
        meshes_file[name] = source_dir / "assets" / f

    all_verts = array.array("f")
    all_indices = array.array("I")
    parts = []

    for li in range(8):
        lname = f"link{li}"
        body = root.find(f".//body[@name='{lname}']")
        if body is None:
            raise ValueError(f"Missing body '{lname}' in panda.xml")
        by_mat = {}
        for g in body.findall("./geom"):
            if g.attrib.get("class") != "visual":
                continue
            mname = g.attrib["mesh"]
            mat = g.attrib.get("material", "white")
            by_mat.setdefault(mat, []).append(meshes_file[mname])
        if not by_mat:
            raise ValueError(f"No visual meshes found for '{lname}' in panda.xml")
        for mat, files in by_mat.items():
            first_idx = len(all_indices)
            for fp in files:
                v, ix = parse_obj(fp)
                base_v = len(all_verts) // 8
                all_verts.extend(v)
                all_indices.extend(i + base_v for i in ix)
            idx_count = len(all_indices) - first_idx
            if idx_count > 0:
                parts.append({
                    "link": li,
                    "material": mat,
                    "rgba": mats.get(mat, [1.0, 1.0, 1.0, 1.0]),
                    "firstIndex": first_idx,
                    "indexCount": idx_count,
                })

    n_verts = len(all_verts) // 8
    n_indices = len(all_indices)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bin_path = OUT_DIR / "panda_links.bin"
    with bin_path.open("wb") as fh:
        fh.write(struct.pack("<II", n_verts, n_indices))
        all_verts.tofile(fh)
        all_indices.tofile(fh)

    manifest = {"nVerts": n_verts, "nIndices": n_indices, "parts": parts}
    (OUT_DIR / "panda_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Baked Franka Emika Panda CAD: {len(parts)} parts, {n_verts:,} verts, {n_indices // 3:,} tris, {bin_path.stat().st_size / 1e6:.2f} MB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source_dir", nargs="?", type=Path, default=DEFAULT_SOURCE,
        help="Path to franka_emika_panda containing panda.xml and assets/ "
             "(default: ../mujoco-arm-lbm-dem/franka_emika_panda relative to the project)",
    )
    source = parser.parse_args().source_dir.expanduser().resolve()
    if not (source / "panda.xml").is_file() or not (source / "assets").is_dir():
        parser.error(
            f"Expected panda.xml and an assets/ directory in {source}. "
            "Pass the path to MuJoCo Menagerie's franka_emika_panda directory."
        )
    try:
        bake(source)
    except (OSError, ET.ParseError, ValueError, KeyError, IndexError) as exc:
        parser.error(f"Could not bake Panda assets from {source}: {exc}")


if __name__ == "__main__":
    main()
