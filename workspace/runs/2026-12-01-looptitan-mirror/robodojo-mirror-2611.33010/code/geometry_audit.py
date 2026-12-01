"""Geometry and rendering audit of the released RoboDojo-Mirror package.

Loads the repository's own pure-Python geometry (no Isaac Sim needed), recomputes
the dual-panel placement law, exercises the single-mirror far-edge clamp on
synthetic points, and derives the virtual-image positions the policies would see.
It also traces how the three placement-revision strings map onto the released
code paths, and records the paper-versus-code differences.

Run: uv run --with numpy python3 geometry_audit.py --repo <path to robodojo-mirror>
"""

import argparse
import hashlib
import inspect
import json
import math
import re
import subprocess
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN_DIR = HERE.parents[1]
WORKSPACE = HERE.parents[3]
DEFAULT_REPO = WORKSPACE / "code" / "robodojo-mirror"


def rel(path):
    try:
        return str(path.resolve().relative_to(WORKSPACE))
    except ValueError:
        return str(path)
DEFAULT_ASSETS = RUN_DIR / "assets"

OFFSET = 0.05
SQRT2 = math.sqrt(2.0)


def load_modules(repo):
    src = repo / "src" / "robodojo_mirror"
    for name, path in (("robodojo_mirror", src),
                       ("robodojo_mirror.scenes", src / "scenes"),
                       ("robodojo_mirror.tasks", src / "tasks")):
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module
    import robodojo_mirror.config as config
    import robodojo_mirror.scenes.geometry as geometry

    spec_repro = None
    import importlib.util
    repro_path = repo / "paper_repro" / "scenes.py"
    spec_repro = importlib.util.spec_from_file_location("paper_repro_scenes", repro_path)
    repro = importlib.util.module_from_spec(spec_repro)
    spec_repro.loader.exec_module(repro)
    return config, geometry, repro


def normalise(source):
    lines = [line.strip() for line in source.splitlines() if line.strip()]
    return "\n".join(lines)


def source_fingerprint(fn):
    """Fingerprint the function body as an AST, ignoring formatting and the docstring."""
    import ast
    import textwrap
    node = ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]
    if (node.body and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)):
        node.body = node.body[1:]
    return hashlib.sha256(ast.dump(node).encode()).hexdigest()


def dual_analysis(geometry, repro, config_mod, points, table_center, table_size):
    robot, objects = points
    before = ([tuple(p) for p in robot], [tuple(p) for p in objects])
    cfg = config_mod.MirrorConfig(condition="dual_mirror")
    v1 = geometry.panel_specs(table_center, table_size, robot, objects, cfg)

    revision = json.loads((Path(geometry.__file__).resolve().parents[3]
                           / "configs" / "corrected_dual.json").read_text())
    v2 = repro.corrected_dual_specs(table_center, table_size, robot, objects, revision)

    all_points = [tuple(p) for p in robot] + [tuple(p) for p in objects]
    left_line = max(y - x for x, y, _ in all_points) + SQRT2 * OFFSET
    right_line = max(y + x for x, y, _ in all_points) + SQRT2 * OFFSET
    seam_x, seam_y = (right_line - left_line) / 2, (left_line + right_line) / 2
    top = table_center[2] + table_size[2] / 2

    specs = []
    for name, spec, normal in (("left", v2[0], (-SQRT2 / 2, SQRT2 / 2, 0.0)),
                               ("right", v2[1], (SQRT2 / 2, SQRT2 / 2, 0.0))):
        sx, sy, sz = spec["seam"]
        distances = [((sx - x) * normal[0] + (sy - y) * normal[1]) for x, y, _ in all_points]
        binding = min(range(len(distances)), key=lambda i: distances[i])
        length = math.dist(spec["endpoint"], spec["seam"])
        bearing = math.degrees(math.atan2(spec["normal"][1], spec["normal"][0]))
        qx, qy, qz, qw = spec["quaternion_xyzw"]
        stored_yaw = math.degrees(2 * math.atan2(qz, qw))
        specs.append({
            "name": name,
            "normal": list(spec["normal"]),
            "seam": list(spec["seam"]),
            "endpoint": list(spec["endpoint"]),
            "center": list(spec["center"]),
            "half_extent": list(spec["half_extent"]),
            "length_m": length,
            "normal_bearing_deg": bearing,
            "spec_yaw_deg": stored_yaw,
            "clearance_m": distances[binding],
            "min_clearance_point": list(all_points[binding]),
            "max_clearance_m": max(distances),
            "panel_top_z": spec["center"][2] + spec["half_extent"][2],
            "reflective_face_contains_seam": abs(
                ((spec["center"][0] - sx) * normal[0]
                 + (spec["center"][1] - sy) * normal[1])
                - spec["half_extent"][1]) < 1e-12,
        })

    checks = {
        "seam_shared": v2[0]["seam"] == v2[1]["seam"],
        "normals_perpendicular": abs(sum(a * b for a, b in
                                         zip(v2[0]["normal"], v2[1]["normal"]))) < 1e-12,
        "seam_matches_closed_form": abs(v2[0]["seam"][0] - seam_x) < 1e-12
                                    and abs(v2[0]["seam"][1] - seam_y) < 1e-12,
        "left_line_matches_closed_form": abs(v2[0]["endpoint"][1] - v2[0]["endpoint"][0]
                                              - left_line) < 1e-12,
        "right_line_matches_closed_form": abs(v2[1]["endpoint"][1] + v2[1]["endpoint"][0]
                                               - right_line) < 1e-12,
        "left_endpoint_at_table_left_edge":
            abs(v2[0]["endpoint"][0] - (table_center[0] - table_size[0] / 2)) < 1e-12,
        "right_endpoint_at_table_right_edge":
            abs(v2[1]["endpoint"][0] - (table_center[0] + table_size[0] / 2)) < 1e-12,
        "min_clearance_equals_offset":
            all(abs(spec["clearance_m"] - OFFSET) < 1e-9 for spec in specs),
        "inputs_not_mutated": before == ([tuple(p) for p in robot],
                                         [tuple(p) for p in objects]),
    }

    v1_vs_v2 = {
        "xy_identical": all(abs(a - b) < 1e-12 for s1, s2 in zip(v1, v2)
                            for a, b in zip(s1["center"][:2], s2["center"][:2])),
        "v1_panel_height_m": 2 * v1[0]["half_extent"][2],
        "v2_panel_height_m": 2 * v2[0]["half_extent"][2],
        "v1_center_z": v1[0]["center"][2],
        "v2_center_z": v2[0]["center"][2],
        "same_function": source_fingerprint(geometry.corrected_dual_specs)
                         == source_fingerprint(repro.corrected_dual_specs),
    }

    narrow_table = None
    try:
        repro.corrected_dual_specs(table_center, [0.16, table_size[1], table_size[2]],
                                   robot, objects, revision)
        narrow_table = {"raised": False}
    except ValueError as exc:
        narrow_table = {"raised": True, "message": str(exc)}

    law = {
        "left_plane": "y - x = max(y - x over robot+object vertices) + sqrt(2)*offset",
        "right_plane": "y + x = max(y + x over robot+object vertices) + sqrt(2)*offset",
        "seam": "intersection of the two planes, at height table_top",
        "clearance": "signed distance from each vertex to the reflective face; minimum equals offset by construction",
        "arm_length": "distance from the seam to the table's side edge along the arm (sqrt(2)*|x_edge - seam_x|)",
        "left_line_value": left_line,
        "right_line_value": right_line,
        "seam_xy": [seam_x, seam_y],
        "table_top_z": top,
    }

    return {
        "table_center": list(table_center),
        "table_size": list(table_size),
        "robot_points": [list(p) for p in robot],
        "object_points": [list(p) for p in objects],
        "law": law,
        "panels_v2": specs,
        "checks": checks,
        "v1_vs_v2": v1_vs_v2,
        "narrow_table_width_0_16": narrow_table,
    }


def single_analysis(geometry, config_mod, table_center, table_size, robot, objects):
    cfg = config_mod.MirrorConfig(condition="single_mirror")
    cases = []
    for object_y in (2.30, 2.48, 2.45):
        spec = geometry.panel_specs(table_center, table_size, [tuple(robot[0])],
                                    [(0.0, object_y, 0.5)], cfg)[0]
        cases.append({
            "object_y_m": object_y,
            "support_y_m": max(robot[0][1], object_y),
            "requested_y_m": max(robot[0][1], object_y) + OFFSET,
            "far_edge_y_m": spec["far_edge_y_m"],
            "seam_y_m": spec["seam"][1],
            "clearance_m": spec["clearance_m"],
            "requested_clearance_m": spec["requested_clearance_m"],
            "clamped_to_far_edge": spec["clamped_to_far_edge"],
            "panel_height_m": 2 * spec["half_extent"][2],
        })
    tall = geometry.panel_specs(table_center, table_size, [(0.0, 2.0, 2.0)],
                                [(0.2, 2.2, 0.5)], cfg)[0]
    return {
        "table_center": list(table_center),
        "table_size": list(table_size),
        "rule": "rear = min(max(robot,object)_y + 5cm, table far edge); panel height = max(1.3, max_z - table_top + 5cm)",
        "cases": cases,
        "tall_point_height_m": 2 * tall["half_extent"][2],
        "single_revision_label": cfg.revision,
    }


def reflect(point, seam, normal):
    d = sum((point[i] - seam[i]) * normal[i] for i in range(3))
    return [point[i] - 2 * d * normal[i] for i in range(3)], d


def virtual_images(dual):
    left = next(s for s in dual["panels_v2"] if s["name"] == "left")
    right = next(s for s in dual["panels_v2"] if s["name"] == "right")
    seam, n_left, n_right = left["seam"], left["normal"], right["normal"]
    object_point = dual["object_points"][0]
    first, d_left = reflect(object_point, seam, n_left)
    second, _ = reflect(first, seam, n_right)
    # 180 degree rotation about the vertical line through the seam
    dx, dy = object_point[0] - seam[0], object_point[1] - seam[1]
    rotated = [seam[0] - dx, seam[1] - dy, object_point[2]]
    top = dual["law"]["table_top_z"]
    object_height = 0.10
    centre_z = top + object_height / 2
    image_z = 2 * top - centre_z
    outward = sum((first[i] - seam[i]) * n_left[i] for i in range(3))
    return {
        "vertical_mirror": {
            "object_point": object_point,
            "signed_distance_to_left_face_m": d_left,
            "first_order_image": first,
            "lateral_displacement_m": 2 * abs(d_left),
            "image_outward_side_of_face_m": outward,
            "image_behind_reflective_face": outward > 0,
            "canonical_parallel_plane": {
                "object_distance_in_front_m": 0.20,
                "image_distance_behind_plane_m": 0.20,
                "lateral_displacement_m": 0.40,
                "note": "a vertical plane with the object 20 cm in front puts the image 20 cm behind it, 40 cm from the object",
            },
        },
        "dual_second_order": {
            "image_by_two_reflections": second,
            "image_by_180deg_rotation": rotated,
            "rotation_equivariance_error_m": math.dist(second, rotated),
            "rule": "two perpendicular mirrors: the second-order image is the object rotated 180 deg about the vertical seam axis",
        },
        "tabletop_mirror": {
            "surface_z": top,
            "object_height_m": object_height,
            "object_centre_z": centre_z,
            "image_centre_z": image_z,
            "sink_below_surface_m": top - image_z,
            "separation_m": centre_z - image_z,
            "note": "If a policy aims at the mirrored footprint on the surface (z = table top), its reference is h/2 below the object centre; the exact virtual image is a further h/2 below the surface.",
        },
    }


def revision_audit(repo, config_mod, geometry_module_path):
    strings = {
        "independent_normal_5cm_v1": {
            "file": "src/robodojo_mirror/config.py:10",
            "role": "REVISION constant, returned by MirrorConfig.revision for dual_mirror / dual_panel when clearance is 5 cm",
            "geometry": "panel_specs -> corrected_dual_specs (same function object as the v2 path), height from MirrorConfig.height_m",
        },
        "independent_robot_object_normal_5cm_v2": {
            "file": "configs/corrected_dual.json:2",
            "role": "protocol_revision used when paper_repro.evaluate is called with --corrected-dual",
            "geometry": "paper_repro/scenes.py corrected_dual_specs, height from panel_height_m = 1.3",
        },
        "paper": {
            "file": "configs/paper_main.json:3",
            "role": "label attached to every main-table episode; metrics.py refuses any other label",
            "geometry": "none published: scene_settings returns only the label, no panel specs; the historical dual geometry is absent from the repository",
        },
    }

    def run(args):
        result = subprocess.run([sys.executable, "-m", "paper_repro.evaluate", *args],
                                cwd=repo, capture_output=True, text=True, check=True)
        return json.loads(result.stdout)

    base = ["--policy", "wall_oss", "--task", "cover_blocks",
            "--condition", "dual_mirror", "--layout", "0", "--seed", "0"]
    plain = run(base)
    corrected = run(base + ["--corrected-dual"])
    diff = {key: {"paper": plain[key], "corrected": corrected[key]}
            for key in plain if plain[key] != corrected[key]}

    dual_panel = run(["--policy", "wall_oss", "--task", "cover_blocks",
                      "--condition", "dual_panel", "--layout", "0", "--seed", "0"])
    mirror_geometry = run(["--policy", "wall_oss", "--task", "cover_blocks",
                           "--condition", "dual_mirror", "--layout", "0", "--seed", "0"])
    return {
        "strings": strings,
        "strings_present": {s: bool(re.compile(re.escape(s)).search(
            (repo / "src").joinpath("robodojo_mirror", "config.py").read_text()
            + (repo / "configs" / "paper_main.json").read_text()
            + (repo / "configs" / "corrected_dual.json").read_text())) for s in strings},
        "evaluate_same_case": {
            "case": base,
            "difference": diff,
            "identical_geometry_field": plain["geometry"] == corrected["geometry"],
            "conclusion": "with and without --corrected-dual the emitted case plan differs only in placement_revision",
        },
        "mirror_vs_panel_plan": {
            "mirror": mirror_geometry,
            "panel": dual_panel,
            "same_geometry_field": mirror_geometry["geometry"] == dual_panel["geometry"],
            "material_differs": mirror_geometry["material"] != dual_panel["material"],
        },
    }


def render_audit(repo):
    rendering = (repo / "src" / "robodojo_mirror" / "backend" / "rendering.py").read_text()
    usd = (repo / "src" / "robodojo_mirror" / "backend" / "usd.py").read_text()
    return {
        "mirror_pixels_mask": "instance_id_segmentation_fast, prim path must contain '/ReflectingSurface'",
        "mirror_second_pass": "128 spp path tracing + feathered alpha composite (distance_transform_edt / 1.5), non-mirror pixels asserted unchanged",
        "panel_second_pass": "none: PanelSurface never matches the '/ReflectingSurface' mask, so the mask is empty and the second pass is skipped",
        "mirror_material": "UsdPreviewSurface metallic=1, roughness=0",
        "panel_material": "UsdPreviewSurface diffuse=(0.85,0.85,0.85), metallic=0, roughness=0.65, no texture asset",
        "consequence": "a mirror scene and its panel control differ by the renderer path as well as by reflectivity; the paper text mentions only the matte granite appearance",
        "code_evidence": {
            "rendering_mask": [line.strip() for line in rendering.splitlines()
                               if "ReflectingSurface" in line][:2],
            "rendering_spp": [line.strip() for line in rendering.splitlines()
                              if "pathtracing/spp" in line][:2],
            "panel_material": [line.strip() for line in usd.splitlines()
                               if "metallic" in line][:1],
        },
    }


def paper_vs_code(dual, single, revisions, render, repo):
    return [
        {
            "topic": "双重镜面偏移语义",
            "paper": "§3.2: shift the panels by 5 cm away from the robot relative to their initial construction positions",
            "code": f"src/robodojo_mirror/scenes/geometry.py:25-26 anchors each plane at max(y∓x)+sqrt(2)*5cm over robot+object vertices, so the 5 cm is a minimum perpendicular clearance from the nearest vertex, not an increment over the original construction position",
            "consequence": "an unpublished baseline placement cannot be reconstructed from the 5 cm number alone",
        },
        {
            "topic": "历史 dual 几何未发布",
            "paper": "main-table results carry placement_revision 'paper'",
            "code": "configs/paper_main.json only supplies the label; the sole dual geometry implementation is corrected_dual_specs, whose own docstring says 'revised dual-panel placement'. docs/reproduction.md:11 confirms historical results use 'paper' and corrected results must stay separate",
            "consequence": "the exact panel placement that produced Tables 1-2 cannot be recomputed from the repository",
        },
        {
            "topic": "同一实现、三个标签",
            "paper": "Tables 1-2 and the panel controls are reported as one protocol",
            "code": "independent_normal_5cm_v1 (config.py) and independent_robot_object_normal_5cm_v2 (corrected_dual.json) call the same 30-line function; the only difference is the panel height source (0.8 m vs 1.3 m). The 'paper' label carries no geometry at all",
            "consequence": "the revision string is bookkeeping; v1 and v2 differ by panel height only",
        },
        {
            "topic": "dual 面板高度",
            "paper": "not stated in the main text; §A.1 discusses included angle only",
            "code": "MirrorConfig defaults dual_mirror / dual_panel to height 0.8 m; configs/corrected_dual.json sets 1.3 m for the same function",
            "consequence": "the published dual control has two different heights depending on the entry point; neither is documented as the paper value",
        },
        {
            "topic": "single 镜的 5 cm 可能小于 5 cm",
            "paper": "§3.2: shift by 5 cm; 'This placement does not guarantee collision-free execution'",
            "code": "geometry.py:82-94 rear = min(max_y+5cm, table far edge); clearance_m can fall to 2 cm with clamped_to_far_edge=True (reproduced in single_analysis)",
            "consequence": "the requested clearance is an upper bound; near-edge layouts run with less",
        },
        {
            "topic": "面板材质",
            "paper": "§C.2: light-colored, matte granite texture; no condition-specific physics overrides",
            "code": "usd.py:28-37 builds a flat UsdPreviewSurface (0.85 grey, metallic 0, roughness 0.65); no texture asset is bound",
            "consequence": "the released panel is a uniform grey slab, not a granite-textured one",
        },
        {
            "topic": "mirror 与 panel 的渲染路径不同",
            "paper": "the control is described as a geometry-matched non-reflective panel",
            "code": "rendering.py composites a 128 spp path-traced pass into pixels masked as '/ReflectingSurface'; PanelSurface never enters that mask, so panels are captured without the second pass",
            "consequence": "mirror vs panel also differs by renderer (noise, denoiser, specular model), a confound the paper does not discuss",
        },
        {
            "topic": "镜面渲染的分辨率与累积",
            "paper": "not discussed",
            "code": "cached path tracing with resetPtAccumOnAnimTimeChange=True and denoiser blendFactor 0; a fresh 128 spp solve per capture",
            "consequence": "mirror frames are temporally denoised stills; real-time panel frames are not, so temporal cues differ",
        },
    ]


def make_figure(dual, single, images, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.gridspec import GridSpec

    available = {f.name for f in font_manager.fontManager.ttflist}
    cjk = next((name for name in ("Noto Sans CJK SC", "Noto Sans CJK JP",
                                  "Noto Serif CJK SC", "WenQuanYi Zen Hei")
                if name in available), None)
    if cjk:
        plt.rcParams["font.sans-serif"] = [cjk, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(12.4, 7.0))
    grid = GridSpec(2, 2, width_ratios=(1.5, 1.0), height_ratios=(1, 1),
                    figure=fig, wspace=0.22, hspace=0.42)

    # --- left: top view of the Lambda footprint ------------------------------
    ax = fig.add_subplot(grid[:, 0])
    tx, ty, tz = dual["table_center"]
    width, depth, _ = dual["table_size"]
    ax.add_patch(plt.Rectangle((tx - width / 2, ty - depth / 2), width, depth,
                               facecolor="#f6f1e7", edgecolor="#c9bfa9", lw=1.2, zorder=0))
    ax.text(tx, ty - depth / 2 + 0.06, "桌面（顶视）", fontsize=8.5, color="#8a7f6d",
            ha="center", va="bottom")
    robot = dual["robot_points"]
    objects = dual["object_points"]
    ax.scatter([p[0] for p in robot], [p[1] for p in robot], s=26, c="#2c5f8a",
               label="robot 顶点", zorder=3)
    ax.scatter([p[0] for p in objects], [p[1] for p in objects], s=34, c="#2e7d32",
               marker="s", label="task-object 顶点", zorder=3)
    for spec in dual["panels_v2"]:
        sx, sy = spec["seam"][:2]
        ex, ey = spec["endpoint"][:2]
        ax.plot([sx, ex], [sy, ey], color="#111827", lw=3.2, solid_capstyle="round",
                zorder=4, label="反射面（镜面板）" if spec["name"] == "left" else None)
        ax.annotate("", xy=(sx + spec["normal"][0] * 0.22, sy + spec["normal"][1] * 0.22),
                    xytext=(sx, sy),
                    arrowprops=dict(arrowstyle="-|>", color="#6b7280", lw=1.2))
        ax.text(sx + spec["normal"][0] * 0.26, sy + spec["normal"][1] * 0.26,
                f"n_{spec['name']}", fontsize=8.5, color="#6b7280")
    seam = dual["panels_v2"][0]["seam"]
    ax.plot([seam[0]], [seam[1]], "o", ms=8, color="#c0392b", zorder=5)
    ax.text(seam[0] - 0.03, seam[1] + 0.05, f"seam ({seam[0]:.2f}, {seam[1]:.2f})",
            fontsize=8.4, color="#7b241c", ha="right", va="bottom")
    left = dual["panels_v2"][0]
    px, py, _ = left["min_clearance_point"]
    nx, ny, _ = left["normal"]
    foot = (px - nx * left["clearance_m"], py - ny * left["clearance_m"])
    ax.plot([px, foot[0]], [py, foot[1]], color="#c0392b", lw=1.4, ls=(0, (4, 2)))
    ax.plot([foot[0]], [foot[1]], "o", ms=4.5, color="#c0392b")
    ax.annotate(f"最小 clearance = {left['clearance_m'] * 100:.1f} cm\n"
                f"（约束顶点 ({px:.2f}, {py:.2f})）",
                xy=((px + foot[0]) / 2, (py + foot[1]) / 2), xytext=(26, -34),
                textcoords="offset points", fontsize=8.4, color="#7b241c",
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.0))
    ax.text(0.015, 0.975,
            "left:  y − x = max(y−x) + √2·5cm\n"
            "right: y + x = max(y+x) + √2·5cm\n"
            "两臂长度由桌宽截断，端点落在左右桌边",
            transform=ax.transAxes, fontsize=8.4, color="#1f2937", va="top",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#d1d5db", lw=0.8))
    ax.set_xlim(tx - width / 2 - 0.08, tx + width / 2 + 0.08)
    ax.set_ylim(min(ey for _, ey, _ in [s["endpoint"] for s in dual["panels_v2"]]) - 0.35,
                ty + depth / 2 + 0.75)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)", fontsize=9)
    ax.set_ylabel("y (m)", fontsize=9)
    ax.legend(loc="lower right", fontsize=8.0, frameon=False)
    ax.set_title("dual 镜的 Λ 形足印：两镜在桌面上方交于 seam，各沿法线退到离最近顶点 5 cm",
                 fontsize=9.8, loc="left", pad=10)
    ax.grid(color="#eef0f3", lw=0.7)
    ax.set_axisbelow(True)

    # --- top right: vertical mirror virtual image (canonical parallel plane) ---
    ax2 = fig.add_subplot(grid[0, 1])
    mirror_y, object_y = 0.45, 0.25
    d = mirror_y - object_y
    image_y = 2 * mirror_y - object_y
    ax2.axhline(mirror_y, color="#111827", lw=3.0)
    ax2.text(-0.36, mirror_y + 0.035, "竖镜反射面（y = %.2f）" % mirror_y, fontsize=8.4,
             color="#111827")
    ax2.plot([-0.15], [-0.05], "o", ms=7, color="#2c5f8a")
    ax2.text(-0.13, -0.12, "机器人", fontsize=8.2, color="#2c5f8a")
    ax2.plot([0.18], [object_y], "s", ms=9, color="#2e7d32")
    ax2.text(0.22, object_y - 0.06, "真实物体", fontsize=8.2, color="#2e7d32")
    ax2.plot([0.18], [image_y], "s", ms=9, mfc="none", mec="#c0392b")
    ax2.text(0.22, image_y + 0.02, "一阶虚像（镜后）", fontsize=8.2, color="#c0392b",
             va="bottom")
    ax2.annotate("", xy=(0.18, object_y), xytext=(0.18, image_y),
                 arrowprops=dict(arrowstyle="<->", color="#c0392b", lw=1.1, ls="--"))
    ax2.text(0.24, image_y - 0.07, f"横向 2d = {2 * d * 100:.0f} cm",
             fontsize=8.4, color="#c0392b", ha="left", va="center")
    ax2.annotate("", xy=(0.18, image_y - 0.02), xytext=(-0.14, -0.03),
                 arrowprops=dict(arrowstyle="-|>", color="#2c5f8a", lw=1.4,
                                 connectionstyle="arc3,rad=0.28"))
    ax2.text(-0.36, 0.36, "策略朝虚像伸手\n→ 抓空 + 撞镜", fontsize=8.2, color="#2c5f8a",
             va="top")
    ax2.set_xlim(-0.38, 0.52)
    ax2.set_ylim(-0.20, 0.74)
    ax2.set_title("竖镜：虚像在镜后 d 处，与实体横向相差 2d",
                  fontsize=10.0, loc="left")
    ax2.set_xlabel("x (m)", fontsize=8.5)
    ax2.set_ylabel("y (m)", fontsize=8.5)
    ax2.tick_params(labelsize=7.6)
    ax2.grid(color="#eef0f3", lw=0.7)
    ax2.set_axisbelow(True)

    # --- bottom right: tabletop mirror side view -----------------------------
    ax3 = fig.add_subplot(grid[1, 1])
    top = images["tabletop_mirror"]["surface_z"]
    h = images["tabletop_mirror"]["object_height_m"]
    ax3.axhline(top, color="#8a7f6d", lw=2.4)
    ax3.fill_between([-0.22, 0.98], top - 0.30, top, color="#eee9df", zorder=0)
    ax3.text(-0.20, top - 0.26, "桌面（剖面）", fontsize=8.0, color="#8a7f6d")
    ax3.add_patch(plt.Rectangle((0.34, top), 0.10, h, facecolor="#2e7d32", alpha=0.85,
                               zorder=2))
    ax3.add_patch(plt.Rectangle((0.34, top - h), 0.10, h, facecolor="none",
                               edgecolor="#c0392b", lw=1.2, ls="--", zorder=2))
    ax3.text(0.39, top + h + 0.025, "真实物体 h = 10 cm", fontsize=8.2, va="bottom",
             ha="center", color="#2e7d32")
    ax3.text(0.39, top - h - 0.035, "虚像中心 = 台面下 h/2", fontsize=8.2, va="top",
             ha="center", color="#c0392b")
    ax3.annotate("", xy=(0.22, top + 0.01), xytext=(0.10, top + 0.22),
                 arrowprops=dict(arrowstyle="-|>", color="#2c5f8a", lw=1.4))
    ax3.text(-0.20, top + 0.24, "把台面上的镜像足印\n当作目标 → 参考点低 h/2",
             fontsize=8.2, color="#2c5f8a")
    ax3.set_xlim(-0.22, 0.98)
    ax3.set_ylim(top - 0.30, top + 0.40)
    ax3.set_xlabel("水平位置（示意）", fontsize=8.5)
    ax3.set_ylabel("z (m)", fontsize=8.5)
    ax3.tick_params(labelsize=7.6)
    ax3.set_title("台面镜：虚像关于台面对称，中心下沉 h/2；与真实中心相距 h",
                  fontsize=10.0, loc="left")

    fig.suptitle("几何审计：Λ 形双镜落位、5 cm clearance 与虚像落点", fontsize=13, y=0.985)
    fig.text(0.5, 0.012,
             f"single 镜的 far-edge 夹取实例：请求 5 cm、物体 y={single['cases'][1]['object_y_m']} m 时"
             f"实际 clearance {single['cases'][1]['clearance_m'] * 100:.1f} cm"
             f"（clamped={single['cases'][1]['clamped_to_far_edge']}）。"
             "所有坐标来自合成桌子/物体顶点，纯几何复算，不依赖 Isaac Sim。",
             ha="center", fontsize=8.5, color="#4a5058")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=1600 / fig.get_figwidth(), facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--out", type=Path, default=HERE / "geometry_audit.json")
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()

    repo = args.repo.resolve()
    config_mod, geometry, repro = load_modules(repo)

    table_center = (0.0, 0.0, 0.40)
    table_size = (2.0, 1.0, 0.10)
    robot = [(-0.45, -0.40, 0.50), (-0.30, -0.10, 0.95), (-0.10, 0.10, 0.70),
             (-0.40, 0.05, 0.45), (-0.22, 0.18, 0.55)]
    objects = [(0.32, 0.12, 0.45), (0.42, 0.22, 0.52), (0.36, 0.17, 0.62)]

    dual = dual_analysis(geometry, repro, config_mod, (robot, objects),
                         table_center, table_size)
    single = single_analysis(geometry, config_mod, (0.0, 2.0, 0.40), (2.0, 1.0, 0.10),
                             [(0.0, 2.0, 0.60)], [(0.0, 2.30, 0.50)])
    images = virtual_images(dual)
    revisions = revision_audit(repo, config_mod, Path(geometry.__file__))
    render = render_audit(repo)

    result = {
        "repo": rel(repo),
        "repo_revision": subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                        cwd=repo, capture_output=True, text=True,
                                        check=False).stdout.strip(),
        "modules_loaded": {
            "geometry": rel(Path(geometry.__file__)),
            "paper_repro": rel(Path(repro.__file__)),
        },
        "dual": dual,
        "single": single,
        "virtual_images": images,
        "revisions": revisions,
        "rendering": render,
        "paper_vs_code": paper_vs_code(dual, single, revisions, render, repo),
        "blocker": "No Isaac Sim, Isaac Lab, RoboDojo checkout, or policy checkpoint on this machine: "
                   "placement and virtual-image geometry are recomputed from the released pure-Python "
                   "functions, and the rendering path is audited statically; no rollout was run.",
    }
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    if not args.no_figure:
        args.assets.mkdir(parents=True, exist_ok=True)
        make_figure(dual, single, images, args.assets / "mirror-geometry.png")

    print(json.dumps({
        "repo_revision": result["repo_revision"],
        "checks": dual["checks"],
        "v1_vs_v2": dual["v1_vs_v2"],
        "min_clearance_m": [s["clearance_m"] for s in dual["panels_v2"]],
        "arm_lengths_m": [s["length_m"] for s in dual["panels_v2"]],
        "single_clamp": [{"object_y": c["object_y_m"], "clearance": c["clearance_m"],
                          "clamped": c["clamped_to_far_edge"]} for c in single["cases"]],
        "evaluate_diff": revisions["evaluate_same_case"]["difference"],
        "blocker": result["blocker"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()