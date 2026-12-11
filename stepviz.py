"""stepviz: loading and drawing helpers for STEP_Conditioning_ML_Project_Examples.ipynb.

The notebook does not run the conditioning pipeline. Each example's 3D model is stored as the triangle mesh the
conditioning editor held after every step, so the notebook only needs numpy, pandas and matplotlib (no CAD kernel):

    stage "s0"    the blank model as it was loaded (as it arrived: tilted, lifted, one colour, fused, ...)
    stage "sK"    the model after Step K (K = 1..10)

Each step's result was checked against a hand-checked answer (the "gold") when the data was made; the verdicts are stored
with the example, the gold itself is not shipped.

Every file is downloaded once from the public GitHub repo (or read from a local clone).
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

GITHUB = "nfikes/STEP_Conditioning_ML_Project"
BRANCH = "main"
STEP_NAMES = {1: "Repair", 2: "Identity", 3: "Z-Sit (seating)", 4: "Pins", 5: "Front", 6: "Separate",
              7: "Hitboxes", 8: "Pin functions", 9: "Footprint", 10: "Color"}
PAL = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#00a6a6", "#c8a400", "#f032e6", "#7a9a01", "#9a6324"]
GREY = (0.70, 0.71, 0.74)
PIN_RED = (0.84, 0.16, 0.16)
FIX_GREEN = (0.13, 0.75, 0.30)
LIGHT = np.array([-0.45, -0.65, 0.85]) / np.linalg.norm([-0.45, -0.65, 0.85])
SIDE_DIR = {"-Y": (0, -1, 0), "+X": (1, 0, 0), "+Y": (0, 1, 0), "-X": (-1, 0, 0)}


# ----------------------------------------------------------------------------------------------- data
def fetch(dest: str = "step_examples", local: str | None = None) -> Path:
    """Folder holding manifest.json + the data: a local clone if given (or the current folder is a clone),
    otherwise download every file listed in manifest.json from GitHub into `dest` (skips files already there)."""
    for cand in ([Path(local)] if local else []) + [Path("."), Path(dest)]:
        if (cand / "manifest.json").exists() and all((cand / f).exists() for f in json.loads((cand / "manifest.json").read_text())["files"]):
            return cand
    root = Path(dest)
    root.mkdir(parents=True, exist_ok=True)
    raw = f"https://raw.githubusercontent.com/{GITHUB}/{BRANCH}/"
    urllib.request.urlretrieve(raw + "manifest.json", root / "manifest.json")
    files = json.loads((root / "manifest.json").read_text())["files"]
    for f in files:
        p = root / f
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(raw + f, p)
    print(f"{len(files)} files in {root.resolve()}")
    return root


class Example:
    """One example part: its per-stage meshes, pins, pads and identity, and what each step's model did."""

    def __init__(self, root: Path, info: dict):
        self.stem, self.label, self.shows = info["stem"], info["label"], info["shows_step"]
        self.meta = json.loads((Path(root) / "steps" / f"{self.stem}.json").read_text(encoding="utf-8"))
        npz = np.load(Path(root) / "steps" / f"{self.stem}.npz")
        self._mesh = {int(k[1:-2]): None for k in npz.files if k.endswith("_p")}
        for j in self._mesh:
            self._mesh[j] = (npz[f"m{j}_p"].astype(float), npz[f"m{j}_t"], npz[f"m{j}_f"])
        self.blank_file = Path(root) / "models" / "blank" / f"{self.stem}.step"
        self.steps = self.meta["steps"]

    def check(self, step: int) -> dict | None:
        """This step's result against the hand-checked answer: {"verdict": right | partly | wrong | no gold, "text": ...}."""
        return self.steps[str(step)].get("gold_check")

    def mark(self, step: int) -> str:
        """✓ the step's result matches the hand-checked answer, ✗ it does not (fully), – nothing to check against."""
        v = (self.check(step) or {}).get("verdict")
        return "✓" if v == "right" else "✗" if v in ("partly", "wrong") else "–"

    def verdict_title(self, step: int, width: int = 34) -> str:
        """Label + what the check found, wrapped for a grid tile (the ✓ / ✗ itself is drawn as a badge)."""
        import textwrap
        c = self.check(step) or {}
        text = c.get("text", "not checked")
        if c.get("verdict") == "partly":
            text = "partly: " + text
        return self.label + "\n" + "\n".join(textwrap.wrap(text, width)[:2])

    def stage(self, tag: str) -> dict:
        return self.meta["stages"][tag]

    def bodies(self, tag: str) -> list:
        out = []
        for b in self.stage(tag)["bodies"]:
            p, t, f = self._mesh[b["mesh"]]
            out.append({"points": p, "tris": t, "face_ids": f, "color": b["color"], "role": b["role"],
                        "face_colors": {int(k): v for k, v in b["face_colors"].items()}})
        return out

    def _faces(self, tag: str) -> list:
        """(body, face id, area, centroid, triangles) for every face of a stage."""
        out = []
        for bi, b in enumerate(self.bodies(tag)):
            X = b["points"][b["tris"]]
            A = np.linalg.norm(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), axis=1) / 2
            C = X.mean(1)
            for f in np.unique(b["face_ids"]):
                m = b["face_ids"] == f
                a = float(A[m].sum())
                out.append((bi, int(f), a, (C[m] * A[m, None]).sum(0) / max(a, 1e-12), X[m]))
        return out

    def changes(self, before: str, after: str) -> dict:
        """What changed between two stages, face by face (a face is unchanged if one with the same area and centre
        exists before). Returns triangles of faces that are new or rebuilt, removed, or moved into a solid of their own."""
        f0, f1 = self._faces(before), self._faces(after)
        lo, hi = self.bounds(before)
        tol = 1e-3 * float(np.max(hi - lo))
        used = np.zeros(len(f0), bool)
        c0 = np.array([f[3] for f in f0]).reshape(-1, 3)
        new, pairs = [], []
        for f in f1:
            j = np.where(~used & (np.linalg.norm(c0 - f[3], axis=1) <= tol)
                         & (np.abs(np.array([g[2] for g in f0]) - f[2]) <= 0.01 * np.maximum(f[2], [g[2] for g in f0]) + 1e-9))[0]
            if len(j):
                used[j[0]] = True
                pairs.append((f0[j[0]][0], f[0], f))
            else:
                new.append(f)
        # a solid split off: faces of one old solid now spread over several new ones (all but the largest piece count)
        sep = []
        for b0 in {p[0] for p in pairs}:
            pieces = {}
            for p in pairs:
                if p[0] == b0:
                    pieces.setdefault(p[1], []).append(p[2])
            if len(pieces) > 1:
                keep = max(pieces, key=lambda k: sum(f[2] for f in pieces[k]))
                sep += [f for k, v in pieces.items() if k != keep for f in v]
        cat = lambda fs: np.concatenate([f[4] for f in fs]) if fs else np.zeros((0, 3, 3))
        removed = [f0[j] for j in np.where(~used)[0]]
        return {"new": cat(new), "removed": cat(removed), "separated": cat(sep),
                "n_new": len(new), "n_removed": len(removed), "n_separated": len(sep)}

    def bounds(self, tag: str):
        pts = np.vstack([b["points"] for b in self.bodies(tag)])
        return pts.min(0), pts.max(0)

    def triangles(self, tag: str) -> int:
        return int(sum(len(b["tris"]) for b in self.bodies(tag)))


def load_examples(root: Path) -> list:
    man = json.loads((Path(root) / "manifest.json").read_text())
    return [Example(root, e) for e in man["examples"]]


# ----------------------------------------------------------------------------------------------- drawing
def disp(c):
    """STEP colours are stored linear (OpenCascade); lift them to display (sRGB-like) values."""
    return np.clip(np.asarray(c, float), 0, 1) ** (1 / 2.2)


def _shaded(tri_xyz: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    n = np.cross(tri_xyz[:, 1] - tri_xyz[:, 0], tri_xyz[:, 2] - tri_xyz[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    lam = np.abs(n @ LIGHT)[:, None]  # two-sided Lambert
    return np.clip(rgb * (0.42 + 0.58 * lam), 0, 1)


def _hitbox_tris(hb: dict) -> np.ndarray:
    """Triangles of one pin hitbox: an oriented box, a stored shrink-wrap mesh, or the convex hull of its vertices."""
    if hb.get("type") == "obb":
        ax_ = np.asarray(hb["axes"], float)
        h = np.asarray(hb["half_extents"], float)
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
        P = np.asarray(hb["center"], float) + corners @ ax_
        quads = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
        return np.array([[P[a], P[b], P[c]] for q in quads for a, b, c in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))])
    V = np.asarray(hb.get("vertices") or [], float)
    if hb.get("faces"):
        return V[np.asarray(hb["faces"], int)]
    if len(V) >= 4:
        try:
            from scipy.spatial import ConvexHull
            return V[ConvexHull(V).simplices]
        except Exception:  # noqa: BLE001  (flat or degenerate hull)
            return np.zeros((0, 3, 3))
    return np.zeros((0, 3, 3))


BOARD_T = 1.6  # board thickness (mm) for drawing through-hole barrels
COPPER, COPPER_DARK, HOLE = (0.90, 0.62, 0.05), (0.66, 0.44, 0.04), (0.10, 0.10, 0.12)


def _outline(shape: str, w: float, h: float, n: int = 72) -> np.ndarray:
    """Pad (or drill) outline centred on the origin, as its radius at n even angles (any convex KiCad pad shape)."""
    a, b = max(w, 1e-3) / 2, max(h, 1e-3) / 2
    if shape == "circle" or (shape == "oval" and abs(a - b) < 1e-9):
        rr = min(a, b) if shape == "circle" else a
        P = np.c_[rr * np.cos(np.linspace(0, 2 * np.pi, 96, endpoint=False)), rr * np.sin(np.linspace(0, 2 * np.pi, 96, endpoint=False))]
    else:
        rad = min(a, b) if shape == "oval" else 0.25 * min(w, h) if shape == "roundrect" else 0.0
        P = []
        for cx, cy, st in ((a - rad, b - rad, 0), (rad - a, b - rad, 90), (rad - a, rad - b, 180), (a - rad, rad - b, 270)):
            for t in np.radians(np.linspace(st, st + 90, 12)):
                P.append((cx + rad * np.cos(t), cy + rad * np.sin(t)))
        P = np.array(P)
        P = np.concatenate([np.linspace(P[i], P[(i + 1) % len(P)], 8, endpoint=False) for i in range(len(P))])  # dense edges
    th = np.arctan2(P[:, 1], P[:, 0])
    th, k = np.unique(th, return_index=True)
    return np.interp(np.linspace(-np.pi, np.pi, n, endpoint=False), th, np.hypot(P[k, 0], P[k, 1]), period=2 * np.pi)


def _ring_xy(radii, x, y, rot):
    t = np.linspace(-np.pi, np.pi, len(radii), endpoint=False) + np.radians(rot or 0)
    return np.c_[x + radii * np.cos(t), y + radii * np.sin(t)]


def _draw_pads(ax, pads, c, r):
    """Footprint pads: surface pads flat on the board; through-hole pads as a copper ring on top and bottom, the hole,
    and the plated barrel through a 1.6 mm board (non-plated holes: hole and bare barrel only)."""
    if any(p.get("drill") for p in pads):  # board underside, so the barrels read as going through the board
        g = r * 1.05
        ax.add_collection3d(Poly3DCollection([[(c[0] - g, c[1] - g, -BOARD_T), (c[0] + g, c[1] - g, -BOARD_T), (c[0] + g, c[1] + g, -BOARD_T),
                                               (c[0] - g, c[1] + g, -BOARD_T)]], facecolors=(0.74, 0.82, 0.93, 0.25), edgecolors="none", zorder=-1))
    top, below, holes = [], [], []
    for p in pads:
        outer = _ring_xy(_outline(p.get("shape") or "rect", p["w"], p["h"]), p["x"], p["y"], p.get("rot"))
        dr = np.ravel(p.get("drill") or [])
        if not len(dr) or not dr[0]:
            top.append((np.c_[outer, np.full(len(outer), 0.012)], COPPER))
            continue
        dx, dy = float(dr[0]), float(dr[-1])
        inner = _ring_xy(_outline("oval" if abs(dx - dy) > 1e-6 else "circle", dx, dy), p["x"], p["y"], p.get("rot"))
        plated = p.get("type") != "np_thru_hole"
        holes.append(np.c_[inner, np.full(len(inner), 0.014)])
        n = len(inner)
        for i in range(n):
            j = (i + 1) % n
            if plated:
                for z, lst in ((0.012, top), (-BOARD_T, below)):
                    lst.append((np.array([[*outer[i], z], [*outer[j], z], [*inner[j], z], [*inner[i], z]]), COPPER))
            below.append((np.array([[*inner[i], 0.0], [*inner[j], 0.0], [*inner[j], -BOARD_T], [*inner[i], -BOARD_T]]),
                          COPPER_DARK if plated else (0.55, 0.55, 0.55)))
    for polys, z in ((below, -0.5), (top, 0.5)):
        if polys:
            ax.add_collection3d(Poly3DCollection([q for q, _ in polys], facecolors=[col for _, col in polys], edgecolors="none", zorder=z))
    if holes:
        ax.add_collection3d(Poly3DCollection(holes, facecolors=HOLE, edgecolors="none", zorder=0.6))


def draw(ax, ex: Example, tag: str, mode: str = "as_is", ground: bool | None = None, title: str | None = None,
         frame_tags=None, elev: float = 28, azim: float = -52, arrow: str | None = None, since: str = "s0"):
    """Draw one stage of one example on a 3D axis.
    mode: as_is (the model's own colours) | grey | pins (pin faces red) | bodies (one colour per solid) |
          hitbox (blue pin hitboxes) | pads (gold footprint pads on the board plane) |
          fixed (green: what changed since stage `since`, drawn through a see-through part)"""
    bodies = ex.bodies(tag)
    st = ex.stage(tag)
    painted = {(int(b), int(f)) for q in st["pins"] for b, f in q["face_ids"]} if mode == "pins" else set()
    big = int(np.argmax([np.prod(np.ptp(b["points"], axis=0) + 1e-6) for b in bodies])) if bodies else 0
    polys, cols = [], []
    k = 0
    for bi, b in enumerate(bodies):
        P, T, F = b["points"], b["tris"], b["face_ids"]
        xyz = P[T]
        if mode in ("as_is", "front"):
            base = disp(b["color"] if b["color"] is not None else GREY)
            fc = b["face_colors"]
            rgb = np.array([disp(fc[int(f)]) if int(f) in fc else base for f in F]).reshape(-1, 3)
        elif mode == "bodies":
            c = GREY if (bi == big or len(bodies) == 1) else plt.matplotlib.colors.to_rgb(PAL[k % len(PAL)])
            k += bi != big
            rgb = np.tile(c, (len(T), 1))
        elif mode == "pins":
            hit = np.array([(bi, int(f)) in painted for f in F])
            rgb = np.where(hit[:, None], PIN_RED, GREY)
        else:
            rgb = np.tile(GREY, (len(T), 1))
        polys.append(xyz)
        cols.append(_shaded(xyz, rgb))
    xyz = np.concatenate(polys) if polys else np.zeros((0, 3, 3))
    rgb = np.concatenate(cols) if cols else np.zeros((0, 3))
    alpha = np.ones(len(rgb))
    if mode in ("pins", "hitbox", "pads"):  # see-through housing so pins / boxes / pads show
        is_grey = np.all(np.isclose(rgb, rgb.mean(1, keepdims=True), atol=0.08), axis=1)
        alpha = np.where(is_grey, 0.18 if mode == "pads" else 0.30, 1.0)
    if mode == "fixed":
        alpha = np.full(len(rgb), 0.22)
    # framing: same box for every stage listed in frame_tags (default: this stage)
    tags = frame_tags or [tag]
    lo = np.min([ex.bounds(t)[0] for t in tags], 0)
    hi = np.max([ex.bounds(t)[1] for t in tags], 0)
    c, r = (lo + hi) / 2, float(np.max(hi - lo)) * 0.55 + 1e-3
    ax.computed_zorder = False  # draw order: board plane, then the part, then pins / boxes / arrows on top
    if ground is None:
        ground = tag not in ("s0", "s1", "s2")
    if ground:
        g = r * 1.05
        ax.add_collection3d(Poly3DCollection([[(c[0] - g, c[1] - g, 0), (c[0] + g, c[1] - g, 0), (c[0] + g, c[1] + g, 0),
                                               (c[0] - g, c[1] + g, 0)]], facecolors=(0.74, 0.82, 0.93, 0.45), edgecolors="none",
                                             zorder=0))
    ax.add_collection3d(Poly3DCollection(xyz, facecolors=np.c_[rgb, alpha], edgecolors="none", zorder=1))
    if mode == "hitbox":
        tris = [t for q in st["pins"] if q.get("hitbox") for t in _hitbox_tris(q["hitbox"])]
        if tris:
            tris = np.asarray(tris)
            ax.add_collection3d(Poly3DCollection(tris, facecolors=np.c_[_shaded(tris, np.tile((0.12, 0.44, 0.88), (len(tris), 1))),
                                                                        np.full(len(tris), 0.55)], edgecolors="none", zorder=2))
    if mode == "pins":  # pin faces drawn again on top of the see-through part, and a dot at every pin
        pin_tris = []
        for bi, b in enumerate(bodies):
            hit = np.array([(bi, int(f)) in painted for f in b["face_ids"]])
            if hit.any():
                pin_tris.append(b["points"][b["tris"][hit]])
        if pin_tris:
            pt = np.concatenate(pin_tris)
            ax.add_collection3d(Poly3DCollection(pt, facecolors=np.c_[_shaded(pt, np.tile(PIN_RED, (len(pt), 1))), np.ones(len(pt))],
                                                 edgecolors="none", zorder=2))
        xyz_pins = [q["centroid"] for q in st["pins"] if q.get("centroid") is not None]
        if xyz_pins:
            P = np.asarray(xyz_pins, float)
            ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=14, c=[PIN_RED], depthshade=False, zorder=3)
    if mode == "fixed":
        ch = ex.changes(since, tag)
        fix = np.concatenate([ch["new"], ch["separated"], ch["removed"]])
        if len(fix):
            ax.add_collection3d(Poly3DCollection(fix, facecolors=np.c_[_shaded(fix, np.tile(FIX_GREEN, (len(fix), 1))),
                                                                       np.full(len(fix), 0.85)], edgecolors="none", zorder=2))
    if mode == "pads":
        _draw_pads(ax, st["pads"], c, r)
    if arrow in SIDE_DIR:  # red arrow pointing at the front face
        d = np.array(SIDE_DIR[arrow], float)
        blo, bhi = ex.bounds(tag)
        pc = (blo + bhi) / 2
        tip = pc + d * (np.abs(d) @ (bhi - blo) / 2 + r * 0.05)
        L = r * 0.7
        ax.quiver(*(tip + d * L), *(-d * L), color=PIN_RED, linewidth=2.2, arrow_length_ratio=0.35, zorder=3)
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1))
    ax.set_proj_type("ortho")
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=9, pad=-2)


MARK_COLOR = {"✓": "#1f9d45", "✗": "#d62728", "–": "#9a9a9a"}


def _badges(ax, ex, step):
    """Big ✓ / ✗ for this step (top left) and a row of numbered boxes for Steps 1..step (bottom): the part went through
    every earlier step first, so an earlier mistake shows up here too."""
    m = ex.mark(step)
    ax.text2D(0.02, 0.97, m, transform=ax.transAxes, fontsize=30, fontweight="bold", color=MARK_COLOR[m], ha="left", va="top")
    x0 = 0.5 - 0.085 * (step - 1) / 2
    for k in range(1, step + 1):
        mk = ex.mark(k)
        ax.text2D(x0 + 0.085 * (k - 1), 0.03, str(k), transform=ax.transAxes, fontsize=7.5, fontweight="bold", color="white",
                  ha="center", va="center",
                  bbox=dict(boxstyle="square,pad=0.3", fc=MARK_COLOR[mk], ec="black" if k == step else "none", lw=1.2))


def grid(examples, tag, mode="as_is", suptitle="", titles=None, ground=None, frame_tags=None, arrows=None, figsize=(17, 7.4),
         step=None):
    """2 x 5 grid of the ten examples at one stage. With `step`, each tile gets its ✓ / ✗ badge and the row of
    Steps 1..step marks, and the titles default to what the check found."""
    fig = plt.figure(figsize=figsize)
    for i, ex in enumerate(examples[:10]):
        ax = fig.add_subplot(2, 5, i + 1, projection="3d")
        t = titles[i] if titles else (ex.verdict_title(step) if step else ex.label)
        draw(ax, ex, tag, mode, ground=ground, title=t, frame_tags=frame_tags,
             arrow=(arrows[i] if arrows else None))
        if step:
            _badges(ax, ex, step)
    if suptitle:
        fig.suptitle(suptitle, fontsize=13, fontweight="bold")
    lines = max(len(str(t).split("\n")) for t in (titles or [ex.verdict_title(step) if step else ex.label for ex in examples]))
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.01, top=0.89 - 0.03 * max(lines - 2, 0), wspace=0.0,
                        hspace=(0.2 if step else 0.12) + 0.05 * max(lines - 2, 0))
    return fig


# ----------------------------------------------------------------------------------------------- tables
def topology(root, step: int) -> dict:
    """The shipped model's structure for one step, read from the model file when the repo was made (no weights)."""
    return json.loads((Path(root) / "topologies" / f"step{step:02d}.json").read_text())


_KEYS = ("n_estimators", "max_iter", "learning_rate", "num_leaves", "max_leaf_nodes", "min_samples_leaf", "min_child_samples",
         "max_features", "subsample", "colsample_bytree", "l2_regularization", "n_components", "hidden", "dropout", "weight_decay")


def _fmt(v):
    return f"{v:.3g}" if isinstance(v, float) else str(v)


def params(root, step: int):
    """One compact table of the shipped model for a step: each learned part, its algorithm, inputs, size and key settings.
    Parts with the same algorithm are merged into one row (sizes added, only the settings they share are listed)."""
    import pandas as pd
    T = topology(root, step)
    groups = {}
    for e in T.get("estimators", []):
        if not (e.get("trees") or e.get("weights") or "ListRanker" in e["algorithm"]):
            continue  # fixed text transforms (hashing, TF-IDF) have nothing learned
        g = groups.setdefault(e["algorithm"], {"parts": [], "inputs": set(), "trees": 0, "nodes": 0, "weights": 0, "hp": []})
        g["parts"].append(e["role"].replace("identity.", "").replace(".model", "").replace("heads.", "").replace("v2.", "").replace("text.", "text "))
        g["inputs"].add(e.get("n_features_in", e.get("input_dim", "")))
        g["trees"] += e.get("trees") or 0
        g["nodes"] += e.get("tree_nodes") or 0
        g["weights"] += e.get("weights") or 0
        g["hp"].append({k: _fmt(v) for k, v in (e.get("hyperparameters") or {}).items() if k in _KEYS and v is not None})
        if e["algorithm"].startswith("ListRanker"):
            g["weights"] += sum(t["count"] for t in T["networks"][e["role"]])
    rows = []
    for algo, g in groups.items():
        common = {}
        for k in g["hp"][0]:
            vals = [h.get(k) for h in g["hp"]]
            if None in vals:
                continue
            try:
                lo, hi = min(map(float, vals)), max(map(float, vals))
                common[k] = vals[0] if lo == hi else f"{_fmt(lo)}-{_fmt(hi)}"
            except ValueError:
                if len(set(vals)) == 1:
                    common[k] = vals[0]
        size = (f'{g["trees"]:,} trees, {g["nodes"]:,} nodes' if g["trees"] else "") + (f'{g["weights"]:,} weights' if g["weights"] else "")
        parts = g["parts"] if len(g["parts"]) <= 3 else [f'{len(g["parts"])} parts ({g["parts"][0]}, ...)']
        rows.append({"learned part": ", ".join(parts), "algorithm": algo,
                     "inputs": ", ".join(str(x) for x in sorted(g["inputs"], key=str)), "size": size,
                     "key settings": ", ".join(f"{k}={v}" for k, v in list(common.items())[:6])})
    for net, tensors in (T.get("networks") or {}).items():
        if any(net == e["role"] for e in T.get("estimators", [])):
            continue
        a = T.get("arch") or {}
        rows.append({"learned part": net + (" (training only)" if net == "discriminator" else ""),
                     "algorithm": "sparse 3D U-Net + face graph network + GRU" if net == "generator" else "voxel discriminator (GAN)",
                     "inputs": "128^3 voxels + face features", "size": f'{sum(t["count"] for t in tensors):,} weights',
                     "key settings": (f'voxel channels {a.get("vch")}, width {a.get("d")}, {a.get("layers")} layers, '
                                      f'{a.get("heads")} attention heads, dropout {a.get("drop")}') if net == "generator"
                                     else "spectral norm, R1 penalty"})
    return pd.DataFrame(rows).set_index("learned part")


class marked:
    """A table whose ✓ / ✗ marks show green / red in the notebook: display(V.marked(df))."""

    def __init__(self, df):
        self.df = df

    def _repr_html_(self):
        html = self.df.to_html(escape=True)
        for m, col in MARK_COLOR.items():
            html = html.replace(m, f'<span style="color:{col};font-weight:bold;font-size:1.15em">{m}</span>')
        return html

    def __repr__(self):
        return self.df.to_string()


def so_far(ex, step: int) -> str:
    """Marks for Steps 1..step of one example, e.g. '1✓ 2✗ 3✓' (each step ran on the output of the one before)."""
    return " ".join(f"{k}{ex.mark(k)}" for k in range(1, step + 1))
