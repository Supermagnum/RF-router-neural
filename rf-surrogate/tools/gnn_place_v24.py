#!/usr/bin/env python3
"""Netlist-aware message-passing placer in NumPy.

PyTorch is not installed. This model uses the installed NumPy stack and does
not add a large dependency. Hidden parts never receive their true position,
rotation, tracks or vias. Part order is shuffled. List index and reference
numbers are not inputs.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np

KINDS = [
    "capacitor",
    "inductor",
    "resistor",
    "ferrite",
    "ic",
    "transistor",
    "diode",
    "connector",
    "filter",
    "crystal",
    "switch",
    "mechanical",
    "other",
]
ROT_CLASSES_90 = [0.0, 90.0, 180.0, 270.0]
ROT_CLASSES_45 = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]


def kind_onehot(kind: str) -> np.ndarray:
    v = np.zeros(len(KINDS), dtype=np.float64)
    k = kind if kind in KINDS else "other"
    v[KINDS.index(k)] = 1.0
    return v


def rot_class(deg: float, classes: list[float]) -> int:
    d = float(deg) % 360.0
    best = 0
    best_d = 999.0
    for i, c in enumerate(classes):
        dd = min(abs(d - c), 360.0 - abs(d - c))
        if dd < best_d:
            best_d = dd
            best = i
    return best


def rotate_xy(x: float, y: float, deg: float) -> tuple[float, float]:
    th = math.radians(float(deg))
    c = math.cos(th)
    s = math.sin(th)
    return x * c + y * s, -x * s + y * c


def part_features(part: dict, hidden: bool, pose: dict | None = None) -> np.ndarray:
    cy = part.get("courtyard") or {}
    w = float(cy.get("w_mm") or 1.0)
    h = float(cy.get("h_mm") or 1.0)
    feat = [
        *kind_onehot(part.get("kind") or "other").tolist(),
        math.log1p(w),
        math.log1p(h),
        1.0 if part.get("side") == "bottom" else 0.0,
        1.0 if part.get("locked") else 0.0,
        1.0 if part.get("rf") else 0.0,
        math.log1p(int(part.get("n_pads") or 0)),
        0.0 if hidden else 1.0,
    ]
    if hidden or pose is None:
        feat.extend([0.0, 0.0, 0.0, 1.0])
    else:
        feat.extend(
            [
                float(pose["x_mm"]),
                float(pose["y_mm"]),
                math.sin(math.radians(float(pose["rotation_deg"]))),
                math.cos(math.radians(float(pose["rotation_deg"]))),
            ]
        )
    return np.asarray(feat, dtype=np.float64)


FEAT_DIM = 13 + 7 + 4


class NumpyGNN:
    def __init__(self, hidden: int = 32, steps: int = 4, n_rot: int = 4, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.hidden = hidden
        self.steps = steps
        self.n_rot = n_rot
        scale_in = 1.0 / math.sqrt(FEAT_DIM)
        scale_h = 1.0 / math.sqrt(hidden)
        self.w_in = rng.normal(0, scale_in, size=(FEAT_DIM, hidden))
        self.w_msg = rng.normal(0, scale_h, size=(hidden, hidden))
        self.w_self = rng.normal(0, scale_h, size=(hidden, hidden))
        self.w_xy = rng.normal(0, scale_h, size=(hidden, 2))
        self.w_rot = rng.normal(0, scale_h, size=(hidden, n_rot))
        self.b_xy = np.zeros(2)
        self.b_rot = np.zeros(n_rot)

    def state_dict(self) -> dict:
        return {
            k: getattr(self, k)
            for k in ("w_in", "w_msg", "w_self", "w_xy", "w_rot", "b_xy", "b_rot")
        }

    def load_state(self, d: dict) -> None:
        for k, v in d.items():
            if k in ("meta", "hidden", "steps", "n_rot", "rot_classes"):
                continue
            setattr(self, k, np.asarray(v, dtype=np.float64))
        self.n_rot = int(self.w_rot.shape[1])

    def forward(self, feats: np.ndarray, adj: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
        h = np.tanh(feats @ self.w_in)
        hs = [h]
        msgs = []
        deg = np.maximum(adj.sum(axis=1, keepdims=True), 1.0)
        a_norm = adj / deg
        for _ in range(self.steps):
            msg = a_norm @ h
            h = np.tanh(h @ self.w_self + msg @ self.w_msg)
            hs.append(h)
            msgs.append(msg)
        xy = h @ self.w_xy + self.b_xy
        rot_logits = h @ self.w_rot + self.b_rot
        cache = {"feats": feats, "hs": hs, "msgs": msgs, "a_norm": a_norm, "h": h}
        return xy, rot_logits, cache

    def backward(
        self,
        cache: dict,
        d_xy: np.ndarray,
        d_rot: np.ndarray,
        lr: float,
        opt: dict | None = None,
    ) -> None:
        h = cache["h"]
        grads = {k: np.zeros_like(v) for k, v in self.state_dict().items()}
        grads["w_xy"] = h.T @ d_xy
        grads["b_xy"] = d_xy.sum(axis=0)
        grads["w_rot"] = h.T @ d_rot
        grads["b_rot"] = d_rot.sum(axis=0)
        dh = d_xy @ self.w_xy.T + d_rot @ self.w_rot.T
        a_norm = cache["a_norm"]
        for s in range(self.steps - 1, -1, -1):
            h_next = cache["hs"][s + 1]
            h_prev = cache["hs"][s]
            msg = cache["msgs"][s]
            dtanh = dh * (1.0 - h_next * h_next)
            grads["w_self"] += h_prev.T @ dtanh
            grads["w_msg"] += msg.T @ dtanh
            dh_prev = dtanh @ self.w_self.T
            dmsg = dtanh @ self.w_msg.T
            dh = dh_prev + a_norm.T @ dmsg
        h0 = cache["hs"][0]
        feats = cache["feats"]
        dtanh0 = dh * (1.0 - h0 * h0)
        grads["w_in"] = feats.T @ dtanh0
        self._apply(grads, lr, opt)

    def _apply(self, grads: dict, lr: float, opt: dict | None) -> None:
        if opt is None:
            for k, g in grads.items():
                setattr(self, k, getattr(self, k) - lr * np.clip(g, -5.0, 5.0))
            return
        opt["t"] = opt.get("t", 0) + 1
        t = opt["t"]
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k, g in grads.items():
            g = np.clip(g, -5.0, 5.0)
            m = opt.setdefault("m", {}).setdefault(k, np.zeros_like(g))
            v = opt.setdefault("v", {}).setdefault(k, np.zeros_like(g))
            m[:] = b1 * m + (1.0 - b1) * g
            v[:] = b2 * v + (1.0 - b2) * (g * g)
            mhat = m / (1.0 - b1**t)
            vhat = v / (1.0 - b2**t)
            setattr(self, k, getattr(self, k) - lr * mhat / (np.sqrt(vhat) + eps))


def graph_adj(graph: dict, refs: list[str]) -> np.ndarray:
    idx = {r: i for i, r in enumerate(refs)}
    n = len(refs)
    adj = np.eye(n)
    for e in graph.get("edges") or []:
        if e["a"] in idx and e["b"] in idx:
            i, j = idx[e["a"]], idx[e["b"]]
            w = float(e.get("weight") or 1.0)
            adj[i, j] += w
            adj[j, i] += w
    return adj


def connected_group(graph: dict, refs: list[str], rng: random.Random, frac: float) -> set[str]:
    by_ref = {p["reference"]: p for p in graph["parts"]}
    movable = [r for r in refs if not by_ref[r].get("locked")]
    if not movable:
        return set()
    n_hide = max(1, int(round(frac * len(movable))))
    n_hide = min(n_hide, len(movable))
    start = rng.choice(movable)
    neigh = {start}
    adj = {r: set() for r in refs}
    for e in graph.get("edges") or []:
        if e.get("net_class") == "gnd":
            continue
        if e["a"] in adj and e["b"] in adj:
            adj[e["a"]].add(e["b"])
            adj[e["b"]].add(e["a"])
    frontier = [start]
    while frontier and len(neigh) < n_hide:
        cur = frontier.pop(0)
        nbrs = list(adj.get(cur) or [])
        rng.shuffle(nbrs)
        for nb in nbrs:
            if nb in movable and nb not in neigh:
                neigh.add(nb)
                frontier.append(nb)
                if len(neigh) >= n_hide:
                    break
    while len(neigh) < n_hide:
        cand = [r for r in movable if r not in neigh]
        if not cand:
            break
        neigh.add(rng.choice(cand))
    return neigh


def neighbor_anchor(graph: dict, part_ref: str, visible: dict[str, dict]) -> tuple[float, float] | None:
    xs, ys, ws = [], [], []
    for e in graph.get("edges") or []:
        other = None
        if e["a"] == part_ref:
            other = e["b"]
        elif e["b"] == part_ref:
            other = e["a"]
        if other and other in visible:
            w = float(e.get("weight") or 1.0)
            xs.append(visible[other]["x_mm"] * w)
            ys.append(visible[other]["y_mm"] * w)
            ws.append(w)
    if not ws:
        return None
    s = sum(ws)
    return sum(xs) / s, sum(ys) / s


def board_frame(graph: dict) -> tuple[float, float, float, list[float]]:
    bbox = (graph.get("outline") or {}).get("bbox") or [0.0, 0.0, 1.0, 1.0]
    cx = 0.5 * (bbox[0] + bbox[2])
    cy = 0.5 * (bbox[1] + bbox[3])
    scale = max(bbox[2] - bbox[0], bbox[3] - bbox[1], 1.0)
    return cx, cy, scale, [float(v) for v in bbox]


def augment_poses(poses: dict[str, dict], rng: random.Random, cx: float, cy: float) -> dict[str, dict]:
    k = rng.choice([0, 90, 180, 270])
    tx = rng.uniform(-4.0, 4.0)
    ty = rng.uniform(-4.0, 4.0)
    out = {}
    for ref, rec in poses.items():
        dx = rec["x_mm"] - cx
        dy = rec["y_mm"] - cy
        rx, ry = rotate_xy(dx, dy, k)
        out[ref] = {
            "x_mm": cx + rx + tx,
            "y_mm": cy + ry + ty,
            "rotation_deg": (float(rec["rotation_deg"]) + k) % 360.0,
        }
    return out


def courtyard_wh(part: dict, rot: float) -> tuple[float, float]:
    cy = part.get("courtyard") or {}
    w = float(cy.get("w_mm") or 1.0)
    h = float(cy.get("h_mm") or 1.0)
    if abs((rot % 180.0) - 90.0) < 45.0:
        return h, w
    return w, h


def train_epoch(
    model: NumpyGNN,
    graphs: list[dict],
    rng: random.Random,
    lr: float = 0.01,
    rot_classes: list[float] | None = None,
    opt: dict | None = None,
    augment: bool = True,
    repeats: int = 1,
) -> dict:
    rot_classes = rot_classes or ROT_CLASSES_90
    losses = []
    rot_ok = 0
    rot_n = 0
    pos_err = []
    order = list(graphs) * max(1, int(repeats))
    rng.shuffle(order)
    for graph in order:
        parts = list(graph["parts"])
        rng.shuffle(parts)
        refs = [p["reference"] for p in parts]
        if len(refs) < 3:
            continue
        frac = rng.uniform(0.1, 1.0)
        hidden = connected_group(graph, refs, rng, frac)
        hidden = {r for r in hidden if not next(p for p in parts if p["reference"] == r).get("locked")}
        by_ref = {p["reference"]: p for p in parts}
        cx, cy, scale, bbox = board_frame(graph)
        true_poses = {
            r: {
                "x_mm": float(by_ref[r]["x_mm"]),
                "y_mm": float(by_ref[r]["y_mm"]),
                "rotation_deg": float(by_ref[r]["rotation_deg"]),
            }
            for r in refs
        }
        if augment:
            true_poses = augment_poses(true_poses, rng, cx, cy)
        feats = []
        for ref in refs:
            hidden_flag = ref in hidden
            feats.append(part_features(by_ref[ref], hidden=hidden_flag, pose=None if hidden_flag else true_poses[ref]))
        feats = np.stack(feats, axis=0)
        for i, ref in enumerate(refs):
            if ref not in hidden:
                feats[i, -4] = (feats[i, -4] - cx) / scale
                feats[i, -3] = (feats[i, -3] - cy) / scale
        adj = graph_adj(graph, refs)
        xy_pred, rot_logits, cache = model.forward(feats, adj)
        visible = {r: true_poses[r] for r in refs if r not in hidden}
        d_xy = np.zeros_like(xy_pred)
        d_rot = np.zeros_like(rot_logits)
        loss = 0.0
        pred_world = {}
        n_hidden = max(1, len(hidden))
        for i, ref in enumerate(refs):
            if ref not in hidden:
                continue
            anchor = neighbor_anchor(graph, ref, visible)
            tx = (true_poses[ref]["x_mm"] - cx) / scale
            ty = (true_poses[ref]["y_mm"] - cy) / scale
            if anchor is not None:
                tx = tx - (anchor[0] - cx) / scale
                ty = ty - (anchor[1] - cy) / scale
            dx = float(xy_pred[i, 0] - tx)
            dy = float(xy_pred[i, 1] - ty)
            loss += dx * dx + dy * dy
            pos_err.append(math.hypot(dx, dy) * scale)
            d_xy[i, 0] += 2.0 * dx / n_hidden
            d_xy[i, 1] += 2.0 * dy / n_hidden
            logits = rot_logits[i] - rot_logits[i].max()
            exp = np.exp(logits)
            prob = exp / exp.sum()
            cls = rot_class(true_poses[ref]["rotation_deg"], rot_classes)
            loss += -math.log(max(float(prob[cls]), 1e-8))
            rot_n += 1
            if int(np.argmax(prob)) == cls:
                rot_ok += 1
            grad = prob.copy()
            grad[cls] -= 1.0
            d_rot[i] += grad / n_hidden
            rx = float(xy_pred[i, 0])
            ry = float(xy_pred[i, 1])
            if anchor is not None:
                px = anchor[0] + rx * scale
                py = anchor[1] + ry * scale
            else:
                px = cx + rx * scale
                py = cy + ry * scale
            pred_rot = rot_classes[int(np.argmax(prob))]
            pred_world[ref] = {"x_mm": px, "y_mm": py, "rotation_deg": pred_rot, "i": i}

        # Relative pad loss between connected hidden/visible parts.
        pad_n = 0
        for e in graph.get("edges") or []:
            a, b = e["a"], e["b"]
            if a not in refs or b not in refs:
                continue
            if a not in hidden and b not in hidden:
                continue
            if e.get("net_class") == "gnd":
                continue
            pa = pred_world[a] if a in pred_world else true_poses[a]
            pb = pred_world[b] if b in pred_world else true_poses[b]
            ta, tb = true_poses[a], true_poses[b]
            rel_p = ((pa["x_mm"] - pb["x_mm"]) / scale, (pa["y_mm"] - pb["y_mm"]) / scale)
            rel_t = ((ta["x_mm"] - tb["x_mm"]) / scale, (ta["y_mm"] - tb["y_mm"]) / scale)
            ex = rel_p[0] - rel_t[0]
            ey = rel_p[1] - rel_t[1]
            w = float(e.get("weight") or 1.0)
            loss += w * (ex * ex + ey * ey)
            pad_n += 1
            if a in pred_world:
                d_xy[pred_world[a]["i"], 0] += 2.0 * w * ex / max(scale, 1.0)
                d_xy[pred_world[a]["i"], 1] += 2.0 * w * ey / max(scale, 1.0)
            if b in pred_world:
                d_xy[pred_world[b]["i"], 0] -= 2.0 * w * ex / max(scale, 1.0)
                d_xy[pred_world[b]["i"], 1] -= 2.0 * w * ey / max(scale, 1.0)

        # Overlap and outline penalties on predicted hidden courtyards.
        others = []
        for ref in refs:
            pose = pred_world[ref] if ref in pred_world else true_poses[ref]
            w, h = courtyard_wh(by_ref[ref], pose["rotation_deg"])
            others.append((ref, pose["x_mm"], pose["y_mm"], w, h, by_ref[ref].get("side")))
        for ref, rec in pred_world.items():
            i = rec["i"]
            w, h = courtyard_wh(by_ref[ref], rec["rotation_deg"])
            # outline
            if rec["x_mm"] < bbox[0]:
                d_xy[i, 0] -= 0.4
                loss += 0.2 * ((bbox[0] - rec["x_mm"]) / scale)
            if rec["x_mm"] > bbox[2]:
                d_xy[i, 0] += 0.4
                loss += 0.2 * ((rec["x_mm"] - bbox[2]) / scale)
            if rec["y_mm"] < bbox[1]:
                d_xy[i, 1] -= 0.4
                loss += 0.2 * ((bbox[1] - rec["y_mm"]) / scale)
            if rec["y_mm"] > bbox[3]:
                d_xy[i, 1] += 0.4
                loss += 0.2 * ((rec["y_mm"] - bbox[3]) / scale)
            for oref, ox, oy, ow, oh, oside in others:
                if oref == ref:
                    continue
                if oside != by_ref[ref].get("side"):
                    continue
                dx = abs(rec["x_mm"] - ox)
                dy = abs(rec["y_mm"] - oy)
                ox_pen = 0.5 * (w + ow) - dx
                oy_pen = 0.5 * (h + oh) - dy
                if ox_pen > 0 and oy_pen > 0:
                    loss += 0.05 * (ox_pen * oy_pen) / (scale * scale)
                    sx = 1.0 if rec["x_mm"] >= ox else -1.0
                    sy = 1.0 if rec["y_mm"] >= oy else -1.0
                    d_xy[i, 0] += 0.08 * sx * oy_pen / scale
                    d_xy[i, 1] += 0.08 * sy * ox_pen / scale

        weight = float(graph.get("_weight") or 1.0)
        if weight < 0:
            weight = 0.0
        if lr > 0:
            if weight != 1.0:
                d_xy = d_xy * weight
                d_rot = d_rot * weight
            model.backward(cache, d_xy, d_rot, lr, opt=opt)
        losses.append(loss * weight)
    return {
        "loss": float(np.mean(losses) if losses else 0.0),
        "pos_mae_mm": float(np.mean(pos_err) if pos_err else 0.0),
        "rot_acc": float(rot_ok / rot_n) if rot_n else 0.0,
        "n": rot_n,
    }


def _predict_once(model, graph, refs, by_ref, hidden, visible, rng):
    feats = []
    for ref in refs:
        if ref in hidden and ref not in visible:
            feats.append(part_features(by_ref[ref], hidden=True, pose=None))
        elif ref in hidden:
            feats.append(part_features(by_ref[ref], hidden=False, pose=visible[ref]))
        else:
            feats.append(part_features(by_ref[ref], hidden=False, pose=by_ref[ref]))
    feats = np.stack(feats, axis=0)
    cx, cy, scale, _bbox = board_frame(graph)
    for i, ref in enumerate(refs):
        if ref not in hidden or ref in visible:
            src = visible[ref] if ref in visible else by_ref[ref]
            feats[i, -4] = (float(src["x_mm"]) - cx) / scale
            feats[i, -3] = (float(src["y_mm"]) - cy) / scale
    adj = graph_adj(graph, refs)
    xy_pred, rot_logits, _cache = model.forward(feats, adj)
    classes = ROT_CLASSES_45 if model.n_rot == 8 else ROT_CLASSES_90
    pred = {}
    vis_now = {r: (visible[r] if r in visible else by_ref[r]) for r in refs if r not in hidden or r in visible}
    for i, ref in enumerate(refs):
        if ref not in hidden:
            continue
        anchor = neighbor_anchor(graph, ref, vis_now)
        rx = float(xy_pred[i, 0])
        ry = float(xy_pred[i, 1])
        if anchor is not None:
            x = anchor[0] + rx * scale
            y = anchor[1] + ry * scale
        else:
            x = cx + rx * scale
            y = cy + ry * scale
        cls = int(np.argmax(rot_logits[i]))
        pred[ref] = {"x_mm": x, "y_mm": y, "rotation_deg": classes[cls]}
    return pred


def predict_hidden(model: NumpyGNN, graph: dict, hidden: set[str], rng: random.Random) -> dict[str, dict]:
    parts = list(graph["parts"])
    rng.shuffle(parts)
    refs = [p["reference"] for p in parts]
    by_ref = {p["reference"]: dict(p) for p in parts}
    # True poses of hidden parts are stripped before any feature is built.
    for ref in hidden:
        if ref in by_ref:
            by_ref[ref]["x_mm"] = 0.0
            by_ref[ref]["y_mm"] = 0.0
            by_ref[ref]["rotation_deg"] = 0.0
    visible: dict[str, dict] = {}
    pred = _predict_once(model, graph, refs, by_ref, hidden, visible, rng)
    visible.update(pred)
    # Refine using predicted neighbour positions, never the true hidden pose.
    for _ in range(max(1, model.steps)):
        pred = _predict_once(model, graph, refs, by_ref, hidden, visible, rng)
        visible.update(pred)
    return pred


def save_model(model: NumpyGNN, path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v.tolist() for k, v in model.state_dict().items()}
    payload["meta"] = meta
    payload["hidden"] = model.hidden
    payload["steps"] = model.steps
    payload["n_rot"] = model.n_rot
    payload["rot_classes"] = ROT_CLASSES_45 if model.n_rot == 8 else ROT_CLASSES_90
    path.write_text(json.dumps(payload) + "\n")


def load_model(path: Path) -> NumpyGNN:
    payload = json.loads(path.read_text())
    n_rot = int(payload.get("n_rot") or len(payload.get("w_rot", [[0, 0, 0, 0]])[0]) or 4)
    model = NumpyGNN(
        hidden=int(payload.get("hidden") or 32),
        steps=int(payload.get("steps") or 4),
        n_rot=n_rot,
    )
    model.load_state(payload)
    return model
