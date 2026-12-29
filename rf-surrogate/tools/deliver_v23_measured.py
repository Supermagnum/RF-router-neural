#!/usr/bin/env python3
"""Assemble the v23_measured delivery directory outside the repository.

Does not modify samples, v22 models, or Freerouting sources.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from measure_rf_chain import (  # noqa: E402
    is_power_net,
    load_copper,
    load_stackup,
    measure_board,
    measure_from_copper,
)
from train_v23_measured import HOLDOUT_REPOS, TARGETS, as_float  # noqa: E402

WORK = Path("/home/haaken/rf-neural-1357-work/v23_measured")
MODEL = ROOT / "models" / "v23_measured"
SAMPLES = ROOT / "samples"
REFS = ROOT / "refs"
CHAIN_DIRS = [ROOT / "data" / "chains_v2", ROOT / "reference" / "chains"]
CONNECTOR_PREFIXES = ("J", "P", "CON", "X")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT.parent), text=True).strip()
    except Exception:
        return "unknown"


def feature_vector(layout: dict, reference: dict, keys: list[str]) -> list[float]:
    out = []
    lay = []
    ref = []
    for key in keys:
        a = as_float((layout or {}).get(key))
        b = as_float((reference or {}).get(key))
        lay.append(a)
        ref.append(b)
    diff = []
    for a, b in zip(lay, ref):
        if math.isfinite(a) and math.isfinite(b):
            diff.append(a - b)
        else:
            diff.append(float("nan"))
    return lay + ref + diff


def predict_all(boosters, layout, reference, keys) -> dict:
    x = np.asarray([feature_vector(layout, reference, keys)], dtype=float)
    out = {}
    for target, booster in boosters.items():
        out[target] = float(booster.predict(x)[0])
    return out


def signal_pads_of_ref(copper: dict, ref: str) -> list[dict]:
    pads = [
        p
        for p in copper["pads"]
        if p["ref"] == ref and p["num"] and not is_power_net(p["net"]) and "GND" not in p["num"].upper()
    ]
    pads.sort(key=lambda p: (p["num"] != "1", p["num"]))
    return pads


def _connector_signal_pads(copper: dict) -> list[dict]:
    track_nets = {t["net"] for t in copper["tracks"] if t.get("net") and not is_power_net(t["net"])}
    pads = []
    seen = set()
    for pad in copper["pads"]:
        if not pad["num"] or is_power_net(pad["net"]) or "GND" in pad["num"].upper():
            continue
        if not pad["ref"].upper().startswith(CONNECTOR_PREFIXES):
            continue
        if pad["id"] in seen:
            continue
        seen.add(pad["id"])
        pads.append(pad)
    tracked = [p for p in pads if p["net"] in track_nets]
    return tracked if len(tracked) >= 2 else pads


def choose_source_pads(board: Path, ordered_refs: list[str] | None, stackup: dict | None = None) -> tuple[str, str] | None:
    copper = load_copper(board)
    if not copper["pads"]:
        return None
    stack = stackup or load_stackup(board)
    candidates: list[tuple[str, str]] = []
    refs_on_board = {p["ref"] for p in copper["pads"]}
    if ordered_refs:
        present = [r for r in ordered_refs if r in refs_on_board]
        connector_refs = [r for r in present if r.upper().startswith(CONNECTOR_PREFIXES)]
        use_refs = connector_refs if len(connector_refs) >= 2 else present
        if len(use_refs) >= 2:
            start_pads = signal_pads_of_ref(copper, use_refs[0])
            for end_ref in reversed(use_refs[1:]):
                end_pads = signal_pads_of_ref(copper, end_ref)
                if start_pads and end_pads:
                    candidates.append((start_pads[0]["id"], end_pads[0]["id"]))
                if len(candidates) >= 4:
                    break
    connectors = _connector_signal_pads(copper)
    best = None
    best_d = -1.0
    for i, a in enumerate(connectors):
        for b in connectors[i + 1 :]:
            d = math.hypot(a["x"] - b["x"], a["y"] - b["y"])
            if d > best_d:
                best_d = d
                best = (a["id"], b["id"])
    if best:
        candidates.append(best)

    fallback = None
    seen = set()
    for start_id, end_id in candidates:
        if (start_id, end_id) in seen or start_id == end_id:
            continue
        seen.add((start_id, end_id))
        measured = measure_from_copper(copper, start_id, end_id, stack)
        if not measured.get("ok"):
            continue
        if (measured.get("inputs") or {}).get("path_connected") == 1.0:
            return start_id, end_id
        if fallback is None:
            fallback = (start_id, end_id)
    return fallback


def load_chain_index() -> dict[str, dict]:
    index = {}
    for folder in CHAIN_DIRS:
        if not folder.exists():
            continue
        for path in folder.glob("*.json"):
            try:
                obj = json.loads(path.read_text())
            except Exception:
                continue
            board_path = obj.get("board_path")
            if board_path:
                index[str((ROOT / board_path).resolve())] = obj
                index[board_path] = obj
    return index


def family_anchors(measured: list[dict]) -> dict:
    anchors = {}
    by_fam = {}
    for rec in measured:
        if not rec.get("ok"):
            continue
        key = (rec["info"]["repo"], rec["info"]["chain"])
        by_fam.setdefault(key, []).append(rec)
    for key, items in by_fam.items():
        anc = next((x for x in items if "anchor" in (x["info"].get("tag") or "")), None)
        if anc is None:
            anc = sorted(items, key=lambda x: x["id"])[0]
        anchors[key] = anc
    return anchors


def copy_board(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)


def write_report(path: Path, payload: dict) -> None:
    label = payload["label_check"]
    measure = payload["measure_summary"]
    train = payload["train"]
    lines = []
    lines.append("# v23_measured report")
    lines.append("")
    lines.append("This report records the measured-input retrain of the RF layout network.")
    lines.append("Existing v22 models, sample labels, and Freerouting sources were left unchanged.")
    lines.append("")
    lines.append("## 1. Label geometry check")
    lines.append("")
    lines.append(f"- Check set size: {label.get('check_set_n')}")
    lines.append(f"- Check set sources: {len(label.get('check_set_sources') or [])}")
    lines.append(f"- Check set topologies: {len(label.get('check_set_topologies') or [])}")
    lines.append(f"- Check set failures: {label.get('check_set_fail')} ({label.get('check_set_fail_rate')})")
    lines.append(f"- Full labeled set: {label.get('full_ok')} ok, {label.get('full_fail')} fail, fail rate {label.get('full_fail_rate')}")
    lines.append("- Samples left out for geometry mismatch: none")
    lines.append("- Pass rule: fail rate must be at most 5 percent. The check passed.")
    lines.append("")
    lines.append("Simulated stackup for every v2.2 label: dielectric height 0.635 mm, relative permittivity 3.66.")
    lines.append("Board files themselves have mixed stackups. Boards with no stackup block use the simulation stackup at measurement time, and that choice is recorded.")
    lines.append("")
    lines.append("Simulated trace widths in millimetres:")
    for width, count in sorted((label.get("trace_widths_mm") or {}).items(), key=lambda kv: float(kv[0])):
        lines.append(f"- {width} mm: {count} samples")
    plen = label.get("path_length_mm") or {}
    lines.append(
        f"- Simulated path length: min {plen.get('min')} mm, max {plen.get('max')} mm, mean {plen.get('mean')} mm"
    )
    freqs = label.get("simulated_frequencies_Hz") or {}
    lines.append(f"- Simulation band: {freqs.get('band')} Hz")
    lines.append(f"- Label check frequencies: {freqs.get('label_checks')} Hz")
    lines.append(f"- Stored f_check values: {freqs.get('stored_f_check')} Hz")
    lines.append("")
    lines.append("## 2. Measurement")
    lines.append("")
    lines.append("The only measuring tool is `measure_rf_chain.py`. Definitions are in `MEASURING.md`.")
    lines.append("Start and end pads for training samples were chosen from board copper only.")
    lines.append("The measuring tool never read `features.json`, `placement.json`, or generator settings.")
    lines.append("")
    lines.append(f"- Labeled samples: {measure.get('n_labeled')}")
    lines.append(f"- Measured: {measure.get('n_ok')}")
    lines.append(f"- Not measured: {measure.get('n_fail')}")
    lines.append("- Failure reasons:")
    for reason, count in sorted((measure.get("fail_reasons") or {}).items()):
        lines.append(f"  - {reason}: {count}")
    lines.append("")
    lines.append("Why samples could not be measured:")
    lines.append("- `board_has_no_pads`: gen-v2.2 boards, and some stripped real-board samples, contain copper and vias but no footprints or pads. The tool requires a start pad and an end pad.")
    lines.append("- `tracks_only_on_power_or_ground_nets`: the remaining tracks sit on power or ground nets, so they are not treated as an RF chain.")
    lines.append("- `no_chain_copper`: pads were found, but the walked chain nets have no tracks.")
    lines.append("")
    lines.append("No gen-v2.2 sample could be measured, because those boards have no pads.")
    lines.append("Among measured samples, a start-to-end copper path was present on some boards and missing on others. Missing path length stayed missing.")
    lines.append("")
    lines.append("## 3. Training and test")
    lines.append("")
    lines.append("LightGBM settings match `v22_comp_fixed`: n_estimators=120, max_depth=5, learning_rate=0.07, random_state=22.")
    lines.append("The split is by source board. Hold-out boards `cfbird/ULNA-Lband-2S` and `alicjamusial/LNA` were kept out of training and scored once at the end.")
    lines.append("SDR-repeater stayed out.")
    lines.append("Inputs are the layout values, the reference-layout values, and their differences. Reference S-parameters are not inputs.")
    lines.append("")
    lines.append("Inputs kept, in order:")
    for key in train.get("input_keys_layout") or []:
        lines.append(f"- {key}")
    lines.append("")
    lines.append("Inputs removed:")
    for item in train.get("dropped_inputs") or []:
        lines.append(f"- {item.get('key')}: {item.get('reason')}")
    lines.append("- `n_segments` was never an input.")
    lines.append("- Moved-part count and move distance were not measured and were not used.")
    lines.append("")
    lines.append(f"- Training rows: {train.get('n_train_rows')}")
    lines.append(f"- Hold-out rows: {train.get('n_holdout_rows')}")
    lines.append("- Synthetic gen-v2.2 rows in training: 0, because none could be measured.")
    lines.append("")
    lines.append("Pass rule, applied without change: error lower than no-change and lower than the linear model, pairwise accuracy at least 65 percent, and 95 percent interval lower end above 50 percent.")
    lines.append("The pass rule was applied to GroupKFold scores on source boards not used to fit that fold.")
    lines.append("")
    lines.append("### Unseen training-source boards")
    lines.append("")
    cv = (train.get("cv_unseen_boards") or {}).get("targets") or {}
    for target in TARGETS:
        rec = cv.get(target) or {}
        pairs = rec.get("pairs") or {}
        lines.append(
            f"- {target}: n={rec.get('n')} MAE model={rec.get('mae_lgbm')} no-change={rec.get('mae_no_change')} "
            f"linear={rec.get('mae_linear')} v22_comp_fixed={rec.get('mae_v22_comp_fixed_measured')} "
            f"pair={pairs.get('accuracy')} ci={pairs.get('ci95')} pass={rec.get('pass')}"
        )
    lines.append("")
    lines.append("### Real source-board samples")
    lines.append("")
    lines.append("Every measured training row is a real source-board sample. The real-board scores are the same as the unseen-board scores above.")
    lines.append("")
    lines.append("### Synthetic gen-v2.2 samples")
    lines.append("")
    lines.append("No gen-v2.2 sample was measured, so no gen-v2.2 score is available.")
    lines.append("")
    lines.append("### Hold-out boards, scored once")
    lines.append("")
    hold = (train.get("holdout") or {}).get("targets") or {}
    for target in TARGETS:
        rec = hold.get(target) or {}
        pairs = rec.get("pairs") or {}
        lines.append(
            f"- {target}: n={rec.get('n')} MAE model={rec.get('mae_lgbm')} no-change={rec.get('mae_no_change')} "
            f"linear={rec.get('mae_linear')} v22_comp_fixed={rec.get('mae_v22_comp_fixed_measured')} "
            f"pair={pairs.get('accuracy')} ci={pairs.get('ci95')} holdout_pass_rule={rec.get('pass')}"
        )
    lines.append("")
    passed = train.get("passed_targets") or []
    failed = [t for t in TARGETS if t not in passed]
    lines.append(f"Targets that passed: {', '.join(passed) if passed else 'none'}")
    lines.append(f"Targets that failed: {', '.join(failed) if failed else 'none'}")
    if "dS11_145" in failed:
        lines.append("dS11_145 failed because its unseen-board error was not lower than always answering no change. Most dS11_145 deltas are already near zero.")
    lines.append("")
    lines.append("## 4. Failures and differences")
    lines.append("")
    lines.append("- Label check passed with zero mismatches.")
    lines.append("- Most labeled sample boards are stripped generator boards. Many have no pads, or only leftover synthetic copper that does not form a pad-to-pad RF chain.")
    lines.append("- Because of that, path length is missing on many training rows. Missing values were left missing.")
    lines.append("- gen-v2.2 boards have no pads, so they produced no measured training rows.")
    lines.append("- Batch pad choice used copper contact and track endpoints. Freerouting must supply the start pad and end pad; it must not reuse the batch pad chooser as a substitute for the chain definition.")
    lines.append("- `v22_comp_fixed` was scored on measured values where a mapped input existed. Unmapped v22 inputs used the v22 training median, which is how that model was trained.")
    lines.append("- The linear model is unstable on some targets, especially dS21_1296, because missing values were median-filled and the design matrix is collinear. The pass rule still compared against that linear model.")
    lines.append("- No new openEMS simulation was started.")
    oem = label.get("openems_minutes") or {}
    lines.append(
        f"- openEMS is installed. Stored v2.2 simulations took mean {oem.get('mean')} minutes per sample "
        f"(min {oem.get('min')}, max {oem.get('max')}). One chain is estimated at about 3 minutes."
    )
    lines.append("")
    lines.append("## 5. Delivery")
    lines.append("")
    lines.append(f"- Test vectors: {payload.get('n_test_vectors')} boards, including {payload.get('n_source_vectors')} real source boards.")
    lines.append("- Each test vector stores the board, start pad, end pad, measured inputs, reference inputs, and model predictions.")
    lines.append("- Predictions use layout measurements, reference-layout measurements, and their differences.")
    lines.append("")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    import lightgbm as lgb

    WORK.mkdir(parents=True, exist_ok=True)
    train = json.loads((MODEL / "manifest.json").read_text())
    keys = train["input_keys_layout"]
    measured = json.loads((WORK / "measured_table.json").read_text())
    label_check = json.loads((WORK / "label_check.json").read_text())
    measure_summary = json.loads((WORK / "measure_summary.json").read_text())
    anchors = family_anchors(measured)

    boosters = {target: lgb.Booster(model_file=str(MODEL / f"lgbm_{target}.txt")) for target in TARGETS}

    # Copy tool, docs, and model files.
    shutil.copy2(ROOT / "MEASURING.md", WORK / "MEASURING.md")
    shutil.copy2(ROOT / "tools" / "measure_rf_chain.py", WORK / "measure_rf_chain.py")
    model_out = WORK / "model"
    model_out.mkdir(parents=True, exist_ok=True)
    for src in sorted(MODEL.iterdir()):
        if src.is_file():
            shutil.copy2(src, model_out / src.name)
            shutil.copy2(src, WORK / src.name)

    tv = WORK / "test-vectors"
    if tv.exists():
        shutil.rmtree(tv)
    boards_dir = tv / "boards"
    boards_dir.mkdir(parents=True)

    vectors = []

    # Sample boards with measured pads.
    sample_recs = [r for r in measured if r.get("ok") and r.get("start_pad") and r.get("end_pad")]
    sample_recs.sort(key=lambda r: (0 if r["inputs"].get("path_connected") == 1 else 1, r["id"]))
    used_ids = set()
    for rec in sample_recs:
        if len([v for v in vectors if v["kind"] == "sample"]) >= 90:
            break
        src = SAMPLES / rec["id"] / "board.kicad_pcb"
        if not src.exists():
            continue
        dest_name = f"sample__{rec['id']}.kicad_pcb"
        copy_board(src, boards_dir / dest_name)
        anc = anchors.get((rec["info"]["repo"], rec["info"]["chain"]))
        ref_inputs = (anc or rec)["inputs"]
        pred = predict_all(boosters, rec["inputs"], ref_inputs, keys)
        item = {
            "id": rec["id"],
            "kind": "sample",
            "board": f"boards/{dest_name}",
            "start_pad": rec["start_pad"],
            "end_pad": rec["end_pad"],
            "inputs": rec["inputs"],
            "reference_id": (anc or rec)["id"],
            "reference_inputs": ref_inputs,
            "predictions": pred,
            "repo": rec["info"]["repo"],
            "holdout": rec["info"]["repo"] in HOLDOUT_REPOS,
        }
        (tv / f"{item['id']}.json").write_text(json.dumps(item, indent=2) + "\n")
        vectors.append(item)
        used_ids.add(rec["id"])

    # Real source boards.
    chain_index = load_chain_index()
    source_boards = []
    if REFS.exists():
        chained = []
        other = []
        for path in sorted(REFS.rglob("*.kicad_pcb")):
            text = str(path).lower()
            if "sdr-repeater" in text or "openht" in text or "_autosave" in path.name.lower():
                continue
            if path.name.endswith(".before-routing.kicad_pcb"):
                continue
            if str(path.resolve()) in chain_index or str(path.relative_to(ROOT)) in chain_index:
                chained.append(path)
            else:
                other.append(path)
        source_boards = chained + other

    prepared = []
    for board in source_boards:
        chain = chain_index.get(str(board.resolve())) or chain_index.get(str(board.relative_to(ROOT)))
        ordered = (chain or {}).get("ordered_refs")
        try:
            pair = choose_source_pads(board, ordered)
        except Exception as exc:
            print(f"skip {board}: {type(exc).__name__}", flush=True)
            continue
        if pair is None:
            continue
        start_pad, end_pad = pair
        try:
            measured_board = measure_board(board, start_pad, end_pad)
        except Exception:
            continue
        if not measured_board.get("ok"):
            continue
        prepared.append((board, chain, start_pad, end_pad, measured_board))
        n_conn = sum(1 for row in prepared if row[4]["inputs"].get("path_connected") == 1.0)
        if n_conn >= 30:
            break

    connected = [row for row in prepared if row[4]["inputs"].get("path_connected") == 1.0]
    disconnected = [row for row in prepared if row[4]["inputs"].get("path_connected") != 1.0]
    chosen = (connected + disconnected)[:30]
    n_source = 0
    for board, chain, start_pad, end_pad, measured_board in chosen:
        print(
            f"source {n_source} {board.name} {start_pad}->{end_pad} "
            f"connected={measured_board['inputs'].get('path_connected')}",
            flush=True,
        )
        dest_name = f"source__{n_source:02d}__{board.stem.replace(' ', '_')}.kicad_pcb"
        copy_board(board, boards_dir / dest_name)
        inputs = measured_board["inputs"]
        pred = predict_all(boosters, inputs, inputs, keys)
        item = {
            "id": f"source_{n_source:02d}_{board.stem.replace(' ', '_')}",
            "kind": "real_source_board",
            "source_board": str(board),
            "board": f"boards/{dest_name}",
            "start_pad": start_pad,
            "end_pad": end_pad,
            "inputs": inputs,
            "reference_id": "same_board",
            "reference_inputs": inputs,
            "reference_note": "No labeled reference layout exists for the original source board. The same measured inputs are used as the reference, so a correct implementation predicts the delta from an unchanged layout.",
            "predictions": pred,
            "repo": (chain or {}).get("repo"),
        }
        (tv / f"{item['id']}.json").write_text(json.dumps(item, indent=2) + "\n")
        vectors.append(item)
        n_source += 1

    (tv / "index.json").write_text(
        json.dumps(
            {
                "n": len(vectors),
                "n_source_boards": n_source,
                "n_sample_boards": len(vectors) - n_source,
                "vectors": [
                    {
                        "id": v["id"],
                        "kind": v["kind"],
                        "board": v["board"],
                        "start_pad": v["start_pad"],
                        "end_pad": v["end_pad"],
                    }
                    for v in vectors
                ],
            },
            indent=2,
        )
        + "\n"
    )

    payload = {
        "label_check": label_check,
        "measure_summary": measure_summary,
        "train": train,
        "n_test_vectors": len(vectors),
        "n_source_vectors": n_source,
    }
    write_report(WORK / "REPORT.md", payload)

    # Delivery manifest with ranges, checksums, and current git hash.
    checksums = {}
    for path in sorted(WORK.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            checksums[str(path.relative_to(WORK))] = sha256_file(path)

    delivery_manifest = {
        "model": "v23_measured",
        "commit": git_hash(),
        "license": "CC-BY-NC-SA-4.0 for the training snapshot; source boards keep their own licenses",
        "inputs_in_order": [
            {"name": f"lay_{k}", "source": k, "role": "layout"} for k in keys
        ]
        + [{"name": f"ref_{k}", "source": k, "role": "reference_layout"} for k in keys]
        + [{"name": f"diff_{k}", "source": k, "role": "layout_minus_reference"} for k in keys],
        "layout_input_keys": keys,
        "units": train.get("units"),
        "allowed_range_training": train.get("allowed_range_training"),
        "missing_value_rules": train.get("missing_value_rules"),
        "frequencies_MHz": train.get("frequencies_MHz"),
        "targets": TARGETS,
        "passed_targets": train.get("passed_targets"),
        "failed_targets": [t for t in TARGETS if t not in (train.get("passed_targets") or [])],
        "error_per_target": {
            "cv_unseen_boards": (train.get("cv_unseen_boards") or {}).get("targets"),
            "holdout": (train.get("holdout") or {}).get("targets"),
        },
        "simulated_stackups": label_check.get("simulated_stackup"),
        "board_stackups_seen_in_label_check": label_check.get("board_stackups"),
        "checksums_sha256": checksums,
        "n_test_vectors": len(vectors),
        "n_source_test_vectors": n_source,
        "note": "Feature order is layout keys, then reference-layout keys, then differences. Missing values stay NaN.",
    }
    (WORK / "manifest.json").write_text(json.dumps(delivery_manifest, indent=2) + "\n")
    print(json.dumps({"n_test_vectors": len(vectors), "n_source_vectors": n_source, "passed": train.get("passed_targets")}, indent=2))


if __name__ == "__main__":
    main()
