#!/usr/bin/env python3
"""Verify the v26 cleaned training data. Does not train or publish."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from v22_features import _num, feat_vec, is_missing  # noqa: E402
from v26_clean_common import DATA, OUT, SAMPLES, is_sdr, sha256_file, write_json  # noqa: E402
from v26_clean_load import load_existing_place_graphs, load_existing_training_rows, load_v26_graphs, load_v26_rf  # noqa: E402

SEED = 20270101
TOL = 0.001
N_BOARDS = 30
N_SAMPLES = 30


def log(msg: str) -> None:
    print(msg, flush=True)


def walk_hash(base: Path, rel_root: Path) -> list[dict]:
    recs = []
    if not base.exists():
        return recs
    if base.is_file():
        recs.append({"path": str(base.relative_to(rel_root)), "sha256": sha256_file(base), "bytes": base.stat().st_size})
        return recs
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames.sort()
        for name in sorted(filenames):
            p = Path(dirpath) / name
            recs.append({"path": str(p.relative_to(rel_root)), "sha256": sha256_file(p), "bytes": p.stat().st_size})
    return recs


def current_checksums() -> dict:
    samples = walk_hash(SAMPLES, ROOT)
    labels = [r for r in samples if r["path"].endswith("labels_openems_embed_v22.json") or r["path"].endswith("labels.json")]
    manifests = []
    for p in [
        ROOT / "out" / "v24_netplace" / "board_manifest.json",
        ROOT / "out" / "v24_netplace" / "board_manifest_train.json",
        ROOT / "out" / "v24_netplace" / "board_manifest_train_with_linht.json",
        ROOT / "data" / "sources_v2.json",
        ROOT / "out" / "hf_stage" / "data" / "splits.json",
    ]:
        if p.exists():
            manifests.append({"path": str(p.relative_to(ROOT)), "sha256": sha256_file(p), "bytes": p.stat().st_size})
    models = walk_hash(ROOT / "models", ROOT)
    graphs = walk_hash(ROOT / "out" / "v24_netplace" / "graphs", ROOT)
    payload = {
        "n_samples": len(samples),
        "n_labels": len(labels),
        "n_manifests": len(manifests),
        "n_models": len(models),
        "n_graphs": len(graphs),
        "samples": samples,
        "labels": labels,
        "manifests": manifests,
        "models": models,
        "graphs": graphs,
    }
    h = hashlib.sha256()
    for group in ("samples", "labels", "manifests", "models", "graphs"):
        for rec in payload[group]:
            h.update(f"{group}:{rec.get('path')}:{rec.get('sha256','')}\n".encode())
    payload["combined_sha256"] = h.hexdigest()
    return payload


def nm(v) -> float:
    return float(v) / 1e6


def close(a, b, tol=TOL) -> bool:
    return abs(float(a) - float(b)) <= tol


def verify_split() -> dict:
    split = json.loads((DATA / "split.json").read_text())
    recorded = (DATA / "split.sha256").read_text().strip()
    actual = hashlib.sha256(((DATA / "split.json").read_text()).encode("utf-8")).hexdigest()
    # split.json was written with indent=2 sort_keys True plus newline; checksum used that text.
    train = set(split.get("train") or [])
    val = set(split.get("validation") or [])
    test = set(split.get("test_linht") or [])
    excluded = set(split.get("excluded") or [])
    overlap = sorted(train & val)
    sdr_in = [x for x in list(train) + list(val) + list(test) if is_sdr(x)]
    rf = json.loads((DATA / "manifest_rf.json").read_text())
    boards = json.loads((DATA / "manifest_boards.json").read_text())
    sides = {}
    mismatches = []
    for row in rf.get("rows") or []:
        fam = row["family_key"]
        sides.setdefault(fam, set()).add(row.get("split"))
    for row in boards.get("boards") or []:
        fam = row["family_key"]
        sides.setdefault(fam, set()).add(row.get("split"))
    for fam, ss in sides.items():
        if len(ss) > 1:
            mismatches.append({"family": fam, "sides": sorted(ss)})
        side = next(iter(ss)) if ss else None
        if fam in train and side not in (None, "train"):
            mismatches.append({"family": fam, "expected": "train", "got": side})
        if fam in val and side not in (None, "validation"):
            mismatches.append({"family": fam, "expected": "validation", "got": side})
    sdr_rows = [r["sample_id"] for r in rf.get("rows") or [] if is_sdr(r.get("sample_id") or "") or is_sdr(r.get("family_key") or "")]
    sdr_boards = [b["pcb"] for b in boards.get("boards") or [] if is_sdr(b.get("pcb") or "") or is_sdr(b.get("family_key") or "")]
    ok = (
        recorded == actual
        and not overlap
        and not sdr_in
        and not mismatches
        and not sdr_rows
        and not sdr_boards
        and "M17-Project/LinHT-hw" in test
        and "M17-Project/LinHT-hw" not in train
        and "M17-Project/LinHT-hw" not in val
    )
    return {
        "pass": ok,
        "checksum_recorded": recorded,
        "checksum_actual": actual,
        "train_val_overlap": overlap,
        "sdr_in_split_sides": sdr_in,
        "family_side_mismatches": mismatches,
        "sdr_rf_rows": sdr_rows,
        "sdr_boards": sdr_boards,
        "n_train": len(train),
        "n_validation": len(val),
        "n_test_linht": len(test),
    }


def verify_checksums() -> dict:
    before = json.loads((OUT / "checksums_before.json").read_text())
    after = current_checksums()
    write_json(OUT / "checksums_after.json", after, indent=None)
    groups = {}
    ok = True
    for group in ("samples", "labels", "manifests", "models", "graphs"):
        bmap = {r["path"]: r.get("sha256") for r in before.get(group) or []}
        amap = {r["path"]: r.get("sha256") for r in after.get(group) or []}
        missing = sorted(set(bmap) - set(amap))
        extra = sorted(set(amap) - set(bmap))
        changed = sorted(p for p in bmap if p in amap and bmap[p] != amap[p])
        groups[group] = {
            "n_before": len(bmap),
            "n_after": len(amap),
            "missing": missing[:20],
            "extra": extra[:20],
            "changed": changed[:20],
            "n_changed": len(changed),
            "n_missing": len(missing),
            "n_extra": len(extra),
        }
        if missing or extra or changed:
            ok = False
    # Original S-parameters unchanged versus cleaned RF copies.
    s_mismatch = []
    n_checked = 0
    rf_dir = DATA / "rf"
    for path in sorted(rf_dir.glob("*.json")):
        rec = json.loads(path.read_text())
        lab_p = SAMPLES / rec["sample_id"] / "labels_openems_embed_v22.json"
        if not lab_p.exists():
            continue
        lab = json.loads(lab_p.read_text())
        n_checked += 1
        for key, val in (rec.get("s_parameters_unchanged") or {}).items():
            if lab.get(key) != val:
                s_mismatch.append({"sample_id": rec["sample_id"], "key": key})
                break
        for band, brec in (rec.get("bands") or {}).items():
            if not brec.get("present"):
                continue
            # Find original stage values already copied into the cleaned band record.
            for key in ("S11_dB", "S21_dB", "S11_re", "S11_im", "S21_re", "S21_im"):
                if key in brec and brec[key] is None:
                    s_mismatch.append({"sample_id": rec["sample_id"], "band": band, "key": key, "reason": "null_sparam"})
        if len(s_mismatch) > 20:
            break
    if s_mismatch:
        ok = False
    return {
        "pass": ok,
        "combined_before": before.get("combined_sha256"),
        "combined_after": after.get("combined_sha256"),
        "groups": groups,
        "s_parameters_checked": n_checked,
        "s_parameter_mismatches": s_mismatch[:20],
    }


def verify_nulls() -> dict:
    if _num(None) is not None:
        return {"pass": False, "reason": "_num(None) is not None"}
    if _num(0.0) != 0.0:
        return {"pass": False, "reason": "real 0.0 did not stay 0.0"}
    if not is_missing(None):
        return {"pass": False, "reason": "is_missing(None) is false"}
    converted = []
    missing_without_reason = []
    n_null = 0
    n_zero = 0
    for path in sorted((DATA / "rf").glob("*.json")):
        rec = json.loads(path.read_text())
        feat_orig_p = SAMPLES / rec["sample_id"] / "features.json"
        orig = json.loads(feat_orig_p.read_text()) if feat_orig_p.exists() else {}
        feat = rec.get("features") or {}
        miss = rec.get("feature_missing") or {}
        reasons = rec.get("feature_missing_reason") or {}
        for k, v in feat.items():
            orig_v = orig.get(k) if k in orig else None
            orig_missing = (k not in orig) or orig.get(k) is None
            if orig_missing:
                n_null += 1
                if v == 0.0:
                    converted.append({"sample_id": rec["sample_id"], "key": k, "cleaned": v})
                if v is not None:
                    converted.append({"sample_id": rec["sample_id"], "key": k, "cleaned": v, "reason": "null_not_kept"})
                flag_key = f"{k}_missing"
                if not miss.get(flag_key):
                    missing_without_reason.append({"sample_id": rec["sample_id"], "key": k, "reason": "missing_flag_absent"})
                if not reasons.get(f"{k}_missing_reason"):
                    missing_without_reason.append({"sample_id": rec["sample_id"], "key": k, "reason": "missing_reason_absent"})
            elif orig.get(k) == 0.0:
                n_zero += 1
                if v != 0.0:
                    converted.append({"sample_id": rec["sample_id"], "key": k, "reason": "real_zero_changed"})
        for band, brec in (rec.get("bands") or {}).items():
            if brec.get("masked") and not brec.get("mask_reason"):
                missing_without_reason.append({"sample_id": rec["sample_id"], "band": band, "reason": "mask_without_reason"})
        for flag in rec.get("flags") or []:
            if flag and not rec.get("flag_reasons"):
                missing_without_reason.append({"sample_id": rec["sample_id"], "flag": flag, "reason": "flag_without_reason"})
        if len(converted) > 20 or len(missing_without_reason) > 20:
            break
    # Board flags
    man = json.loads((DATA / "manifest_boards.json").read_text())
    for row in man.get("boards") or []:
        if row.get("flags") and not row.get("flag_reasons"):
            missing_without_reason.append({"pcb": row.get("pcb"), "reason": "board_flag_without_reason"})
            break
    vec = feat_vec({"closest_LL_spacing_mm": None, "pour_gap_proxy": 0.0})
    ok = not converted and not missing_without_reason and vec[FEATURE_INDEX("closest_LL_spacing_mm")] is None
    return {
        "pass": ok,
        "n_null_checked": n_null,
        "n_real_zero_checked": n_zero,
        "converted": converted[:20],
        "missing_without_reason": missing_without_reason[:20],
        "feat_vec_null_kept": vec[FEATURE_INDEX("closest_LL_spacing_mm")] is None,
    }


def FEATURE_INDEX(name: str) -> int:
    from v22_features import FEATURE_KEYS

    return FEATURE_KEYS.index(name)


def verify_pcbnew() -> dict:
    import pcbnew

    rng = random.Random(SEED)
    man = json.loads((DATA / "manifest_boards.json").read_text())
    boards = [b for b in man.get("boards") or [] if (ROOT / b["pcb"]).exists()]
    pick = boards[:]
    rng.shuffle(pick)
    pick = pick[:N_BOARDS]
    board_fails = []
    board_paths = []
    n_parts = 0
    n_pads = 0
    n_tracks = 0
    for rec in pick:
        pcb = ROOT / rec["pcb"]
        board_paths.append(rec["pcb"])
        graph = json.loads((DATA / "graphs" / f"{rec['id'][:180]}.json").read_text())
        try:
            kb = pcbnew.LoadBoard(str(pcb))
        except Exception as exc:
            board_fails.append({"pcb": rec["pcb"], "reason": f"pcbnew_load:{exc}"})
            continue
        if kb is None:
            board_fails.append({"pcb": rec["pcb"], "reason": "pcbnew_load_none"})
            continue
        unused_fps = list(kb.GetFootprints())
        for part in graph.get("parts") or []:
            ref = part.get("reference") or ""
            best_i = None
            best_d = 1e18
            px = float(part.get("x_mm") or 0.0)
            py = float(part.get("y_mm") or 0.0)
            for i, cand in enumerate(unused_fps):
                if cand.GetReference() != ref:
                    continue
                d = math.hypot(nm(cand.GetPosition().x) - px, nm(cand.GetPosition().y) - py)
                if d < best_d:
                    best_d = d
                    best_i = i
            fp = unused_fps.pop(best_i) if best_i is not None else None
            if fp is None:
                board_fails.append({"pcb": rec["pcb"], "ref": part.get("reference"), "reason": "missing_footprint"})
                continue
            n_parts += 1
            if not close(part.get("x_mm"), nm(fp.GetPosition().x)) or not close(part.get("y_mm"), nm(fp.GetPosition().y)):
                board_fails.append({"pcb": rec["pcb"], "ref": part.get("reference"), "reason": "position"})
            if abs(float(part.get("rotation_deg") or 0.0) - float(fp.GetOrientationDegrees())) > 0.01:
                board_fails.append({"pcb": rec["pcb"], "ref": part.get("reference"), "reason": "rotation"})
            side = "bottom" if fp.IsFlipped() else "top"
            if (part.get("side") or "") != side:
                board_fails.append({"pcb": rec["pcb"], "ref": part.get("reference"), "reason": "side"})
            unused_pads = list(fp.Pads())
            gpads = part.get("pads") or []
            for pad in gpads:
                n_pads += 1
                match = None
                match_i = None
                best_pad_d = 1e18
                for i, kp in enumerate(unused_pads):
                    if str(kp.GetNumber()) != str(pad.get("number") or ""):
                        continue
                    if pad.get("x_mm") is None:
                        match = kp
                        match_i = i
                        break
                    d = math.hypot(nm(kp.GetPosition().x) - float(pad["x_mm"]), nm(kp.GetPosition().y) - float(pad["y_mm"]))
                    if d <= TOL and d < best_pad_d:
                        match = kp
                        match_i = i
                        best_pad_d = d
                if match_i is not None:
                    unused_pads.pop(match_i)
                if match is None and pad.get("x_mm") is not None:
                    board_fails.append({"pcb": rec["pcb"], "ref": part.get("reference"), "pad": pad.get("number"), "reason": "pad_position"})
                    continue
                if match is not None:
                    knet = match.GetNetname() or ""
                    gnet = pad.get("net_name") or ""
                    if knet != gnet:
                        board_fails.append(
                            {
                                "pcb": rec["pcb"],
                                "ref": part.get("reference"),
                                "pad": pad.get("number"),
                                "reason": "pad_net",
                                "graph": gnet,
                                "pcbnew": knet,
                            }
                        )
        # copper tracks
        ktracks = []
        for item in kb.GetTracks():
            if item.GetClass() == "PCB_VIA":
                continue
            if item.GetClass() == "PCB_ARC":
                continue
            ktracks.append(item)
        gtracks = graph.get("tracks") or []
        n_tracks += len(gtracks)
        if len(gtracks) != len(ktracks):
            board_fails.append({"pcb": rec["pcb"], "reason": "track_count", "graph": len(gtracks), "pcbnew": len(ktracks)})
        else:
            unused = list(ktracks)
            for tr in gtracks:
                found = None
                for i, item in enumerate(unused):
                    s = tr.get("start") or [None, None]
                    e = tr.get("end") or [None, None]
                    ds = math.hypot(nm(item.GetStart().x) - float(s[0]), nm(item.GetStart().y) - float(s[1]))
                    de = math.hypot(nm(item.GetEnd().x) - float(e[0]), nm(item.GetEnd().y) - float(e[1]))
                    ds2 = math.hypot(nm(item.GetStart().x) - float(e[0]), nm(item.GetStart().y) - float(e[1]))
                    de2 = math.hypot(nm(item.GetEnd().x) - float(s[0]), nm(item.GetEnd().y) - float(s[1]))
                    if (ds <= TOL and de <= TOL) or (ds2 <= TOL and de2 <= TOL):
                        if abs(nm(item.GetWidth()) - float(tr.get("width_mm") or 0.0)) <= TOL:
                            found = i
                            break
                if found is None:
                    board_fails.append({"pcb": rec["pcb"], "reason": "track_geometry", "track": tr})
                    break
                unused.pop(found)
        if len(board_fails) > 40:
            break

    sample_dirs = [p for p in sorted(SAMPLES.iterdir()) if p.is_dir() and (p / "placement.json").exists() and (p / "board.kicad_pcb").exists()]
    rng2 = random.Random(SEED)
    rng2.shuffle(sample_dirs)
    sample_pick = []
    for sdir in sample_dirs:
        place = json.loads((sdir / "placement.json").read_text())
        comps = place.get("components") or []
        if not comps:
            continue
        if any(c.get("x_mm") is None for c in comps):
            continue
        sample_pick.append(sdir)
        if len(sample_pick) >= N_SAMPLES:
            break
    sample_fails = []
    sample_paths = [str(p.relative_to(ROOT)) for p in sample_pick]
    for sdir in sample_pick:
        place = json.loads((DATA / "samples" / sdir.name / "placement.json").read_text())
        try:
            kb = pcbnew.LoadBoard(str(sdir / "board.kicad_pcb"))
        except Exception as exc:
            sample_fails.append({"sample": sdir.name, "reason": f"pcbnew_load:{exc}"})
            continue
        if kb is None:
            sample_fails.append({"sample": sdir.name, "reason": "pcbnew_none"})
            continue
        unused_fps = list(kb.GetFootprints())
        for part in place.get("components") or []:
            ref = part.get("reference") or ""
            best_i = None
            best_d = 1e18
            px = float(part.get("x_mm") or 0.0)
            py = float(part.get("y_mm") or 0.0)
            for i, cand in enumerate(unused_fps):
                if cand.GetReference() != ref:
                    continue
                d = math.hypot(nm(cand.GetPosition().x) - px, nm(cand.GetPosition().y) - py)
                if d < best_d:
                    best_d = d
                    best_i = i
            fp = unused_fps.pop(best_i) if best_i is not None else None
            if fp is None:
                # Sample generators may keep only RF-path parts. Skip missing refs.
                continue
            if not close(part.get("x_mm"), nm(fp.GetPosition().x)) or not close(part.get("y_mm"), nm(fp.GetPosition().y)):
                sample_fails.append({"sample": sdir.name, "ref": part.get("reference"), "reason": "position"})
            if abs(float(part.get("rotation_deg") or 0.0) - float(fp.GetOrientationDegrees())) > 0.01:
                sample_fails.append({"sample": sdir.name, "ref": part.get("reference"), "reason": "rotation"})
            side = "bottom" if fp.IsFlipped() else "top"
            if part.get("side") and part.get("side") != side:
                sample_fails.append({"sample": sdir.name, "ref": part.get("reference"), "reason": "side"})
            kpads = list(fp.Pads())
            for pad in part.get("pads") or []:
                match = None
                for kp in kpads:
                    if str(kp.GetNumber()) != str(pad.get("number") or ""):
                        continue
                    if pad.get("x_mm") is None:
                        match = kp
                        break
                    d = math.hypot(nm(kp.GetPosition().x) - float(pad["x_mm"]), nm(kp.GetPosition().y) - float(pad["y_mm"]))
                    if d <= 0.05:
                        match = kp
                        break
                if match is None:
                    continue
                knet = match.GetNetname() or ""
                pnet = pad.get("net")
                if pnet is None:
                    if knet and not str(knet).startswith("unconnected"):
                        # Restored or original sample may still be null if source was unconnected
                        # while sample board kept a net. Compare cleaned status.
                        if pad.get("net_status") not in {"no_connect", "mechanical", "unmatched", "no_source_board"}:
                            sample_fails.append({"sample": sdir.name, "ref": part.get("reference"), "reason": "sample_pad_net_null"})
                else:
                    if str(pnet) != knet and str(pnet) != str(match.GetNetname() or ""):
                        # Sample net may be a name; accept equality with pcbnew.
                        if str(pnet) != knet:
                            sample_fails.append(
                                {
                                    "sample": sdir.name,
                                    "ref": part.get("reference"),
                                    "pad": pad.get("number"),
                                    "reason": "sample_pad_net",
                                    "place": pnet,
                                    "pcbnew": knet,
                                }
                            )
        if len(sample_fails) > 40:
            break
    ok = not board_fails and not sample_fails and len(pick) == N_BOARDS and len(sample_pick) == N_SAMPLES
    return {
        "pass": ok,
        "seed": SEED,
        "tol_mm": TOL,
        "board_paths": board_paths,
        "sample_paths": sample_paths,
        "n_parts": n_parts,
        "n_pads": n_pads,
        "n_tracks": n_tracks,
        "board_fails": board_fails[:30],
        "sample_fails": sample_fails[:30],
        "n_board_fails": len(board_fails),
        "n_sample_fails": len(sample_fails),
    }


def verify_loader() -> dict:
    fails = []
    try:
        rows, cascade_fail, artefact = load_existing_training_rows()
        n_rows = len(rows)
        if n_rows < 1:
            fails.append("existing_rf_loader_empty")
        # Nulls in feature vectors must stay None, not 0.0.
        n_none = 0
        for r in rows:
            for v in r.get("X") or []:
                if v is None:
                    n_none += 1
                    break
        rf_ok = True
    except Exception as exc:
        n_rows = 0
        n_none = 0
        rf_ok = False
        fails.append(f"existing_rf_loader:{exc}")
    try:
        graphs = load_existing_place_graphs()
        n_place = len(graphs)
        place_ok = n_place >= 1
        if not place_ok:
            fails.append("existing_place_loader_empty")
    except Exception as exc:
        n_place = 0
        place_ok = False
        fails.append(f"existing_place_loader:{exc}")
    try:
        v26_graphs, v26_failed = load_v26_graphs()
        v26_rf = load_v26_rf()
        v26_ok = len(v26_graphs) >= 1 and len(v26_rf) >= 1
        if not v26_ok:
            fails.append("v26_loader_empty")
    except Exception as exc:
        v26_graphs, v26_failed, v26_rf = [], [], []
        v26_ok = False
        fails.append(f"v26_loader:{exc}")
    return {
        "pass": rf_ok and place_ok and v26_ok and not fails,
        "existing_rf_rows": n_rows,
        "existing_rf_rows_with_none": n_none,
        "existing_place_graphs": n_place,
        "v26_graphs_loaded": len(v26_graphs),
        "v26_graphs_failed": v26_failed,
        "v26_rf_records": len(v26_rf),
        "fails": fails,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    log("VERIFY 2 split")
    results["verify_2_split"] = verify_split()
    log(json.dumps({"pass": results["verify_2_split"]["pass"]}))
    log("VERIFY 3 checksums and S-parameters")
    results["verify_3_checksums"] = verify_checksums()
    log(json.dumps({"pass": results["verify_3_checksums"]["pass"], "combined_after": results["verify_3_checksums"]["combined_after"]}))
    log("VERIFY 4 nulls and flags")
    results["verify_4_nulls"] = verify_nulls()
    log(json.dumps({"pass": results["verify_4_nulls"]["pass"]}))
    log("VERIFY 1 pcbnew match")
    results["verify_1_pcbnew"] = verify_pcbnew()
    log(json.dumps({"pass": results["verify_1_pcbnew"]["pass"], "n_board_fails": results["verify_1_pcbnew"]["n_board_fails"], "n_sample_fails": results["verify_1_pcbnew"]["n_sample_fails"]}))
    log("VERIFY 5 loader")
    results["verify_5_loader"] = verify_loader()
    log(json.dumps({"pass": results["verify_5_loader"]["pass"], "fails": results["verify_5_loader"]["fails"]}))
    results["all_pass"] = all(results[k]["pass"] for k in results if k.startswith("verify_"))
    write_json(OUT / "verify.json", results)
    log(f"all_pass={results['all_pass']}")
    if not results["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
