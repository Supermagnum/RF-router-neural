#!/usr/bin/env python3
"""Masked parts give no training loss and no score."""

from v26_2_masks import placement_loss_refs, target_parts


def test_masked_parts_give_no_loss_or_score() -> None:
    graph = {
        "parts": [
            {
                "reference": "R1",
                "placement_target": True,
                "masked": False,
                "ignored": False,
                "x_mm": 1.0,
                "y_mm": 1.0,
            },
            {
                "reference": "R2",
                "placement_target": False,
                "masked": True,
                "ignored": False,
                "x_mm": 50.0,
                "y_mm": 50.0,
            },
            {
                "reference": "LOGO",
                "placement_target": False,
                "masked": False,
                "ignored": True,
                "x_mm": 0.0,
                "y_mm": 0.0,
            },
        ]
    }
    refs = [p["reference"] for p in target_parts(graph)]
    assert refs == ["R1"], refs
    truth = {
        "R1": {"x_mm": 1.0, "y_mm": 1.0},
        "R2": {"x_mm": 50.0, "y_mm": 50.0},
        "LOGO": {"x_mm": 0.0, "y_mm": 0.0},
    }
    pred_good = {
        "R1": {"x_mm": 1.0, "y_mm": 1.0},
        "R2": {"x_mm": 0.0, "y_mm": 0.0},
        "LOGO": {"x_mm": 99.0, "y_mm": 99.0},
    }
    loss, n = placement_loss_refs(graph, pred_good, truth)
    assert n == 1, n
    assert loss == 0.0, loss
    pred_bad_masked_only = {
        "R1": {"x_mm": 1.0, "y_mm": 1.0},
        "R2": {"x_mm": 500.0, "y_mm": 500.0},
        "LOGO": {"x_mm": -20.0, "y_mm": -20.0},
    }
    loss2, n2 = placement_loss_refs(graph, pred_bad_masked_only, truth)
    assert n2 == 1
    assert loss2 == 0.0, loss2
    pred_bad_target = {
        "R1": {"x_mm": 4.0, "y_mm": 5.0},
        "R2": {"x_mm": 50.0, "y_mm": 50.0},
    }
    loss3, n3 = placement_loss_refs(graph, pred_bad_target, truth)
    assert n3 == 1
    assert abs(loss3 - 5.0) < 1e-9, loss3


if __name__ == "__main__":
    test_masked_parts_give_no_loss_or_score()
    print("v26_2_mask_score_pass")
