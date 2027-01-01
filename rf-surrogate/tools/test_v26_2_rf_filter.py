#!/usr/bin/env python3
"""Self-tests for v26_2 RF starts and the half-bridge filter."""

from v26_2_rf_nets import (
    classify_graph_nets,
    is_coax_or_antenna_connector,
    label_rf_nets,
    synthetic_half_bridge,
    synthetic_unnamed_radio,
)


def test_half_bridge_has_no_rf_nets() -> None:
    graph = synthetic_half_bridge()
    label_rf_nets(graph, board=None)
    assert graph["placement_kind"] == "general_placement", graph.get("placement_kind")
    assert not graph.get("rf_nets"), graph.get("rf_nets")
    for name in ("LO_A", "HO_A", "GH_A", "SW_A"):
        rec = (graph.get("net_rf_class") or {}).get(name) or {}
        assert not rec.get("is_rf"), (name, rec)


def test_unnamed_radio_chain() -> None:
    graph = synthetic_unnamed_radio()
    label_rf_nets(graph, board=None)
    assert graph["placement_kind"] == "rf_placement", graph.get("rf")
    assert graph.get("rf_start_part") in {"J1", "U1"}
    rf_nets = set((graph.get("rf_nets") or {}).keys())
    assert "Net-(C1-Pad1)" in rf_nets or "Net-(U1-Pad21)" in rf_nets, rf_nets
    assert "MOSI" not in rf_nets
    assert "+3V3" not in rf_nets


def test_mcx_is_coax() -> None:
    part = {
        "reference": "J12",
        "value": "MCX",
        "footprint": "Mlab_CON:MCX",
        "kind": "connector",
        "n_pads": 5,
        "pads": [{"number": "1", "net_name": "Net-(C22-Pad2)"}, {"number": "2", "net_name": "GND"}],
    }
    assert is_coax_or_antenna_connector(part)


def test_pigtail_footprint_is_coax() -> None:
    part = {
        "reference": "J1",
        "value": "~",
        "footprint": "70cm_pa:Pigtail2",
        "kind": "connector",
        "n_pads": 4,
        "pads": [{"number": "1", "net_name": "/RF_in"}, {"number": "2", "net_name": "GND"}],
    }
    assert is_coax_or_antenna_connector(part)


def test_bias_inductor_is_not_an_antenna() -> None:
    from v26_2_rf_nets import is_antenna_footprint

    part = {
        "reference": "L3",
        "value": "27nH 0402 (antenna bias tee)",
        "footprint": "L_0402_1005Metric",
        "kind": "inductor",
        "n_pads": 2,
        "pads": [{"number": "1", "net_name": "/GNSS_ANT"}, {"number": "2", "net_name": "+3V3"}],
    }
    assert not is_antenna_footprint(part)
    assert not is_coax_or_antenna_connector(part)


def test_tmp_jack_is_coax() -> None:
    part = {
        "reference": "J1",
        "value": "to CN27 / TP4",
        "footprint": "tp4_buffer:TMP-J01X-V6",
        "kind": "connector",
        "n_pads": 3,
        "pads": [{"number": "1", "net_name": "/IN"}, {"number": "2", "net_name": "GND"}],
    }
    assert is_coax_or_antenna_connector(part)


def test_wifi_kit_module_is_uncertain() -> None:
    from v26_2_rf_nets import is_known_rf_chip

    part = {
        "reference": "U1",
        "value": "WIFI_KIT_32__V3_",
        "footprint": "WIFI_KIT_32__V3_:MODULE_WIFI_KIT_32__V3_",
        "kind": "ic",
        "n_pads": 2,
        "pads": [{"number": "1", "net_name": "/GND"}, {"number": "2", "net_name": "/VCC"}],
    }
    assert is_known_rf_chip(part)
    graph = {
        "pcb": "synthetic/wifi_kit.kicad_pcb",
        "parts": [part],
        "nets": {"/GND": {}, "/VCC": {}},
    }
    label_rf_nets(graph, board=None)
    assert graph.get("rf_uncertain")
    assert graph["placement_kind"] == "general_placement"
    assert not graph.get("rf_nets")


def test_pga_package_is_not_an_rf_chip() -> None:
    from v26_2_rf_nets import is_known_rf_chip

    package = {
        "reference": "U9",
        "value": "4003APG120",
        "footprint": "interf_u:PGA120",
        "kind": "ic",
        "n_pads": 2,
        "pads": [{"number": "A1", "net_name": "NC"}, {"number": "A2", "net_name": "NC"}],
    }
    chip = {
        "reference": "U1",
        "value": "PGA-103+",
        "footprint": "Package_TO_SOT_SMD:SOT-89-3",
        "kind": "ic",
        "n_pads": 3,
        "pads": [],
    }
    assert not is_known_rf_chip(package)
    assert is_known_rf_chip(chip)


def test_dcf77_header_is_not_rf_evidence() -> None:
    from v26_2_rf_nets import is_known_rf_chip

    header = {
        "reference": "J_DCF77",
        "value": "DCF77 remote (XH2.5): 3V3 GND T P1",
        "footprint": "JST_XH_B4B-XH-A_1x04_P2.50mm_Vertical",
        "kind": "other",
        "n_pads": 4,
        "pads": [
            {"number": "1", "net_name": "+3V3"},
            {"number": "2", "net_name": "GND"},
            {"number": "3", "net_name": "/DCF_T"},
            {"number": "4", "net_name": "/DCF_PON"},
        ],
    }
    module = {
        "reference": "U23",
        "value": "DCF77",
        "footprint": "local_footprints:DCF77 receiver module",
        "kind": "ic",
        "n_pads": 3,
        "pads": [],
    }
    assert not is_known_rf_chip(header)
    assert is_known_rf_chip(module)


def test_name_only_lo_does_not_start() -> None:
    graph = {
        "pcb": "synthetic/lo_only.kicad_pcb",
        "parts": [
            {
                "reference": "U1",
                "kind": "ic",
                "value": "MCU",
                "footprint": "QFP",
                "n_pads": 2,
                "pads": [{"number": "1", "net_name": "LO"}, {"number": "2", "net_name": "GND"}],
            }
        ],
        "nets": {"LO": {}, "GND": {}},
    }
    classify_graph_nets(graph)
    assert graph["placement_kind"] == "general_placement"
    assert not (graph.get("rf") or {}).get("starts")


if __name__ == "__main__":
    test_half_bridge_has_no_rf_nets()
    test_unnamed_radio_chain()
    test_mcx_is_coax()
    test_name_only_lo_does_not_start()
    test_pigtail_footprint_is_coax()
    test_bias_inductor_is_not_an_antenna()
    test_tmp_jack_is_coax()
    test_wifi_kit_module_is_uncertain()
    test_pga_package_is_not_an_rf_chip()
    test_dcf77_header_is_not_rf_evidence()
    print("v26_2_rf_filter_pass")
