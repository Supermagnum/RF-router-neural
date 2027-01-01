#!/usr/bin/env python3
"""Self-test for the v26_1 RF name filter. Does not train or route."""

from board_graph_v24 import is_rf_connector
from v26_1_rf_nets import excluded_net, possible_rf_name, rf_filter_self_test


def test_rf_filter_words() -> None:
    result = rf_filter_self_test()
    assert result["pass"], result
    assert possible_rf_name("RF_IN")
    assert possible_rf_name("ANT")
    assert possible_rf_name("PA_VHF_OUT")
    assert possible_rf_name("RF1")
    assert possible_rf_name("AD_TX2A_P")
    assert not possible_rf_name("nRF52")
    assert excluded_net("AD_RX_D0_P")
    assert excluded_net("AD_1V3")
    assert excluded_net("Net-(IC1-VR_PA)")
    assert excluded_net("/UART1_RX")
    assert excluded_net("DDR_A0")
    assert not excluded_net("/GNSS_ANT")
    assert not excluded_net("/LORA_ANT")
    assert not possible_rf_name("INTERFACE")
    assert not possible_rf_name("BATTERY")
    assert not possible_rf_name("QUANTITY")
    assert not possible_rf_name("+BATT")
    assert not possible_rf_name("/User_Interface/STATUS_LED")
    assert excluded_net("GND")
    assert excluded_net("+3V3")
    assert excluded_net("+BATT")
    assert excluded_net("/Debugger/nRF52_VDD")
    assert excluded_net("Board_0-GND")
    assert excluded_net("/PRI_GND")
    assert excluded_net("GNDA")
    assert excluded_net("PA_VCC1")
    assert excluded_net("/VLOGIC")
    assert excluded_net("TXENABLE")
    assert excluded_net("!TX_AMP_PWR")
    assert excluded_net("/Radio ~{Power Down}")
    assert not excluded_net("RF_IN")
    assert not excluded_net("ANT")
    assert not excluded_net("PA_VHF_OUT")


def test_rf_connector_rejects_diode_sma() -> None:
    diode = {
        "reference": "D_PWR_TVS",
        "value": "SMAJ5.0A",
        "footprint": "D_SMA",
        "kind": "connector",
        "n_pads": 2,
        "pads": [{"number": "1", "net_name": "5V_IN"}, {"number": "2", "net_name": "GND"}],
    }
    sma = {
        "reference": "J1",
        "value": "SMA",
        "footprint": "Connector_Coaxial:SMA_Amphenol_132134_Vertical",
        "kind": "connector",
        "n_pads": 2,
        "pads": [{"number": "1", "net_name": "RF_IN"}, {"number": "2", "net_name": "GND"}],
    }
    artwork = {
        "reference": "G2",
        "value": "Board_Artwork",
        "footprint": "Libraries:Conn_SMA_Panel_ThroughHole",
        "kind": "connector",
        "n_pads": 0,
        "pads": [],
    }
    assert not is_rf_connector(diode)
    assert is_rf_connector(sma)
    assert not is_rf_connector(artwork)


if __name__ == "__main__":
    test_rf_filter_words()
    test_rf_connector_rejects_diode_sma()
    print("rf_filter_self_test_pass")
