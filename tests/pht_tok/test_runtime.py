from experiments.pht_tok.profile import h100_comparison


def test_h100_gate_requires_all_three_rates_and_peak_memory():
    rows = [
        {"method": "pht_tok_ld_L8", "encode_fps": 241, "decode_fps": 129, "serial_fps": 82, "peak_gpu_bytes": 6e9},
        {"method": "pht_tok_hts_L8", "encode_fps": 570, "decode_fps": 301, "serial_fps": 189, "peak_gpu_bytes": 11e9},
    ]
    report = h100_comparison(rows)
    assert report["backends"]["ld"]["pass"]
    checks = report["backends"]["hts"]["metrics"]
    assert checks["encode_fps"]["pass"] and checks["decode_fps"]["pass"]
    assert not checks["serial_fps"]["pass"]
    assert not checks["peak_gpu_bytes"]["pass"]
    assert not report["pass"]
