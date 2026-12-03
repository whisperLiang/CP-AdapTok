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


def test_paired_runtime_uses_median_ratios_and_preserves_wire_sizes():
    import pytest

    from experiments.pht_tok.runtime_pair import summarize_pairs

    def measure(fps):
        return {"encode_fps": fps, "decode_fps": fps, "serial_fps": fps, "peak_gpu_bytes": 20,
                "wire_bytes": [10, 12]}

    pairs = [{"archive": {"ld": measure(100)}, "current": {"ld": measure(fps)}} for fps in (98, 100, 50)]
    report = summarize_pairs(pairs)
    assert report["ld"]["serial_fps"]["median_ratio"] == 0.98
    assert report["ld"]["peak_gpu_bytes"]["pass"]
    pairs[0]["current"]["ld"]["wire_bytes"][1] = 13
    with pytest.raises(ValueError, match="wire sizes"):
        summarize_pairs(pairs)
