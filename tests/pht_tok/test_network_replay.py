from experiments.pht_tok.network import oracle_prefix
from pht_tok.native.units import Unit
from pht_tok.streaming import RateTrace


def test_oracle_selects_the_independent_refresh_without_speculative_decode():
    refresh = Unit(0, 1, 1, True, False)
    assert oracle_prefix(None, None, None, refresh, RateTrace(((0, 1),)), 0, 0, 0, None, 5) == 1


def test_full_only_sends_the_whole_unit_and_keeps_the_same_reference():
    from types import SimpleNamespace

    from experiments.pht_tok.network import packet_for_delivery
    from experiments.pht_tok.replay import Case
    from pht_tok import Chunk
    from pht_tok.bitstream import ChunkHeader

    unit = Unit(1, 1, 1, False, False)
    progressive = Case.progressive("ld")
    mode = progressive.mode
    assert mode is not None
    header = ChunkHeader(b"replay08", 1, 0, 0, 64, 80, 32, 1, mode, progressive.reference, False)
    packet = Chunk.pack(header, tuple(b"entropy" for _ in range(9)))

    def endpoint(case):
        return SimpleNamespace(case=case, encode_progressive=lambda *_: packet)

    partial = packet_for_delivery(endpoint(progressive), None, unit, 32, lambda _, minimum: minimum)
    full = Case.progressive("ld", method="pht_tok_full")
    whole = packet_for_delivery(endpoint(full), None, unit, 32, lambda _, minimum: minimum)
    assert partial[0] == packet.data[:packet.prefix_boundaries[4]]
    assert whole[0] == packet.data
    assert len(partial[1]) == partial[2] == 5
    assert len(whole[1]) == whole[2] == 8
    assert partial[3] == whole[3] == packet.prefix_boundaries[4]


def test_online_lpips_counts_only_frames_presented_before_the_deadline():
    from types import SimpleNamespace

    from experiments.pht_tok.network import display_score

    unit = Unit(1, 2, 2, False, False)
    video = SimpleNamespace(fps=10.0)
    frames = [{"psnr": 31.0, "lpips": 0.1}, {"psnr": 33.0, "lpips": 0.2}]
    assert display_score(frames, 0.65, video, unit) == (1, 13.0, 0.2)
