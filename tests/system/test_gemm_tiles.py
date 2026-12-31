"""The tile rule of mm templates (pytorchsim/frontend/inductor/gemm_tiles.py): window_cost gives a v6e window the
cycles its HLO states. Breaks when a term of XLA's estimate, or what is counted as fused, drifts."""
import os
import sys
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"))

from pytorchsim.frontend.inductor import gemm_tiles  # noqa: E402
from pytorchsim.frontend.inductor.memory_space_assignment import Side  # noqa: E402

V6E = SimpleNamespace(CONFIG_MACHINE=SimpleNamespace(
    vector_lanes=128, core_freq_mhz=1750, spad_scoped=256 << 10, spad_budget=128 << 10))


def test_a_window_costs_what_the_v6e_s_hlo_states():
    """Qwen2.5-VL 7B at 1024: up_proj, 37 windows of 1024x512, and down_proj, 2x25 of 1024x1792x768."""
    with mock.patch.object(gemm_tiles, "config", V6E):
        up = gemm_tiles.window_cost(1024, 18944, 3584, 2, Side(
            {"mul": 2}, [(2, False, False, True), (2, False, True, True), (4, False, True, False)], []),
            Side({}, [(2, True, True, True)], [], True), Side({}, [], [(2, False, True, True)]))
        down = gemm_tiles.window_cost(1024, 3584, 18944, 2, Side(
            {"exp": 1, "add": 1, "truediv": 1, "mul": 1}, [(2, True, True, True), (2, False, True, True)], []),
            Side({}, [(2, True, True, True)], [], True), Side({"add": 1}, [(2, False, True, True)], [(2, True, True, True)]))
        held, cycles, *_ = up((1024, 512, 3584))
        assert not held and abs(cycles - 335308) < 335, cycles
        held, cycles, *_ = down((1024, 1792, 768))
        assert not held and abs(cycles - 357460) < 357, cycles
        assert up((1024, 2048, 3584))[0], "more than the kernels' share of the scratchpad"


def test_a_window_with_its_rows_over_the_lanes_costs_what_the_v6e_s_hlo_states():
    """FLUX.1 at 1024x1024: the image's first feed-forward dot behind its norm, 6x4x4 windows of 1024x2048x768."""
    with mock.patch.object(gemm_tiles, "config", V6E):
        cost = gemm_tiles.window_cost(4096, 12288, 3072, 2, Side(
            {"sub": 1, "mul": 2, "add": 1}, [(2, False, True, True), *[(4, False, True, False)] * 2,
                                             *[(2, False, False, True)] * 2], [], True),
            Side({}, [(2, True, True, True)], [], True), Side({}, [], [(4, True, True, True)]))
        held, cycles, *_ = cost((1024, 2048, 768))
        assert not held and abs(cycles - 937690) < 938, cycles
        assert cost((2048, 1024, 1024))[0], "its blocks, two of each, are more than the kernels' share"


def test_a_window_is_held_in_blocks_of_the_next_power_of_two():
    """A window of 768 rows is computed in a block of 1024, whose sum of 4096 columns takes all of a lane's budget."""
    with mock.patch.object(gemm_tiles, "config", V6E):
        held = lambda rows: gemm_tiles._is_held(1, (rows, 4096, 128), (4608, 4096, 128), 4, 2, held=[])
        assert held(512) and not held(768) and not held(1024)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")


def test_a_block_is_as_large_as_triton_takes():
    """Qwen2.5-VL 7B's down_proj at 1024 takes a tile over all its columns, a block past Inductor's own limit."""
    tile = gemm_tiles.gemm_tiles(1024, 3584, 18944, 2)[0]
    assert (tile.block_m, tile.block_n) == (1024, 4096), tile
