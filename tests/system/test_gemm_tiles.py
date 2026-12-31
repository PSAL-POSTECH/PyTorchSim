"""The mm tiles of gemm_tiles.py for the dots of Qwen2.5-VL's prefill of 1024 tokens: the windows of matmul_window.py
against the ones XLA gives the v6e. Breaks if a term of the window's cycles or of the bytes it holds changes."""
import os
import sys

sys.path.insert(0, os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"))

from pytorchsim.frontend.inductor.gemm_tiles import gemm_tiles  # noqa: E402
from pytorchsim.frontend.inductor.matmul_window import Load, Matmul, Side, window_bytes  # noqa: E402

SPAD, DRAM = Load(2, True), Load(2, False)
NORM = Side((SPAD, Load(1, True, False, False), Load(2, True, False, True)), 2)
GATE = Matmul(1024, 18944, 3584, "kkn", NORM, Side((DRAM,)), Side(()), ((2, True),))
UP = GATE._replace(outputs=((2, False),))
DOWN = Matmul(1024, 3584, 18944, "knn", Side((SPAD, DRAM), 2), Side((DRAM,)), Side((SPAD,), 1), ((2, False),))
Q = Matmul(1024, 3584, 3584, "kkn", NORM, Side((SPAD,)), Side((Load(1, True, False, True),), 1), ((2, True),))


def test_windows_are_xlas():
    for matmul, window, cycles in ((GATE, (1024, 512, 3584), 335308), (UP, (1024, 1024, 1792), 435655),
                                   (DOWN, (1024, 1792, 768), 357460), (Q, (256, 1792, 3584), 58368)):
        found = matmul.window(window_bytes())
        assert (found, matmul.cycles(found)[0]) == (window, cycles), (matmul, found)


def test_a_tile_is_the_powers_of_two_over_the_window():
    tile = gemm_tiles(1024, 18944, 3584, 2, matmul=GATE)[0]
    assert (tile.block_m, tile.block_n, tile.block_k) == (1024, 512, 4096), tile


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
