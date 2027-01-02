"""The mm tiles of gemm_tiles.py for the dots of Qwen2.5-VL's prefill of 1024 tokens, 30B's o and q of 2048, Next's q
of 256, batches of dots of Llama 4 Maverick's experts and DeepSeek-R1's o of 4096: the windows of matmul_window.py
against the ones XLA gives the v6e. Breaks if a term of the window's cycles or of the bytes it holds changes."""

from pytorchsim.frontend.inductor.gemm_tiles import gemm_tiles  # noqa: E402
from pytorchsim.frontend.inductor.matmul_window import Load, Matmul, Side

SPAD, DRAM = Load(2, True), Load(2, False)
NORM = Side((SPAD, Load(1, True, False, False), Load(2, True, False, True)), 2)
GATE = Matmul(1024, 18944, 3584, "kkn", NORM, Side((DRAM,)), Side(()), ((2, True),))
def test_a_tile_is_the_powers_of_two_over_the_window():
    tile = gemm_tiles(1024, 18944, 3584, 2, matmul=GATE)[0]
    assert (tile.block_m, tile.block_n, tile.block_k) == (1024, 512, 4096), tile
