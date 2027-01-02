"""The mm tiles of gemm_tiles.py for the dots of Qwen2.5-VL's prefill of 1024 tokens, 30B's o and q of 2048, Next's q
of 256, batches of dots of Llama 4 Maverick's experts and DeepSeek-R1's o of 4096: the windows of matmul_window.py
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
DOWN = Matmul(1024, 3584, 18944, "kkn", Side((DRAM, SPAD), 7), Side((DRAM,)), Side((SPAD,), 1), ((2, False),))
Q = Matmul(1024, 3584, 3584, "kkn", NORM, Side((SPAD,)), Side((Load(1, True, False, True),), 1), ((2, True),))
EXPERTS = Matmul(512, 5120, 1024, "knn", Side((DRAM,)), Side((DRAM,)), Side(()), ((2, False),), batch=128)
SPREAD = Matmul(256, 2048, 5120, "knn", Side((SPAD._replace(each=False), Load(2, True, False, False)), 1), Side((DRAM,)),
                Side(()), ((2, False),), batch=128)
SUMMED = EXPERTS._replace(m=2048, a=Side((DRAM, DRAM), 11), c=Side((), 2), outputs=(), reduced=(("mn", True),))
OUT = Matmul(2048, 2048, 4096, "mkm", Side((SPAD,)), Side((SPAD,)), Side((SPAD,), 4), ((2, True),), (("m", True),))
HEADS = Side((SPAD, Load(1, True, False, False), Load(1, True, False, True)), 3)
NORMED = Matmul(2048, 128, 2048, "kkn", NORM, Side((SPAD,)), Side((), 3), ((2, True),), (("m", True),), 32, "a")
PARTED = Matmul(256, 512, 2048, "kkn", HEADS, Side((SPAD,)), Side(()), ((2, True),), (), 16, "a")


def test_windows_are_xlas():
    for matmul, window, cycles in (
            (GATE, (1024, 512, 3584, 1), 335308), (UP, (1024, 1024, 1792, 1), 435655),
            (DOWN, (1024, 1792, 768, 1), 357460), (Q, (256, 1792, 3584, 1), 58368),
            (OUT, (1024, 1024, 4096, 1), 69632), (NORMED, (1024, 128, 2048, 8), 139264),
            (PARTED, (256, 256, 2048, 8), 20480), (EXPERTS, (512, 1280, 1024, 2), 4655872),
            (SPREAD, (256, 1024, 1280, 3), 3923854), (SUMMED, (344, 640, 128, 16), 36890258)):
        found = matmul.window(window_bytes())
        assert (found, matmul.cycles(found)[0]) == (window, cycles), (matmul, found)


def test_windows_of_a_sum_of_matrices_are_xlas():
    """XLA's windows for a batched matmul summed over its batch, compiled for the v6e: the third is Llama 4 Maverick's
    experts. The f32 sum takes the room of 1024 x 5120 elements beside each."""
    summed = EXPERTS._replace(m=1024, c=Side((), 2), outputs=(), reduced=(("mn", False),))
    silu = summed._replace(a=Side((DRAM, DRAM), 12), reduced=(("mn", True),))
    for matmul, window, cycles in ((summed, (1024, 384, 1024), 10872832),
                                   (summed._replace(n=1280), (1024, 1280, 1024), 1944192),
                                   (silu, (512, 640, 1024), 13739198),
                                   (silu._replace(m=512), (512, 1280, 1024), 3200860),
                                   (silu._replace(k=2048), (512, 1280, 512), 25168284)):
        found = matmul.window(window_bytes())
        assert found[:3] == window and abs(matmul.cycles(found)[0] / cycles - 1) < 0.02, (matmul, found)


def test_windows_of_a_batch_are_xlas():
    """XLA's windows for a batched matmul, compiled for the v6e: of one matrix, of one in part, and of two."""
    batch = EXPERTS._replace(m=1024)
    for matmul, window, cycles in ((batch, (1024, 1792, 1024, 1), 7737600),
                                   (batch._replace(k=4096), (1024, 2560, 512, 1), 17792768),
                                   (batch._replace(m=512), (512, 1280, 1024, 2), 4655872),
                                   (batch._replace(n=640), (1024, 640, 1024, 2), 1298880)):
        found = matmul.window(window_bytes())
        assert (found, matmul.cycles(found)[0]) == (window, cycles), (matmul, found)


def test_a_window_of_several_heads_counts_a_head_s_own_columns():
    """SDXL's to_v, 20 heads of 64 columns, half the lanes: a window of 10 heads is 640 columns, not 10 chunks of them."""
    to_v = Matmul(1024, 64, 1280, batch=20, shared="a")
    assert to_v.flat_window((1024, 128, 1280, 10)) == (1024, 640, 1280, 1)
    parts = Matmul(6, 1024, 1280, batch=4, shared="b")
    assert parts.flat_window((8, 1024, 1280, 2)) == (12, 1024, 1280, 1)


def test_a_window_whose_spills_do_not_fit_is_searched_again():
    o_proj = Matmul(4096, 7168, 16384, "mkn", Side((DRAM,)), Side((DRAM,)), Side((SPAD,), 4), ((2, False),), (("m", True),))
    found = o_proj.window(window_bytes())
    assert found == (1408, 1024, 768, 1), found


def test_a_tile_is_the_powers_of_two_over_the_window():
    tile = gemm_tiles(1024, 18944, 3584, 2, matmul=GATE)[0]
    assert (tile.block_m, tile.block_n, tile.block_k) == (1024, 512, 4096), tile


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
