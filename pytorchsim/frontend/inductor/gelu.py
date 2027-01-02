"""aten.gelu as TorchTPU and XLA expand it, computed in f32 whatever the input's dtype: the tanh form as x over one plus
an exponential, the exact one as x / 2 times erfc(-x / sqrt(2)) by XLA's polynomials, both ranges computed."""

import functools

import torch
from torch._inductor.virtualized import ops

ERF = (7.85386146e-05, -8.0101937e-04, 5.18832775e-03, -2.68538129e-02, 1.12835854e-01, -3.7612626e-01, 1.12837911)
ERFC_BELOW_2 = (2.326820e-02, -1.38703942e-01, 3.68742466e-01, -5.82473278e-01, 6.21000468e-01, -4.94451523e-01,
                3.404880e-01, -2.74112701e-01, 5.63825965e-01)
ERFC_ABOVE_2 = (-10.477664, 12.97720, -7.49551868, 2.92101908, -1.01526523, 4.2184633e-01, -2.82076746e-01,
                5.64189494e-01)
LOG_MAX = 88.7228394


def install():
    """Give Inductor a lowering of gelu, which it decomposes for every device but npu."""
    from torch._inductor.lowering import make_pointwise, register_lowering

    @register_lowering(torch.ops.aten.gelu.default)
    def gelu(x, approximate="none"):
        """The expansion as one elementwise loop."""
        expansion = _by_exp if approximate == "tanh" else _by_erfc
        return make_pointwise(functools.partial(_in_f32, expansion, x.get_dtype()))(x)


def _in_f32(expansion, dtype, x):
    return ops.to_dtype(expansion(ops.to_dtype(x, torch.float32)), dtype)


def _by_exp(x):
    """x / (1 + exp(-2 y)), y = sqrt(2 / pi) (x + 0.044715 x^3), which is x / 2 (1 + tanh(y))."""
    y = ops.mul(ops.add(x, ops.mul(ops.mul(ops.mul(x, x), x), _f32(0.044715))), _f32(0.797884583))
    return ops.truediv(x, ops.add(ops.exp(ops.mul(y, _f32(-2.0))), _f32(1.0)))


def _by_erfc(x):
    """x / 2 erfc(z), z = -x / sqrt(2): 1 - erf(z) where |z| < 1, else exp(-z^2) / |z| times a polynomial of 1 / z^2,
    taken from 2 for a negative z."""
    zero, one, two = _f32(0.0), _f32(1.0), _f32(2.0)
    z = ops.mul(x, _f32(-0.707106769))
    size, square = ops.abs(z), ops.mul(z, z)
    exponent, inverse = ops.neg(square), ops.truediv(one, square)
    tail = ops.where(ops.lt(size, two), _polynomial(inverse, ERFC_BELOW_2), _polynomial(inverse, ERFC_ABOVE_2))
    tail = ops.mul(ops.mul(ops.exp(exponent), ops.truediv(one, size)), tail)
    tail = ops.where(ops.lt(exponent, _f32(-LOG_MAX)), zero, tail)
    tail = ops.where(ops.lt(z, zero), ops.sub(two, tail), tail)
    near = ops.sub(one, ops.mul(z, _polynomial(square, ERF)))
    return ops.mul(ops.mul(x, _f32(0.5)), ops.where(ops.lt(size, one), near, tail))


def _polynomial(x, coefficients):
    """Horner's rule, the highest power first."""
    return functools.reduce(lambda total, c: ops.add(ops.mul(total, x), c), map(_f32, coefficients))


def _f32(value):
    return ops.constant(value, torch.float32)
