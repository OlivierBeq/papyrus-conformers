# -*- coding: utf-8 -*-

"""Vectors of numbers for compiled code, processed at once by the processor."""

import operator

from llvmlite import ir
from numba import types
from numba.extending import intrinsic, models, overload, register_model

INDEX = ir.IntType(32)


class Vector(types.Type):
    """Numba type of vectors, made of 4 numbers in double precision or 8 in single precision."""

    def __init__(self, scalar: types.Float, width: int) -> None:
        """Name the type."""
        super().__init__(name=f"Vector({scalar}, {width})")
        self.scalar, self.width = scalar, width
        self.number = ir.DoubleType() if scalar == types.float64 else ir.FloatType()
        self.value = ir.VectorType(self.number, width)


vector = Vector(types.float64, 4)
wide = Vector(types.float32, 8)
VECTORS = {vector.scalar: vector, wide.scalar: wide}


@register_model(Vector)
class VectorModel(models.PrimitiveModel):
    """Representation of vectors in LLVM."""

    def __init__(self, dmm, fe_type) -> None:
        """Set the type in LLVM."""
        super().__init__(dmm, fe_type, fe_type.value)


def _register(function, instruction: str) -> None:
    """Add an arithmetic operator to vectors."""

    @intrinsic
    def apply(typingctx, a, b):
        def codegen(context, builder, sig, args):
            return getattr(builder, instruction)(*args)

        return a(a, a), codegen

    @overload(function, inline="always")
    def operate(a, b):
        if isinstance(a, Vector) and a == b:
            return lambda a, b: apply(a, b)
        return None


for _function, _instruction in (
    (operator.add, "fadd"), (operator.sub, "fsub"), (operator.mul, "fmul"), (operator.truediv, "fdiv"),
):
    _register(_function, _instruction)


def _pointer(context, builder, array_type, array, index, value=None):
    data = context.make_array(array_type)(context, builder, array).data
    return builder.bitcast(builder.gep(data, [index]), (value or VECTORS[array_type.dtype].value).as_pointer())


def _shuffle(builder, a, b, order):
    return builder.shuffle_vector(a, b, ir.Constant(ir.VectorType(INDEX, len(order)), order))


@intrinsic
def load(typingctx, array, index):
    """Read consecutive numbers of an array."""

    def codegen(context, builder, sig, args):
        return builder.load(_pointer(context, builder, array, *args), align=array.dtype.bitwidth // 8)

    return VECTORS[array.dtype](array, types.intp), codegen


@intrinsic
def store(typingctx, array, index, value):
    """Write consecutive numbers of an array."""

    def codegen(context, builder, sig, args):
        builder.store(args[2], _pointer(context, builder, array, *args[:2]), align=array.dtype.bitwidth // 8)
        return context.get_dummy_value()

    return types.void(array, types.intp, VECTORS[array.dtype]), codegen


@intrinsic
def pack(typingctx, a, b, c, d):
    """Make a vector of 4 numbers."""

    def codegen(context, builder, sig, args):
        value = ir.Constant(vector.value, ir.Undefined)
        for i, x in enumerate(args):
            value = builder.insert_element(value, x, ir.Constant(INDEX, i))
        return value

    return vector(*[types.float64] * 4), codegen


@intrinsic
def pack_wide(typingctx, a, b, c, d, e, f, g, h):
    """Make a vector of 8 numbers, rounded to single precision."""

    def codegen(context, builder, sig, args):
        value = ir.Constant(wide.value, ir.Undefined)
        for i, x in enumerate(args):
            value = builder.insert_element(value, builder.fptrunc(x, ir.FloatType()), ir.Constant(INDEX, i))
        return value

    return wide(*[types.float64] * 8), codegen


def _repeat(kind: Vector):
    @intrinsic
    def repeat(typingctx, x):
        def codegen(context, builder, sig, args):
            value = builder.insert_element(ir.Constant(kind.value, ir.Undefined), args[0], ir.Constant(INDEX, 0))
            return _shuffle(builder, value, value, [0] * kind.width)

        return kind(kind.scalar), codegen

    return repeat


# Repeat a number, in double and single precision
fill, fill_wide = _repeat(vector), _repeat(wide)


@intrinsic
def unpack(typingctx, a):
    """Get the numbers of a vector."""

    def codegen(context, builder, sig, args):
        items = [builder.extract_element(args[0], ir.Constant(INDEX, i)) for i in range(a.width)]
        return context.make_tuple(builder, sig.return_type, items)

    return types.UniTuple(a.scalar, a.width)(a), codegen


@intrinsic
def square_root(typingctx, a):
    """Get square roots."""

    def codegen(context, builder, sig, args):
        name = f"llvm.sqrt.v{a.width}f{a.scalar.bitwidth}"
        function = builder.module.globals.get(name) or ir.Function(
            builder.module, ir.FunctionType(a.value, [a.value]), name=name,
        )
        return builder.call(function, args)

    return a(a), codegen


def _choose(comparison: str):
    @intrinsic
    def choose(typingctx, a, b):
        def codegen(context, builder, sig, args):
            return builder.select(builder.fcmp_ordered(comparison, *args), *args)

        return a(a, a), codegen

    return choose


largest, smallest = _choose(">"), _choose("<")


@intrinsic
def where_less(typingctx, a, b, x, y):
    """Take the first of two numbers where a is below b, else the second one."""

    def codegen(context, builder, sig, args):
        return builder.select(builder.fcmp_ordered("<", args[0], args[1]), args[2], args[3])

    return a(a, a, a, a), codegen


@intrinsic
def is_null(typingctx, a):
    """Tell if all numbers are null."""

    def codegen(context, builder, sig, args):
        bits, mask = builder.fcmp_unordered("!=", args[0], ir.Constant(a.value, [0.0] * a.width)), ir.IntType(a.width)
        return builder.icmp_unsigned("==", builder.bitcast(bits, mask), ir.Constant(mask, 0))

    return types.boolean(a), codegen


@intrinsic
def add_up(typingctx, a):
    """Get the sum of the numbers of a vector."""

    def codegen(context, builder, sig, args):
        value, width = args[0], a.width
        while width > 1:
            width //= 2
            low = _shuffle(builder, value, value, list(range(width)))
            value = builder.fadd(low, _shuffle(builder, value, value, list(range(width, 2 * width))))
        return builder.extract_element(value, ir.Constant(INDEX, 0))

    return a.scalar(a), codegen


@intrinsic
def transpose(typingctx, a, b, c, d):
    """Turn the rows of a 4x4 matrix into its columns."""

    def codegen(context, builder, sig, args):
        return context.make_tuple(builder, sig.return_type, _transpose(builder, *args))

    return types.UniTuple(vector, 4)(*[vector] * 4), codegen


def _transpose(builder, a, b, c, d):
    """Transpose 4x4 matrices, one for each half of vectors of 8 numbers."""
    halves = range(0, a.type.count, 4)

    def shuffle(x, y, order):
        size = a.type.count
        return _shuffle(builder, x, y, [half + i % 4 + size * (i > 3) for half in halves for i in order])

    low, high = [shuffle(x, y, [0, 4, 2, 6]) for x, y in ((a, b), (c, d))], [
        shuffle(x, y, [1, 5, 3, 7]) for x, y in ((a, b), (c, d))
    ]
    return [
        shuffle(*low, [0, 1, 4, 5]), shuffle(*high, [0, 1, 4, 5]), shuffle(*low, [2, 3, 6, 7]),
        shuffle(*high, [2, 3, 6, 7]),
    ]


ROW = ir.VectorType(ir.FloatType(), 4)


def _rows(context, builder, types_, array, index, at, step):
    """Get the pointers to 8 rows, given by every step-th number of an index."""
    numbers = context.make_array(types_[1])(context, builder, index).data
    for i in range(8):
        row = builder.load(builder.gep(numbers, [builder.add(at, builder.mul(step, ir.Constant(step.type, i)))]))
        yield _pointer(context, builder, types_[0], array, row, ROW)


@intrinsic
def gather(typingctx, array, index, at, step):
    """Read the first 3 numbers of 8 rows of 4, as 3 vectors."""

    def codegen(context, builder, sig, args):
        rows = [builder.load(row, align=4) for row in _rows(context, builder, sig.args, *args)]
        pairs = [_shuffle(builder, rows[i], rows[i + 4], list(range(8))) for i in range(4)]
        return context.make_tuple(builder, sig.return_type, _transpose(builder, *pairs)[:3])

    return types.UniTuple(wide, 3)(array, index, types.intp, types.intp), codegen


def _scatter(is_added: bool):
    @intrinsic
    def scatter(typingctx, array, index, at, step, x, y, z):
        def codegen(context, builder, sig, args):
            pairs = _transpose(builder, *args[4:], ir.Constant(wide.value, [0.0] * 8))
            for i, row in enumerate(_rows(context, builder, sig.args, *args[:4])):
                value = _shuffle(builder, pairs[i % 4], pairs[i % 4], [i // 4 * 4 + k for k in range(4)])
                if is_added:
                    value = builder.fadd(builder.load(row, align=4), value)
                builder.store(value, row, align=4)
            return context.get_dummy_value()

        return types.void(array, index, types.intp, types.intp, wide, wide, wide), codegen

    return scatter


# Write 3 vectors to 8 rows of 4 numbers, or add them
scatter, scatter_add = _scatter(False), _scatter(True)
