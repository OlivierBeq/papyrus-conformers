# -*- coding: utf-8 -*-

"""Vectors of 4 numbers for compiled code, processed at once by the processor."""

import operator

from llvmlite import ir
from numba import types
from numba.extending import intrinsic, models, overload, register_model

VECTOR = ir.VectorType(ir.DoubleType(), 4)


class Vector(types.Type):
    """Numba type of vectors."""

    def __init__(self) -> None:
        """Name the type."""
        super().__init__(name="Vector")


vector = Vector()


@register_model(Vector)
class VectorModel(models.PrimitiveModel):
    """Representation of vectors in LLVM."""

    def __init__(self, dmm, fe_type) -> None:
        """Set the type in LLVM."""
        super().__init__(dmm, fe_type, VECTOR)


def _register(function, instruction: str) -> None:
    """Add an arithmetic operator to vectors."""

    @intrinsic
    def apply(typingctx, a, b):
        def codegen(context, builder, sig, args):
            return getattr(builder, instruction)(*args)

        return vector(vector, vector), codegen

    @overload(function, inline="always")
    def operate(a, b):
        if isinstance(a, Vector) and isinstance(b, Vector):
            return lambda a, b: apply(a, b)
        return None


for _function, _instruction in (
    (operator.add, "fadd"), (operator.sub, "fsub"), (operator.mul, "fmul"), (operator.truediv, "fdiv"),
):
    _register(_function, _instruction)


def _pointer(context, builder, array_type, array, index):
    data = context.make_array(array_type)(context, builder, array).data
    return builder.bitcast(builder.gep(data, [index]), VECTOR.as_pointer())


@intrinsic
def load(typingctx, array, index):
    """Read 4 consecutive numbers of an array."""

    def codegen(context, builder, sig, args):
        return builder.load(_pointer(context, builder, sig.args[0], *args), align=8)

    return vector(array, types.intp), codegen


@intrinsic
def store(typingctx, array, index, value):
    """Write 4 consecutive numbers of an array."""

    def codegen(context, builder, sig, args):
        builder.store(args[2], _pointer(context, builder, sig.args[0], *args[:2]), align=8)
        return context.get_dummy_value()

    return types.void(array, types.intp, vector), codegen


@intrinsic
def pack(typingctx, a, b, c, d):
    """Make a vector of 4 numbers."""

    def codegen(context, builder, sig, args):
        value = ir.Constant(VECTOR, ir.Undefined)
        for i, x in enumerate(args):
            value = builder.insert_element(value, x, ir.Constant(ir.IntType(32), i))
        return value

    return vector(*[types.float64] * 4), codegen


@intrinsic
def fill(typingctx, x):
    """Repeat a number 4 times."""

    def codegen(context, builder, sig, args):
        zero = ir.Constant(ir.IntType(32), 0)
        value = builder.insert_element(ir.Constant(VECTOR, ir.Undefined), args[0], zero)
        return builder.shuffle_vector(value, value, ir.Constant(ir.VectorType(ir.IntType(32), 4), [0] * 4))

    return vector(types.float64), codegen


@intrinsic
def unpack(typingctx, a):
    """Get the 4 numbers of a vector."""

    def codegen(context, builder, sig, args):
        items = [builder.extract_element(args[0], ir.Constant(ir.IntType(32), i)) for i in range(4)]
        return context.make_tuple(builder, sig.return_type, items)

    return types.UniTuple(types.float64, 4)(vector), codegen


@intrinsic
def square_root(typingctx, a):
    """Get square roots."""

    def codegen(context, builder, sig, args):
        name = "llvm.sqrt.v4f64"
        function = builder.module.globals.get(name) or ir.Function(
            builder.module, ir.FunctionType(VECTOR, [VECTOR]), name=name,
        )
        return builder.call(function, args)

    return vector(vector), codegen


def _choose(comparison: str):
    @intrinsic
    def choose(typingctx, a, b):
        def codegen(context, builder, sig, args):
            return builder.select(builder.fcmp_ordered(comparison, *args), *args)

        return vector(vector, vector), codegen

    return choose


largest, smallest = _choose(">"), _choose("<")


@intrinsic
def where_less(typingctx, a, b, x, y):
    """Take the first of two numbers where a is below b, else the second one."""

    def codegen(context, builder, sig, args):
        return builder.select(builder.fcmp_ordered("<", args[0], args[1]), args[2], args[3])

    return vector(*[vector] * 4), codegen


@intrinsic
def is_null(typingctx, a):
    """Tell if all numbers are null."""

    def codegen(context, builder, sig, args):
        bits = builder.fcmp_unordered("!=", args[0], ir.Constant(VECTOR, [0.0] * 4))
        bits = builder.bitcast(bits, ir.IntType(4))
        return builder.icmp_unsigned("==", bits, ir.Constant(ir.IntType(4), 0))

    return types.boolean(vector), codegen


@intrinsic
def transpose(typingctx, a, b, c, d):
    """Turn the rows of a 4x4 matrix into its columns."""

    def codegen(context, builder, sig, args):
        def shuffle(x, y, order):
            return builder.shuffle_vector(x, y, ir.Constant(ir.VectorType(ir.IntType(32), 4), order))

        a, b, c, d = args
        low, high = [shuffle(x, y, [0, 4, 2, 6]) for x, y in ((a, b), (c, d))], [
            shuffle(x, y, [1, 5, 3, 7]) for x, y in ((a, b), (c, d))
        ]
        rows = [shuffle(*low, [0, 1, 4, 5]), shuffle(*high, [0, 1, 4, 5]),
                shuffle(*low, [2, 3, 6, 7]), shuffle(*high, [2, 3, 6, 7])]
        return context.make_tuple(builder, sig.return_type, rows)

    return types.UniTuple(vector, 4)(*[vector] * 4), codegen
