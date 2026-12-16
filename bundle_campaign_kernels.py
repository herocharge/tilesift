"""Compiler-generated TensorCore seed programs for one TPU campaign.

Every case starts as ordinary JAX code. No serialized executable is edited.
The roster varies arithmetic, operands, memory access, control flow, and MXU
work so final assembly can show which bundle families the compiler used.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    case_id: str
    purpose: str
    expected_families: tuple[str, ...]


CASES = (
    Case("add1", "f32 add with built-in one; campaign canary", ("vector_alu", "vector_load", "vector_store", "dma")),
    Case("add2", "f32 add with a different constant source", ("vector_alu",)),
    Case("four_way_alu", "four independent vector outputs", ("vector_alu",)),
    Case("three_inputs", "three independent vector inputs", ("vector_load",)),
    Case("transcendentals", "exp, log, tanh, reciprocal square root", ("vector_alu", "vector_result")),
    Case("select_f32", "comparison and selection", ("vector_alu", "predicate")),
    Case("integer_vector", "integer arithmetic and bitwise operations", ("vector_alu",)),
    Case("bf16_conversion", "f32 to bf16 and back", ("vector_alu",)),
    Case("reduce_f32", "vector reductions", ("vector_alu", "vector_extended", "vector_result")),
    Case("gather_f32", "indexed vector read", ("vector_load",)),
    Case("scatter_f32", "indexed vector update", ("vector_store",)),
    Case("dynamic_slice", "runtime-indexed slice", ("vector_load", "scalar_alu")),
    Case("dynamic_update", "runtime-indexed update", ("vector_store", "scalar_alu")),
    Case("while_loop", "data-dependent control flow", ("sequencer", "scalar_alu")),
    Case("conditional", "predicate and branch", ("sequencer", "predicate")),
    Case("matmul_f32_128", "128x128 f32 matrix multiply", ("vector_extended", "vector_result")),
    Case("matmul_f32_256", "256x256 f32 matrix multiply", ("vector_extended", "vector_result")),
    Case("matmul_bf16", "128x128 bf16 matrix multiply", ("vector_extended", "vector_result")),
    Case("matmul_int8", "128x128 int8 dot with int32 accumulator", ("vector_extended", "vector_result")),
    Case("dual_matmul", "two independent 128x128 matrix multiplies", ("vector_extended", "vector_result")),
    Case("transpose_f32", "128x128 transpose", ("vector_extended", "vector_result", "vector_load", "vector_store")),
    Case("conv_bf16", "bf16 convolution", ("vector_extended", "vector_result")),
)


def case_by_id(case_id):
    return next((case for case in CASES if case.case_id == case_id), None)


def build_case(case_id, jax, jnp, np):
    """Return (function, numpy arguments, numpy reference or None, tolerance)."""
    lax = jax.lax
    x = np.arange(128, dtype=np.float32)
    a = (np.arange(128 * 128, dtype=np.float32).reshape(128, 128) % 13 - 6) / 4
    b = (np.arange(128 * 128, dtype=np.float32).reshape(128, 128) % 11 - 5) / 4
    if case_id == "add1":
        return lambda v: v + 1.0, (x,), x + 1, 0.0
    if case_id == "add2":
        return lambda v: v + 2.0, (x,), x + 2, 0.0
    if case_id == "four_way_alu":
        fn = lambda v: (v + 1, v * 2, v - 3, jnp.maximum(v, 4))
        ref = (x + 1, x * 2, x - 3, np.maximum(x, 4))
        return fn, (x,), ref, 0.0
    if case_id == "three_inputs":
        y, z = x * 2, x * 3
        return lambda v, w, q: v + w + q, (x, y, z), x + y + z, 0.0
    if case_id == "transcendentals":
        v = np.linspace(0.25, 4.0, 128, dtype=np.float32)
        fn = lambda q: (jnp.exp(q), jnp.log(q), jnp.tanh(q), lax.rsqrt(q))
        ref = (np.exp(v), np.log(v), np.tanh(v), 1 / np.sqrt(v))
        return fn, (v,), ref, 2e-4
    if case_id == "select_f32":
        return lambda v: jnp.where(v > 64, v, -v), (x,), np.where(x > 64, x, -x), 0.0
    if case_id == "integer_vector":
        v = np.arange(128, dtype=np.int32)
        fn = lambda q: (q * 3 + 7, q ^ np.int32(0x55), jnp.where((q & 1) != 0, q, -q))
        ref = (v * 3 + 7, v ^ np.int32(0x55), np.where((v & 1) != 0, v, -v))
        return fn, (v,), ref, 0.0
    if case_id == "bf16_conversion":
        v = np.linspace(-3, 3, 128, dtype=np.float32)
        return lambda q: q.astype(jnp.bfloat16).astype(jnp.float32), (v,), None, 0.0
    if case_id == "reduce_f32":
        fn = lambda q: (jnp.sum(q, axis=0), jnp.max(q, axis=1))
        return fn, (a,), (a.sum(axis=0), a.max(axis=1)), 1e-3
    if case_id == "gather_f32":
        indices = np.mod(np.arange(128, dtype=np.int32) * 37, 128)
        return lambda q, ids: jnp.take(q, ids, axis=0), (x, indices), x[indices], 0.0
    if case_id == "scatter_f32":
        indices = np.arange(0, 128, 4, dtype=np.int32)
        ref = x.copy(); ref[indices] += 2
        return lambda q, ids: q.at[ids].add(2.0), (x, indices), ref, 0.0
    if case_id == "dynamic_slice":
        idx = np.asarray(5, dtype=np.int32)
        return lambda q, i: lax.dynamic_slice(q, (i,), (64,)), (x, idx), x[5:69], 0.0
    if case_id == "dynamic_update":
        idx = np.asarray(32, dtype=np.int32)
        patch = np.full(16, 7, dtype=np.float32)
        ref = x.copy(); ref[32:48] = patch
        fn = lambda q, p, i: lax.dynamic_update_slice(q, p, (i,))
        return fn, (x, patch, idx), ref, 0.0
    if case_id == "while_loop":
        n = np.asarray(3, dtype=np.int32)
        fn = lambda q, count: lax.while_loop(
            lambda state: state[0] < count,
            lambda state: (state[0] + 1, state[1] + 1),
            (jnp.asarray(0, dtype=jnp.int32), q))[1]
        return fn, (x, n), x + 3, 0.0
    if case_id == "conditional":
        pred = np.asarray(True, dtype=np.bool_)
        fn = lambda q, p: lax.cond(p, lambda v: v * 2, lambda v: v - 2, q)
        return fn, (x, pred), x * 2, 0.0
    if case_id == "matmul_f32_128":
        return lambda q, w: jnp.matmul(q, w, precision=lax.Precision.HIGHEST), (a, b), a @ b, 2e-3
    if case_id == "matmul_f32_256":
        a256 = np.tile(a, (2, 2)); b256 = np.tile(b, (2, 2))
        return lambda q, w: jnp.matmul(q, w, precision=lax.Precision.HIGHEST), (a256, b256), a256 @ b256, 4e-3
    if case_id == "matmul_bf16":
        fn = lambda q, w: (q.astype(jnp.bfloat16) @ w.astype(jnp.bfloat16)).astype(jnp.float32)
        return fn, (a, b), None, 0.0
    if case_id == "matmul_int8":
        ai = (np.arange(128 * 128).reshape(128, 128) % 7 - 3).astype(np.int8)
        bi = (np.arange(128 * 128).reshape(128, 128) % 5 - 2).astype(np.int8)
        fn = lambda q, w: lax.dot_general(
            q, w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32)
        return fn, (ai, bi), ai.astype(np.int32) @ bi.astype(np.int32), 0.0
    if case_id == "dual_matmul":
        fn = lambda q, w: (jnp.matmul(q, w, precision=lax.Precision.HIGHEST),
                           jnp.matmul(w, q, precision=lax.Precision.HIGHEST))
        return fn, (a, b), (a @ b, b @ a), 2e-3
    if case_id == "transpose_f32":
        return lambda q: jnp.transpose(q), (a,), a.T, 0.0
    if case_id == "conv_bf16":
        image = (np.arange(1 * 16 * 16 * 8, dtype=np.float32).reshape(1, 16, 16, 8) % 11 - 5) / 4
        kernel = (np.arange(3 * 3 * 8 * 8, dtype=np.float32).reshape(3, 3, 8, 8) % 7 - 3) / 4
        fn = lambda q, w: lax.conv_general_dilated(
            q.astype(jnp.bfloat16), w.astype(jnp.bfloat16), (1, 1), "SAME",
            dimension_numbers=("NHWC", "HWIO", "NHWC")).astype(jnp.float32)
        return fn, (image, kernel), None, 0.0
    raise KeyError(case_id)
