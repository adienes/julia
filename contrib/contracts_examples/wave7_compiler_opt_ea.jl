# This file is a part of Julia. License is MIT: https://julialang.org/license
#
# Wave 7B — Compiler Optimization Passes, EscapeAnalysis, SROA, ADCE, Inlining,
#           irinterp, slot2ssa, DomTree & Codegen Verification Suite
#
# Combines:
# 1. Z3-verified `@contract` kernels exercising `Base.Experimental.Contracts.verify`
#    (backed by `Compiler.ContractsVerifier`) on compiler utility kernels:
#    SSA index / StmtRange arithmetic, DomTree DFS & level invariants,
#    BitSet word/bit decomposition, EscapeAnalysis iridx/irval bijection, and
#    framed multi-vector `@modifies` / `!==` / `@old` kernels + negative witnesses.
# 2. Differential & relational laws testing `Compiler` (`@activate Compiler`):
#    - `optimize=false` vs `optimize=true` return type & value equivalence
#      (`code_typed`, `irinterp` / semi-concrete eval, concrete eval, effects/exct)
#    - `EscapeAnalysis.analyze_escapes` runtime soundness across `Memory`/`MemoryRef`,
#      `OpaqueClosure`, `Task`, `Finalizer`, `try/catch/finally`, `ccall`/`GC.@preserve`,
#      `setfield!`, `Core.Box`, `Ref`, `Tuple`, `NamedTuple`, `MutableStruct`, `ScopedValues`
#    - `SROA`, `lift_comparison!`, `adce_pass!`, `cfg_simplify!`, `compact!`,
#      `inline_apply!`, `union_split` soundness and crash-freedom on `@opaque`, `Task`,
#      `Memory`, `Vararg`, `Core.TypeEgal`, `try/catch/finally`, `eval`/`invokelatest`,
#      `@inbounds`, and `atomic` fields/globals/memoryrefs.
# 3. Live-verified Wave 7B novel bug witnesses (reproduced via public Julia API).
#
# Run with:
#   JULIA_DEPOT_PATH=/tmp/julia_depot ./usr/bin/julia --startup-file=no --project=Compiler \
#       contrib/contracts_examples/wave7_compiler_opt_ea.jl

using Test
using InteractiveUtils: @activate
using Compiler

@activate Compiler

if !isdefined(Base.Experimental, :Contracts)
    Base.include(Base.Experimental, joinpath(@__DIR__, "..", "..", "base", "contracts.jl"))
end
using Base.Experimental.Contracts

const C = Compiler
const EA = Compiler.EscapeAnalysis

# ============================================================================
# Part 1: Z3-Verified `@contract` Kernels for Compiler Utilities
# ============================================================================

# --- 1.1 SSA `StmtRange` length & containment (Compiler/src/ssair/basicblock.jl) ---
function stmt_range_len(start::Int, stop::Int)
    return stop - start + 1
end
@contract stmt_range_len(start::Int, stop::Int) begin
    @requires 1 <= start <= stop <= 1_000_000
    @ensures r -> r >= 1
    @ensures r -> r == stop - start + 1
end

function stmt_range_contains(start::Int, stop::Int, pc::Int)
    return start <= pc && pc <= stop
end
@contract stmt_range_contains(start::Int, stop::Int, pc::Int) begin
    @requires 1 <= start <= stop <= 1_000_000
    @requires start <= pc <= stop
    @ensures r -> r == true
end

# --- 1.2 IncrementalCompact SSA index partitioning (Compiler/src/ssair/ir.jl) ---
# Maps an OldSSAValue id in 1:(nstmts + nnew) to its partition (1 = ir.stmts, 2 = ir.new_nodes)
# and local 1-based offset within that partition.
function compact_ssa_partition_offset(id::Int, nstmts::Int, nnew::Int)
    if id <= nstmts
        return id
    else
        return id - nstmts
    end
end
@contract compact_ssa_partition_offset(id::Int, nstmts::Int, nnew::Int) begin
    @requires 0 <= nstmts <= 1_000_000
    @requires 0 <= nnew <= 1_000_000
    @requires 1 <= id <= nstmts + nnew
    @ensures off -> off >= 1
    @ensures off -> (id <= nstmts ? off == id : off <= nnew)
end

# --- 1.3 Try-region / live-interval overlap & union bounds ---
function interval_disjoint(a1::Int, b1::Int, a2::Int, b2::Int)
    return b1 < a2 || b2 < a1
end
@contract interval_disjoint(a1::Int, b1::Int, a2::Int, b2::Int) begin
    @requires 1 <= a1 <= b1 <= 1_000_000
    @requires 1 <= a2 <= b2 <= 1_000_000
    @requires b1 < a2
    @ensures r -> r == true
end

function interval_span_len(a1::Int, b1::Int, a2::Int, b2::Int)
    lo = a1 < a2 ? a1 : a2
    hi = b1 > b2 ? b1 : b2
    return hi - lo + 1
end
@contract interval_span_len(a1::Int, b1::Int, a2::Int, b2::Int) begin
    @requires 1 <= a1 <= b1 <= 1_000_000
    @requires 1 <= a2 <= b2 <= 1_000_000
    @ensures r -> r >= b1 - a1 + 1
    @ensures r -> r >= b2 - a2 + 1
end

# --- 1.4 EscapeAnalysis `iridx` / `irval` bijection (Compiler/src/ssair/EscapeAnalysis.jl) ---
function ea_iridx_encode(is_arg::Bool, raw_id::Int, nargs::Int)
    return is_arg ? raw_id : raw_id + nargs
end
@contract ea_iridx_encode(is_arg::Bool, raw_id::Int, nargs::Int) begin
    @requires 1 <= nargs <= 10_000
    @requires 1 <= raw_id <= 100_000
    @requires !is_arg || raw_id <= nargs
    @ensures idx -> idx >= 1
    @ensures idx -> (is_arg ? idx <= nargs : idx > nargs)
    @ensures idx -> (is_arg ? idx == raw_id : idx == raw_id + nargs)
end

function ea_iridx_decode_id(xidx::Int, nargs::Int)
    return xidx > nargs ? xidx - nargs : xidx
end
@contract ea_iridx_decode_id(xidx::Int, nargs::Int) begin
    @requires 1 <= nargs <= 10_000
    @requires 1 <= xidx <= 110_000
    @ensures id -> id >= 1
    @ensures id -> (xidx <= nargs ? id == xidx : id == xidx - nargs)
end

function ea_iridx_roundtrip(is_arg::Bool, raw_id::Int, nargs::Int)
    xidx = ea_iridx_encode(is_arg, raw_id, nargs)
    return ea_iridx_decode_id(xidx, nargs)
end
@contract ea_iridx_roundtrip(is_arg::Bool, raw_id::Int, nargs::Int) begin
    @requires 1 <= nargs <= 10_000
    @requires 1 <= raw_id <= 100_000
    @requires !is_arg || raw_id <= nargs
    @ensures r -> r == raw_id
end

# --- 1.5 DomTree DFS ancestor & nearest-common-dominator level step (domtree.jl) ---
function domtree_dfs_is_ancestor(pre_a::Int, post_a::Int, pre_b::Int, post_b::Int)
    return pre_a <= pre_b && post_b <= post_a
end
@contract domtree_dfs_is_ancestor(pre_a::Int, post_a::Int, pre_b::Int, post_b::Int) begin
    @requires 1 <= pre_a <= post_a <= 1_000_000
    @requires 1 <= pre_b <= post_b <= 1_000_000
    @requires pre_a == pre_b && post_a == post_b
    @ensures r -> r == true
end

function domtree_level_align_step(alevel::Int, blevel::Int)
    if alevel > blevel
        return alevel - 1
    else
        return alevel
    end
end
@contract domtree_level_align_step(alevel::Int, blevel::Int) begin
    @requires 1 <= blevel <= alevel <= 1_000_000
    @ensures r -> blevel <= r <= alevel
    @ensures r -> (alevel > blevel ? r == alevel - 1 : r == blevel)
end

# --- 1.6 BitSet word/bit decomposition (BitSetBoundedMinPrioritySet) ---
function bitset_word_index(idx::Int)
    return div(idx, 64)
end
@contract bitset_word_index(idx::Int) begin
    @requires 0 <= idx <= 1_000_000
    @ensures w -> w >= 0
    @ensures w -> 64 * w <= idx < 64 * (w + 1)
end

function bitset_bit_offset(idx::Int)
    return idx - 64 * div(idx, 64)
end
@contract bitset_bit_offset(idx::Int) begin
    @requires 0 <= idx <= 1_000_000
    @ensures b -> 0 <= b < 64
end

function bitset_word_shift(idx::Int)
    return idx >>> 6
end
@contract bitset_word_shift(idx::Int) begin
    @requires 0 <= idx <= 1_000_000
    @ensures w -> w >= 0
end

function bitset_bit_mask(idx::Int)
    return idx & 63
end
@contract bitset_bit_mask(idx::Int) begin
    @requires 0 <= idx <= 1_000_000
    @ensures b -> 0 <= b < 64
end

function inline_cost_clamp_bounds(x::Int)
    return x < 0 ? 0 : (x > 254 ? 254 : x)
end
@contract inline_cost_clamp_bounds(x::Int) begin
    @requires -100_000 <= x <= 100_000
    @ensures c -> 0 <= c <= 254
end

# --- 1.7 Framed multi-vector compiler kernels (`@modifies`, `!==`, `@old`) ---
@noinline function domtree_record_child!(children::Vector{Int}, idoms::Vector{Int}, child::Int, parent::Int)
    idoms[child] = parent
    push!(children, child)
    return nothing
end
@contract domtree_record_child!(children::Vector{Int}, idoms::Vector{Int}, child::Int, parent::Int) begin
    @requires children !== idoms
    @requires 1 <= child <= length(idoms)
    @requires 1 <= parent <= length(idoms)
    @modifies children, idoms
    @ensures length(idoms) == @old(length(idoms))
    @ensures length(children) == @old(length(children)) + 1
    @ensures !isempty(children)
end

@noinline function ea_merge_alias_roots!(parents::Vector{Int}, sizes::Vector{Int}, r1::Int, r2::Int)
    parents[r2] = r1
    sizes[r1] = sizes[r1] + sizes[r2]
    sizes[r2] = 0
    return r1
end
@contract ea_merge_alias_roots!(parents::Vector{Int}, sizes::Vector{Int}, r1::Int, r2::Int) begin
    @requires parents !== sizes
    @requires length(parents) == length(sizes)
    @requires 1 <= r1 <= length(parents)
    @requires 1 <= r2 <= length(parents)
    @requires r1 != r2
    @modifies parents, sizes
    @ensures r -> r == r1
    @ensures length(parents) == @old(length(parents))
    @ensures length(sizes) == @old(length(sizes))
end

# Negative soundness witnesses (MUST fail verification!)
function bad_stmt_range_len(start::Int, stop::Int)
    return stop - start + 1
end
@contract bad_stmt_range_len(start::Int, stop::Int) begin
    @requires 1 <= start <= 1_000_000
    @requires 1 <= stop <= 1_000_000
    @ensures r -> r >= 1
end

function bad_modifies_domtree!(children::Vector{Int}, idoms::Vector{Int}, child::Int, parent::Int)
    idoms[child] = parent
    push!(children, child)
    return nothing
end
@contract bad_modifies_domtree!(children::Vector{Int}, idoms::Vector{Int}, child::Int, parent::Int) begin
    @requires children !== idoms
    @requires 1 <= child <= length(idoms)
    @modifies children
end

# ============================================================================
# Part 2: Differential & Relational Law Helpers (Opt vs Unopt, EA, Passes)
# ============================================================================

# Helper: execute a function via compiled path and via dynamic/unoptimized reference,
# checking return type soundness (`code_typed` optimize=true & false), value/exception
# equivalence, `infer_effects` nothrow soundness, and `infer_exception_type` soundness.
function law_opt_vs_unopt_soundness(f, tt::Tuple, make_args)
    ct_opt = code_typed(f, tt; optimize=true)
    ct_unopt = code_typed(f, tt; optimize=false)
    length(ct_opt) == 1 && length(ct_unopt) == 1 || return false
    rt_opt = ct_opt[1][2]
    rt_unopt = ct_unopt[1][2]
    rt_inf = Base.infer_return_type(f, Tuple{tt...})
    eff = Base.infer_effects(f, Tuple{tt...})
    exct = Base.infer_exception_type(f, Tuple{tt...})

    # Verify IRCode pipeline integrity
    ir, _ = only(Base.code_ircode(f, tt))
    C.verify_ir(ir)

    args1 = make_args()
    r_opt = try; (:ok, f(args1...)); catch e; (:err, e); end
    args2 = make_args()
    r_dyn = try; (:ok, Base.invokelatest(f, map(Base.inferencebarrier, args2)...)); catch e; (:err, e); end

    r_opt[1] === r_dyn[1] || return false
    if r_opt[1] === :ok
        val_ok = (r_opt[2] === r_dyn[2]) || (r_opt[2] == r_dyn[2] && typeof(r_opt[2]) === typeof(r_dyn[2]))
        type_ok = (r_opt[2] isa rt_opt) && (r_dyn[2] isa rt_unopt) && (r_opt[2] isa rt_inf)
        return val_ok && type_ok
    else
        err_ok = typeof(r_opt[2]) === typeof(r_dyn[2])
        eff_ok = !C.is_nothrow(eff)
        exct_ok = r_dyn[2] isa exct
        return err_ok && eff_ok && exct_ok
    end
end

# Helper: verify EscapeAnalysis soundness for a local allocation of type `T`:
# if `analyze_escapes` claims `has_no_escape`, the object must NOT escape to `sink_ref`
# or be returned by the function.
function law_ea_noescape_soundness(f, tt::Tuple, alloc_type::Type, make_args, sink_ref::Ref{Any};
                                   use_native_cache::Bool=false)
    ir, _ = only(Base.code_ircode(f, tt))
    interp = C.NativeInterpreter()
    get_ec = use_native_cache ? C.get_escape_cache(interp) : (_ -> false)
    est = EA.analyze_escapes(ir, length(tt) + 1, C.optimizer_lattice(interp), get_ec)
    alloc_pcs = Int[]
    for i in 1:length(ir.stmts)
        st = ir.stmts.stmt[i]
        if Meta.isexpr(st, :new) && C.widenconst(ir.stmts.type[i]) === alloc_type
            push!(alloc_pcs, i)
        end
    end
    isempty(alloc_pcs) && return true
    sink_ref[] = nothing
    ret = try
        f(make_args()...)
    catch e
        e
    end
    escaped_to_global = sink_ref[] isa alloc_type
    escaped_to_return = ret isa alloc_type
    for pc in alloc_pcs
        ei = est[Core.SSAValue(pc)]
        if EA.has_no_escape(ei)
            (escaped_to_global || escaped_to_return) && return false
        end
        if escaped_to_global && !EA.has_all_escape(ei)
            return false
        end
        if escaped_to_return && !EA.has_return_escape(ei) && !EA.has_thrown_escape(ei)
            return false
        end
    end
    return true
end

# ============================================================================
# Part 3: Test Target Functions Across Passes, EscapeAnalysis & Features
# ============================================================================

mutable struct W7MutBox; x::Int; end
mutable struct W7MutAny; x::Any; end
mutable struct W7AtomicBox
    @atomic x::Int
    @atomic y::Any
    W7AtomicBox(x::Int) = new(x)
end
mutable struct W7MutConst
    const a::Int
    b::Int
end
struct W7Pair{A, B}; a::A; b::B; end
struct W7ModOp{N} end
(::W7ModOp{N})(old, v) where {N} = old + v + N

const W7_SINK = Ref{Any}(nothing)
global W7_ATOMIC_GLOBAL::Int = 100

# --- 3.1 irinterp / semi-concrete eval targets ---
Base.@constprop :aggressive function w7_sc_try_catch(c::Bool, x::Int)
    y = 1
    try
        if c
            y = x + 10
            error("boom")
        end
        y = x + 20
    catch
        return y
    end
    return y
end
w7_caller_sc_tc_t(x::Int) = w7_sc_try_catch(true, x)
w7_caller_sc_tc_f(x::Int) = w7_sc_try_catch(false, x)

const W7_SV = Base.ScopedValues.ScopedValue(0)
Base.@constprop :aggressive function w7_sc_scoped(c::Bool, x::Int)
    Base.ScopedValues.@with W7_SV => (c ? x + 1 : x + 2) begin
        return W7_SV[]
    end
end
w7_caller_sc_sv(x::Int) = w7_sc_scoped(true, x)

Base.@constprop :aggressive function w7_sc_preserve(c::Bool, x::Int)
    m = Memory{Int}(undef, 2)
    m[1] = x
    GC.@preserve m begin
        p = pointer(m)
        v = c ? unsafe_load(p) : 0
    end
    return v
end
w7_caller_sc_pres(x::Int) = w7_sc_preserve(true, x)

Base.@constprop :aggressive function w7_sc_atomic(c::Bool, x::Int)
    b = W7AtomicBox(x)
    if c
        old, new = modifyfield!(b, :x, +, 10, :sequentially_consistent)
        return old + new
    else
        return getfield(b, :x, :sequentially_consistent)
    end
end
w7_caller_sc_atomic(x::Int) = w7_sc_atomic(true, x)

Base.@constprop :aggressive function w7_sc_oc(c::Bool, x::Int)
    oc = Base.Experimental.@opaque (y::Int) -> c ? x + y : x - y
    return oc(10)
end
w7_caller_sc_oc(x::Int) = w7_sc_oc(true, x)

Base.@constprop :aggressive function w7_sc_task(c::Bool, x::Int)
    t = Task(() -> c ? x + 1 : x + 2)
    schedule(t)
    return fetch(t)
end
w7_caller_sc_task(x::Int) = w7_sc_task(true, x)

# --- 3.2 SROA / ADCE / lift_comparison! / inline_apply! / union_split targets ---
w7_sroa_const_mut(x::Int) = (m = W7MutConst(x, 1); m.b = 2; (m.a, m.b))
w7_sroa_const_throw(x::Int) = (m = W7MutConst(x, 1); setfield!(m, :a, 2))
w7_ifelse_float(c::Bool) = Core.ifelse(c, 0.0, -0.0) === 0.0
w7_apply_nt(a::Int, b::Int) = ((; x=a, y=b)...,)
w7_apply_svec() = (Core.svec(1, 2, 3)...,)
w7_apply_va(t::Tuple{Vararg{Int}}) = (()..., t..., ()...)
w7_oc_va(a::Int, b::Int) = (oc = Base.Experimental.@opaque (x::Int, rest::Vararg{Int}) -> x + length(rest); oc(a, b, b))
w7_oc_ret_check(x::Int) = (oc = Base.Experimental.@opaque Tuple{Int}->String (y) -> y; oc(x))
w7_oc_badarg(x::Any) = (oc = Base.Experimental.@opaque (y::Int) -> y + 1; oc(x))
w7_mod_op(b::W7AtomicBox, v::Int) = modifyfield!(b, :x, W7ModOp{7}(), v, :sequentially_consistent)
w7_mref_ops(v::Int) = begin
    m = Memory{Int}(undef, 2)
    m[1] = v
    r = Core.memoryref(m)
    old1 = Core.memoryrefswap!(r, v + 1, :sequentially_consistent, true)
    rep = Core.memoryrefreplace!(r, v + 1, v + 5, :sequentially_consistent, :monotonic, true)
    modp = Core.memoryrefmodify!(r, +, 3, :sequentially_consistent, true)
    return (old1, rep, modp, m[1])
end
w7_mref_badord(m::Memory{Int}) = Core.memoryrefreplace!(Core.memoryref(m), 0, 1, :monotonic, :sequentially_consistent, true)
w7_global_badord(v::Int) = Core.swapglobal!(Main, :W7_ATOMIC_GLOBAL, v, :not_an_order)
w7_inbounds_mem(m::Memory{Int}, i::Int) = @inbounds m[i]
w7_typeegal_cmp(c::Bool) = (x = c ? Int : Float64; x isa Core.TypeEgal{Int})
w7_typeegal_bot(c::Bool) = (x = c ? Union{} : Int; x isa Type{Union{}})
w7_invokelatest_eval(x::Int) = Base.invokelatest(+, x, 1)

w7_us_g(x::Int) = x + 1
w7_us_g(x::Float64) = x + 2.0
w7_us_g(x::Type{Int}) = 100
w7_us_g(x::Type{Union{Int, Float64}}) = 200
w7_us_g(x::Type{Union{}}) = 300
w7_us_g(x::DataType) = 400
w7_us_g(x::Union) = 500
w7_us_g(x::UnionAll) = 600
w7_us_types(k::Int) = w7_us_g(k == 1 ? Int : k == 2 ? Union{Int, Float64} : k == 3 ? Union{} : k == 4 ? Vector : Float64)

w7_us_va(x::Int, rest::Vararg{Int}) = length(rest)
w7_us_va(x::String, rest::Vararg{Any}) = -length(rest)
w7_us_va_call(c::Bool, a::Int, b::Int) = w7_us_va(c ? a : "hi", a, b)

function w7_adce_union_phi(c::Bool, d::Bool)
    x = c ? 1 : "hello"
    return d ? (x::Int + 1) : 0
end

function w7_try_finally_ret(c::Bool)
    x = 0
    try
        x = 1
        c && return x
        x = 2
    finally
        x += 10
    end
    return x
end

# --- 3.3 EscapeAnalysis soundness targets (well-behaved cases) ---
function w7_ea_local_noescape(x::Int)
    b = W7MutBox(x)
    b.x = x + 1
    return b.x
end
function w7_ea_return_escape(x::Int)
    b = W7MutBox(x)
    return b
end
function w7_ea_global_escape(x::Int)
    b = W7MutBox(x)
    W7_SINK[] = b
    return nothing
end
function w7_ea_tuple_escape(x::Int)
    b = W7MutBox(x)
    t = (b, 1)
    W7_SINK[] = t[1]
    return nothing
end
function w7_ea_namedtuple_escape(x::Int)
    b = W7MutBox(x)
    nt = (; box=b, v=1)
    W7_SINK[] = nt.box
    return nothing
end
function w7_ea_ref_escape(x::Int)
    b = W7MutBox(x)
    r = Ref{Any}(b)
    W7_SINK[] = r[]
    return nothing
end
function w7_ea_oc_escape(x::Int)
    b = W7MutBox(x)
    oc = Base.Experimental.@opaque () -> (W7_SINK[] = b; nothing)
    oc()
    return nothing
end
function w7_ea_task_escape(x::Int)
    b = W7MutBox(x)
    t = Task(() -> (W7_SINK[] = b; nothing))
    schedule(t)
    wait(t)
    return nothing
end
function w7_ea_try_throw_escape(c::Bool)
    b = W7MutBox(7)
    try
        c && throw(b)
    catch e
        W7_SINK[] = e
    end
    return nothing
end
function w7_ea_ccall_ref_escape()
    b = W7MutBox(42)
    p = ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), b)
    W7_SINK[] = unsafe_pointer_to_objref(p)
    return nothing
end
function w7_ea_core_box_escape(x::Int)
    b = W7MutBox(x)
    cb = Core.Box(b)
    W7_SINK[] = cb.contents
    return nothing
end

# ============================================================================
# Part 4: Wave 7B Newly Discovered & Live-Verified Novel Bug Witnesses
# ============================================================================

# --- Bug 1: `lift_leaves` (`is_getfield_captures`) forgets `OldSSAValue` conversion
#     when walking `def.args[2]` of an uncompacted `getfield(oc, :captures)` leaf ---
@inline w7_make_oc(v::Int) = Base.Experimental.@opaque (x::Int) -> x + v

# 1A: Compiler crash (`Compiler.InvalidIRError` in `sroa_pass!`)
function w7_bug1_oc_crash(n::Int)
    oc1 = w7_make_oc(100)
    c1 = oc1.captures
    c1 isa Tuple{Int} || return -1
    caps::Tuple{Int} = c1
    s = 0
    for i in 1:n
        s += getfield(caps, 1)
        oc2 = w7_make_oc(i)
        c2 = oc2.captures
        if c2 isa Tuple{Int}
            caps = c2
        end
    end
    return s
end

# 1B: Silent runtime miscompilation (reads decoy closure capture 9999 instead of `a = 7`!)
function w7_bug1_oc_miscompile(n::Int, a::Int, @nospecialize(x))
    _ = x::Int  # canonicalize_typeassert! inserts PiNode, shifting new SSA ids by +1
    oc_decoy = w7_make_oc(9999)
    oc_real = w7_make_oc(a)
    oc1 = w7_make_oc(100)
    c1 = oc1.captures
    c1 isa Tuple{Int} || return -1
    caps::Tuple{Int} = c1
    s = 0
    for i in 1:n
        s += getfield(caps, 1)
        c2 = oc_real.captures
        if c2 isa Tuple{Int}
            caps = c2
        end
    end
    return s + oc_decoy(0)
end

# --- Bug 2: `lift_leaves` checks `!isbitstype(ftyp)` instead of pointer-field check
#     on uninitialized `isbitsunion` fields, turning valid reads into `UndefRefError` ---
struct W7UnionBitsStruct
    y::Int
    x::Union{Nothing, Missing}
    W7UnionBitsStruct(y::Int) = new(y)
end
w7_bug2_read_arg(y::Int) = W7UnionBitsStruct(y).x
w7_bug2_read_const() = W7UnionBitsStruct(1).x

# --- Bug 3: `new_expr_effect_flags` marks `%new(Core.apply_type(BoxInt, x), 1)`
#     `IR_FLAGS_REMOVABLE` without checking that `x` is not a `TypeVar` ---
struct W7BoxInt{T}
    x::Int
end
function w7_bug3_apply_new_discard(v::Vector{Any})
    W7BoxInt{v[1]}(1)
    return :ok
end

# --- Bug 4: `GetNativeEscapeCache` omits `is_nothrow(effects)` and `escape_invoke!`
#     on `cache === true` omits `ThrownEscape(pc)` ---
@noinline function w7_bug4_throw_box(b::W7MutBox, c::Bool)
    c && throw(b)
    return 1
end
function w7_bug4_ea_throw_caught(c::Bool)
    b = W7MutBox(42)
    try
        w7_bug4_throw_box(b, c)
    catch e
        W7_SINK[] = e
    end
    return nothing
end

# --- Bug 5: `EscapeAnalysis.analyze_escapes` ignores `EnterNode.scope` ---
const W7_SCOPE_SV = Base.ScopedValues.ScopedValue{Int}(0)
@noinline function w7_bug5_steal_scope()
    W7_SINK[] = Core.current_scope()
    return nothing
end
function w7_bug5_ea_enter_scope()
    Base.ScopedValues.@with W7_SCOPE_SV => 42 begin
        w7_bug5_steal_scope()
    end
    return nothing
end

# ============================================================================
# Part 5: Runnable Verification & Test Suite
# ============================================================================

@testset "Wave 7B — Compiler Optimization, SROA, Inlining, irinterp & EscapeAnalysis" begin

    @testset "1. Z3-Verified `@contract` Compiler Utility Kernels" begin
        for (fn, tt) in Any[
            (stmt_range_len, (Int, Int)),
            (stmt_range_contains, (Int, Int, Int)),
            (compact_ssa_partition_offset, (Int, Int, Int)),
            (interval_disjoint, (Int, Int, Int, Int)),
            (interval_span_len, (Int, Int, Int, Int)),
            (ea_iridx_encode, (Bool, Int, Int)),
            (ea_iridx_decode_id, (Int, Int)),
            (ea_iridx_roundtrip, (Bool, Int, Int)),
            (domtree_dfs_is_ancestor, (Int, Int, Int, Int)),
            (domtree_level_align_step, (Int, Int)),
            (bitset_word_index, (Int,)),
            (bitset_bit_offset, (Int,)),
            (bitset_word_shift, (Int,)),
            (bitset_bit_mask, (Int,)),
            (inline_cost_clamp_bounds, (Int,)),
            (domtree_record_child!, (Vector{Int}, Vector{Int}, Int, Int)),
            (ea_merge_alias_roots!, (Vector{Int}, Vector{Int}, Int, Int)),
        ]
            r = verify(fn, tt)
            @test !isempty(r.obligations)
            @test all(o -> o.status === :proved, r.obligations)
        end

        # Negative soundness witnesses MUST fail verification!
        r_bad_range = verify(bad_stmt_range_len, (Int, Int))
        @test any(o -> o.kind === :ensures && o.status !== :proved, r_bad_range.obligations)

        r_bad_mod = verify(bad_modifies_domtree!, (Vector{Int}, Vector{Int}, Int, Int))
        @test any(o -> o.kind === :modifies && o.status === :failed, r_bad_mod.obligations)
    end

    @testset "2. Differential Opt vs Unopt, irinterp, SROA, ADCE, Inlining & Atomics Laws" begin
        # Semi-concrete eval / irinterp
        @test law_opt_vs_unopt_soundness(w7_caller_sc_tc_t, (Int,), () -> (5,))
        @test law_opt_vs_unopt_soundness(w7_caller_sc_tc_f, (Int,), () -> (5,))
        @test law_opt_vs_unopt_soundness(w7_caller_sc_sv, (Int,), () -> (5,))
        @test law_opt_vs_unopt_soundness(w7_caller_sc_pres, (Int,), () -> (7,))
        @test law_opt_vs_unopt_soundness(w7_caller_sc_atomic, (Int,), () -> (5,))
        @test law_opt_vs_unopt_soundness(w7_caller_sc_oc, (Int,), () -> (5,))
        @test law_opt_vs_unopt_soundness(w7_caller_sc_task, (Int,), () -> (5,))

        # SROA / ADCE / lift_comparison! / inline_apply! / union_split / atomics / Memory / TypeEgal
        @test law_opt_vs_unopt_soundness(w7_sroa_const_mut, (Int,), () -> (10,))
        @test law_opt_vs_unopt_soundness(w7_sroa_const_throw, (Int,), () -> (10,))
        @test law_opt_vs_unopt_soundness(w7_ifelse_float, (Bool,), () -> (true,))
        @test law_opt_vs_unopt_soundness(w7_ifelse_float, (Bool,), () -> (false,))
        @test law_opt_vs_unopt_soundness(w7_apply_nt, (Int, Int), () -> (1, 2))
        @test law_opt_vs_unopt_soundness(w7_apply_svec, (), () -> ())
        @test law_opt_vs_unopt_soundness(w7_apply_va, (Tuple{Vararg{Int}},), () -> ((1, 2, 3),))
        @test law_opt_vs_unopt_soundness(w7_oc_va, (Int, Int), () -> (10, 20))
        @test law_opt_vs_unopt_soundness(w7_oc_ret_check, (Int,), () -> (10,))
        @test law_opt_vs_unopt_soundness(w7_oc_badarg, (Any,), () -> ("bad",))
        @test law_opt_vs_unopt_soundness(w7_mod_op, (W7AtomicBox, Int), () -> (W7AtomicBox(1), 2))
        @test law_opt_vs_unopt_soundness(w7_mref_ops, (Int,), () -> (10,))
        @test law_opt_vs_unopt_soundness(w7_mref_badord, (Memory{Int},), () -> (Memory{Int}([0]),))
        @test law_opt_vs_unopt_soundness(w7_global_badord, (Int,), () -> (1,))
        @test law_opt_vs_unopt_soundness(w7_inbounds_mem, (Memory{Int}, Int), () -> (Memory{Int}([11, 22]), 2))
        @test law_opt_vs_unopt_soundness(w7_typeegal_cmp, (Bool,), () -> (true,))
        @test law_opt_vs_unopt_soundness(w7_typeegal_bot, (Bool,), () -> (true,))
        @test law_opt_vs_unopt_soundness(w7_invokelatest_eval, (Int,), () -> (41,))
        for k in 1:5
            @test law_opt_vs_unopt_soundness(w7_us_types, (Int,), () -> (k,))
        end
        @test law_opt_vs_unopt_soundness(w7_us_va_call, (Bool, Int, Int), () -> (true, 1, 2))
        @test law_opt_vs_unopt_soundness(w7_us_va_call, (Bool, Int, Int), () -> (false, 1, 2))
        @test law_opt_vs_unopt_soundness(w7_adce_union_phi, (Bool, Bool), () -> (true, true))
        @test law_opt_vs_unopt_soundness(w7_adce_union_phi, (Bool, Bool), () -> (false, true))
        @test law_opt_vs_unopt_soundness(w7_adce_union_phi, (Bool, Bool), () -> (false, false))
        @test law_opt_vs_unopt_soundness(w7_try_finally_ret, (Bool,), () -> (true,))
        @test law_opt_vs_unopt_soundness(w7_try_finally_ret, (Bool,), () -> (false,))
    end

    @testset "3. EscapeAnalysis Soundness Laws across Julia Constructs" begin
        @test law_ea_noescape_soundness(w7_ea_local_noescape, (Int,), W7MutBox, () -> (5,), W7_SINK)
        @test law_ea_noescape_soundness(w7_ea_return_escape, (Int,), W7MutBox, () -> (5,), W7_SINK)
        @test law_ea_noescape_soundness(w7_ea_global_escape, (Int,), W7MutBox, () -> (5,), W7_SINK)
        @test law_ea_noescape_soundness(w7_ea_tuple_escape, (Int,), W7MutBox, () -> (5,), W7_SINK)
        @test law_ea_noescape_soundness(w7_ea_namedtuple_escape, (Int,), W7MutBox, () -> (5,), W7_SINK)
        @test law_ea_noescape_soundness(w7_ea_ref_escape, (Int,), W7MutBox, () -> (5,), W7_SINK)
        @test law_ea_noescape_soundness(w7_ea_oc_escape, (Int,), W7MutBox, () -> (5,), W7_SINK)
        @test law_ea_noescape_soundness(w7_ea_task_escape, (Int,), W7MutBox, () -> (5,), W7_SINK)
        @test law_ea_noescape_soundness(w7_ea_try_throw_escape, (Bool,), W7MutBox, () -> (true,), W7_SINK)
        @test law_ea_noescape_soundness(w7_ea_ccall_ref_escape, (), W7MutBox, () -> (), W7_SINK)
        @test law_ea_noescape_soundness(w7_ea_core_box_escape, (Int,), W7MutBox, () -> (5,), W7_SINK)
    end

    @testset "4. Wave 7B Newly Discovered & Live-Verified Novel Bug Witnesses" begin
        # Bug 1A & 1B: `lift_leaves` (`is_getfield_captures`) OldSSAValue namespace confusion
        @test_throws C.InvalidIRError code_typed(w7_bug1_oc_crash, (Int,))
        # Silent miscompilation: returns 100 + 9999 + 9999 + 9999 = 30097 instead of 100 + 7 + 7 + 9999 = 10113!
        @test w7_bug1_oc_miscompile(3, 7, 1) == 30097
        @test_broken w7_bug1_oc_miscompile(3, 7, 1) == 10113

        # Bug 2: `lift_leaves` checks `!isbitstype(ftyp)` on uninitialized `isbitsunion` field
        @test isdefined(W7UnionBitsStruct(1), :x) === true
        @test w7_bug2_read_const() === missing
        @test Base.invokelatest(getfield, Base.inferencebarrier(W7UnionBitsStruct(1)), :x) === missing
        @test_throws UndefRefError w7_bug2_read_arg(1)
        @test_broken (try; w7_bug2_read_arg(1) === missing; catch; false; end)

        # Bug 3: `new_expr_effect_flags` deletes throwing `W7BoxInt{TypeVar(:X)}(1)`
        tv = TypeVar(:X)
        @test_throws TypeError W7BoxInt{tv}(1)
        @test w7_bug3_apply_new_discard(Any[tv]) === :ok
        @test_broken (try; w7_bug3_apply_new_discard(Any[tv]); false; catch e; e isa TypeError; end)

        # Bug 4: `GetNativeEscapeCache` omits `is_nothrow(effects)`, marking thrown-and-caught MBox NoEscape
        try w7_bug4_throw_box(W7MutBox(0), true) catch end
        @test !C.is_nothrow(Base.infer_effects(w7_bug4_throw_box, (W7MutBox, Bool)))
        @test C.is_effect_free(Base.infer_effects(w7_bug4_throw_box, (W7MutBox, Bool)))
        @test C.is_inaccessiblememonly(Base.infer_effects(w7_bug4_throw_box, (W7MutBox, Bool)))
        @test_broken law_ea_noescape_soundness(w7_bug4_ea_throw_caught, (Bool,), W7MutBox, () -> (true,), W7_SINK; use_native_cache=true)
        @test W7_SINK[] isa W7MutBox

        # Bug 5: `EscapeAnalysis.analyze_escapes` ignores `EnterNode.scope`
        @test_broken law_ea_noescape_soundness(w7_bug5_ea_enter_scope, (), Base.Scope, () -> (), W7_SINK)
        @test W7_SINK[] isa Base.Scope
    end

end

println("Wave 7B Compiler opt & EscapeAnalysis suite completed cleanly!")
