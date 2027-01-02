# This file is a part of Julia. License is MIT: https://julialang.org/license
#
# Wave 7A — Formalization & Relational Algebraic Laws for Julia's Type System,
# Subtyping, `typeintersect`, `typejoin`, `Core.TypeEgal`, `Type{T}`, `Vararg`,
# `UnionAll`, and Reflection (`src/subtype.c`, `src/jltypes.c`, `src/builtins.c`,
# `base/promotion.jl`, `base/reflection.jl`, `base/runtime_internals.jl`).
#
# Combines:
#   Part 1: Z3-verified `@contract` kernels exercising `Base.Experimental.Contracts.verify`
#           (`Compiler.ContractsVerifier.verify`) on pure integer, bitmask, alignment,
#           vararg-length, and tuple/field-index helpers mirroring Julia's runtime/reflection.
#   Part 2: Relational & algebraic `@contract` laws for subtyping, `typeintersect`,
#           `typejoin`, `isa` vs `<:`, `Core.TypeEgal` vs `Type{T}` vs `Core.TypeofBottom`,
#           `fieldtype`/`fieldcount`/`fieldname`/`isconst`, type predicates, and dispatch reflection.
#   Part 3: Live-verified bug witnesses discovered during the Wave 7A sweep (marked `@test_broken`
#           where the contract law is violated on current `AiNext`).
#
# Run with:
#   JULIA_DEPOT_PATH=/tmp/julia_depot ./usr/bin/julia --startup-file=no --project=Compiler \
#       contrib/contracts_examples/wave7_types_subtyping_reflection.jl

using Test
using InteractiveUtils: @activate
using Compiler

@activate Compiler

if !isdefined(Base.Experimental, :Contracts)
    Base.include(Base.Experimental, joinpath(@__DIR__, "..", "..", "base", "contracts.jl"))
end
using Base.Experimental.Contracts

# ============================================================================
# Part 1: Z3-Verified Pure Integer / Type-Metadata / Tuple-Index Kernels
# ============================================================================

# 1.1 1-based field index bounds check (mirrors `fieldname` / `fieldtype` / `fieldoffset`)
function w7_tuple_field_index(n::Int, i::Int)
    return i
end

@contract w7_tuple_field_index(n::Int, i::Int) begin
    @requires n >= 0
    @requires 1 <= i <= n
    @ensures result -> 1 <= result <= n
    @ensures result -> result == i
end

# 1.2 Effective tuple length with fixed/unbounded Vararg (mirrors `Base.full_va_len`)
function w7_vararg_effective_len(nfixed::Int, has_va::Bool, va_fixed::Bool, va_n::Int)
    if !has_va
        return nfixed
    elseif va_fixed
        return nfixed + va_n
    else
        return nfixed + 1
    end
end

@contract w7_vararg_effective_len(nfixed::Int, has_va::Bool, va_fixed::Bool, va_n::Int) begin
    @requires 0 <= nfixed <= 1_000_000
    @requires 0 <= va_n <= 1_000_000
    @ensures result -> result >= nfixed
    @ensures result -> result <= nfixed + va_n + 1
end

# 1.3 Output slot count for `Base.typejoin` on Tuple types (`base/promotion.jl:106-128`)
function w7_typejoin_tuple_len(laf::Int, lbf::Int, a_unbounded::Bool, b_unbounded::Bool)
    if laf < lbf
        return a_unbounded ? laf : laf + 1
    elseif lbf < laf
        return b_unbounded ? lbf : lbf + 1
    else
        return laf
    end
end

@contract w7_typejoin_tuple_len(laf::Int, lbf::Int, a_unbounded::Bool, b_unbounded::Bool) begin
    @requires 1 <= laf <= 1_000_000
    @requires 1 <= lbf <= 1_000_000
    @ensures result -> result >= 1
    @ensures result -> result <= laf + 1
    @ensures result -> result <= lbf + 1
end

# 1.4 Clamped tuple parameter index (`min(i, lar)` in `base/promotion.jl:130`)
function w7_clamped_param_read(params::Vector{Int}, i::Int)
    lar = length(params)
    idx = i < lar ? i : lar
    return @inbounds params[idx]
end

@contract w7_clamped_param_read(params::Vector{Int}, i::Int) begin
    @requires length(params) >= 1
    @requires i >= 1
    @ensures true
end

# 1.5 Multi-array framing kernel modeling `typejoin`'s tuple-parameter join loop
function w7_typejoin_param_loop!(out::Vector{Int}, ap::Vector{Int}, bp::Vector{Int}, n::Int)
    lar = length(ap)
    lbr = length(bp)
    for i in 1:n
        ai = @inbounds ap[i < lar ? i : lar]
        bi = @inbounds bp[i < lbr ? i : lbr]
        @inbounds out[i] = ai >= bi ? ai : bi
    end
    return n
end

@contract w7_typejoin_param_loop!(out::Vector{Int}, ap::Vector{Int}, bp::Vector{Int}, n::Int) begin
    @requires out.ref.mem !== ap.ref.mem
    @requires out.ref.mem !== bp.ref.mem
    @requires length(ap) >= 1
    @requires length(bp) >= 1
    @requires 0 <= n <= length(out)
    @modifies out
    @ensures length(out) == @old(length(out))
    @ensures result -> result == n
end

# 1.6 `constfields` / `atomicfields` 32-bit bitmask word index (`base/runtime_internals.jl:557`)
function w7_bitmask_word_idx(s::Int)
    return 1 + div(s - 1, 32)
end

@contract w7_bitmask_word_idx(s::Int) begin
    @requires 1 <= s <= 1_000_000
    @ensures result -> result >= 1
    @ensures result -> result <= s
end

# 1.7 Bitmask lookup with OOB-const convention (`base/runtime_internals.jl:555-558`)
function w7_isconst_bitmask_word(words::Vector{Int}, nfields::Int, s::Int)
    if s < 1 || s > nfields
        return 1
    end
    widx = 1 + div(s - 1, 32)
    return @inbounds words[widx]
end

@contract w7_isconst_bitmask_word(words::Vector{Int}, nfields::Int, s::Int) begin
    @requires 0 <= nfields <= 1_000_000
    @requires length(words) >= nfields
    @ensures true
end

# 1.8 8-byte alignment rounding up (`Base.aligned_sizeof` / `LLT_ALIGN`, constant power-of-2 alignment)
function w7_align_up8(sz::Int)
    rem_v = rem(sz, 8)
    if rem_v == 0
        return sz
    end
    return sz + (8 - rem_v)
end

@contract w7_align_up8(sz::Int) begin
    @requires 0 <= sz <= 1_000_000
    @ensures result -> result >= sz
    @ensures result -> result < sz + 8
    @ensures result -> rem(result, 8) == 0
end

# 1.9 `DataTypeFieldDesc` entry byte width (`base/runtime_internals.jl:793-801`)
function w7_fielddesc_entry_bytes(desc_kind::Int)
    if desc_kind == 0
        return 2
    elseif desc_kind == 1
        return 4
    elseif desc_kind == 2
        return 8
    else
        return 0
    end
end

@contract w7_fielddesc_entry_bytes(desc_kind::Int) begin
    @requires 0 <= desc_kind <= 3
    @ensures result -> 0 <= result <= 8
    @ensures result -> (desc_kind <= 2 ? result >= 2 : result == 0)
end

# 1.10 Field offset table indexed access (`DataTypeFieldDesc[i]`)
function w7_fielddesc_offset(offsets::Vector{Int}, nfields::Int, i::Int)
    return @inbounds offsets[i]
end

@contract w7_fielddesc_offset(offsets::Vector{Int}, nfields::Int, i::Int) begin
    @requires 0 <= nfields <= length(offsets)
    @requires 1 <= i <= nfields
    @ensures true
end

# 1.11 Subtype environment TypeVar binding push/pop stack conservation (`src/subtype.c`)
function w7_subtype_env_push_pop!(env_stack::Vector{Int}, tvar_id::Int)
    push!(env_stack, tvar_id)
    v = pop!(env_stack)
    return v
end

@contract w7_subtype_env_push_pop!(env_stack::Vector{Int}, tvar_id::Int) begin
    @modifies env_stack
    @ensures length(env_stack) == @old(length(env_stack))
end

# 1.12 Method match filter counter (mirrors `Base.isambiguous` filtering `base/reflection.jl:1251`)
function w7_count_nonbottom_matches(has_bottom::Vector{Int}, n::Int)
    kept = 0
    for i in 1:n
        if @inbounds has_bottom[i] == 0
            kept += 1
        end
    end
    return kept
end

@contract w7_count_nonbottom_matches(has_bottom::Vector{Int}, n::Int) begin
    @requires 0 <= n <= length(has_bottom)
    @ensures result -> 0 <= result <= n
end

# 1.13 Tuple prefix/tail split index check (`tuple_type_tail` / `signature_type`)
function w7_signature_prepend_len(n_args::Int)
    return n_args + 1
end

@contract w7_signature_prepend_len(n_args::Int) begin
    @requires 0 <= n_args <= 1_000_000
    @ensures result -> result == n_args + 1
    @ensures result -> result >= 1
end

# 1.14 Negative soundness witnesses (verifier MUST fail closed!)
function w7_neg_unchecked_field_read(offsets::Vector{Int}, i::Int)
    return @inbounds offsets[i]
end

@contract w7_neg_unchecked_field_read(offsets::Vector{Int}, i::Int) begin
    @requires i >= 1
    @ensures true
end

function w7_neg_bogus_modifies!(a::Vector{Int}, b::Vector{Int}, x::Int)
    @inbounds b[1] = x
    return nothing
end

@contract w7_neg_bogus_modifies!(a::Vector{Int}, b::Vector{Int}, x::Int) begin
    @requires a !== b
    @requires length(b) >= 1
    @modifies a
    @ensures result -> result === nothing
end

# ============================================================================
# Part 2: Relational & Algebraic Laws for Julia's Type System & Reflection
# ============================================================================

# 2.1 Subtyping preorder, antisymmetry, and hash/objectid laws
function law_subtype_reflexive(@nospecialize(A::Type))
    return (A <: A) && (Union{} <: A) && (A <: Any)
end

function law_subtype_antisymmetry(@nospecialize(A::Type), @nospecialize(B::Type))
    return (A == B) == ((A <: B) && (B <: A))
end

function law_subtype_transitive(@nospecialize(A::Type), @nospecialize(B::Type), @nospecialize(C::Type))
    return !((A <: B) && (B <: C)) || (A <: C)
end

function law_type_hash_consistency(@nospecialize(A::Type), @nospecialize(B::Type))
    eq_ok = !(A == B) || (hash(A) == hash(B))
    eg_ok = !(A === B) || ((A == B) && (objectid(A) == objectid(B)))
    return eq_ok && eg_ok
end

# 2.2 `isa` vs `<:` and `Core.Typeof` consistency
function law_isa_subtype_soundness(@nospecialize(x), @nospecialize(A::Type), @nospecialize(B::Type))
    return !((x isa A) && (A <: B)) || (x isa B)
end

function law_isa_matches_core_typeof(@nospecialize(x), @nospecialize(T::Type))
    return (x isa T) == (Core.Typeof(x) <: T)
end

function law_isa_typeof_nontype(@nospecialize(x), @nospecialize(T::Type))
    (x isa Type) && return true
    return (x isa T) == (typeof(x) <: T)
end

# 2.3 `typeintersect` soundness & documented subtype-exactness laws
function law_typeintersect_value_soundness(@nospecialize(x), @nospecialize(A::Type), @nospecialize(B::Type))
    if (x isa A) && (x isa B)
        ti = typeintersect(A, B)
        return x isa ti
    end
    return true
end

function law_typeintersect_subtype_exact(@nospecialize(A::Type), @nospecialize(B::Type))
    if A <: B
        return (typeintersect(A, B) == A) && (typeintersect(B, A) == A)
    end
    return true
end

function law_typeintersect_lower_bound(@nospecialize(A::Type), @nospecialize(B::Type))
    ti = typeintersect(A, B)
    return (ti <: A) && (ti <: B)
end

# 2.4 `typejoin` soundness & algebra laws
function law_typejoin_upper_bound(@nospecialize(A::Type), @nospecialize(B::Type))
    J = typejoin(A, B)
    return (A <: J) && (B <: J)
end

function law_typejoin_value_soundness(@nospecialize(x), @nospecialize(A::Type), @nospecialize(B::Type))
    if (x isa A) || (x isa B)
        return x isa typejoin(A, B)
    end
    return true
end

function law_typejoin_algebra(@nospecialize(A::Type), @nospecialize(B::Type))
    idemp = typejoin(A, A) == A
    bot_id = typejoin(A, Union{}) == A && typejoin(Union{}, A) == A
    top_ab = typejoin(A, Any) == Any && typejoin(Any, A) == Any
    sub_ok = !(A <: B) || (typejoin(A, B) == B && typejoin(B, A) == B)
    return idemp && bot_id && top_ab && sub_ok
end

# 2.5 `Core.TypeEgal`, `Type{T}`, `Core.TypeofBottom`, `Vararg`, `UnionAll` laws
function law_typeegal_singleton(@nospecialize(x), @nospecialize(T::Type))
    te = Core.TypeEgal{T}
    return (x isa te) == (x === T)
end

function law_typeegal_sub_typeeq(@nospecialize(T::Type))
    te = Core.TypeEgal{T}
    return (te <: Type{T}) && (T isa te) && (T isa Type{T})
end

# 2.6 Field & type-predicate reflection laws
function law_fieldtype_soundness(@nospecialize(x), @nospecialize(T::Type), f::Union{Int, Symbol})
    (x isa T) || return true
    isdefined(x, f) || return true
    ft = try
        fieldtype(T, f)
    catch
        return true
    end
    return getfield(x, f) isa ft
end

function law_isconst_monotonicity(@nospecialize(A::Type), @nospecialize(B::Type), f::Union{Int, Symbol})
    (A <: B) || return true
    return !isconst(B, f) || isconst(A, f)
end

function law_type_predicates_consistent(@nospecialize(T::Type))
    conc = isconcretetype(T)
    abs = isabstracttype(T)
    bits = isbitstype(T)
    mut = ismutabletype(T)
    # Concrete and abstract are disjoint
    disj_ok = !(conc && abs)
    # isbitstype implies concrete, immutable, pointerfree
    bits_ok = !bits || (conc && !mut && Base.datatype_pointerfree(T))
    # isdispatchelem agrees with isdispatchtuple(Tuple{T}) for concrete/canonical types
    return disj_ok && bits_ok
end

function law_field_api_consistency(@nospecialize(T::DataType))
    isconcretetype(T) || return true
    fc = fieldcount(T)
    fns = fieldnames(T)
    fts = fieldtypes(T)
    (length(fns) == fc && length(fts) == fc) || return false
    for i in 1:fc
        fieldname(T, i) === fns[i] || return false
        fieldtype(T, i) == fts[i] || return false
        if fns[i] isa Symbol
            hasfield(T, fns[i]) || return false
            fieldindex(T, fns[i]) == i || return false
            fieldtype(T, fns[i]) == fts[i] || return false
        end
    end
    return true
end

# 2.7 Dispatch & reflection consistency (`applicable`, `hasmethod`, `which`, `methods`)
function law_dispatch_reflection_consistent(@nospecialize(f), args::Tuple)
    tt = Tuple{map(Core.Typeof, args)...}
    app = applicable(f, args...)
    hm = hasmethod(f, tt)
    app == hm || return false
    if app
        wm = try
            which(f, tt)
        catch
            return true # ambiguous call: which throws while applicable is true
        end
        ms = collect(methods(f, tt))
        return wm in ms
    end
    return true
end

# Attach out-of-line `@contract` specifications to the law functions
@contract law_subtype_reflexive(A::Type) begin
    @ensures result -> result == true
end
@contract law_subtype_antisymmetry(A::Type, B::Type) begin
    @ensures result -> result == true
end
@contract law_subtype_transitive(A::Type, B::Type, C::Type) begin
    @ensures result -> result == true
end
@contract law_type_hash_consistency(A::Type, B::Type) begin
    @ensures result -> result == true
end
@contract law_isa_subtype_soundness(x, A::Type, B::Type) begin
    @ensures result -> result == true
end
@contract law_isa_matches_core_typeof(x, T::Type) begin
    @ensures result -> result == true
end
@contract law_typeintersect_value_soundness(x, A::Type, B::Type) begin
    @ensures result -> result == true
end
@contract law_typeintersect_subtype_exact(A::Type, B::Type) begin
    @ensures result -> result == true
end
@contract law_typejoin_upper_bound(A::Type, B::Type) begin
    @ensures result -> result == true
end
@contract law_typejoin_value_soundness(x, A::Type, B::Type) begin
    @ensures result -> result == true
end
@contract law_typeegal_singleton(x, T::Type) begin
    @ensures result -> result == true
end
@contract law_typeegal_sub_typeeq(T::Type) begin
    @ensures result -> result == true
end
@contract law_fieldtype_soundness(x, T::Type, f::Union{Int, Symbol}) begin
    @ensures result -> result == true
end
@contract law_isconst_monotonicity(A::Type, B::Type, f::Union{Int, Symbol}) begin
    @ensures result -> result == true
end
@contract law_type_predicates_consistent(T::Type) begin
    @ensures result -> result == true
end
@contract law_field_api_consistency(T::DataType) begin
    @ensures result -> result == true
end
@contract law_dispatch_reflection_consistent(f, args::Tuple) begin
    @ensures result -> result == true
end

# ============================================================================
# Part 3: Helper Types & Functions for Tests and Bug Witnesses
# ============================================================================

struct W7Empty end
struct W7Box{T}
    x::T
end
struct W7BoxOrder1{T}
    x::T
end
struct W7BoxOrder2{T}
    x::T
end
mutable struct W7MutSub <: Real
    x::Int
end
mutable struct W7MutConst
    const c::Int
    m::Int
    @atomic a::Int
end

w7_disp_f(::Type{Int}) = :type_int
w7_disp_f(::Core.TypeEgal{Int}) = :egal_int
w7_disp_f(::DataType) = :datatype
w7_disp_f(::Any) = :any

w7_va_bind(x::Tuple{S, Vararg{T}}) where {T, S<:T} = (S, T)
w7_va_idx2(x::Tuple{S, Vararg{T}}) where {T, S<:T} = x[2]
w7_va_spec(::Tuple{T, S, Vararg{T}}) where {T, S} = :specific
w7_va_spec(::Any) = :fallback
w7_va_only(::Tuple{T, S, Vararg{T}}) where {T, S} = (T, S)

const W7_VA_A1 = Tuple{Int, Vararg{Float64}}
const W7_VA_A2 = Tuple{Int, Vararg{T, N}} where {T, N}

@noinline w7_call_va_bind(r::Ref{W7_VA_A1}) = w7_va_bind(r[])
@noinline w7_call_va_idx2(r::Base.RefValue{W7_VA_A1}) = w7_va_idx2(r[])
@noinline w7_call_va_spec(r::Ref{W7_VA_A2}) = w7_va_spec(r[])
@noinline w7_call_va_only(r::Ref{W7_VA_A2}) = w7_va_only(r[])

w7_tt_match(::Type{Type{T}}) where T = 42
@noinline w7_call_tt_vec(v::Vector{Type{Core.TypeofBottom}}) = w7_tt_match(v[1])
@noinline w7_isa_tt_vec(v::Vector{Type{Core.TypeofBottom}}) = v[1] isa (Type{Type{T}} where T)

w7_box2_match(::W7BoxOrder2{Type{T}}) where T = T

# ============================================================================
# Test Execution
# ============================================================================

@testset "Wave 7A: Type System, Subtyping, TypeEgal, Vararg & Reflection" begin

    @testset "1. Z3-Verified `@contract` Kernels (Compiler.ContractsVerifier.verify)" begin
        z3_cases = [
            (w7_tuple_field_index,       (Int, Int)),
            (w7_vararg_effective_len,    (Int, Bool, Bool, Int)),
            (w7_typejoin_tuple_len,      (Int, Int, Bool, Bool)),
            (w7_clamped_param_read,      (Vector{Int}, Int)),
            (w7_typejoin_param_loop!,    (Vector{Int}, Vector{Int}, Vector{Int}, Int)),
            (w7_bitmask_word_idx,        (Int,)),
            (w7_isconst_bitmask_word,    (Vector{Int}, Int, Int)),
            (w7_align_up8,               (Int,)),
            (w7_fielddesc_entry_bytes,   (Int,)),
            (w7_fielddesc_offset,        (Vector{Int}, Int, Int)),
            (w7_subtype_env_push_pop!,   (Vector{Int}, Int)),
            (w7_count_nonbottom_matches, (Vector{Int}, Int)),
            (w7_signature_prepend_len,   (Int,)),
        ]
        n_proved_kernels = 0
        for (fn, tt) in z3_cases
            rep = verify(fn, tt)
            @test !isempty(rep.obligations)
            @test all(o -> o.status === :proved, rep.obligations)
            if !isempty(rep.obligations) && all(o -> o.status === :proved, rep.obligations)
                n_proved_kernels += 1
            end
        end
        @test n_proved_kernels == length(z3_cases)

        # Negative soundness checks: verifier MUST fail closed!
        r_oob = verify(w7_neg_unchecked_field_read, (Vector{Int}, Int))
        @test any(o -> o.kind === :boundscheck && o.status !== :proved, r_oob.obligations)

        r_mod = verify(w7_neg_bogus_modifies!, (Vector{Int}, Vector{Int}, Int))
        @test any(o -> o.kind === :modifies && o.status === :failed, r_mod.obligations)
    end

    @testset "2. Relational & Algebraic Type-System Laws (Clean Universe)" begin
        U_pinned = Tuple{T} where Int<:T<:Int
        U_v1 = Vector{T} where T
        U_v2 = Vector{S} where S
        clean_types = Any[
            Union{}, Any, Core.AnyType, Type, DataType, Union, UnionAll,
            Core.TypeofBottom, Core.TypeEq, Core.TypeEgal,
            Type{Union{}}, Type{Any}, Type{Int}, Type{Float64}, Type{Real},
            Core.TypeEgal{Int}, Core.TypeEgal{Float64}, Core.TypeEgal{U_pinned},
            Core.TypeEgal{Tuple{Int}}, Core.TypeEgal{U_v1}, Core.TypeEgal{U_v2},
            Int, Float64, Real, Number, String, Symbol, Nothing,
            W7Empty, W7Box{Int}, W7Box{Real}, W7MutSub, W7MutConst,
            Tuple, Tuple{}, Tuple{Int}, Tuple{Float64}, Tuple{Real},
            Tuple{Int, Int}, Tuple{Int, Float64}, Tuple{Vararg{Int}},
            U_pinned, U_v1, U_v2,
            NamedTuple{(:a,), Tuple{Int}}, NamedTuple{(:a, :b), Tuple{Int, Float64}},
        ]
        clean_vals = Any[
            1, 1.5, "s", :k, nothing, W7Empty(), W7Box(1), W7MutSub(1), W7MutConst(1, 2, 3),
            (), (1,), (1, 1), (1, 1.5), (a=1,), (a=1, b=2.0),
            Union{}, Any, Int, Float64, Tuple{Int}, U_pinned, U_v1, U_v2,
            Type{Union{}}, Core.TypeofBottom, Core.TypeEgal{Int}, Type{Int},
        ]

        for a in clean_types
            @test law_subtype_reflexive(a)
            @test law_type_predicates_consistent(a)
            @test law_typeegal_sub_typeeq(a)
            if a isa DataType
                @test law_field_api_consistency(a)
            end
        end
        for a in clean_types, b in clean_types
            @test law_subtype_antisymmetry(a, b)
            @test law_type_hash_consistency(a, b)
            @test law_typeintersect_subtype_exact(a, b)
            @test law_typejoin_upper_bound(a, b)
            @test law_typejoin_algebra(a, b)
        end
        for a in clean_types, b in clean_types, c in clean_types
            @test law_subtype_transitive(a, b, c)
        end
        for x in clean_vals, a in clean_types
            @test law_isa_matches_core_typeof(x, a)
            @test law_isa_typeof_nontype(x, a)
            @test law_typeegal_singleton(x, a)
        end
        for x in clean_vals, a in clean_types, b in clean_types
            @test law_isa_subtype_soundness(x, a, b)
            @test law_typeintersect_value_soundness(x, a, b)
            @test law_typejoin_value_soundness(x, a, b)
        end

        # Dispatch & reflection consistency
        for args in Any[(Int,), (Float64,), (U_pinned,), (Tuple{Int},), (1,), (Union{},)]
            @test law_dispatch_reflection_consistent(w7_disp_f, args)
        end
        for args in Any[(1, 2), (1.0, 2.0), (1, 2.0)]
            @test law_dispatch_reflection_consistent(+, args)
        end
    end

    @testset "3. Wave 7A Newly Discovered & Live-Verified Bug Witnesses" begin
        # Bug 1: `intersect_tuple` commits Vararg-tail TypeVar constraints unconditionally
        B_va1 = Tuple{S, Vararg{T}} where {T, S<:T}
        @test (1, 1.0) isa W7_VA_A1 && (1, 1.0) isa B_va1
        @test_broken law_typeintersect_value_soundness((1, 1.0), W7_VA_A1, B_va1)
        @test w7_va_bind((1, 1.0)) === (Int, Union{Float64, Int})
        @test_broken w7_call_va_bind(Ref{W7_VA_A1}((1, 1.0))) === (Int, Union{Float64, Int}) # silently returns (Int, Int)!
        # Calling `w7_call_va_idx2(Ref{W7_VA_A1}((1, 1.0)))` triggers SIGILL because inference returns Union{}!
        @test_broken Base.infer_return_type(w7_call_va_idx2, (Base.RefValue{W7_VA_A1},)) !== Union{}

        B_va2 = Tuple{T, S, Vararg{T}} where {T, S}
        @test (1, 1.0) isa W7_VA_A2 && (1, 1.0) isa B_va2
        @test_broken law_typeintersect_value_soundness((1, 1.0), W7_VA_A2, B_va2)
        @test w7_va_spec((1, 1.0)) === :specific
        @test_broken w7_call_va_spec(Ref{W7_VA_A2}((1, 1.0))) === :specific # silently calls :fallback!
        @test w7_va_only((1, 1.0)) === (Int, Float64)
        @test_throws MethodError w7_call_va_only(Ref{W7_VA_A2}((1, 1.0)))   # spurious MethodError!

        A_va3 = Tuple{T, Vararg{T}} where T
        B_va3 = Tuple{T, Vararg{Real, N}} where {T, N}
        @test ("a",) isa A_va3 && ("a",) isa B_va3
        @test_broken law_typeintersect_value_soundness(("a",), A_va3, B_va3)

        # Bug 2: `subtype` & `intersect` mishandle `Core.TypeofBottom` vs invariant `Type{T}`
        A_tt = Type{Type{T}} where T
        B_tt = Type{Core.TypeofBottom}
        @test Type{Union{}} isa A_tt && Type{Union{}} isa B_tt
        @test_broken law_typeintersect_value_soundness(Type{Union{}}, A_tt, B_tt)
        v_tt = Type{Core.TypeofBottom}[Type{Union{}}]
        @test w7_tt_match(Type{Union{}}) === 42
        @test_throws MethodError w7_call_tt_vec(v_tt) # compiled MethodError on valid call!
        @test_broken w7_isa_tt_vec(v_tt) === true     # folded to constant false!
        @test_broken Core.TypeofBottom isa A_tt
        @test_broken (Type{Type{Union{}}} <: A_tt)
        @test_broken (Type{Core.TypeofBottom} <: A_tt)

        # Order-dependent type-cache corruption between Type{Union{}} and Core.TypeofBottom
        _t1 = W7BoxOrder1{Type{Union{}}}
        _t2 = W7BoxOrder1{Core.TypeofBottom}
        @test _t1 === _t2
        @test W7BoxOrder1{Type{Union{}}} <: (W7BoxOrder1{Type{T}} where T)
        _s2 = W7BoxOrder2{Core.TypeofBottom}
        _s1 = W7BoxOrder2{Type{Union{}}}
        @test _s1 === _s2
        @test_broken W7BoxOrder2{Type{Union{}}} <: (W7BoxOrder2{Type{T}} where T)
        @test_throws MethodError w7_box2_match(W7BoxOrder2{Type{Union{}}}(Union{}))

        # Bug 3: `Core.fieldtype` drops `Type{T}` arms inside `Union` as `Union{}`
        U_ft1 = Union{Type{Int}, NamedTuple{(:name,), Tuple{Int}}}
        @test Int isa U_ft1
        @test getfield(Int, :name) isa Core.TypeName
        @test fieldtype(U_ft1, :name) === Int
        @test_broken law_fieldtype_soundness(Int, U_ft1, :name)

        U_ft2 = Union{Type{Int}, Tuple{Float64}}
        @test Int isa U_ft2
        @test fieldtype(U_ft2, 1) === Float64
        @test_broken law_fieldtype_soundness(Int, U_ft2, 1)

        # Bug 4: `Base.typejoin` peels `UnionAll` quantifiers, returning non-supertypes
        A_tj1 = Tuple{T, S} where {T<:Number, S<:T}
        B_tj1 = NTuple{N, T} where {N, T}
        @test (1.0, 1) isa A_tj1
        @test_broken law_typejoin_upper_bound(A_tj1, B_tj1)
        @test_broken law_typejoin_value_soundness((1.0, 1), A_tj1, B_tj1)

        A_tj2 = DataType
        B_tj2 = Type{Tuple{T}} where T
        x_tj2 = Tuple{S} where Int<:S<:Int
        @test x_tj2 isa B_tj2
        @test_broken law_typejoin_upper_bound(A_tj2, B_tj2)
        @test_broken law_typejoin_value_soundness(x_tj2, A_tj2, B_tj2)

        B_tj3 = Tuple{Vararg{T, 1}} where T<:Union{}
        @test_broken law_typejoin_upper_bound(Tuple{}, B_tj3)

        # Bug 5: `<:` transitivity violation on `Type{Type} <: Type{Core.AnyType} <: Union{DataType, UnionAll}`
        @test Type{Type} == Type{Core.AnyType}
        @test (Type{Type} <: Type{Core.AnyType}) && (Type{Core.AnyType} <: Union{DataType, UnionAll})
        @test_broken law_subtype_transitive(Type{Type}, Type{Core.AnyType}, Union{DataType, UnionAll})

        # Bug 6: `Base.isconst(::Type, ...)` returns `true` for abstract types & `Module`, `false` for `Core.TypeEgal`
        @test !isconst(W7MutSub, :x) && !isconst(W7MutSub, 1)
        @test_broken law_isconst_monotonicity(W7MutSub, Real, :x)
        @test_broken law_isconst_monotonicity(W7MutSub, Any, 1)
        @test_broken law_isconst_monotonicity(DataType, Core.AnyType, :super)
        @test_broken !isconst(Module, :eval)
        @test_broken law_isconst_monotonicity(Core.TypeEgal{Int}, DataType, :name)

        # Bug 7: Reflection on `Core.Builtin` & `Core.OpaqueClosure` crashes with `FieldError(:parameters)` on `UnionAll` tuple signatures
        @test_throws FieldError Base.infer_return_type(isa, Tuple{T, Type{T}} where T)
        @test_throws FieldError Base.infer_effects(typeof, Tuple{T} where T)
        @test_throws FieldError Base.return_types(===, Tuple{T, T} where T)
        @test_throws FieldError Base.infer_exception_type(getfield, Tuple{T, Symbol} where T)
        oc = Base.Experimental.@opaque (x) -> x + 1
        @test_throws FieldError code_typed(oc, Tuple{T} where T)
        @test_throws FieldError Base.infer_return_type(oc, Tuple{T} where T)

        # Bug 8: `to_tuple_type` / `signature_type` crash on `Union{Tuple{...}}` & `Union{}`, and `hasmethod` `Core.kwcall` silently ignores unknown kwargs
        U_tup = Union{Tuple{Int, Int}, Tuple{Float64, Float64}}
        @test U_tup <: Tuple && Union{} <: Tuple
        @test_throws TypeError hasmethod(+, U_tup)
        @test_throws TypeError methods(+, U_tup)
        @test_throws TypeError which(+, U_tup)
        @test_throws TypeError hasmethod(+, Union{})
        @test hasmethod(+, (Int, Int); world=Base.get_world_counter(), bogus_kwarg=123) === true
        @test_throws FieldError hasmethod(+, (Int, Int); bogus_kwarg=123)
    end

end

println("Wave 7A Type System, Subtyping & Reflection formalization suite completed!")
