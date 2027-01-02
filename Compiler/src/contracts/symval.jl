# This file is a part of Julia. License is MIT: https://julialang.org/license

# Symbolic value representation (`SymVal`), heap state (`HeapState`),
# SMT-LIB2 integer helpers, and generic structural combinators for tuples,
# immutable structs, and `MemoryRef`s.

struct SymVal
    kind::Symbol      # :int | :bool | :arr | :mem | :tuple | :struct | :memref | :unknown
    expr::String
    bits::Int         # bit width for :int (8, 16, 32, 64), 0 otherwise
    is_unsigned::Bool # true for UInt8/UInt16/UInt32/UInt64 (domain [0, 2^bits-1])
    const_val::Union{Nothing, Int128}
    eltype::Any       # element type for :arr/:mem/:memref; concrete DataType for :struct
    ndims::Int        # for :arr (1, 2, ...), 0 otherwise
    fields::Union{Nothing, Vector{SymVal}}
    fnames::Union{Nothing, Vector{Symbol}}
    ref_mem::String   # for :memref: SMT expr of backing Memory ID
    ref_off::String   # for :memref: SMT expr of 1-based absolute element offset in Memory
end

sym_int(expr::String, bits::Int=64, cv::Union{Nothing, Int128}=nothing; is_unsigned::Bool=false) =
    SymVal(:int, expr, bits, is_unsigned, cv, nothing, 0, nothing, nothing, "", "")
sym_bool(expr::String) = SymVal(:bool, expr, 0, false, nothing, nothing, 0, nothing, nothing, "", "")
sym_arr(expr::String, @nospecialize(elT)=Any, nd::Int=1) = SymVal(:arr, expr, 0, false, nothing, elT, nd, nothing, nothing, "", "")
sym_mem(expr::String, @nospecialize(elT)=Any) = SymVal(:mem, expr, 0, false, nothing, elT, 1, nothing, nothing, "", "")
sym_tuple(fields::Vector{SymVal}) = SymVal(:tuple, "", 0, false, nothing, nothing, 0, fields, nothing, "", "")
sym_struct(fields::Vector{SymVal}, fnames::Vector{Symbol}, @nospecialize(T)=Any) =
    SymVal(:struct, "", 0, false, nothing, T, 0, fields, fnames, "", "")
sym_memref(mem::String, off::String, @nospecialize(elT)=Any) = SymVal(:memref, "", 0, false, nothing, elT, 0, nothing, nothing, mem, off)
sym_unknown() = SymVal(:unknown, "", 0, false, nothing, nothing, 0, nothing, nothing, "", "")

# Heap state modeling Julia `Array` and `Memory` faithfully:
# - `arr_mem[a]`: backing `Memory` ID of Array `a`
# - `arr_off[a]`: 1-based starting element offset of `a.ref` inside `arr_mem[a]` (`>= 1`)
# - `arr_len[a]`: logical `length(a)` (`0 <= arr_len[a] <= mem_len(arr_mem[a]) - arr_off[a] + 1`)
# - `arr_dim[a][d]`: heap-versioned d-th dimension of Array `a` (`>= 0`)
# - `data[m][abs_off]`: element payload in Memory `m` at absolute 1-based offset `abs_off`
struct HeapState
    arr_mem::String   # (Array Int Int)
    arr_off::String   # (Array Int Int)
    arr_len::String   # (Array Int Int)
    arr_dim::String   # (Array Int (Array Int Int))
    data::String      # (Array Int (Array Int Int))
end

function int_lit(val::Int128)
    return val < 0 ? "(- $(abs(val)))" : string(val)
end

_or_expr(xs::Vector{String}) = isempty(xs) ? "false" : length(xs) == 1 ? xs[1] : "(or " * join(xs, " ") * ")"
_and_expr(xs::Vector{String}) = isempty(xs) ? "true" : length(xs) == 1 ? xs[1] : "(and " * join(xs, " ") * ")"

_wrap_fn(bits::Int) = "wrap$bits"
_uwrap_fn(bits::Int) = "uwrap$bits"
_wrap_for(bits::Int, is_unsigned::Bool) = is_unsigned ? _uwrap_fn(bits) : _wrap_fn(bits)
_u_fn(bits::Int) = "u$bits"
_s_fn(bits::Int) = "s$bits"
_shl_u_fn(bits::Int) = "bvshl_u_$bits"
_lshr_u_fn(bits::Int) = "bvlshr_u_$bits"
_ashr_u_fn(bits::Int) = "bvashr_u_$bits"

_as_signed(sv::SymVal) = sv.is_unsigned ? "($(_s_fn(sv.bits)) $(sv.expr))" : sv.expr
_as_unsigned(sv::SymVal) = sv.is_unsigned ? sv.expr : "($(_u_fn(sv.bits)) $(sv.expr))"
function _cast_signedness(expr::String, bits::Int, from_unsigned::Bool, to_unsigned::Bool)
    from_unsigned == to_unsigned && return expr
    return to_unsigned ? "($(_u_fn(bits)) $expr)" : "($(_s_fn(bits)) $expr)"
end

function _signed_bounds(bits::Int)
    half = Int128(1) << (bits - 1)
    return ("(- $half)", string(half - 1))
end

function _unsigned_bounds(bits::Int)
    return ("0", string((Int128(1) << bits) - 1))
end

function _int_type_info(@nospecialize(T))
    T === Int64  && return (64, false)
    T === UInt64 && return (64, true)
    T === Int32  && return (32, false)
    T === UInt32 && return (32, true)
    T === Int16  && return (16, false)
    T === UInt16 && return (16, true)
    T === Int8   && return (8,  false)
    T === UInt8  && return (8,  true)
    return (0, false)
end

function _max_elems_for_eltype(@nospecialize(elT))
    if isconcretetype(elT) && isbitstype(elT) && sizeof(elT) > 0
        return div(typemax(Int64), Int64(sizeof(elT)))
    end
    return typemax(Int64)
end

function _array_eltype(@nospecialize(T))
    if T <: Array || T <: GenericMemory || T <: GenericMemoryRef
        return try eltype(T) catch; Any end
    end
    return Any
end

# Generic structural equality (`===`) over SymVal trees. Returns an SMT Bool
# expression string, or `nothing` when equality cannot be decided structurally.
function _sym_eq(a::SymVal, b::SymVal)
    a.kind === b.kind || return nothing
    if a.kind === :int
        (a.bits == b.bits && a.is_unsigned == b.is_unsigned) || return nothing
        return "(= $(a.expr) $(b.expr))"
    elseif a.kind === :bool || a.kind === :arr || a.kind === :mem
        return "(= $(a.expr) $(b.expr))"
    elseif a.kind === :memref
        (!isempty(a.ref_mem) && !isempty(b.ref_mem) && !isempty(a.ref_off) && !isempty(b.ref_off)) || return nothing
        return "(and (= $(a.ref_mem) $(b.ref_mem)) (= $(a.ref_off) $(b.ref_off)))"
    elseif a.kind === :tuple
        (a.fields !== nothing && b.fields !== nothing && length(a.fields) == length(b.fields)) || return nothing
        parts = String[]
        for k in 1:length(a.fields)
            eq = _sym_eq(a.fields[k], b.fields[k])
            eq === nothing && return nothing
            push!(parts, eq)
        end
        return _and_expr(parts)
    elseif a.kind === :struct
        (a.eltype !== Any && a.eltype === b.eltype &&
         a.fields !== nothing && b.fields !== nothing &&
         length(a.fields) == length(b.fields)) || return nothing
        parts = String[]
        for k in 1:length(a.fields)
            eq = _sym_eq(a.fields[k], b.fields[k])
            eq === nothing && return nothing
            push!(parts, eq)
        end
        return _and_expr(parts)
    end
    return nothing
end

# Generic structural `ifelse(c, a, b)` over SymVal trees. Returns a `SymVal`
# (or `nothing` if incompatible).
function _sym_ite(c::String, a::SymVal, b::SymVal)
    a.kind === b.kind || return nothing
    if a.kind === :int
        (a.bits == b.bits && a.is_unsigned == b.is_unsigned) || return nothing
        return sym_int("(ite $c $(a.expr) $(b.expr))", a.bits; is_unsigned=a.is_unsigned)
    elseif a.kind === :bool
        return sym_bool("(ite $c $(a.expr) $(b.expr))")
    elseif a.kind === :arr
        nd = a.ndims == b.ndims ? a.ndims : 0
        return sym_arr("(ite $c $(a.expr) $(b.expr))", a.eltype === b.eltype ? a.eltype : Any, nd)
    elseif a.kind === :mem
        return sym_mem("(ite $c $(a.expr) $(b.expr))", a.eltype === b.eltype ? a.eltype : Any)
    elseif a.kind === :memref
        (!isempty(a.ref_mem) && !isempty(b.ref_mem) && !isempty(a.ref_off) && !isempty(b.ref_off)) || return nothing
        return sym_memref("(ite $c $(a.ref_mem) $(b.ref_mem))", "(ite $c $(a.ref_off) $(b.ref_off))",
                          a.eltype === b.eltype ? a.eltype : Any)
    elseif a.kind === :tuple
        (a.fields !== nothing && b.fields !== nothing && length(a.fields) == length(b.fields)) || return nothing
        flds = SymVal[]
        for k in 1:length(a.fields)
            fi = _sym_ite(c, a.fields[k], b.fields[k])
            push!(flds, fi === nothing ? sym_unknown() : fi)
        end
        return sym_tuple(flds)
    elseif a.kind === :struct
        (a.eltype === b.eltype && a.fields !== nothing && b.fields !== nothing &&
         a.fnames !== nothing && length(a.fields) == length(b.fields)) || return nothing
        flds = SymVal[]
        for k in 1:length(a.fields)
            fi = _sym_ite(c, a.fields[k], b.fields[k])
            push!(flds, fi === nothing ? sym_unknown() : fi)
        end
        return sym_struct(flds, a.fnames, a.eltype)
    end
    return nothing
end

# Recursively assert `cond => (dst == src)` for every modeled leaf of `dst`/`src`.
function _sym_assert_eq!(enc, cond::String, dst::SymVal, src::SymVal)
    dst.kind === src.kind || return nothing
    if dst.kind === :int
        if dst.bits == src.bits && dst.is_unsigned == src.is_unsigned
            z3_send!(enc.z3, "(assert (=> $cond (= $(dst.expr) $(src.expr))))")
        end
    elseif dst.kind === :bool || dst.kind === :arr || dst.kind === :mem
        z3_send!(enc.z3, "(assert (=> $cond (= $(dst.expr) $(src.expr))))")
    elseif dst.kind === :memref
        if !isempty(dst.ref_mem) && !isempty(src.ref_mem)
            z3_send!(enc.z3, "(assert (=> $cond (= $(dst.ref_mem) $(src.ref_mem))))")
        end
        if !isempty(dst.ref_off) && !isempty(src.ref_off)
            z3_send!(enc.z3, "(assert (=> $cond (= $(dst.ref_off) $(src.ref_off))))")
        end
    elseif (dst.kind === :tuple || dst.kind === :struct) &&
           dst.fields !== nothing && src.fields !== nothing &&
           length(dst.fields) == length(src.fields)
        for k in 1:length(dst.fields)
            _sym_assert_eq!(enc, cond, dst.fields[k], src.fields[k])
        end
    end
    return nothing
end

# Recursively bind leaf SMT variables of a loop PhiNode `psv` to incoming `vsv` (or fresh undef).
function _sym_phi_bind!(enc, mapping::Dict{String, String}, psv::SymVal,
                        vsv::Union{Nothing, SymVal}, pid::Int)
    if psv.kind === :int
        if vsv !== nothing && vsv.kind === :int && vsv.bits == psv.bits && vsv.is_unsigned == psv.is_unsigned
            mapping[psv.expr] = vsv.expr
        else
            mapping[psv.expr] = fresh_int!(enc, "undef_phi$pid", psv.bits, psv.is_unsigned)
        end
    elseif psv.kind === :bool
        mapping[psv.expr] = (vsv !== nothing && vsv.kind === :bool) ? vsv.expr : fresh_bool!(enc, "undef_phi$pid")
    elseif psv.kind === :arr || psv.kind === :mem
        mapping[psv.expr] = (vsv !== nothing && vsv.kind === psv.kind) ? vsv.expr : fresh_obj_id!(enc, "undef_phi$pid")
    elseif psv.kind === :memref
        if !isempty(psv.ref_mem)
            mapping[psv.ref_mem] = (vsv !== nothing && vsv.kind === :memref && !isempty(vsv.ref_mem)) ?
                                   vsv.ref_mem : fresh_obj_id!(enc, "undef_phim$pid")
        end
        if !isempty(psv.ref_off)
            mapping[psv.ref_off] = (vsv !== nothing && vsv.kind === :memref && !isempty(vsv.ref_off)) ?
                                   vsv.ref_off : fresh_int!(enc, "undef_phio$pid", 64)
        end
    elseif (psv.kind === :tuple || psv.kind === :struct) && psv.fields !== nothing
        has_vf = vsv !== nothing && vsv.kind === psv.kind && vsv.fields !== nothing &&
                 length(vsv.fields) == length(psv.fields)
        for k in 1:length(psv.fields)
            _sym_phi_bind!(enc, mapping, psv.fields[k], has_vf ? vsv.fields[k] : nothing, pid)
        end
    end
    return nothing
end

# Recursively collect directly reachable `:arr` and `:mem` handles from an
# immutable `SymVal` (e.g. a `SubArray` wrapping a `Vector` or a `Tuple` of `Vector`s).
# Returns `true` iff every field of `sv` is modeled (`:arr`, `:mem`, `:memref`, scalar,
# or immutable `:tuple`/`:struct`); note nested mutable element types like `Vector{Vector{Int}}`
# are still framed conservatively via `unknown_mutation` if inner containers are mutated.
function _sym_collect_objs!(arrs::Vector{SymVal}, mems::Vector{SymVal}, sv::SymVal)
    if sv.kind === :arr
        push!(arrs, sv)
        return true
    elseif sv.kind === :mem
        push!(mems, sv)
        return true
    elseif sv.kind === :memref
        !isempty(sv.ref_mem) || return false
        push!(mems, sym_mem(sv.ref_mem, sv.eltype))
        return true
    elseif sv.kind === :int || sv.kind === :bool
        return true
    elseif (sv.kind === :tuple || sv.kind === :struct) && sv.fields !== nothing
        ok = true
        for f in sv.fields
            ok &= _sym_collect_objs!(arrs, mems, f)
        end
        return ok
    end
    return false
end

# Recursively collect Int64 leaf SMT expressions from a `SymVal` (used for loop PhiNodes).
function _sym_collect_int64_exprs!(out::Vector{String}, sv::SymVal)
    if sv.kind === :int && sv.bits == 64 && !sv.is_unsigned
        push!(out, sv.expr)
    elseif sv.kind === :memref && !isempty(sv.ref_off)
        push!(out, sv.ref_off)
    elseif (sv.kind === :tuple || sv.kind === :struct) && sv.fields !== nothing
        for f in sv.fields
            _sym_collect_int64_exprs!(out, f)
        end
    end
    return nothing
end
