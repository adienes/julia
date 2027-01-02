# This file is a part of Julia. License is MIT: https://julialang.org/license

# Faithful `Memory` + `Array` + immutable-struct `IRCode` -> SMT-LIB2 encoder,
# shared by verified bodies, `@requires`/`@ensures` predicates, and `@old(...)`.

struct DeferredCallCheck
    stmt_idx::Int
    func_name::Symbol
    is_inbounds::Bool
    callee_ok::Bool
    has_unencodable_req::Bool
    reqs::Vector{Tuple{String, String}} # (desc, query)
end

mutable struct SMTEncoder
    z3::Z3Session
    ctx::VerifyContext
    ir::IRCode
    prefix::String
    counter::Int
    # Tracked Arrays: (arr_sym, arg_label_or_empty)
    arrays::Vector{Tuple{SymVal, String}}
    # Tracked Memories: (mem_sym, arg_label_or_empty)
    memories::Vector{Tuple{SymVal, String}}
    model_vars::Vector{Tuple{String, String, Int}}
    arg_vals::Vector{SymVal}
    ssa_vals::Vector{SymVal}
    bb_reach::Vector{String}
    bb_exit_heap::Vector{HeapState}
    edge_cond::Dict{Tuple{Int, Int}, String}
    entry_heap::HeapState
    loop_by_header::Dict{Int, NaturalLoop}
    back_edges::Set{Tuple{Int, Int}}
    bc_sites::Dict{Int, BoundscheckSite}
    region_of_bb::Dict{Int, Int}
    # Direct `@inbounds` memoryref bounds checks: (bc_idx, reach, mem_expr, abs_off_expr)
    direct_memref_checks::Vector{Tuple{Int, String, String, String}}
    obligations::Vector{VerificationObligation}
    # Mutations tracked for `@modifies` verification:
    resized_arrs::Vector{Tuple{String, String}}         # (arr_expr, reach)
    written_mems::Vector{Tuple{String, String, String}} # (mem_expr, reach, arr_mem_heap)
    unknown_mutation::Bool
    unknown_mutation_cond::String
    has_unmodeled::Bool
    unmodeled_reasons::Vector{String}
    cfg_unsupported::Bool
    returns::Vector{Tuple{Int, String, SymVal, HeapState}}
    arr_invs::Vector{Tuple{Int, String}}
    bc_used::Dict{Int, Int}
    deferred_calls::Vector{DeferredCallCheck}
    is_predicate::Bool
    old_heap::Union{Nothing, HeapState}
end

function assume!(enc::SMTEncoder, reach::String, fact::String)
    if reach == "true"
        z3_send!(enc.z3, "(assert $fact)")
    elseif reach != "false"
        z3_send!(enc.z3, "(assert (=> $reach $fact))")
    end
    return nothing
end

function fresh_name!(enc::SMTEncoder, base::AbstractString)
    enc.counter += 1
    buf = IOBuffer()
    for c in base
        if ('a' <= c <= 'z') || ('A' <= c <= 'Z') || ('0' <= c <= '9') || c == '_'
            write(buf, c)
        else
            write(buf, '_')
        end
    end
    return string(enc.prefix, "_", String(take!(buf)), "_", enc.counter)
end

function fresh_int!(enc::SMTEncoder, base::AbstractString, bits::Int=64, is_unsigned::Bool=false)
    nm = fresh_name!(enc, base)
    z3_send!(enc.z3, "(declare-const $nm Int)")
    if bits > 0
        lo, hi = is_unsigned ? _unsigned_bounds(bits) : _signed_bounds(bits)
        z3_send!(enc.z3, "(assert (and (>= $nm $lo) (<= $nm $hi)))")
    end
    return nm
end

function fresh_bool!(enc::SMTEncoder, base::AbstractString)
    nm = fresh_name!(enc, base)
    z3_send!(enc.z3, "(declare-const $nm Bool)")
    return nm
end

function fresh_obj_id!(enc::SMTEncoder, base::AbstractString)
    nm = fresh_name!(enc, base)
    z3_send!(enc.z3, "(declare-const $nm Int)")
    return nm
end

function fresh_arr_int!(enc::SMTEncoder, base::AbstractString)
    nm = fresh_name!(enc, base)
    z3_send!(enc.z3, "(declare-const $nm (Array Int Int))")
    return nm
end

function fresh_arr_arr_int!(enc::SMTEncoder, base::AbstractString)
    nm = fresh_name!(enc, base)
    z3_send!(enc.z3, "(declare-const $nm (Array Int (Array Int Int)))")
    return nm
end

function _assert_arr_invariants!(enc::SMTEncoder, reach::String, heap::HeapState, a::SymVal)
    ae = a.expr
    me = "(select $(heap.arr_mem) $ae)"
    oe = "(select $(heap.arr_off) $ae)"
    le = "(select $(heap.arr_len) $ae)"
    max_e = _max_elems_for_eltype(a.eltype)
    assume!(enc, reach, "(and (>= $oe 1) (>= $le 0) (<= $le $max_e) (>= (mem_len $me) 0) (<= (mem_len $me) $max_e) (>= (mem_ptr $me) 0) (<= (mem_ptr $me) 18446744073709551615) (<= (+ $oe (- $le 1)) (mem_len $me)))")
    if a.ndims == 1
        assume!(enc, reach, "(= (select (select $(heap.arr_dim) $ae) 1) $le)")
    elseif a.ndims == 2
        d1 = "(select (select $(heap.arr_dim) $ae) 1)"
        d2 = "(select (select $(heap.arr_dim) $ae) 2)"
        assume!(enc, reach, "(and (>= $d1 0) (<= $d1 9223372036854775807) (>= $d2 0) (<= $d2 9223372036854775807) (= $le (wrap64 (* $d1 $d2))))")
    elseif a.ndims >= 3
        for d in 1:a.ndims
            dd = "(select (select $(heap.arr_dim) $ae) $d)"
            assume!(enc, reach, "(and (>= $dd 0) (<= $dd 9223372036854775807))")
        end
    end
end

function _assert_mem_tbaa!(enc::SMTEncoder, reach::String, m1_expr::String, @nospecialize(elT1),
                           m2_expr::String, @nospecialize(elT2))
    # Distinct concrete element types cannot share a Memory or its pointer
    if isconcretetype(elT1) && isconcretetype(elT2) && elT1 !== elT2
        assume!(enc, reach, "(not (= $m1_expr $m2_expr))")
        assume!(enc, reach, "(not (= (mem_ptr $m1_expr) (mem_ptr $m2_expr)))")
    else
        # For same-eltype non-empty memories, `mem_ptr` is injective (`mem_ptr(m1) == mem_ptr(m2) <=> m1 == m2`)
        assume!(enc, reach, "(=> (and (> (mem_len $m1_expr) 0) (> (mem_len $m2_expr) 0)) (= (= (mem_ptr $m1_expr) (mem_ptr $m2_expr)) (= $m1_expr $m2_expr)))")
    end
end

function register_memory!(enc::SMTEncoder, m::SymVal, label::String, reach::String;
                          heap::HeapState=enc.entry_heap,
                          is_fresh::Bool=false, fresh_len_expr::String="")
    max_e = _max_elems_for_eltype(m.eltype)
    assume!(enc, reach, is_fresh ? "(mem_fresh $(m.expr))" : "(not (mem_fresh $(m.expr)))")
    assume!(enc, reach, "(and (>= (mem_len $(m.expr)) 0) (<= (mem_len $(m.expr)) $max_e) (>= (mem_ptr $(m.expr)) 0) (<= (mem_ptr $(m.expr)) 18446744073709551615))")
    for (pm, _) in enc.memories
        if is_fresh
            # Empty `Memory{T}(undef, 0)` may share a singleton empty instance! Only non-empty fresh memories are distinct.
            guard = isempty(fresh_len_expr) ? "(and $reach (> (mem_len $(m.expr)) 0))" : "(and $reach (> $fresh_len_expr 0))"
            assume!(enc, guard, "(and (not (= $(m.expr) $(pm.expr))) (not (= (mem_ptr $(m.expr)) (mem_ptr $(pm.expr)))))")
        else
            _assert_mem_tbaa!(enc, reach, m.expr, m.eltype, pm.expr, pm.eltype)
        end
    end
    for (pa, _) in enc.arrays
        pme = "(select $(heap.arr_mem) $(pa.expr))"
        if is_fresh
            guard = isempty(fresh_len_expr) ? "(and $reach (> (mem_len $(m.expr)) 0))" : "(and $reach (> $fresh_len_expr 0))"
            assume!(enc, guard, "(and (not (= $(m.expr) $pme)) (not (= (mem_ptr $(m.expr)) (mem_ptr $pme))))")
        else
            _assert_mem_tbaa!(enc, reach, m.expr, m.eltype, pme, pa.eltype)
        end
    end
    push!(enc.memories, (m, label))
    if !isempty(label) && !enc.is_predicate
        push!(enc.model_vars, ("length($label)", "(mem_len $(m.expr))", 64))
        push!(enc.model_vars, ("mem($label)", m.expr, 64))
    end
    return nothing
end

function _defer_arr_inv!(enc::SMTEncoder, idx::Int, reach::String, h::HeapState, a::SymVal)
    enc.is_predicate && return nothing
    me = "(select $(h.arr_mem) $(a.expr))"
    oe = "(select $(h.arr_off) $(a.expr))"
    le = "(select $(h.arr_len) $(a.expr))"
    max_e = _max_elems_for_eltype(a.eltype)
    push!(enc.arr_invs, (idx, "(and $reach (not (and (>= $oe 1) (>= $le 0) (<= $le $max_e) (<= (+ $oe (- $le 1)) (mem_len $me)))))"))
    return nothing
end

function register_array!(enc::SMTEncoder, a::SymVal, label::String, reach::String, heap::HeapState)
    _assert_arr_invariants!(enc, reach, heap, a)
    me = "(select $(heap.arr_mem) $(a.expr))"
    !isempty(label) && assume!(enc, reach, "(not (mem_fresh $me))")
    for (pa, _) in enc.arrays
        if isconcretetype(a.eltype) && isconcretetype(pa.eltype) && a.eltype !== pa.eltype
            assume!(enc, reach, "(not (= $(a.expr) $(pa.expr)))")
        end
        pme = "(select $(heap.arr_mem) $(pa.expr))"
        _assert_mem_tbaa!(enc, reach, me, a.eltype, pme, pa.eltype)
    end
    for (pm, _) in enc.memories
        _assert_mem_tbaa!(enc, reach, me, a.eltype, pm.expr, pm.eltype)
    end
    push!(enc.arrays, (a, label))
    if !isempty(label) && !enc.is_predicate
        push!(enc.model_vars, ("length($label)", "(select $(heap.arr_len) $(a.expr))", 64))
        push!(enc.model_vars, ("mem($label)", "(select $(heap.arr_mem) $(a.expr))", 64))
        push!(enc.model_vars, ("id($label)", a.expr, 0))
    end
    return nothing
end

function _make_arg_names(ir::IRCode, m::Union{Method, Nothing})
    nargs = length(ir.argtypes)
    names = String["arg$i" for i in 1:nargs]
    if m !== nothing
        try
            snames = Base.method_argnames(m)
            for i in 1:min(nargs, length(snames))
                nm = string(snames[i])
                if !isempty(nm) && !startswith(nm, "#")
                    names[i] = nm
                end
            end
        catch
        end
    end
    return names
end

# Re-assert array invariants and TBAA on `heap` ONLY for arrays whose metadata was
# freshly overwritten (`target_arrs === nothing` means all arrays, i.e., full havoc).
# Never re-assert on unmodified arrays, so a later framed call cannot retroactively
# discharge an earlier unchecked `setfield!(a, :size, ...)` invariant.
function _reassert_heap_invariants!(enc::SMTEncoder, reach::String, heap::HeapState,
                                    target_arrs=nothing)
    for (a, _) in enc.arrays
        if target_arrs !== nothing && !(a.expr in target_arrs)
            continue
        end
        _assert_arr_invariants!(enc, reach, heap, a)
        me = "(select $(heap.arr_mem) $(a.expr))"
        for (pa, _) in enc.arrays
            pa.expr == a.expr && continue
            _assert_mem_tbaa!(enc, reach, me, a.eltype, "(select $(heap.arr_mem) $(pa.expr))", pa.eltype)
        end
        for (pm, _) in enc.memories
            _assert_mem_tbaa!(enc, reach, me, a.eltype, pm.expr, pm.eltype)
        end
    end
    return nothing
end

function _frame_unmodified_heap!(enc::SMTEncoder, reach::String,
                                 pre_heap::HeapState, post_heap::HeapState,
                                 mod_arr_exprs, mod_mem_exprs;
                                 frame_arrs::Bool=true, frame_mems::Bool=true)
    if frame_arrs
        for (a, _) in enc.arrays
            neq_arr = _and_expr(["(not (= $(a.expr) $ma))" for ma in mod_arr_exprs])
            assume!(enc, "(and $reach $neq_arr)",
                    "(and (= (select $(post_heap.arr_mem) $(a.expr)) (select $(pre_heap.arr_mem) $(a.expr))) (= (select $(post_heap.arr_off) $(a.expr)) (select $(pre_heap.arr_off) $(a.expr))) (= (select $(post_heap.arr_len) $(a.expr)) (select $(pre_heap.arr_len) $(a.expr))) (= (select $(post_heap.arr_dim) $(a.expr)) (select $(pre_heap.arr_dim) $(a.expr))))")
        end
    end
    if frame_mems
        for (a, _) in enc.arrays
            a_mem = "(select $(pre_heap.arr_mem) $(a.expr))"
            neq_mem = _and_expr(["(not (= $a_mem $mm))" for mm in mod_mem_exprs])
            assume!(enc, "(and $reach $neq_mem)",
                    "(= (select $(post_heap.data) $a_mem) (select $(pre_heap.data) $a_mem))")
        end
        for (m, _) in enc.memories
            neq_mem = _and_expr(["(not (= $(m.expr) $mm))" for mm in mod_mem_exprs])
            assume!(enc, "(and $reach $neq_mem)",
                    "(= (select $(post_heap.data) $(m.expr)) (select $(pre_heap.data) $(m.expr)))")
        end
    end
    return nothing
end

function _make_sym!(enc::SMTEncoder, @nospecialize(T), label::String;
                    register_heap::Union{Nothing, HeapState}=nothing, depth::Int=0)
    WT = widenconst(T)
    reg = register_heap !== nothing
    if WT === Bool
        nm = fresh_bool!(enc, label)
        reg && !enc.is_predicate && push!(enc.model_vars, (label, nm, 0))
        return sym_bool(nm)
    end
    bits, is_u = _int_type_info(WT)
    if bits > 0
        nm = fresh_int!(enc, label, bits, is_u)
        reg && !enc.is_predicate && push!(enc.model_vars, (label, nm, bits))
        return sym_int(nm, bits; is_unsigned=is_u)
    end
    if WT isa DataType && WT <: Array
        nm = fresh_obj_id!(enc, label)
        a = sym_arr(nm, _array_eltype(WT), try ndims(WT) catch; 1 end)
        reg && register_array!(enc, a, label, "true", register_heap::HeapState)
        return a
    end
    if WT isa DataType && WT <: GenericMemory
        nm = fresh_obj_id!(enc, label)
        m = sym_mem(nm, _array_eltype(WT))
        reg && register_memory!(enc, m, label, "true"; heap=register_heap::HeapState)
        return m
    end
    if WT isa DataType && WT <: GenericMemoryRef
        elT = _array_eltype(WT)
        nm = fresh_obj_id!(enc, "$(label)_mem")
        off = fresh_int!(enc, "$(label)_off", 64)
        if reg
            register_memory!(enc, sym_mem(nm, elT), "$(label)_mem", "true"; heap=register_heap::HeapState)
            assume!(enc, "true", "(and (>= $off 1) (<= $off (+ (mem_len $nm) 1)))")
            !enc.is_predicate && push!(enc.model_vars, ("offset($label)", off, 64))
        end
        return sym_memref(nm, off, elT)
    end
    depth >= 3 && return sym_unknown()
    if WT isa DataType && WT <: Tuple && isconcretetype(WT) && length(WT.parameters) <= 8
        flds = SymVal[_make_sym!(enc, WT.parameters[k], "$(label)[$k]";
                                 register_heap=register_heap, depth=depth + 1) for k in 1:length(WT.parameters)]
        return sym_tuple(flds)
    end
    if WT isa DataType && isconcretetype(WT) && !ismutabletype(WT) && fieldcount(WT) > 0 && fieldcount(WT) <= 8
        fnames = Symbol[fieldname(WT, k) for k in 1:fieldcount(WT)]
        flds = SymVal[_make_sym!(enc, fieldtype(WT, k), "$(label).$(fnames[k])";
                                 register_heap=register_heap, depth=depth + 1) for k in 1:fieldcount(WT)]
        return sym_struct(flds, fnames, WT)
    end
    return sym_unknown()
end

_fresh_for_stmt!(enc::SMTEncoder, @nospecialize(T), base::String) =
    _make_sym!(enc, T, base)

function _const_sym(@nospecialize(v), depth::Int=0)
    v isa Bool && return sym_bool(v ? "true" : "false")
    bits, is_u = _int_type_info(typeof(v))
    bits > 0 && return sym_int(int_lit(Int128(v)), bits, Int128(v); is_unsigned=is_u)
    (depth >= 3 || v isa Symbol || v isa Expr || v isa Type || v isa Module) && return sym_unknown()
    T = typeof(v)
    (T isa DataType && isconcretetype(T) && !ismutabletype(T) && (v isa Tuple || fieldcount(T) > 0) && fieldcount(T) <= 8) || return sym_unknown()
    flds = SymVal[isdefined(v, k) ? _const_sym(getfield(v, k), depth + 1) : sym_unknown() for k in 1:fieldcount(T)]
    return v isa Tuple ? sym_tuple(flds) : sym_struct(flds, Symbol[fieldname(T, k) for k in 1:fieldcount(T)], T)
end

function _resolve_val(enc::SMTEncoder, val)
    if val isa SSAValue
        id = val.id
        if 1 <= id <= length(enc.ssa_vals)
            sv = enc.ssa_vals[id]
            sv.kind !== :unknown && return sv
        end
        return sym_unknown()
    elseif val isa Argument
        n = val.n
        1 <= n <= length(enc.arg_vals) && return enc.arg_vals[n]
        return sym_unknown()
    elseif val isa QuoteNode
        return _const_sym(val.value)
    elseif val isa PiNode
        return _resolve_val(enc, val.val)
    elseif val isa GlobalRef
        isdefined(val.mod, val.name) && return _const_sym(getfield(val.mod, val.name))
        return sym_unknown()
    elseif !(val isa Expr)
        return _const_sym(val)
    end
    return sym_unknown()
end

function _is_unchecked_bc_ssa(enc::SMTEncoder, val)
    val isa SSAValue || return false
    st = enc.ir.stmts.stmt[val.id]
    return Meta.isexpr(st, :boundscheck) && !isempty(st.args) && st.args[1] === false && !haskey(enc.bc_sites, val.id)
end

function _havoc_all_heap!(enc::SMTEncoder, idx::Int, reach::String)
    nam = fresh_arr_int!(enc, "ham$idx")
    nao = fresh_arr_int!(enc, "hao$idx")
    nal = fresh_arr_int!(enc, "hal$idx")
    nad = fresh_arr_arr_int!(enc, "had$idx")
    nd  = fresh_arr_arr_int!(enc, "hdata$idx")
    h = HeapState(nam, nao, nal, nad, nd)
    _reassert_heap_invariants!(enc, reach, h)
    enc.unknown_mutation = true
    enc.unknown_mutation_cond = "(or $(enc.unknown_mutation_cond) $reach)"
    return h
end

function _encode_builtin_or_intrinsic(enc::SMTEncoder, @nospecialize(callee), raw_args,
                                      svs::Vector{SymVal}, idx::Int, heap::HeapState,
                                      reach::String, allow_mutate::Bool)
    new_heap = heap
    throw_cond = "false"
    res_t = try widenconst(enc.ir.stmts.type[idx]) catch; Any end

    # Core.getfield (2-arg or 3-arg)
    if callee === Core.getfield && length(raw_args) >= 2
        obj = svs[1]
        fld = raw_args[2]
        fld = fld isa QuoteNode ? fld.value : fld
        if obj.kind === :arr
            if fld === :size
                nd = obj.ndims
                if nd == 1
                    return sym_tuple(SymVal[sym_int("(select $(heap.arr_len) $(obj.expr))", 64)]), new_heap, throw_cond
                elseif nd >= 2
                    flds = SymVal[sym_int("(select (select $(heap.arr_dim) $(obj.expr)) $d)", 64) for d in 1:nd]
                    return sym_tuple(flds), new_heap, throw_cond
                end
            elseif fld === :ref
                return sym_memref("(select $(heap.arr_mem) $(obj.expr))",
                                  "(select $(heap.arr_off) $(obj.expr))", obj.eltype), new_heap, throw_cond
            end
        elseif obj.kind === :mem
            if fld === :length
                return sym_int("(mem_len $(obj.expr))", 64), new_heap, throw_cond
            elseif fld === :ptr
                return sym_int("(mem_ptr $(obj.expr))", 64; is_unsigned=true), new_heap, throw_cond
            end
        elseif obj.kind === :memref
            if fld === :mem && !isempty(obj.ref_mem)
                return sym_mem(obj.ref_mem, obj.eltype), new_heap, throw_cond
            end
            # `ptr_or_offset` is a raw byte/pointer offset (NOT the 1-based element offset!) -> fresh unconstrained
            return _fresh_for_stmt!(enc, res_t, "mrf$idx"), new_heap, throw_cond
        elseif obj.kind === :struct && obj.fields !== nothing
            if fld isa Integer && 1 <= fld <= length(obj.fields)
                return obj.fields[fld], new_heap, throw_cond
            elseif fld isa Symbol && obj.fnames !== nothing
                fi = findfirst(==(fld), obj.fnames)
                fi !== nothing && return obj.fields[fi], new_heap, throw_cond
            end
        end
        return _fresh_for_stmt!(enc, res_t, "gf$idx"), new_heap, throw_cond
    end

    # Core.setfield!
    if callee === Core.setfield! && length(raw_args) >= 3 && allow_mutate
        obj = svs[1]
        fld = raw_args[2]
        fld = fld isa QuoteNode ? fld.value : fld
        val = svs[3]
        if obj.kind === :arr && fld === :size
            nl = fresh_arr_int!(enc, "len$idx")
            ndm = fresh_arr_arr_int!(enc, "dim$idx")
            if val.kind === :struct && val.eltype === Tuple && val.fields !== nothing && !isempty(val.fields) && all(f -> f.kind === :int && f.bits == 64 && !f.is_unsigned, val.fields)
                k = length(val.fields)
                new_len = k == 1 ? val.fields[1].expr :
                          k == 2 ? "(wrap64 (* $(val.fields[1].expr) $(val.fields[2].expr)))" :
                                   fresh_int!(enc, "setlen$idx", 64)
                z3_send!(enc.z3, "(assert (= $nl (store $(heap.arr_len) $(obj.expr) $new_len)))")
                cur_d = "(select $(heap.arr_dim) $(obj.expr))"
                for d in 1:k
                    cur_d = "(store $cur_d $d $(val.fields[d].expr))"
                end
                z3_send!(enc.z3, "(assert (= $ndm (store $(heap.arr_dim) $(obj.expr) $cur_d)))")
            else
                fl = fresh_int!(enc, "setlen$idx", 64)
                z3_send!(enc.z3, "(assert (= $nl (store $(heap.arr_len) $(obj.expr) $fl)))")
            end
            push!(enc.resized_arrs, (obj.expr, reach))
            new_heap = HeapState(heap.arr_mem, heap.arr_off, nl, ndm, heap.data)
            _defer_arr_inv!(enc, idx, reach, new_heap, obj)
            return val, new_heap, throw_cond
        elseif obj.kind === :arr && fld === :ref && val.kind === :memref && !isempty(val.ref_mem)
            nam = fresh_arr_int!(enc, "am$idx")
            nao = fresh_arr_int!(enc, "ao$idx")
            z3_send!(enc.z3, "(assert (= $nam (store $(heap.arr_mem) $(obj.expr) $(val.ref_mem))))")
            z3_send!(enc.z3, "(assert (= $nao (store $(heap.arr_off) $(obj.expr) $(val.ref_off))))")
            push!(enc.resized_arrs, (obj.expr, reach))
            new_heap = HeapState(nam, nao, heap.arr_len, heap.arr_dim, heap.data)
            _defer_arr_inv!(enc, idx, reach, new_heap, obj)
            return val, new_heap, throw_cond
        else
            new_heap = _havoc_all_heap!(enc, idx, reach)
            return val, new_heap, throw_cond
        end
    end

    # Core.tuple
    if callee === Core.tuple
        return sym_tuple(svs), new_heap, throw_cond
    end

    # Core.memorynew(Memory{T}, n)
    if callee === Core.memorynew && length(raw_args) >= 2
        n_sv = svs[2]
        nm = fresh_obj_id!(enc, "mem$idx")
        elT = _array_eltype(res_t)
        m = sym_mem(nm, elT)
        if n_sv.kind === :int && n_sv.bits == 64 && !n_sv.is_unsigned
            throw_cond = "(or (< $(n_sv.expr) 0) (> $(n_sv.expr) $(_max_elems_for_eltype(elT))))"
            post_reach = "(and $reach (not $throw_cond))"
            assume!(enc, post_reach, "(= (mem_len $nm) $(n_sv.expr))")
            register_memory!(enc, m, "", post_reach; heap=heap, is_fresh=true, fresh_len_expr=n_sv.expr)
        else
            register_memory!(enc, m, "", reach; heap=heap, is_fresh=true)
        end
        return m, new_heap, throw_cond
    end

    # Core.memoryrefnew
    if callee === Core.memoryrefnew && length(raw_args) >= 1
        base = svs[1]
        if length(raw_args) == 1 && base.kind === :mem
            return sym_memref(base.expr, "1", base.eltype), new_heap, throw_cond
        elseif length(raw_args) >= 2
            idx_sv = svs[2]
            mem_e = base.kind === :memref ? base.ref_mem : (base.kind === :mem ? base.expr : "")
            base_off = base.kind === :memref ? base.ref_off : "1"
            if !isempty(mem_e) && idx_sv.kind === :int && idx_sv.bits == 64 && !idx_sv.is_unsigned
                abs_off = base_off == "1" ? idx_sv.expr :
                          "(+ $base_off (- $(idx_sv.expr) 1))"
                if length(raw_args) >= 3
                    if raw_args[3] === true
                        # `memoryrefnew(ref, i, true)` checks against backing Memory capacity (`mem_len`), NOT `Array` length!
                        throw_cond = "(not (< (u64 (wrap64 (- $abs_off 1))) (u64 (mem_len $mem_e))))"
                    elseif !enc.is_predicate && _is_unchecked_bc_ssa(enc, raw_args[3])
                        push!(enc.direct_memref_checks, ((raw_args[3]::SSAValue).id, reach, mem_e, abs_off))
                    end
                end
                return sym_memref(mem_e, abs_off, base.eltype), new_heap, throw_cond
            end
        end
        return sym_unknown(), new_heap, throw_cond
    end

    # Core.memoryrefoffset
    if callee === Core.memoryrefoffset && length(raw_args) >= 1
        ref = svs[1]
        if ref.kind === :memref && !isempty(ref.ref_off)
            return sym_int(ref.ref_off, 64), new_heap, throw_cond
        end
        return _fresh_for_stmt!(enc, res_t, "mroff$idx"), new_heap, throw_cond
    end

    # Core.memoryrefget (all fixed-width signed/unsigned integers and Bool)
    if callee === Core.memoryrefget && length(raw_args) >= 1
        ref = svs[1]
        if length(raw_args) >= 3 && !enc.is_predicate && _is_unchecked_bc_ssa(enc, raw_args[3]) &&
           ref.kind === :memref && !isempty(ref.ref_mem)
            push!(enc.direct_memref_checks, ((raw_args[3]::SSAValue).id, reach, ref.ref_mem, ref.ref_off))
        end
        if ref.kind === :memref && !isempty(ref.ref_mem)
            bits, is_u = _int_type_info(res_t)
            el_bits, el_u = _int_type_info(ref.eltype)
            if bits > 0 && el_bits == bits && el_u == is_u
                rv = fresh_int!(enc, "mrget$idx", bits, is_u)
                assume!(enc, reach, "(= $rv (select (select $(heap.data) $(ref.ref_mem)) $(ref.ref_off)))")
                return sym_int(rv, bits; is_unsigned=is_u), new_heap, throw_cond
            elseif res_t === Bool && ref.eltype === Bool
                rv = fresh_bool!(enc, "mrget$idx")
                assume!(enc, reach, "(= $rv (= (select (select $(heap.data) $(ref.ref_mem)) $(ref.ref_off)) 1))")
                return sym_bool(rv), new_heap, throw_cond
            end
        end
        return _fresh_for_stmt!(enc, res_t, "mrget$idx"), new_heap, throw_cond
    end

    # Core.memoryrefset! (all fixed-width signed/unsigned integers and Bool)
    if callee === Core.memoryrefset! && length(raw_args) >= 2 && allow_mutate
        ref = svs[1]
        val = svs[2]
        if length(raw_args) >= 4 && !enc.is_predicate && _is_unchecked_bc_ssa(enc, raw_args[4]) &&
           ref.kind === :memref && !isempty(ref.ref_mem)
            push!(enc.direct_memref_checks, ((raw_args[4]::SSAValue).id, reach, ref.ref_mem, ref.ref_off))
        end
        if ref.kind === :memref && !isempty(ref.ref_mem)
            nd = fresh_arr_arr_int!(enc, "data_set$idx")
            el_bits, el_u = _int_type_info(ref.eltype)
            wval = if el_bits > 0 && val.kind === :int && val.bits == el_bits
                _cast_signedness(val.expr, el_bits, val.is_unsigned, el_u)
            elseif val.kind === :bool && ref.eltype === Bool
                "(ite $(val.expr) 1 0)"
            else
                fresh_int!(enc, "wrval$idx", el_bits > 0 ? el_bits : 64, el_u)
            end
            z3_send!(enc.z3, "(assert (= $nd (store $(heap.data) $(ref.ref_mem) (store (select $(heap.data) $(ref.ref_mem)) $(ref.ref_off) $wval))))")
            push!(enc.written_mems, (ref.ref_mem, reach, heap.arr_mem))
            new_heap = HeapState(heap.arr_mem, heap.arr_off, heap.arr_len, heap.arr_dim, nd)
            return val, new_heap, throw_cond
        else
            new_heap = _havoc_all_heap!(enc, idx, reach)
            return val, new_heap, throw_cond
        end
    end

    # Core.memoryrefunset!
    if callee === Core.memoryrefunset! && length(raw_args) >= 1 && allow_mutate
        ref = svs[1]
        if length(raw_args) >= 3 && !enc.is_predicate && _is_unchecked_bc_ssa(enc, raw_args[3]) &&
           ref.kind === :memref && !isempty(ref.ref_mem)
            push!(enc.direct_memref_checks, ((raw_args[3]::SSAValue).id, reach, ref.ref_mem, ref.ref_off))
        end
        if ref.kind === :memref && !isempty(ref.ref_mem)
            nd = fresh_arr_arr_int!(enc, "data_unset$idx")
            fv = fresh_int!(enc, "unsetval$idx", 64)
            z3_send!(enc.z3, "(assert (= $nd (store $(heap.data) $(ref.ref_mem) (store (select $(heap.data) $(ref.ref_mem)) $(ref.ref_off) $fv))))")
            push!(enc.written_mems, (ref.ref_mem, reach, heap.arr_mem))
            new_heap = HeapState(heap.arr_mem, heap.arr_off, heap.arr_len, heap.arr_dim, nd)
        else
            new_heap = _havoc_all_heap!(enc, idx, reach)
        end
        return sym_unknown(), new_heap, throw_cond
    end

    # Core.ifelse (generic over scalars, arrays, memories, memrefs, tuples, immutable structs)
    if callee === Core.ifelse && length(raw_args) == 3
        c, a, b = svs[1], svs[2], svs[3]
        if c.kind === :bool
            res = _sym_ite(c.expr, a, b)
            res !== nothing && return res, new_heap, throw_cond
        end
        return _fresh_for_stmt!(enc, res_t, "ite$idx"), new_heap, throw_cond
    end

    # Core.:(===) (generic over scalars, arrays, memories, memrefs, tuples, immutable structs)
    if callee === Core.:(===) && length(raw_args) == 2
        eq = _sym_eq(svs[1], svs[2])
        eq !== nothing && return sym_bool(eq), new_heap, throw_cond
        return sym_bool(fresh_bool!(enc, "eq$idx")), new_heap, throw_cond
    end

    # Core.Intrinsics.bitcast
    if callee === Core.Intrinsics.bitcast && length(raw_args) == 2
        x = svs[2]
        dst_bits, dst_u = _int_type_info(res_t)
        if x.kind === :int && dst_bits > 0 && x.bits == dst_bits
            if x.is_unsigned == dst_u
                return sym_int(x.expr, dst_bits, x.const_val; is_unsigned=dst_u), new_heap, throw_cond
            else
                cv = x.const_val === nothing ? nothing :
                     (dst_u ? (x.const_val < 0 ? x.const_val + (Int128(1) << dst_bits) : x.const_val) :
                              (x.const_val >= (Int128(1) << (dst_bits - 1)) ? x.const_val - (Int128(1) << dst_bits) : x.const_val))
                return sym_int(_cast_signedness(x.expr, dst_bits, x.is_unsigned, dst_u), dst_bits, cv; is_unsigned=dst_u), new_heap, throw_cond
            end
        end
        return _fresh_for_stmt!(enc, res_t, "bc$idx"), new_heap, throw_cond
    end

    # Unary integer/boolean intrinsics
    if callee === Core.Intrinsics.not_int && length(raw_args) == 1
        x = svs[1]
        x.kind === :bool && return sym_bool("(not $(x.expr))"), new_heap, throw_cond
        if x.kind === :int
            dst_bits, dst_u = _int_type_info(res_t)
            dst_bits == 0 && (dst_bits = x.bits; dst_u = x.is_unsigned)
            if x.is_unsigned
                _, umax = _unsigned_bounds(x.bits)
                raw = "(- $umax $(x.expr))"
                return sym_int(_cast_signedness(raw, dst_bits, true, dst_u), dst_bits; is_unsigned=dst_u), new_heap, throw_cond
            else
                raw = "(- (- 1) $(x.expr))"
                return sym_int(_cast_signedness(raw, dst_bits, false, dst_u), dst_bits; is_unsigned=dst_u), new_heap, throw_cond
            end
        end
    elseif callee === Core.Intrinsics.neg_int && length(raw_args) == 1
        x = svs[1]
        if x.kind === :int
            dst_bits, dst_u = _int_type_info(res_t)
            dst_bits == 0 && (dst_bits = x.bits; dst_u = x.is_unsigned)
            return sym_int("($(_wrap_for(dst_bits, dst_u)) (- $(x.expr)))", dst_bits; is_unsigned=dst_u), new_heap, throw_cond
        end
    elseif (callee === Core.Intrinsics.sext_int || callee === Core.Intrinsics.zext_int || callee === Core.Intrinsics.trunc_int) && length(raw_args) == 2
        x = svs[2]
        dst_bits, dst_u = _int_type_info(res_t)
        if x.kind === :int && dst_bits > 0
            if callee === Core.Intrinsics.sext_int && dst_bits >= x.bits
                sx = _as_signed(x)
                return sym_int(_cast_signedness(sx, dst_bits, false, dst_u), dst_bits; is_unsigned=dst_u), new_heap, throw_cond
            elseif callee === Core.Intrinsics.zext_int && dst_bits > x.bits
                return sym_int(_as_unsigned(x), dst_bits; is_unsigned=dst_u), new_heap, throw_cond
            elseif callee === Core.Intrinsics.trunc_int && dst_bits < x.bits
                return sym_int("($(_wrap_for(dst_bits, dst_u)) $(x.expr))", dst_bits; is_unsigned=dst_u), new_heap, throw_cond
            elseif dst_bits == x.bits
                return sym_int(_cast_signedness(x.expr, dst_bits, x.is_unsigned, dst_u), dst_bits; is_unsigned=dst_u), new_heap, throw_cond
            end
        end
    elseif length(raw_args) == 2
        a, b = svs[1], svs[2]
        if a.kind === :bool && b.kind === :bool
            callee === Core.Intrinsics.and_int && return sym_bool("(and $(a.expr) $(b.expr))"), new_heap, throw_cond
            callee === Core.Intrinsics.or_int  && return sym_bool("(or $(a.expr) $(b.expr))"), new_heap, throw_cond
            callee === Core.Intrinsics.xor_int && return sym_bool("(xor $(a.expr) $(b.expr))"), new_heap, throw_cond
        elseif a.kind === :int && b.kind === :int
            if callee === Core.Intrinsics.lshr_int || callee === Core.Intrinsics.ashr_int || callee === Core.Intrinsics.shl_int
                bits = a.bits
                res_bits, res_u = _int_type_info(res_t)
                res_bits == 0 && (res_u = a.is_unsigned)
                wf = _wrap_for(bits, res_u)
                if b.const_val !== nothing && 0 <= b.const_val < bits
                    k = Int(b.const_val)
                    k == 0 && return sym_int(_cast_signedness(a.expr, bits, a.is_unsigned, res_u), bits; is_unsigned=res_u), new_heap, throw_cond
                    pow2 = string(Int128(1) << k)
                    if callee === Core.Intrinsics.lshr_int
                        return sym_int("(div $(_as_unsigned(a)) $pow2)", bits; is_unsigned=res_u), new_heap, throw_cond
                    elseif callee === Core.Intrinsics.ashr_int
                        return sym_int(_cast_signedness("(div $(_as_signed(a)) $pow2)", bits, false, res_u), bits; is_unsigned=res_u), new_heap, throw_cond
                    else
                        return sym_int("($wf (* $(a.expr) $pow2))", bits; is_unsigned=res_u), new_heap, throw_cond
                    end
                else
                    if callee === Core.Intrinsics.lshr_int
                        return sym_int("($wf ($(_lshr_u_fn(bits)) $(_as_unsigned(a)) $(_as_unsigned(b))))", bits; is_unsigned=res_u), new_heap, throw_cond
                    elseif callee === Core.Intrinsics.ashr_int
                        return sym_int("($wf ($(_ashr_u_fn(bits)) $(_as_signed(a)) $(_as_unsigned(b))))", bits; is_unsigned=res_u), new_heap, throw_cond
                    else
                        return sym_int("($wf ($(_shl_u_fn(bits)) $(_as_unsigned(a)) $(_as_unsigned(b))))", bits; is_unsigned=res_u), new_heap, throw_cond
                    end
                end
            end
            if a.bits == b.bits
                bits = a.bits
                res_bits, res_u = _int_type_info(res_t)
                res_bits == 0 && (res_u = a.is_unsigned)
                wf = _wrap_for(bits, res_u)
                swf = _wrap_fn(bits)
                uwf = _uwrap_fn(bits)
                sa, sb = _as_signed(a), _as_signed(b)
                ua, ub = _as_unsigned(a), _as_unsigned(b)
                lo_b, hi_b = _signed_bounds(bits)
                callee === Core.Intrinsics.add_int && return sym_int("($wf (+ $(a.expr) $(b.expr)))", bits; is_unsigned=res_u), new_heap, throw_cond
                callee === Core.Intrinsics.sub_int && return sym_int("($wf (- $(a.expr) $(b.expr)))", bits; is_unsigned=res_u), new_heap, throw_cond
                callee === Core.Intrinsics.mul_int && return sym_int("($wf (* $(a.expr) $(b.expr)))", bits; is_unsigned=res_u), new_heap, throw_cond
                callee === Core.Intrinsics.slt_int && return sym_bool("(< $sa $sb)"), new_heap, throw_cond
                callee === Core.Intrinsics.sle_int && return sym_bool("(<= $sa $sb)"), new_heap, throw_cond
                callee === Core.Intrinsics.ult_int && return sym_bool("(< $ua $ub)"), new_heap, throw_cond
                callee === Core.Intrinsics.ule_int && return sym_bool("(<= $ua $ub)"), new_heap, throw_cond
                callee === Core.Intrinsics.sdiv_int && return sym_int("($wf (sdiv_t $sa $sb))", bits; is_unsigned=res_u), new_heap, throw_cond
                callee === Core.Intrinsics.srem_int && return sym_int(_cast_signedness("(- $sa (* $sb (sdiv_t $sa $sb)))", bits, false, res_u), bits; is_unsigned=res_u), new_heap, throw_cond
                callee === Core.Intrinsics.udiv_int && return sym_int("($wf (div $ua $ub))", bits; is_unsigned=res_u), new_heap, throw_cond
                callee === Core.Intrinsics.urem_int && return sym_int("($wf (mod $ua $ub))", bits; is_unsigned=res_u), new_heap, throw_cond
                if callee === Core.Intrinsics.and_int
                    if b.const_val !== nothing && b.const_val > 0 && (b.const_val & (b.const_val + 1)) == 0
                        raw = "(mod $ua $(b.const_val + 1))"
                        return sym_int(res_u ? raw : "($swf $raw)", bits; is_unsigned=res_u), new_heap, throw_cond
                    end
                    return sym_int("($wf (bvand_u $ua $ub))", bits; is_unsigned=res_u), new_heap, throw_cond
                elseif callee === Core.Intrinsics.or_int
                    return sym_int("($wf (bvor_u $ua $ub))", bits; is_unsigned=res_u), new_heap, throw_cond
                elseif callee === Core.Intrinsics.xor_int
                    return sym_int("($wf (bvxor_u $ua $ub))", bits; is_unsigned=res_u), new_heap, throw_cond
                elseif callee === Core.Intrinsics.checked_sdiv_int
                    throw_cond = "(or (= $sb 0) (and (= $sa $lo_b) (= $sb (- 1))))"
                    return sym_int("(sdiv_t $sa $sb)", bits; is_unsigned=false), new_heap, throw_cond
                elseif callee === Core.Intrinsics.checked_srem_int
                    throw_cond = "(= $sb 0)"
                    return sym_int("(- $sa (* $sb (sdiv_t $sa $sb)))", bits; is_unsigned=false), new_heap, throw_cond
                elseif callee === Core.Intrinsics.checked_udiv_int
                    throw_cond = "(= $ub 0)"
                    return sym_int("($wf (div $ua $ub))", bits; is_unsigned=res_u), new_heap, throw_cond
                elseif callee === Core.Intrinsics.checked_urem_int
                    throw_cond = "(= $ub 0)"
                    return sym_int("($wf (mod $ua $ub))", bits; is_unsigned=res_u), new_heap, throw_cond
                elseif callee === Core.Intrinsics.checked_sadd_int
                    raw = "(+ $sa $sb)"
                    ovf = "(or (< $raw $lo_b) (> $raw $hi_b))"
                    return sym_tuple(SymVal[sym_int("($swf $raw)", bits; is_unsigned=false), sym_bool(ovf)]), new_heap, throw_cond
                elseif callee === Core.Intrinsics.checked_ssub_int
                    raw = "(- $sa $sb)"
                    ovf = "(or (< $raw $lo_b) (> $raw $hi_b))"
                    return sym_tuple(SymVal[sym_int("($swf $raw)", bits; is_unsigned=false), sym_bool(ovf)]), new_heap, throw_cond
                elseif callee === Core.Intrinsics.checked_smul_int
                    raw = "(* $sa $sb)"
                    ovf = "(or (< $raw $lo_b) (> $raw $hi_b))"
                    return sym_tuple(SymVal[sym_int("($swf $raw)", bits; is_unsigned=false), sym_bool(ovf)]), new_heap, throw_cond
                elseif callee === Core.Intrinsics.checked_uadd_int
                    _, maxu = _unsigned_bounds(bits)
                    raw = "(+ $ua $ub)"
                    ovf = "(> $raw $maxu)"
                    return sym_tuple(SymVal[sym_int("($uwf $raw)", bits; is_unsigned=true), sym_bool(ovf)]), new_heap, throw_cond
                elseif callee === Core.Intrinsics.checked_usub_int
                    raw = "(- $ua $ub)"
                    ovf = "(< $raw 0)"
                    return sym_tuple(SymVal[sym_int("($uwf $raw)", bits; is_unsigned=true), sym_bool(ovf)]), new_heap, throw_cond
                elseif callee === Core.Intrinsics.checked_umul_int
                    _, maxu = _unsigned_bounds(bits)
                    raw = "(* $ua $ub)"
                    ovf = "(> $raw $maxu)"
                    return sym_tuple(SymVal[sym_int("($uwf $raw)", bits; is_unsigned=true), sym_bool(ovf)]), new_heap, throw_cond
                end
            end
        end
    end

    # Default-to-havoc for any unmodeled builtin/intrinsic that is NOT IR_FLAG_EFFECT_FREE
    is_ef = has_flag(enc.ir.stmts.flag[idx], IR_FLAG_EFFECT_FREE)
    if allow_mutate && !is_ef
        new_heap = _havoc_all_heap!(enc, idx, reach)
    end
    if callee isa Core.IntrinsicFunction || !is_ef
        enc.has_unmodeled = true
        push!(enc.unmodeled_reasons, string("unmodeled op ", callee))
    end
    return _fresh_for_stmt!(enc, res_t, "op$idx"), new_heap, throw_cond
end

# ----------------------------------------------------------------------------
# Inline predicate & `@old` sub-IR encoding (reuses the same `SMTEncoder`)
# ----------------------------------------------------------------------------

function _encode_sub_ir(enc::SMTEncoder, sub_fn, sub_argtypes::Tuple,
                        bound_args::Vector{SymVal},
                        pre_heap::HeapState, post_heap::HeapState)
    irs = try
        _get_ircode(sub_fn, sub_argtypes; world=enc.ctx.world)
    catch
        Any[]
    end
    if length(irs) != 1 || !(irs[1].first isa IRCode)
        return nothing, "sub-IR inference did not return a unique IRCode"
    end
    sub_ir = irs[1].first::IRCode
    sub_pfx = fresh_name!(enc, "pred")
    nbb = length(sub_ir.cfg.blocks)
    loops, irred, has_catch, back_edges = _analyze_cfg(sub_ir)
    if has_catch || !isempty(irred)
        return nothing, "predicate contains try/catch or irreducible CFG"
    end
    bc_sites, region_of_bb = _find_boundscheck_sites(sub_ir)

    p_args = SymVal[sym_unknown()]
    append!(p_args, bound_args)
    while length(p_args) < length(sub_ir.argtypes)
        push!(p_args, sym_unknown())
    end

    sub = SMTEncoder(
        enc.z3, enc.ctx, sub_ir, sub_pfx, 0,
        copy(enc.arrays), copy(enc.memories), Tuple{String, String, Int}[],
        p_args, SymVal[sym_unknown() for _ in 1:length(sub_ir.stmts)],
        fill("false", nbb), fill(post_heap, nbb),
        Dict{Tuple{Int, Int}, String}(),
        post_heap, Dict(l.header => l for l in loops), back_edges,
        bc_sites, region_of_bb, Tuple{Int, String, String, String}[],
        VerificationObligation[],
        Tuple{String, String}[], Tuple{String, String, String}[], false, "false",
        false, String[], false, Tuple{Int, String, SymVal, HeapState}[],
        Tuple{Int, String}[], Dict{Int, Int}(),
        DeferredCallCheck[],
        true, pre_heap
    )
    _encode_cfg!(sub)
    if sub.cfg_unsupported
        return nothing, "unsupported CFG in predicate"
    end
    if sub.has_unmodeled
        enc.has_unmodeled = true
        append!(enc.unmodeled_reasons, sub.unmodeled_reasons)
    end
    return sub, ""
end

function _encode_predicate_clause(enc::SMTEncoder, pred_fn, pred_argtypes::Tuple,
                                  bound_args::Vector{SymVal},
                                  pre_heap::HeapState, post_heap::HeapState)
    sub, err = _encode_sub_ir(enc, pred_fn, pred_argtypes, bound_args, pre_heap, post_heap)
    sub === nothing && return nothing, err
    isempty(sub.returns) && return nothing, "predicate has no reachable normal return"
    parts = String[]
    for (_, rcond, rval, _) in sub.returns
        if rval.kind === :bool
            push!(parts, "(and $rcond $(rval.expr))")
        else
            return nothing, "predicate return value is not statically a Bool"
        end
    end
    expr = length(parts) == 1 ? parts[1] : "(or " * join(parts, " ") * ")"
    return expr, ""
end

function _encode_old_call_value(enc::SMTEncoder, old_fn, old_argtypes::Tuple,
                                bound_args::Vector{SymVal}, pre_heap::HeapState,
                                @nospecialize(res_t), idx::Int)
    sub, _ = _encode_sub_ir(enc, old_fn, old_argtypes, bound_args, pre_heap, pre_heap)
    if sub === nothing || isempty(sub.returns)
        return _fresh_for_stmt!(enc, res_t, "old$idx"), "false"
    end
    r_sv = _fresh_for_stmt!(enc, res_t, "old$idx")
    any_ret = String[]
    for (_, rcond, rval, _) in sub.returns
        push!(any_ret, rcond)
        _sym_assert_eq!(enc, rcond, r_sv, rval)
    end
    throw_cond = "(not $(_or_expr(any_ret)))"
    return r_sv, throw_cond
end

# ----------------------------------------------------------------------------
# Heap merging, PhiNode merging, block statement encoding & `:invoke` encoding
# ----------------------------------------------------------------------------

function _merge_heap_field!(enc::SMTEncoder, preds::Vector{Int}, bb::Int,
                            getter::Function, fresh_fn::Function, pfx::String)
    v0 = getter(enc.bb_exit_heap[preds[1]])
    all(p -> getter(enc.bb_exit_heap[p]) == v0, preds) && return v0
    nv = fresh_fn(enc, "$(pfx)_b$bb")
    for p in preds
        ec = get(enc.edge_cond, (p, bb), "false")
        ec == "false" && continue
        z3_send!(enc.z3, "(assert (=> $ec (= $nv $(getter(enc.bb_exit_heap[p])))))")
    end
    return nv
end

function _merge_heaps!(enc::SMTEncoder, preds::Vector{Int}, bb::Int)
    isempty(preds) && return enc.entry_heap
    return HeapState(
        _merge_heap_field!(enc, preds, bb, h -> h.arr_mem, fresh_arr_int!, "mam"),
        _merge_heap_field!(enc, preds, bb, h -> h.arr_off, fresh_arr_int!, "mao"),
        _merge_heap_field!(enc, preds, bb, h -> h.arr_len, fresh_arr_int!, "mal"),
        _merge_heap_field!(enc, preds, bb, h -> h.arr_dim, fresh_arr_arr_int!, "mad"),
        _merge_heap_field!(enc, preds, bb, h -> h.data, fresh_arr_arr_int!, "mdata"),
    )
end

function _merge_phis!(enc::SMTEncoder, bb_idx::Int, active_preds::Vector{Int})
    bb = enc.ir.cfg.blocks[bb_idx]
    for idx in bb.stmts
        st = enc.ir.stmts.stmt[idx]
        st isa PhiNode || continue
        res_t = try widenconst(enc.ir.stmts.type[idx]) catch; Any end
        sv = _fresh_for_stmt!(enc, res_t, "phi$idx")
        enc.ssa_vals[idx] = sv
        for p in active_preds
            ec = get(enc.edge_cond, (p, bb_idx), "false")
            ec == "false" && continue
            pos = findfirst(==(p), st.edges)
            if pos !== nothing && isassigned(st.values, pos)
                val_sv = _resolve_val(enc, st.values[pos])
                _sym_assert_eq!(enc, ec, sv, val_sv)
            end
        end
    end
end

function _encode_block_stmts!(enc::SMTEncoder, bb_idx::Int, reach::String, heap::HeapState)
    bb = enc.ir.cfg.blocks[bb_idx]
    threw = "false"
    cur_heap = heap
    in_unchecked_bc = haskey(enc.region_of_bb, bb_idx)

    for idx in bb.stmts
        st = enc.ir.stmts.stmt[idx]
        st isa PhiNode && continue
        st isa GotoNode && continue
        st isa GotoIfNot && continue
        if st isa ReturnNode
            if isdefined(st, :val)
                rv = _resolve_val(enc, st.val)
                r_active = threw == "false" ? reach : "(and $reach (not $threw))"
                push!(enc.returns, (bb_idx, r_active, rv, cur_heap))
            else
                threw = "true"
            end
            continue
        end
        if st isa EnterNode
            enc.cfg_unsupported = true
            continue
        end
        if st isa PiNode
            enc.ssa_vals[idx] = _resolve_val(enc, st.val)
            continue
        end
        if st isa SSAValue || st isa Argument || st isa QuoteNode || st isa Bool || st isa Integer
            enc.ssa_vals[idx] = _resolve_val(enc, st)
            continue
        end

        stmt_reach = threw == "false" ? reach : "(and $reach (not $threw))"
        res_t = try widenconst(enc.ir.stmts.type[idx]) catch; Any end

        if Meta.isexpr(st, :boundscheck)
            is_checked = isempty(st.args) ? true : (st.args[1] === true)
            enc.ssa_vals[idx] = sym_bool(haskey(enc.bc_sites, idx) ? "true" : (is_checked ? "true" : "false"))
            continue
        end

        if Meta.isexpr(st, :new) && !isempty(st.args)
            if res_t isa DataType && res_t <: Array && length(st.args) >= 3
                ref_sv = _resolve_val(enc, st.args[2])
                sz_sv = _resolve_val(enc, st.args[3])
                nm = fresh_obj_id!(enc, "arr$idx")
                elT = _array_eltype(res_t)
                nd = try ndims(res_t) catch; 1 end
                arr = sym_arr(nm, elT, nd)
                nam = fresh_arr_int!(enc, "am_new$idx")
                nao = fresh_arr_int!(enc, "ao_new$idx")
                nal = fresh_arr_int!(enc, "al_new$idx")
                nad = fresh_arr_arr_int!(enc, "ad_new$idx")
                mem_e = (ref_sv.kind === :memref && !isempty(ref_sv.ref_mem)) ? ref_sv.ref_mem : fresh_obj_id!(enc, "newmem$idx")
                off_e = (ref_sv.kind === :memref && !isempty(ref_sv.ref_off)) ? ref_sv.ref_off : fresh_int!(enc, "newoff$idx", 64)
                z3_send!(enc.z3, "(assert (= $nam (store $(cur_heap.arr_mem) $nm $mem_e)))")
                z3_send!(enc.z3, "(assert (= $nao (store $(cur_heap.arr_off) $nm $off_e)))")
                if sz_sv.kind === :struct && sz_sv.eltype === Tuple && sz_sv.fields !== nothing && !isempty(sz_sv.fields) && all(f -> f.kind === :int && f.bits == 64 && !f.is_unsigned, sz_sv.fields)
                    k = length(sz_sv.fields)
                    new_len = k == 1 ? sz_sv.fields[1].expr :
                              k == 2 ? "(wrap64 (* $(sz_sv.fields[1].expr) $(sz_sv.fields[2].expr)))" :
                                       fresh_int!(enc, "newarrlen$idx", 64)
                    z3_send!(enc.z3, "(assert (= $nal (store $(cur_heap.arr_len) $nm $new_len)))")
                    cur_d = "(select $(cur_heap.arr_dim) $nm)"
                    for d in 1:k
                        cur_d = "(store $cur_d $d $(sz_sv.fields[d].expr))"
                    end
                    z3_send!(enc.z3, "(assert (= $nad (store $(cur_heap.arr_dim) $nm $cur_d)))")
                else
                    fl = fresh_int!(enc, "newarrlen$idx", 64)
                    z3_send!(enc.z3, "(assert (= $nal (store $(cur_heap.arr_len) $nm $fl)))")
                    z3_send!(enc.z3, "(assert (= $nad $(cur_heap.arr_dim)))")
                end
                for (pa, _) in enc.arrays
                    assume!(enc, stmt_reach, "(not (= $nm $(pa.expr)))")
                    _assert_mem_tbaa!(enc, stmt_reach, mem_e, elT, "(select $(cur_heap.arr_mem) $(pa.expr))", pa.eltype)
                end
                for (pm, _) in enc.memories
                    _assert_mem_tbaa!(enc, stmt_reach, mem_e, elT, pm.expr, pm.eltype)
                end
                cur_heap = HeapState(nam, nao, nal, nad, cur_heap.data)
                _defer_arr_inv!(enc, idx, stmt_reach, cur_heap, arr)
                push!(enc.arrays, (arr, ""))
                enc.ssa_vals[idx] = arr
            elseif res_t isa DataType && isconcretetype(res_t) && !ismutabletype(res_t) && fieldcount(res_t) == length(st.args) - 1
                fnames = Symbol[fieldname(res_t, k) for k in 1:fieldcount(res_t)]
                flds = SymVal[_resolve_val(enc, st.args[k + 1]) for k in 1:fieldcount(res_t)]
                enc.ssa_vals[idx] = sym_struct(flds, fnames, res_t)
            else
                enc.ssa_vals[idx] = _fresh_for_stmt!(enc, res_t, "new$idx")
            end
            continue
        end

        if Meta.isexpr(st, :call) || Meta.isexpr(st, :invoke)
            callee = _resolve_callee(st, enc.ir)
            raw_args = _call_args(st)
            if enc.is_predicate && enc.old_heap !== nothing && isdefined(Base.Experimental, :Contracts) &&
               callee === _contracts_mod()._old_call && length(raw_args) >= 1
                old_fn = try singleton_type(argextype(raw_args[1], enc.ir)) catch; nothing end
                if old_fn !== nothing
                    old_raw = raw_args[2:end]
                    old_ts = Tuple(try widenconst(argextype(a, enc.ir)) catch; Any end for a in old_raw)
                    old_svs = SymVal[_resolve_val(enc, a) for a in old_raw]
                    sv, tcond = _encode_old_call_value(enc, old_fn, old_ts, old_svs, enc.old_heap::HeapState, res_t, idx)
                    enc.ssa_vals[idx] = sv
                    if tcond != "false"
                        threw = threw == "false" ? tcond : "(or $threw $tcond)"
                    end
                else
                    enc.ssa_vals[idx] = _fresh_for_stmt!(enc, res_t, "old$idx")
                    enc.has_unmodeled = true
                    push!(enc.unmodeled_reasons, "unresolved `@old` helper at %$idx")
                end
                continue
            end
            if Meta.isexpr(st, :call)
                if res_t === Union{}
                    threw = "true"
                    continue
                end
                svs = SymVal[_resolve_val(enc, a) for a in raw_args]
                if callee isa Core.Builtin || callee isa Core.IntrinsicFunction
                    sv, cur_heap, tcond = _encode_builtin_or_intrinsic(enc, callee, raw_args, svs, idx, cur_heap, stmt_reach, !in_unchecked_bc)
                    enc.ssa_vals[idx] = sv
                    if tcond != "false"
                        threw = threw == "false" ? tcond : "(or $threw $tcond)"
                    end
                else
                    enc.ssa_vals[idx] = _fresh_for_stmt!(enc, res_t, "dyn$idx")
                    if !has_flag(enc.ir.stmts.flag[idx], IR_FLAG_EFFECT_FREE) && !in_unchecked_bc
                        cur_heap = _havoc_all_heap!(enc, idx, stmt_reach)
                    end
                    enc.has_unmodeled = true
                    push!(enc.unmodeled_reasons, "dynamic call at %$idx")
                end
            else
                # Encode `:invoke` even when `res_t === Union{}` so callee `@requires` are still checked!
                cur_heap, tcond = _encode_invoke!(enc, st, idx, res_t, stmt_reach, cur_heap, in_unchecked_bc)
                if res_t === Union{}
                    threw = "true"
                elseif tcond != "false"
                    threw = threw == "false" ? tcond : "(or $threw $tcond)"
                end
            end
            continue
        end

        if Meta.isexpr(st, :foreigncall) || Meta.isexpr(st, :invoke_modify)
            enc.ssa_vals[idx] = _fresh_for_stmt!(enc, res_t, "fc$idx")
            if !has_flag(enc.ir.stmts.flag[idx], IR_FLAG_EFFECT_FREE) && !in_unchecked_bc
                cur_heap = _havoc_all_heap!(enc, idx, stmt_reach)
            end
            enc.has_unmodeled = true
            push!(enc.unmodeled_reasons, "$(st.head) at %$idx")
            continue
        end

        enc.ssa_vals[idx] = _fresh_for_stmt!(enc, res_t, "st$idx")
        if st isa Expr && !has_flag(enc.ir.stmts.flag[idx], IR_FLAG_EFFECT_FREE) && !in_unchecked_bc
            cur_heap = _havoc_all_heap!(enc, idx, stmt_reach)
        end
    end

    enc.bb_exit_heap[bb_idx] = cur_heap
    live = threw == "false" ? reach : "(and $reach (not $threw))"
    last_idx = last(bb.stmts)
    term = enc.ir.stmts.stmt[last_idx]
    if term isa GotoNode
        enc.edge_cond[(bb_idx, term.label)] = live
    elseif term isa GotoIfNot
        c_sv = _resolve_val(enc, term.cond)
        c_expr = c_sv.kind === :bool ? c_sv.expr : fresh_bool!(enc, "br$last_idx")
        fall = bb_idx + 1
        if term.cond isa SSAValue && haskey(enc.bc_sites, (term.cond::SSAValue).id)
            site = enc.bc_sites[(term.cond::SSAValue).id]
            enc.edge_cond[(bb_idx, fall)] = live
            enc.edge_cond[(bb_idx, term.dest)] = site.is_checked ? "false" : live
        else
            enc.edge_cond[(bb_idx, fall)] = "(and $live $c_expr)"
            enc.edge_cond[(bb_idx, term.dest)] = "(and $live (not $c_expr))"
        end
    elseif !(term isa ReturnNode) && bb_idx + 1 <= length(enc.ir.cfg.blocks)
        enc.edge_cond[(bb_idx, bb_idx + 1)] = live
    end
    return nothing
end

function _encode_invoke!(enc::SMTEncoder, st::Expr, idx::Int, @nospecialize(res_t),
                         reach::String, pre_heap::HeapState, in_unchecked_bc::Bool)
    ret_sv = _fresh_for_stmt!(enc, res_t, "inv$idx")
    enc.ssa_vals[idx] = ret_sv
    mi = _invoke_mi(st)
    callee = _resolve_callee(st, enc.ir)
    raw_args = _call_args(st)
    svs = SymVal[_resolve_val(enc, a) for a in raw_args]

    is_effect_free = has_flag(enc.ir.stmts.flag[idx], IR_FLAG_EFFECT_FREE)
    if !is_effect_free && st.args[1] isa Core.CodeInstance
        ieff = decode_effects((st.args[1]::Core.CodeInstance).ipo_purity_bits)
        is_effect_free = (ieff.effect_free === ALWAYS_TRUE)
    end

    cmeta = (mi !== nothing && mi.def isa Method) ? _contract_of(mi.def::Method; world=enc.ctx.world) : nothing

    if cmeta === nothing
        res_t === Union{} && return pre_heap, "false"
        enc.has_unmodeled = true
        push!(enc.unmodeled_reasons, string("uncontracted call to ", callee))
        if !enc.is_predicate && has_flag(enc.ir.stmts.flag[idx], IR_FLAG_INBOUNDS)
            file, line = _stmt_location(enc.ir, idx)
            push!(enc.obligations, VerificationObligation(
                :inbounds_call, :unknown, idx, file, line,
                "unverified `@inbounds` call to $(callee)",
                "", String["non-inlined `@inbounds` call has no verified `@contract`"]))
        end
        if !is_effect_free && !in_unchecked_bc
            return _havoc_all_heap!(enc, idx, reach), "false"
        end
        return pre_heap, "false"
    end

    if (mi.def::Method).isva
        nfix = Int((mi.def::Method).nargs) - 2
        if length(svs) >= nfix
            svs = SymVal[svs[1:nfix]..., sym_tuple(svs[nfix+1:end])]
        end
    end
    arg_ts = Tuple(try widenconst(argextype(a, enc.ir)) catch; Any end for a in raw_args)
    self_t = try widenconst(argextype(st.args[2], enc.ir)) catch; Any end
    self_sv = _resolve_val(enc, st.args[2])
    pred_arg_ts = cmeta.has_self_param ? (self_t, arg_ts...) : arg_ts
    pred_svs = cmeta.has_self_param ? SymVal[self_sv, svs...] : svs

    # Verify the exact invoked `MethodInstance` `mi`
    callee_ok = false
    if cmeta.is_axiom
        callee_ok = true
    elseif !enc.is_predicate || isempty(cmeta.requires)
        callee_f = (callee isa SSAValue || callee isa Argument) ? nothing : callee
        sub_rep = _verify_mi(enc.ctx, mi, callee_f; audit_only=false)
        callee_ok = _is_report_clean(sub_rep)
    end

    # Encode every `@requires` clause at `pre_heap` and defer Z3 discharge until after `_encode_cfg!`
    # (so loop invariants are available). Guard callee framing and `@ensures` with `req_guard`
    # so a callee's postcondition can never circularly bootstrap its own precondition.
    is_inbounds = !enc.is_predicate && has_flag(enc.ir.stmts.flag[idx], IR_FLAG_INBOUNDS)
    req_exprs = String[]
    req_checks = Tuple{String, String}[]
    all_req_encodable = true
    if !isempty(cmeta.requires)
        if enc.is_predicate
            all_req_encodable = false
        else
            for cl in cmeta.requires
                p_expr, err = _encode_predicate_clause(enc, cl.pred_fn, pred_arg_ts, pred_svs, pre_heap, pre_heap)
                desc = "$(cmeta.func_name) `@requires $(cl.expr_str)`"
                if p_expr === nothing
                    all_req_encodable = false
                    file, line = _stmt_location(enc.ir, idx)
                    push!(enc.obligations, VerificationObligation(
                        :callee_requires, :unknown, idx, file, line, desc, "", String[err]))
                else
                    push!(req_exprs, p_expr)
                    push!(req_checks, (desc, "(and $reach (not $p_expr))"))
                end
            end
        end
    end
    if !enc.is_predicate && (is_inbounds || !isempty(req_checks))
        push!(enc.deferred_calls, DeferredCallCheck(
            idx, cmeta.func_name, is_inbounds, callee_ok, !all_req_encodable, req_checks))
    end

    established = callee_ok && all_req_encodable
    req_conj = _and_expr(req_exprs)
    req_guard = isempty(req_exprs) ? reach : "(and $reach $req_conj)"

    # Apply heap transition (`@modifies` framing only if all listed targets resolve to tracked arrays/memories).
    # When `@requires` could fail, any unlisted mutation is possible on `(and $reach (not $req_conj))`.
    post_heap = pre_heap
    if !is_effect_free && !in_unchecked_bc
        if established && cmeta.modifies !== nothing
            mod_arrs = SymVal[]
            mod_mems = SymVal[]
            all_targets_tracked = true
            for midx in cmeta.modifies
                pi = midx - 1
                if 1 <= pi <= length(pred_svs)
                    if !_sym_collect_objs!(mod_arrs, mod_mems, pred_svs[pi])
                        all_targets_tracked = false
                        break
                    end
                else
                    all_targets_tracked = false
                    break
                end
            end
            if !all_targets_tracked
                post_heap = _havoc_all_heap!(enc, idx, reach)
            elseif isempty(mod_arrs) && isempty(mod_mems) && isempty(req_exprs)
                post_heap = pre_heap
            else
                if !isempty(req_exprs)
                    enc.unknown_mutation = true
                    enc.unknown_mutation_cond = "(or $(enc.unknown_mutation_cond) (and $reach (not $req_conj)))"
                end
                nam = fresh_arr_int!(enc, "mam_c$idx")
                nao = fresh_arr_int!(enc, "mao_c$idx")
                nal = fresh_arr_int!(enc, "mal_c$idx")
                nad = fresh_arr_arr_int!(enc, "mad_c$idx")
                ndt = fresh_arr_arr_int!(enc, "mdata_c$idx")
                post_heap = HeapState(nam, nao, nal, nad, ndt)
                mod_arr_exprs = String[]
                mod_mem_exprs = String[]
                for ma in mod_arrs
                    push!(mod_arr_exprs, ma.expr)
                    push!(enc.resized_arrs, (ma.expr, reach))
                    push!(enc.written_mems, ("(select $(pre_heap.arr_mem) $(ma.expr))", reach, pre_heap.arr_mem))
                    push!(mod_mem_exprs, "(select $(pre_heap.arr_mem) $(ma.expr))")
                end
                for mm in mod_mems
                    push!(enc.written_mems, (mm.expr, reach, pre_heap.arr_mem))
                    push!(mod_mem_exprs, mm.expr)
                end
                if cmeta.is_axiom
                    for ma in mod_arrs
                        assume!(enc, req_guard, "(or (= (select $nam $(ma.expr)) (select $(pre_heap.arr_mem) $(ma.expr))) (mem_fresh (select $nam $(ma.expr))))")
                    end
                end
                # Only assert invariants on modified arrays (not unmodified ones, which inherit pre_heap).
                _reassert_heap_invariants!(enc, req_guard, post_heap, mod_arr_exprs)
                _frame_unmodified_heap!(enc, req_guard, pre_heap, post_heap, mod_arr_exprs, mod_mem_exprs)
            end
        else
            post_heap = _havoc_all_heap!(enc, idx, reach)
        end
    end

    tcond = "false"
    if established && !isempty(cmeta.ensures)
        ens_reach = req_guard
        if !enc.is_predicate
            # Even a `:nothrow` callee may fail to terminate; guard `@ensures` with a fresh
            # `returned` Bool so a later non-terminating call cannot justify an earlier check.
            returned = fresh_bool!(enc, "ret$idx")
            tcond = "(not $returned)"
            ens_reach = "(and $req_guard $returned)"
        end
        ens_arg_ts = (res_t, pred_arg_ts...)
        ens_svs = SymVal[ret_sv, pred_svs...]
        for cl in cmeta.ensures
            p_expr, _ = _encode_predicate_clause(enc, cl.pred_fn, ens_arg_ts, ens_svs, pre_heap, post_heap)
            if p_expr !== nothing
                assume!(enc, ens_reach, p_expr)
            end
        end
    end

    return post_heap, tcond
end
