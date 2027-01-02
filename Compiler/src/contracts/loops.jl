# This file is a part of Julia. License is MIT: https://julialang.org/license

# Loop mutation summary, Houdini inductive invariant synthesis, and topological CFG encoding.

function _trace_memref_owner_arr(enc::SMTEncoder, val, outside=nothing)
    seen = Set{Int}()
    cur = val
    for _ in 1:8
        if cur isa Argument
            sv = _resolve_val(enc, cur)
            return (sv.kind === :arr || sv.kind === :mem) ? sv :
                   (outside !== nothing && sv.kind === :memref && !isempty(sv.ref_mem) ? sym_mem(sv.ref_mem, sv.eltype) : nothing)
        elseif cur isa SSAValue
            cur.id in seen && return nothing
            push!(seen, cur.id)
            sv = enc.ssa_vals[cur.id]
            (sv.kind === :arr || sv.kind === :mem) && return sv
            outside !== nothing && sv.kind === :memref && !isempty(sv.ref_mem) && return sym_mem(sv.ref_mem, sv.eltype)
            st = enc.ir.stmts.stmt[cur.id]
            if Meta.isexpr(st, :call)
                callee = _resolve_callee(st, enc.ir)
                args = _call_args(st)
                if (callee === Core.memoryrefnew || callee === Core.getfield) && !isempty(args)
                    cur = args[1]
                    continue
                end
            elseif st isa PiNode
                cur = st.val
                continue
            end
            return nothing
        else
            return nothing
        end
    end
    return nothing
end

function _loop_mutations(enc::SMTEncoder, loop::NaturalLoop)
    resized_arrs = Set{String}()
    written_objs = SymVal[]
    resized_any = false
    written_any = false
    for bb_idx in loop.blocks
        haskey(enc.region_of_bb, bb_idx) && continue
        bb = enc.ir.cfg.blocks[bb_idx]
        for idx in bb.stmts
            st = enc.ir.stmts.stmt[idx]
            if Meta.isexpr(st, :call)
                callee = _resolve_callee(st, enc.ir)
                args = _call_args(st)
                if callee === Core.setfield! && length(args) >= 2
                    fld = args[2] isa QuoteNode ? args[2].value : args[2]
                    sv = _resolve_val(enc, args[1])
                    if fld === :size && sv.kind === :arr
                        push!(resized_arrs, sv.expr)
                    else
                        resized_any = true; written_any = true
                    end
                elseif callee === Core.memoryrefset! || callee === Core.memoryrefunset!
                    owner = _trace_memref_owner_arr(enc, args[1], loop)
                    if owner !== nothing
                        push!(written_objs, owner)
                    else
                        written_any = true
                    end
                elseif callee === Core.memorynew
                    # allocates fresh memory only
                elseif has_flag(enc.ir.stmts.flag[idx], IR_FLAG_EFFECT_FREE)
                    # pure
                else
                    resized_any = true; written_any = true
                end
            elseif Meta.isexpr(st, :invoke)
                res_t = try widenconst(enc.ir.stmts.type[idx]) catch; Any end
                res_t === Union{} && continue
                is_ef = has_flag(enc.ir.stmts.flag[idx], IR_FLAG_EFFECT_FREE)
                if !is_ef && st.args[1] isa Core.CodeInstance
                    is_ef = (decode_effects((st.args[1]::Core.CodeInstance).ipo_purity_bits).effect_free === ALWAYS_TRUE)
                end
                if !is_ef
                    mi = _invoke_mi(st)
                    cmeta = (mi !== nothing && mi.def isa Method) ? _contract_of(mi.def::Method; world=enc.ctx.world) : nothing
                    if cmeta !== nothing && cmeta.modifies !== nothing && cmeta.is_axiom
                        raw_args = _call_args(st)
                        for midx in cmeta.modifies
                            ai = cmeta.has_self_param ? midx - 2 : midx - 1
                            if 1 <= ai <= length(raw_args)
                                sv = _resolve_val(enc, raw_args[ai])
                                tmp_arrs = SymVal[]
                                tmp_mems = SymVal[]
                                if _sym_collect_objs!(tmp_arrs, tmp_mems, sv)
                                    for a in tmp_arrs
                                        push!(resized_arrs, a.expr); push!(written_objs, a)
                                    end
                                    append!(written_objs, tmp_mems)
                                else
                                    resized_any = true; written_any = true
                                end
                            else
                                resized_any = true; written_any = true
                            end
                        end
                    else
                        resized_any = true; written_any = true
                    end
                end
            elseif Meta.isexpr(st, :foreigncall) || Meta.isexpr(st, :invoke_modify)
                if !has_flag(enc.ir.stmts.flag[idx], IR_FLAG_EFFECT_FREE)
                    resized_any = true; written_any = true
                end
            elseif st isa Expr && !(st.head === :boundscheck || st.head === :new || st.head === :meta)
                if !has_flag(enc.ir.stmts.flag[idx], IR_FLAG_EFFECT_FREE)
                    resized_any = true; written_any = true
                end
            end
        end
    end
    return resized_arrs, written_objs, resized_any, written_any
end

function _collect_houdini_candidates(enc::SMTEncoder, loop::NaturalLoop,
                                     phi_ids::Vector{Int},
                                     pre_heap::HeapState, loop_heap::HeapState,
                                     resized_arrs::Set{String}, resized_any::Bool,
                                     narr::Int, nmem::Int)
    cands = String[]
    cand_set = Set{String}()
    add_cand!(s::String) = (s in cand_set || (push!(cand_set, s); push!(cands, s)))

    int64_phis = Int[]
    bool_phis = Int[]
    extra_int64_exprs = String[]
    for pid in phi_ids
        sv = enc.ssa_vals[pid]
        if sv.kind === :int && sv.bits == 64 && !sv.is_unsigned
            push!(int64_phis, pid)
        elseif sv.kind === :bool
            push!(bool_phis, pid)
        elseif sv.kind === :tuple || sv.kind === :struct || sv.kind === :memref
            _sym_collect_int64_exprs!(extra_int64_exprs, sv)
        end
    end

    anchors = String["0", "1", "2"]
    anchor_set = Set{String}(anchors)
    add_anchor!(e::String) = (e in anchor_set || (push!(anchor_set, e); push!(anchors, e)))

    for av in enc.arg_vals
        arg_ints = String[]
        _sym_collect_int64_exprs!(arg_ints, av)
        for ae in arg_ints
            add_anchor!(ae)
            add_anchor!("(+ $ae 1)")
        end
    end
    if !resized_any
        for (a, _) in enc.arrays[1:narr]
            if !(a.expr in resized_arrs)
                le = "(select $(loop_heap.arr_len) $(a.expr))"
                add_anchor!(le)
                add_anchor!("(+ $le 1)")
            end
        end
    end
    for (m, _) in enc.memories[1:nmem]
        le = "(mem_len $(m.expr))"
        add_anchor!(le)
        add_anchor!("(+ $le 1)")
    end

    init_of = Dict{Int, String}()
    for pid in int64_phis
        st = enc.ir.stmts.stmt[pid]::PhiNode
        e_vals = String[]
        for ep in loop.entry_preds
            pos = findfirst(==(ep), st.edges)
            if pos !== nothing && isassigned(st.values, pos)
                sv = _resolve_val(enc, st.values[pos])
                if sv.kind === :int && sv.bits == 64 && !sv.is_unsigned
                    push!(e_vals, sv.expr)
                end
            end
        end
        if length(e_vals) == 1 && length(loop.entry_preds) == 1
            init_of[pid] = e_vals[1]
            add_anchor!(e_vals[1])
            add_anchor!("(+ $(e_vals[1]) 1)")
        end
    end

    for bb_idx in loop.blocks
        for idx in enc.ir.cfg.blocks[bb_idx].stmts
            st = enc.ir.stmts.stmt[idx]
            Meta.isexpr(st, :call) || continue
            callee = _resolve_callee(st, enc.ir)
            if callee === Core.Intrinsics.slt_int || callee === Core.Intrinsics.sle_int ||
               callee === Core.Intrinsics.ult_int || callee === Core.Intrinsics.ule_int ||
               callee === Core.:(===)
                for a in _call_args(st)
                    if a isa SSAValue && !(block_for_inst(enc.ir.cfg, a.id) in loop.blocks)
                        sv = _resolve_val(enc, a)
                        if sv.kind === :int && sv.bits == 64 && !sv.is_unsigned
                            add_anchor!(sv.expr)
                            add_anchor!("(+ $(sv.expr) 1)")
                        end
                    end
                end
            end
        end
    end

    # 1. Unary bounds: `phi >= a`, `phi <= a`
    all_int_exprs = String[enc.ssa_vals[pid].expr for pid in int64_phis]
    for ee in extra_int64_exprs
        length(all_int_exprs) >= 8 && break
        push!(all_int_exprs, ee)
    end
    for pe in all_int_exprs
        for a in anchors
            add_cand!("(>= $pe $a)")
            add_cand!("(<= $pe $a)")
        end
    end

    # 2. Relational pair invariants between Int64 phis
    nphi = length(int64_phis)
    for i in 1:nphi
        p1 = int64_phis[i]
        e1 = enc.ssa_vals[p1].expr
        for j in (i + 1):nphi
            p2 = int64_phis[j]
            e2 = enc.ssa_vals[p2].expr
            add_cand!("(= $e1 $e2)")
            add_cand!("(= $e1 (+ $e2 1))")
            add_cand!("(= $e2 (+ $e1 1))")
            add_cand!("(<= $e1 $e2)")
            add_cand!("(<= $e2 $e1)")
            add_cand!("(< $e1 $e2)")
            add_cand!("(< $e2 $e1)")
            add_cand!("(<= $e1 (+ $e2 1))")
            add_cand!("(<= $e2 (+ $e1 1))")
            if haskey(init_of, p1) && haskey(init_of, p2)
                s_init = "(+ $(init_of[p1]) $(init_of[p2]))"
                s_cur = "(+ $e1 $e2)"
                add_cand!("(= $s_cur $s_init)")
                add_cand!("(<= $s_cur $s_init)")
                add_cand!("(>= $s_cur $s_init)")
            end
        end
    end

    # 3. Array-iterator element & quantified prefix-accumulator candidates (`checkbounds(Bool, x, perm)`)
    read_arrs = SymVal[]
    read_seen = Set{String}()
    has_ult = false
    for bb_idx in loop.blocks
        for idx in enc.ir.cfg.blocks[bb_idx].stmts
            st = enc.ir.stmts.stmt[idx]
            Meta.isexpr(st, :call) || continue
            callee = _resolve_callee(st, enc.ir)
            args = _call_args(st)
            if callee === Core.memoryrefget && !isempty(args)
                ow = _trace_memref_owner_arr(enc, args[1])
                if ow !== nothing && ow.kind === :arr && !(ow.expr in read_seen)
                    push!(read_seen, ow.expr)
                    push!(read_arrs, ow)
                end
            elseif callee === Core.Intrinsics.ult_int
                has_ult = true
            end
        end
    end

    if !isempty(read_arrs) && !isempty(bool_phis)
        for ra in read_arrs
            rmem = "(select $(loop_heap.arr_mem) $(ra.expr))"
            roff = "(select $(loop_heap.arr_off) $(ra.expr))"
            for pid in int64_phis
                pe = enc.ssa_vals[pid].expr
                for jid in int64_phis
                    jid == pid && continue
                    je = enc.ssa_vals[jid].expr
                    add_cand!("(= $pe (select (select $(loop_heap.data) $rmem) (+ $roff (- $je 2))))")
                end
            end
            if has_ult
                for bpid in bool_phis
                    bpe = enc.ssa_vals[bpid].expr
                    st = enc.ir.stmts.stmt[bpid]::PhiNode
                    all_true = !isempty(loop.entry_preds)
                    for ep in loop.entry_preds
                        pos = findfirst(==(ep), st.edges)
                        if pos === nothing || !isassigned(st.values, pos) || st.values[pos] !== true
                            all_true = false
                            break
                        end
                    end
                    all_true || continue
                    for jid in int64_phis
                        je = enc.ssa_vals[jid].expr
                        for (oa, _) in enc.arrays
                            oa.expr == ra.expr && continue
                            len_o = "(select $(loop_heap.arr_len) $(oa.expr))"
                            q = "(=> $bpe (forall ((_k Int)) (=> (and (<= 1 _k) (< _k (- $je 1))) (< (u64 (wrap64 (- (select (select $(loop_heap.data) $rmem) (+ $roff (- _k 1))) 1))) (u64 $len_o)))))"
                            add_cand!(q)
                        end
                    end
                end
            end
        end
    end

    return cands
end

function _subst_smt_tokens(expr::String, mapping::Dict{String, String})
    isempty(mapping) && return expr
    buf = IOBuffer()
    i = firstindex(expr)
    last_i = lastindex(expr)
    while i <= last_i
        c = expr[i]
        if c == '(' || c == ')' || isspace(c)
            write(buf, c)
            i = nextind(expr, i)
        else
            j = i
            while j <= last_i && !(expr[j] == '(' || expr[j] == ')' || isspace(expr[j]))
                j = nextind(expr, j)
            end
            tok = expr[i:prevind(expr, j)]
            write(buf, get(mapping, tok, tok))
            i = j
        end
    end
    return String(take!(buf))
end

function _phi_edge_mapping(enc::SMTEncoder, phi_ids::Vector{Int}, pred_bb::Int,
                           loop_heap::HeapState, edge_heap::HeapState)
    mapping = Dict{String, String}()
    loop_heap.arr_mem != edge_heap.arr_mem && (mapping[loop_heap.arr_mem] = edge_heap.arr_mem)
    loop_heap.arr_off != edge_heap.arr_off && (mapping[loop_heap.arr_off] = edge_heap.arr_off)
    loop_heap.arr_len != edge_heap.arr_len && (mapping[loop_heap.arr_len] = edge_heap.arr_len)
    loop_heap.arr_dim != edge_heap.arr_dim && (mapping[loop_heap.arr_dim] = edge_heap.arr_dim)
    loop_heap.data    != edge_heap.data    && (mapping[loop_heap.data]    = edge_heap.data)
    for pid in phi_ids
        psv = enc.ssa_vals[pid]
        psv.kind === :unknown && continue
        st = enc.ir.stmts.stmt[pid]::PhiNode
        pos = findfirst(==(pred_bb), st.edges)
        vsv = (pos !== nothing && isassigned(st.values, pos)) ? _resolve_val(enc, st.values[pos]) : nothing
        _sym_phi_bind!(enc, mapping, psv, vsv, pid)
    end
    return mapping
end

function _encode_natural_loop!(enc::SMTEncoder, loop::NaturalLoop, encoded::BitVector)
    h = loop.header
    if h == 1
        entry_reach = "true"
        pre_heap = enc.entry_heap
    else
        entry_edges = String[get(enc.edge_cond, (ep, h), "false") for ep in loop.entry_preds]
        entry_reach = _or_expr(entry_edges)
        pre_heap = _merge_heaps!(enc, loop.entry_preds, h)
    end
    enc.bb_reach[h] = entry_reach
    narr, nmem = length(enc.arrays), length(enc.memories)

    resized_arrs, written_objs, resized_any, written_any = _loop_mutations(enc, loop)
    am = pre_heap.arr_mem
    ao = pre_heap.arr_off
    al = pre_heap.arr_len
    ad = pre_heap.arr_dim
    if resized_any || !isempty(resized_arrs)
        am = fresh_arr_int!(enc, "lam_h$h")
        ao = fresh_arr_int!(enc, "lao_h$h")
        al = fresh_arr_int!(enc, "lal_h$h")
        ad = fresh_arr_arr_int!(enc, "lad_h$h")
    end
    dt = pre_heap.data
    if written_any || !isempty(written_objs)
        dt = fresh_arr_arr_int!(enc, "ldata_h$h")
    end
    loop_heap = HeapState(am, ao, al, ad, dt)

    if resized_any || !isempty(resized_arrs)
        for (a, _) in enc.arrays
            _assert_arr_invariants!(enc, entry_reach, loop_heap, a)
            if !resized_any && !isempty(resized_arrs)
                neq = _and_expr(["(not (= $(a.expr) $r))" for r in resized_arrs])
                assume!(enc, "(and $entry_reach $neq)",
                        "(and (= (select $am $(a.expr)) (select $(pre_heap.arr_mem) $(a.expr))) (= (select $ao $(a.expr)) (select $(pre_heap.arr_off) $(a.expr))) (= (select $al $(a.expr)) (select $(pre_heap.arr_len) $(a.expr))) (= (select $ad $(a.expr)) (select $(pre_heap.arr_dim) $(a.expr))))")
            end
            me = "(select $am $(a.expr))"
            for (pa, _) in enc.arrays
                pa.expr == a.expr && continue
                _assert_mem_tbaa!(enc, entry_reach, me, a.eltype, "(select $am $(pa.expr))", pa.eltype)
            end
            for (pm, _) in enc.memories
                _assert_mem_tbaa!(enc, entry_reach, me, a.eltype, pm.expr, pm.eltype)
            end
        end
    end
    if !written_any && !isempty(written_objs)
        w_mems = String[wo.kind === :arr ? "(select $(pre_heap.arr_mem) $(wo.expr))" : wo.expr for wo in written_objs]
        for (a, _) in enc.arrays
            a_mem = "(select $am $(a.expr))"
            neq = _and_expr(["(not (= $a_mem $wm))" for wm in w_mems])
            assume!(enc, "(and $entry_reach $neq)",
                    "(= (select $dt $a_mem) (select $(pre_heap.data) $a_mem))")
        end
        for (m, _) in enc.memories
            neq = _and_expr(["(not (= $(m.expr) $wm))" for wm in w_mems])
            assume!(enc, "(and $entry_reach $neq)",
                    "(= (select $dt $(m.expr)) (select $(pre_heap.data) $(m.expr)))")
        end
    end

    phi_ids = Int[]
    for idx in enc.ir.cfg.blocks[h].stmts
        st = enc.ir.stmts.stmt[idx]
        st isa PhiNode || continue
        res_t = try widenconst(enc.ir.stmts.type[idx]) catch; Any end
        enc.ssa_vals[idx] = _fresh_for_stmt!(enc, res_t, "lphi$idx")
        push!(phi_ids, idx)
    end

    _encode_block_stmts!(enc, h, entry_reach, loop_heap)
    encoded[h] = true

    inner_order, ok = _topo_sort_blocks(enc.ir.cfg, loop.blocks, enc.back_edges, h)
    if !ok
        enc.cfg_unsupported = true
        return nothing
    end
    for b in inner_order
        encoded[b] && continue
        if haskey(enc.loop_by_header, b)
            _encode_natural_loop!(enc, enc.loop_by_header[b], encoded)
        else
            _encode_single_block!(enc, b, encoded)
        end
    end

    if !isempty(phi_ids) && (!isempty(loop.entry_preds) || h == 1)
        cands = _collect_houdini_candidates(enc, loop, phi_ids, pre_heap, loop_heap, resized_arrs, resized_any, narr, nmem)
        houdini_timeout = min(enc.ctx.timeout_ms, 300)
        z3_send!(enc.z3, "(set-option :timeout $houdini_timeout)")

        active = String[]
        entry_maps = Tuple{String, Dict{String, String}}[]
        for ep in loop.entry_preds
            ec = get(enc.edge_cond, (ep, h), "false")
            ec == "false" && continue
            push!(entry_maps, (ec, _phi_edge_mapping(enc, phi_ids, ep, loop_heap, enc.bb_exit_heap[ep])))
        end
        if h == 1 && isempty(entry_maps)
            empty!(cands)
        end
        for c in cands
            base_ok = true
            for (ec, mp) in entry_maps
                c_init = _subst_smt_tokens(c, mp)
                st, _ = z3_check_sat!(enc.z3, "(and $ec (not $c_init))")
                if st !== :unsat
                    base_ok = false
                    break
                end
            end
            base_ok && push!(active, c)
        end

        back_maps = Tuple{String, Dict{String, String}}[]
        for bp in loop.back_preds
            ec = get(enc.edge_cond, (bp, h), "false")
            ec == "false" && continue
            push!(back_maps, (ec, _phi_edge_mapping(enc, phi_ids, bp, loop_heap, enc.bb_exit_heap[bp])))
        end

        reached_fixpoint = true
        max_rounds = length(active) + 1
        for round in 1:max_rounds
            isempty(active) && break
            inv_conj = _and_expr(active)
            next_active = String[]
            changed = false
            for c in active
                step_ok = true
                for (ec, mp) in back_maps
                    c_next = _subst_smt_tokens(c, mp)
                    st, _ = z3_check_sat!(enc.z3, "(and $inv_conj $ec (not $c_next))")
                    if st !== :unsat
                        step_ok = false
                        break
                    end
                end
                if step_ok
                    push!(next_active, c)
                else
                    changed = true
                end
            end
            active = next_active
            if !changed
                break
            elseif round == max_rounds
                reached_fixpoint = false
            end
        end

        z3_send!(enc.z3, "(set-option :timeout $(enc.ctx.timeout_ms))")
        if reached_fixpoint
            for c in active
                assume!(enc, entry_reach, c)
            end
        end
    end

    return nothing
end

function _encode_single_block!(enc::SMTEncoder, bb_idx::Int, encoded::BitVector)
    encoded[bb_idx] && return nothing
    all_preds = enc.ir.cfg.blocks[bb_idx].preds
    active_preds = Int[]
    for p in all_preds
        p <= 0 && (enc.cfg_unsupported = true; return nothing)
        (p, bb_idx) in enc.back_edges && continue
        if !encoded[p]
            enc.cfg_unsupported = true
            return nothing
        end
        if haskey(enc.region_of_bb, p) && !haskey(enc.region_of_bb, bb_idx)
            continue
        end
        push!(active_preds, p)
    end
    reach = _or_expr(String[get(enc.edge_cond, (p, bb_idx), "false") for p in active_preds])
    enc.bb_reach[bb_idx] = reach
    heap = _merge_heaps!(enc, active_preds, bb_idx)
    _merge_phis!(enc, bb_idx, active_preds)
    _encode_block_stmts!(enc, bb_idx, reach, heap)
    encoded[bb_idx] = true
    return nothing
end

function _encode_cfg!(enc::SMTEncoder)
    nbb = length(enc.ir.cfg.blocks)
    all_bbs = Set{Int}(1:nbb)
    order, ok = _topo_sort_blocks(enc.ir.cfg, all_bbs, enc.back_edges, 1)
    if !ok
        enc.cfg_unsupported = true
        return nothing
    end
    encoded = falses(nbb)
    for bb_idx in order
        encoded[bb_idx] && continue
        if haskey(enc.loop_by_header, bb_idx)
            _encode_natural_loop!(enc, enc.loop_by_header[bb_idx], encoded)
        elseif bb_idx == 1
            enc.bb_reach[1] = "true"
            _encode_block_stmts!(enc, 1, "true", enc.entry_heap)
            encoded[1] = true
        else
            _encode_single_block!(enc, bb_idx, encoded)
        end
        enc.cfg_unsupported && return nothing
    end
    return nothing
end
