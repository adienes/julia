# This file is a part of Julia. License is MIT: https://julialang.org/license

# Counterexample formatting, aliasing suggestions, and verification obligation checks
# (`@inbounds`, `@ensures`, and `@modifies`).

function _format_counterexample(enc::SMTEncoder, model::Dict{String, Any})
    isempty(model) && return ""
    parts = String[]
    seen_mems = Dict{Any, Vector{String}}()
    for (lbl, _, _) in enc.model_vars
        haskey(model, lbl) || continue
        v = model[lbl]
        if startswith(lbl, "mem(") && endswith(lbl, ")")
            aname = lbl[5:end-1]
            push!(get!(seen_mems, v, String[]), aname)
        elseif !startswith(lbl, "id(")
            push!(parts, "$lbl = $v")
        end
    end
    for (_, anames) in seen_mems
        if length(anames) >= 2
            push!(parts, join(anames, " & ") * " alias same Memory")
        end
    end
    isempty(parts) && return ""
    return "counterexample: " * join(parts, ", ")
end

function _suggest_noalias(enc::SMTEncoder, query::String, model::Dict{String, Any})
    mem_groups = Dict{Any, Vector{Tuple{String, String}}}()
    for (a, lbl) in enc.arrays
        isempty(lbl) && continue
        mkey = "mem($lbl)"
        haskey(model, mkey) || continue
        push!(get!(mem_groups, model[mkey], Tuple{String, String}[]),
              (lbl, "(select $(enc.entry_heap.arr_mem) $(a.expr))"))
    end
    for (m, lbl) in enc.memories
        isempty(lbl) && continue
        mkey = "mem($lbl)"
        haskey(model, mkey) || continue
        push!(get!(mem_groups, model[mkey], Tuple{String, String}[]), (lbl, m.expr))
    end
    for (_, grp) in mem_groups
        length(grp) < 2 && continue
        for i in 1:length(grp), j in (i + 1):length(grp)
            l1, m1 = grp[i]
            l2, m2 = grp[j]
            st, _ = z3_check_sat!(enc.z3, "(and $query (not (= $m1 $m2)))")
            if st === :unsat
                return "@requires !Base.mightalias($l1, $l2)"
            end
        end
    end
    return ""
end

function _check_deferred_requires!(enc::SMTEncoder)
    for dc in enc.deferred_calls
        file, line = _stmt_location(enc.ir, dc.stmt_idx)
        reqs_ok = !dc.has_unencodable_req
        for (desc, query) in dc.reqs
            status, model = z3_check_sat!(enc.z3, query; model_exprs=enc.model_vars)
            if status === :unsat
                push!(enc.obligations, VerificationObligation(
                    :callee_requires, :proved, dc.stmt_idx, file, line, desc, "", String[]))
            elseif status === :sat
                reqs_ok = false
                ce = _format_counterexample(enc, model)
                sugg = _suggest_noalias(enc, query, model)
                push!(enc.obligations, VerificationObligation(
                    :callee_requires, :failed, dc.stmt_idx, file, line, desc, sugg,
                    isempty(ce) ? String[] : String[ce]))
            else
                reqs_ok = false
                push!(enc.obligations, VerificationObligation(
                    :callee_requires, :unknown, dc.stmt_idx, file, line, desc, "",
                    String["Z3 returned unknown/timeout"]))
            end
        end
        if dc.is_inbounds
            ok = dc.callee_ok && reqs_ok
            push!(enc.obligations, VerificationObligation(
                :inbounds_call, ok ? :proved : :needs_precondition, dc.stmt_idx, file, line,
                "`@inbounds` call to $(dc.func_name)", "", String[]))
        end
    end
    return nothing
end

function _check_boundscheck_obligations!(enc::SMTEncoder)
    checked_bc_ids = Set{Int}()
    for idx in sort!(collect(keys(enc.bc_sites)))
        push!(checked_bc_ids, idx)
        site = enc.bc_sites[idx]
        site.is_checked && continue
        file, line = _stmt_location(enc.ir, idx)
        throw_reach = _or_expr(String[enc.bb_reach[tb] for tb in site.throw_blocks])
        status, model = z3_check_sat!(enc.z3, throw_reach; model_exprs=enc.model_vars)
        if status === :unsat
            push!(enc.obligations, VerificationObligation(
                :boundscheck, :proved, idx, file, line,
                "in-bounds access", "", String[]))
        elseif status === :sat
            ce = _format_counterexample(enc, model)
            sugg = _suggest_noalias(enc, throw_reach, model)
            push!(enc.obligations, VerificationObligation(
                :boundscheck, :needs_precondition, idx, file, line,
                "in-bounds access", sugg,
                isempty(ce) ? String[] : String[ce]))
        else
            push!(enc.obligations, VerificationObligation(
                :boundscheck, :unknown, idx, file, line,
                "in-bounds access", "", String["Z3 returned unknown/timeout"]))
        end
    end

    for (bc_idx, reach, mem_expr, abs_off_expr) in enc.direct_memref_checks
        enc.bc_used[bc_idx] = get(enc.bc_used, bc_idx, 0) + 1
        file, line = _stmt_location(enc.ir, bc_idx)
        query = "(and $reach (not (< (u64 (wrap64 (- $abs_off_expr 1))) (u64 (mem_len $mem_expr)))))"
        status, model = z3_check_sat!(enc.z3, query; model_exprs=enc.model_vars)
        if status === :unsat
            push!(enc.obligations, VerificationObligation(
                :boundscheck, :proved, bc_idx, file, line,
                "in-bounds memoryref access", "", String[]))
        elseif status === :sat
            ce = _format_counterexample(enc, model)
            push!(enc.obligations, VerificationObligation(
                :boundscheck, :needs_precondition, bc_idx, file, line,
                "in-bounds memoryref access", "",
                isempty(ce) ? String[] : String[ce]))
        else
            push!(enc.obligations, VerificationObligation(
                :boundscheck, :unknown, bc_idx, file, line,
                "in-bounds memoryref access", "", String["Z3 returned unknown/timeout"]))
        end
    end

    for (idx, q) in enc.arr_invs
        status, model = z3_check_sat!(enc.z3, q; model_exprs=enc.model_vars)
        status === :unsat && continue
        file, line = _stmt_location(enc.ir, idx)
        ce = _format_counterexample(enc, model)
        push!(enc.obligations, VerificationObligation(
            :boundscheck, status === :sat ? :needs_precondition : :unknown,
            idx, file, line, "Array size within Memory capacity", "",
            isempty(ce) ? String[] : String[ce]))
    end

    nuse = zeros(Int, length(enc.ir.stmts))
    for i in 1:length(enc.ir.stmts), u in userefs(enc.ir.stmts.stmt[i])
        v = u[]
        v isa SSAValue && 1 <= v.id <= length(nuse) && (nuse[v.id] += 1)
    end
    for idx in 1:length(enc.ir.stmts)
        (idx in checked_bc_ids || (haskey(enc.bc_used, idx) && enc.bc_used[idx] == nuse[idx])) && continue
        st = enc.ir.stmts.stmt[idx]
        if Meta.isexpr(st, :boundscheck) && !isempty(st.args) && st.args[1] === false
            file, line = _stmt_location(enc.ir, idx)
            push!(enc.obligations, VerificationObligation(
                :boundscheck, :unknown, idx, file, line,
                "unstructured `@inbounds` boundscheck", "",
                String["unrecognized or impure Expr(:boundscheck, false) region"]))
        end
    end
end

function _check_ensures_obligations!(enc::SMTEncoder, cmeta, argtypes::Tuple,
                                     @nospecialize(ret_t), @nospecialize(self_t))
    isempty(cmeta.ensures) && return nothing
    pred_arg_ts = cmeta.has_self_param ? (self_t, argtypes...) : argtypes
    pred_base_svs = cmeta.has_self_param ? enc.arg_vals : enc.arg_vals[2:end]
    ens_arg_ts = (ret_t, pred_arg_ts...)

    for cl in cmeta.ensures
        if isempty(enc.returns)
            push!(enc.obligations, VerificationObligation(
                :ensures, :proved, 0, cl.file, cl.line,
                "`@ensures $(cl.expr_str)`", "", String["no reachable normal return"]))
            continue
        end
        overall = :proved
        ce_lines = String[]
        for (_, rcond, rval, rheap) in enc.returns
            ens_svs = SymVal[rval, pred_base_svs...]
            p_expr, err = _encode_predicate_clause(enc, cl.pred_fn, ens_arg_ts, ens_svs, enc.entry_heap, rheap)
            if p_expr === nothing
                overall = :unknown
                push!(ce_lines, err)
                break
            end
            status, model = z3_check_sat!(enc.z3, "(and $rcond (not $p_expr))"; model_exprs=enc.model_vars)
            if status === :unsat
                continue
            elseif status === :sat
                if enc.has_unmodeled
                    overall = :unknown
                    append!(ce_lines, enc.unmodeled_reasons)
                else
                    overall = :failed
                    ce = _format_counterexample(enc, model)
                    !isempty(ce) && push!(ce_lines, ce)
                end
                break
            else
                overall = :unknown
                push!(ce_lines, "Z3 returned unknown/timeout")
                break
            end
        end
        push!(enc.obligations, VerificationObligation(
            :ensures, overall, 0, cl.file, cl.line,
            "`@ensures $(cl.expr_str)`", "", ce_lines))
    end
end

function _check_modifies_obligations!(enc::SMTEncoder, cmeta)
    cmeta.modifies === nothing && return nothing
    allowed_arrs = String[]
    allowed_mems = String[]
    allowed_mem_targets = Tuple{String, String}[]
    for midx in cmeta.modifies
        ai = cmeta.has_self_param ? midx - 1 : midx
        if 1 <= ai <= length(enc.arg_vals)
            tmp_arrs = SymVal[]
            tmp_mems = SymVal[]
            _sym_collect_objs!(tmp_arrs, tmp_mems, enc.arg_vals[ai])
            for sv in tmp_arrs
                push!(allowed_arrs, sv.expr)
                am_expr = "(select $(enc.entry_heap.arr_mem) $(sv.expr))"
                push!(allowed_mems, am_expr)
                for (a, lbl) in enc.arrays
                    if a.expr == sv.expr && !isempty(lbl)
                        push!(allowed_mem_targets, (lbl, am_expr))
                        break
                    end
                end
            end
            for sv in tmp_mems
                push!(allowed_mems, sv.expr)
                for (m, lbl) in enc.memories
                    if m.expr == sv.expr && !isempty(lbl)
                        push!(allowed_mem_targets, (lbl, sv.expr))
                        break
                    end
                end
            end
        end
    end
    unlisted_mems_labeled = Tuple{String, String}[]
    for (a, lbl) in enc.arrays
        isempty(lbl) && continue
        any(==(a.expr), allowed_arrs) && continue
        push!(unlisted_mems_labeled, ("(select $(enc.entry_heap.arr_mem) $(a.expr))", lbl))
    end
    for (m, lbl) in enc.memories
        isempty(lbl) && continue
        any(==(m.expr), allowed_mems) && continue
        push!(unlisted_mems_labeled, (m.expr, lbl))
    end

    if enc.unknown_mutation
        st, _ = z3_check_sat!(enc.z3, enc.unknown_mutation_cond; model_exprs=enc.model_vars)
        if st !== :unsat
            push!(enc.obligations, VerificationObligation(
                :modifies, :failed, 0, cmeta.file, cmeta.line,
                "`@modifies` frame condition", "",
                String["unmodeled mutation may modify unlisted state"]))
            return nothing
        end
    end

    for (rarr, rcond) in enc.resized_arrs
        not_allowed = isempty(allowed_arrs) ? "true" : _and_expr(["(not (= $rarr $aa))" for aa in allowed_arrs])
        st, model = z3_check_sat!(enc.z3, "(and $rcond $not_allowed)"; model_exprs=enc.model_vars)
        if st !== :unsat
            ce = _format_counterexample(enc, model)
            push!(enc.obligations, VerificationObligation(
                :modifies, :failed, 0, cmeta.file, cmeta.line,
                "`@modifies` frame condition (resizes unlisted array)", "",
                isempty(ce) ? String[] : String[ce]))
            return nothing
        end
    end

    for (wmem, wcond, _) in enc.written_mems
        na_clauses = String["(not (mem_fresh $wmem))"]
        for am in allowed_mems
            push!(na_clauses, "(not (= $wmem $am))")
        end
        not_allowed = _and_expr(na_clauses)
        st, model = z3_check_sat!(enc.z3, "(and $wcond $not_allowed)"; model_exprs=enc.model_vars)
        if st !== :unsat
            ce = _format_counterexample(enc, model)
            push!(enc.obligations, VerificationObligation(
                :modifies, :failed, 0, cmeta.file, cmeta.line,
                "`@modifies` frame condition (writes unlisted memory)", "",
                isempty(ce) ? String[] : String[ce]))
            return nothing
        end
        for (umem, ulbl) in unlisted_mems_labeled
            q = "(and $wcond (= $wmem $umem))"
            st2, model2 = z3_check_sat!(enc.z3, q; model_exprs=enc.model_vars)
            if st2 !== :unsat
                ce = _format_counterexample(enc, model2)
                sugg = st2 === :sat ? _suggest_noalias(enc, q, model2) : ""
                if isempty(sugg) && st2 === :sat && !isempty(allowed_mem_targets)
                    disj = _and_expr(["(not (= $am $umem))" for (_, am) in allowed_mem_targets])
                    st3, _ = z3_check_sat!(enc.z3, "(and $q $disj)")
                    if st3 === :unsat
                        sugg = "@requires " * join(["!Base.mightalias($ulbl, $albl)" for (albl, _) in allowed_mem_targets], " && ")
                    end
                end
                push!(enc.obligations, VerificationObligation(
                    :modifies, :failed, 0, cmeta.file, cmeta.line,
                    "`@modifies` frame condition (unlisted `$ulbl` may alias modified Memory)", sugg,
                    isempty(ce) ? String[] : String[ce]))
                return nothing
            end
        end
    end

    push!(enc.obligations, VerificationObligation(
        :modifies, :proved, 0, cmeta.file, cmeta.line,
        "`@modifies` frame condition", "", String[]))
    return nothing
end
