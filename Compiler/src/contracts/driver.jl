# This file is a part of Julia. License is MIT: https://julialang.org/license

# Top-level entry points: `verify`, `audit_inbounds`, and per-`MethodInstance` driver.

function _is_report_clean(rep::VerificationReport)
    return rep.rcjulia_ok && all(o -> o.status === :proved || o.status === :trusted, rep.obligations)
end

function _emit_unsupported_obligations!(obligations::Vector{VerificationObligation},
                                        ir::IRCode, cmeta, audit_only::Bool, reason::String)
    push!(obligations, VerificationObligation(
        :inference, :unknown, 0, :unknown, 0, "supported CFG", "", String[reason]))
    for idx in 1:length(ir.stmts)
        st = ir.stmts.stmt[idx]
        if Meta.isexpr(st, :boundscheck) && !isempty(st.args) && st.args[1] === false
            file, line = _stmt_location(ir, idx)
            push!(obligations, VerificationObligation(
                :boundscheck, :unknown, idx, file, line, "in-bounds access", "", String[reason]))
        end
    end
    if cmeta !== nothing && !audit_only
        for cl in cmeta.ensures
            push!(obligations, VerificationObligation(
                :ensures, :unknown, 0, cl.file, cl.line, "`@ensures $(cl.expr_str)`", "", String[reason]))
        end
        if cmeta.modifies !== nothing
            push!(obligations, VerificationObligation(
                :modifies, :unknown, 0, cmeta.file, cmeta.line, "`@modifies`", "", String[reason]))
        end
    end
end

function _verify_mi(ctx::VerifyContext, mi::Core.MethodInstance, @nospecialize(f_opt);
                    audit_only::Bool=false)
    m = mi.def isa Method ? mi.def::Method : nothing
    sig_u = Base.unwrap_unionall(mi.specTypes)
    argtypes = (sig_u isa DataType && length(sig_u.parameters) >= 2) ?
               Tuple(sig_u.parameters[2:end]) : ()
    fname = f_opt !== nothing ? _callable_name(f_opt) : (m !== nothing ? m.name : :anonymous)

    if m !== nothing && !audit_only
        key = (m, mi.specTypes)
        if haskey(ctx.memo, key)
            return ctx.memo[key]
        end
        if key in ctx.verify_stack
            ctx.hit_cycle[] = true
            return VerificationReport(fname, m, argtypes,
                VerificationObligation[VerificationObligation(
                    :inference, :unknown, 0, m.file, Int(m.line),
                    "recursive contract cycle", "", String["active cycle on verify stack"])],
                String[], true)
        end
        push!(ctx.verify_stack, key)
    end

    prev_cycle = ctx.hit_cycle[]
    ctx.hit_cycle[] = false
    try
        pair = try _get_ircode_for_mi(mi; world=ctx.world, interp=ctx.interp) catch; nothing end
        if pair === nothing || !(pair[1] isa IRCode)
            return VerificationReport(fname, m, argtypes,
                VerificationObligation[VerificationObligation(
                    :inference, :failed, 0, m === nothing ? :unknown : m.file, m === nothing ? 0 : Int(m.line),
                    "IRCode inference for MethodInstance", "", String["typeinf_ircode failed"])],
                String[], true)
        end
        rep = _verify_single_ir(ctx, f_opt, argtypes, m, pair[1]::IRCode, pair[2], audit_only)
        if m !== nothing && !audit_only && !ctx.hit_cycle[]
            ctx.memo[(m, mi.specTypes)] = rep
        end
        ctx.hit_cycle[] = ctx.hit_cycle[] || prev_cycle
        return rep
    finally
        if m !== nothing && !audit_only
            delete!(ctx.verify_stack, (m, mi.specTypes))
        end
    end
end

function _verify_single_ir(ctx::VerifyContext, @nospecialize(f), @nospecialize(argtypes::Tuple),
                           m::Union{Method, Nothing}, ir::IRCode, @nospecialize(ret_t),
                           audit_only::Bool)
    fname = f !== nothing ? _callable_name(f) : (m !== nothing ? m.name : :anonymous)
    obligations = VerificationObligation[]
    warnings = String[]
    rcjulia_ok = true

    cmeta = m !== nothing ? _contract_of(m; world=ctx.world) : nothing

    if m !== nothing && !audit_only && isdefined(Base.Experimental, :Contracts)
        inh = _contracts_mod().inherited_contracts(m)
        if !isempty(inh) && (cmeta === nothing || cmeta.inherit)
            for (om, _) in inh
                push!(warnings, "inherits contract from $om (advisory)")
            end
        end
    end

    if cmeta !== nothing && cmeta.is_axiom && !audit_only
        for cl in cmeta.ensures
            push!(obligations, VerificationObligation(
                :ensures, :trusted, 0, cl.file, cl.line,
                "`@ensures $(cl.expr_str)`", "", String["trusted `@axiom`"]))
        end
        if cmeta.modifies !== nothing
            push!(obligations, VerificationObligation(
                :modifies, :trusted, 0, cmeta.file, cmeta.line,
                "`@modifies`", "", String["trusted `@axiom`"]))
        end
        return VerificationReport(fname, m, argtypes, obligations, warnings, true)
    end

    self_t = widenconst(ir.argtypes[1])
    if cmeta !== nothing && !audit_only
        pred_arg_ts = cmeta.has_self_param ? (self_t, argtypes...) : argtypes
        for cl in cmeta.requires
            rc = check_rcjulia(cl.pred_fn, pred_arg_ts; world=ctx.world)
            if !rc.ok
                rcjulia_ok = false
                push!(obligations, VerificationObligation(
                    :rcjulia, :failed, 0, cl.file, cl.line,
                    "RCJulia conformance for `@requires $(cl.expr_str)`", "", rc.reasons))
            end
        end
        if !isempty(cmeta.ensures)
            ens_arg_ts = (ret_t, pred_arg_ts...)
            for cl in cmeta.ensures
                rc = check_rcjulia(cl.pred_fn, ens_arg_ts; world=ctx.world)
                if !rc.ok
                    rcjulia_ok = false
                    push!(obligations, VerificationObligation(
                        :rcjulia, :failed, 0, cl.file, cl.line,
                        "RCJulia conformance for `@ensures $(cl.expr_str)`", "", rc.reasons))
                end
            end
        end
    end

    nbb = length(ir.cfg.blocks)
    loops, irred, has_catch, back_edges = _analyze_cfg(ir)
    bc_sites, region_of_bb = _find_boundscheck_sites(ir)

    if has_catch || !isempty(irred)
        reason = has_catch ? "try/catch CFG not modeled (fail-closed)" : "irreducible CFG not modeled (fail-closed)"
        _emit_unsupported_obligations!(obligations, ir, cmeta, audit_only, reason)
        return VerificationReport(fname, m, argtypes, obligations, warnings, rcjulia_ok)
    end

    z3 = Z3Session(ctx.z3_path, ctx.timeout_ms)
    try
        am0 = "am_0"; ao0 = "ao_0"; al0 = "al_0"; ad0 = "ad_0"; data0 = "data_0"
        z3_send!(z3, "(declare-const $am0 (Array Int Int))")
        z3_send!(z3, "(declare-const $ao0 (Array Int Int))")
        z3_send!(z3, "(declare-const $al0 (Array Int Int))")
        z3_send!(z3, "(declare-const $ad0 (Array Int (Array Int Int)))")
        z3_send!(z3, "(declare-const $data0 (Array Int (Array Int Int)))")
        entry_heap = HeapState(am0, ao0, al0, ad0, data0)

        enc = SMTEncoder(
            z3, ctx, ir, "m", 0,
            Tuple{SymVal, String}[], Tuple{SymVal, String}[],
            Tuple{String, String, Int}[],
            SymVal[], SymVal[sym_unknown() for _ in 1:length(ir.stmts)],
            fill("false", nbb), fill(entry_heap, nbb),
            Dict{Tuple{Int, Int}, String}(),
            entry_heap, Dict(l.header => l for l in loops), back_edges,
            bc_sites, region_of_bb, Tuple{Int, String, String, String}[],
            obligations,
            Tuple{String, String}[], Tuple{String, String, String}[], false, "false",
            false, String[], false, Tuple{Int, String, SymVal, HeapState}[],
            Tuple{Int, String}[], Dict{Int, Int}(),
            DeferredCallCheck[],
            false, nothing
        )

        arg_names = _make_arg_names(ir, m)
        for i in 1:length(ir.argtypes)
            if i == 1 && (cmeta === nothing || !cmeta.has_self_param)
                push!(enc.arg_vals, sym_unknown())
            else
                push!(enc.arg_vals, _make_sym!(enc, ir.argtypes[i], arg_names[i]; register_heap=entry_heap))
            end
        end

        if cmeta !== nothing && !isempty(cmeta.requires) && rcjulia_ok
            pred_arg_ts = cmeta.has_self_param ? (self_t, argtypes...) : argtypes
            pred_svs = cmeta.has_self_param ? enc.arg_vals : enc.arg_vals[2:end]
            for cl in cmeta.requires
                p_expr, err = _encode_predicate_clause(enc, cl.pred_fn, pred_arg_ts, pred_svs, entry_heap, entry_heap)
                if p_expr !== nothing
                    z3_send!(z3, "(assert $p_expr)")
                else
                    push!(warnings, "could not encode `@requires $(cl.expr_str)`: $err")
                end
            end
        end

        _encode_cfg!(enc)
        if enc.cfg_unsupported
            _emit_unsupported_obligations!(enc.obligations, ir, cmeta, audit_only,
                                           "unsupported CFG structure (fail-closed)")
            return VerificationReport(fname, m, argtypes, enc.obligations, warnings, rcjulia_ok)
        end

        _check_deferred_requires!(enc)
        _check_boundscheck_obligations!(enc)

        if cmeta !== nothing && !audit_only
            _check_ensures_obligations!(enc, cmeta, argtypes, ret_t, self_t)
            _check_modifies_obligations!(enc, cmeta)
        end

        return VerificationReport(fname, m, argtypes, enc.obligations, warnings, rcjulia_ok)
    finally
        close(z3)
    end
end

function _verify_top(ctx::VerifyContext, @nospecialize(f), @nospecialize(argtypes::Tuple);
                     audit_only::Bool=false)
    fname = _callable_name(f)
    tt = Tuple{Core.Typeof(f), argtypes...}
    matches = Base._methods_by_ftype(tt, -1, ctx.world)
    irs = try
        _get_ircode(f, argtypes; world=ctx.world, interp=ctx.interp)
    catch e
        m = try which(f, argtypes) catch; nothing end
        return VerificationReport(fname, m, argtypes,
            VerificationObligation[VerificationObligation(
                :inference, :failed, 0, m === nothing ? :unknown : m.file, m === nothing ? 0 : Int(m.line),
                "IRCode inference", "", String[sprint(showerror, e)])],
            String[], true)
    end
    if isempty(irs)
        m = try which(f, argtypes) catch; nothing end
        return VerificationReport(fname, m, argtypes,
            VerificationObligation[VerificationObligation(
                :inference, :failed, 0, m === nothing ? :unknown : m.file, m === nothing ? 0 : Int(m.line),
                "IRCode inference", "", String["no matching IRCode returned"])],
            String[], true)
    end

    if length(irs) == 1 && (matches === nothing || length(matches) <= 1)
        m = (matches !== nothing && length(matches) == 1) ? matches[1].method : (try which(f, argtypes) catch; nothing end)
        return _verify_single_ir(ctx, f, argtypes, m, irs[1].first::IRCode, irs[1].second, audit_only)
    end

    all_obls = VerificationObligation[]
    all_warns = String[]
    all_rc_ok = true
    first_m = (matches !== nothing && !isempty(matches)) ? matches[1].method : nothing
    for (k, pair) in enumerate(irs)
        ir_k = pair.first
        ir_k isa IRCode || continue
        mk = try
            li = ir_k.debuginfo
            (isdefined(li, :def) && li.def isa Method) ? li.def::Method :
            (matches !== nothing && k <= length(matches) ? matches[k].method : nothing)
        catch
            nothing
        end
        sub = _verify_single_ir(ctx, f, argtypes, mk, ir_k, pair.second, audit_only)
        append!(all_obls, sub.obligations)
        append!(all_warns, sub.warnings)
        all_rc_ok &= sub.rcjulia_ok
    end
    return VerificationReport(fname, first_m, argtypes, all_obls, all_warns, all_rc_ok)
end

"""
    verify(f, argtypes::Tuple; timeout_ms=2000) -> VerificationReport

Statically verify `f(argtypes...)` against its `@contract` (if any), all callee
`@requires` obligations, and all `@inbounds` bounds-check obligations by encoding
Julia's typed SSA `IRCode` directly to SMT-LIB2 (`AUFLIA` with exact modular
two's-complement wraparound) and discharging queries in Z3. Returns a
`VerificationReport` with concrete Z3 counterexamples on failure.
"""
function verify(@nospecialize(f), @nospecialize(argtypes::Tuple);
                world::UInt=Base.get_world_counter(),
                timeout_ms::Int=2000)
    ctx = VerifyContext(; world=world, timeout_ms=timeout_ms)
    return _verify_top(ctx, f, argtypes; audit_only=false)
end

"""
    audit_inbounds(f, argtypes::Tuple; timeout_ms=2000) -> VerificationReport

Read-only `@inbounds` auditor: verifies every `@inbounds`-elided bounds check in
`f(argtypes...)` via Z3 without requiring `@contract` annotations, surfacing
concrete counterexamples and aliasing suggestions for unproved sites.
"""
function audit_inbounds(@nospecialize(f), @nospecialize(argtypes::Tuple);
                        world::UInt=Base.get_world_counter(),
                        timeout_ms::Int=2000)
    ctx = VerifyContext(; world=world, timeout_ms=timeout_ms)
    return _verify_top(ctx, f, argtypes; audit_only=true)
end
