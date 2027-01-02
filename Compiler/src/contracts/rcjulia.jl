# This file is a part of Julia. License is MIT: https://julialang.org/license

# IR inspection helpers and RCJulia per-specialization conformance checker.

function _stmt_location(ir::IRCode, idx::Int)
    try
        nodes = buildLineInfoNode(ir.debuginfo, ir.linetable, idx)
        if !isempty(nodes)
            ln = nodes[end]
            return (ln.file, Int(ln.line))
        end
    catch
    end
    try
        li = ir.debuginfo
        if isdefined(li, :def) && li.def isa Method
            return (li.def.file, Int(li.def.line))
        end
    catch
    end
    return (:unknown, 0)
end

function _resolve_callee(st, ir::IRCode)
    if Meta.isexpr(st, :call) && !isempty(st.args)
        f = st.args[1]
        st_f = try singleton_type(argextype(f, ir)) catch; nothing end
        st_f !== nothing && return st_f
        f isa GlobalRef && return isdefined(f.mod, f.name) ? getfield(f.mod, f.name) : nothing
        return f
    elseif Meta.isexpr(st, :invoke) && length(st.args) >= 2
        f = st.args[2]
        st_f = try singleton_type(argextype(f, ir)) catch; nothing end
        st_f !== nothing && return st_f
        f isa GlobalRef && return isdefined(f.mod, f.name) ? getfield(f.mod, f.name) : nothing
        return f
    end
    return nothing
end

function _call_args(st)
    if Meta.isexpr(st, :call) && length(st.args) >= 2
        return @view st.args[2:end]
    elseif Meta.isexpr(st, :invoke) && length(st.args) >= 3
        return @view st.args[3:end]
    end
    return Any[]
end

function _invoke_mi(st)
    Meta.isexpr(st, :invoke) && !isempty(st.args) || return nothing
    target = st.args[1]
    target isa Core.MethodInstance && return target
    target isa Core.CodeInstance && return get_ci_mi(target)
    return nothing
end

function _is_finite_quantifier_container(ir::IRCode, val)
    t = try widenconst(argextype(val, ir)) catch; Any end
    return t <: Array || t <: GenericMemory || t <: UnitRange
end

function _is_recognized_terminating_quantifier(st, ir::IRCode, @nospecialize(callee))
    args = _call_args(st)
    if callee === Base.checkbounds
        return length(args) >= 3 &&
               _is_finite_quantifier_container(ir, args[2]) &&
               (_is_finite_quantifier_container(ir, args[3]) ||
                (try widenconst(argextype(args[3], ir)) catch; Any end) <: Integer)
    elseif callee === Base.all || callee === Base.any
        if length(args) == 1
            return _is_finite_quantifier_container(ir, args[1])
        elseif length(args) == 2 && _is_finite_quantifier_container(ir, args[2])
            f_arg = try singleton_type(argextype(args[1], ir)) catch; nothing end
            f_arg === nothing && return false
            elT = try eltype(widenconst(argextype(args[2], ir))) catch; Any end
            elT === Any && return false
            peff = try _get_effects(f_arg, (elT,)) catch; return false end
            return peff.terminates
        end
    end
    return false
end

"""
    check_rcjulia(f, argtypes::Tuple) -> NamedTuple{(:ok, :reasons), Tuple{Bool, Vector{String}}}

Check whether the specialization `(f, argtypes)` conforms to the RCJulia static
specification subset (read-only, terminating, no task state, no runtime calls,
no `@ccall`/`foreigncall`). Recognizes finite-container `Base.checkbounds(Bool, A, I)`
and `Base.all`/`Base.any` over concrete `Array`/`Memory`/`UnitRange` containers with
terminating element predicates as terminating primitives.
"""
function check_rcjulia(@nospecialize(f), @nospecialize(argtypes::Tuple);
                       world::UInt=Base.get_world_counter())
    reasons = String[]
    eff = try
        _get_effects(f, argtypes; world=world)
    catch
        return (ok=false, reasons=["effect inference failed for specialization"])
    end
    if eff.effect_free !== ALWAYS_TRUE
        push!(reasons, "not provably effect-free (effect_free=$(eff.effect_free))")
    end
    if !eff.notaskstate
        push!(reasons, "depends on task state")
    end
    if !eff.nortcall
        push!(reasons, "contains runtime calls")
    end
    irs = try
        _get_ircode(f, argtypes; optimize_until="CC: COMPACT_1", world=world)
    catch
        Any[]
    end
    only_recognized_terminating = false
    if !isempty(irs) && irs[1].first isa IRCode
        ir = irs[1].first::IRCode
        has_foreign = false
        loops, irred, has_catch, _ = _analyze_cfg(ir)
        has_unrecognized_call = !isempty(loops) || !isempty(irred) || has_catch
        has_recognized_quant = false
        for i in 1:length(ir.stmts)
            st = ir.stmts.stmt[i]
            if Meta.isexpr(st, :foreigncall) || Meta.isexpr(st, :cfunction)
                has_foreign = true
                push!(reasons, "contains foreigncall/cfunction at %$i")
                break
            end
            callee = _resolve_callee(st, ir)
            if (Meta.isexpr(st, :call) || Meta.isexpr(st, :invoke)) &&
               _is_recognized_terminating_quantifier(st, ir, callee)
                has_recognized_quant = true
            elseif Meta.isexpr(st, :invoke)
                if !isempty(st.args) && st.args[1] isa Core.CodeInstance
                    ieff = decode_effects((st.args[1]::Core.CodeInstance).ipo_purity_bits)
                    ieff.terminates || (has_unrecognized_call = true)
                else
                    has_unrecognized_call = true
                end
            elseif Meta.isexpr(st, :call) && !(callee isa Core.Builtin || callee isa Core.IntrinsicFunction ||
                    callee === Base.mightalias || callee === Base.length || callee === Base.isempty ||
                    callee === Base.:(<=) || callee === Base.:(<) || callee === Base.:(>=) ||
                    callee === Base.:(>) || callee === Base.:(==) || callee === Base.:(!=) ||
                    callee === Base.:(!) || callee === Base.:(+) || callee === Base.:(-))
                has_unrecognized_call = true
            end
        end
        if !has_foreign && has_recognized_quant && !has_unrecognized_call
            only_recognized_terminating = true
        end
    end
    if !eff.terminates && !only_recognized_terminating
        push!(reasons, "not provably terminating")
    end
    return (ok=isempty(reasons), reasons=reasons)
end
