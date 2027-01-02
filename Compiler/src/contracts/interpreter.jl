# This file is a part of Julia. License is MIT: https://julialang.org/license

# Ephemeral `AbstractInterpreter`, IR lookup helpers, and public report types
# for `Compiler.ContractsVerifier`.

@inline _contracts_mod() = Base.Experimental.Contracts

function _contract_of(m::Method; world::UInt=Base.get_world_counter())
    isdefined(Base.Experimental, :Contracts) || return nothing
    return _contracts_mod().contract_of(m; world=world)
end

struct _ContractsCacheOwner end

struct _ContractsCodeCache
    dict::IdDict{Core.MethodInstance, Core.CodeInstance}
end
_ContractsCodeCache() = _ContractsCodeCache(IdDict{Core.MethodInstance, Core.CodeInstance}())

CC.get(cache::_ContractsCodeCache, mi::Core.MethodInstance, default) = get(cache.dict, mi, default)
CC.getindex(cache::_ContractsCodeCache, mi::Core.MethodInstance) = getindex(cache.dict, mi)
CC.haskey(cache::_ContractsCodeCache, mi::Core.MethodInstance) = haskey(cache.dict, mi)
CC.setindex!(cache::_ContractsCodeCache, ci::Core.CodeInstance, mi::Core.MethodInstance) = setindex!(cache.dict, ci, mi)

# Ephemeral `AbstractInterpreter` for modular contract verification: keeps callees with a
# registered `@contract` or `@axiom` as explicit `:invoke` boundaries instead of inlining
# or concrete-evaluating them, while leaving uncontracted callees (and `@propagate_inbounds`
# helpers) to inline normally. Uses a per-context ephemeral cache to avoid global cache
# pollution, stale cache entries when contracts are attached, and cross-thread contention.
struct ContractsInterpreter <: AbstractInterpreter
    world::UInt
    method_table::CachedMethodTable{InternalMethodTable}
    inf_cache::InferenceCache
    code_cache::_ContractsCodeCache
    inf_params::InferenceParams
    opt_params::OptimizationParams
end

function ContractsInterpreter(world::UInt = Base.get_world_counter())
    curr_max_world = Base.get_world_counter()
    if world == typemax(UInt)
        world = curr_max_world
    end
    mt = CachedMethodTable(InternalMethodTable(world))
    return ContractsInterpreter(world, mt, InferenceCache(), _ContractsCodeCache(),
                                InferenceParams(), OptimizationParams())
end

CC.InferenceParams(interp::ContractsInterpreter) = interp.inf_params
CC.OptimizationParams(interp::ContractsInterpreter) = interp.opt_params
CC.get_inference_world(interp::ContractsInterpreter) = interp.world
CC.get_inference_cache(interp::ContractsInterpreter) = interp.inf_cache
CC.cache_owner(::ContractsInterpreter) = _ContractsCacheOwner()
CC.code_cache(interp::ContractsInterpreter) = interp.code_cache
CC.method_table(interp::ContractsInterpreter) = interp.method_table
CC.may_discard_trees(::ContractsInterpreter) = false

function CC.src_inlining_policy(interp::ContractsInterpreter, mi::Core.MethodInstance,
                                @nospecialize(src), @nospecialize(info::CallInfo), stmt_flag::UInt32)
    if mi.def isa Method
        if hasgenerator(mi) && !may_invoke_generator(mi)
            return false
        end
        if _contract_of(mi.def::Method; world=interp.world) !== nothing
            return false
        end
    end
    return CC.src_inlining_policy(interp, src, info, stmt_flag)
end

function CC.bail_out_const_call(interp::ContractsInterpreter, result::MethodCallResult,
                                si::StmtInfo, match::Core.MethodMatch, sv::AbsIntState)
    if _contract_of(match.method; world=interp.world) !== nothing
        return true
    end
    return Base.@invoke CC.bail_out_const_call(interp::AbstractInterpreter, result::MethodCallResult,
                                               si::StmtInfo, match::Core.MethodMatch, sv::AbsIntState)
end

function _callable_name(@nospecialize(f))
    f isa Function && return nameof(f)
    f isa Type && return nameof(f)
    return nameof(typeof(f))
end

function _get_ircode(@nospecialize(f), @nospecialize(argtypes::Tuple);
                     optimize_until::Union{Int, String, Nothing}=nothing,
                     world::UInt=Base.get_world_counter(),
                     interp::AbstractInterpreter=NativeInterpreter(world))
    return Base.code_ircode(f, argtypes; interp=interp, optimize_until=optimize_until)
end

function _get_ircode_for_mi(mi::Core.MethodInstance;
                            optimize_until::Union{Int, String, Nothing}=nothing,
                            world::UInt=Base.get_world_counter(),
                            interp::AbstractInterpreter=NativeInterpreter(world))
    res = typeinf_ircode(interp, mi, optimize_until)
    res === nothing && return nothing
    return res # Pair{IRCode, Any}
end

function _get_effects(@nospecialize(f), @nospecialize(argtypes::Tuple);
                      world::UInt=Base.get_world_counter())
    return Base.infer_effects(f, argtypes; interp=NativeInterpreter(world))
end

struct VerificationObligation
    kind::Symbol              # :boundscheck | :inbounds_call | :callee_requires | :ensures | :modifies | :inference | :rcjulia
    status::Symbol            # :proved | :needs_precondition | :failed | :unknown | :trusted
    stmt_idx::Int
    file::Symbol
    line::Int
    need_desc::String
    suggestion::String
    provenance::Vector{String}
end

struct VerificationReport
    func_name::Symbol
    method::Union{Method, Nothing}
    argtypes::Tuple
    obligations::Vector{VerificationObligation}
    warnings::Vector{String}
    rcjulia_ok::Bool
end

struct VerifyContext
    world::UInt
    interp::ContractsInterpreter
    verify_stack::Set{Tuple{Method, Tuple}}
    memo::Dict{Tuple{Method, Tuple}, VerificationReport}
    hit_cycle::Base.RefValue{Bool}
    z3_path::String
    timeout_ms::Int
end

function VerifyContext(; world::UInt=Base.get_world_counter(),
                         z3_path::String=_find_z3(),
                         timeout_ms::Int=2000)
    return VerifyContext(world, ContractsInterpreter(world),
                         Set{Tuple{Method, Tuple}}(),
                         Dict{Tuple{Method, Tuple}, VerificationReport}(),
                         Ref(false), z3_path, timeout_ms)
end

function Base.show(io::IO, r::VerificationReport)
    n_proved = count(o -> o.status === :proved, r.obligations)
    n_needs  = count(o -> o.status === :needs_precondition, r.obligations)
    n_failed = count(o -> o.status === :failed, r.obligations)
    n_unkn   = count(o -> o.status === :unknown, r.obligations)
    n_trust  = count(o -> o.status === :trusted, r.obligations)
    trust_str = n_trust > 0 ? ", $n_trust trusted" : ""
    println(io, "VerificationReport for ", r.func_name, r.argtypes,
            " — ", length(r.obligations), " obligation(s): ",
            n_proved, " proved, ", n_needs, " needs precondition, ",
            n_failed, " failed, ", n_unkn, " unknown", trust_str)
    for o in r.obligations
        tag, color = o.status === :proved             ? ("PROVED", :green) :
                     o.status === :needs_precondition ? ("NEEDS ", :yellow) :
                     o.status === :unknown            ? ("UNKN  ", :yellow) :
                     o.status === :trusted            ? ("TRUST ", :magenta) :
                                                        ("FAILED", :red)
        print(io, "  ")
        printstyled(io, tag; bold=true, color=color)
        println(io, "  ", o.file, ":", o.line, "  (", o.kind, " %", o.stmt_idx, ")  needs ", o.need_desc)
        if !isempty(o.suggestion)
            printstyled(io, "          suggest: "; color=:yellow)
            println(io, o.suggestion)
        end
        for p in o.provenance
            println(io, "          ", p)
        end
    end
    for w in r.warnings
        printstyled(io, "  NOTE    "; color=:light_black)
        println(io, w)
    end
end
