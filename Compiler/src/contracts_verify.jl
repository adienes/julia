# This file is a part of Julia. License is MIT: https://julialang.org/license

# Static `IRCode` -> SMT-LIB2 (`AUFLIA` with exact modular two's-complement wraparound)
# Contract Verifier & `@inbounds` Auditor backed by Z3.
# Included inside `module ContractsVerifier` under `Compiler` (alongside `TrimVerifier`).
# NOTE: During bootstrap this file is loaded during `Compiler.load_irshow!()` BEFORE
# `Base.Experimental.Contracts` is defined, so `Base.Experimental.Contracts` is
# resolved dynamically via `_contracts_mod()` inside functions rather than at top-level.

using Base
using ..Compiler: IRCode, CFG, BasicBlock, SSAValue, Argument, PhiNode, PiNode,
                  GotoNode, GotoIfNot, ReturnNode, EnterNode, QuoteNode,
                  Effects, ALWAYS_TRUE, ALWAYS_FALSE,
                  IR_FLAG_INBOUNDS, IR_FLAG_EFFECT_FREE, IR_FLAG_NOTHROW,
                  has_flag, block_for_inst, argextype, singleton_type, widenconst,
                  get_ci_mi, decode_effects, construct_domtree, dominates,
                  AbstractInterpreter, NativeInterpreter,
                  CachedMethodTable, InternalMethodTable, InferenceCache,
                  InferenceParams, OptimizationParams, CallInfo,
                  MethodCallResult, StmtInfo, AbsIntState,
                  hasgenerator, may_invoke_generator,
                  typeinf_ircode, userefs
using ..Compiler: Compiler as CC
using ..IRShow: buildLineInfoNode

CC.include(@__MODULE__, "contracts/interpreter.jl")
CC.include(@__MODULE__, "contracts/z3.jl")
CC.include(@__MODULE__, "contracts/rcjulia.jl")
CC.include(@__MODULE__, "contracts/cfg.jl")
CC.include(@__MODULE__, "contracts/symval.jl")
CC.include(@__MODULE__, "contracts/encoder.jl")
CC.include(@__MODULE__, "contracts/loops.jl")
CC.include(@__MODULE__, "contracts/obligations.jl")
CC.include(@__MODULE__, "contracts/driver.jl")
