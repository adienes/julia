# This file is a part of Julia. License is MIT: https://julialang.org/license

# CFG natural loop detection, topological sorting, irreducible cycle detection,
# and structured `@boundscheck` region discovery.

struct NaturalLoop
    header::Int
    blocks::Set{Int}
    entry_preds::Vector{Int}
    back_preds::Vector{Int}
end

function _analyze_cfg(ir::IRCode)
    cfg = ir.cfg
    nbb = length(cfg.blocks)
    dom = construct_domtree(cfg)

    # Detect try/catch (`EnterNode` or virtual catch predecessor `0` on any block after entry block 1)
    has_catch = false
    for bb_idx in 1:nbb
        bb = cfg.blocks[bb_idx]
        if bb_idx > 1 && any(p -> p <= 0, bb.preds)
            has_catch = true
        end
        for idx in bb.stmts
            if ir.stmts.stmt[idx] isa EnterNode
                has_catch = true
            end
        end
    end

    # Identify all back-edges `(u => v)` where `dominates(dom, v, u)`
    back_edges = Set{Tuple{Int, Int}}()
    header_backs = Dict{Int, Vector{Int}}()
    for u in 1:nbb
        for v in cfg.blocks[u].succs
            if v >= 1 && dominates(dom, v, u)
                push!(back_edges, (u, v))
                push!(get!(header_backs, v, Int[]), u)
            end
        end
    end

    loops = NaturalLoop[]
    for (h, backs) in header_backs
        body = Set{Int}((h,))
        work = copy(backs)
        while !isempty(work)
            b = pop!(work)
            if !(b in body)
                push!(body, b)
                for p in cfg.blocks[b].preds
                    p <= 0 && continue
                    p in body || push!(work, p)
                end
            end
        end
        entries = Int[p for p in cfg.blocks[h].preds if p >= 1 && !(p in body)]
        push!(loops, NaturalLoop(h, body, entries, backs))
    end
    sort!(loops; by = l -> length(l.blocks))

    # Detect irreducible cycles via iterative 3-color DFS from block 1
    color = zeros(Int8, nbb)
    irred = Set{Int}()
    stack = Tuple{Int, Int}[(1, 1)]
    color[1] = 1
    while !isempty(stack)
        u, si = stack[end]
        succs = cfg.blocks[u].succs
        if si <= length(succs)
            stack[end] = (u, si + 1)
            v = succs[si]
            v <= 0 && continue
            if color[v] == 0
                color[v] = 1
                push!(stack, (v, 1))
            elseif color[v] == 1 && !dominates(dom, v, u)
                push!(irred, v)
                for k in length(stack):-1:1
                    b = stack[k][1]
                    push!(irred, b)
                    b == v && break
                end
            end
        else
            color[u] = 2
            pop!(stack)
        end
    end

    return loops, irred, has_catch, back_edges
end

# Topological order of `allowed_blocks` on the DAG (CFG with `back_edges` removed)
function _topo_sort_blocks(cfg::CFG, allowed::Set{Int}, back_edges::Set{Tuple{Int, Int}}, start_bb::Int)
    indeg = Dict{Int, Int}()
    for b in allowed
        indeg[b] = 0
    end
    for b in allowed
        for s in cfg.blocks[b].succs
            s in allowed || continue
            (b, s) in back_edges && continue
            indeg[s] += 1
        end
    end
    # Kahn's algorithm preferring `start_bb` first, then ascending block index
    ready = Int[]
    if haskey(indeg, start_bb) && indeg[start_bb] == 0
        push!(ready, start_bb)
    end
    for b in sort!(collect(allowed))
        b == start_bb && continue
        indeg[b] == 0 && push!(ready, b)
    end
    order = Int[]
    while !isempty(ready)
        u = popfirst!(ready)
        push!(order, u)
        for s in cfg.blocks[u].succs
            s in allowed || continue
            (u, s) in back_edges && continue
            indeg[s] -= 1
            if indeg[s] == 0
                push!(ready, s)
            end
        end
    end
    return order, length(order) == length(allowed)
end

struct BoundscheckSite
    throw_blocks::Vector{Int}
    is_checked::Bool
end

function _is_pure_nonthrowing_region_stmt(ir::IRCode, idx::Int)
    st = ir.stmts.stmt[idx]
    (st isa GotoNode || st isa GotoIfNot || st isa PhiNode || st isa PiNode ||
     st isa SSAValue || st isa Argument || st isa QuoteNode || st isa Bool ||
     st isa Integer || st === nothing) && return true
    if st isa ReturnNode
        return !isdefined(st, :val) # `unreachable` only
    end
    res_t = try widenconst(ir.stmts.type[idx]) catch; Any end
    res_t === Union{} && return true
    # Any non-`Union{}` call/invoke inside a `@boundscheck` region MUST be provably
    # effect-free AND nothrow (otherwise skipping it could skip a hidden throw!).
    return has_flag(ir.stmts.flag[idx], IR_FLAG_NOTHROW) &&
           has_flag(ir.stmts.flag[idx], IR_FLAG_EFFECT_FREE)
end

function _find_boundscheck_sites(ir::IRCode)
    cfg = ir.cfg
    sites = Dict{Int, BoundscheckSite}()
    region_of_bb = Dict{Int, Int}()
    use_counts = zeros(Int, length(ir.stmts))
    for i in 1:length(ir.stmts)
        for u in userefs(ir.stmts.stmt[i])
            v = u[]
            if v isa SSAValue && 1 <= v.id <= length(use_counts)
                use_counts[v.id] += 1
            end
        end
    end

    for (bb_idx, bb) in enumerate(cfg.blocks)
        for idx in bb.stmts
            st = ir.stmts.stmt[idx]
            Meta.isexpr(st, :boundscheck) || continue
            is_checked = isempty(st.args) ? true : (st.args[1] === true)
            use_counts[idx] == 1 || continue
            last_idx = last(bb.stmts)
            term = ir.stmts.stmt[last_idx]
            if term isa GotoIfNot && term.cond === SSAValue(idx) && bb_idx + 1 <= length(cfg.blocks)
                merge_bb = term.dest
                start_bb = bb_idx + 1
                region = Set{Int}()
                throws = Int[]
                work = Int[start_bb]
                valid = true
                while !isempty(work)
                    b = pop!(work)
                    b == merge_bb && continue
                    b in region && continue
                    push!(region, b)
                    for si in cfg.blocks[b].stmts
                        if !_is_pure_nonthrowing_region_stmt(ir, si)
                            valid = false
                            break
                        end
                    end
                    valid || break
                    succs = cfg.blocks[b].succs
                    if isempty(succs)
                        lt = ir.stmts.stmt[last(cfg.blocks[b].stmts)]
                        if lt isa ReturnNode && !isdefined(lt, :val)
                            push!(throws, b)
                        else
                            valid = false
                        end
                    else
                        for s in succs
                            s == merge_bb || push!(work, s)
                        end
                    end
                end
                if valid && !is_checked
                    for si in cfg.blocks[merge_bb].stmts
                        mst = ir.stmts.stmt[si]
                        mst isa PhiNode || continue
                        for e in mst.edges
                            if e in region
                                valid = false
                                break
                            end
                        end
                        valid || break
                    end
                end
                if valid && !isempty(throws)
                    site = BoundscheckSite(throws, is_checked)
                    sites[idx] = site
                    if !is_checked
                        for rb in region
                            region_of_bb[rb] = idx
                        end
                    end
                end
            end
        end
    end
    return sites, region_of_bb
end
