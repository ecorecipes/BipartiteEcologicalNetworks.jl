# Empirical network parsers, loaders, optional Downloads fetchers, and bundled fixtures
# for Web-of-Life, Mangal, GloBI, and Kéfi-style multilayer networks.

const _BUNDLED_FIXTURES = Dict{Symbol,Tuple{String,Symbol}}(:weboflife_pollination =>
                                                                ("weboflife_pollination.csv",
                                                                 :weboflife_csv),
                                                            :weboflife_pollination_json =>
                                                                ("weboflife_pollination.json",
                                                                 :weboflife_json),
                                                            :mangal_pollination =>
                                                                ("mangal_pollination.json",
                                                                 :mangal_json),
                                                            :globi_interactions =>
                                                                ("globi_interactions.tsv",
                                                                 :globi_tsv),
                                                            :kefi_intertidal =>
                                                                ("kefi_intertidal_multilayer.json",
                                                                 :multilayer_json))

# ------------------------------------------------------------------------------
# Internal CSV/TSV & JSON helpers
# ------------------------------------------------------------------------------

function _split_delimited_line(line::AbstractString, delim::Char)
    fields = String[]
    buf = IOBuffer()
    in_quotes = false
    i = firstindex(line)
    last_i = lastindex(line)
    while i <= last_i
        c = line[i]
        if c == '"'
            if in_quotes && i < last_i
                nxt = nextind(line, i)
                if line[nxt] == '"'
                    write(buf, '"')
                    i = nextind(line, nxt)
                    continue
                end
            end
            in_quotes = !in_quotes
        elseif c == delim && !in_quotes
            push!(fields, String(strip(String(take!(buf)))))
        else
            write(buf, c)
        end
        i = nextind(line, i)
    end
    push!(fields, String(strip(String(take!(buf)))))
    return fields
end

function _read_text_input(io_or_str)
    if io_or_str isa AbstractString
        return String(io_or_str)
    elseif io_or_str isa IO
        return read(io_or_str, String)
    else
        throw(ArgumentError("expected AbstractString or IO, got $(typeof(io_or_str))"))
    end
end

function _parse_json_safe(text::String, source::Symbol)
    try
        return JSON.parse(text)
    catch err
        throw(NetworkLoadError(source, "failed to parse JSON payload", err))
    end
end

function _map_interaction_layer(raw_type::AbstractString)
    s = lowercase(strip(String(raw_type)))
    if occursin("pollinat", s) || occursin("mutual", s) || occursin("visit", s) ||
       occursin("seed", s) || occursin("dispers", s)
        return (:mutualistic, :mutualistic)
    elseif occursin("eat", s) || occursin("prey", s) || occursin("predat", s) ||
           occursin("herbiv", s) || occursin("troph", s) || occursin("consum", s)
        return (:trophic, :trophic)
    elseif occursin("facil", s) || occursin("epiphyt", s) || occursin("refug", s) ||
           occursin("commens", s)
        return (:facilitative, :facilitative)
    elseif occursin("compet", s)
        return (:competitive, :competitive)
    elseif occursin("parasit", s) || occursin("antag", s) || occursin("pathog", s) ||
           occursin("infect", s)
        return (:antagonistic, :antagonistic)
    else
        clean_sym = Symbol(replace(isempty(s) ? "other" : s, r"[^a-z0-9_]+" => "_"))
        return (clean_sym, :other)
    end
end

function _is_binary_matrix(W::Matrix{Float64}; tol::Float64=1e-12)
    @inbounds for x in W
        (abs(x) <= tol || abs(x - 1.0) <= tol) || return false
    end
    return true
end

function _build_bipartite_from_weights(W::Matrix{Float64}, row_species::Vector{String},
                                       col_species::Vector{String}, row_guild::Symbol,
                                       col_guild::Symbol, binary,
                                       metadata::Dict{Symbol,Any})
    as_bin = if binary === :auto
        _is_binary_matrix(W)
    elseif binary isa Bool
        binary
    else
        throw(NetworkDomainError(:binary, binary, "binary must be :auto, true, or false"))
    end
    if as_bin
        return BipartiteNetwork(BitMatrix(W .> 0.0), row_species, col_species, row_guild,
                                col_guild, metadata)
    else
        return WeightedBipartiteNetwork(W, row_species, col_species, row_guild, col_guild,
                                        metadata)
    end
end

function _download_text(url::AbstractString, source::Symbol)
    buf = IOBuffer()
    try
        Downloads.download(String(url), buf)
    catch err
        throw(NetworkLoadError(source, "failed to download resource from $url", err))
    end
    txt = String(take!(buf))
    isempty(strip(txt)) &&
        throw(NetworkLoadError(source, "empty response received from $url"))
    return txt
end

# ------------------------------------------------------------------------------
# 1. Web-of-Life (CSV & JSON)
# ------------------------------------------------------------------------------

"""
    parse_weboflife_csv(io_or_str; row_guild=:plants, col_guild=:pollinators,
                        binary=:auto, metadata=Dict{Symbol,Any}())

Parse a Web-of-Life (`web-of-life.es`) rectangular CSV interaction matrix (header row of
column species names, first column of row species names, numeric cell weights).

When `binary=:auto` (default), returns a [`BipartiteNetwork`](@ref) if all entries lie in
``\\{0, 1\\}`` and a [`WeightedBipartiteNetwork`](@ref) otherwise. Throws
[`NetworkLoadError`](@ref) on malformed CSV syntax or non-numeric entries.
"""
function parse_weboflife_csv(io_or_str; row_guild::Symbol=:plants,
                             col_guild::Symbol=:pollinators, binary=:auto,
                             metadata::AbstractDict=Dict{Symbol,Any}())
    text = _read_text_input(io_or_str)
    raw_lines = split(replace(text, "\r\n" => "\n", "\r" => "\n"), '\n')
    lines = String[String(strip(l)) for l in raw_lines if !isempty(strip(l))]
    length(lines) >= 2 ||
        throw(NetworkLoadError(:weboflife,
                               "CSV must contain a header row and at least one species row"))

    header = _split_delimited_line(lines[1], ',')
    length(header) >= 2 ||
        throw(NetworkLoadError(:weboflife,
                               "CSV header must contain at least one column species"))
    col_species = String[isempty(h) ? "col_$j" : h for (j, h) in enumerate(header[2:end])]
    C = length(col_species)
    R = length(lines) - 1
    row_species = Vector{String}(undef, R)
    W = zeros(Float64, R, C)

    for (i, line) in enumerate(@view lines[2:end])
        fields = _split_delimited_line(line, ',')
        length(fields) == C + 1 ||
            throw(NetworkLoadError(:weboflife,
                                   "row $i has $(length(fields)) columns, expected $(C + 1)"))
        row_species[i] = isempty(fields[1]) ? "row_$i" : fields[1]
        for j in 1:C
            val = tryparse(Float64, fields[j + 1])
            (val === nothing || !isfinite(val) || val < 0.0) &&
                throw(NetworkLoadError(:weboflife,
                                       "invalid weight $(repr(fields[j + 1])) at row $i, col $j"))
            W[i, j] = val
        end
    end

    meta = _copy_metadata(metadata)
    meta[:source] = :weboflife
    meta[:format] = :csv
    return _build_bipartite_from_weights(W, row_species, col_species, row_guild, col_guild,
                                         binary, meta)
end

function _parse_weboflife_edgelist(records, row_guild::Symbol, col_guild::Symbol, binary,
                                   meta::Dict{Symbol,Any})
    isempty(records) &&
        throw(NetworkLoadError(:weboflife, "JSON interaction list is empty"))
    row_map = Dict{String,Int}()
    col_map = Dict{String,Int}()
    row_names = String[]
    col_names = String[]
    edges = Tuple{Int,Int,Float64}[]

    for (idx, rec) in enumerate(records)
        rec isa AbstractDict ||
            throw(NetworkLoadError(:weboflife, "interaction record $idx must be an object"))
        r_raw = get(rec, "species1",
                    get(rec, "plant", get(rec, "row", get(rec, "row_species", nothing))))
        c_raw = get(rec, "species2",
                    get(rec, "pollinator",
                        get(rec, "col", get(rec, "col_species", nothing))))
        (r_raw === nothing || c_raw === nothing) &&
            throw(NetworkLoadError(:weboflife,
                                   "interaction record $idx missing species1/species2 keys"))
        r_name = strip(String(r_raw))
        c_name = strip(String(c_raw))
        w_raw = get(rec, "connection_strength",
                    get(rec, "weight", get(rec, "frequency", get(rec, "value", 1.0))))
        w = w_raw isa Number ? Float64(w_raw) : tryparse(Float64, String(w_raw))
        (w === nothing || !isfinite(w) || w < 0.0) &&
            throw(NetworkLoadError(:weboflife,
                                   "invalid connection strength $(repr(w_raw)) in record $idx"))

        ri = get!(row_map, r_name) do
            push!(row_names, r_name)
            return length(row_names)
        end
        ci = get!(col_map, c_name) do
            push!(col_names, c_name)
            return length(col_names)
        end
        push!(edges, (ri, ci, w))
    end

    W = zeros(Float64, length(row_names), length(col_names))
    for (ri, ci, w) in edges
        W[ri, ci] += w
    end
    return _build_bipartite_from_weights(W, row_names, col_names, row_guild, col_guild,
                                         binary, meta)
end

"""
    parse_weboflife_json(io_or_str; row_guild=:plants, col_guild=:pollinators,
                         binary=:auto, metadata=Dict{Symbol,Any}())

Parse a Web-of-Life JSON interaction payload in either matrix format
(`{"row_species", "col_species", "matrix"}`) or interaction edge-list format
(`{"interactions": [{"species1", "species2", "connection_strength"}]}` or top-level array).
Throws [`NetworkLoadError`](@ref) on invalid JSON or missing fields.
"""
function parse_weboflife_json(io_or_str; row_guild::Symbol=:plants,
                              col_guild::Symbol=:pollinators, binary=:auto,
                              metadata::AbstractDict=Dict{Symbol,Any}())
    obj = _parse_json_safe(_read_text_input(io_or_str), :weboflife)
    meta = _copy_metadata(metadata)
    meta[:source] = :weboflife
    meta[:format] = :json

    if obj isa AbstractVector
        return _parse_weboflife_edgelist(obj, row_guild, col_guild, binary, meta)
    elseif obj isa AbstractDict
        haskey(obj, "network_name") && (meta[:network_name] = String(obj["network_name"]))
        rg = haskey(obj, "row_guild") ? Symbol(obj["row_guild"]) : row_guild
        cg = haskey(obj, "col_guild") ? Symbol(obj["col_guild"]) : col_guild
        if haskey(obj, "interactions")
            return _parse_weboflife_edgelist(obj["interactions"], rg, cg, binary, meta)
        elseif haskey(obj, "matrix")
            mat_rows = obj["matrix"]
            (mat_rows isa AbstractVector && !isempty(mat_rows)) ||
                throw(NetworkLoadError(:weboflife,
                                       "JSON \"matrix\" must be a non-empty array"))
            R = length(mat_rows)
            C = length(mat_rows[1])
            C > 0 || throw(NetworkLoadError(:weboflife, "JSON \"matrix\" has 0 columns"))
            W = Matrix{Float64}(undef, R, C)
            for i in 1:R
                length(mat_rows[i]) == C ||
                    throw(NetworkLoadError(:weboflife,
                                           "ragged matrix row $i in Web-of-Life JSON"))
                for j in 1:C
                    v = Float64(mat_rows[i][j])
                    (isfinite(v) && v >= 0.0) ||
                        throw(NetworkLoadError(:weboflife,
                                               "invalid matrix entry ($i, $j) = $v"))
                    W[i, j] = v
                end
            end
            rs = haskey(obj, "row_species") ?
                 String[String(x) for x in obj["row_species"]] :
                 _default_species_labels(R, rg)
            cs = haskey(obj, "col_species") ?
                 String[String(x) for x in obj["col_species"]] :
                 _default_species_labels(C, cg)
            return _build_bipartite_from_weights(W, rs, cs, rg, cg, binary, meta)
        else
            throw(NetworkLoadError(:weboflife,
                                   "Web-of-Life JSON object must contain \"interactions\" or \"matrix\""))
        end
    else
        throw(NetworkLoadError(:weboflife,
                               "Web-of-Life JSON root must be an object or array"))
    end
end

"""
    load_weboflife_network(path::AbstractString; format=:auto, kwargs...)

Load a Web-of-Life ecological network from a local CSV or JSON file at `path`.
"""
function load_weboflife_network(path::AbstractString; format::Symbol=:auto, kwargs...)
    isfile(path) ||
        throw(NetworkLoadError(:weboflife, "file not found: $path"))
    text = try
        read(path, String)
    catch err
        throw(NetworkLoadError(:weboflife, "failed to read file $path", err))
    end
    fmt = if format !== :auto
        format
    elseif endswith(lowercase(path), ".json")
        :json
    elseif endswith(lowercase(path), ".csv")
        :csv
    else
        s = lstrip(text)
        (!isempty(s) && (s[1] == '{' || s[1] == '[')) ? :json : :csv
    end
    if fmt === :csv
        return parse_weboflife_csv(text; kwargs...)
    elseif fmt === :json
        return parse_weboflife_json(text; kwargs...)
    else
        throw(NetworkLoadError(:weboflife, "unsupported format :$fmt (use :csv or :json)"))
    end
end

"""
    fetch_weboflife_network(network_name::AbstractString; url=nothing, format=:csv, kwargs...)

Fetch a Web-of-Life ecological network over HTTP using stdlib `Downloads` and parse it.
Throws [`NetworkLoadError`](@ref) if the network is unreachable or the payload is invalid.
"""
function fetch_weboflife_network(network_name::AbstractString;
                                 url::Union{Nothing,AbstractString}=nothing,
                                 format::Symbol=:csv, kwargs...)
    target_url = url === nothing ?
                 "https://www.web-of-life.es/download/$(network_name)_$(format == :json ? "json" : "csv").$(format)" :
                 String(url)
    text = _download_text(target_url, :weboflife)
    return format === :json ? parse_weboflife_json(text; kwargs...) :
           parse_weboflife_csv(text; kwargs...)
end

# ------------------------------------------------------------------------------
# 2. Mangal REST API JSON
# ------------------------------------------------------------------------------

function _mangal_node_label(node::AbstractDict, fallback_id)
    if haskey(node, "taxonomy") && node["taxonomy"] isa AbstractDict
        tname = get(node["taxonomy"], "name", nothing)
        tname !== nothing && !isempty(strip(String(tname))) && return strip(String(tname))
    end
    for key in ("original_name", "name", "taxon", "label")
        val = get(node, key, nothing)
        val !== nothing && !isempty(strip(String(val))) && return strip(String(val))
    end
    return string("node_", fallback_id)
end

"""
    parse_mangal_json(io_or_str; as=:auto, binary=:auto, row_guild=:plants,
                      col_guild=:pollinators, metadata=Dict{Symbol,Any}())

Parse a Mangal REST API v2 JSON payload (either a network object with `"nodes"` and
`"interactions"`, or a JSON array of interaction records with embedded `"node_from"` and
`"node_to"` objects).

- `as=:bipartite`: builds a [`BipartiteNetwork`](@ref) or [`WeightedBipartiteNetwork`](@ref)
  (using `node_to` as rows and `node_from` as columns for pollination/visitation webs, or
  splitting by `"guild"` when present).
- `as=:multilayer`: builds a [`MultilayerEcologicalNetwork`](@ref) partitioned by
  interaction `"type"`.
- `as=:auto` (default): returns a bipartite network if only a single bipartite interaction
  type is present (or two disjoint guilds), otherwise a [`MultilayerEcologicalNetwork`](@ref).

Throws [`NetworkLoadError`](@ref) on invalid JSON or missing fields.
"""
function parse_mangal_json(io_or_str; as::Symbol=:auto, binary=:auto,
                           row_guild::Symbol=:plants, col_guild::Symbol=:pollinators,
                           metadata::AbstractDict=Dict{Symbol,Any}())
    as in (:auto, :bipartite, :multilayer) ||
        throw(NetworkDomainError(:as, as, "as must be :auto, :bipartite, or :multilayer"))
    obj = _parse_json_safe(_read_text_input(io_or_str), :mangal)
    meta = _copy_metadata(metadata)
    meta[:source] = :mangal

    node_labels = Dict{Any,String}()
    node_guilds = Dict{Any,Symbol}()
    node_taxonomy = Dict{String,Any}()

    interactions = if obj isa AbstractVector
        obj
    elseif obj isa AbstractDict
        haskey(obj, "id") && (meta[:mangal_id] = obj["id"])
        haskey(obj, "name") && (meta[:network_name] = String(obj["name"]))
        haskey(obj, "description") && (meta[:description] = String(obj["description"]))
        if haskey(obj, "nodes") && obj["nodes"] isa AbstractVector
            for (k, nd) in enumerate(obj["nodes"])
                nd isa AbstractDict ||
                    throw(NetworkLoadError(:mangal, "node entry $k must be a JSON object"))
                nid = get(nd, "id", k)
                lbl = _mangal_node_label(nd, nid)
                node_labels[nid] = lbl
                if haskey(nd, "guild") && nd["guild"] !== nothing
                    node_guilds[nid] = Symbol(lowercase(strip(String(nd["guild"]))))
                end
                if haskey(nd, "taxonomy") && nd["taxonomy"] isa AbstractDict
                    node_taxonomy[lbl] = nd["taxonomy"]
                end
            end
        end
        haskey(obj, "interactions") ||
            throw(NetworkLoadError(:mangal, "Mangal JSON object missing \"interactions\""))
        obj["interactions"]
    else
        throw(NetworkLoadError(:mangal, "Mangal JSON root must be an object or array"))
    end

    (interactions isa AbstractVector && !isempty(interactions)) ||
        throw(NetworkLoadError(:mangal,
                               "Mangal \"interactions\" must be a non-empty array"))
    isempty(node_taxonomy) || (meta[:taxonomy] = node_taxonomy)

    # Extract normalised edge list: (from_lbl, to_lbl, type_str, weight)
    edges = Tuple{String,String,String,Float64}[]
    types_seen = Set{String}()
    from_set = Set{String}()
    to_set = Set{String}()

    for (idx, inter) in enumerate(interactions)
        inter isa AbstractDict ||
            throw(NetworkLoadError(:mangal, "interaction entry $idx must be a JSON object"))
        nf = get(inter, "node_from", nothing)
        nt = get(inter, "node_to", nothing)
        (nf === nothing || nt === nothing) &&
            throw(NetworkLoadError(:mangal,
                                   "interaction entry $idx missing \"node_from\" or \"node_to\""))
        from_lbl = if nf isa AbstractDict
            _mangal_node_label(nf, get(nf, "id", "from_$idx"))
        else
            get(node_labels, nf, string("node_", nf))
        end
        to_lbl = if nt isa AbstractDict
            _mangal_node_label(nt, get(nt, "id", "to_$idx"))
        else
            get(node_labels, nt, string("node_", nt))
        end
        itype = String(get(inter, "type", "mutualism"))
        w_raw = get(inter, "value", get(inter, "strength", get(inter, "weight", 1.0)))
        w = w_raw === nothing ? 1.0 :
            (w_raw isa Number ? Float64(w_raw) : tryparse(Float64, String(w_raw)))
        (w === nothing || !isfinite(w) || w < 0.0) &&
            throw(NetworkLoadError(:mangal,
                                   "invalid interaction value $(repr(w_raw)) at entry $idx"))
        push!(edges, (from_lbl, to_lbl, itype, w))
        push!(types_seen, lowercase(strip(itype)))
        push!(from_set, from_lbl)
        push!(to_set, to_lbl)
    end

    build_ml = if as === :multilayer
        true
    elseif as === :bipartite
        false
    else
        length(types_seen) > 1 || !isempty(intersect(from_set, to_set))
    end

    if !build_ml
        # Bipartite: targets (plants / resources) as rows, sources (pollinators / visitors) as cols
        row_names = sort(collect(to_set))
        col_names = sort(collect(from_set))
        rmap = Dict(s => i for (i, s) in enumerate(row_names))
        cmap = Dict(s => j for (j, s) in enumerate(col_names))
        W = zeros(Float64, length(row_names), length(col_names))
        for (f, t, _, w) in edges
            W[rmap[t], cmap[f]] += w
        end
        return _build_bipartite_from_weights(W, row_names, col_names, row_guild, col_guild,
                                             binary, meta)
    else
        sp_set = union(from_set, to_set)
        for lbl in values(node_labels)
            push!(sp_set, lbl)
        end
        species = sort(collect(sp_set))
        smap = Dict(s => i for (i, s) in enumerate(species))
        S = length(species)
        layer_mats = Dict{Symbol,Matrix{Float64}}()
        layer_kinds = Dict{Symbol,Symbol}()
        for (f, t, itype, w) in edges
            lname, lkind = _map_interaction_layer(itype)
            M = get!(layer_mats, lname) do
                layer_kinds[lname] = lkind
                return zeros(Float64, S, S)
            end
            # In trophic layers, consumer = node_from eats resource = node_to -> M[from, to]
            # In other layers, actor = node_from acts on target = node_to -> M[to, from]
            if lkind === :trophic
                M[smap[f], smap[t]] += w
            else
                M[smap[t], smap[f]] += w
                if lkind === :mutualistic
                    M[smap[f], smap[t]] += w
                end
            end
        end
        return MultilayerEcologicalNetwork(species, layer_mats; layer_kinds, metadata=meta)
    end
end

"""
    load_mangal_network(path::AbstractString; kwargs...)

Load a Mangal JSON ecological network from a local file at `path`.
"""
function load_mangal_network(path::AbstractString; kwargs...)
    isfile(path) || throw(NetworkLoadError(:mangal, "file not found: $path"))
    text = try
        read(path, String)
    catch err
        throw(NetworkLoadError(:mangal, "failed to read file $path", err))
    end
    return parse_mangal_json(text; kwargs...)
end

"""
    fetch_mangal_network(network_id::Integer;
                         base_url="https://mangal.io/api/v2", kwargs...)

Fetch a Mangal ecological network by `network_id` over HTTP using stdlib `Downloads` and
parse it via [`parse_mangal_json`](@ref). Throws [`NetworkLoadError`](@ref) on HTTP or
parse failure.
"""
function fetch_mangal_network(network_id::Integer;
                              base_url::AbstractString="https://mangal.io/api/v2",
                              kwargs...)
    url = string(rstrip(base_url, '/'), "/interaction?network_id=", Int(network_id))
    text = _download_text(url, :mangal)
    return parse_mangal_json(text; kwargs...)
end

# ------------------------------------------------------------------------------
# 3. GloBI (TSV & JSON)
# ------------------------------------------------------------------------------

function _globi_build_from_rows(rows::Vector{Tuple{String,String,String,Float64}};
                                as::Symbol=:auto, binary=:auto,
                                interaction_type::Union{Nothing,AbstractString}=nothing,
                                row_guild::Symbol=:plants, col_guild::Symbol=:pollinators,
                                meta::Dict{Symbol,Any}=Dict{Symbol,Any}())
    as in (:auto, :bipartite, :multilayer) ||
        throw(NetworkDomainError(:as, as, "as must be :auto, :bipartite, or :multilayer"))
    filtered = if interaction_type === nothing
        rows
    else
        want = lowercase(strip(String(interaction_type)))
        filter(r -> lowercase(strip(r[2])) == want, rows)
    end
    isempty(filtered) &&
        throw(NetworkLoadError(:globi, "no GloBI interaction rows remain after filtering"))

    types_seen = Set(lowercase(strip(r[2])) for r in filtered)
    src_set = Set(r[1] for r in filtered)
    tgt_set = Set(r[3] for r in filtered)

    build_ml = if as === :multilayer
        true
    elseif as === :bipartite
        false
    else
        length(types_seen) > 1 || !isempty(intersect(src_set, tgt_set))
    end

    if !build_ml
        # Target species as rows (e.g. plants), source species as columns (e.g. pollinators)
        row_names = sort(collect(tgt_set))
        col_names = sort(collect(src_set))
        rmap = Dict(s => i for (i, s) in enumerate(row_names))
        cmap = Dict(s => j for (j, s) in enumerate(col_names))
        W = zeros(Float64, length(row_names), length(col_names))
        for (src, _, tgt, w) in filtered
            W[rmap[tgt], cmap[src]] += w
        end
        return _build_bipartite_from_weights(W, row_names, col_names, row_guild, col_guild,
                                             binary, meta)
    else
        species = sort(collect(union(src_set, tgt_set)))
        smap = Dict(s => i for (i, s) in enumerate(species))
        S = length(species)
        layer_mats = Dict{Symbol,Matrix{Float64}}()
        layer_kinds = Dict{Symbol,Symbol}()
        for (src, itype, tgt, w) in filtered
            lname, lkind = _map_interaction_layer(itype)
            M = get!(layer_mats, lname) do
                layer_kinds[lname] = lkind
                return zeros(Float64, S, S)
            end
            if lkind === :trophic
                M[smap[src], smap[tgt]] += w
            else
                M[smap[tgt], smap[src]] += w
                if lkind === :mutualistic
                    M[smap[src], smap[tgt]] += w
                end
            end
        end
        return MultilayerEcologicalNetwork(species, layer_mats; layer_kinds, metadata=meta)
    end
end

"""
    parse_globi_tsv(io_or_str; as=:auto, binary=:auto, interaction_type=nothing,
                    row_guild=:plants, col_guild=:pollinators, metadata=Dict{Symbol,Any}())

Parse a GloBI (Global Biotic Interactions) tab-separated edge list containing
`sourceTaxonName`, `interactionTypeName`, and `targetTaxonName` (with optional `weight` or
`count` column).

Automatically returns a bipartite network when a single bipartite interaction type is
present (or `as=:bipartite`), or a [`MultilayerEcologicalNetwork`](@ref) when multiple
interaction types span a shared species pool (or `as=:multilayer`). Throws
[`NetworkLoadError`](@ref) on missing required columns or malformed weights.
"""
function parse_globi_tsv(io_or_str; as::Symbol=:auto, binary=:auto,
                         interaction_type::Union{Nothing,AbstractString}=nothing,
                         row_guild::Symbol=:plants, col_guild::Symbol=:pollinators,
                         metadata::AbstractDict=Dict{Symbol,Any}())
    text = _read_text_input(io_or_str)
    raw_lines = split(replace(text, "\r\n" => "\n", "\r" => "\n"), '\n')
    lines = String[String(l) for l in raw_lines if !isempty(strip(l))]
    length(lines) >= 2 ||
        throw(NetworkLoadError(:globi,
                               "GloBI TSV must contain a header row and at least one interaction row"))
    header = _split_delimited_line(lines[1], '\t')
    col_idx = Dict(lowercase(h) => k for (k, h) in enumerate(header))

    src_col = get(col_idx, "sourcetaxonname", get(col_idx, "source_taxon_name", 0))
    int_col = get(col_idx, "interactiontypename", get(col_idx, "interaction_type", 0))
    tgt_col = get(col_idx, "targettaxonname", get(col_idx, "target_taxon_name", 0))
    w_col = get(col_idx, "weight", get(col_idx, "count", get(col_idx, "value", 0)))

    (src_col > 0 && int_col > 0 && tgt_col > 0) ||
        throw(NetworkLoadError(:globi,
                               "GloBI TSV header must include sourceTaxonName, interactionTypeName, and targetTaxonName"))

    rows = Tuple{String,String,String,Float64}[]
    for (idx, line) in enumerate(@view lines[2:end])
        fields = _split_delimited_line(line, '\t')
        max_need = max(src_col, int_col, tgt_col, w_col)
        length(fields) >= max_need ||
            throw(NetworkLoadError(:globi,
                                   "GloBI TSV row $idx has $(length(fields)) columns, expected at least $max_need"))
        src = fields[src_col]
        itype = fields[int_col]
        tgt = fields[tgt_col]
        (isempty(src) || isempty(tgt)) && continue
        w = if w_col > 0 && !isempty(fields[w_col])
            parsed = tryparse(Float64, fields[w_col])
            (parsed === nothing || !isfinite(parsed) || parsed < 0.0) &&
                throw(NetworkLoadError(:globi,
                                       "invalid weight $(repr(fields[w_col])) at GloBI TSV row $idx"))
            parsed
        else
            1.0
        end
        push!(rows, (src, itype, tgt, w))
    end

    meta = _copy_metadata(metadata)
    meta[:source] = :globi
    meta[:format] = :tsv
    return _globi_build_from_rows(rows; as, binary, interaction_type, row_guild, col_guild,
                                  meta)
end

"""
    parse_globi_json(io_or_str; as=:auto, binary=:auto, interaction_type=nothing,
                     row_guild=:plants, col_guild=:pollinators, metadata=Dict{Symbol,Any}())

Parse a GloBI JSON response in either columnar API format (`{"columns": [...], "data": [[...]]}`)
or array-of-objects format (`[{"source_taxon_name", "interaction_type", "target_taxon_name"}]`).
"""
function parse_globi_json(io_or_str; as::Symbol=:auto, binary=:auto,
                          interaction_type::Union{Nothing,AbstractString}=nothing,
                          row_guild::Symbol=:plants, col_guild::Symbol=:pollinators,
                          metadata::AbstractDict=Dict{Symbol,Any}())
    obj = _parse_json_safe(_read_text_input(io_or_str), :globi)
    rows = Tuple{String,String,String,Float64}[]

    if obj isa AbstractDict && haskey(obj, "columns") && haskey(obj, "data")
        cols = [lowercase(strip(String(c))) for c in obj["columns"]]
        cmap = Dict(c => k for (k, c) in enumerate(cols))
        sc = get(cmap, "source_taxon_name", get(cmap, "sourcetaxonname", 0))
        ic = get(cmap, "interaction_type", get(cmap, "interactiontypename", 0))
        tc = get(cmap, "target_taxon_name", get(cmap, "targettaxonname", 0))
        wc = get(cmap, "weight", get(cmap, "count", get(cmap, "number_of_interactions", 0)))
        (sc > 0 && ic > 0 && tc > 0) ||
            throw(NetworkLoadError(:globi,
                                   "GloBI JSON columns must contain source_taxon_name, interaction_type, and target_taxon_name"))
        for (idx, row) in enumerate(obj["data"])
            row isa AbstractVector ||
                throw(NetworkLoadError(:globi, "GloBI JSON data row $idx must be an array"))
            src = strip(String(row[sc]))
            itype = strip(String(row[ic]))
            tgt = strip(String(row[tc]))
            w = wc > 0 && wc <= length(row) && row[wc] !== nothing ? Float64(row[wc]) : 1.0
            (isfinite(w) && w >= 0.0) ||
                throw(NetworkLoadError(:globi, "invalid weight $w at GloBI JSON row $idx"))
            push!(rows, (src, itype, tgt, w))
        end
    elseif obj isa AbstractVector
        for (idx, rec) in enumerate(obj)
            rec isa AbstractDict ||
                throw(NetworkLoadError(:globi, "GloBI JSON record $idx must be an object"))
            src_raw = get(rec, "source_taxon_name", get(rec, "sourceTaxonName", nothing))
            int_raw = get(rec, "interaction_type", get(rec, "interactionTypeName", nothing))
            tgt_raw = get(rec, "target_taxon_name", get(rec, "targetTaxonName", nothing))
            (src_raw === nothing || int_raw === nothing || tgt_raw === nothing) &&
                throw(NetworkLoadError(:globi,
                                       "GloBI JSON record $idx missing source/interaction/target taxon fields"))
            w_raw = get(rec, "weight", get(rec, "count", 1.0))
            w = w_raw === nothing ? 1.0 : Float64(w_raw)
            (isfinite(w) && w >= 0.0) ||
                throw(NetworkLoadError(:globi,
                                       "invalid weight $w at GloBI JSON record $idx"))
            push!(rows,
                  (strip(String(src_raw)), strip(String(int_raw)), strip(String(tgt_raw)),
                   w))
        end
    else
        throw(NetworkLoadError(:globi,
                               "GloBI JSON must be a {\"columns\", \"data\"} object or array of records"))
    end

    meta = _copy_metadata(metadata)
    meta[:source] = :globi
    meta[:format] = :json
    return _globi_build_from_rows(rows; as, binary, interaction_type, row_guild, col_guild,
                                  meta)
end

"""
    load_globi_network(path::AbstractString; format=:auto, kwargs...)

Load a GloBI interaction dataset from a local TSV or JSON file at `path`.
"""
function load_globi_network(path::AbstractString; format::Symbol=:auto, kwargs...)
    isfile(path) || throw(NetworkLoadError(:globi, "file not found: $path"))
    text = try
        read(path, String)
    catch err
        throw(NetworkLoadError(:globi, "failed to read file $path", err))
    end
    fmt = if format !== :auto
        format
    elseif endswith(lowercase(path), ".json")
        :json
    elseif endswith(lowercase(path), ".tsv")
        :tsv
    else
        s = lstrip(text)
        (!isempty(s) && (s[1] == '{' || s[1] == '[')) ? :json : :tsv
    end
    if fmt === :tsv
        return parse_globi_tsv(text; kwargs...)
    elseif fmt === :json
        return parse_globi_json(text; kwargs...)
    else
        throw(NetworkLoadError(:globi, "unsupported format :$fmt (use :tsv or :json)"))
    end
end

"""
    fetch_globi_network(; source_taxon=nothing, target_taxon=nothing,
                        interaction_type=nothing, url=nothing, kwargs...)

Fetch biotic interaction records from the GloBI REST API over HTTP using stdlib `Downloads`
and parse them via [`parse_globi_json`](@ref). Throws [`NetworkLoadError`](@ref) on HTTP
or parse failure.
"""
function fetch_globi_network(; source_taxon::Union{Nothing,AbstractString}=nothing,
                             target_taxon::Union{Nothing,AbstractString}=nothing,
                             interaction_type::Union{Nothing,AbstractString}=nothing,
                             url::Union{Nothing,AbstractString}=nothing, kwargs...)
    target_url = if url !== nothing
        String(url)
    else
        params = String[]
        source_taxon !== nothing && push!(params, "sourceTaxon=$(source_taxon)")
        target_taxon !== nothing && push!(params, "targetTaxon=$(target_taxon)")
        interaction_type !== nothing && push!(params, "interactionType=$(interaction_type)")
        isempty(params) &&
            throw(NetworkLoadError(:globi,
                                   "provide url or at least one of source_taxon, target_taxon, interaction_type"))
        "https://api.globalbioticinteractions.org/interaction?" * join(params, "&")
    end
    text = _download_text(target_url, :globi)
    return parse_globi_json(text; interaction_type, kwargs...)
end

# ------------------------------------------------------------------------------
# 4. Bundled offline fixtures (including Kéfi multilayer JSON)
# ------------------------------------------------------------------------------

function _parse_multilayer_json(text::String)
    obj = _parse_json_safe(text, :bundled)
    (obj isa AbstractDict && haskey(obj, "species") && haskey(obj, "layers")) ||
        throw(NetworkLoadError(:bundled,
                               "multilayer JSON must contain \"species\" and \"layers\""))
    species = String[String(s) for s in obj["species"]]
    S = length(species)
    smap = Dict(s => i for (i, s) in enumerate(species))
    layers = InteractionLayer[]
    for lobj in obj["layers"]
        lname = Symbol(lobj["name"])
        lkind = Symbol(get(lobj, "kind", String(lname)))
        ldir = Bool(get(lobj, "directed", true))
        M = zeros(Float64, S, S)
        for edge in lobj["edges"]
            u = smap[String(edge[1])]
            v = smap[String(edge[2])]
            w = length(edge) >= 3 ? Float64(edge[3]) : 1.0
            M[u, v] += w
        end
        lmeta = Dict{Symbol,Any}()
        haskey(lobj, "description") && (lmeta[:description] = String(lobj["description"]))
        push!(layers, InteractionLayer(lname, M; kind=lkind, directed=ldir, metadata=lmeta))
    end
    coupling = if haskey(obj, "interlayer_coupling")
        rows = obj["interlayer_coupling"]
        L = length(rows)
        Cmat = Matrix{Float64}(undef, L, L)
        for i in 1:L, j in 1:L
            Cmat[i, j] = Float64(rows[i][j])
        end
        Cmat
    else
        nothing
    end
    meta = Dict{Symbol,Any}(:source => :bundled)
    haskey(obj, "name") && (meta[:name] = String(obj["name"]))
    haskey(obj, "reference") && (meta[:reference] = String(obj["reference"]))
    return MultilayerEcologicalNetwork(species, layers; interlayer_coupling=coupling,
                                       metadata=meta)
end

"""
    bundled_network_names() -> Vector{Symbol}

Return the sorted list of bundled offline ecological network fixture names accepted by
[`load_bundled_network`](@ref).
"""
bundled_network_names() = sort(collect(keys(_BUNDLED_FIXTURES)))

"""
    load_bundled_network(name::Symbol; kwargs...)

Load one of the realistic offline ecological network fixtures bundled in `data/fixtures/`:

- `:weboflife_pollination`: Mediterranean shrubland plant–pollinator visitation CSV (10 × 12).
- `:weboflife_pollination_json`: Alpine meadow plant–pollinator Web-of-Life JSON (6 × 6).
- `:mangal_pollination`: Temperate meadow plant–pollinator Mangal v2 JSON (6 × 7).
- `:globi_interactions`: Multi-interaction GloBI TSV (`pollinates`, `eats`, `facilitates`,
  `competesWith`).
- `:kefi_intertidal`: Kéfi-style Chilean rocky intertidal 3-layer network (`:trophic`,
  `:facilitative`, `:competitive`; 14 species).
"""
function load_bundled_network(name::Symbol; kwargs...)
    haskey(_BUNDLED_FIXTURES, name) ||
        throw(NetworkLoadError(:bundled,
                               "unknown bundled network :$name (available: $(bundled_network_names()))"))
    fname, kind = _BUNDLED_FIXTURES[name]
    path = normpath(joinpath(@__DIR__, "..", "data", "fixtures", fname))
    isfile(path) ||
        throw(NetworkLoadError(:bundled, "bundled fixture file missing at $path"))
    if kind === :weboflife_csv
        return load_weboflife_network(path; format=:csv, kwargs...)
    elseif kind === :weboflife_json
        return load_weboflife_network(path; format=:json, kwargs...)
    elseif kind === :mangal_json
        return load_mangal_network(path; kwargs...)
    elseif kind === :globi_tsv
        return load_globi_network(path; format=:tsv, kwargs...)
    elseif kind === :multilayer_json
        return _parse_multilayer_json(read(path, String))
    else
        throw(NetworkLoadError(:bundled, "unsupported fixture kind :$kind"))
    end
end
