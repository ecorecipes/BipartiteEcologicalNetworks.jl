using Documenter
using EcologicalInterfaces
using BipartiteEcologicalNetworks

DocMeta.setdocmeta!(BipartiteEcologicalNetworks, :DocTestSetup,
                    :(using BipartiteEcologicalNetworks); recursive=true)

function tutorial_pages()
    dir = joinpath(@__DIR__, "src", "tutorials")
    isdir(dir) || return Pair{String,String}[]
    files = sort(filter(f -> endswith(f, ".md"), readdir(dir)))
    return map(files) do f
        title = f
        for line in eachline(joinpath(dir, f))
            m = match(r"^#\s+(.*)", line)
            if m !== nothing
                title = String(strip(m.captures[1]))
                break
            end
        end
        return title => "tutorials/" * f
    end
end

pages = Any["Home" => "index.md", "User Guide" => "guide.md"]
tutorials = tutorial_pages()
isempty(tutorials) || push!(pages, "Tutorials" => tutorials)
push!(pages, "API Reference" => "api.md")

has_commit = success(pipeline(`git -C $(@__DIR__) rev-parse HEAD`; stderr=devnull,
                              stdout=devnull))
ei_dir = pkgdir(EcologicalInterfaces)
remote_kw = if has_commit
    ei_remotes = ei_dir === nothing ? Dict{String,Any}() :
                 Dict{String,Any}(ei_dir => (Remotes.GitHub("ecorecipes",
                                                            "EcologicalInterfaces.jl"),
                                             "main"))
    (; repo=Remotes.GitHub("ecorecipes", "BipartiteEcologicalNetworks.jl"),
     remotes=ei_remotes)
else
    (; remotes=nothing)
end

makedocs(;
         remote_kw...,
         modules=[BipartiteEcologicalNetworks, EcologicalInterfaces],
         checkdocs=:exports,
         checkdocs_ignored_modules=[EcologicalInterfaces],
         warnonly=false,
         sitename="BipartiteEcologicalNetworks.jl",
         authors="Simon Frost",
         format=Documenter.HTML(;
                                prettyurls=get(ENV, "CI", "false") == "true",
                                canonical="https://ecorecipes.github.io/BipartiteEcologicalNetworks.jl",
                                repolink="https://github.com/ecorecipes/BipartiteEcologicalNetworks.jl",
                                edit_link="main",
                                size_threshold_warn=250 * 1024,
                                size_threshold=500 * 1024),
         pages=pages)

"--no-deploy" in ARGS || deploydocs(;
                                    repo="github.com/ecorecipes/BipartiteEcologicalNetworks.jl.git",
                                    devbranch="main")
