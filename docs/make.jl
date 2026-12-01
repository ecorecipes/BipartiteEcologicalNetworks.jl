using Documenter
using EcologicalInterfaces
using BipartiteEcologicalNetworks

DocMeta.setdocmeta!(BipartiteEcologicalNetworks, :DocTestSetup,
                    :(using BipartiteEcologicalNetworks); recursive=true)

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
         pages=["Home" => "index.md",
                "User Guide" => "guide.md",
                "API Reference" => "api.md"])

"--no-deploy" in ARGS || deploydocs(;
                                    repo="github.com/ecorecipes/BipartiteEcologicalNetworks.jl.git",
                                    devbranch="main")
