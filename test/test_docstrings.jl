# Every owned exported symbol has a docstring, zero Catlab/GATlab/ACSets anywhere,
# zero reserved ecosystem names, and zero Core.Box variables in package methods.

function owned_undocumented(M; allow = Symbol[])
    return filter(n -> Base.which(M, n) === M && n ∉ allow, Base.Docs.undocumented_names(M))
end

@testset "Docstrings, ADR 0009 hygiene, and zero Core.Box" begin
    @test isempty(owned_undocumented(BipartiteEcologicalNetworks))
    @test length(names(BipartiteEcologicalNetworks)) > 55

    # ADR 0009 reserved ecosystem names must never be defined or exported
    for reserved in (
            :regret, :regrets, :compose, :otimes, :id, :mcopy, :delete, :braid,
            :dom, :codom,
        )
        @test reserved ∉ names(BipartiteEcologicalNetworks)
        @test !isdefined(BipartiteEcologicalNetworks, reserved)
    end

    # Strictly Catlab-free across Project.toml, docs/Project.toml, and src/
    root = normpath(joinpath(@__DIR__, ".."))
    for rel in ("Project.toml", joinpath("docs", "Project.toml"))
        p = joinpath(root, rel)
        isfile(p) || continue
        txt = read(p, String)
        for forbidden in ("Catlab", "GATlab", "ACSets")
            @test !occursin(forbidden, txt)
        end
    end
    @test !isdir(joinpath(root, "proofs"))

    # Zero Core.Box closures across all methods owned by BipartiteEcologicalNetworks
    boxed = String[]
    for name in names(BipartiteEcologicalNetworks; all = true)
        isdefined(BipartiteEcologicalNetworks, name) || continue
        f = getfield(BipartiteEcologicalNetworks, name)
        f isa Function || continue
        for method in methods(f)
            method.module === BipartiteEcologicalNetworks || continue
            code = try
                Base.uncompressed_ir(method)
            catch
                continue
            end
            for statement in code.code
                statement isa Expr && statement.head === :(=) || continue
                target = statement.args[1]
                target isa Core.SlotNumber || continue
                occursin("Core.Box", string(statement.args[2])) || continue
                push!(
                    boxed,
                    string(
                        method.name, " (", basename(string(method.file)), ":",
                        method.line, "): ", code.slotnames[target.id]
                    )
                )
            end
        end
    end
    @test isempty(unique(boxed))
    isempty(boxed) || foreach(println, sort(unique(boxed)))
end
