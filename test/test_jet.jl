using JET
using BipartiteEcologicalNetworks
using Test

@testset "JET static analysis" begin
    JET.test_package(
        BipartiteEcologicalNetworks;
        target_modules = (BipartiteEcologicalNetworks,),
        toplevel_logger = nothing,
    )
end
