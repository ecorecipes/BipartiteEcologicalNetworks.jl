using Test
using BipartiteEcologicalNetworks
using EcologicalInterfaces: EcologicalInterfaces, AbstractEcologicalAction,
                            AbstractResilienceDefinition, AsymptoticResilience,
                            NoIntervention, RecoveryDebtResilience, ResilienceEstimate,
                            StructuralStabilityResilience, TransientReactivity,
                            apply_action, evaluate_resilience, no_intervention, outcome,
                            simulate, with_parameters
using LinearAlgebra: I, Symmetric, eigvals
using Random: Xoshiro
using Statistics: mean
using Tables: Tables

@testset "BipartiteEcologicalNetworks" begin
    include("test_errors.jl")
    include("test_types.jl")
    include("test_nestedness.jl")
    include("test_null_models.jl")
    include("test_specialization.jl")
    include("test_modularity.jl")
    include("test_mutualistic_ode.jl")
    include("test_hardening.jl")
    include("test_multilayer.jl")
    include("test_loaders.jl")
    include("test_interfaces.jl")
    include("test_docstrings.jl")
    include("test_aqua.jl")
end
