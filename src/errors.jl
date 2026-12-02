# Typed exception hierarchy for BipartiteEcologicalNetworks.

"""
    BipartiteNetworkError <: Exception

Abstract root exception type for all domain, loading, dynamical, and extension errors
raised by `BipartiteEcologicalNetworks.jl`.
"""
abstract type BipartiteNetworkError <: Exception end

"""
    NetworkDomainError(parameter, value, detail)

Thrown when an interaction matrix, guild specification, null-model option, or structural
metric input lies outside its valid mathematical domain.
"""
struct NetworkDomainError <: BipartiteNetworkError
    parameter::Symbol
    value::Any
    detail::String
    function NetworkDomainError(parameter::Symbol, value, detail::AbstractString)
        return new(parameter, value, String(detail))
    end
end

function Base.showerror(io::IO, e::NetworkDomainError)
    print(io, "NetworkDomainError(", e.parameter, " = ", repr(e.value), "): ", e.detail)
    return nothing
end

"""
    NetworkLoadError(source, detail, cause=nothing)

Thrown when parsing, reading, or fetching an empirical ecological network (Mangal,
Web-of-Life, GloBI, or bundled fixtures) fails due to malformed syntax, missing fields,
or unreachable resources.
"""
struct NetworkLoadError <: BipartiteNetworkError
    source::Symbol
    detail::String
    cause::Any
    function NetworkLoadError(source::Symbol, detail::AbstractString, cause = nothing)
        return new(source, String(detail), cause)
    end
end

function Base.showerror(io::IO, e::NetworkLoadError)
    print(io, "NetworkLoadError(:", e.source, "): ", e.detail)
    if e.cause !== nothing
        print(io, " [caused by ", typeof(e.cause), ": ", sprint(showerror, e.cause), "]")
    end
    return nothing
end

"""
    MutualismDynamicsError(operation, detail)

Thrown when a mutualistic or multilayer ODE model, equilibrium search, structural
stability computation, or tipping analysis encounters invalid parameters or non-finite
states.
"""
struct MutualismDynamicsError <: BipartiteNetworkError
    operation::Symbol
    detail::String
    function MutualismDynamicsError(operation::Symbol, detail::AbstractString)
        return new(operation, String(detail))
    end
end

function Base.showerror(io::IO, e::MutualismDynamicsError)
    print(io, "MutualismDynamicsError(:", e.operation, "): ", e.detail)
    return nothing
end

"""
    MissingNetworkExtensionError(operation, package, detail="")

Thrown when an optional weak-dependency bridge (`DecisionAnalysis`, `CommunityMatrices`,
`FoodWebDynamics`, or `ResilienceCore`) is called before the corresponding package has been
loaded with `using`.
"""
struct MissingNetworkExtensionError <: BipartiteNetworkError
    operation::Symbol
    package::Symbol
    detail::String
    function MissingNetworkExtensionError(
            operation::Symbol, package::Symbol,
            detail::AbstractString = ""
        )
        msg = isempty(detail) ?
            "load `$package` (`using $package`) before calling `$operation`" :
            String(detail)
        return new(operation, package, msg)
    end
end

function Base.showerror(io::IO, e::MissingNetworkExtensionError)
    print(
        io, "MissingNetworkExtensionError(", e.operation, " requires ", e.package,
        "): ", e.detail
    )
    return nothing
end
