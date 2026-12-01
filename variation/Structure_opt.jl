using Flux
using Distributions
using LinearAlgebra
using Plots
using JLD2


###Defining abstract types for phi_dot and for the action#################
abstract type PhidBasis end

evaluatep(phi::Vector{Float64}, basis::PhidBasis, i::Int) = error("evaluate not implemented for basis of type")
evaluatep_dphi(phi::Float64, basis::PhidBasis, i::Int) = error("evaluate_dphi not implemented for basis of type $(typeof(basis))")

abstract type SActionBasis end

evaluates(phi::Vector{Float64}, basis::SActionBasis, i::Int) = error("evaluate not implemented for basis of type")
evaluates_dphi(phi::Float64, basis::SActionBasis, i::Int) = error("evaluate_dphi not implemented for basis of type $(typeof(basis))")


abstract type ActionBasis end

evaluatea(phi::Vector{Float64}, k::Vector{Float64}, basis::ActionBasis) = error("evaluate not implemented for basis of type $(typeof(basis))")
evaluatea_dphi(phi::Vector{Float64}, k::Vector{Float64}, basis::ActionBasis) = error("evaluate_dphi not implemented for basis of type $(typeof(basis))")


abstract type CoefficientBasis end

evaluatec(t::Float64, basis::CoefficientBasis, i::Int) = error("evaluate not implemented for basis of type $(typeof(basis))")
evaluatec_dphi(t::Float64, basis::CoefficientBasis, i::Int) = error("evaluate_dphi not implemented for basis of type $(typeof(basis))")


###Defining basis types for phi_dot##############

#sinbasis#
struct SinBasis <: PhidBasis
    n_elements::Int 

    frequencies::Vector{Float64}
    
    function SinBasis(n::Int)
        n_elements = n
        frequencies = [i for i in 1:n_elements-1]
        new(n, frequencies)
    end

end

function evaluatep(phi::Vector{Float64}, basis::SinBasis)
    freq = [sin.(ω * phi) for ω in basis.frequencies]
    pushfirst!(freq,identity.(phi))
    return hcat(freq...)
end

function evaluatep_dphi(phi::Vector{Float64}, basis::SinBasis)
    freq = [ω*cos.(ω*phi) for ω in basis.frequencies]
    pushfirst!(freq,ones(length(phi)))
    return hcat(freq...)
end

#a = SinBasis(4)
#println(evaluatep([1.0,2.0],a))

#a = SinBasis(4)
#println(evaluatep_dphi([1.0,2.0],a))

#polybasis#
struct PolyBasis <: PhidBasis
    n_elements::Int 

    degrees::Vector{Float64}
    
    function PolyBasis(n::Int)
        n_elements = n
        degrees = [2*i-1 for i in 1:n_elements]
        new(n, degrees)
    end
end

function evaluatep(phi::Vector{Float64}, basis::PolyBasis)
    return hcat([phi.^d for d in basis.degrees]...)
end

function evaluatep_dphi(phi::Vector{Float64}, basis::PolyBasis)
    return hcat([d*phi.^(d-1) for d in basis.degrees]...)
end

#robust polybasis

struct RPolyBasis <: PhidBasis
    n_elements::Int

    degrees::Vector{Float64}
    
    function RPolyBasis(n::Int)
        n_elements = n
        degrees = [2*i-1 for i in 1:n_elements]
        new(n, degrees)
    end
end

function evaluatep(phi::Vector{Float64}, basis::RPolyBasis)
    m = maximum(abs.(phi))
    phi_m = phi/m
    return hcat([phi_m.^d for d in basis.degrees]...)
end

function evaluatep_dphi(phi::Vector{Float64}, basis::RPolyBasis)
    m = maximum(abs.(phi))
    phi_m = phi/m
    return hcat([d*phi_m.^(d-1) for d in basis.degrees]...)
end

#Defining concrete basis choices for the action path######
struct PolyAction <: ActionBasis
    n_elements::Int 
    k::Vector{Float64}
    s::Vector{Float64}
    degrees::Vector{Int64}
    relevance::Vector{BitVector}
    
    #Instead of specifying directly the number of basis elements, we do
    #so indirectly by specifying k, which is basically a vector with all
    #values of lambda^(i)_1, that is, the constants of our target distribution
    function PolyAction(k::Vector{Float64})
        n_elements = length(k)
        degrees = [2*i for i in 1:n_elements]

        relevance = [k .== 0.0]

        s = k[k.==0.0] .= 1.0

        new(n_elements, s, k, degrees, relevance)
    end
end

function evaluatea(phi::Vector{Float64}, basis::PolyAction)
    return hcat([basis.s[Int64(d/2)]*phi.^(d) for d in basis.degrees]...)
end

function evaluatea_dphi(phi::Vector{Float64}, basis::PolyAction)
    return hcat([basis.s[Int64(d/2)]*d*phi.^(d-1) for d in basis.degrees]...)
end


#k = [3.0, 4.0, 0.0, 0.0]
#ex1 = PolyAction(k)
#print(evaluatea([3.0, 2.0, 5.0], ex1))
#print(ex1.relevance)





struct SPolyAction <: SActionBasis
    n_elements::Int 

    degrees::Vector{Float64}
    
    function SPolyAction(n::Int)
        n_elements = n
        degrees = [2*i for i in 1:n_elements]
        new(n, degrees)
    end
end

function evaluates(phi::Vector{Float64}, basis::SPolyAction)
    return hcat([phi.^d for d in basis.degrees]...)
end

function evaluates_dphi(phi::Vector{Float64}, basis::SPolyAction)
    return hcat([d*phi.^(d-1) for d in basis.degrees]...)
end


struct SCosAction <: SActionBasis
    n_elements::Int 

    frequencies::Vector{Float64}
    
    function SCosAction(n::Int)
        n_elements = n
        frequencies = [i for i in 1:n_elements]
        new(n, frequencies)
    end
end

function evaluates(phi::Vector{Float64}, basis::SCosAction)
    freq = [cos.(ω*phi) for ω in basis.frequencies]
    return hcat(freq...)
end

function evaluates_dphi(phi::Vector{Float64}, basis::SCosAction)
    freq = [-ω*sin.(ω*phi) for ω in basis.frequencies]
    return hcat(freq...)
end



struct SCosAction2 <: SActionBasis
    n_elements::Int 

    frequencies::Vector{Float64}
    
    function SCosAction2(n::Int)
        n_elements = n
        frequencies = [i for i in 1:n_elements-1]
        new(n, frequencies)
    end
end

function evaluates(phi::Vector{Float64}, basis::SCosAction2)
    freq = [cos.(ω*phi) for ω in basis.frequencies]
    pushfirst!(freq,identity.(phi.^2))
    return hcat(freq...)
end

function evaluates_dphi(phi::Vector{Float64}, basis::SCosAction2)
    freq = [-ω*sin.(ω*phi) for ω in basis.frequencies]
    pushfirst!(freq,identity.(2*phi))
    return hcat(freq...)
end


#Defining time basis choices for the coefficients of the action expansion###

struct SinCoeff <: CoefficientBasis
    n_elements::Int 

    frequencies::Vector{Float64}
    
    function SinCoeff(n::Int)
        n_elements = n
        frequencies = [i for i in 1:n_elements-1]
        new(n, frequencies)
    end

end

function evaluatec(t::Vector{Float64}, basis::SinCoeff)
    freq = [sin.(π*ω * t) for ω in basis.frequencies]
    pushfirst!(freq,identity.(t.*(t.-1)))
    return hcat(freq...)
end

function evaluatec_dt(t::Vector{Float64}, basis::SinCoeff)
    freq = [π*ω*cos.(π*ω*t) for ω in basis.frequencies] 
    pushfirst!(freq,(2*t .- 1))
    return hcat(freq...)
end


struct SinCoeff2 <: CoefficientBasis
    n_elements::Int 

    frequencies::Vector{Float64}
    
    function SinCoeff2(n::Int)
        n_elements = n
        frequencies = [i for i in 1:n_elements-1]
        new(n, frequencies)
    end

end

function evaluatec(t::Vector{Float64}, basis::SinCoeff2)
    freq = [sin.(π*ω * t) for ω in basis.frequencies]
    pushfirst!(freq,identity.(t.-1))
    return hcat(freq...)
end

function evaluatec_dt(t::Vector{Float64}, basis::SinCoeff2)
    freq = [π*ω*cos.(π*ω*t) for ω in basis.frequencies] 
    pushfirst!(freq,ones(length(t)))
    return hcat(freq...)
end

struct TsCoeff <: CoefficientBasis
    n_elements::Int

    function TsCoeff(n::Int)
        n_elements = n
        new(n)
    end
end

function evaluatec(t::Vector{Float64}, basis::TsCoeff)
    polynom = Vector{Vector{Float64}}()
    push!(polynom, 1.0*ones(length(t)))

    if basis.n_elements >= 2
        push!(polynom, t)

        if basis.n_elements >= 3
            for i in 3:basis.n_elements
                push!(polynom, 2*t.*polynom[i-1] - polynom[i-2])
            end
        end
    end

    return 1 .- hcat(polynom...)
end

function evaluatec_dt(t::Vector{Float64}, basis::TsCoeff)
    polynom = Vector{Vector{Float64}}()
    push!(polynom, 1.0*ones(length(t)))

    if basis.n_elements >= 2
        push!(polynom, t)

        if basis.n_elements >= 3
            for i in 3:basis.n_elements
                push!(polynom, 2*t.*polynom[i-1] - polynom[i-2])
            end
        end
    end

    polynom_dt = Vector{Vector{Float64}}()
    push!(polynom_dt, 0.0*ones(length(t)))

    if basis.n_elements >= 2
        push!(polynom_dt, ones(length(t)))

        if basis.n_elements >= 3
            for i in 3:basis.n_elements
                push!(polynom_dt, 2*polynom[i-1] + 2*t.*polynom_dt[i-1] - polynom_dt[i-2])
            end
        end
    end

    return -hcat(polynom_dt...)
end


