using JLD2
using Plots
using QuadGK

#@load "S_cos1" S_cos1
#@load "S_cos2" S_cos2
#@load "S_cos3" S_cos3
#@load "S_cos4" S_cos4
#@load "S_cos5" S_cos5
#@load "S_cos6" S_cos6
#@load "S_cos7" S_cos7
#@load "S_cos8" S_cos8
#@load "S_cos9" S_cos9
#@load "S_cos10" S_cos10
#@load "S_cos11" S_cos11
#@load "S_cos0" S_cos0
#@load "S_m1" S_m1
#@load "S_m2" S_m2
#@load "S_m3" S_m3
#@load "S_m1b" S_m1b
#@load "S_m3b" S_m3b
#@load "S_m4b" S_m4b
@load "S_s1" S_s1

#@load "phia_cos1" phia
#@load "phia_cos2" phia
#@load "phia_cos3" phia
#@load "phia_cos4" phia
#@load "phia_cos5" phia
#@load "phia_cos6" phia
#@load "phia_cos7" phia
#@load "phia_cos8" phia
#@load "phia_cos9" phia
#@load "phia_cos10" phia
#@load "phia_cos11" phia
#@load "phia_cos0" phia

#@load "phi_cosb" phi_prob2
#@load "phi_m1" phi_m1
#@load "phi_m2" phi_m2
#@load "phi_m3" phi_m3
#@load "phi_m2b" phi_m2b
#@load "phi_m3b" phi_m3b
#@load "phi_m4b" phi_m4b
#@load "phi_s1" phi_s1
@load "phi_chf" phi_chf

m1_2 = -2
l1 = 0.5

function prequartic_u(phi, m1_2, l1)
    S = 0.5*m1_2*phi.^2 + 0.25*l1*phi.^4
    return S
end

St = prequartic_u(phi_chf, m1_2, l1)

function ComputeESS(Starget::AbstractVector{T}, Smodel::AbstractVector{T}) where {T<:Real}
    @assert length(Starget) == length(Smodel)

    LogW = Smodel .- Starget
    LogESS = 2 * logsumexp(LogW) - logsumexp(2 .* LogW)
    ESSPerSample = exp(LogESS) / length(LogW)

    return ESSPerSample
end

println(ComputeESS(St, S_s1))



