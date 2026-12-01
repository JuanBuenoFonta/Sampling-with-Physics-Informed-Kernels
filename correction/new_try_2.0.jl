include("Structure_opt.jl")
BasisA = SPolyAction
BasisB = SinBasis
#BasisB2 = PolyBasis
BasisB2 = SinBasis

using JLD2
using Plots
using QuadGK



function prequartic_u(phi, t, m0_2, m1_2, l1)
    S = 0.5*(t*(m1_2 - m0_2) + m0_2)*phi.^2 + 0.25*t*l1*phi.^4
    return S
end

function quartic_u(phi, t, m1_2, l1)
    S = 0.5*(t*(m1_2 - m0_2) + m0_2)*phi.^2 + 0.25*t*l1*phi.^4
    return exp(-S)
end

function quartic(phi, t, m1_2, l1)
    norm, err = quadgk(phi -> quartic_u(phi, t, m1_2, l1), -Inf, Inf)
    return 1/norm*quartic_u(phi, t, m1_2, l1)
end

function timesteps(m)
    points = range(0, 1, m)
    collect(points)
end

function sampler(mu, sigma, n)
    d = Normal(mu, sigma)
    return rand(d, n)
end

##############################################################
#This first part is simply a standard implementation as in opt_input2.jl
##############################################################

function Stdef(t, B, S0_weights, S1_weights)
    return B*(S0_weights + t*(S1_weights - S0_weights))
end

function dStdt(B, S0_weights, S1_weights)
    return B*(S1_weights - S0_weights)
end

function dSt_dphi(t, dB, S0_weights, S1_weights)
    return dB*(S0_weights + t*(S1_weights - S0_weights))
end

function dSt_dphi2(t, ddB, S0_weights, S1_weights)
    return ddB*(S0_weights + t*(S1_weights - S0_weights))
end

function dSt_dphi3(t, dddB, S0_weights, S1_weights)
    return dddB*(S0_weights + t*(S1_weights - S0_weights))
end

function Amat1(t, dB, dBX, B2, B2X, dB2, dB2X, S0_weights, S1_weights)
    return dB2 - dB2X - dSt_dphi(t, dB, S0_weights, S1_weights).*B2 + dSt_dphi(t, dBX, S0_weights, S1_weights).*B2X
end

function bvec1(B, BX, S0_weights, S1_weights)
    return dStdt(B, S0_weights, S1_weights) - dStdt(BX, S0_weights, S1_weights)
end

function onet_sampler(t, phi, Z, S0_weights, S1_weights, abasis, bbasis)
    B = evaluates(phi, abasis)
    BX = evaluates(Z, abasis)

    dB = evaluates_dphi(phi, abasis)
    dBX = evaluates_dphi(Z, abasis)

    B2 = evaluatep(phi, bbasis)
    B2X = evaluatep(Z, bbasis)

    dB2 = evaluatep_dphi(phi, bbasis)
    dB2X = evaluatep_dphi(Z, bbasis)

    A = Amat1(t, dB, dBX, B2, B2X, dB2, dB2X, S0_weights, S1_weights)
    b = bvec1(B, BX, S0_weights, S1_weights)

    d = A \ b 
    return d 
end


function classic_sampler(n, m, D, S0_weights, S1_weights, X)
    abasis = BasisA(length(S1_weights))
    bbasis = BasisB(D)

    Z = ones(n)*X

    time = timesteps(m)
    Dt = time[2]
    phi = sampler(0.0, (2*S0_weights[1]), n)
    phi_list = Vector{Vector{Float64}}([phi])
    weight_list = Vector{Vector{Float64}}([])

    for i in 1:m-1
        t = time[i]

        d = onet_sampler(t, phi, Z, S0_weights, S1_weights, abasis, bbasis)
        push!(weight_list, d)

        push!(weight_list, d)

        B2 = evaluatep(phi, bbasis)
        phi += B2*d*Dt


        push!(phi_list, phi)
    end

    phi_last = last(phi_list)
    return phi_last, weight_list, phi_list
end

m = 100
n = 100000
D = 2
m0_2 = 1.0
l0 = 0.0
m1_2 = -2.0
l1 = 0.5
S0_weights = [0.5*m0_2, 0.25*l0]
S1_weights = [0.5*m1_2, 0.25*l1]
X = 0.0
time = timesteps(m)
Dt = time[2]

#phi_last, weight_list, phi_list = classic_sampler(n, m, D, S0_weights, S1_weights, X)

#bin_width = 0.05
#edges = minimum(phi_last):bin_width:maximum(phi_last)

#histogram(phi_last, bins=edges, xlims=(-4, 4), normalize = true)



##############################


#############################################################
#This second part includes the correction flows
#############################################################

#Smod gives the uncorrected S_{t+Dt} the samples actually follow
function Smod(Dt, S, dStX, dStdphi, dStdphiX, B2, B2X, dB2, dB2X, w1)
    return S + Dt*(dStX + dB2*w1 - (B2*w1).*dStdphi - dB2X*w1 + (B2X*w1).*dStdphiX)
end

#First derivative of Smod with respect to phi
function dSmod_dphi(dStdphi, dStdphi2, Dt, B2, dB2, ddB2, w1)
    return dStdphi + Dt*(ddB2*w1 - (dB2*w1).*dStdphi - (B2*w1).*dStdphi2)
end

#Second derivative of Smod with respect to phi
function dSmod_dphi2(dStdphi, dStdphi2, dStdphi3, Dt, B2, dB2, ddB2, dddB2, w1)
    return dStdphi2 + Dt*(dddB2*w1 - (ddB2*w1).*dStdphi - (dB2*w1).*dStdphi2 - (B2*w1).*dStdphi3)
end

#Smod evaluated at chi
function SmodX(Dt, SX, dStX)
    return SX + Dt*(dStX)
end

#The action path of the correction PIKs with time tau
function Spath(τ, Sth, Sm)
    return Sm + τ*(Sth - Sm)
end

function dSpath_dtau(Sth, Sm)
    return Sth - Sm 
end

function dSpath_dphi(τ, dSth, dSm)
    return τ*(dSth - dSm) + dSm 
end

#Equivalent to Amat and bvec but for the correction PIKs
function Amat2(B3, B3X, dB3, dB3X, dSpdphi, dSpdphiX)
    return dB3 - dB3X - dSpdphi.*B3 + dSpdphiX.*B3X
end

function bvec2(dSpdτ, dSpdτX)
    return dSpdτ - dSpdτX
end

#Calculates the kernel at tau of the correction PIK at time t
function new_onet(t, t2, τ, phi, Z, Dt, S0_weights, S1_weights, abasis, bbasis, bbasis2, w1)
    B = evaluates(phi, abasis)
    BX = evaluates(Z, abasis)

    dB = evaluates_dphi(phi, abasis)
    dBX = evaluates_dphi(Z, abasis)

    ddB = evaluates_dphi2(phi, abasis)
    ddBX = evaluates_dphi2(Z, abasis)



    B2 = evaluatep(phi, bbasis)
    B2X = evaluatep(Z, bbasis)

    dB2 = evaluatep_dphi(phi, bbasis)
    dB2X = evaluatep_dphi(Z, bbasis)

    ddB2 = evaluatep_dphi2(phi, bbasis)
    ddB2X = evaluatep_dphi2(Z, bbasis)




    B3 = evaluatep(phi, bbasis2)
    B3X = evaluatep(Z, bbasis2)

    dB3 = evaluatep_dphi(phi, bbasis2)
    dB3X = evaluatep_dphi(Z, bbasis2)



    S = Stdef(t, B, S0_weights, S1_weights)
    SX = Stdef(t, BX, S0_weights, S1_weights)
    dStX = dStdt(BX, S0_weights, S1_weights)

    dStdphi = dSt_dphi(t, dB, S0_weights, S1_weights)
    dStdphiX = dSt_dphi(t, dBX, S0_weights, S1_weights)

    dStdphi2 = dSt_dphi2(t, ddB, S0_weights, S1_weights)
    dStdphi2X = dSt_dphi2(t, ddBX, S0_weights, S1_weights)

    Sm = Smod(Dt, S, dStX, dStdphi, dStdphiX, B2, B2X, dB2, dB2X, w1)
    SmX = SmodX(Dt, SX, dStX)

    dSm_dphi = dSmod_dphi(dStdphi, dStdphi2, Dt, B2, dB2, ddB2, w1)
    dSmX_dphi = dSmod_dphi(dStdphiX, dStdphi2X, Dt, B2X, dB2X, ddB2X, w1)

    Sth = Stdef(t2, B, S0_weights, S1_weights)
    SthX = Stdef(t2, BX, S0_weights, S1_weights)

    dSthdphi = dSt_dphi(t2, dB, S0_weights, S1_weights)
    dSthdphiX = dSt_dphi(t2, dBX, S0_weights, S1_weights)

    dSpdτ = dSpath_dtau(Sth, Sm)
    dSpdτX = dSpath_dtau(SthX, SmX)

    dSpdphi = dSpath_dphi(τ, dSthdphi, dSm_dphi)
    dSpdphiX = dSpath_dphi(τ, dSthdphiX, dSmX_dphi)

    A = Amat2(B3, B3X, dB3, dB3X, dSpdphi, dSpdphiX)
    b = bvec2(dSpdτ, dSpdτX)

    d = A \ b

    return d 
end

#Produces the action after the step associated with tau of the correction PIK at time t
function new_onetS(S1, phil1, w1, w1b, Dτ, t, t2, τ, Z, Dt, S0_weights, S1_weights, abasis, bbasis, bbasis2)
    B = evaluates(phil1, abasis)
    BX = evaluates(Z, abasis)

    dB = evaluates_dphi(phil1, abasis)
    dBX = evaluates_dphi(Z, abasis)

    ddB = evaluates_dphi2(phil1, abasis)
    ddBX = evaluates_dphi2(Z, abasis)



    B2 = evaluatep(phil1, bbasis)
    B2X = evaluatep(Z, bbasis)

    dB2 = evaluatep_dphi(phil1, bbasis)
    dB2X = evaluatep_dphi(Z, bbasis)

    ddB2 = evaluatep_dphi2(phil1, bbasis)
    ddB2X = evaluatep_dphi2(Z, bbasis)




    B3 = evaluatep(phil1, bbasis2)
    B3X = evaluatep(Z, bbasis2)

    dB3 = evaluatep_dphi(phil1, bbasis2)
    dB3X = evaluatep_dphi(Z, bbasis2)



    S = Stdef(t, B, S0_weights, S1_weights)
    SX = Stdef(t, BX, S0_weights, S1_weights)
    dStX = dStdt(BX, S0_weights, S1_weights)

    dStdphi = dSt_dphi(t, dB, S0_weights, S1_weights)
    dStdphiX = dSt_dphi(t, dBX, S0_weights, S1_weights)

    dStdphi2 = dSt_dphi2(t, ddB, S0_weights, S1_weights)
    dStdphi2X = dSt_dphi2(t, ddBX, S0_weights, S1_weights)

    Sm = Smod(Dt, S, dStX, dStdphi, dStdphiX, B2, B2X, dB2, dB2X, w1)
    SmX = SmodX(Dt, SX, dStX)

    dSm_dphi = dSmod_dphi(dStdphi, dStdphi2, Dt, B2, dB2, ddB2, w1)
    dSmX_dphi = dSmod_dphi(dStdphiX, dStdphi2X, Dt, B2X, dB2X, ddB2X, w1)

    Sth = Stdef(t2, B, S0_weights, S1_weights)
    SthX = Stdef(t2, BX, S0_weights, S1_weights)

    dSthdphi = dSt_dphi(t2, dB, S0_weights, S1_weights)
    dSthdphiX = dSt_dphi(t2, dBX, S0_weights, S1_weights)

    dSpdτ = dSpath_dtau(Sth, Sm)
    dSpdτX = dSpath_dtau(SthX, SmX)

    dSpdphi = dSpath_dphi(τ, dSthdphi, dSm_dphi)
    dSpdphiX = dSpath_dphi(τ, dSthdphiX, dSmX_dphi)

    S1 += Dτ*(dSpdτX + dB3*w1b - dSpdphi.*(B3*w1b) - dB3X*w1b + dSpdphiX.*(B3X*w1b))
    return S1 
end



#A function to check whether everything was working correctly
function check_function(t, t2, n, m2, D, D2, S0_weights, S1_weights, X, w1, phi)
    abasis = BasisA(length(S1_weights))
    bbasis = BasisB(D)
    bbasis2 = BasisB2(D2)

    Z = ones(n)*X

    τs = timesteps(m2)
    Dτ = τs[2]
    phi_list = Vector{Vector{Float64}}([phi])
    weight_list = Vector{Vector{Float64}}([])

    for j in 1:m2-1
        τ = τs[j]

        d2 = new_onet(t, t2, τ, phi, Z, Dt, S0_weights, S1_weights, abasis, bbasis, bbasis2, w1)
        push!(weight_list, d2)
        B3 = evaluatep(phi, bbasis2)
        phi += B3*d2*Dτ

        push!(phi_list, phi)
    end

    phi_last = last(phi_list)
    return phi_last, weight_list, phi_list
end

#Final implementation with underlying and correction flows
function final_implementation(n, m, m2, D, D2, S0_weights, S1_weights, X)
    #phi_list2 is equivalent to the implementation without correction PIK flows,
    #We want this to compare directly corrected and uncorrected results unaffected by randomness

    #phi_list is the one with the correction PIK flows

    abasis = BasisA(length(S1_weights))
    bbasis = BasisB(D)
    bbasis2 = BasisB(D2)

    Z = ones(n)*X

    time = timesteps(m)
    Dt = time[2]

    τs = timesteps(m2)
    Dτ = τs[2]

    phi = sampler(0.0, 2*S0_weights[1], n)
    phi2 = phi
    phi_list = Vector{Vector{Float64}}([phi])
    phi_list2 = Vector{Vector{Float64}}([phi])
    weight_list = Vector{Vector{Float64}}([])
    weight_list2 = Vector{Vector{Float64}}([])



    for i in 1:m-1
        t = time[i]
        t2 = time[i+1]

        da = onet_sampler(t, phi, Z, S0_weights, S1_weights, abasis, bbasis)
        push!(weight_list, da)

        db = onet_sampler(t, phi2, Z, S0_weights, S1_weights, abasis, bbasis)
        push!(weight_list2, db)


        #dB = evaluates_dphi(phi, abasis)

        #BX = evaluates(Z, abasis)
        #dBX = evaluates_dphi(Z, abasis)

        B2 = evaluatep(phi, bbasis)
        #dB2 = evaluatep_dphi(phi, bbasis)

        #B2X = evaluatep_dphi(Z, bbasis)
        #dB2X = evaluatep_dphi2(Z, bbasis)

        #S1 += (dStdt(BX, S0_weights, S1_weights) + dB2*da - B2*da.*dSt_dphi(t, dB, S0_weights, S1_weights) - (dB2X*da - B2X*da.*dSt_dphi(t, dBX, S0_weights, S1_weights)))*Dt

        phi += B2*da*Dt
        push!(phi_list, phi)

        #dB = evaluates_dphi(phi2, abasis)

        B2 = evaluatep(phi2, bbasis)
        #dB2 = evaluatep_dphi(phi2, bbasis2)

        #S2 += (dStdt(BX, S0_weights, S1_weights) + dB2*db - B2*db.*dSt_dphi(t, dB, S0_weights, S1_weights) - (dB2X*db - B2X*db.*dSt_dphi(t, dBX, S0_weights, S1_weights)))*Dt

        phi2 += B2*db*Dt
        push!(phi_list2, phi2)


        for j in 1:m2-1
            τ = τs[j]

            d2 = new_onet(t, t2, τ, phi, Z, Dt, S0_weights, S1_weights, abasis, bbasis, bbasis2, da)
            push!(weight_list, d2)

            B3 = evaluatep(phi, bbasis2)
            phi += B3*d2*Dτ

            push!(phi_list, phi)
        end
    end

    phi_last = last(phi_list)
    phi_last2 = last(phi_list2)

    return phi_last, phi_last2, weight_list, weight_list2
end

#Parameters for the correction flows
m2 = 10
D2 = 2

phi_l1, phi_l2, weights1, weights2 = final_implementation(n, m, m2, D, D2, S0_weights, S1_weights, X)
#phi_l = classic_sampler(n, m, D, S0_weights, S1_weights, X)
@save "phi_l2D5" phi_l2
@save "phi_l1D5" phi_l1












s1 = 500
x1 = collect(LinRange(-4.0, 4.0, s1))

m1_2 = -2
l1 = 0.5

z = quartic.(x1, 1.0, m1_2, l1)

bin_width = 0.05
edges = minimum(phi_l1):bin_width:maximum(phi_l1)

#histogram(phi_l2, bins=edges, xlims=(-4, 4), normalize = true, alpha = 0.5)
#plot!(x1, z, label = "theory", lw = 2)



function prequartic_u(phi, m1_2, l1)
    S = 0.5*m1_2*phi.^2 + 0.25*l1*phi.^4
    return S
end

St1 = prequartic_u(phi_l1, m1_2, l1)
St2 = prequartic_u(phi_l2, m1_2, l1)

function ComputeESS(Starget::AbstractVector{T}, Smodel::AbstractVector{T}) where {T<:Real}
    @assert length(Starget) == length(Smodel)

    LogW = Smodel .- Starget
    LogESS = 2 * logsumexp(LogW) - logsumexp(2 .* LogW)
    ESSPerSample = exp(LogESS) / length(LogW)

    return ESSPerSample
end

#ess1 = ComputeESS(S1, St1)
#ess2 = ComputeESS(S2, St2)

#println(ess1)
#println(ess2)

#scatter(phi_l2, S2)
#scatter!(phi_l2, St2)



function S1_samp(weights1, weights2, phil1, phil2, m, m2, D, D2, S0_weights, S1_weights, X)
    counter = 0
    abasis = BasisA(length(S1_weights))
    bbasis = BasisB(D)
    bbasis2 = BasisB(D2)

    Z = ones(n)*X

    time = timesteps(m)
    Dt = time[2]

    τs = timesteps(m2)
    Dτ = τs[2]

    B = evaluates(phil1, abasis)
    Bb = evaluates(phil2, abasis)

    S1 = Stdef(0.0, B, S0_weights, S1_weights)
    S2 = Stdef(0.0, Bb, S0_weights, S1_weights)

    dB = evaluates_dphi(phil1, abasis)
    dBb = evaluates_dphi(phil2, abasis)

    BX = evaluates(Z, abasis)
    dBX = evaluates_dphi(Z, abasis)

    B2 = evaluatep(phil1, bbasis)
    B2b = evaluatep(phil2, bbasis)
    dB2 = evaluatep_dphi(phil1, bbasis)
    dB2b = evaluatep_dphi(phil2, bbasis)

    B2X = evaluatep_dphi(Z, bbasis)
    dB2X = evaluatep_dphi2(Z, bbasis)

    for i in 1:m-1
        counter += 1
        t = time[i]
        t2 = time[i+1]
        w1 = weights1[counter]
        w2 = weights2[i]
        #S += (dSdt(Z, m0_2, m1_2, l0, l1) + dB*w - B*w.*dSdphi(t, phi, m0_2, m1_2, l0, l1) - (dBX*w - BX*w.*dSdphi(t, Z, m0_2, m1_2, l0, l1)))*Dt
        S1 += (dStdt(BX, S0_weights, S1_weights) + dB2*w1 - B2*w1.*dSt_dphi(t, dB, S0_weights, S1_weights) - (dB2X*w1 - B2X*w1.*dSt_dphi(t, dBX, S0_weights, S1_weights)))*Dt
        S2 += (dStdt(BX, S0_weights, S1_weights) + dB2b*w2 - B2b*w2.*dSt_dphi(t, dBb, S0_weights, S1_weights) - (dB2X*w1 - B2X*w1.*dSt_dphi(t, dBX, S0_weights, S1_weights)))*Dt

        for j in 1:m2-1
            counter += 1
            w1b = weights1[counter]
            τ = τs[j]
            
            S1 = new_onetS(S1, phil1, w1, w1b, Dτ, t, t2, τ, Z, Dt, S0_weights, S1_weights, abasis, bbasis, bbasis2)
        end
    end

    return S1, S2
end



S_ap1, S_ap2 = S1_samp(weights1, weights2, phi_l1, phi_l2, m, m2, D, D2, S0_weights, S1_weights, X)

ess2 = ComputeESS(St2, S_ap2)
ess1 = ComputeESS(St1, S_ap1)

#Corrected
println(ess1)
#Uncorrected
println(ess2)




bin_width = 0.05
edges = minimum(phi_l1):bin_width:maximum(phi_l1)

histogram(phi_l1, bins=edges, xlims=(-4, 4), normalize = true, alpha = 0.5)
plot!(x1, z, label = "theory", lw = 2)