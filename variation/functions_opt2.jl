###############################################################################################
#### Defining the underlying necessary functions for the whole implementation #################
###############################################################################################

##after-processing of data#####################################################################
"""
We here prepare the data for training, the idea is the following: we need training data both in
the time domain and in the phi-domain. In the original training for phi_dot optimization
we used samples from S_0 and then in every timestep, we used these same samples, simply moved
with Euler method. Since using all samples for all timesteps would imply using the same under-
lying information, I use the same amount of samples for every timestep and use unique ones
in every one. In our current implementation, we have 100 timesteps and 100000 samples, so we
use 1000 samples per timestep
"""

function timesteps2(v, a, e)
    """
    Instead of generating 100 equally spaced timesteps between 0 and 1, we generate an array,
    in which we do so, but then every element is repeated 1000 times
    """
    points1 = range(a, e, t_length).*Ref(ones(v))
    return vcat(points1...)
end


function defsamp(v, samples)
    """
    To train at time t_i, we take the i'th set of 1000 samples propagated with Euler to
    this time
    """

    ar = Vector{Vector{Float64}}()
    counter = 0
    for a in samples
        counter+=1
        subar = a[Int(v*(counter-1)+1): Int(v*counter)]
        push!(ar, subar)
    end
    return vcat(ar...)
    #return ar
end

function defsamp2(v, samples)
    """
    To train at time t_i, we take the i'th set of 1000 samples propagated with Euler to
    this time
    """

    ar = Vector{Vector{Float64}}()
    counter = 0
    for a in samples
        counter+=1
        subar = a[Int(v*(counter-1)+1): Int(v*counter)]
        push!(ar, subar)
    end
    #return vcat(ar...)
    return ar
end


function defweights(v, weights, D)
    """
    We add 1000 copies of each weight, since they depend on the time solely
    """
    list = vcat(hcat((weights'.*ones(v))...)...)
    chunks = [list[i:min(i+D-1, end)] for i in 1:D:length(list)]
    K = hcat(chunks...)
    return K
end


function dSperdphi_mat(t2,phi2)
    List = zeros(Float64, Int(s*l), 1)
    for i in 1:t_length
        L = vcat(evaluatec([t2[i]], cbasis)...)
        dO = evaluates_dphi(phi2[i], abasis)'
        A = kron(L,dO)

        List = [List A]
    end
    return List[:, 2:end]'
end

function dSperdt_mat(t2,phi2)
    List = zeros(Float64, Int(s*l), 1)
    for i in 1:t_length
        dL = vcat(evaluatec_dt([t2[i]], cbasis)...)
        O = evaluates(phi2[i], abasis)'
        A = kron(dL,O)

        List = [List A]
    end
    return List[:, 2:end]'
end

function S0(t,phi, m0_2, m1_2, l0, l1)
    """
    S^(0)_t is meant
    """
    return 0.5.*(m0_2 .+ t.*(m1_2 - m0_2)).*phi.^2 .+ 0.25.*(l0 .+ t.*(l1-l0)).*phi.^4
end

function dS0dt(phi, m0_2, m1_2, l0, l1)
    return 0.5.*(m1_2 - m0_2).*phi.^2 .+ 0.25.*(l1-l0).*phi.^4
end

function dS0dphi(t, phi, m0_2, m1_2, l0, l1)
    return (m0_2 .+ t.*(m1_2 - m0_2)).*phi .+ (l0 .+ t.*(l1-l0)).*phi.^3
end

function dSdtd(A, LVt, phi, m0_2, m1_2, l0, l1)
    return dS0dt(phi, m0_2, m1_2, l0, l1) + LVt*A
end

function dSdtd_X(A, LVt_X, phi, m0_2, m1_2, l0, l1, X)
    """
    We also need dSdtd evaluated at some X
    """
    Z = ones(length(phi))*X
    return dS0dt(Z, m0_2, m1_2, l0, l1) + LVt_X*A
end

function dSdphid(A, LVphi, t, phi, m0_2, m1_2, l0, l1)
    return dS0dphi(t, phi, m0_2, m1_2, l0, l1) + LVphi*A
end

function dSdphid_X(A, LVphi_X, phi, m0_2, m1_2, l0, l1, X)
    """
    We also need dSdtd evaluated at some X
    """
    Z = ones(length(phi))*X
    return dS0dphi(t, Z, m0_2, m1_2, l0, l1) + LVphi_X*A
end

"""
Now, phi_dot is defined
"""
function Phiddt(phi, W)
    B = evaluatep(phi, bbasis)
    Phid = dot.(eachcol(B'),eachcol(W))
    return Phid
end

function PhiddtX(phi, W, X)
    Z = ones(length(phi))*X
    B = evaluatep(Z, bbasis)
    Phid = dot.(eachcol(B'),eachcol(W))
    return Phid
end

function Phiddphi(phi, W)
    dB = evaluatep_dphi(phi, bbasis)
    Phid = dot.(eachcol(dB'),eachcol(W))
    return Phid
end

function PhiddphiX(phi, W, X)
    Z = ones(length(phi))*X
    dB = evaluatep_dphi(Z, bbasis)
    Phid = dot.(eachcol(dB'),eachcol(W))
    return Phid
end

function precoff(phi, W, X, LVt, LVt_X, LVphi, LVphi_X)
    p = Phiddt(phi, W)
    p_X = PhiddtX(phi, W, X)

    return LVt - LVt_X + p.*LVphi - p_X.*LVphi_X
end


function vector_b(phi, W, X, t, m0_2, m1_2, l0, l1)
    dphidt_dphi = Phiddphi(phi,W)
    dphidt_dphi_X = PhiddphiX(phi, W, X)
    da0dt = dS0dt(phi, m0_2, m1_2, l0, l1)
    da0dtX = dS0dt(X*ones(length(phi)), m0_2, m1_2, l0, l1)
    da0dphi = dS0dphi(t, phi, m0_2, m1_2, l0, l1)
    da0dphiX = dS0dphi(t, X*ones(length(phi)), m0_2, m1_2, l0, l1)
    p = Phiddt(phi, W)
    p_X = PhiddtX(phi, W, X)

    return da0dtX - da0dt + da0dphiX.*p_X - da0dphi.*p + dphidt_dphi - dphidt_dphi_X
end


















function phi_matrix(phi)
    #'''
    #The phi_matrix, basically is the phi basis of S evaluated at all phi and repeated s times,
    #the idea is the following:
    #
    #                                                |T1(0)O1(phi)|                                                               |O1(phi)|
    #                                                |T1(0)O2(phi)|                                                               |O2(phi)|
    #                                                |...         |                                                               |...    |
    #S(t=0,phi) = (a11, a12, ..., a1l, a21, ..., asl)|T2(0)O1(phi)| = (T1(0)a11, T1(0)a12, ..., T1(0)a1l, T2(0)a21, ..., Ts(0)asl)|O1(phi)|
    #                                                |T2(0)O2(phi)|                                                               |O2(phi)|
    #                                                |...         |                                                               |...    |
    #                                                |Ts(0)Ol(phi)|                                                               |Ol(phi)|

    #phi_matrix creates the vector on the right but for many phi, so a matrix

    #'''
    step1 = evaluates(phi, abasis)
    matrix = step1

    if s > 1
        for i in 1:s-1
            matrix = [matrix step1]
        end
    end

    return matrix
end

function dphi_matrix(phi)
    step1 = evaluates_dphi(phi, abasis)
    matrix = step1

    if s > 1
        for i in 1:s-1
            matrix = [matrix step1]
        end
    end

    return matrix
end


#St_0 is basically a linear path between S0^(0) and S0^(1), the perturbation of S0^(0)
#is simply multiplied by the time, so at t = 0 we have S0^(0) and at t = 1 we have S0^(1)
function St_0(t, phi, phi_matrix, At0)
    return t*phi_matrix*At0 + 0.5*S0_weights[1]*phi.^2 + 0.25*S0_weights[2]*phi.^4
end

function dSt0dt(phi_matrix, At0)
    return phi_matrix*At0
end

function dSt0dphi(t, phi, dphi_matrix, At0)
    return t*dphi_matrix*At0 + S0_weights[1]*phi + S0_weights[2]*phi.^3
end

function dSt0dphidB(t,phi,dphi_matrix, At0, D)
    bbasis = BasisB(D)    
    B = evaluatep(phi,bbasis)
    return dSt0dphi(t, phi, dphi_matrix, At0).*B
end

function Lphit0_d(t, phi, dphi_matrix, At0, D)
    bbasis = BasisB(D)
    dB = evaluatep_dphi(phi, bbasis)
    BdS = dSt0dphidB(t,phi, dphi_matrix, At0,D)
    return dB - BdS
end

#println(Lphi_d(1,[2,3,4], 1, -2, 0, 0.5, 4))

function Lphit0_dX(t, phi, dphi_matrix, At0, D, X)
    X_vec = ones(length(phi))*X
    return Lphit0_d(t, X_vec, dphi_matrix, At0, D)
end

function Amatt0(t, phi, dphi_matrix, At0, D, X)
    return Lphit0_d(t, phi, dphi_matrix, At0, D) - Lphit0_dX(t, phi, dphi_matrix, At0, D, X)
end

function bvect0(phi, phi_mat, At0, X)
    X_vec = ones(length(phi))*X
    X_mat = phi_matrix(X_vec)
    return dSt0dt(phi_mat, At0) - dSt0dt(X_mat, At0)
end


function system_solvert0(m,n,D,At0,X, S0_weights)
    bbasis = BasisB(D)    
    weights = Vector{Vector{Float64}}([zeros(D)])
    samples = Vector{Vector{Float64}}()
    time = timesteps(m)
    Dt = time[2]
    sigma = S0_weights[1]^(-0.5)
    phi = sampler(0, sigma, n)

    for t in time  
        B = evaluatep(phi,bbasis)
        phi += B*last(weights)*Dt
        push!(samples,phi)

        phi_mat = phi_matrix(phi)
        dphi_mat = dphi_matrix(phi)

        #println(phi)

        A = Amatt0(t, phi, dphi_mat, At0, D, X)
        d = bvect0(phi, phi_mat, At0, X)
        k = A \ d

        push!(weights, k)
    end

    B = evaluatep(phi,bbasis)
    popfirst!(weights)


    return  last(samples), weights
end

function system_solvert02(m,n,D,At0,X, S0_weights)
    bbasis = BasisB(D)    
    weights = Vector{Vector{Float64}}([zeros(D)])
    samples = Vector{Vector{Float64}}()
    samples_S = Vector{Vector{Float64}}()
    time = timesteps(m)
    Dt = time[2]
    sigma = S0_weights[1]^(-0.5)
    phi = sampler(0, sigma, n)
    S = S0(0.0, phi, m0_2, m1_2, l0, l1)
    Z = ones(length(phi))*X
    @save "training_phi" phi

    for t in time  
        B = evaluatep(phi,bbasis)
        BX = evaluatep(Z,bbasis)
        dB = evaluatep_dphi(phi,bbasis)
        dBX = evaluatep_dphi(Z,bbasis)
        dphi_mat1 = dphi_matrix(phi)
        dphi_matX = dphi_matrix(Z)

        S += dSt0dphi(t, Z, dphi_matX, At0)*Dt + dB*last(weights)*Dt - B*last(weights).*dSt0dphi(t, phi, dphi_mat1, At0)*Dt - (dBX*last(weights)*Dt - BX*last(weights).*dSt0dphi(t, Z, dphi_matX, At0)*Dt)
        phi += B*last(weights)*Dt

        push!(samples,phi)
        push!(samples_S,S)

        phi_mat = phi_matrix(phi)
        dphi_mat = dphi_matrix(phi)

        #println(phi)

        A = Amatt0(t, phi, dphi_mat, At0, D, X)
        d = bvect0(phi, phi_mat, At0, X)
        k = A \ d

        push!(weights, k)
    end

    B = evaluatep(phi,bbasis)
    return  last(samples), last(samples_S)
end

function S1_sampt0(D, m, last_samp, weights, X, m0_2, m1_2, l0, l1)
    bbasis = BasisB(D)
    S = S0(0.0, last_samp, m0_2, m1_2, l0, l1)
    time = timesteps(m)
    Dt = time[2]
    Z = ones(length(last_samp))*X
    B = evaluatep(last_samp,bbasis)
    BX = evaluatep(Z,bbasis)
    dB = evaluatep_dphi(last_samp,bbasis)
    dBX = evaluatep_dphi(Z,bbasis)
    dphi_mat1 = dphi_matrix(last_samp)
    dphi_matX = dphi_matrix(Z)
    phi_matX = phi_matrix(Z)
    
    for i in 1:length(time)
        t = time[i]
        w = weights[i]
        S += dSt0dt(phi_matX, At0)*Dt + dB*w*Dt - B*w.*dSt0dphi(t, last_samp, dphi_mat1, At0)*Dt - (dBX*w*Dt - BX*w.*dSt0dphi(t, Z, dphi_matX, At0)*Dt)
    end

    return S
end



function dActionperdt_mat(t_in, O_in, A_in)
    '''
    #H is a matrix of the form:

    #|T1(t)O1(phi_1) T1(t)O2(phi_1) ... T2(t)O1(phi_1) ... T2(t)Ol(phi_1) ... Ts(t)Ol(phi_1)|
    #|T1(t)O1(phi_2) T1(t)O2(phi_2) ... T2(t)O1(phi_2) ... T2(t)Ol(phi_2) ... Ts(t)Ol(phi_2)|
    #
    #|T1(t)O1(phi_n) T1(t)O2(phi_n) ... T2(t)O1(phi_n) ... T2(t)Ol(phi_n) ... Ts(t)Ol(phi_n)|
    '''
    dL = vcat(evaluatec_dt([t_in], cbasis)...)
    H = kron(dL,O_in')'
    return H*A_in
end

function dAction_dt(t, phi3, m0_2, m1_2, l0, l1, O_in, A_in)
    return dS0dt(phi3, m0_2, m1_2, l0, l1) + dActionperdt_mat(t, O_in, A_in)
end

function dActionperdphi_mat(t_in, dO_in, A_in)
    L = vcat(evaluatec([t_in], cbasis)...)
    H = kron(L,dO_in')'
    return H*A_in
end

function dAction_dphi(t, phi3, m0_2, m1_2, l0, l1, dO_in, A_in)
    return dS0dphi(t, phi3, m0_2, m1_2, l0, l1) + dActionperdphi_mat(t, dO_in, A_in)
end



function Lphiout_d(t, phi3, m0_2, m1_2, l0, l1, dO_in, A_in)
    B = evaluatep(phi3, bbasis3)
    dB = evaluatep_dphi(phi3, bbasis3)

    dSphiB = dAction_dphi(t, phi3, m0_2, m1_2, l0, l1, dO_in, A_in).*B
    return dB - dSphiB
end

function Lphiout_dX(t, phi3, m0_2, m1_2, l0, l1, dOX_in, A_in, X)
    X_vec = ones(length(phi3))*X
    return Lphiout_d(t, X_vec, m0_2, m1_2, l0, l1, dOX_in, A_in)
end

function Amatout(t, phi3, m0_2, m1_2, l0, l1, dO_in, A_in, dOX_in, X)
    return Lphiout_d(t, phi3, m0_2, m1_2, l0, l1, dO_in, A_in) - Lphiout_dX(t, phi3, m0_2, m1_2, l0, l1, dOX_in, A_in, X)
end

function bvecout(t, phi3, m0_2, m1_2, l0, l1, O_in, A_in, OX_in, X)
    X_vec = ones(length(phi3))*X
    return dAction_dt(t, phi3, m0_2, m1_2, l0, l1, O_in, A_in) - dAction_dt(t, X_vec, m0_2, m1_2, l0, l1, OX_in, A_in)
end


#function system_solverout(time, phi3, D, m0_2, m1_2, l0, l1, X, A_in)   
#    weights = Vector{Vector{Float64}}([zeros(D)])
#    samples = Vector{Vector{Float64}}()
#    #typeof(time)
#    Dt = time[2]
#
#    Z = ones(length(phi3))*X
#    OX_in = evaluates(Z, abasis)
#    dOX_in = evaluates_dphi(Z, abasis)
#
#    for t in time  
#        #println(t)
#        B = evaluatep(phi3,bbasis3)
#        phi3 += B*last(weights)*Dt
#        push!(samples,phi3)
#
    #    O_in = evaluates(phi3, abasis)
    #    dO_in = evaluates_dphi(phi3, abasis)
#
    #    A = Amatout(t, phi3, m0_2, m1_2, l0, l1, dO_in, A_in, dOX_in, X)
    #    d = bvecout(t, phi3, m0_2, m1_2, l0, l1, O_in, A_in, OX_in, X)
    #    k = A \ d
#
    #    push!(weights, k)
    #end

    #B = evaluatep(phi3,bbasis3)
    #phi_f = phi3 + B*last(weights)*Dt

    #popfirst!(weights)
    #return weights, samples
#end

function system_solverout(time, phia, D, m0_2, m1_2, l0, l1, X, A_in)   
    weights = Vector{Vector{Float64}}([zeros(D)])
    samples = Vector{Vector{Float64}}()
    #typeof(time)
    Dt = time[2]

    Z = ones(length(phia))*X
    OX_in = evaluates(Z, abasis)
    dOX_in = evaluates_dphi(Z, abasis)

    counter = 0
    phia0 = phia

    for t in time  
        #println(t)
        B = evaluatep(phia,bbasis3)
        phia += B*last(weights)*Dt
        push!(samples,phia)

        O_in = evaluates(phia, abasis)
        dO_in = evaluates_dphi(phia, abasis)

        A = Amatout(t, phia, m0_2, m1_2, l0, l1, dO_in, A_in, dOX_in, X)
        d = bvecout(t, phia, m0_2, m1_2, l0, l1, O_in, A_in, OX_in, X)
        k = A \ d

        counter += norm(A*k -d)^2

        push!(weights, k)
    end

    loss = counter/(length(time)*length(phia))

    println(loss)


    #B = evaluatep(phia,bbasis3)
    #phi_f = phia + B*last(weights)*Dt
    #push!(samples,phi_f)

    popfirst!(weights)
    return weights, samples
end



function system_solverout2(time, phia, Sa, D, m0_2, m1_2, l0, l1, X, A_in)   
    weights = Vector{Vector{Float64}}([zeros(D)])
    samples = Vector{Vector{Float64}}()
    S_samples = Vector{Vector{Float64}}()
    #typeof(time)
    Dt = time[2]

    Z = ones(length(phia))*X
    OX_in = evaluates(Z, abasis)
    dOX_in = evaluates_dphi(Z, abasis)

    counter = 0

    for t in time  
        #println(t)
        B = evaluatep(phia,bbasis3)
        dB = evaluatep_dphi(phia, bbasis3)
        BX = evaluatep(Z,bbasis3)
        dBX = evaluatep_dphi(Z, bbasis3)
        O_inX = evaluates(Z, abasis)
        dO_in1 = evaluates_dphi(phia, abasis)
        dO_inX = evaluates_dphi(Z, abasis)

        Sa += dAction_dt(t, Z, m0_2, m1_2, l0, l1, O_inX, A_in)*Dt + dB*last(weights)*Dt - B*last(weights).*dAction_dphi(t, phia, m0_2, m1_2, l0, l1, dO_in1, A_in)*Dt - (dBX*last(weights)*Dt - BX*last(weights).*dAction_dphi(t, Z, m0_2, m1_2, l0, l1, dO_inX, A_in)*Dt)
        phia += B*last(weights)*Dt

        push!(samples,phia)
        push!(S_samples,Sa)

        O_in = evaluates(phia, abasis)
        dO_in = evaluates_dphi(phia, abasis)

        A = Amatout(t, phia, m0_2, m1_2, l0, l1, dO_in, A_in, dOX_in, X)
        d = bvecout(t, phia, m0_2, m1_2, l0, l1, O_in, A_in, OX_in, X)
        k = A \ d

        counter += norm(A*k -d)^2

        push!(weights, k)
    end

    loss = counter/(length(time)*length(phia))

    println(loss)


    #B = evaluatep(phia,bbasis3)
    #phi_f = phia + B*last(weights)*Dt
    #push!(samples,phi_f)

    popfirst!(weights)
    return weights, samples, S_samples
end


function S1_sampout(A_in, Sa, m, last_samp, weights, X)
    t = timesteps(m)
    Dt = t[2]
    Z = ones(length(last_samp))*X
    B = evaluatep(last_samp,bbasis3)
    dB = evaluatep_dphi(last_samp, bbasis3)
    BX = evaluatep(Z,bbasis3)
    dBX = evaluatep_dphi(Z, bbasis3)
    O_inX = evaluates(Z, abasis)
    dO_in1 = evaluates_dphi(last_samp, abasis)
    dO_inX = evaluates_dphi(Z, abasis)

    for i in 1:length(t)
        Sa += dAction_dt(t[i], Z, m0_2, m1_2, l0, l1, O_inX, A_in)*Dt + dB*weights[i]*Dt - B*weights[i].*dAction_dphi(t[i], last_samp, m0_2, m1_2, l0, l1, dO_in1, A_in)*Dt - (dBX*weights[i]*Dt - BX*weights[i].*dAction_dphi(t[i], Z, m0_2, m1_2, l0, l1, dO_inX, A_in)*Dt)
    end

    return Sa
end





















function sampler(mu, sigma, n)
    return randn(n).*sigma .+ mu
end

function timesteps(m)
    points = range(0, 1, m)
    collect(points)
end