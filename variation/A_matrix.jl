#We first load the weights and samples obtained from the optimization process with given S(t)###########################################
########################################################################################################################################
@load "weight_check" weights
@load "samples_check" samples

#println(length(last(weights)))

#We defined some important variables we will use from the original samples#############################################################
#######################################################################################################################################

#phi_length is the length of the training samples for the optimization of phi_dot, (we typically use 100000)#
phi_length = length(samples[1])

#t_length is the number of time steps we use for the optimization of phi_dot, (we typically use 100)#
t_length = length(samples)

#v is the number of unique samples per time step if they are distributed equally, we use this object to optimize S(t), since we have
#to train not only with samples in phi, but also in t. To accelerate the process, we will only take v distinct phi samples at each timestep
#to train in each timestep
v = Int(phi_length/t_length)

#D is the number of basis elements phi_dot has in the previous implementation
D = length(weights[1])

#D3 is the number of basis element phi_dot will have in the final optimization of phi_dot with the new trained S(t)^(1)
D3 = 2

#X is the reference field for phi
X = 0

#s is the number of elements in the time basis of the action, l the number of elements in the phi basis
s = 20
l = 10

#the target distribution values and also the initialization values for S0
m0_2 = 1.0
m1_2 = -2.0
l0 = 0.0
l1 = 0.5



#We initialize with our basis choices for the time basis of the action, the phi-basis of the action and the phi-basis of phi-dot in
#its input#########################################################################################################################
#BasisC = SinCoeff2
#BasisC = SinCoeff
BasisC = TsCoeff
BasisA = SCosAction
#BasisA = SCosAction2
#BasisA = SPolyAction

#BasisB needs to match Basis in opt_input2#############################################################################################
BasisB = SinBasis
#BasisB = PolyBasis

#the basis are initialized with their respective numbers of elements
abasis = BasisA(l)
cbasis = BasisC(s)
bbasis = BasisB(D)




#We now find the best parameters for the time and phi expansion of the action possible#################################################
#######################################################################################################################################

#t2 is a set of equally spaced time points between 0 and 1#
t2= timesteps(t_length)
#t is t2, but each element is repeated v times
t = timesteps2(v, 0, 1)

#phi2 is a set of t_length sets, each of v independent phi samples at times 1 to 100
#phi is phi2 but flattened in a single vector
#We will need both as input for different functions


phi2 = defsamp2(v, samples)
phi = vcat(phi2...)

function phi_sampler()
    phid = Vector{Vector{Float64}}()
    for i in 1:t_length
        phi_a = sampler(0.0, 2.0, 1000)
        push!(phid, phi_a)
    end

    return phid
end

#phi2 = phi_sampler()
#phi = vcat(phi2...)



#Z is a version of phi2, in which every input is set to X, we need this structure to calculate differences
Zp = ones(phi_length)*X
Z = [Zp[i:i+v-1] for i in 1:v:length(Zp)]


#######################################################################################################################################
#To calculate the best possible weights for the expansion of the perturbation of S, we notice:

#S_per(t,phi) = ∑_s∑_l As,l Ts(t)Οl(phi) = A^{⟂}L with A^{⟂} = (A1,1, A1,2, ..., A2,1, ..., A2,l, ..., As,l)
#and L^{⟂} = (T1(t)O1(phi), T1(t)O2(phi), ..., T2(t)O1(phi), ..., Ts(t)Ol(phi))

#To optimize A as a vector, we need to define LVt and LVphi, which are the matrices that multiply A when calculating
#the time or phi derivative of S, but also for all training phi and t values, so LVt looks the following way:

#|T1(t_1)O1(phi_1)   T1(t_2)O1(phi_2)    ...     T1(t_n)O1(phi_n)|
#|T1(t_1)O2(phi_1)   T1(t_2)O2(phi_2)    ...     T1(t_n)O2(phi_n)|
#|...
#|T2(t_1)O1(phi_1)   T2(t_2)O1(phi_2)    ...     T2(t_n)O1(phi_n)|
#|...
#|T2(t_1)Ol(phi_1)   T2(t_2)Ol(phi_2)    ...     T2(t_n)Ol(phi_n)|
#|...
#|Ts(t_1) Ol(phi_1)  Ts(t_2)Ol(phi_2)    ...     Ts(t_n)Ol(phi_n)|

#But with the time derivatives of the time basis and transposed

LVt = dSperdt_mat(t2,phi2)
LVt_X = dSperdt_mat(t2, Z)

LVphi = dSperdphi_mat(t2,phi2)
LVphi_X = dSperdphi_mat(t2, Z)
#######################################################################################################################################


######################################################################################################################################
#B is simply the basis:

#|B1(phi_1)   B2(phi_1)   ...     BD(phi_1)|
#|B1(phi_2)   B2(phi_2)   ...     B3(phi_2)|
#|...         ...         ...     ...      |
#|B1(phi_n)   B2(phi_n)   ...     BD(phi_n)|

B = evaluatep(phi, bbasis)
dB = evaluatep_dphi(phi, bbasis)

#W is the list of all weights learned for the first phi_dot at each timestep. To use it to train, we repeat each weight v times
#since these are only time dependent and we need to repeat them for the training
W = defweights(v, weights, D)
#######################################################################################################################################


#We train our system with equation (20). R is everything which has to be multiplied by A, Y is everything A-independent
#such that R*A = Y
R = precoff(phi, W, X, LVt, LVt_X, LVphi, LVphi_X)
Y = vector_b(phi, W, X, t, m0_2, m1_2, l0, l1)

A = R \ Y

#println(norm(Y))
#println(norm(R*A - Y))

@save "A" A




