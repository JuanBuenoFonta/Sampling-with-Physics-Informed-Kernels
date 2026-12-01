#In this part of the procedure we sample from the new S0 that emerges from the variation of the action. When we use basis which are non
#at t = 0 for the perturbation matrix, S0 changes
#To do so, I use a PIK setup again, but this time from S_0^(0) to S_0^(1)


#with S0_weights the phi weights of S0^(0) are meant, in our case m0_2 and l0 assuming we use the polynomial basis for the action
S0_weights = zeros(l)
S0_weights[1] = m0_2
S0_weights[2] = l0

#The T-vector gives (T1(0), T2(0), ..., Ts(0))
T = evaluatec([0.0], cbasis)

#S is simply the T vector repeated l times
S = vcat(kron(T, ones(l))...)

#At0 is supossed to be the coefficient matrix at time 0 already multiplied by the time coefficients
At0 = S.*A
@save "At0_last" At0

n = 100000
m2 = 100
D2 = 20

#Using PIKs, samples are taken from the new S0
phia, weights7 = system_solvert0(m2, n, D2, At0, X, S0_weights)
@save "phia_s1" phia
