bbasis3 = BasisB(D3)

O1 = evaluates(phia, abasis)
dO1 = evaluates_dphi(phia, abasis)
Z = zeros(length(phia))

O1_X = evaluates(Z, abasis)
dO1_X = evaluates_dphi(Z, abasis)


Z = ones(length(phia))*X
OX_in = evaluates(Z, abasis)
dOX_in = evaluates_dphi(Z, abasis)
dO_in = evaluates_dphi(phia, abasis)


B2 = evaluatep(phia, bbasis)


weights, samples = system_solverout(t2, phia, D3, m0_2, m1_2, l0, l1, X, A)
phi_chf = last(samples)
@save "phi_chf" phi_chf
#@save "phi_fo2D2" phif_5
@save "weight_chf" weights
@save "samples_chf" samples

Sa = S1_sampt0(D2, m2, phi_chf, weights7, X, m0_2, m1_2, l0, l1)

S_s1 = S1_sampout(A, Sa, m2, phi_chf, weights, X)
#S_cos0 = S1_sampout(A, Sa, m2, phi_prob2, weights, X)
@save "S_s1" S_s1
