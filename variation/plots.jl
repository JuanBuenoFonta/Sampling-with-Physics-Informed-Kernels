using JLD2
using Plots
using QuadGK

function prequartic_u(phi, m1_2, l1)
    S = 0.5*m1_2*phi.^2 + 0.25*l1*phi.^4
    return S
end

function quartic_u(phi, m1_2, l1)
    S = 0.5*m1_2*phi.^2 + 0.25*l1*phi.^4
    return exp(-S)
end

function quartic(phi, m1_2, l1)
    norm, err = quadgk(phi -> quartic_u(phi,m1_2,l1), -Inf, Inf)
    return 1/norm*quartic_u(phi, m1_2, l1)
end

function sampler(mu, sigma, n)
    return randn(n).*sigma .+ mu
end


@load "y" y
#@load "phi_f" phi_fD3

#@load "phi_fo1" phi_f
#@load "phi_fo2" phif_2
#@load "phi_fo3" phif_3
#@load "phi_fo4" phif_4
#@load "phi_fo5" phif_5

#@load "phi_fo1D3" phi_f
#@load "phi_fo2D3" phif_2
#@load "phi_fo3D3" phif_3
#@load "phi_fo4D3" phif_4
#@load "phi_fo5D3" phif_5

#@load "phi_fo1D2" phi_f
#@load "phi_fo2D2" phif_2

#@load "phi_poly2" phif_2
#@load "phi_polyD5" phi_f
#@load "phi_polyD52.2" phif_2

#@load "phif_2" phif_2
#@load "phif_3" phif_3
#@load "phif2.0_4" phif_4
#@load "phif2.0_5" phif_5
#@load "phif2.0_6" phif_6
#@load "phif2.0_2" phif_2
#@load "phif2.0_3b" phif_3
#@load "phif2.0_2b" phif_2b
#@load "phib_f" phib_f

#@load "phifc22.0_2" phif_2
#@load "phifc22.0_3" phif_3
#@load "phifc22.0_4" phif_4

#@load "actual_phi" phia

#@load "phi_poly" phi_poly
#@load "phi_poly2" phi_poly2

#@load "phi_s0" phi_s0
#@load "phi_s02" phi_s02
#@load "phi_s03" phi_s03
#@load "phi_ref" phi_ref


#@load "phi_cos" phi_cos
#@load "phi_cos2" phi_cos2
#@load "phi_cos3" phi_cos3
#@load "phi_cos4" phi_cos4
#@load "phi_cos5" phi_cos5
#@load "phi_cos6" phi_cos6
#@load "phi_cos7" phi_cos7
#@load "phi_cos8" phi_cos8
#@load "phi_cos9" phi_cos9
#@load "phi_cos10" phi_cos10
#@load "phi_cos11" phi_cos11
#@load "phi_cos12" phi_cos12
#@load "phi_cos13" phi_cos13

#@load "phi_cos2_ref" phi_cos2_ref
#@load "phi_cos3_ref" phi_cos3_ref

#@load "phi_cos0" phi_cos0_ref
#@load "phi_cos0r" phi_cos0r

#@load "phia_it" phia

#@load "phi_cosb" phi_prob2

#@load "S1" S1
#@load "S_cos0" S_cos0
#@load "training_phi" phi

#@load "phi_check" phi_check
#@load "phi_cosb2" phi_cosb2
#@load "phi_cosb3" phi_cosb3
#@load "phi_cosb4" phi_cosb4
#@load "phi_m1" phi_m1
#@load "phia_cos1" phia
#@load "phi_m2" phi_m2
#@load "phia_cos2" phia
#@load "phi_m3" phi_m3
#@load "phia_cos3" phia
#@load "phi_m4" phi_m4
#@load "phia_cos4" phia
#@load "phi_m1b" phi_m1b
#@load "phi_m2b" phi_m2b
#@load "phia_m2b" phia
#@load "phi_m3b" phi_m3b
#@load "phia_m3b" phia
#@load "phi_m4b" phi_m4b
#@load "phia_m4b" phia
#@load "phi_s1" phi_s1
@load "phi_chf" phi_chf

#phi0 = sampler(0.0, 1, 100000)

s1 = 500
x1 = collect(LinRange(-4.0, 4.0, s1))

m1_2 = -2
l1 = 0.5

z = quartic.(x1, m1_2, l1)

#phi1 = sampler(2.0, 1.0, 50000)
#phi2 = sampler(-2.0, 1.0, 50000)
#phi3 = sampler(0.0, 2.0, 100000)

#phi = vcat([phi1, phi2])


bin_width = 0.05
edges = minimum(phi_chf):bin_width:maximum(phi_chf)
#edges = minimum(S1):bin_width:maximum(S1)


#histogram(phia, bins=edges, xlims=(-6, 6), normalize = true, alpha = 0.5)

#histogram(phif_2, bins=edges, xlims=(-6, 6), normalize = true, alpha = 0.5)
#histogram(phib_f, bins=edges, xlims=(-6, 6), normalize = true, alpha = 0.5)
#histogram!(phif_2b, bins=edges, xlims=(-4, 4), normalize = true, alpha = 0.5)
#histogram(phif_2, bins=edges, xlims=(-4, 4), normalize = true, alpha = 0.5)
#histogram!(phif_3, bins=edges, xlims=(-4, 4), normalize = true, alpha = 0.2)
#histogram!(phif_4, bins=edges, xlims=(-4, 4), normalize = true, alpha = 0.5)
#histogram!(phif_5, bins=edges, xlims=(-4, 4), normalize = true, alpha = 0.5)
#histogram!(phif_6, bins=edges, xlims=(-4, 4), normalize = true, alpha = 0.5)

#histogram!(phi_fD3, bins=edges, xlims=(-6, 6), normalize = true, alpha = 0.5)

#histogram!(phif_2, bins=edges, xlims=(-4, 4), normalize = true, alpha = 0.2)


#histogram(phi_poly, bins=edges, xlims=(-6, 6), normalize = true, alpha = 0.5)
#histogram!(phi_poly2, bins=edges, xlims=(-6, 6), normalize = true, alpha = 0.5)

#histogram(phi_ref, bins=edges, xlims=(-6, 6), normalize = true, alpha = 0.5)
#histogram(phi_cos, bins=edges, xlims=(-4, 4), normalize = true, alpha = 0.5, label = "Samples, (no action variance).", xlabel = "φ", ylabel = "p(φ)", framestyle = :origin, foreground_color_axis = :black, left_margin = 3Plots.mm, bottom_margin = 1Plots.mm, legend = :top, size = (900,600), legendfontsize = 11, tickfontsize = 11, guidefontsize = 11)
#histogram!(phi_cos2, bins=edges, xlims=(-6, 6), normalize = true, alpha = 0.5)


#histogram(samples_S_fin, bins=edges, xlims=(-6, 6), normalize = true, alpha = 0.2)
#histogram!(phi_cos6, bins=edges, xlims=(-4, 4), normalize = true, alpha = 0.5, label = "Samples, fifth step of action variance.")
#histogram!(phi_cos3, bins=edges, xlims=(-6, 6), normalize = true, alpha = 0.5)
#histogram!(phi_cos4, bins=edges, xlims=(-6, 6), normalize = true, alpha = 0.5)
#histogram!(phi_cos5, bins=edges, xlims=(-6, 6), normalize = true, alpha = 0.5)
#histogram!(phi_cos6, bins=edges, xlims=(-6, 6), normalize = true, alpha = 0.5)
#histogram!(phi_cos7, bins=edges, xlims=(-6, 6), normalize = true, alpha = 0.5)
#histogram!(phi_cos8, bins=edges, xlims=(-6, 6), normalize = true, alpha = 0.5)
#histogram!(phi_cos9, bins=edges, xlims=(-6, 6), normalize = true, alpha = 0.5)
#histogram!(phi_cos10, bins=edges, xlims=(-6, 6), normalize = true, alpha = 0.5)
#histogram!(phi_cos11, bins=edges, xlims=(-6, 6), normalize = true, alpha = 0.5)
#histogram!(phi_cos12, bins=edges, xlims=(-6, 6), normalize = true, alpha = 0.5)
#histogram!(phi_cos0_ref, bins=edges, xlims=(-6, 6), normalize = true, alpha = 0.5)

#histogram(phi_check, bins=edges, normalize = true, alpha = 0.5, label = "Samples, (no action variance).")
histogram(phi_chf, bins=edges, normalize = true, alpha = 0.5, label = "Samples.", xlabel = "φ", ylabel = "p(φ)",framestyle = :origin, foreground_color_axis = :black, left_margin = 3Plots.mm, bottom_margin = 1Plots.mm, legend = :top, size = (900,600), legendfontsize = 11, tickfontsize = 11, guidefontsize = 11)
#histogram(phi_m4b, bins=edges, xlims=(-3.8, 3.9), ylims = (-0.02, 0.7), normalize = true, alpha = 0.5,framestyle = :none, foreground_color_axis = :black, left_margin = 1Plots.mm, bottom_margin = 1Plots.mm, size = (900,600), tickfontsize = 11, guidefontsize = 11, edgecolor = "none", linecolor=nothing, linewidth=0, legend = false, fillcolor = :orange)


#edges = minimum(phia):bin_width:maximum(phia)
#histogram(phi0, bins=edges, normalize = true, alpha = 0.5, label = "Samples from initial distribution.", xlabel = "φ", ylabel = "p_0(φ)",framestyle = :origin, foreground_color_axis = :black, left_margin = 3Plots.mm, bottom_margin = 1Plots.mm, legend = :left, size = (900,600), legendfontsize = 11, tickfontsize = 11, guidefontsize = 11)


#histogram(phi0, bins=edges, xlims=(-6, 6), normalize = true, alpha = 0.5)
plot!(x1,z, lw = 3, label = "Theoretic Distribution.", linecolor=:black)

#scatter(phi_prob2, prequartic_u(phi_prob2, m1_2, l1), ms = 1.0, markerstrokewidth=0.05)
#scatter!(phi_prob2, S_cos2, ms = 1.0, mc =:red, markerstrokewidth=0.05)

#plot(phi_prob2, prequartic_u(phi_prob2, m1_2, l1))
#plot!(phi_prob2,S_cos0)

#s2 = 250
#x2 = collect(LinRange(-2.5, 2.5, s2))
#scatter(x2, y, ylims = (-2,2))
