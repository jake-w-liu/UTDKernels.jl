"""
Diagnostic utilities for inspecting intermediate UTD quantities.
"""

"""
    inspect_kp_terms(wedge, ang, k, L)

Print a diagnostic summary of all four KP terms for debugging.
"""
function inspect_kp_terms(wedge::Wedge, ang::RayAngles, k::Number, L::Number)
    report = wedge_transition_args(wedge, ang, k, L)
    n = wedge_n(wedge)
    phi, phip, mirrored = _effective_angles_for_kp(wedge, ang)
    terms = kp_four_terms(phi, phip, n)
    order = _kp_term_order(mirrored)

    println("Wedge: α=$(wedge.alpha), n=$n, ν=$(wedge_nu(wedge))")
    println("Angles: φ=$phi, φ'=$phip", mirrored ? " (counted from the n-face)" : "")
    println("k=$k, L=$L")
    println()
    for j in 1:4
        psi = terms.psi[j]
        Nj  = terms.Nj[j]
        aj  = 2 * report.gj[order[j]]^2
        Xj  = report.Xj[order[j]]
        # An infinite argument of a complex wavenumber has the same limit F = 1
        # that the coefficient uses.
        Fj  = isinf(Xj) ? one(complex(float(real(Xj)))) : F_utd(Xj)
        println("Term $j: ψ=$(round(psi, digits=4)), N=$Nj, " *
                "a=$(round(aj, digits=6)), X=$(round(Xj, digits=6)), " *
                "F=$(round(Fj, digits=6)), cot(ψ)=$(round(cot(psi), digits=6))")
    end
end
