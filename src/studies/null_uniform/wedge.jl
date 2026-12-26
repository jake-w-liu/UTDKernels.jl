# Sommerfeld half-plane spectral model and its canonical reduction.
#
# Geometry: PEC wedge with interior angle (2 - N) pi and exterior field
# region 0 < phi < N pi.  The edge is along z; the transverse wave scale
# is the dimensionless product Krho = k * rho (normal incidence,
# e^{+i omega t} convention, outgoing field ~ exp(-i Krho)).  The paper's
# electromagnetic example is the half-plane, N = 2.
#
# Scalar eigenfunction solution (Dirichlet :soft for E_z, Neumann :hard
# for H_z):
#   u(rho,phi) = (4/N) sum_{m>=1} i^{nu_m} J_{nu_m}(Krho) s(nu_m phi)
#                s(nu_m phi_i)  +  (2/N) J_0(Krho)   [Neumann only]
# with nu_m = m/N, s = sin (soft) or cos (hard).
#
# Sommerfeld spectral kernel (period 2N pi in alpha = phi + sigma):
#   f(alpha) = (1/2N)[cot((alpha+pi-phi_i)/(2N))
#                   ± cot((alpha+pi+phi_i)/(2N))]
# (+ Neumann/hard, - Dirichlet/soft in the second cotangent).
# Poles: alpha_p = -pi -/+ phi_i + 2N pi m.  Residues are +1 on the
# first cotangent family and +/-1 on the second (+ Neumann, - Dirichlet);
# for the Neumann kernel both families have residue +1.
# Hard-kernel zeros: alpha_z = -pi + m N pi.
#
# Diffracted field on the Sommerfeld contour (verified against
# eigenfunction - GO to ~1e-14 for N = 2):
#   u^d = s(-2 pi) - s(0),
#   s(sigma0) = (1/2 pi i) ∫_{SDP(sigma0)} f(phi + sigma)
#               e^{-i Krho cos sigma} d sigma,
#   SDP(sigma0):  sigma(b) = sigma0 + sign(b) acos(sech b) + i b,
#                 d sigma/db = sech(b) + i,  b in (-inf, inf).
# Along this contour Re(-i cos sigma) = -sinh(|b|) tanh(|b|), so the
# integrand decays doubly exponentially and the phase at the saddle is
# exp(-i Krho), the outgoing cylindrical factor.
#
# Local canonical reduction about each saddle sigma0 in 2 pi Z.
#   u = c sin((sigma - sigma0)/2),   c = e^{-i pi/4} sqrt(2 Krho),
#   sigma(u) = sigma0 + 2 asin(u/c),   du/d sigma = (c/2) cos((sigma-sigma0)/2),
# gives e^{-i Krho cos sigma} = e^{-i Krho} e^{-u^2}, so the mapped SDP is the
# real u-axis.  With that contour the pole sheets are fixed, and
#   s(sigma0) = -(e^{-i Krho}/2) I_c,
#   I_c = (i/pi) ∫ \tilde a(u) e^{-u^2} / prod_j (z_j - u) du,
#   \tilde a(u) = f(phi + sigma(u)) prod_j (z_j - u) / J(u),
#   z_j = c sin((sigma_{p,j} - sigma0)/2).
# For N = 2 every 4 pi image of the kernel poles sigma_p = -phi - pi
# +/- phi_i + 4 pi m maps onto the same two points z_1, z_2, so the
# canonical integral is exactly a two-pole canonical form.  The hard
# kernel zero sigma_z = pi - phi places an exact spectral amplitude zero
# that reaches sigma0 at phi = pi: the mapped null coordinate
# Lambda = -u(sigma_z) vanishes there for both saddles.

"""
    wedge_kernel(alpha, phi_i, N, polarization)

Sommerfeld spectral kernel for the PEC wedge. `polarization` is `:soft`
(Dirichlet, E_z) or `:hard` (Neumann, H_z).
"""
function wedge_kernel(alpha::Number, phi_i::Real, N::Real,
                      polarization::Symbol)
    polarization in (:soft, :hard) ||
        throw(ArgumentError("polarization must be :soft or :hard"))
    isfinite(N) && UTDKernels._primal_value(N) > 0 || throw(ArgumentError("wedge index N must be positive and finite"))
    _as_complex(alpha, "spectral angle")
    isfinite(phi_i) || throw(ArgumentError("source angle must be finite"))
    A = (alpha + pi - phi_i) / (2N)
    B = (alpha + pi + phi_i) / (2N)
    s = polarization === :soft ? -1 : 1
    return (cot(A) + s * cot(B)) / (2N)
end

"""
    wedge_kernel_zeros(N) -> zeros of the hard kernel (mod 2Nπ)

Zeros of the Neumann kernel numerator sin((α+π)/N): α = -π + m Nπ.  The
soft kernel has no corresponding moving zero.
"""
function wedge_kernel_zeros(N::Real)
    isfinite(N) && UTDKernels._primal_value(N) > 0 || throw(ArgumentError("wedge index N must be positive and finite"))
    t = UTDKernels._typed_pi(N)
    zeros = [(m * float(N) - 1) * t for m in 0:4]
    all(UTDKernels._number_isfinite, zeros) || throw(DomainError(
        zeros, "kernel zero locations exceed the active numeric range"))
    return zeros
end

"""
    wedge_kernel_poles(φ_i, N) -> kernel poles in the alpha-plane
"""
function wedge_kernel_poles(phi_i::Real, N::Real)
    isfinite(N) && UTDKernels._primal_value(N) > 0 && isfinite(phi_i) || throw(ArgumentError(
        "source angle must be finite and wedge index positive and finite"))
    i, n = promote(float(phi_i), N)
    t = UTDKernels._typed_pi(i)
    poles = typeof(complex(i))[]
    for m in -2:3, s in (-1, 1)
        push!(poles, s*i + (2m*n - 1)*t)
    end
    all(UTDKernels._number_isfinite, poles) || throw(DomainError(
        poles, "kernel pole locations exceed the active numeric range"))
    return poles
end

# SpecialFunctions differentiates the Bessel argument but supplies no
# order derivative. For a moving wedge index, differentiate Schläfli's
# representation (DLMF 10.9.6). On the infinite leg set y = x sinh(t).
# Keep the library primal so quadrature noise cannot decide series truncation.
function _wedge_besselj(nu, x)
    UTDKernels._scalar_contains_ad(nu) || return besselj(nu, x)
    n, r = UTDKernels._primal_value.((nu, x))
    arc(θ) = cos(x*sin(θ) - nu*θ)
    leg(y) = exp(-y - nu*asinh(y/x)) / hypot(x, y)
    a = first(quadgk(arc, 0.0, Float64(π); order=15, atol=2e-14))
    b = first(quadgk(leg, 0.0, Inf; order=15, rtol=2e-14))
    value = (a - sinpi(nu)*b) / π
    return besselj(n, r) + (value - UTDKernels._primal_value(value))
end

_wedge_type(k, p, i, n) = Complex{promote_type(typeof(float(k)), typeof(float(p)), typeof(float(i)), typeof(n))}

"""
    wedge_eigenfunction(Kρ, φ, φ_i, N, polarization; rtol=1e-13)

Converged eigenfunction-series solution of the wedge problem.
"""
function wedge_eigenfunction(Krho::Real, phi::Real, phi_i::Real, N::Real,
                             polarization::Symbol; rtol::Real=1e-13,
                             mmax::Integer=200_000)
    result = _wedge_series(Krho, phi, phi_i, N, polarization; rtol, mmax)
    return _wedge_type(Krho, phi, phi_i, N)(result)
end

function _wedge_series(Krho, phi, phi_i, N, polarization; rtol=1e-13, mmax=200_000)
    polarization in (:soft, :hard) ||
        throw(ArgumentError("polarization must be :soft or :hard"))
    all(isfinite,(Krho,phi,phi_i,N)) && min(UTDKernels._primal_value(Krho),UTDKernels._primal_value(N))>0 || throw(ArgumentError("finite angles and positive finite Krho,N are required"))
    isfinite(rtol) && rtol>0 || throw(ArgumentError("rtol must be positive and finite"))
    mmax>=1 || throw(ArgumentError("mmax must be positive"))
    soft = polarization === :soft
    Krho, phi, phi_i, N = (Krho, phi, phi_i, N) .+ 0.0
    acc = complex(0.0)
    soft || (acc += (2.0 / N) * besselj(0.0, Krho))
    A = 4.0 / N
    smallrun = 0
    converged=false
    for m in 1:mmax
        nu = m / N
        ang = soft ? sin(nu * phi) * sin(nu * phi_i) :
                     cos(nu * phi) * cos(nu * phi_i)
        term = A * complex(cospi(nu/2), sinpi(nu/2)) * _wedge_besselj(nu, Krho) * ang
        acc += term
        if abs(term) <= rtol * max(abs(acc), 1e-300)
            smallrun += 1
            if smallrun>=8
                converged=true
                break
            end
        else
            smallrun = 0
        end
    end
    converged || throw(ArgumentError("wedge eigenfunction series did not converge within mmax=$mmax"))
    return acc
end

"""
    wedge_go(Kρ, φ, φ_i, N, polarization; half_weight=false, pv_tol=nothing)

Geometrical-optics part of the wedge field for a source at φ_i with faces
at φ = 0 and φ = Nπ.  Covers the incident wave and single reflections off
lit faces.  An observer on a face, within the rounding of its azimuth,
receives the limit from the exterior.
With `half_weight=false` each constituent is counted only
strictly inside its lit sector (the boundary value itself is not
assigned).  With `half_weight=true` the symmetric half-residue boundary
convention is applied: a constituent exactly on its transition boundary
contributes one half of its wave, paired with the symmetric
principal-value convention of [`moment_int_plane`](@ref). For a half-plane,
supplying `pv_tol` gives half weight throughout the same mapped pole band
as [`wedge_diffracted_model`](@ref).
"""
function wedge_go(Krho::Real, phi::Real, phi_i::Real, N::Real,
                  polarization::Symbol; half_weight::Bool=false,
                  pv_tol::Union{Nothing,Real}=nothing)
    result = _wedge_go(Krho, phi, phi_i, N, polarization, half_weight, pv_tol)
    return _wedge_type(Krho, phi, phi_i, N)(result)
end

function _wedge_go(Krho, phi, phi_i, N, polarization, half_weight, pv_tol)
    polarization in (:soft,:hard) || throw(ArgumentError("polarization must be :soft or :hard"))
    all(isfinite,(Krho,phi,phi_i,N)) && min(UTDKernels._primal_value(Krho),UTDKernels._primal_value(N))>0 || throw(ArgumentError("finite angles and positive finite Krho,N are required"))
    _check_pv(pv_tol)
    h = UTDKernels._primal_value(N)
    h == 2 || pv_tol === nothing ||
        throw(ArgumentError("pv_tol requires the half-plane map (N = 2)"))
    p, i = promote(float(phi), float(phi_i))
    n = N
    if h != 2
        p, i, n = promote(p, i, N)
    end
    t = UTDKernels._typed_pi(p)
    x, a = UTDKernels._primal_value.((p, i))
    # In the half-plane each GO term must use the very same signed
    # half-angle as its diffracted pole, before widening by k or N.
    direct, reflected = if h == 2
        _halfplane_cosines(x, a)
    else
        (x >= a ? (a+t)-x : x-(a-t), (t-a)-x)
    end
    weight(d) = begin
        in_band = pv_tol === nothing ? half_weight && iszero(d) :
            abs(sqrt(UTDKernels._primal_value(Krho))*d) <= UTDKernels._primal_value(pv_tol)
        return in_band ? one(x)/2 : d > 0 ? one(x) : zero(x)
    end
    # Accumulate the phases in at least binary64.
    k, p, i, n = (Krho, p, i, n) .+ 0.0
    u = zero(complex(zero(k) * p))
    # The azimuth of a face can round beyond it.
    slack(angle) = 2max(eps(float(UTDKernels._primal_value(angle))), eps(h*t))
    -slack(phi) <= x <= h*t + slack(phi) || return u
    w = weight(direct)
    u += w * cis(k * cos(p-i))
    sign = polarization === :soft ? -1 : 1
    if h == 2
        # The two reflected images are one ray on the half-plane. At
        # incidence π it can still carry a half weight inside the PV band.
        phase = x+a <= 2t ? p+i : p+i-2n*UTDKernels._typed_pi(n)
        u += sign * weight(reflected) * cis(k * cos(phase))
    else
        # A ray on a face meets the boundary of the wave reflected there
        # together with that of the incident wave. Rounding must not separate
        # the two.
        on_o = abs(min(x,a)) <= slack(phi)
        on_n = abs(h*t-max(x,a)) <= slack(phi)
        if on_o || 0 <= a < t
            u += sign * weight(on_o ? direct : reflected) * cis(k * cos(p+i))
        end
        if on_n || a > (h-1)*t
            inside = on_n ? direct : x-((2h-1)*t-a)
            u += sign * weight(inside) * cis(k * cos(p+i-2n*UTDKernels._typed_pi(n)))
        end
    end
    return u
end

"""
    wedge_diffracted(Kρ, φ, φ_i, N, polarization; half_weight=false, pv_tol=nothing) -> u^d

Diffracted reference field `u - u^GO` from the converged eigenfunction
series and the geometrical-optics constituents.  Off the shadow and
reflection boundaries this is a converged reference; exactly on a
boundary the two-sided prescription differs by half a residue and the
boundary value is not assigned by this function.  `half_weight` selects
the symmetric half-residue GO convention of [`wedge_go`](@ref).
"""
function wedge_diffracted(Krho::Real, phi::Real, phi_i::Real, N::Real,
                          polarization::Symbol; half_weight::Bool=false,
                          pv_tol::Union{Nothing,Real}=nothing, kw...)
    u = _wedge_series(Krho, phi, phi_i, N, polarization; kw...)
    go = _wedge_go(Krho, phi, phi_i, N, polarization, half_weight, pv_tol)
    return _wedge_type(Krho, phi, phi_i, N)(u-go)
end

"""
    wedge_sdp_quadrature(Kρ, φ, φ_i, N, polarization; saddle, B, rtol)

Converged quadrature of one Sommerfeld saddle contribution

    s(σ0) = (1/2πi) ∫_{SDP(σ0)} f(φ + σ) e^{-i Kρ cos σ} dσ,

on the exact steepest-descent contour through σ0.  Only saddles with
cos σ0 = +1 (σ0 ∈ 2πℤ: the outgoing-sheet saddles 0 and -2π of the
half-plane decomposition) are supported.  The contour is
σ(b) = σ0 + sign(b) acos(sech b) + i b, for which cos(Re σ) cosh(Im σ) = 1
and the integrand decays like exp(-Kρ sinh|b| tanh|b|).  A kernel pole
exactly at σ0 places a singularity on the contour; that is the physical
transition point and is handled by the canonical model, not by this
quadrature.
"""
function wedge_sdp_quadrature(Krho::Real, phi::Real, phi_i::Real, N::Real,
                              polarization::Symbol; saddle::Real=0.0,
                              B::Real=7.0, rtol::Real=1e-13)
    k = _positive_real(Krho, "Krho")
    B > 0 || throw(ArgumentError("B must be positive"))
    abs(cos(saddle) - 1) < 1e-9 || throw(ArgumentError(
        "only saddles with cos(saddle) = 1 (saddle in 2πℤ) are supported"))
    integrand = b -> begin
        sig = saddle + sign(b) * acos(sech(b)) + im * b
        wedge_kernel(phi + sig, phi_i, N, polarization) *
            exp(-im * k * cos(sig)) * (sech(b) + im)
    end
    val, err = quadgk(integrand, -B, 0.0, B; rtol=rtol, maxevals=10^7)
    err > 1e-9 * max(1.0, abs(val)) &&
        @warn "wedge_sdp_quadrature loose tolerance" err val
    return val / (2pi * im)
end

"""
    wedge_diffracted_sdp(Kρ, φ, φ_i, N, polarization; kw...) -> u^d

Two-saddle Sommerfeld decomposition `s(-2π) - s(0)` of the diffracted
field.  For the half-plane this equals `wedge_diffracted` to quadrature
accuracy at every interior angle; on an exact shadow or reflection
boundary the two-sided eigenfunction/GO reference and the saddle sum
differ by the boundary half-residue convention.
"""
function wedge_diffracted_sdp(Krho::Real, phi::Real, phi_i::Real, N::Real,
                              polarization::Symbol; kw...)
    return wedge_sdp_quadrature(Krho, phi, phi_i, N, polarization;
                                saddle=-2pi, kw...) -
           wedge_sdp_quadrature(Krho, phi, phi_i, N, polarization;
                                saddle=0.0, kw...)
end

# ---- canonical reduction -----------------------------------------------

"""
    wedge_phase_map(Kρ; saddle=0) -> (u_of, sigma_of, jac, c, J0)

Exact local phase map about an outgoing-sheet saddle σ0 ∈ 2πℤ:

    u(σ) = c sin((σ - σ0)/2),   c = e^{-iπ/4} √(2Kρ),
    σ(u) = σ0 + 2 asin(u/c)        (branch through σ0),
    J(σ) = du/dσ = (c/2) cos((σ - σ0)/2),

for which e^{-iKρ cos σ} = e^{-iKρ} e^{-u²}.  `J0 = c/2` is the Jacobian
at the saddle.  The map is 4π-periodic in σ and conformal for
|σ - σ0| < π, equivalently |u| < |c|.
"""
function wedge_phase_map(Krho::Real; saddle::Real=zero(Krho))
    Krho, saddle = promote(_positive_real(Krho, "Krho"), float(saddle))
    abs(cos(saddle) - 1) < 1e-9 || throw(ArgumentError(
        "only saddles with cos(saddle) = 1 (saddle in 2πℤ) are supported"))
    root = sqrt(Krho)
    c = complex(root, -root)
    u_of = sigma -> c * sin((sigma - saddle) / 2)
    sigma_of = u -> saddle + 2 * asin(u / c)
    jac = sigma -> (c / 2) * cos((sigma - saddle) / 2)
    return (u_of=u_of, sigma_of=sigma_of, jac=jac, c=c, J0=c / 2,
            saddle=saddle)
end

# With P=cos(φ/2), S=sin(φ/2), I=cos(φᵢ/2), J=sin(φᵢ/2),
# zw = c²(I²−S²) = c²(P²−J²). Cancel the common factor in
# (Rz w + Rw z + ã(0))/(zw) before a mapped pole reaches the saddle.
function _regular_saddle(c, p, i, o, pol, residues)
    S, P = sincos(p/2)
    J, I = sincos(i/2)
    function term(a, b)
        h = (1-2a)*o
        if a == b
            return (pol === :soft ? J : h*P) / (c*(I+h*S))
        end
        return (pol === :soft ? -h*I : -S) / (c*(P+h*J))
    end
    # At a branch tip take the mean of the two adjacent lifts.
    choices(x) = abs(real(x)) == 0.5 ? (0,1) : (iszero(real(x)) ? 0 : 1,)
    r, d = choices(residues[1]), choices(residues[2])
    return sum(term(a,b) for a in r, b in d)/(length(r)*length(d))
end

"""
    wedge_canonical_model(Kρ, φ, φ_i, N, polarization; saddle, ncoef)

Canonical data for one local saddle contribution of the half-plane
(N = 2) diffracted field.  The kernel poles
σ_p = -φ - π ± φ_i + 4πm all alias under the 4π-periodic phase map onto
exactly two points z_1, z_2; extracting them gives

    s(σ0) = prefactor · I_c,
    I_c = (i/π) ∫ ã(u) e^{-u²} / [(z_1 - u)(z_2 - u)] du,

with `prefactor = -e^{-iKρ}/2` and
`ã(u) = f(φ+σ(u)) (z_1-u)(z_2-u) / J(u)` analytic on |u| < |c|.

Returns a NamedTuple with `poles` (mapped z_j), `zeros` (mapped kernel
zeros, hard polarization only), `lambda` (mapped null coordinate
-u(σ_z) of the σ-plane kernel zero nearest the saddle, the
branch-consistent record of the model's null coordinate; `NaN` for soft
polarization, whose kernel has no such zero),
`amplitude_u`, `coefficients` (Taylor coefficients
c_m = ã^{(m)}(0)/m!), `pole_limits` (analytic removable limits of ã at
each z_j, see below), `prefactor`, `maps`, `residues` (signed residues on
the principal lift, zero on the other lift), and `regular` (the finite
saddle term after pole extraction).

The pole sheets of the mapped real-axis integral are the analytic
continuations selected by [`moment_int_plane`](@ref): the upper-plane
value for Im z_j > 0 and its Stokes continuation for Im z_j < 0.

`pole_limits[j]` is the removable-singularity value of ã at z_j.  When
the principal-sheet preimage σ(z_j) of a mapped pole is itself a kernel
pole σ_p (which happens on the saddle lift the pole actually crosses),
the kernel residue Res_j multiplies the surviving regular factor and

    lim_{u→z_j} ã(u) = Res_j (z_j - z_{3-j});

when σ(z_j) is a regular point the factor (z_j - u) makes the limit
zero.  Mapped poles whose σ-plane preimage lies on a different
4π-periodic lift of the same algebraic z value therefore have a zero
limit even though a physical pole crossing may project onto them.
At a branch tip the quadratic map gives half the kernel residue.
"""
function wedge_canonical_model(Krho::Real, phi::Real, phi_i::Real, N::Real,
                               polarization::Symbol; saddle::Real=zero(Krho),
                               ncoef::Integer=14)
    Krho, phi, phi_i, saddle = promote(_positive_real(Krho, "Krho"), float(phi), float(phi_i), float(saddle))
    N == 2 || throw(ArgumentError(
        "the canonical pole-pair model is implemented for the half-plane N = 2"))
    polarization in (:soft, :hard) ||
        throw(ArgumentError("polarization must be :soft or :hard"))
    ncoef >= 1 || throw(ArgumentError("ncoef must be positive"))
    maps = wedge_phase_map(Krho; saddle=saddle)
    u_of = maps.u_of
    tπ = UTDKernels._typed_pi(phi)
    c = maps.c
    C = typeof(c)
    # On the principal lift |σ−saddle| ≤ π (mod 4π). Select the lift
    # in angle space, before mapping. Near a face the two mapped poles
    # may round to the same value and asin is singular at the branch tip.
    d, r = _halfplane_cosines(phi, phi_i)
    orientation = cos(saddle/2)
    zs = C[-c*orientation*r, -c*orientation*d]
    gap, _ = _halfplane_factors(c*orientation, phi, phi_i)
    residue(s) = begin
        x, y = UTDKernels._primal_value.((phi, phi_i))
        beta = x - s*y
        # At the branch tip u−z is quadratic in σ−σp, so the mapped
        # residue is one half of the kernel residue.
        sign = s == 1 || polarization === :hard ? one(C) : -one(C)
        if x == s*y || x == 2tπ + s*y || x == -2tπ + s*y
            return sign/2
        end
        return UTDKernels._primal_value(orientation)*sin(beta/2) < 0 ? sign : zero(C)
    end
    residues = C[residue(-1), residue(1)]
    regular = _regular_saddle(c, phi, phi_i, orientation, polarization, residues)
    pole_limits = C[gap * residues[1], -gap * residues[2]]
    if UTDKernels._primal_value(abs(zs[1])) > UTDKernels._primal_value(abs(zs[2]))
        reverse!(zs)
        reverse!(residues)
        reverse!(pole_limits)
    end
    # Rationalizing cos(v)-cos(h+y), with t=sin(y)=u/c,
    # cancels the extracted two-pole polynomial analytically. The remaining
    # inverse square root has exact binomial Taylor coefficients, avoiding
    # numerical Cauchy differentiation and retaining parameter tangents.
    b, a = sincos(phi_i/2)
    S, P = sincos(phi/2)
    sh, ch = orientation*P, -orientation*S
    # d*r = a²−ch². Rationalize the constant and linear terms
    # independently so a small physical slope survives near grazing.
    cancel = UTDKernels._primal_value(a*ch) < 0
    base = cancel ? d*r/(a-ch) : a+ch
    slope = cancel ? (P^2+(S*b)^2)/(1-a*ch) : 1+a*ch
    atilde = function (u)
        t = u / c
        w = sqrt(one(t) - t*t)
        loss = t*t/(one(w)+w)
        return polarization === :soft ?
            c * b * (base + sh*t - ch*loss) / w :
            c * (sh*base + t*slope + ch*(a*t+sh)*loss/w)
    end
    coeffs = Vector{C}(undef, ncoef + 1)
    q = one(real(c))
    inverse_c = inv(c)
    inverse_power = one(c)
    for m in 0:ncoef
        m >= 2 && (inverse_power *= inverse_c)
        coefficient = if m == 0
            polarization === :soft ? c*b*base : c*sh*base
        elseif iseven(m)
            q *= (m-1) / m
            polarization === :soft ? b*a*q*inverse_power : sh*ch*q*inverse_power
        elseif m == 1
            polarization === :soft ? b*sh : slope
        else
            polarization === :soft ? b*sh*q*inverse_power : a*ch*q*inverse_power
        end
        UTDKernels._number_isfinite(coefficient) || throw(DomainError(
            coefficient, "half-plane amplitude coefficient exceeds the active numeric range"))
        coeffs[m+1] = coefficient
    end
    # Mapped null coordinate: the hard-kernel zeros α_z = -π + 2πm sit at
    # σ_z = α_z - φ = -π - φ + 2πm in the σ plane.  The branch-consistent
    # record is the image of the σ-plane zero nearest the saddle, not the
    # mapped image of smallest |u|: distinct lifts alias onto ±u.
    zeros_u = C[]
    lambda = oftype(maps.c + phi + phi_i, NaN)
    if polarization === :hard
        sigma_zs = [(2m-1)*tπ - phi for m in -2:2]
        # A 2pi zero-family shift changes the mapped sign exactly. Avoid
        # a scale-dependent numerical deduplication of its periodic images.
        sigma_z = sigma_zs[argmin(abs.(UTDKernels._primal_value.(sigma_zs .- saddle)))]
        zero_base = convert(C, u_of(sigma_z))
        push!(zeros_u, zero_base)
        UTDKernels._primal_iszero(real(zero_base)) || push!(zeros_u, -zero_base)
        lambda = -zero_base
    end
    prefactor = -exp(-im * Krho) / 2
    return (saddle=saddle, poles=zs, zeros=zeros_u, lambda=lambda,
            amplitude_u=atilde, coefficients=coeffs,
            pole_limits=pole_limits,
            prefactor=prefactor, maps=maps, residues=residues, regular=regular)
end

@inline function _check_pv(tol)
    tol === nothing || (isfinite(tol) && UTDKernels._primal_value(tol) >= 0) ||
        throw(ArgumentError("pv_tol must be finite and nonnegative"))
    return nothing
end

"""
    moment_int_plane(z, m; pv_tol=nothing)

Fixed-real-contour moments C_0..C_m(z): the defining upper-half-plane
value `W_m(z)` for `Im z > 0` and its continuation
`W_m(z) - 2 z^m e^{-z^2}` for `Im z < 0` (the crossed-pole residue moves
to the geometrical-optics part).  With `pv_tol` set, a pole inside
`|Im z| <= pv_tol` of the real axis is evaluated by the symmetric
principal-value convention `C_m(z) = W_m(z) - z^m e^{-z^2}`, the
half-residue boundary value paired with half-weight geometrical-optics
constituents.
"""
function moment_int_plane(z::Number, m::Integer;
                          pv_tol::Union{Nothing,Real}=nothing)
    _check_pv(pv_tol)
    zz = _as_complex(z)
    y = UTDKernels._primal_value(imag(zz))
    if pv_tol !== nothing && abs(y) <= UTDKernels._primal_value(float(pv_tol))
        W = faddeeva_moments(zz, m)
        e = exp(-zz * zz)
        return [W[j + 1] - e * zz^j for j in 0:m]
    elseif y < 0
        # Reflect the real contour instead of subtracting two potentially
        # unbounded residues in the lower half-plane.
        W = faddeeva_moments(-zz, m)
        return [iseven(j) ? -W[j + 1] : W[j + 1] for j in 0:m]
    end
    return collect(faddeeva_moments(zz, m))
end

function _validate_canonical_poles(zs; distinct=true)
    length(zs) in (1,2) || throw(ArgumentError("only one or two poles supported"))
    all(z -> z isa Number && isfinite(real(z)) && isfinite(imag(z)),zs) || throw(ArgumentError("mapped poles must be finite numbers"))
    !distinct || length(zs)==1 || abs(zs[2]-zs[1])>1e-12 || throw(ArgumentError("mapped pole pair is degenerate"))
    return nothing
end

"""
    canonical_pole_pair_value(zs, coeffs_u, order; pv_tol=nothing)

Evaluate `I_c ≈ Σ_{m<=order} c_m [C_m(z_1) - C_m(z_2)] / (z_2 - z_1)` for
a two-pole extraction, or the single-pole form when `zs` has one entry.
`pv_tol` selects the symmetric principal-value convention of
[`moment_int_plane`](@ref) for a mapped pole on the real axis.
"""
function canonical_pole_pair_value(zs::AbstractVector,
                                   coeffs_u::AbstractVector,
                                   order::Integer;
                                   pv_tol::Union{Nothing,Real}=nothing)
    _validate_canonical_poles(zs)
    all(v -> v isa Number && UTDKernels._number_isfinite(v), coeffs_u) || throw(ArgumentError("amplitude coefficients must be finite numbers"))
    isempty(coeffs_u) && throw(ArgumentError("amplitude coefficients must not be empty"))
    order >= 0 || throw(ArgumentError("order must be nonnegative"))
    M = min(order, length(coeffs_u) - 1)
    if length(zs) == 1
        W = moment_int_plane(zs[1], M; pv_tol=pv_tol)
        return sum(coeffs_u[m + 1] * W[m + 1] for m in 0:M)
    end
    length(zs) == 2 ||
        throw(ArgumentError("only one or two poles supported"))
    dz = zs[2] - zs[1]
    abs(dz) > 1e-12 ||
        throw(ArgumentError("mapped pole pair is degenerate"))
    _close_poles(zs[1],zs[2],pv_tol) &&
        return _close_moments(identity, zs[1], zs[2], coeffs_u, M, pv_tol)
    W1 = moment_int_plane(zs[1], M; pv_tol=pv_tol)
    W2 = moment_int_plane(zs[2], M; pv_tol=pv_tol)
    return sum(coeffs_u[m + 1] * (W1[m + 1] - W2[m + 1]) / dz for m in 0:M)
end

# A regular amplitude is finite at the pole. A closure that forms 0*Inf
# must supply its analytic removable value explicitly; a symmetric sample
# cannot distinguish a removable zero from a genuine additional pole.
function _pole_limit_value(a_fn,zj::Number)
    value=a_fn(zj)
    isfinite(real(value)) && isfinite(imag(value)) || throw(DomainError(zj,
        "amplitude is non-finite at the pole; provide analytic pole_values"))
    return value
end

"""
    canonical_pole_extraction(zs, a_fn; pole_values=nothing,
                              coeffs=nothing, pv_tol=nothing)

Classical pole extraction plus the first regular saddle term applied to
each factor of the pole-pair canonical integral: for each z_j,

    L_j = ã(z_j) C_0(z_j) - i [ã(z_j) - ã(0)] / (√π z_j),

combined by the same partial fraction.  This uses the full regular
amplitude ã (more information than the two Taylor coefficients c_0,
c_1).  `pole_values[j]` may supply the analytic removable-singularity
value of ã at z_j (e.g. `wedge_canonical_model(...).pole_limits`) in
place of direct evaluation (required if that evaluation is non-finite);
`coeffs` may supply the Taylor coefficients
of ã for the ã(0) and ã'(0) values in the divided difference.  `pv_tol`
selects the symmetric principal-value boundary convention of
[`moment_int_plane`](@ref).
"""
function canonical_pole_extraction(zs::AbstractVector, a_fn;
                                   pole_values=nothing,
                                   coeffs=nothing,
                                   pv_tol::Union{Nothing,Real}=nothing)
    _validate_canonical_poles(zs)
    coeffs===nothing || length(coeffs)>=2 || throw(ArgumentError("pole extraction needs at least two amplitude coefficients"))
    if pole_values !== nothing && length(pole_values) != length(zs)
        throw(ArgumentError("pole_values must match the mapped poles"))
    end
    pole_value_at(j, zz) = pole_values === nothing ?
        _pole_limit_value(a_fn, zz) : _as_complex(pole_values[j])
    a_at_zero() = coeffs === nothing ?
        _pole_limit_value(a_fn, zero(complex(first(zs)))) : _as_complex(coeffs[1])
    slope_at_zero() = coeffs === nothing ?
        (a_fn(im * 1e-8) - a_fn(-im * 1e-8)) / (2im * 1e-8) :
        _as_complex(coeffs[2])
    single(j) = begin
        zz = _as_complex(zs[j])
        az = pole_value_at(j, zz)
        a0 = a_at_zero()
        B = abs(zz) < 1e-10 ? slope_at_zero() : (az - a0) / zz
        return az * moment_int_plane(zz, 0; pv_tol=pv_tol)[1] -
               im * B / sqrt(UTDKernels._typed_pi(real(zz)))
    end
    if length(zs) == 1
        return single(1)
    end
    length(zs) == 2 || throw(ArgumentError("only one or two poles supported"))
    return (single(1) - single(2)) / (zs[2] - zs[1])
end

"""
    canonical_slope_separated(zs, coeffs_u)

Separated-pole slope baseline for the pole-pair integral: the frozen
term c_0 W_0(z_j) plus the nonuniform slope form
c_1 i / (2√π z_j²) on each pole, combined by partial fractions.
Singular as either z_j -> 0.
"""
function canonical_slope_separated(zs::AbstractVector,
                                   coeffs_u::AbstractVector)
    _validate_canonical_poles(zs)
    all(v -> v isa Number && UTDKernels._number_isfinite(v), coeffs_u) || throw(ArgumentError("amplitude coefficients must be finite numbers"))
    length(coeffs_u) >= 2 ||
        throw(ArgumentError("need at least two amplitude coefficients"))
    single(zj) = begin
        iszero(zj) &&
            throw(ArgumentError("separated slope is singular at z=0"))
        return coeffs_u[1] * moment_int_plane(zj, 0)[1] +
               coeffs_u[2] * im / (2 * sqrt(UTDKernels._typed_pi(float(real(zj)))) * zj^2)
    end
    if length(zs) == 1
        return single(zs[1])
    end
    length(zs) == 2 || throw(ArgumentError("only one or two poles supported"))
    return (single(zs[1]) - single(zs[2])) / (zs[2] - zs[1])
end

"""
    canonical_pair_quadrature(zs, atilde; T=8.0, rtol=1e-12)

Independent adaptive quadrature of the pole-pair canonical integral on
the real axis.  The mapped poles z_j are complex, so the integrand is
regular on ℝ except in the degenerate limits z_j -> ℝ (pole on the
saddle), which this function rejects.  Requires |u| < |c| on the
integration window because `atilde` is evaluated through `σ(u)`.
"""
function canonical_pair_quadrature(zs::AbstractVector, atilde;
                                   T::Real=8.0, rtol::Real=1e-12)
    # A repeated off-axis pole leaves the real integral regular.
    _validate_canonical_poles(zs; distinct=false)
    _quadrature_tolerances(rtol, 0.0)
    for zj in zs
        abs(imag(zj)) > 1e-10 || throw(DomainError(zj,
            "mapped pole lies on the real axis (saddle--pole coincidence); " *
            "use the canonical moment evaluation instead"))
    end
    isfinite(T) && T > 0 || throw(ArgumentError("T must be positive and finite"))
    # e^{-u^2} makes the tails negligible well before T = 8.
    breaks = sort!(unique(clamp.(UTDKernels._primal_value.(real.(zs)), -T, T)))
    val, err = quadgk(u -> _as_complex(atilde(u), "amplitude value") * exp(-u * u) /
                          prod(zj - u for zj in zs),
                      -T, breaks..., T; rtol=rtol, maxevals=10^7)
    err > 1e-9 * max(1.0, abs(val)) &&
        @warn "canonical_pair_quadrature loose tolerance" err val
    return im / pi * val
end

# Differentiating a direct quotient can lose two powers of the node
# separation. Use the moment kernel's guarded precision for nearby poles
# on the same sheet, rounding only the complete weighted sum.
function _close_poles(z, w, tol)
    _check_pv(tol)
    a, b = UTDKernels._primal_value.((imag(z), imag(w)))
    radius = max(one(a), abs(a), abs(b))/32
    return !iszero(a) && !iszero(b) && abs(a-b) <= radius &&
           abs(UTDKernels._primal_value(real(z-w))) <= radius &&
           _halfplane_sheet(z,tol) == _halfplane_sheet(w,tol)
end

function _close_moments(transform, z, w, c, order, tol)
    M = min(order, length(c)-1)
    0 <= M <= UTDKernels._NULL_MOMENT_MAX_ORDER ||
        throw(ArgumentError("unsupported moment order"))
    sheet = _halfplane_sheet(z, tol)
    function contour(x, n)
        upper = UTDKernels._null_wide_moments(sheet < 0 ? -x : x, n)
        if sheet < 0
            return [iseven(m) ? -upper[m+1] : upper[m+1] for m in 0:n]
        elseif sheet == 0
            e = UTDKernels._transition_exp(-x*x)
            return [upper[m+1] - e*x^m for m in 0:n]
        end
        return upper
    end
    function evaluate()
        wide = UTDKernels._faddeeva_widen_bigfloat
        x, y = wide(z), wide(w)
        if UTDKernels._primal_iszero(real(x-y)) && UTDKernels._primal_iszero(imag(x-y))
            # Integration by parts gives −Cₘ′ = 2Cₘ₊₁ − m Cₘ₋₁.
            # At coincidence both nodes enter through the midpoint.
            W = contour((x+y)/2, M+1)
            value = transform(2wide(c[1])*W[2])
            for m in 1:M
                value += transform(wide(c[m+1])*(2W[m+2]-m*W[m]))
            end
            return value
        end
        A, B = contour(x,M), contour(y,M)
        return sum(transform(wide(c[j])*(A[j]-B[j])/(y-x)) for j in 1:M+1)
    end
    C = typeof(transform(zero(z+w+c[1])))
    return UTDKernels._null_stable_wide_result(C, evaluate, "close saddle moments")
end

function _close_saddle(model, order, kind, tol)
    z, w = model.poles
    c = model.coefficients
    if kind === :moment
        return _close_moments(identity, z, w, c, order, tol)
    end
    sqrtπ = sqrt(UTDKernels._typed_pi(real(z)))
    frozen = _close_moments(identity, z, w, c, 0, tol)
    a, b = inv(z), inv(w)
    return frozen + c[2]*im/(2sqrtπ) * (((z+w)*a)*b)*a*b
end

"""
    wedge_saddle_field(model, order; kind=:moment, pv_tol=nothing)

Local saddle field `s(σ0) = prefactor · I_c` from a
[`wedge_canonical_model`](@ref).  `kind` selects the approximation:
`:moment` truncates the canonical moment hierarchy at `order`;
`:pole_extraction` is the classical full-amplitude comparator, evaluated
with the model's analytic `pole_limits`; `:slope_separated` is the
nonuniform separated-slope comparator; `:quadrature` is an independent
real-axis reference (order ignored).  `pv_tol` selects the symmetric
principal-value boundary convention of [`moment_int_plane`](@ref) for
moment-based kinds.
"""
function wedge_saddle_field(model, order::Integer=1;
                            kind::Symbol=:moment,
                            pv_tol::Union{Nothing,Real}=nothing)
    if kind === :pole_extraction && hasproperty(model, :regular)
        # At each pole ã(z) = Rz (z−w). Cancel z−w analytically.
        z, w = model.poles
        a, b = model.residues
        return model.prefactor * (im*model.regular/sqrt(UTDKernels._typed_pi(real(z))) -
            a*first(moment_int_plane(z, 0; pv_tol)) - b*first(moment_int_plane(w, 0; pv_tol)))
    end
    if hasproperty(model, :residues) && kind in (:moment, :slope_separated)
        z, w = model.poles
        tol = kind === :slope_separated ? nothing : pv_tol
        if _close_poles(z, w, tol)
            return model.prefactor * _close_saddle(model, order, kind, tol)
        end
    end
    if kind === :moment
        return model.prefactor *
               canonical_pole_pair_value(model.poles, model.coefficients,
                                         order; pv_tol=pv_tol)
    elseif kind === :pole_extraction
        return model.prefactor *
               canonical_pole_extraction(model.poles, model.amplitude_u;
                                         pole_values=model.pole_limits,
                                         coeffs=model.coefficients,
                                         pv_tol=pv_tol)
    elseif kind === :slope_separated
        return model.prefactor *
               canonical_slope_separated(model.poles, model.coefficients)
    elseif kind === :quadrature
        return model.prefactor *
               canonical_pair_quadrature(model.poles, model.amplitude_u)
    end
    throw(ArgumentError("kind must be :moment, :pole_extraction, " *
                        ":slope_separated, or :quadrature"))
end

# C₀(z) is W(z) above the contour and −W(−z) below it. Strict GO
# excludes a ray at contact, while half-weight GO takes the mean.
@inline function _halfplane_sheet(z, tol)
    y = UTDKernels._primal_value(imag(z))
    return tol !== nothing && abs(y) <= UTDKernels._primal_value(tol) ? 0 : y > 0 ? 1 : -1
end

@inline function _halfplane_C0(z, side)
    side == 0 && return first(moment_int_plane(z, 0; pv_tol=abs(UTDKernels._primal_value(imag(z)))))
    return side * first(faddeeva_moments(side*z, 0))
end

# On one sheet a difference of two C₀ values factors into an angular
# separation and a Faddeeva divided difference. Retain the exact angular
# factor even when both mapped nodes round to the same float. For a hard
# sum, reflect the second node and sheet before testing for cancellation.
function _halfplane_pair(z, w, gap, total, tol; add=false, divided=false)
    s, t = _halfplane_sheet(z, tol), _halfplane_sheet(w, tol)
    v = add ? -w : w
    y1, y2 = UTDKernels._primal_value.((imag(z), imag(v)))
    if s == (add ? -t : t) && (divided || abs(y1-y2) <= max(one(y1), abs(y1), abs(y2))/32)
        weight = divided ? total : add ? -total : gap
        # For large upper-sheet nodes the next term of −W[z,v] is
        # O(1/min(|z|,|v|)^2) relative to i/(√π z v).
        if s != 0 && min(abs(y1), abs(y2)) > 4/sqrt(eps(typeof(y1)))
            return ((weight * inv(z)) * inv(v)) * (im/sqrt(UTDKernels._typed_pi(y1)))
        end
        # Compute the divided difference in at least double precision.
        a, b = (z, v) .+ 0.0
        dd(sign) = UTDKernels.multipole_transition([sign*a, sign*b];
                                                   cluster_radius_threshold=0.01)
        derivative = s == 0 ? (dd(1) + dd(-1))/2 : dd(s)
        return oftype(z+w, -weight * derivative)
    end
    a, b = _halfplane_C0(z, s), _halfplane_C0(w, t)
    return divided ? total * ((a-b)/(w-z)) : add ? a+b : a-b
end

@inline function _halfplane_factors(c, p, i)
    t = UTDKernels._typed_pi(p)
    halfsin(x) = UTDKernels._primal_value(x) == 2t ? sin((2t-x)/2) : sin(x/2)
    halfcos(x) = UTDKernels._primal_value(x) == t ? sin((t-x)/2) : cos(x/2)
    gap = 2c * halfsin(p) * halfsin(i)
    total = -2c * halfcos(p) * halfcos(i)
    return gap, total
end

# Keep the low part of the angle sum: a tiny incidence angle can
# determine the field even when φ+φᵢ rounds back to φ.
@inline function _cos_half_sum(x, y)
    s = x+y
    u = s-x
    e = (x-(s-u))+(y-u)
    a, b = sincos(s/2)
    return b-(e/2)*a
end

# Only exact contact uses the represented GO transition. Preserve its
# nonzero tangent by evaluating the local sine, even at zero offset.
@inline function _halfplane_cosines(p, i)
    t = UTDKernels._typed_pi(p)
    x, a = UTDKernels._primal_value.((p, i))
    direct = x >= a ? (i+t)-p : p-(i-t)
    reflected = x+a <= 2t ? (t-i)-p : p-(3t-i)
    d = UTDKernels._primal_iszero(direct) ? sin(direct/2) : _cos_half_sum(p,-i)
    r = UTDKernels._primal_iszero(reflected) ? sin(reflected/2) : _cos_half_sum(p,i)
    return d, r
end

"""
    wedge_diffracted_model(Kρ, φ, φ_i, N, polarization; order=1, kind,
                           pv_tol)

Diffracted field `s(-2π) - s(0)` assembled from the two canonical saddle
models under one approximation `kind` (see [`wedge_saddle_field`](@ref)).
`pv_tol` selects the symmetric principal-value boundary convention for
moment-based kinds at a mapped pole on the real axis.
"""
function wedge_diffracted_model(Krho::Real, phi::Real, phi_i::Real,
                                N::Real, polarization::Symbol;
                                order::Integer=1, kind::Symbol=:moment,
                                ncoef::Integer=14,
                                pv_tol::Union{Nothing,Real}=nothing)
    k = _positive_real(Krho, "Krho")
    p, i = promote(float(phi), float(phi_i))
    if kind === :quadrature
        period = 2UTDKernels._typed_pi(p)
        saddle(s) = wedge_canonical_model(k, p, i, N, polarization; saddle=s, ncoef)
        return wedge_saddle_field(saddle(-period), order; kind) -
               wedge_saddle_field(saddle(zero(period)), order; kind)
    end
    N == 2 || throw(ArgumentError("the canonical model requires a half-plane (N = 2)"))
    polarization in (:soft, :hard) || throw(ArgumentError("polarization must be :soft or :hard"))
    ncoef >= 1 || throw(ArgumentError("ncoef must be positive"))
    kind in (:moment, :pole_extraction, :slope_separated) || throw(ArgumentError("unknown saddle model"))
    kind === :moment && order < 0 && throw(ArgumentError("order must be nonnegative"))

    # Reflect the second saddle before extracting either pole. The exact
    # difference of the two analytic amplitudes is z₂-z₁ for soft and
    # z₁+z₂-2u for hard. In particular the soft separated slopes cancel
    # identically, even close to a shadow boundary where each diverges.
    root = sqrt(k)
    c = complex(root, -root)
    d, r = _halfplane_cosines(p, i)
    z1, z2 = -c*d, -c*r
    all(UTDKernels._number_isfinite, (z1, z2)) ||
        throw(ArgumentError("mapped poles must be finite numbers"))
    gap, total = _halfplane_factors(c, p, i)
    separated = kind === :slope_separated
    tol = separated ? nothing : pv_tol
    _check_pv(tol)
    pair = if polarization === :soft
        _halfplane_pair(z1, z2, gap, total, tol)
    elseif separated || (kind === :moment && iszero(order))
        frozen = _halfplane_pair(z1, z2, gap, total, tol; divided=true)
        if separated
            (UTDKernels._primal_iszero(imag(z1)) || UTDKernels._primal_iszero(imag(z2))) &&
                throw(ArgumentError("separated slope is singular at z=0"))
            u, v = inv(z1), inv(z2)
            frozen - im * (((total*u)*v)*u)*v / sqrt(UTDKernels._typed_pi(real(z1)))
        else
            frozen
        end
    else
        _halfplane_pair(z1, z2, gap, total, tol; add=true)
    end
    return -cis(-k) * pair / 2
end

"""
    wedge_term_scale(model, order)

Scale normalization of a saddle canonical model: the sum of retained
canonical term magnitudes `Σ_m |c_m (W_m(z_1) - W_m(z_2))/(z_2 - z_1)|
|prefactor|`, consistent with the model's scale-normalized error.
"""
function wedge_term_scale(model, order::Integer;
                          pv_tol::Union{Nothing,Real}=nothing)
    z, w = model.poles
    if hasproperty(model, :residues) && _close_poles(z, w, pv_tol)
        return abs(model.prefactor) * _close_moments(abs, z, w, model.coefficients, order, pv_tol)
    end
    dz = w-z
    M = min(order, length(model.coefficients) - 1)
    W1 = moment_int_plane(model.poles[1], M; pv_tol=pv_tol)
    W2 = moment_int_plane(model.poles[2], M; pv_tol=pv_tol)
    s = sum(abs(model.coefficients[m + 1] * (W1[m + 1] - W2[m + 1]) / dz)
            for m in 0:M)
    return s * abs(model.prefactor)
end
