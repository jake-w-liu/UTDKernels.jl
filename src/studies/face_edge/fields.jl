# General-angle total-field evaluators for the face–edge studies.
#
# Geometry: two-dimensional PEC wedge, faces at local angles 0 and
# alpha = n*pi, exterior region 0 < phi < alpha, normal incidence,
# exp(+i omega t) phasor convention. Plane-wave illumination carries
# incident amplitude exp(i k d_src . x) at position x, where d_src is the
# unit vector pointing from the edge toward the source. The outgoing
# cylindrical factor is exp(-i k r)/sqrt(r), and the distance parameter
# equals the physical observation distance, L = s.

using SpecialFunctions: besselj, bessely, hankelh2, loggamma

"""Unit-vector convenience: direction angle -> (cos, sin)."""
@inline _dir(theta::Real) = (cos(theta), sin(theta))

# In a supplied Cartesian offset, -0 records an underflowed
# negative offset. An exact pole always has the +0 convention.
@inline function _wedge_negative_offset(offset,detunings)
    x=UTDKernels._primal_value(offset)
    return detunings!==nothing ? signbit(x) : x<0
end

# Only these images supply the direct and two single-reflection GO rays.
# A neighboring KP image can enter the same window at a nearly flat wedge.
@inline _primary_image(j,Nj) = Nj[j]==(j==3 ? 1 : 0)
@inline _wedge_image_transition(terms,j,threshold,n=nothing) =
    _primary_image(j,terms.Nj) &&
    UTDKernels._kp_near_transition(terms.psi[j],UTDKernels._kp_term_distance(terms,j,n),threshold)

# GO visibility, propagation and diffraction must see the same angle.
# Form sums and differences only after widening the angular inputs.
# Explicit Cartesian offsets already encode the caller's crossing side.
@inline function _field_angles(phi, phip, n, offsets)
    phi, phip = UTDKernels._signed_integer(phi), UTDKernels._signed_integer(phip)
    offsets === nothing || return phi, phip, n
    p, q, h = UTDKernels._primal_value.((phi, phip, n))
    T = promote_type(typeof(p), typeof(q), typeof(h))
    T <: Union{Float32,Float64} || return phi, phip, n
    return UTDKernels._kp_angular_operand(phi, zero(T)),
           UTDKernels._kp_angular_operand(phip, zero(T)),
           UTDKernels._kp_angular_operand(n, zero(T))
end

"""
    wedge_go_visibility(phi,phip,n;detunings=nothing)

GO visibility consistent with the parent's positive local-pole convention.
Optional Cartesian `detunings` must be the tuple used for coefficient evaluation.
Only near a pole do their signs replace rounded-azimuth comparisons.
"""
function wedge_go_visibility(phi::Real,phip::Real,n::Real;detunings=nothing)
    all(UTDKernels._number_isfinite,(phi,phip,n)) && 0<UTDKernels._primal_value(n)<=2 || throw(ArgumentError("wedge angles and index must be finite with 0<n<=2"))
    phi, phip, n = _field_angles(phi, phip, n, detunings)
    terms=UTDKernels._pec_four_terms(phi,phip,n)
    detunings===nothing || (length(detunings)==4 && all(UTDKernels._number_isfinite,detunings)) || throw(ArgumentError("detunings must contain four finite offsets"))
    incident=abs(UTDKernels._primal_value(phi-phip))<=pi
    reflection0=UTDKernels._primal_value(phi+phip)<=pi
    reflectionn=UTDKernels._primal_value(phi+phip-(2n-1)*pi)>=0
    threshold=UTDKernels._kp_transition_threshold(phi,phip,n)
    for j in 1:4
        if _wedge_image_transition(terms,j,threshold,n)
            offset = detunings === nothing ?
                UTDKernels._kp_ray_detuning(j,terms,n,phi,phip) : detunings[j]
            if j<=2
                incident=!_wedge_negative_offset(offset,detunings)
            elseif j==3
                reflectionn=!_wedge_negative_offset(offset,detunings)
            else
                reflection0=!_wedge_negative_offset(offset,detunings)
            end
        end
    end
    return (;incident,reflection0,reflectionn)
end

"""
    wedge_go_terms(phi, phip, n, k, s, pol)

Geometrical-optics terms of the canonical wedge at normal incidence with
unit incident amplitude at the edge. `pol` is `:soft` (R=-1) or `:hard`
(R=+1). Returns `(u_incident, u_reflected_0face, u_reflected_nface)`.

Visibility follows the standard two-face sectors. At an exact transition the
shared positive local-pole convention assigns the lit GO constituent, so its
jump cancels the corresponding regularized diffraction term. Supply the same
Cartesian `detunings` to this function and coefficient evaluation.
For `n < 1` other KP images may cross the interior. This three-ray
tuple contains only the direct ray and the two single reflections.
"""
function wedge_go_terms(phi::Real, phip::Real, n::Real, k::Real, s::Real,
                        pol::Symbol;detunings=nothing)
    all(isfinite,(k,s)) && min(UTDKernels._primal_value(k),UTDKernels._primal_value(s))>0 || throw(ArgumentError("k and observation distance must be positive and finite"))
    R = pol === :soft ? -1 : pol === :hard ? 1 : throw(ArgumentError("pol must be :soft or :hard"))
    phi, phip, n = _field_angles(phi, phip, n, detunings)
    visible=wedge_go_visibility(phi,phip,n;detunings=detunings)
    S=phi+phip;d=phi-phip
    absent=zero(complex(phi+phip+n+k+s))
    ui=visible.incident ? UTDKernels._cis_product(k,s,cos(d)) : absent
    ur0=visible.reflection0 ? R*UTDKernels._cis_product(k,s,cos(S)) : absent
    urn=visible.reflectionn ? R*UTDKernels._cis_product(k,s,cos(S-2n*pi)) : absent
    return ui,ur0,urn
end

"""
    wedge_pair_terms(phi, phip, n, k, L)

Evaluate the canonical coefficient's incident pair and reflection pair at
arbitrary interior angles. Returns `(incident_sum, reflection_sum)`, the
cotangent-transition products including `1/sqrt(k)`, before the remaining
common factor `-exp(-i pi/4)/(2n sqrt(2 pi))`. Nearest-pole branches and finite
transition limits share the parent kernel. Optional Cartesian `detunings`
supply stable local cotangent offsets from the actual edge geometry.
"""
function wedge_pair_terms(phi::Real, phip::Real, n::Real, k::Real, L::Real; detunings=nothing)
    all(isfinite,(phi,phip,n,k)) && 0 < UTDKernels._primal_value(n) <= 2 && UTDKernels._primal_value(k) > 0 || throw(ArgumentError("angles and n must be finite, 0 < n <= 2, and k positive and finite"))
    UTDKernels._primal_value(L) > 0 && (isfinite(L) || isinf(L)) || throw(ArgumentError("L must be positive and finite or +Inf"))
    phi, phip, n = _field_angles(phi, phip, n, detunings)
    terms = UTDKernels._pec_four_terms(phi, phip, n)
    detunings === nothing || (length(detunings)==4 && all(isfinite,detunings)) || throw(ArgumentError("detunings must contain four finite local offsets"))
    threshold=UTDKernels._kp_transition_threshold(phi,phip,n)
    screen = UTDKernels._primal_value(n)==2 && UTDKernels._scalar_exact_zero(n-2) && isfinite(L)
    values = ntuple(4) do j
        # Angular calls share both factors and the one-sided curvature
        # of the PEC kernel. Cartesian offsets carry their own signed
        # crossing data and must survive angular rounding.
        detunings === nothing && return UTDKernels._pec_kp_term(
            j, terms, n, k, L, inv(sqrt(k)), phi, phip)
        a = UTDKernels._kp_term_distance(terms,j,n)
        # On a fixed half-plane the partner of a pole is tan(d)F. Form it
        # from the signed offset d of the pole, as `_pec_kp_term` does.
        # The side of the rounded azimuths can reverse its curvature.
        if screen && abs(UTDKernels._primal_value(a))<=threshold &&
           abs(sin(UTDKernels._primal_value(terms.psi[j])))>0.5
            d = detunings[isodd(j) ? j+1 : j-1]
            if abs(UTDKernels._primal_value(d))<=0.25
                return UTDKernels._cot_F_regularized(d,2sin(2d)^2,k,L;
                    n=n, detuning=d, negative_side=_wedge_negative_offset(d,detunings),
                    transition_threshold=threshold, scale=inv(sqrt(k))*tan(d)^2)
            end
        end
        offset = detunings[j]
        UTDKernels._cot_F_regularized(terms.psi[j],a,k,L;
            n=n, detuning=offset, negative_side=_wedge_negative_offset(offset,detunings),
            transition_threshold=threshold, scale=inv(sqrt(k)))
    end
    prototype = complex(zero(float(phi)) + zero(float(phip)) + zero(float(n)) +
                        zero(float(k)) + zero(float(L)))
    if detunings !== nothing
        for offset in detunings
            prototype += zero(complex(float(offset)))
        end
    end
    C = typeof(prototype)
    incident, reflection = convert(C, values[1]+values[2]), convert(C, values[3]+values[4])
    all(UTDKernels._number_isfinite, (incident, reflection)) || throw(DomainError(
        (incident, reflection), "wedge pair exceeds the promoted numeric range"))
    return incident, reflection
end

"""
    wedge_coefficients(phi, phip, n, k, L)

Soft and hard Kouyoumjian--Pathak coefficients at arbitrary interior
angles, assembled as `(Ds, Dh, De, Df)` with `Dh = De + Df` and
`Ds = De - Df`. The half-difference `Df` is the reflection pair at every
geometry; on the midpoint slice phi+phip = n*pi it coincides with the
single collapsed face term.
"""
function wedge_coefficients(phi::Real, phip::Real, n::Real, k::Real, L::Real; detunings=nothing)
    inc, ref = wedge_pair_terms(phi, phip, n, k, L; detunings=detunings)
    # wedge_pair_terms already includes 1/sqrt(k).
    work = real(zero(inc) + zero(ref))
    scale = -conj(UTDKernels._shadow_quarter_phase(work)) /
            (2n * sqrt(2UTDKernels._typed_pi(work)))
    De = scale * inc
    Df = scale * ref
    return (; Ds=De - Df, Dh=De + Df, De=De, Df=Df)
end

# ------------------------------------------------------------ incident-shadow
# safeguard (rejected-edge preservation contract)
#
# Retaining only the reflection pair protects the GO reflection switches at
# S = pi and S = (2n-1)*pi, but it drops the incident pair, which carries the
# cancellation of the incident GO discontinuity at |phi - phip| = pi. The
# symmetric midpoint score cannot detect that loss: it probes the slice
# phi + phip = n*pi, while the incident switch lives off-slice.
#
# The safeguard therefore retains the complete incident pair (the full
# coefficient) at an actual (phi, phip) geometry whenever
#
#   * the incident transition region is active,
#     min(k*s*a_{1,2}) <= INCIDENT_KLA_GUARD, where a_{1,2} are the
#     nearest-pole distance parameters of the two delta terms and s is the
#     observation distance (L = s under plane-wave illumination); this bound
#     is geometric and does not depend on magnitude cancellation between the
#     two terms, or
#   * the actual omitted incident-pair field abs(Di)/sqrt(s) exceeds
#     INCIDENT_FIELD_TOL (unit-incident normalization). This is the declared
#     per-edge field tolerance: wherever both tests fail, the omitted
#     incident contribution is below field_tol at that observation point.
#
# A symmetric-midpoint score alone never authorizes removal.

"""Geometric incident-transition guard band in `kL*a` units (declared)."""
const INCIDENT_KLA_GUARD = 8.0

"""Absolute per-edge field tolerance for an omitted incident pair (declared)."""
const INCIDENT_FIELD_TOL = 0.05

function _incident_omission_exceeds(De,s,amplitude,tolerance)
    re,impart=UTDKernels._primal_value(real(De)),UTDKernels._primal_value(imag(De))
    amp=UTDKernels._primal_value(float(amplitude))
    tol=UTDKernels._primal_value(float(tolerance))
    distance=UTDKernels._primal_value(float(s))
    (iszero(amp) || (iszero(re) && iszero(impart))) && return false
    iszero(tol) && return true
    magnitude=hypot(re,impart)
    ratio=magnitude/sqrt(distance)
    omitted=amp*ratio
    R=promote_type(typeof(float(re)),typeof(float(impart)),typeof(amp),typeof(tol),typeof(distance))
    if isfinite(ratio) && ratio>0 && isfinite(omitted) && omitted>=floatmin(R) &&
       abs(omitted-tol)>16eps(R)*max(omitted,tol)
        return omitted>tol
    end
    # Squaring this positive inequality avoids both square-root rounding at
    # the budget boundary and unrepresentable intermediate amplitudes.
    bits=max(256,4maximum(x->precision(float(x)),(re,impart,amp,tol,distance))+64)
    bits<=UTDKernels._SHADOW_MAX_PHASE_WORK_BITS || throw(ArgumentError("incident amplitude comparison exceeds the bounded workspace"))
    return setprecision(BigFloat,bits) do
        rb,ib,ab,tb,sb=BigFloat.((re,impart,amp,tol,distance))
        ab^2*(rb^2+ib^2)>tb^2*sb
    end
end

"""
    incident_shadow_active(delta, n, k, s, De; kla_guard, field_tol, incident_amplitude=1)

Decide whether the incident pair must be retained at an actual geometry.
`delta = phi - phip`, `n` the wedge index, `s` the observation distance
(L = s for plane-wave illumination), and `De` the already evaluated
incident pair `Di(phi, phip)` at the same geometry. `incident_amplitude`
scales the physical omission without rescaling the declared field tolerance.
Returns true when the
incident-shadow transition is active or when omitting the pair would cost
more than `field_tol` of unit-incident field.
"""
function incident_shadow_active(delta::Real, n::Real, k::Real, s::Real,
                                De::Number;
                                kla_guard::Real=INCIDENT_KLA_GUARD,
                                field_tol::Real=INCIDENT_FIELD_TOL,
                                incident_amplitude::Real=1)
    all(UTDKernels._number_isfinite, (delta,n,k,s)) && 0<UTDKernels._primal_value(n)<=2 &&
        min(UTDKernels._primal_value(k),UTDKernels._primal_value(s))>0 ||
        throw(ArgumentError("finite delta, 0 < n <= 2, and positive finite k,s are required"))
    UTDKernels._number_isfinite(De) || throw(ArgumentError("incident coefficient must be finite"))
    all(UTDKernels._number_isfinite,(kla_guard,field_tol,incident_amplitude)) &&
        all(x->UTDKernels._primal_value(x)>=0,(kla_guard,field_tol,incident_amplitude)) ||
        throw(ArgumentError("incident guard, field tolerance and amplitude must be finite and nonnegative"))
    _incident_omission_exceeds(De,s,incident_amplitude,field_tol) && return true
    d,nv,kv,sv=promote(UTDKernels._primal_value.((float(delta),float(n),float(k),float(s)))...)
    terms=UTDKernels.kp_four_terms(d,zero(d),nv)
    amin=minimum(2sin(nv*UTDKernels._kp_transition_detuning(j,terms,nv))^2 for j in 1:2)
    root=UTDKernels._scaled_sqrt_product(kv,sv,amin)
    return root<=sqrt(UTDKernels._primal_value(float(kla_guard)))
end

"""
    wedge_total_field(phi, phip, n, k, s, pol; mode=:full)

Total geometrical-optics-plus-UTD field at observation point (s, phi) for
plane-wave illumination from bearing phip, unit incident amplitude at the
edge, and physical distance L = s. `mode` selects the edge treatment:

* `:full`     - complete coefficient (accepted edge);
* `:preserve` - reflection pair plus the incident-shadow safeguard: the
  incident pair is retained wherever `incident_shadow_active` fires;
* `:preserve_reflection` - reflection pair only (the unguarded rule; loses
  the incident GO transition where that transition is active);
* `:delete`   - drop the entire diffracted contribution (naive pruning).
"""
function wedge_total_field(phi::Real, phip::Real, n::Real, k::Real,
                           s::Real, pol::Symbol; mode::Symbol=:full)
    phi, phip = UTDKernels._signed_integer(phi), UTDKernels._signed_integer(phip)
    ui, ur0, urn = wedge_go_terms(phi, phip, n, k, s, pol)
    ud = zero(complex(phi + phip + n + k + s))
    if mode !== :delete
        c = wedge_coefficients(phi, phip, n, k, s)
        ud = if mode === :full
            pol === :soft ? c.Ds : c.Dh
        elseif mode === :preserve_reflection
            pol === :soft ? -c.Df : c.Df
        elseif mode === :preserve
            if incident_shadow_active(phi - phip, n, k, s, c.De)
                pol === :soft ? c.Ds : c.Dh
            else
                pol === :soft ? -c.Df : c.Df
            end
        else
            throw(ArgumentError(
                "mode must be :full, :preserve, :preserve_reflection, or :delete"))
        end
    end
    return ui + ur0 + urn + ud * UTDKernels._cis_product(-UTDKernels._signed_integer(k),s) / sqrt(s)
end

function _cylinder_controls(k, a, rho, phi, beta, pol, M)
    all(isfinite, (k, a, rho, phi, beta)) && min(UTDKernels._primal_value(k), UTDKernels._primal_value(a)) > 0 &&
        UTDKernels._primal_value(rho) >= UTDKernels._primal_value(a) ||
        throw(ArgumentError("require finite k>0, a>0, rho>=a, and finite angles"))
    pol in (:soft, :hard) || throw(ArgumentError("pol must be :soft or :hard"))
    # The Hankel backend has no binary16 path. Widen before multiplication
    # to avoid both that recursion and overflow of narrow integer products.
    k = first(promote(float(k), 0.0))
    ka, kr = k * a, k * rho
    isfinite(ka) && isfinite(kr) && min(UTDKernels._primal_value(ka), UTDKernels._primal_value(kr)) > 0 ||
        throw(DomainError((ka, kr), "cylinder electrical distances exceed the active numeric range"))
    if M === nothing
        estimate = ka + 10cbrt(ka) + 20
        isfinite(estimate) && estimate < typemax(Int) ||
            throw(ArgumentError("cylinder series order exceeds the active integer range"))
        M = ceil(Int, estimate)
    end
    0 <= M < typemax(Int) || throw(ArgumentError("M and M+1 must be nonnegative representable Ints"))
    return k, ka, kr, Int(M)
end

# Reduce bearings separately so a large azimuth cannot swallow the smaller
# one. An integer outside the exact binary64 range must be reduced first.
@inline _cylinder_bearing(x::Real) =
    UTDKernels._study_reduced_angle(first(promote(float(x), 0.0)))
function _cylinder_bearing(x::Integer)
    -maxintfloat() <= x <= maxintfloat() && return _cylinder_bearing(Float64(x))
    return setprecision(BigFloat, ndigits(x, base=2) + 128) do
        Float64(rem2pi(BigFloat(x), RoundNearest))
    end
end

@inline function _cylinder_hankel(m, x)
    UTDKernels._primal_value(x) isa BigFloat &&
        return complex(besselj(m, x), -bessely(m, x))
    return hankelh2(m, x)
end

function _cylinder_sum(k, ka, kr, angle, pol, M, radial)
    total = zero(complex(ka + kr + angle))
    for m in 0:M
        cm = if pol === :soft
            besselj(m, ka) / _cylinder_hankel(m, ka)
        else
            (besselj(m - 1, ka) - besselj(m + 1, ka)) /
            (_cylinder_hankel(m - 1, ka) - _cylinder_hankel(m + 1, ka))
        end
        h = radial ? k * (_cylinder_hankel(m - 1, kr) - _cylinder_hankel(m + 1, kr)) / 2 :
                     _cylinder_hankel(m, kr)
        total += (m == 0 ? 1 : 2) * im^m * cm * h * cos(m * angle)
    end
    return -total
end

function _cylinder_wave(k, ka, kr, angle, pol, M, radial)
    x = UTDKernels._primal_value(ka)
    # For large orders and small x, J_m(x) scales as (x/2)^m / m!,
    # while H_m grows inversely. Their ratio can underflow long before
    # multiplying by the outgoing Hankel factor recovers a finite field.
    m = float(M) + 1
    if !(x isa BigFloat) && m > x &&
       loggamma(m + 1) + m * (log(2) - log(x)) > log(floatmax(typeof(x))) / 2
        return setprecision(BigFloat, 256) do
            args = UTDKernels._curvature_widen_bigfloat.((k, ka, kr, angle))
            T = typeof(complex(ka + kr + angle))
            convert(T, _cylinder_sum(args..., pol, M, radial))
        end
    end
    return _cylinder_sum(k, ka, kr, angle, pol, M, radial)
end

"""
    cylinder_scattered(k, a, rho, phi, beta, pol; M)

Exact eigenfunction series for a PEC circular cylinder of radius `a`
under plane-wave illumination arriving from bearing `beta`, evaluated at
(rho, phi), for `pol = :soft` (Dirichlet) or `:hard` (Neumann).
`M` defaults to `ceil(ka + 10 ka^(1/3) + 20)`. The series uses at least
binary64 arithmetic. For small electrical radii, large-order Hankel
factors and their coefficient ratios are formed in a wider exponent range.
"""
function cylinder_scattered(k::Real, a::Real, rho::Real, phi::Real,
                            beta::Real, pol::Symbol;
                            M::Union{Nothing,Integer}=nothing)
    k, ka, kr, M = _cylinder_controls(k, a, rho, phi, beta, pol, M)
    angle = _cylinder_bearing(phi) - _cylinder_bearing(beta)
    total = _cylinder_wave(k, ka, kr, angle, pol, M, false)
    UTDKernels._number_isfinite(total) || throw(DomainError(total,"cylinder field exceeds the active numeric range"))
    return total
end

"""Incident plane wave exp(i k d_src . x) plus the cylinder series."""
function cylinder_total(k::Real, a::Real, rho::Real, phi::Real,
                        beta::Real, pol::Symbol; kwargs...)
    scattered = cylinder_scattered(k, a, rho, phi, beta, pol; kwargs...)
    angle = _cylinder_bearing(phi) - _cylinder_bearing(beta)
    ui = UTDKernels._cis_product(first(promote(float(k), 0.0)), rho, cos(angle))
    return ui + scattered
end

"""
    cylinder_radial_derivative(k, a, rho, phi, beta, pol; M)

Radial derivative of the total cylinder field, used to verify the
Neumann boundary condition d(u_i + u_s)/d rho = 0 at rho = a analytically.
"""
function cylinder_radial_derivative(k::Real, a::Real, rho::Real,
                                    phi::Real, beta::Real, pol::Symbol;
                                    M::Union{Nothing,Integer}=nothing)
    k, ka, kr, M = _cylinder_controls(k, a, rho, phi, beta, pol, M)
    angle = _cylinder_bearing(phi) - _cylinder_bearing(beta)
    dui = im * k * cos(angle) * UTDKernels._cis_product(k, rho, cos(angle))
    result = dui + _cylinder_wave(k, ka, kr, angle, pol, M, true)
    UTDKernels._number_isfinite(result) || throw(DomainError(result,"cylinder derivative exceeds the active numeric range"))
    return result
end

# ------------------------------------------------------------ polygon object

"""
    PolygonScatterer(verts)

Convex polygonal PEC scatterer for the multi-edge study. `verts` is a
vector of `(x, y)` vertices ordered counterclockwise. Each vertex is a
PEC wedge whose faces are the rays toward its two neighbors.
"""
struct PolygonScatterer{T<:Real}
    verts::Vector{Tuple{T,T}}
    function PolygonScatterer(verts)
        length(verts) >= 3 || throw(ArgumentError("polygon needs at least three vertices"))
        all(point -> length(point)==2,verts) || throw(ArgumentError("polygon vertices must have two components"))
        values = promote((float(v) for point in verts for v in point)...)
        all(isfinite, values) || throw(ArgumentError("polygon vertices must be finite"))
        points = [(values[2j-1], values[2j]) for j in 1:length(verts)]
        turns = typeof(first(values))[]
        for j in eachindex(points)
            a, b, c = points[j], points[mod1(j+1,length(points))], points[mod1(j+2,length(points))]
            incoming = UTDKernels._study_unit_direction2(a, b)
            outgoing = UTDKernels._study_unit_direction2(b, c)
            cross = _cross2(incoming, outgoing)
            cross > 0 || throw(ArgumentError("polygon must be strictly convex and counterclockwise"))
            push!(turns, atan(cross, incoming[1]*outgoing[1]+incoming[2]*outgoing[2]))
        end
        UTDKernels._study_validate_ccw_turns(turns)
        new{typeof(first(values))}(points)
    end
end

"""Regular N-gon inscribed in a circle of radius R (vertices on the circle)."""
function regular_polygon(N::Int, R::Real)
    N >= 3 && isfinite(R) && UTDKernels._primal_value(R) > 0 || throw(ArgumentError("require N >= 3 and positive finite R"))
    return PolygonScatterer([(R * cos(2pi * j / N), R * sin(2pi * j / N))
                             for j in 0:N-1])
end

"""
Warped N-gon: vertices on the circle of radius R with graded angular
density, `theta_j = pi + pi*(1 - cos(pi*j/N))`. The cluster sits at
theta = pi (toward a left-side source), so the flattest seams are
illuminated. Vertex j (1-based, theta-index m = j-1) has coplanar defect
`eps_j = sin(pi*m/N)*sin(pi/N)` for `1 <= m <= N-1`; the wrap vertex
m = 0 has `eps = 2*sin^2(pi/(2N))`.
"""
function warped_polygon(N::Int, R::Real)
    N >= 3 && isfinite(R) && UTDKernels._primal_value(R) > 0 || throw(ArgumentError("require N >= 3 and positive finite R"))
    return PolygonScatterer([begin
        t = pi + pi * (1 - cos(pi * j / N))
        (R * cos(t), R * sin(t))
    end for j in 0:N-1])
end

"""Per-vertex wedge data: 0-face bearing, n-face bearing, wedge index n."""
function vertex_wedge(p::PolygonScatterer, j::Int)
    nv = length(p.verts)
    jp = mod1(j - 1, nv)
    jn = mod1(j + 1, nv)
    x, y = p.verts[j]
    xp, yp = p.verts[jp]
    xn, yn = p.verts[jn]
    a0 = UTDKernels._study_angle2((x,y), (xp,yp))
    an = UTDKernels._study_angle2((x,y), (xn,yn))
    n = _wrap2pi(an - a0) / pi
    return (; a0=a0, an=an, n=n, r=(x, y), rp=(xp, yp), rn=(xn, yn))
end

# Preserve the precision of the measured bearings through the pole decision.
_wrap2pi(t) = mod(t, UTDKernels._typed_two_pi(t))

"""Local angle of a global bearing `b` measured from the 0-face."""
@inline _local_angle(b, a0) = _wrap2pi(b - a0)

"""
Vertex j is illuminated when the bearing to the source lies inside its
exterior wedge or along one of its facets (convex polygon). Observation is
symmetric.
"""
function vertex_lit(p::PolygonScatterer, j::Int, beta_src::Real)
    UTDKernels._number_isfinite(beta_src) || throw(ArgumentError("source bearing must be finite"))
    return _polygon_vertex_faces(p,j,p.verts[j],_dir(beta_src),:lit)
end

function vertex_visible(p::PolygonScatterer, j::Int, point)
    w = vertex_wedge(p, j)
    bearing = UTDKernels._study_angle2(_polygon_receiver(w.r,point)...)
    return _polygon_vertex_faces(p,j,point,_dir(bearing),:front)
end

"""Facet between vertices f and f+1: midpoint, unit outward normal."""
function facet_data(p::PolygonScatterer, f::Int)
    nv = length(p.verts)
    a = p.verts[f]
    b = p.verts[mod1(f + 1, nv)]
    direction = UTDKernels._study_unit_direction2(a, b)
    # CCW polygon: the outward normal is the right-hand normal of a -> b.
    return (; a=a, b=b, n=(direction[2], -direction[1]))
end

function _ray_segment_wide(point,dirv,a,b)
    values=promote(point...,dirv...,a...,b...)
    _,bits=_cartesian_controls(values)
    flags=setprecision(BigFloat,bits) do
        p1,p2,d1,d2,a1,a2,b1,b2=BigFloat.(UTDKernels._primal_value.(values))
        e1,e2=b1-a1,b2-a2;r1,r2=a1-p1,a2-p2
        determinant=d1*e2-d2*e1
        iszero(determinant) && return nothing
        t=(r1*e2-r2*e1)/determinant
        tau=(r1*d2-r2*d1)/determinant
        (;inside=0<=tau<=1,forward=t>0)
    end
    flags===nothing && return nothing
    C=typeof(complex(sum(zero(value) for value in values)))
    result=_cartesian_wide(values,C) do x
        p1,p2,d1,d2,a1,a2,b1,b2=x
        e1,e2=b1-a1,b2-a2;r1,r2=a1-p1,a2-p2
        determinant=d1*e2-d2*e1
        complex((r1*e2-r2*e1)/determinant,(r1*d2-r2*d1)/determinant)
    end
    return (;t=real(result),tau=imag(result),flags...)
end

@inline function _nearer_vector(a,b)
    largest(v)=max(abs(UTDKernels._primal_value(v[1])),abs(UTDKernels._primal_value(v[2])))
    return largest(b)<largest(a) ? b : a
end

"""
    ray_segment_intersection(point,direction,a,b)

Adaptive Cartesian line/segment arithmetic. Parallel lines return `nothing`;
otherwise returns `(t,tau,inside,forward)`, with true ray parameter `t`, segment
fraction `tau`, closed segment sidedness, and strict forward-ray sidedness.
"""
function ray_segment_intersection(point, dirv, a, b)
    point,dirv=_cartesian_vectors2(point,dirv)
    a,b=_cartesian_vectors2(a,b)
    values=promote(point...,dirv...,a...,b...)
    point,dirv,a,b=(values[1],values[2]),(values[3],values[4]),(values[5],values[6]),(values[7],values[8])
    # Normalize lengths before determinants: t scales with the geometry,
    # while tau and all sidedness decisions are dimensionless.
    eraw=(b[1]-a[1],b[2]-a[2])
    rraw=(a[1]-point[1],a[2]-point[2])
    braw=(b[1]-point[1],b[2]-point[2])
    risk,_=_cartesian_controls(values)
    if !all(UTDKernels._number_isfinite,(eraw...,rraw...,braw...)) || risk
        return _ray_segment_wide(point,dirv,a,b)
    end
    scale=max(abs(eraw[1]),abs(eraw[2]),abs(rraw[1]),abs(rraw[2]))
    iszero(scale) && throw(ArgumentError("ray segment has zero geometric scale"))
    e=eraw./scale;r=rraw./scale
    rb=braw./scale
    if any(pair->!iszero(UTDKernels._primal_value(first(pair))) && iszero(UTDKernels._primal_value(last(pair))),zip((eraw...,rraw...,braw...),(e...,r...,rb...)))
        return _ray_segment_wide(point,dirv,a,b)
    end
    det=_cross2(dirv,e)
    iszero(UTDKernels._primal_value(det)) && return nothing
    numerator_a=_cross2(r,dirv)
    # Both endpoints lie at the same distance from the line of the segment. The
    # difference between the point and a remote endpoint would round it away.
    numerator_t=_cross2(_nearer_vector(r,rb),e)
    # Classify endpoints before normalizing: independently rounded divisions
    # can reverse an exactly represented near-tangent determinant's sign.
    side_a=orientation2(rraw,dirv)
    side_b=orientation2((b[1]-point[1],b[2]-point[2]),dirv)
    determinant_positive=UTDKernels._primal_value(det)>0
    inside=determinant_positive ? side_a>=0 && side_b<=0 : side_a<=0 && side_b>=0
    numerator_primal=UTDKernels._primal_value(numerator_t)
    forward=determinant_positive ? numerator_primal>0 : numerator_primal<0
    return (;t=scale*numerator_t/det,tau=numerator_a/det,inside,forward)
end

# Preserve an exact component when conversion would round it onto a
# tangent. Ordinary floating-point queries keep the native determinant.
@inline _polygon_component(x) = float(x)
@inline function _polygon_component(x::Union{Integer,Rational})
    y=float(x)
    return x==y ? y : x
end
@inline _polygon_exact_query(v) =
    !(_polygon_component.(UTDKernels._primal_value.(v)) isa NTuple{2,AbstractFloat})
function _polygon_exact_displacement(point,base)
    Q=Rational{BigInt}
    return Q.(_polygon_component.(UTDKernels._primal_value.(point))).-
           Q.(UTDKernels._primal_value.(base))
end

# A receiver can round to the vertex while their difference is
# representable. Subtract first and use this chart for both angle and range.
@inline function _polygon_receiver(base,point)
    length(point)==2 || return base,point
    p=(point[1],point[2])
    p isa NTuple{2,Real} && _polygon_exact_query(p) &&
        all(UTDKernels._number_isfinite,p) || return base,point
    return _polygon_local_receiver(base,p)
end
@noinline function _polygon_local_receiver(base,p)
    u=_polygon_exact_displacement(p,base)
    ax,ay,x,y=promote(float.((base...,p...))...)
    offset=(x-ax,y-ay)
    primal=UTDKernels._primal_value.(offset)
    local_point=(offset.-primal).+oftype.(primal,u)
    return zero.(local_point),local_point
end

@noinline function _polygon_cross_sign(a,b,c,d)
    Q=Rational{BigInt}
    u,v=Q.(a).-Q.(b),Q.(c).-Q.(d)
    return Int(sign(u[1]*v[2]-u[2]*v[1]))
end

# Sign of cross(a-b, c-d) on the original coordinates. Two rounded
# differences on each product are included in the native 8eps bound.
# An underflowed product, overflow or uncertain sign takes the wide path.
@inline function _polygon_cross_sign(a::NTuple{2,AbstractFloat},b::NTuple{2,AbstractFloat},
                                     c::NTuple{2,AbstractFloat},d::NTuple{2,AbstractFloat})
    # Promote *before* subtracting. Either displacement can otherwise
    # carry a much larger error than the precision of the determinant.
    ax,ay,bx,by,cx,cy,dx,dy=promote(a...,b...,c...,d...)
    ax isa BigFloat && return _polygon_cross_sign_wide(a,b,c,d)
    u,v=(ax-bx,ay-by),(cx-dx,cy-dy)
    det,certified=_cartesian_cross_native(u,v)
    if certified && abs(det)>=floatmin(typeof(det))
        return Int(sign(det))
    end
    return _polygon_cross_sign_wide(a,b,c,d)
end
@noinline function _polygon_cross_sign_wide(a,b,c,d)
    _,bits=_cartesian_controls((a...,b...,c...,d...))
    return setprecision(BigFloat,bits) do
        u,v=BigFloat.(a).-BigFloat.(b),BigFloat.(c).-BigFloat.(d)
        Int(sign(u[1]*v[2]-u[2]*v[1]))
    end
end

"""True if the source ray intersects the open interior of the convex polygon.
A tangent ray touching only a vertex or facet does not block the incident GO.
"""
incident_blocked(p::PolygonScatterer, point, d_src) = _polygon_exit_facet(p,point,d_src) != 0

# Facet through which the source ray leaves the open interior, zero if it
# does not enter.
function _polygon_exit_facet(p::PolygonScatterer, point, d_src)
    length(point)==2 && length(d_src)==2 && all(isfinite,point) && all(isfinite,d_src) ||
        throw(ArgumentError("point and source direction need two finite components"))
    x=_polygon_component.(UTDKernels._primal_value.((point[1],point[2])))
    d=_polygon_component.(UTDKernels._primal_value.((d_src[1],d_src[2])))
    any(!iszero,d) || throw(ArgumentError("source direction must be nonzero"))
    # The supporting line meets the open polygon iff vertices lie on
    # both sides. On the CCW boundary its exit edge crosses from negative
    # to nonnegative. At that edge, x must lie in the open interior
    # half-plane for the exit to be ahead of x. No intersection distances
    # are divided by a nearly parallel slope.
    origin=zero.(d)
    a=UTDKernels._primal_value.(last(p.verts))
    side=_polygon_cross_sign(d,origin,a,x)
    positive=side>0
    facet=0
    for (j,vertex) in pairs(p.verts)
        b=UTDKernels._primal_value.(vertex)
        next_side=_polygon_cross_sign(d,origin,b,x)
        positive |= next_side>0
        if side<0 && next_side>=0
            _polygon_cross_sign(b,a,x,a)>0 || return 0
            facet=mod1(j-1,length(p.verts))
        end
        facet!=0 && positive && return facet
        a,side=b,next_side
    end
    return 0
end

# Sides of the source and of the receiver against every facet: positive on its
# illuminated or visible side, zero along it. Vertices, receiver and bearing
# are rounded. Within this rounding the wave runs along the facet and the
# receiver lies in line with it. An integer or rational receiver keeps its exact
# side of a facet with integer endpoints. Other endpoints can be rounded.
_polygon_facet_sides(p,point,d_src)=map(f->_polygon_facet_side(p,f,point,d_src),eachindex(p.verts))

function _polygon_facet_side(p,f,point,d_src)
    exact=all(v->UTDKernels._primal_value(v) isa Union{Integer,Rational},(point[1],point[2]))
    x=_polygon_component.(UTDKernels._primal_value.((point[1],point[2])))
    y,s=map(v->float.(UTDKernels._primal_value.((v[1],v[2]))),(point,d_src))
    extent(v)=max(abs(v[1]),abs(v[2]))
    rounding(u,v)=8max(UTDKernels._kp_angular_eps(u[1]),UTDKernels._kp_angular_eps(v[1]))
    a=UTDKernels._primal_value.(p.verts[f])
    b=UTDKernels._primal_value.(p.verts[mod1(f+1,length(p.verts))])
    t=UTDKernels._study_unit_direction2(a,b)
    chord=UTDKernels._study_distance2(a,b)
    sine=s[1]*t[2]-s[2]*t[1]
    lit=abs(sine)<=rounding(a,s)*(1+max(extent(a),extent(b))/chord) ? 0 : Int(sign(sine))
    # Each vertex moves the line at the receiver in proportion to the
    # other part of the chord. Measure from the nearer vertex.
    along=((y[1]-a[1])*t[1]+(y[2]-a[2])*t[2])/chord
    base=along>1/2 ? b : a
    distance=(y[1]-base[1])*t[2]-(y[2]-base[2])*t[1]
    reach=extent(y)+abs(1-along)*extent(a)+abs(along)*extent(b)
    contact=!(exact && all(isinteger,(a...,b...))) && abs(distance)<=rounding(a,y)*reach
    return (;lit,front=contact ? 0 : -_polygon_cross_sign(b,a,x,a))
end

# A vertex is lit, or it sees the receiver, unless both of its facets face away.
_polygon_vertex_faces(p,j,point,d_src,leg)=any((j-1,j)) do f
    getproperty(_polygon_facet_side(p,mod1(f,length(p.verts)),point,d_src),leg)>=0
end

# Number of equal parts into which the ray between vertex j and the source
# (leg=:lit) or the receiver (leg=:front) divides, zero if the conductor hides
# it. A wave along a facet carries the incident and the reflected ray as one,
# each with half of its amplitude. The coefficient takes them for two full
# rays, so the vertex at the end of the facet scatters half of it. By
# reciprocity a ray that leaves along a facet past its other end also counts
# half.
function _polygon_ray_parts(sides,j,leg)
    side(i)=getproperty(sides[mod1(i,length(sides))],leg)
    previous,next=side(j-1),side(j)
    max(previous,next)<0 && return 0
    return (next==0 && previous<0 && side(j+1)>0) ||
           (previous==0 && next<0 && side(j-2)>0) ? 2 : 1
end

# Facet along which the wave runs and with which the receiver lies in line.
_polygon_plane(sides)=findfirst(side->side.lit==0 && side.front==0,sides)

"""
    polygon_go_rays(p, point, beta_src)

Visible direct and single-reflection rays of a convex polygon. Each reflected
ray records its facet, outward normal, anchor and bearing toward the image
source. Field assemblers share this visibility decision and match phase at the
recorded facet anchor. A receiver on a facet, within the rounding of its
coordinates, sees both rays. A wave along a facet is one direct ray there.
"""
function polygon_go_rays(p::PolygonScatterer, point, beta_src::Real)
    d_src = _polygon_source(point, beta_src)
    return _polygon_go_rays(p, point, d_src, _polygon_facet_sides(p, point, d_src))
end

function _polygon_source(point, beta_src)
    length(point)==2 && all(UTDKernels._number_isfinite, (point[1], point[2], beta_src)) ||
        throw(ArgumentError("point and source bearing must be finite"))
    return _dir(beta_src)
end

function _polygon_go_rays(p, point, d_src, sides)
    x=UTDKernels._primal_value.((point[1],point[2]))
    s=UTDKernels._primal_value.(d_src)
    fd0 = facet_data(p, firstindex(p.verts))
    nd0 = fd0.n[1] * d_src[1] + fd0.n[2] * d_src[2]
    r0 = (d_src[1]-2nd0*fd0.n[1], d_src[2]-2nd0*fd0.n[2])
    template = (; facet=firstindex(p.verts), normal=fd0.n, anchor=fd0.a, source_bearing=r0)
    reflections = typeof(template)[]
    plane = _polygon_plane(sides)
    for f in eachindex(p.verts)
        f == plane && continue
        fd = facet_data(p, f)
        _polygon_reflection_visible(x,s,UTDKernels._primal_value.(fd.a),
                                    UTDKernels._primal_value.(fd.b),sides[f].front==0) || continue
        ndot = fd.n[1] * d_src[1] + fd.n[2] * d_src[2]
        r_src = (d_src[1] - 2ndot * fd.n[1], d_src[2] - 2ndot * fd.n[2])
        push!(reflections, (; facet=f, normal=fd.n, anchor=fd.a, source_bearing=r_src))
    end
    # The conductor blocks a ray that enters it. A receiver on the facet
    # through which this ray leaves is outside.
    out = _polygon_exit_facet(p, point, d_src)
    direct = plane !== nothing || out == 0 || sides[out].front == 0
    return (; direct, reflections)
end

"""
    polygon_transition_detunings(p,j,point,beta_src)

Four signed local cotangent-pole offsets at vertex j. Near a GO switch they
are formed from Cartesian ray determinants, sharing the sidedness used by
`polygon_go_rays`, rather than subtracting rounded azimuths near pi.
"""
polygon_transition_detunings(p::PolygonScatterer,j::Int,point,beta_src::Real)=
    _polygon_transition_detunings(p,j,point,beta_src,_polygon_facet_sides(p,point,_dir(beta_src)))

function _polygon_transition_detunings(p,j,point,beta_src,sides)
    w=vertex_wedge(p,j)
    origin,receiver=_polygon_receiver(w.r,point)
    phi=_face_angle(_local_angle(UTDKernels._study_angle2(origin,receiver),w.a0),w.n)
    phip=_face_angle(_local_angle(beta_src,w.a0),w.n)
    face0=(w.rp[1]-w.r[1],w.rp[2]-w.r[2])
    facen=(w.rn[1]-w.r[1],w.rn[2]-w.r[2])
    observer=(float(receiver[1])-origin[1],float(receiver[2])-origin[2])
    points=(w.r,w.rp,w.rn,(point[1],point[2]))
    offsets=_wedge_cartesian_detunings(phi,phip,w.n,face0,facen,observer,_dir(beta_src),points)
    # A wave along a facet and a receiver in line with it meet the shadow
    # boundary and the reflection boundary of this facet at once. Rounding
    # must not separate them. The direct ray arrives there. It is the only ray
    # if the wave leaves the vertex along the facet. Terms 3 and 4 belong to
    # the reflections from the facets j and j-1.
    plane,previous=_polygon_plane(sides),mod1(j-1,length(sides))
    plane==j || plane==previous || return offsets
    leaves=sides[plane==j ? previous : j].lit>0
    Nj=UTDKernels.kp_four_terms(phi,phip,w.n).Nj
    threshold=UTDKernels._kp_transition_threshold(phi,phip,w.n)
    return ntuple(4) do i
        u=offsets[i]
        i<=2 || plane==(i==3 ? j : previous) || return u
        _primary_image(i,Nj) && abs(UTDKernels._primal_value(u))<=threshold || return u
        contact=u-UTDKernels._primal_value(u)
        return i>2 && leaves ? -(-contact+zero(contact)) : contact+zero(contact)
    end
end

# Local angle of a ray on a face of the wedge. It can round into the conductor.
# Its value then moves to the nearer face and keeps its derivative.
@inline function _face_angle(t, n)
    value,last=UTDKernels._primal_value(t),UTDKernels._primal_value(n)*pi
    value<last && return t
    return t-value+(value-last<oftype(value,2pi)-value ? last : zero(value))
end

# TwoDiff residual of the represented subtraction d = a - b.
@inline function _polygon_exact_difference(a,b,d)
    t=d.-a
    return all(iszero,(a.-(d.-t)).-(b.+t))
end

# Keep the two components on the same integer grid. Rounding the point
# before subtraction could lose a tiny separation from a vertex. A common
# positive multiplier preserves angles and all live local rotations.
@noinline function _polygon_integer_ray(point,base)
    u=_polygon_exact_displacement(point,base)
    scale=lcm(denominator(u[1]),denominator(u[2]))
    return numerator(scale*u[1]),numerator(scale*u[2]),scale
end

# A near-pole angle must use the same unrounded displacements as the
# closed reflected segment. Resolve the sign before narrowing, including
# offsets that are smaller than the output's first subnormal.
function _polygon_wide_offset(j,base,tip,point,source,n,Nj)
    values=(base...,tip...,point...,source...,n)
    ray=_polygon_exact_query(point) ? _polygon_integer_ray(point,base) : ()
    C=typeof(sum(zero(float(value)) for value in values))
    return _cartesian_wide((values...,ray...),C) do v
        ax,ay,bx,by,x,y,sx,sy,nw=v
        e=(bx-ax,by-ay)
        o=(x-ax,y-ay)
        if !isempty(ray)
            o=(v[10],v[11]).+v[12].*(o.-UTDKernels._primal_value.(o))
        end
        _primary_image(j,Nj) || return _wedge_shifted_work(j,nw,e,o,(sx,sy),Nj)
        deviation=_wedge_cartesian_deviation(_wedge_cartesian_angle_work,j,e,e,o,(sx,sy))
        (isodd(j) ? deviation : -deviation)/(2nw)+zero(nw)
    end
end

function _validate_wedge_cartesian(phi,phip,n,face0,facen,observer,source)
    all(isfinite,(phi,phip,n)) && 0<UTDKernels._primal_value(n)<=2 || throw(ArgumentError("wedge angles and index must be finite with 0<n<=2"))
    all(v -> length(v)==2 && all(isfinite,v),(face0,facen,observer,source)) || throw(ArgumentError("Cartesian edge directions must contain two finite components"))
    all(v -> any(x -> !UTDKernels._primal_iszero(x),v),(face0,facen,observer,source)) || throw(ArgumentError("Cartesian edge directions must be nonzero"))
    return nothing
end

# The three GO rays use the primary images only. Every KP image,
# including a shifted image inside a narrow wedge, can be at a pole.
function _wedge_offset_choices(terms,parent,threshold)
    return ntuple(j->UTDKernels._kp_near_transition(terms.psi[j],terms.aj[j],threshold,
        parent===nothing ? nothing : parent[j]),4)
end

# A face f maps the incident ray -s to the direction of -f² conj(s)
# in complex planar notation. The signed angle to o is therefore
# arg(-conj(f)² s o). Keep the original vectors through the determinant:
# even a rounded unit normal to the diagonal can move a pole by one ulp.
@inline function _wedge_two_products(a,b,c,d)
    p,q=a*b,c*d
    h=p+q
    z=h-p
    dh,dp,dq=(p-(h-z))+(q-z),fma(a,b,-p),fma(c,d,-q)
    return h,dh+(dp+dq),iszero(dh)&&iszero(dp)&&iszero(dq)
end

@inline function _wedge_reflected_native(values)
    fx,fy,sx,sy,ox,oy=Float64.(values)
    c,dc,ce=_wedge_two_products(fy,fy,-fx,fx)
    t=2fx*fy
    dt=fma(2fx,fy,-t)
    # If one coordinate of f² vanishes, only s*o determines the
    # angle. One compensated determinant suffices even at exact zero.
    if iszero(t) || abs(fx)==abs(fy)
        x=_wedge_product_sum_work(sx,ox,-sy,oy)
        y=_wedge_product_sum_work(sx,oy, sy,ox)
        return c*y+t*x,c*x-t*y,true
    end
    x,dx,xe=_wedge_two_products(sx,ox,-sy,oy)
    y,dy,ye=_wedge_two_products(sx,oy, sy,ox)
    if ce && iszero(dt) && xe && ye
        return _wedge_product_sum_work(c,y,t,x),_wedge_product_sum_work(c,x,-t,y),true
    end
    a,da,_=_wedge_two_products(c,y, t,x)
    b,db,_=_wedge_two_products(c,x,-t,y)
    sine=a+(da+((dc*y+c*dy)+(dt*x+t*dx)))
    cosine=b+(db+((dc*x+c*dx)-(dt*y+t*dy)))
    return sine,cosine,false
end

# The Cartesian workspace resolves every quadratic product and sum on
# the input bit spans. A final fused product difference retains cancellation
# between two such products without first rounding a reflected vector.
@inline function _wedge_product_sum_work(a,b,c,d)
    p=c*d
    return fma(a,b,p)+fma(c,d,-p)
end

@inline function _wedge_rotation(x,y)
    a,b=UTDKernels._primal_value(x),UTDKernels._primal_value(y)
    return atan(a*y-b*x,a*x+b*y)
end

@inline function _wedge_reflected_products(values)
    fx,fy,sx,sy,ox,oy=values
    c,t=fy*fy-fx*fx,2fx*fy
    x,y=sx*ox-sy*oy,sx*oy+sy*ox
    return _wedge_product_sum_work(c,y,t,x),_wedge_product_sum_work(c,x,-t,y)
end

function _wedge_reflected_work(values)
    theta=atan(_wedge_reflected_products(UTDKernels._primal_value.(values))...)
    any(UTDKernels._number_contains_ad,values) || return theta
    # Resolve the branch on the primal. Local rotations add exactly as
    # angles and keep independent ray derivatives separate at all orders.
    f,g,s,r,o,p=values
    return theta+(_wedge_rotation(s,r)+_wedge_rotation(o,p)-2*_wedge_rotation(f,g))
end

@inline function _wedge_reflected_fast(values::NTuple{6,T}) where {T}
    if T <: Union{Float16,Float32,Float64} &&
       all(x->iszero(x) || 0x1p-192<=abs(x)<=0x1p192,values)
        # Four binary64 factors, including their low bits, stay in range.
        # The compensated sums leave O(eps²) absolute error on the product
        # scale before final rounding. Widen whenever that can affect an
        # angular ulp near the pole. No small angle is snapped to zero.
        sine,cosine,certified=_wedge_reflected_native(values)
        (certified || abs(sine)>64eps(Float64)*abs(cosine)) && return (sine,cosine)
    end
    return nothing
end

# Each homogeneous quadratic contains a fixed number of components
# from each vector. Independent magnitudes cannot enlarge its bit span.
_wedge_reflected_bits(values)=maximum(i->last(_cartesian_controls((values[i],values[i+1]))),(1,3,5))

function _wedge_reflected_angle(values::NTuple{6,T}) where {T}
    products=_wedge_reflected_fast(values)
    products===nothing || return T(atan(products...))
    bits=_wedge_reflected_bits(values)
    return UTDKernels._shadow_stable_wide_value(T,bits,"reflected Cartesian angle") do
        _wedge_reflected_work(map(UTDKernels._faddeeva_widen_bigfloat,values))
    end
end

# Use the same reflected determinant as the KP angle, before projecting
# a small angle to a type in which its sign might be lost.
function _wedge_reflected_side(e,s,o)
    values=promote(float.(UTDKernels._primal_value.((e...,s...,o...)))...)
    products=_wedge_reflected_fast(values)
    products===nothing || return Int(sign(first(products)))
    return setprecision(BigFloat,_wedge_reflected_bits(values)) do
        Int(sign(first(_wedge_reflected_products(BigFloat.(values)))))
    end
end

# With an illuminated CCW edge e and outgoing reflection r, cross(r,e)>0.
# For x-a = t*r + u*e, the receiver is exterior iff t>0. On the facet (touch)
# it sees the ray at t=0. The two endpoint tests enforce u>=0 and u<=1, with
# the same closed poles as terms 3 and 4.
function _polygon_reflection_visible(x,s,a,b,touch)
    _polygon_exact_query(x) &&
        return _polygon_reflection_products(Rational{BigInt}.((_polygon_component.(x)...,s...,a...,b...)),touch)
    values=promote(float.((x...,s...,a...,b...))...)
    px,py,sx,sy,ax,ay,bx,by=values
    x,s,a,b=(px,py),(sx,sy),(ax,ay),(bx,by)
    e,oa,ob=b.-a,x.-a,x.-b
    if all(isfinite,(e...,oa...,ob...))
        if _polygon_exact_difference(b,a,e) && _polygon_exact_difference(x,a,oa) &&
           _polygon_exact_difference(x,b,ob)
            return orientation2(s,e)>0 && (touch || orientation2(oa,e)>0) &&
                _wedge_reflected_side(e,s,oa)>=0 && _wedge_reflected_side(e,s,ob)<=0
        end
        # Each rounded subtraction perturbs its vector by at most one
        # relative ulp. Certify the two ordinary determinants and require
        # angular separation for both reflected endpoints (two powers of
        # the edge and one of the observer). These bounds never snap a side.
        lit,lc=_cartesian_cross_native(s,e)
        front,fc=_cartesian_cross_native(oa,e)
        T=typeof(px)
        if lc && fc && min(abs(lit),abs(front))>=floatmin(T)
            lit>0 && (touch || front>0) || return false
            u=_wedge_reflected_fast((e...,s...,oa...))
            v=_wedge_reflected_fast((e...,s...,ob...))
            if u!==nothing && v!==nothing && abs(u[1])>64eps(T)*abs(u[2]) &&
               abs(v[1])>64eps(T)*abs(v[2])
                return u[1]>0 && v[1]<0
            end
        end
    end
    return _polygon_reflection_wide(values,touch)
end

# Re-form all differences from the original points on the same chart.
@noinline function _polygon_reflection_wide(values,touch)
    _,bits=_cartesian_controls(values)
    return setprecision(BigFloat,bits) do
        _polygon_reflection_products(BigFloat.(values),touch)
    end
end
function _polygon_reflection_products(values,touch)
    x,y,sx,sy,ax,ay,bx,by=values
    ex,ey=bx-ax,by-ay
    sx*ey>sy*ex && (touch || (x-ax)*ey>(y-ay)*ex) &&
        first(_wedge_reflected_products((ex,ey,sx,sy,x-ax,y-ay)))>=0 &&
        first(_wedge_reflected_products((ex,ey,sx,sy,x-bx,y-by)))<=0
end

function _wedge_cartesian_deviation(angle,term,face0,facen,observer,source)
    term<=2 && return angle((-source[1],-source[2]),observer)
    face=term==3 ? facen : face0
    values=promote(float.((face...,source...,observer...))...)
    all(UTDKernels._number_isfinite,values) || throw(ArgumentError(
        "Cartesian edge directions and their derivatives must be finite"))
    angle===_wedge_cartesian_angle_work && return _wedge_reflected_work(values)
    return _wedge_reflected_angle(values)
end

# Reduce the angular difference or sum about the nearest multiple of
# π/4 to the image. The rotation uses signs and sums only. An odd step
# multiplies both coordinates by √2, which does not affect the angle.
@inline function _wedge_rotate_eighth(ray,j)
    x,y=ray
    if isodd(j)
        x,y=x-y,x+y
    end
    turn=mod(fld(j,2),4)
    return turn==0 ? (x,y) : turn==1 ? (-y,x) : turn==2 ? (-x,-y) : (y,-x)
end

# With β = qπ/4 + γ and σ = ±1, the local numerator is
# σγ + π(1 + σ(q/4 − 2nN)). Keep both terms in the same workspace:
# the shift and γ can cancel even when the physical GO ray is remote.
function _wedge_shifted_work(j,n,face0,observer,source,Nj)
    sigma=isodd(j) ? 1 : -1
    N=Nj[j]
    q=round(Int,8*UTDKernels._primal_value(n)*N)-4sigma
    rotated=_wedge_rotate_eighth(observer,-q)
    gamma=if j<=2
        _signed_angle2_work((source...,rotated...))
    else
        # The reflected helper already includes a half turn.
        _wedge_reflected_work((face0...,source...,-rotated[1],-rotated[2]))
    end
    shift=((4+sigma*q)-8sigma*n*N)/4
    return (sigma*gamma+shift*pi)/(2n)+zero(n)
end

# Recover the side before the angle or division can underflow. Recenter
# just the zero primal to retain every derivative of the angular offset.
function _wedge_cartesian_offset(j,deviation,n,face0,facen,observer,source,Nj)
    if !_primary_image(j,Nj)
        face=j<=2 ? source : face0
        values=promote(float.((face...,source...,observer...,n))...)
        return _cartesian_wide(values) do v
            fx,fy,sx,sy,ox,oy,nw=v
            _wedge_shifted_work(j,nw,(fx,fy),(ox,oy),(sx,sy),Nj)
        end
    end
    sigma=j==1 || j==3 ? 1 : -1
    offset=sigma*deviation/(2n)
    if UTDKernels._primal_iszero(offset)
        # The direct image propagates along -source. Its determinant
        # has the opposite sign to orientation2(source,observer).
        side = j<=2 ? -orientation2(source,observer) :
               _wedge_reflected_side(j==3 ? facen : face0,source,observer)
        negative=sigma*side<0
        return negative ? -(-offset+zero(offset)) : offset+zero(offset)
    end
    return offset
end

@inline _wedge_cartesian_angle_work(a,b)=_signed_angle2_work((a...,b...))
@inline _wedge_carrier_center(value,center)=(value-UTDKernels._primal_value(value))+center

"""
    wedge_cartesian_detunings(phi,phip,n,face0,facen,observer,source)

Signed local KP pole offsets from an oriented two-dimensional edge chart.
The vectors `face0`, `facen` point away from the edge along its two faces;
the exterior wedge is counterclockwise from `face0` to `facen`. `observer`
and `source` point from the edge toward the receiver and source. Vector
magnitudes are immaterial. The supplied azimuths are used away from a pole;
near a pole a shared Cartesian determinant retains the actual local side.
A shifted image retains its KP index and dependence on the opening
angle, even when its pole lies far from all three GO transitions.
An exact pole has offset +0. A negative offset too small
for the result type retains its side as -0.
Pass the returned tuple as `detunings` to `wedge_coefficients`.
"""
function wedge_cartesian_detunings(phi::Real,phip::Real,n::Real,face0,facen,observer,source)
    return _wedge_cartesian_detunings(phi,phip,n,face0,facen,observer,source,nothing)
end

function _wedge_cartesian_detunings(phi,phip,n,face0,facen,observer,source,points)
    _validate_wedge_cartesian(phi,phip,n,face0,facen,observer,source)
    terms=UTDKernels.kp_four_terms(phi,phip,n)
    parent=ntuple(j->UTDKernels._kp_transition_detuning(j,terms,n),4)
    choices=_wedge_offset_choices(terms,parent,UTDKernels._kp_transition_threshold(phi,phip,n))
    return ntuple(4) do term
        if choices[term]
            if points!==nothing
                base,prev,next,point=points
                tip,face=term==3 && _primary_image(term,terms.Nj) ? (next,facen) : (prev,face0)
                if _polygon_exact_query(point) || !_polygon_exact_difference(point,base,observer) ||
                   (term>2 && !_polygon_exact_difference(tip,base,face))
                    return _polygon_wide_offset(term,base,tip,point,source,n,terms.Nj)
                end
            end
            deviation=_primary_image(term,terms.Nj) ?
                _wedge_cartesian_deviation(signed_angle2,term,face0,facen,observer,source) : nothing
            return _wedge_cartesian_offset(term,deviation,n,face0,facen,observer,source,terms.Nj)
        end
        return parent[term]
    end
end

# Internal same-point reference for a completed-field workspace. Only scalar
# primals are retained: live derivatives must be recomputed from original
# factors, rather than widened after native geometry has lost a coefficient.
function _wedge_detuning_reference(phi,phip,n,face0,facen,observer,source)
    phi,phip,n=UTDKernels._primal_value.((phi,phip,n))
    face0,facen,observer,source=map(v->UTDKernels._primal_value.(v),(face0,facen,observer,source))
    _validate_wedge_cartesian(phi,phip,n,face0,facen,observer,source)
    terms=UTDKernels.kp_four_terms(phi,phip,n)
    parent_numerators=ntuple(j->UTDKernels._kp_transition_numerator(j,terms,n),4)
    parent_detunings=ntuple(j->UTDKernels._kp_transition_detuning(j,terms,n),4)
    cartesian=_wedge_offset_choices(terms,parent_detunings,UTDKernels._kp_transition_threshold(phi,phip,n))
    deviations=ntuple(j->cartesian[j] && _primary_image(j,terms.Nj) ?
        _wedge_cartesian_deviation(signed_angle2,j,face0,facen,observer,source) : nothing,4)
    detunings=ntuple(4) do j
        cartesian[j] || return parent_detunings[j]
        _wedge_cartesian_offset(j,deviations[j],n,face0,facen,observer,source,terms.Nj)
    end
    return (;phi,phip,n,pi=oftype(parent_numerators[1],pi),Nj=terms.Nj,beta=terms.beta,
              cartesian,detunings,parent_detunings,deviations,parent_numerators)
end

# This owner evaluates work values only. In particular it does not call the
# public adaptive angle projector from inside an already widened field. The
# caller owns the final field projection and bounded stability check.
function _wedge_detunings_in_workspace(reference,phi,phip,n,face0,facen,observer,source)
    phi=_wedge_carrier_center(phi,reference.phi)
    phip=_wedge_carrier_center(phip,reference.phip)
    n=_wedge_carrier_center(n,reference.n)
    _validate_wedge_cartesian(phi,phip,n,face0,facen,observer,source)
    terms=UTDKernels.kp_four_terms(phi,phip,n)
    beta=ntuple(j->_wedge_carrier_center(terms.beta[j],reference.beta[j]),4)
    terms=merge(terms,(;beta,Nj=reference.Nj))
    parent_detunings=ntuple(4) do j
        numerator=UTDKernels._kp_transition_numerator(j,terms,n;pi_value=reference.pi)
        numerator=_wedge_carrier_center(numerator,reference.parent_numerators[j])
        _wedge_carrier_center(numerator/(2n),reference.parent_detunings[j])
    end
    detunings=ntuple(4) do j
        reference.cartesian[j] || return parent_detunings[j]
        # Both incident terms depend on the same difference of azimuths.
        # When one is the primary image, share its pre-division center
        # so their sum has opening derivative −π/n² even in wide work.
        primary=_primary_image(j,reference.Nj)
        paired=j<=2 && reference.deviations[3-j]!==nothing
        offset=if primary || paired
            deviation=_wedge_cartesian_deviation(_wedge_cartesian_angle_work,j,face0,facen,observer,source)
            anchor=primary ? reference.deviations[j] : reference.deviations[3-j]
            deviation=_wedge_carrier_center(deviation,anchor)
            sigma=isodd(j) ? 1 : -1
            shift=primary ? zero(n) : 2*(1-sigma*n*reference.Nj[j])*pi
            (sigma*deviation+shift)/(2n)
        else
            _wedge_shifted_work(j,n,face0,observer,source,reference.Nj)
        end
        center=reference.detunings[j]
        iszero(center) && signbit(center) && return -_wedge_carrier_center(-offset,-center)
        _wedge_carrier_center(offset,center)
    end
    return (;detunings,parent_detunings)
end

"""
Geometrical-optics field of the polygon at `point` under a plane wave
arriving from bearing `beta_src` (d_src points toward the source), for
`pol = :soft` or `:hard`.
"""
function polygon_go(p::PolygonScatterer, point, beta_src::Real, k::Real,
                    pol::Symbol)
    return _polygon_go(polygon_go_rays(p, point, beta_src), point, beta_src, k, pol)
end

function _polygon_go(rays, point, beta_src, k, pol)
    isfinite(k) && UTDKernels._primal_value(k) > 0 || throw(ArgumentError("k must be positive and finite"))
    R = pol === :soft ? -1 : pol === :hard ? 1 : throw(ArgumentError("pol must be :soft or :hard"))
    d_src = _dir(beta_src)
    u = rays.direct ? UTDKernels._cis_product(k,d_src[1]*point[1]+d_src[2]*point[2]) :
        zero(complex(k + beta_src + point[1] + point[2]))
    for ray in rays.reflections
        r_src, normal, anchor = ray.source_bearing, ray.normal, ray.anchor
        ndot = normal[1]*d_src[1] + normal[2]*d_src[2]
        # Match the incident phase at the actual facet, including its offset.
        offset = 2ndot * (normal[1]*anchor[1] + normal[2]*anchor[2])
        u += R * UTDKernels._cis_product(k,r_src[1]*point[1]+r_src[2]*point[2]+offset)
    end
    return u
end

# A single ulp of range can wind the phase by many turns. Reducing k*s
# exactly cannot recover digits lost in the endpoint difference or hypot.
function _polygon_range_phase(k,s,base,point)
    kp = float(UTDKernels._primal_value(k))
    sp = UTDKernels._primal_value(s)
    if kp*sp <= inv(sqrt(eps(one(sp))))
        return UTDKernels._cis_product(-UTDKernels._signed_integer(k),s)
    end
    values = (k, base..., point...)
    _, geometry_bits = _cartesian_controls(values)
    phase_bits = UTDKernels._shadow_phase_work_precision(log(kp)+log(sp),typeof(kp*sp))
    C = typeof(complex(zero(float(k)) + zero(s)))
    return UTDKernels._shadow_stable_wide_value(C,max(geometry_bits,phase_bits),"polygon propagation") do
        kw,ax,ay,bx,by = UTDKernels._faddeeva_widen_bigfloat.(values)
        exp(-im * kw * hypot(bx-ax,by-ay))
    end
end

"""
    polygon_total(p, point, beta_src, k, pol; modes)

GO-plus-UTD field of the polygon. `modes` is a vector of per-vertex
treatments (`:full`, `:preserve`, `:preserve_reflection`, or `:delete`),
or a single symbol applied to every vertex. `:preserve` retains the
reflection pair and, through `incident_shadow_active`, the incident pair
wherever that transition is active at the actual vertex geometry;
`:preserve_reflection` retains the reflection pair only. A vertex that is
unlit or cannot see the observation point contributes nothing. A vertex that
the wave reaches along a facet contributes half of its coefficient, because
the incident and the reflected wave are one on that facet. The same holds for
a ray that leaves the vertex along a facet and passes its other end.
"""
function polygon_total(p::PolygonScatterer, point, beta_src::Real,
                       k::Real, pol::Symbol;
                       modes::Union{Symbol,AbstractVector{Symbol}}=:full)
    nv = length(p.verts)
    modes isa Symbol || length(modes) == nv || throw(ArgumentError("modes must match polygon vertices"))
    all(m -> m in (:full, :preserve, :preserve_reflection, :delete), modes isa Symbol ? (modes,) : modes) || throw(ArgumentError("unknown edge treatment mode"))
    d_src = _polygon_source(point, beta_src)
    sides = _polygon_facet_sides(p, point, d_src)
    plane = _polygon_plane(sides)
    u = _polygon_go(_polygon_go_rays(p, point, d_src, sides), point, beta_src, k, pol)
    for j in 1:nv
        mode = modes isa Symbol ? modes : modes[j]
        mode === :delete && continue
        lit = _polygon_ray_parts(sides, j, :lit)
        front = _polygon_ray_parts(sides, j, :front)
        (lit == 0 || front == 0) && continue        # unlit, or it cannot see the point
        # The direct ray along a facet is counted from its lit side. The ray
        # from the first vertex of this facet joins it there undivided.
        parts = plane == j || plane == mod1(j-1,nv) ? lit : lit*front
        w = vertex_wedge(p, j)
        phip = _face_angle(_local_angle(beta_src, w.a0), w.n)
        origin,receiver = _polygon_receiver(w.r,point)
        bearing = UTDKernels._study_angle2(origin,receiver)
        phi = _face_angle(_local_angle(bearing, w.a0), w.n)
        s = UTDKernels._study_distance2(origin, receiver)
        c = wedge_coefficients(phi, phip, w.n, k, s; detunings=_polygon_transition_detunings(p,j,point,beta_src,sides))
        ud = if mode === :full
            pol === :soft ? c.Ds : c.Dh
        elseif mode === :preserve_reflection
            pol === :soft ? -c.Df : c.Df
        elseif mode === :preserve
            if incident_shadow_active(phi - phip, w.n, k, s, c.De)
                pol === :soft ? c.Ds : c.Dh
            else
                pol === :soft ? -c.Df : c.Df
            end
        else
            throw(ArgumentError(
                "mode must be :full, :preserve, :preserve_reflection, or :delete"))
        end
        amp = UTDKernels._cis_product(k,d_src[1]*w.r[1]+d_src[2]*w.r[2])
        u += ud * amp * _polygon_range_phase(k,s,w.r,point) / (parts*sqrt(s))
    end
    return u
end

# ------------------------------------------------------- selection machinery

"""
    vertex_defect(p, j)

Coplanar defect `eps = n - 1` of vertex j.
"""
vertex_defect(p::PolygonScatterer, j::Int) = vertex_wedge(p, j).n - 1

"""
    vertex_probe_L(p, j)

Local probe distance for score evaluation: the half mean length of the
two adjacent facets (the finite-facet analogue of L_N = R sin(pi/N)).
This is a chosen diagnostic distance, not a physical propagation length.
"""
function vertex_probe_L(p::PolygonScatterer, j::Int)
    w = vertex_wedge(p, j)
    return UTDKernels._study_distance2(w.r ./ 2, w.rp ./ 2) / 2 +
           UTDKernels._study_distance2(w.r ./ 2, w.rn ./ 2) / 2
end

"""
    edge_scores(p, k, rule; Ls=nothing)

Per-vertex selection scores at the symmetric diagnostic geometry.
`rule` is `:intrinsic`, `:angle`, or `:raw`. With `Ls=nothing`, each
diagnostic distance is `vertex_probe_L(p, j)`. Supply `Ls` to choose a
per-vertex distance vector.
"""
function edge_scores(p::PolygonScatterer, k::Real, rule::Symbol;
                     Ls::Union{Nothing,AbstractVector{<:Real}}=nothing)
    nv = length(p.verts)
    Ls===nothing || length(Ls)==nv || throw(ArgumentError("probe distances must match polygon vertices"))
    rule in (:intrinsic,:angle,:raw) || throw(ArgumentError("rule must be :intrinsic, :angle, or :raw"))
    scores = map(1:nv) do j
        epsj = vertex_defect(p, j)
        Ld = Ls === nothing ? vertex_probe_L(p, j) : Ls[j]
        g = BoundaryGeometry(epsj, 0.0, k, Ld)
        if rule === :intrinsic
            normalized_intrinsic_score(g)
        elseif rule === :angle
            epsj
        elseif rule === :raw
            normalized_raw_score(g)
        else
            throw(ArgumentError("rule must be :intrinsic, :angle, or :raw"))
        end
    end
    return scores
end

"""
    select_modes(scores, tau; preserve=true)

Return per-vertex modes: `:full` when `score > tau`, otherwise
`:preserve` or `:delete` when `preserve = false`. Preserve mode retains
the reflection pair and applies the incident-shadow safeguard when the
field is assembled.
"""
function select_modes(scores, tau::Real; preserve::Bool=true)
    isfinite(tau) && UTDKernels._primal_value(tau) >= 0 || throw(ArgumentError("selection cutoff must be finite and nonnegative"))
    all(s -> s isa Real && isfinite(s) && UTDKernels._primal_value(s) >= 0, scores) ||
        throw(ArgumentError("selection scores must be finite and nonnegative"))
    fallback = preserve ? :preserve : :delete
    return [UTDKernels._primal_value(s) > UTDKernels._primal_value(tau) ? :full : fallback for s in scores]
end
