"""
PEC wedge diffraction coefficients (Kouyoumjian–Pathak form).

Convention: exp(+iωt), outgoing ~ exp(−ikr).
"""

# PEC sign factors: σ_j for j=1..4
# Soft (Dirichlet): +1, +1, -1, -1
# Hard (Neumann):   +1, +1, +1, +1
const PEC_SIGMA_SOFT = (+1, +1, -1, -1)
const PEC_SIGMA_HARD = (+1, +1, +1, +1)

@inline function _checked_coefficients(Ds::Number, Dh::Number)
    _number_isfinite(Ds) && _number_isfinite(Dh) || throw(DomainError(
        (Ds, Dh),
        "diffraction coefficient is non-finite at the requested parameters",
    ))
    return (Ds, Dh)
end

# The original angular inputs set the precision of a pole decision. A wider
# ray, wavenumber or distance cannot recover lost bits of either azimuth.
@inline _kp_angular_eps(x) = eps(typeof(float(x)))
@inline _kp_angular_eps(x::BigFloat) = ldexp(one(x), 1 - min(precision(x), precision(BigFloat)))
@inline _kp_transition_threshold(angles...) =
    sqrt(maximum(x -> _kp_angular_eps(_primal_value(x)), angles))

# Beyond the first two periods the raw angle may contain no phase
# information. Its remainder modulo π is the signed KP detuning.
@inline _kp_phase(psi,offset) =
    offset !== nothing && abs(_primal_value(psi)) > 5π/2 ? offset : psi

@inline function _kp_near_transition(psi, a, threshold, offset=nothing)
    return abs(_primal_value(a)) <= threshold &&
           abs(sin(_primal_value(_kp_phase(psi,offset)))) <= threshold
end

@inline function _scaled_sqrt_product(x::T, y::T, z::T, factor::T=one(T)) where {T<:AbstractFloat}
    (iszero(x) || iszero(y) || iszero(z)) && return zero(T)
    mx, ex = _binary_parts(x)
    my, ey = _binary_parts(y)
    mz, ez = _binary_parts(z)
    exponent = ex + ey + ez
    mantissa = mx * my * mz
    if isodd(exponent)
        mantissa *= 2
        exponent -= 1
    end
    # A small square root can become representable after multiplying
    # by the boundary coordinate. Round only after including its scale.
    isone(factor) && return _binary_shift(sqrt(mantissa), exponent ÷ 2)
    mb, eb = _binary_parts(factor)
    return _binary_shift(sqrt(mantissa) * mb, (exponent ÷ 2) + eb)
end

@inline _scaled_sqrt_product(x::Real, y::Real, z::Real) = sqrt(x) * sqrt(y) * sqrt(z)
@inline _scaled_sqrt_product(x::Real, y::Real, z::Real, b::Real) =
    _scaled_sqrt_product(x, y, z) * b

@inline function _validate_effective_L(L::Number)
    if L isa Real
        L_primal = _primal_value(L)
        (L_primal > zero(L_primal) && (isfinite(L_primal) || isinf(L_primal))) ||
            throw(DomainError(L, "L must be positive and finite (or +Inf for far-field limit)"))
        return
    end

    Lc = Complex(L)
    _number_isfinite(Lc) && !_primal_iszero(abs(Lc)) ||
        throw(DomainError(L, "Complex L must be finite and nonzero"))
    return
end

@inline function _kp_term_sign_pm(j::Int)
    # KP four-term ordering:
    # j=1,3 -> (π + β)/(2n)
    # j=2,4 -> (π - β)/(2n)
    return (j == 1 || j == 3) ? +1 : -1
end

@inline function _kp_transition_numerator(j::Int, terms, n::Real; pi_value=nothing)
    s = _kp_term_sign_pm(j)
    β = terms.beta[j]
    Nj = terms.Nj[j]
    _kp_reduce_image(Nj,n) && return _kp_high_numerator(β,s,Nj,n,pi_value)
    period_pi = pi_value === nothing ? π : pi_value
    u = _kp_image_offset(β, Nj, n, period_pi)
    T = typeof(float(_primal_value(u)))
    πT = zero(u) + (pi_value === nothing ? T(π) : pi_value)
    target = s == +1 ? πT : -πT
    # Numerator of Δψ_j = -s*(u-target)/(2n), retaining the original
    # subtraction before division. A completed-field workspace can carry this
    # represented angular numerator while evaluating its live wide germ.
    return -s * (u - target)
end

@inline function _kp_transition_detuning(j::Int,terms,n::Real)
    N=terms.Nj[j]
    _kp_reduce_image(N,n) && return _kp_high_numerator(terms.beta[j],_kp_term_sign_pm(j),N,n,nothing,true)
    return _kp_transition_numerator(j, terms, n)/(2n)
end

# The pole index is discrete. For a fixed image, the numerator
# s(φ ± φ′) + π(1 - 2sNn) is affine in all three live angles. Retain
# the rounding residue of φ ± φ′ and the low part of π, especially
# when a large kL amplifies a small angular error. The exact boundary
# convention and the wide reduction for high images remain unchanged.
@inline function _kp_ray_detuning(j, terms, n, phi, phip)
    d = _kp_transition_detuning(j, terms, n)
    dp = _primal_value(d)
    N = terms.Nj[j]
    if !(dp isa Union{Float32,Float64}) || _kp_reduce_image(N, n) ||
       !(sqrt(eps(typeof(dp))) < abs(dp) <= 0.25)
        return j == 3 && N == 1 && abs(dp) <= 0.25 ?
               _kp_face_detuning(d, terms, n, phi, phip) : d
    end
    x, y = Float64(_primal_value(phi)), Float64(_primal_value(phip))
    j <= 2 && (y = -y)
    b = x + y
    v = b - x
    tail = (x - (b - v)) + (y - v)
    return _kp_low_detuning(terms.beta[j], _kp_term_sign_pm(j), N, n, b, tail)
end

# For a ray on the n-face the incident boundary and the boundary of that face
# lie at the same azimuth of the other ray. Rounding of φ − φ′ and φ + φ′ must
# not place this azimuth on different sides of the two.
@inline function _kp_face_detuning(d, terms, n, phi, phip)
    x, y = float(_primal_value(phi)), float(_primal_value(phip))
    abs(_primal_value(n) * π - max(x, y)) <= 2eps(max(x, y)) || return d
    incident = x > y ? 2 : 1
    terms.Nj[incident] == 0 || return d
    side = _kp_transition_detuning(incident, terms, n)
    return d + (_primal_value(side) - _primal_value(d))
end

@inline function _kp_low_detuning(beta, s, N, n, b, tail)
    h = Float64(_primal_value(n))
    shift = fma(-2.0s * N, h, 1.0)
    num = fma(shift, Float64(π), s*b) +
          fma(shift, _face_edge_pi_tail(Float64), s*tail)
    # Add the linear perturbation before dividing, retaining mixed and
    # higher derivatives of the reciprocal opening as well.
    num += s * (beta - _primal_value(beta)) -
           (2π * s * N) * (n - _primal_value(n))
    return num / (2.0 * n)
end

function _effective_angles_for_kp(wedge::Wedge, ang::RayAngles)
    alpha = wedge.alpha
    phi  = wrap_angle(ang.phi, alpha)
    phip = wrap_angle(ang.phip, alpha)

    # wrap_angle(α, α) = 0 aliases EXACT on-n-face observation (φ = α) onto the
    # o-face; disambiguate from the raw input azimuth, mirroring the φ' handling
    # below. Adding α back restores the raw value and keeps the unit AD
    # derivative (no constant snap). Runs before the grazing block so the mirror
    # `alpha - phi` also sees the corrected φ.
    if _primal_value(phi) <= DEFAULT_TRANSITION_TOL &&
       _primal_iszero(ang.phi - alpha)
        phi = phi + alpha
    end

    # If a wider ray resolves the difference between α and nπ,
    # retain the original coordinates at every nonzero offset. Mirror
    # an exact n-face contact in either argument to preserve reciprocity.
    if _kp_face_period_differs(wedge, phi)
        at_source = _primal_iszero(ang.phip - alpha)
        if at_source || _primal_iszero(ang.phi - alpha)
            return (alpha - phi, alpha - (at_source ? ang.phip : phip), true)
        end
        return (phi, phip, false)
    end

    # At grazing incidence (φ' = 0 or φ' = α), β⁻ = β⁺ = φ in value. Keep the
    # signed local offset from the grazed face, however, so ForwardDiff carries
    # the physically relevant one-sided face-angle derivative instead of a
    # snapped zero derivative. Keep φ in the standard [0, α) range so
    # that the sign of sin(ψ₂) flips as φ crosses the ISB at π.  Centered
    # wrapping [-α/2, α/2) would place its branch cut at ±α/2, which for a
    # half-plane (α = 2π) coincides with the ISB and destroys the
    # compensating discontinuity that makes the total field continuous.
    #
    # n-face grazing (φ' = α) must additionally MIRROR the geometry about the
    # wedge bisector — (φ, φ') → (α − φ, 0) — so the collapsed problem is
    # measured from the grazed face. Snapping φ' → 0 alone evaluated o-face
    # geometry with an n-face-grazing source, an O(1) error in D_h at exact
    # grazing (the mirrored value matches the φ' → α⁻ limit to machine
    # precision). The third return value reports the mirror so callers can
    # swap face-specific quantities (Lro ↔ Lrn, face materials).
    phip_abs_primal = abs(_primal_value(phip))
    phip_n_abs_primal = abs(_primal_value(alpha - phip))
    if min(phip_abs_primal, phip_n_abs_primal) <= DEFAULT_TRANSITION_TOL
        near_n = phip_n_abs_primal < phip_abs_primal
        if !near_n && phip_abs_primal <= DEFAULT_TRANSITION_TOL
            # wrap_angle(α, α) = 0 aliases EXACT n-face grazing onto the o-face;
            # disambiguate only the exact raw seam. A tolerance here would map
            # α+δ to the n-face while the periodic input δ maps to the o-face.
            near_n = _primal_iszero(ang.phip - alpha)
        end
        if near_n
            # At the exact raw α seam, wrapping aliases `phip` to zero. Recover
            # the n-face offset from the unwrapped input; for a nearby interior
            # point `alpha - phip` is the same quantity.
            phip_from_n = phip_abs_primal <= DEFAULT_TRANSITION_TOL &&
                          _primal_iszero(ang.phip - alpha) ?
                          alpha - ang.phip : alpha - phip
            return (alpha - phi, phip_from_n, true)
        end
        return (phi, phip, false)
    end
    return (phi, phip, false)
end

"""
    pec_wedge_prefactor(k, n)

Common amplitude prefactor C(k,n) = -exp(-iπ/4) / (2n√(2πk)).
"""
function pec_wedge_prefactor(k::Number, n::Real)
    -exp(-im * π/4) / (2 * n * sqrt(2π) * safe_sqrt(_kp_widen(_validate_wavenumber(k))))
end

# The transition and its prefactor use at least binary64 precision. If
# k and L are both binary32, widening only after their product can leave
# very few significant bits even when the final argument is normal.
@inline _kp_widen(x) = convert(promote_type(typeof(x), Float64), x)
@inline _kp_transition_scale(k, L) = _kp_widen(k) * L

"""
    _cot_F_regularized(psi, a, k, L)

Compute cot(ψ)·F(kLa), regularized at shadow boundaries where
cot(ψ) → ±∞ and a → 0 simultaneously.

At shadow/reflection boundaries the cotangent pole in ψ_j coincides
with the zero of the distance parameter a_j.  For finite `L`, the product
cot(ψ)·F(X) has finite one-sided limits, but the naïve `cot(ψ) * F(X)`
overflows in IEEE 754 arithmetic.  In the separate `L = Inf` limit,
`F -> 1` and an exact cotangent pole is divergent, so it is rejected.
This helper reformulates the finite-distance computation by
factoring out the cancellation:

    cot(ψ)·F(X) = cos(ψ) · [√(πX)/sin(ψ)] · e^{+iπ/4} · erfcx(z)

where the bracketed ratio √X/sin(ψ) → n·√(2kL) at the boundary.
The optional `scale` is applied before large intermediate products; public
wedge coefficients use it for the common PEC prefactor.
"""
function _cot_F_regularized(
    psi::Real,
    a::Real,
    k::Number,
    L::Number;
    n::Real = 1.0,
    detuning::Real = 0.0,
    negative_side::Bool = _primal_value(detuning) < 0,
    transition_threshold::Real = _kp_transition_threshold(psi, a),
    scale::Number = 1.0,
)
    T = promote_type(Float64, typeof(float(real(psi))), typeof(float(real(a))),
                     typeof(float(real(k))), typeof(float(real(L))))
    CT = Complex{T}
    high = abs(_primal_value(psi)) > 5π/2 || _primal_value(n)<=0.5
    # Ordinary Float32 phases and reduced Float64 phases need separate
    # evaluation types throughout the regularization and its fallback.
    if high
        return _cot_F_at_phase(Val(true), detuning + zero(T), psi, a, k, L,
            n, detuning, negative_side, transition_threshold, scale, CT)
    end
    return _cot_F_at_phase(Val(false), psi, psi, a, k, L,
        n, detuning, negative_side, transition_threshold, scale, CT)
end

function _cot_F_at_phase(::Val{high}, phase, psi, a, k, L, n, detuning,
                         negative_side, transition_threshold, scale, ::Type{CT}) where {high,CT}
    near_transition = _kp_near_transition(phase, a, transition_threshold)

    if isinf(L)
        # Exact infinite-distance (far-field) limit: F(kLa) -> 1, so
        # cot(ψ)·F -> cot(ψ). The AND gate identifies the neighborhood that
        # needs local detuning arithmetic; an exact coincident-pole sample is a
        # genuine divergent cotangent pole and must be rejected. The gate must be
        # AND because a is
        # QUADRATIC in the angular detuning while sin ψ ≈ Δψ is linear. In ψ-space
        # a ≈ 2n²(Δψ)², so |a| ≤ √eps alone spans |Δψ| ≲ 8.6e-5/n rad; the same
        # window expressed in azimuthal (φ) space has a ≈ (δφ)²/2, so |a| ≤ √eps
        # spans a half-width |δφ| ≲ √(2√eps) ≈ 1.73e-4 rad. Either way |a| ≤ √eps
        # covers an annulus around every GO boundary over which cot(ψ) is finite and
        # exactly representable. Gating on |a| alone (OR) wrongly zeroed that whole
        # annulus, dropping the dominant O(10³–10⁴) cot term and creating a
        # discontinuity. Nonzero samples inside the AND gate remain physical and
        # are evaluated from their exact local detuning.
        if near_transition
            _primal_iszero(detuning) && throw(DomainError(
                (psi, a, L),
                "infinite-distance transition is at a divergent cotangent pole",
            ))
            # At a nonzero offset from the nearest pole, cot(psi) equals
            # cot(detuning). The local form avoids subtracting nearly equal
            # O(π) angles and must not be replaced by the exact-pole midpoint.
            return scale * CT(cot(high ? phase : detuning))
        end
        return scale * CT(cot(phase))
    end

    # At a paired pole, a = 2sin²(nd) and cot(ψ) = cot(d). Evaluating
    # them from separately rounded angles leaves an O(eps/d²) term in
    # the angular derivative. Cancel the zero against the pole before
    # differentiation over the local interval already used for high images.
    paired = _passive_supported_type(detuning) && _passive_supported_type(k) &&
             _passive_supported_type(L) && 0 < abs(_primal_value(detuning)) <= 0.25 &&
             abs(_primal_value(a)) <= 0.25
    positive_real = k isa Real && L isa Real &&
                    _primal_value(k) > 0 && _primal_value(L) > 0
    if near_transition || (paired && (positive_real || _number_isfinite(_kp_transition_scale(k, L))))
        # Cancel sin(detuning) analytically. An artificial nonzero offset has
        # transition coordinate proportional to sqrt(kL), so it cannot stand
        # for the exact boundary across frequency and distance scales. Keeping
        # detuning live also preserves the one-sided angular derivatives.
        root_kL = if positive_real
            k_eval, L_eval, unit = promote(float(k), float(L), 1.0)
            _scaled_sqrt_product(k_eval, L_eval, unit)
        else
            product = _kp_transition_scale(k, L)
            _number_isfinite(product) || throw(DomainError(product,
                "non-finite transition scale k*L"))
            safe_sqrt(product)
        end
        # Widen the arithmetic, retaining the sign and any derivatives of
        # the original angular difference. No artificial shift at zero.
        d = high ? phase : detuning + 0.0
        side = negative_side ? -one(d) : one(d)
        local_root = root_kL * (side * sin(n * d))
        if paired && !near_transition && positive_real
            r = sqrt(2.0) * local_root
            if 0 <= _primal_value(r) <= 1
                if r isa Float64
                    geometry = n * cos(d) * _sin_over_argument(n*d) / _sin_over_argument(d)
                    value = (side * sqrt(2.0) * geometry * _real_transition_ratio(r)) *
                            (scale * root_kL)
                    _number_isfinite(value) && return value
                end
                # Dual roots use the analytic erfcx form below, including
                # for derivative orders above the polynomial degree.
            elseif _primal_value(r) > 1
                arg = r * r
                if _number_isfinite(arg)
                    value = (scale * cot(d)) * F_utd(arg)
                    _number_isfinite(value) && return value
                end
            end
        end
        if _passive_supported_type(local_root) &&
           _primal_value(abs(local_root)) >= sqrt(PASSIVE_LARGE_RADIUS / 2)
            # Away from the transition in scaled coordinates, use the same
            # differentiated asymptotic series as the ordinary terms. If its
            # squared argument overflows, F(+Inf)=1 is the representable limit.
            local_argument = 2 * local_root^2
            if local_argument isa Real ||
               (_number_isfinite(local_argument) &&
                is_passive_transition_argument(local_argument))
                return (scale * cot(d)) * F_utd(local_argument)
            end
        end
        z = (1 + im) * local_root
        scaled_erfcx = try
            erfcx(z)
        catch err
            err isa MethodError || rethrow()
            throw(ArgumentError("wedge transition product does not support " *
                "erfcx argument $(typeof(z))"))
        end
        geometry = n * cos(d) * _sin_over_argument(n * d) / _sin_over_argument(d)
        # Apply the coefficient prefactor before a large transition amplitude:
        # the final boundary coefficient can fit even when cot(psi)*F does not.
        value = (side * sqrt(π) * (1 + im) * geometry * scaled_erfcx) *
                (scale * root_kL)
        _number_isfinite(value) || throw(DomainError((psi, a, k, L),
            "cotangent-transition product is non-finite"))
        return value
    end

    # For a narrow wedge the square can be subnormal or even zero in
    # the input precision although its square root remains resolvable.
    a_eval = high ? 2sin(n*phase)^2 : a
    angular_eval = phase
    sin_eval = sin(angular_eval)

    # On an ordinary (non-pole) term with a finite positive real transition
    # distance, a positive real or passive complex wavenumber keeps X=kLa on
    # the verified passive sheet. Route both through F_utd so the AD
    # extension can stabilize large real arguments. Complex L and active/nonpassive k deliberately retain
    # the package's general analytic-continuation path below.
    if L isa Real &&
       isfinite(_primal_value(L)) && _primal_value(L) > zero(_primal_value(L)) &&
       is_passive_transition_argument(k)
        X = _kp_transition_scale(k, L) * a_eval
        # Subnormal products can lose significant digits (or become zero)
        # while sqrt(kLa) is representable. Keep the scaled-product path there.
        if _number_isfinite(X) && _passive_supported_type(X) &&
           _primal_value(abs(X)) >= floatmin(_passive_base_type(X)) &&
           is_passive_transition_argument(X)
            passive_value = scale * (cot(angular_eval) * F_utd(X))
            _number_isfinite(passive_value) && return passive_value
        end
    end

    sqrtX = if k isa Real && L isa Real &&
               _primal_value(k) > zero(_primal_value(k)) &&
               _primal_value(L) > zero(_primal_value(L)) &&
               _primal_value(a_eval) >= zero(_primal_value(a_eval))
        k_eval, L_eval, a_scaled = promote(float(k), float(L), float(a_eval))
        value = _scaled_sqrt_product(k_eval, L_eval, a_scaled)
        # A positive-real overflow is the finite-distance representation of the
        # GTD limit F(X)->1.
        isinf(_primal_value(value)) && return scale * CT(cot(angular_eval))
        value
    else
        X = _kp_transition_scale(k, L) * a_eval
        _number_isfinite(X) || throw(DomainError(X, "non-finite transition argument k*L*a"))
        safe_sqrt(X)
    end

    if !_number_isfinite(sqrtX)
        if k isa Real && L isa Real &&
           _primal_value(k) > zero(_primal_value(k)) &&
           _primal_value(L) > zero(_primal_value(L)) &&
           _primal_value(a_eval) > zero(_primal_value(a_eval))
            return scale * CT(cot(angular_eval))
        end
        throw(DomainError(sqrtX, "non-finite square root of transition argument k*L*a"))
    end

    if sqrtX isa Real && _passive_supported_type(sqrtX) &&
       _primal_value(sqrtX) >= sqrt(PASSIVE_LARGE_RADIUS)
        return (scale * cot(angular_eval)) * F_utd(sqrtX^2)
    end

    # Numerically stable form:
    # cot(ψ)F(X) = cos(ψ) * [√(πX)/sin(ψ)] * e^{+iπ/4} * erfcx(e^{+iπ/4}√X)
    # This avoids overflow/underflow from multiplying cot(ψ) and F(X) separately.
    z = exp(+im * π/4) * sqrtX
    ratio = (scale * sqrtX) * (sqrt(π) / sin_eval)
    scaled_erfcx = try
        erfcx(z)
    catch err
        err isa MethodError || rethrow()
        throw(ArgumentError(
            "wedge transition product does not support square-root argument " *
            "$(typeof(sqrtX)): " *
            "erfcx is unavailable for $(typeof(z))",
        ))
    end
    v = cos(angular_eval) * exp(+im * π/4) * scaled_erfcx * ratio
    if _number_isfinite(v)
        return v
    end

    # Fallback: direct form away from exact transition.
    fallback_argument = sqrtX * sqrtX
    vd = scale * (cot(angular_eval) * F_utd(fallback_argument))
    if _number_isfinite(vd)
        return vd
    end

    throw(DomainError((psi, a, k, L), "cotangent-transition product is non-finite"))
end

# A reduced image can require wider arithmetic than the original
# azimuths. Evaluate each distance together with its signed detuning so
# an ordinary Float32 ray never has to box four mixed-width distances.
@inline _pec_four_terms(phi, phip, n) = kp_four_terms(phi, phip, n)
@inline _pec_four_terms(phi::Float32, phip::Float32, n::Float32) =
    _kp_four_terms((_, _, _) -> nothing, phi, phip, n)

@inline _kp_term_distance(terms, j, n) =
    terms.aj[j] === nothing ? kp_aj(terms.beta[j], terms.Nj[j], n) : terms.aj[j]

@inline function _pec_kp_term(j, terms, n, k, L, C, phi, phip)
    a = _kp_term_distance(terms, j, n)
    # At a fixed half-plane both images have a=2sin²(2d), but only
    # one has a pole. The other has cot(π/2-d)=tan(d). Form it from
    # the same side of the pole, using this image's own L. Otherwise
    # the derivative of √a can give the wrong one-sided curvature.
    if _primal_value(n) == 2 && _scalar_exact_zero(n - 2) && !isinf(L) &&
       abs(_primal_value(a)) <= _kp_transition_threshold(terms.psi[j], a) &&
       abs(sin(_primal_value(terms.psi[j]))) > 0.5
        partner = isodd(j) ? j + 1 : j - 1
        d = _kp_ray_detuning(partner, terms, n, phi, phip)
        if abs(_primal_value(d)) <= 0.25
            return _cot_F_regularized(d, 2sin(2d)^2, k, L;
                n=n, detuning=d, scale=C*tan(d)^2)
        end
    end
    detuning = _kp_ray_detuning(j, terms, n, phi, phip)
    psi, N = terms.psi[j], terms.Nj[j]
    if _primal_value(psi) isa Float32 && !_kp_reduce_image(N, n)
        # Away from a pole, rounding φ ± φ′, ψ and a independently can
        # dominate the soft field when the image pairs nearly cancel.
        # Keep the represented opening ratio, image and native pole tests.
        threshold = _kp_transition_threshold(psi, a)
        if !_kp_near_transition(psi, a, threshold)
            beta = _kp_widen(phi) + (j <= 2 ? -_kp_widen(phip) : _kp_widen(phip))
            nw = _kp_widen(n)
            aw = kp_aj(beta, N, nw)
            psiw = cotangent_arg(beta, _kp_term_sign_pm(j), nw)
            # The native pole decision is final. Select between equivalent
            # paired and ordinary formulas using the same wider distance.
            return _cot_F_regularized(psiw, aw, k, L;
                n=nw, detuning=_kp_widen(detuning), scale=C,
                transition_threshold=0.0)
        end
    end
    return _cot_F_regularized(psi, a, k, L; n=n, detuning=detuning, scale=C)
end

# Sum each image pair before subtraction so identical incident and
# reflected pairs cancel exactly at face contact.
@inline function _pec_kp_pairs(phi, phip, n, k, Li, Lro, Lrn)
    terms = _pec_four_terms(phi, phip, n)
    C = pec_wedge_prefactor(k, n)

    c1 = _pec_kp_term(1, terms, n, k, Li, C, phi, phip)
    c2 = _pec_kp_term(2, terms, n, k, Li, C, phi, phip)
    c3 = _pec_kp_term(3, terms, n, k, Lrn, C, phi, phip)
    c4 = _pec_kp_term(4, terms, n, k, Lro, C, phi, phip)
    return c1 + c2, c3 + c4
end

"""
    pec_wedge_DsDh(wedge, ang, k, L; convention=EXP_IWT) -> (Ds, Dh)

Compute the soft and hard scalar UTD diffraction coefficients for a
PEC wedge using the Kouyoumjian–Pathak four-term form.

This is the traditional pairing and remains the comparison baseline.
Near face-grazing incidence the soft coefficient can lose significance;
use the recommended [`wedge_DsDh`](@ref) router for automatic continuation.

# Arguments
- `wedge::Wedge`: wedge geometry
- `ang::RayAngles`: observation and incident azimuths
- `k::Number`: wavenumber (real positive for lossless media)
- `L::Real`: effective distance parameter s·s'/(s+s')

# Returns
- `(Ds, Dh)`: tuple of complex diffraction coefficients
"""
function pec_wedge_DsDh(
    wedge::Wedge,
    ang::RayAngles,
    k::Number,
    L::Number;
    convention::PhasorConvention = EXP_IWT,
)
    convention.sgn == +1 || error("Only exp(+iωt) convention is supported")
    _validate_effective_L(L)

    n = wedge_n(wedge)
    # The mirror flag is irrelevant here: all four terms share one L and the
    # PEC σ-signs are face-symmetric.
    phi, phip, _ = _effective_angles_for_kp(wedge, ang)

    common, refl = _pec_kp_pairs(phi, phip, n, k, L, L, L)
    return _checked_coefficients(common - refl, common + refl)
end

"""
    pec_wedge_DsDh(wedge, ang, k, Li, Lro, Lrn; Rs=-1, Rh=+1, convention=EXP_IWT)

Generalized PEC wedge coefficient with separate transition distances:
- `Li`  for incident-shadow terms (`D1`,`D2`)
- `Lrn` for reflection from face `n` (`D3`)
- `Lro` for reflection from face `o` (`D4`)

For PEC, use `Rs=-1`, `Rh=+1` (soft/hard reflection signs).
"""
function pec_wedge_DsDh(
    wedge::Wedge,
    ang::RayAngles,
    k::Number,
    Li::Real,
    Lro::Real,
    Lrn::Real;
    Rs::Number = -1,
    Rh::Number = +1,
    convention::PhasorConvention = EXP_IWT,
)
    convention.sgn == +1 || error("Only exp(+iωt) convention is supported")
    _validate_effective_L(Li)
    _validate_effective_L(Lro)
    _validate_effective_L(Lrn)
    _validate_finite_number(Rs, "soft reflection coefficient Rs")
    _validate_finite_number(Rh, "hard reflection coefficient Rh")

    n = wedge_n(wedge)
    phi, phip, mirrored = _effective_angles_for_kp(wedge, ang)
    if mirrored
        # The n-face grazing mirror swaps the face roles, so the per-face
        # reflection transition distances swap with them.
        Lro, Lrn = Lrn, Lro
    end

    common, refl = _pec_kp_pairs(phi, phip, n, k, Li, Lro, Lrn)
    Ds = common + Rs * refl
    Dh = common + Rh * refl

    return _checked_coefficients(Ds, Dh)
end
