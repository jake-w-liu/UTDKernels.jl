"""
Face--edge decomposition of the PEC KP coefficient on the midpoint slice.

The formulas in this file are restricted to `phi + phip = wedge.alpha`. They
reuse the package transition function and convention, but form the incident
pair before adding the repeated reflection terms so a small intrinsic residual
is not recovered by subtracting complete soft/hard coefficients.
"""

"""
    FaceEdgeDomainError

Error raised when a requested face--edge decomposition on the midpoint slice
is outside its verified exterior-wedge or nearest-pole branch.
"""
struct FaceEdgeDomainError <: Exception
    message::String
end

Base.showerror(io::IO, error::FaceEdgeDomainError) =
    print(io, "FaceEdgeDomainError: ", error.message)

# Low parts of mathematical pi after the nearest Float32/Float64 value. They
# matter only when `delta` is adjacent to the typed endpoint: `pi_hi-delta`
# then has the same size as the discarded low part. The domain comparison
# still uses the type-local endpoint, so Float32(pi)/Float64(pi) is rejected.
@inline _face_edge_pi_tail(::Type{Float32}) = -8.742277657347586f-8
@inline _face_edge_pi_tail(::Type{Float64}) = 1.2246467991473532e-16
@inline _face_edge_pi_tail(::Type{T}) where {T<:AbstractFloat} = zero(T)

@inline function _face_edge_float_type(value::Real)
    return typeof(float(_primal_value(value)))
end

@inline function _face_edge_pi_parts(value::Real)
    T = _face_edge_float_type(value)
    return T(pi), _face_edge_pi_tail(T)
end


@inline function _face_edge_erfcx(z)
    # BigFloat is an internal recovery workspace, not a public input route.
    _passive_base_type(z) === BigFloat && return _null_wide_faddeeva(im*z)
    try
        return erfcx(z)
    catch error
        error isa MethodError || rethrow()
        throw(ArgumentError(
            "pec_wedge_face_edge does not support $(typeof(real(z))): " *
            "erfcx is unavailable for $(typeof(z))",
        ))
    end
end

@inline function _face_edge_phase(value::Real, pi_hi::Real)
    return cis((zero(value) + pi_hi) / 4)
end

@inline function _face_edge_B(a::Real, k::Real, L::Real, pi_hi::Real)
    a_primal = _primal_value(a)
    a_primal >= zero(a_primal) ||
        throw(DomainError(a, "face-edge transition parameter must be nonnegative"))
    if _face_edge_float_type(a) === BigFloat
        return _transition_work_component((k*L)*a, :F, :real) / sqrt(k)
    end
    phase = _face_edge_phase(a + k + L, pi_hi)
    if _number_contains_ad(a+k+L) && _passive_supported_type(a)
        risk, work = _real_transition_work_parameters((a,k,L), _face_edge_float_type(a))
        if risk
            work <= _SHADOW_MAX_PHASE_WORK_BITS || throw(ArgumentError(
                "scaled transition seeds exceed the bounded wide workspace",
            ))
            C = typeof(complex(a+k+L+zero(Float64)))
            # Recover the original factors before an encoded product can lose
            # a representable physical derivative. This is the same transition
            # representation used by the canonical requested-component owner.
            return _shadow_stable_wide_value(C, work, "scaled face-edge transition") do
                aw,kw,lw = _faddeeva_widen_bigfloat.((a,k,L))
                _transition_work_component(kw*lw*aw, :F, :real) / sqrt(kw)
            end
        end
    end
    sqrt_x = _scaled_sqrt_product(k, L, a)
    if isinf(_primal_value(sqrt_x))
        # F(kLa) -> 1 while B(a)=F(kLa)/sqrt(k).
        return complex(inv(sqrt(k)))
    end
    x = (k * L) * a
    if _number_isfinite(x) && _passive_supported_type(x) &&
       _primal_value(x) >= _REAL_TRANSITION_GAUSSIAN_MINIMUM
        # The real transition owner supplies its stable differentiated
        # Gaussian/asymptotic representation. Repeated erfcx DE differentiation
        # loses the small derivatives at these arguments, especially in Float32.
        # An overflowing encoded product keeps the scaled-root route below.
        return F_utd(x) / sqrt(k)
    end
    root_La = sqrt(L) * sqrt(a)
    value = sqrt(zero(a) + pi_hi) * root_La * phase *
            _face_edge_erfcx(phase * sqrt_x)
    _number_isfinite(value) || throw(DomainError(
        (a, k, L),
        "face-edge scaled transition value is non-finite",
    ))
    return value
end

# erfcx(z+dz)-erfcx(z). The differential recurrence
# E^(m+1)=2z E^m+2m E^(m-1) avoids subtracting nearby function values. The local
# series is used only for |dz|<=1/8 and |z|<=4, where the Taylor coefficients of
# erfcx do not grow, so a precision of p bits needs about p/3 orders. Passive
# values stop after two consecutive terms that cannot change the sum; one term
# alone could vanish near a zero of its derivative. AD values keep every order,
# because a derivative of a term is larger than the term relative to the sum.
@inline function _face_edge_erfcx_difference(z, dz, value)
    dz_primal = abs(_primal_value(abs(dz)))
    z_primal = abs(_primal_value(abs(z)))
    if dz_primal > oftype(dz_primal, 0.125) || z_primal > oftype(z_primal, 4)
        return _face_edge_erfcx(z + dz) - value
    end

    inverse_sqrt_pi = inv(sqrt(zero(real(z)) + _face_edge_pi_parts(real(z))[1]))
    previous = value
    derivative = 2z * value - 2inverse_sqrt_pi
    power = dz
    factorial = one(real(z))
    difference = derivative * power
    bits = precision(_face_edge_float_type(real(z)))
    # At a zero-valued increment, the finite nilpotent expansion must retain
    # every stored AD order; ordinary nonzero increments need the bits above.
    last_order = iszero(dz_primal) ? max(8, _shadow_ad_depth(dz)) : 2 + bits ÷ 3
    passive = !_number_contains_ad(z + dz + value)
    negligible = ldexp(one(dz_primal), -bits - 2)
    previous_negligible = false
    for order in 2:last_order
        next_derivative = 2z * derivative + 2(order - 1) * previous
        previous = derivative
        derivative = next_derivative
        power *= dz
        factorial *= order
        term = derivative * power / factorial
        difference += term
        if passive
            term_negligible = abs(term) <= negligible * abs(difference)
            term_negligible && previous_negligible && break
            previous_negligible = term_negligible
        end
    end
    return difference
end

# Stable B(a1)-B(a0). At small transition arguments it differences the analytic
# y*erfcx(c*sqrt(kL)*y) form in y=sqrt(a), which removes the singular real-axis
# F derivatives at x=0. At moderate and large x it uses the exact divided
# differences of the Gaussian rational rule and of the inverse-power series.
function _face_edge_B_difference(
    a0::Real,
    a1::Real,
    delta_a::Real,
    k::Real,
    L::Real,
    b0,
    pi_hi::Real,
)
    if _face_edge_float_type(a0) === BigFloat
        x0, dx = (k*L)*a0, (k*L)*delta_a
        return (_transition_work_component(x0+dx, :F, :real) -
                _transition_work_component(x0, :F, :real)) / sqrt(k)
    end
    a0_primal = _primal_value(a0)
    if iszero(a0_primal)
        return _face_edge_B(a1, k, L, pi_hi) - b0
    end

    x0 = (k * L) * a0
    delta_x = (k * L) * delta_a
    x1 = x0 + delta_x
    if _passive_supported_type(x0) && _real_transition_difference_supported(
        _primal_value(x0), _primal_value(x1),
    )
        return _real_transition_scaled_difference(x0, delta_x, k)
    end

    if min(_primal_value(x0), _primal_value(x1)) >= MIN_F_PRIME_ASYMPTOTIC_THRESHOLD
        # k*L*a overflowed although the difference may still be representable.
        # Subtracting the two rounded values near 1 would only leave noise, and
        # the inverse arguments and the ratio delta_a/a1 need no such product.
        inverse_left = (inv(a0 + zero(Float64)) / k) / L
        inverse_right = (inv(a1 + zero(Float64)) / k) / L
        total = _real_transition_inverse_power_sum(inverse_left, inverse_right)
        return -total * (inverse_left * (delta_a / a1)) / sqrt(k)
    end

    sqrt_x0 = _scaled_sqrt_product(k, L, a0)
    if _primal_value(sqrt_x0) <= oftype(_primal_value(sqrt_x0), 4)
        y0 = sqrt(a0)
        y1 = sqrt(a1)
        delta_y = delta_a / (y0 + y1)
        relative_y = delta_y / y0
        phase = _face_edge_phase(a0 + k + L, pi_hi)
        z0 = phase * sqrt_x0
        delta_z = z0 * relative_y
        # A longer step gains nothing here: the two products would cancel down
        # to y1*erfcx(z1), which the shared transition owner evaluates directly.
        if abs(_primal_value(abs(delta_z))) <= 0.125
            e0 = _face_edge_erfcx(z0)
            delta_e = _face_edge_erfcx_difference(z0, delta_z, e0)
            difference = sqrt(zero(a0) + pi_hi) * sqrt(L) * phase *
                         (delta_y * e0 + y1 * delta_e)
            _number_isfinite(difference) && return difference
        end
    end

    return _face_edge_B(a1, k, L, pi_hi) - b0
end

# Q(t)=sin(t)cot(t/n)=n*(sin(t)/t)*(u*cot(u)) with u=t/n, written as a series in
# t^2 for |t|<=1/4. The coefficient of u^(2j) in u*cot(u) follows from the Riccati
# equation u*c'=c-c^2-u^2. The poles at u=+-pi make it decay like (1/4pi)^(2j), so
# ten orders reach a truncation near 1e-23 relative to the leading difference.
const _FACE_EDGE_Q_RADIUS = 0.25
const _FACE_EDGE_Q_ORDER = 10
const _FACE_EDGE_Q_RATIONALS = let
    order = _FACE_EDGE_Q_ORDER
    sine = [big(-1)^i // factorial(big(2i + 1)) for i in 0:order]
    cotangent = Vector{Rational{BigInt}}(undef, order + 1)
    cotangent[1] = 1 // 1
    for j in 1:order
        products = sum(cotangent[i + 1] * cotangent[j - i + 1] for i in 1:(j - 1); init=0 // big(1))
        cotangent[j + 1] = -(products + (j == 1 ? 1 : 0)) / (2j + 1)
    end
    # These denominators fit Int128, which keeps the constants plain bits.
    (Tuple(Rational{Int128}.(sine)), Tuple(Rational{Int128}.(cotangent)))
end
const _FACE_EDGE_Q_FLOATS = map(
    table -> map(r -> Float64(big(r.num) / big(r.den)), table),
    _FACE_EDGE_Q_RATIONALS,
)

# The wide workspace needs exact coefficients; rounding them to Float64 would
# limit it to the very accuracy that it exists to exceed.
@inline function _face_edge_Q_tables(n::Real)
    _face_edge_float_type(n) === BigFloat || return _FACE_EDGE_Q_FLOATS
    return map(
        table -> map(r -> BigFloat(r.num) / BigFloat(r.den), table),
        _FACE_EDGE_Q_RATIONALS,
    )
end

# The coefficient of t^(2m) in Q(t).
@inline function _face_edge_Q_coefficient(m::Int, n::Real, inverse_n2::Real, tables)
    sine, cotangent = tables
    power = one(inverse_n2)
    total = sine[m + 1] * power
    for j in 1:m
        power *= inverse_n2
        total += sine[m - j + 1] * cotangent[j + 1] * power
    end
    return n * total
end

@inline function _face_edge_Q(value::Real, n::Real)
    primal = abs(_primal_value(value))
    if primal <= oftype(primal, _FACE_EDGE_Q_RADIUS)
        inverse_n2 = inv(n * n)
        tables = _face_edge_Q_tables(n)
        square = value * value
        total = zero(square * n)
        for m in _FACE_EDGE_Q_ORDER:-1:1
            total = square * (_face_edge_Q_coefficient(m, n, inverse_n2, tables) + total)
        end
        return n + total
    end
    return sin(value) * cot(value / n)
end

# Q(t0)-Q(t1). Beyond the series radius the caller guarantees t0<=t1/2, or the
# values are far enough apart that direct subtraction costs at most about 60 eps.
@inline function _face_edge_Q_difference(
    t0::Real,
    t1::Real,
    delta_t::Real,
    n::Real,
)
    largest = max(abs(_primal_value(t0)), abs(_primal_value(t1)))
    if largest <= oftype(largest, _FACE_EDGE_Q_RADIUS)
        inverse_n2 = inv(n * n)
        tables = _face_edge_Q_tables(n)
        p0 = t0 * t0
        p1 = t1 * t1
        # (p1^m-p0^m)/(p1-p0) by h_1=1 and h_m=p1*h_(m-1)+p0^(m-1).
        h = one(p0)
        p0_power = one(p0)
        divided = _face_edge_Q_coefficient(1, n, inverse_n2, tables) * h
        for m in 2:_FACE_EDGE_Q_ORDER
            p0_power *= p0
            h = p1 * h + p0_power
            divided += _face_edge_Q_coefficient(m, n, inverse_n2, tables) * h
        end
        # `t1` may be much larger than `delta_t`; subtracting its rounded square
        # would discard the defect carried separately by `delta_t`.
        return (-delta_t * (t0 + t1)) * divided
    end
    return _face_edge_Q(t0, n) - _face_edge_Q(t1, n)
end

function _face_edge_endpoint_incident(
    n::Real,
    eta::Real,
    q::Real,
    k::Real,
    L::Real,
    pi_hi::Real,
)
    t0 = q / 2
    t1 = t0 + eta
    # Both endpoint angles are nonnegative in this branch. Keep the signed
    # sine coordinate rather than differentiating sqrt(sin(t0)^2), and form
    # the root increment directly: the equivalent ratio by sin(t0) creates
    # spurious large derivative terms as q approaches zero.
    root_scale = _scaled_sqrt_product(k, L, one(t0))
    root_two = sqrt(2one(t0))
    sqrt_x0 = root_scale * (root_two * sin(t0))
    phase = _face_edge_phase(n + eta + q + k + L, pi_hi)
    z0 = phase * sqrt_x0
    sin_difference = 2cos(t0 + eta / 2) * sin(eta / 2)
    delta_sqrt_x = root_scale * (root_two * sin_difference)
    e0 = _face_edge_erfcx(z0)
    delta_e = _face_edge_erfcx_difference(z0, phase * delta_sqrt_x, e0)
    q1 = _face_edge_Q(t1, n)
    q_difference = _face_edge_Q_difference(t0, t1, eta, n)
    incident = sqrt(2 * (zero(n) + pi_hi)) * sqrt(L) * phase *
               (q_difference * e0 - q1 * delta_e)
    _number_isfinite(incident) || throw(DomainError(
        (eta, q, k, L),
        "endpoint-adjacent incident pair is non-finite",
    ))
    return incident
end

# The flat-boundary face has an analytic one-sided coordinate in eta.
# Keeping it linear avoids losing its live germ through sqrt(eta^2).
function _face_edge_flat_face_germ(n::Real, eta::Real, k::Real, L::Real, pi_hi::Real)
    _, work = _real_transition_work_parameters((n, eta, k, L))
    work <= _SHADOW_MAX_PHASE_WORK_BITS || throw(ArgumentError(
        "face-transition seeds exceed the bounded wide workspace",
    ))
    C = typeof(_face_edge_phase(n, pi_hi))
    return _shadow_stable_wide_value(C, work, "flat-boundary face transition") do
        nw, ew, kw, lw = _faddeeva_widen_bigfloat.((n, eta, k, L))
        half_eta = ew / 2
        local_angle = half_eta / nw
        phase = _face_edge_phase(nw, BigFloat(pi_hi))
        sqrt_x = sqrt(kw) * (sqrt(2one(ew)) * sin(half_eta)) * sqrt(lw)
        geometry_factor = cos(local_angle) * _sin_over_argument(half_eta) /
                          _sin_over_argument(local_angle)
        z = phase * sqrt_x
        # z has zero scalar value here. Reuse the canonical erfcx differential
        # recurrence for its finite nilpotent series, rather than a new backend.
        scaled_erfc = one(z) + _face_edge_erfcx_difference(zero(z), z, one(z))
        sqrt(lw) * geometry_factor * scaled_erfc
    end
end

@inline function _face_edge_face(n::Real, eta::Real, k::Real, L::Real, pi_hi::Real)
    if _scalar_exact_zero(eta)
        if _passive_supported_type(L) && _number_contains_ad(L)
            risk, _ = _real_transition_work_parameters((L,), _face_edge_float_type(L))
            risk && return _face_edge_flat_face_germ(n, eta, k, L, pi_hi)
        end
        return complex(sqrt(L))
    end
    _primal_iszero(eta) && return _face_edge_flat_face_germ(n, eta, k, L, pi_hi)
    if _passive_supported_type(n) && _number_contains_ad(n+eta+k+L)
        risk, work = _real_transition_work_parameters((n,eta,k,L), _face_edge_float_type(n))
        if risk
            work <= _SHADOW_MAX_PHASE_WORK_BITS || throw(ArgumentError(
                "face-transition seeds exceed the bounded wide workspace",
            ))
            C = typeof(_face_edge_phase(n+eta+k+L, pi_hi))
            return _shadow_stable_wide_value(C, work, "face-transition component") do
                nw, ew, kw, lw = _faddeeva_widen_bigfloat.((n,eta,k,L))
                _face_edge_face(nw, ew, kw, lw, BigFloat(pi_hi))
            end
        end
    end
    half_eta = eta / 2
    local_angle = half_eta / n
    # eta is nonnegative in the exterior-wedge branch. Its signed sine is the
    # analytic coordinate for AD even when the nonzero angle is very small.
    root_scale = _scaled_sqrt_product(k, L, one(eta))
    sqrt_x = root_scale * (sqrt(2one(eta)) * sin(half_eta))
    phase = _face_edge_phase(n + eta + k + L, pi_hi)
    geometry_factor = cos(local_angle) * _sin_over_argument(half_eta) /
                      _sin_over_argument(local_angle)

    if isinf(_primal_value(sqrt_x))
        # Equivalent raw reflection-pair form with F=1.
        return -conj(phase) * cot(-local_angle) /
               (n * sqrt(2 * (zero(n) + pi_hi)) * sqrt(k))
    end

    x = (k*L)*(2sin(half_eta)^2)
    face = if _number_isfinite(x) &&
              (_passive_supported_type(x) || _face_edge_float_type(x) === BigFloat) &&
              _primal_value(x) >= _REAL_TRANSITION_GAUSSIAN_MINIMUM
        # Cancel sqrt(L) analytically before differentiation. Leaving it in
        # sqrt(L)/sqrt(x) would introduce another artificial cancellation.
        factor = geometry_factor /
                 (sqrt(zero(n)+pi_hi)*sqrt(k)*(sqrt(2one(eta))*sin(half_eta)))
        f = _face_edge_float_type(x) === BigFloat ?
            _transition_work_component(x, :F, :real) : F_utd(x)
        convert(typeof(phase), factor*conj(phase)*f)
    else
        sqrt(L)*geometry_factor*_face_edge_erfcx(phase*sqrt_x)
    end
    _number_isfinite(face) || throw(DomainError(
        (n, eta, k, L),
        "face-transition component is non-finite",
    ))
    return face
end

function _face_edge_incident(
    n::Real,
    epsilon::Real,
    delta::Real,
    eta::Real,
    q::Real,
    k::Real,
    L::Real,
    pi_hi::Real,
)
    if _scalar_exact_zero(epsilon)
        phase = _face_edge_phase(n + delta + k + L, pi_hi)
        return zero(phase)
    end

    if _passive_supported_type(n) && _number_contains_ad(n+epsilon+delta+eta+q+k+L)
        values = (n,epsilon,delta,eta,q,k,L)
        risk, work = _real_transition_work_parameters(values, _face_edge_float_type(n))
        if risk
            work <= _SHADOW_MAX_PHASE_WORK_BITS || throw(ArgumentError(
                "intrinsic edge seeds exceed the bounded wide workspace",
            ))
            C = typeof(_face_edge_phase(n+delta+k+L, pi_hi))
            return _shadow_stable_wide_value(C, work, "intrinsic edge component") do
                wide = map(_faddeeva_widen_bigfloat, values)
                _face_edge_incident(wide..., BigFloat(pi_hi))
            end
        end
    end

    phase = _face_edge_phase(n + delta + k + L, pi_hi)
    scale = -conj(phase) / (2n * sqrt(2 * (zero(n) + pi_hi)))
    if iszero(_primal_value(delta))
        # cot(pi/(2n)) = tan(pi*(n-1)/(2n)). Use the separately retained
        # defect `eta` so near-coplanar seams do not subtract angles near pi/2.
        cotangent = tan(eta / (2n))
        # cot(psi1)+cot(psi2) = 2cot(pi/(2n)) / (1-(sin(delta/(2n))/sin(pi/(2n)))^2).
        # A live zero difference keeps its even derivatives through this factor
        # and the transition argument. The factor is exactly one in value.
        opening = one(n) - (sin(delta / (2n)) / cos(eta / (2n)))^2
        incident = 2cotangent * _face_edge_B(2cos(delta / 2)^2, k, L, pi_hi) / opening
        # The transition backend may use a wider workspace. Round only the
        # completed coefficient, preserving the promoted value and AD type.
        edge = convert(typeof(phase), scale * incident)
        _number_isfinite(edge) || throw(DomainError(
            (n, delta, k, L),
            "symmetric intrinsic edge component is non-finite",
        ))
        return edge
    end

    t0 = q / 2
    t1 = t0 + eta
    a0 = 2sin(t0)^2
    a1 = 2sin(t1)^2
    sqrt_x1 = _scaled_sqrt_product(k, L, a1)
    # At a small transition argument the two terms cot(u)*B(a) nearly cancel, and
    # the rearrangement below loses about 1/t^2 relative to their smooth difference.
    # Its derivatives also pair 1/t0 terms when t0<<t1, which cancel to noise in
    # second derivatives even at large x1 when x0 is small. Evaluate the regularized
    # products as one difference there. Elsewhere the general compensated
    # incident-pair identity is better conditioned.
    t0_primal = _primal_value(t0)
    t1_primal = _primal_value(t1)
    root_x1 = _primal_value(sqrt_x1)
    local_endpoint = (t1_primal <= 0.01 && root_x1 <= 4) ||
                     (root_x1 <= 2 && (t1_primal <= _FACE_EDGE_Q_RADIUS || t0_primal <= t1_primal / 2)) ||
                     (t0_primal <= t1_primal / 1024 && _primal_value(_scaled_sqrt_product(k, L, a0)) <= 2)
    incident = if local_endpoint
        _face_edge_endpoint_incident(n, eta, q, k, L, pi_hi)
    else
        u0 = t0 / n
        u1 = t1 / n
        delta_a = 2sin(eta) * sin(eta + q)
        b0 = _face_edge_B(a0, k, L, pi_hi)
        delta_b = _face_edge_B_difference(a0, a1, delta_a, k, L, b0, pi_hi)
        cotangent_sum = sin(eta / n) / (sin(u0) * sin(u1))
        cotangent_sum * b0 - cot(u1) * delta_b
    end
    # Keep cancellation-sensitive work wide until the physical component is
    # complete, then restore the promoted scalar and every AD coefficient.
    edge = convert(typeof(phase), scale * incident)
    _number_isfinite(edge) || throw(DomainError(
        (n, delta, k, L),
        "intrinsic edge component is non-finite",
    ))
    return edge
end

@inline function _face_edge_validate_numeric(delta::Real, k::Real, L::Real, pi_hi::Real)
    delta_primal = _primal_value(delta)
    pi_primal = _primal_value(pi_hi)
    (isfinite(delta_primal) && zero(delta_primal) <= delta_primal < pi_primal) ||
        throw(FaceEdgeDomainError("delta must satisfy 0 <= delta < pi"))
    _validate_wavenumber(k)
    L_primal = _primal_value(L)
    (isfinite(L_primal) && L_primal > zero(L_primal)) ||
        throw(DomainError(L, "face-edge distance L must be finite and positive"))
    return nothing
end

@inline function _face_edge_validate_public_type(alpha::Real)
    _face_edge_float_type(alpha) === BigFloat && throw(ArgumentError(
        "pec_wedge_face_edge does not support public BigFloat inputs",
    ))
    return nothing
end

function _face_edge_parameters(
    wedge::Wedge,
    delta::Real,
    k::Real,
    L::Real,
)
    alpha, delta_value, k_value, L_value = promote(
        float(wedge.alpha), float(delta), float(k), float(L),
    )
    pi_hi, pi_lo = _face_edge_pi_parts(alpha)
    alpha_primal = _primal_value(alpha)
    alpha_primal >= pi_hi || throw(FaceEdgeDomainError(
        "face-edge decomposition requires pi <= wedge.alpha <= 2pi",
    ))
    _face_edge_validate_numeric(delta_value, k_value, L_value, pi_hi)
    typed_pi = zero(alpha) + pi_hi
    n = alpha / typed_pi
    # With no separate precision carrier, the stored wedge angle is the
    # authority. Sterbenz subtraction preserves every representable bit of its
    # angular defect and makes the branch test exactly `delta > alpha-pi`.
    eta = alpha - typed_pi
    epsilon = eta / typed_pi
    if !iszero(_primal_value(delta_value)) &&
       _primal_value(delta_value) <= _primal_value(eta)
        throw(FaceEdgeDomainError(
            "for delta > 0, the verified nearest-pole branch requires " *
            "delta > wedge.alpha - pi",
        ))
    end
    q = ((zero(delta_value) + pi_hi) - delta_value) + (zero(delta_value) + pi_lo)
    _face_edge_validate_public_type(alpha)
    return n, epsilon, delta_value, eta, q, k_value, L_value, pi_hi
end

function _face_edge_parameters(
    wedge::Wedge,
    delta::Real,
    k::Real,
    L::Real,
    epsilon::Real,
)
    alpha, delta_value, k_value, L_value, epsilon_value = promote(
        float(wedge.alpha), float(delta), float(k), float(L), float(epsilon),
    )
    pi_hi, pi_lo = _face_edge_pi_parts(alpha)
    alpha_primal = _primal_value(alpha)
    alpha_primal >= pi_hi || throw(FaceEdgeDomainError(
        "face-edge decomposition requires pi <= wedge.alpha <= 2pi",
    ))
    _face_edge_validate_numeric(delta_value, k_value, L_value, pi_hi)
    epsilon_primal = _primal_value(epsilon_value)
    (isfinite(epsilon_primal) && epsilon_primal >= zero(epsilon_primal)) ||
        throw(FaceEdgeDomainError("epsilon must be finite and nonnegative"))
    n = one(epsilon_value) + epsilon_value
    expected_alpha = (zero(n) + pi_hi) * n
    expected_primal = _primal_value(expected_alpha)
    base_type = _face_edge_float_type(expected_alpha)
    tolerance = 4eps(base_type) * max(abs(expected_primal), one(expected_primal))
    abs(alpha_primal - expected_primal) <= tolerance || throw(FaceEdgeDomainError(
        "epsilon is inconsistent with wedge.alpha at the active precision",
    ))
    eta = (zero(epsilon_value) + pi_hi) * epsilon_value +
          (zero(epsilon_value) + pi_lo) * epsilon_value
    if !iszero(_primal_value(delta_value)) &&
       _primal_value(delta_value) <= _primal_value(eta)
        throw(FaceEdgeDomainError(
            "for delta > 0, the verified nearest-pole branch requires " *
            "delta > pi*epsilon",
        ))
    end
    q = ((zero(delta_value) + pi_hi) - delta_value) + (zero(delta_value) + pi_lo)
    _face_edge_validate_public_type(alpha)
    return n, epsilon_value, delta_value, eta, q, k_value, L_value, pi_hi
end

function _face_edge_result(parameters)
    n, epsilon, delta, eta, q, k, L, pi_hi = parameters
    edge = _face_edge_incident(n, epsilon, delta, eta, q, k, L, pi_hi)
    face = _face_edge_face(n, eta, k, L, pi_hi)
    Ds = edge - face
    Dh = edge + face
    _number_isfinite(Ds) && _number_isfinite(Dh) || throw(DomainError(
        (Ds, Dh),
        "face-edge decomposition produced a non-finite coefficient",
    ))
    return (; Ds, Dh, edge, face)
end

"""
    pec_wedge_face_edge(wedge, delta, k, L; convention=EXP_IWT)
    pec_wedge_face_edge(wedge, delta, k, L, epsilon; convention=EXP_IWT)

Decompose the PEC coefficient on the midpoint slice `phi+phip=wedge.alpha`
into intrinsic `edge` and face-transition `face` components. The prescribed
angles are `phi=(wedge.alpha+delta)/2` and `phip=(wedge.alpha-delta)/2`;
arbitrary ray angles are not projected onto this slice.

The verified domain is `pi <= wedge.alpha <= 2pi`, `0 <= delta < pi`, finite
real `k>0` and `L>0`, and either `delta==0` or
`delta>wedge.alpha-pi`. The result is a named tuple
`(; Ds, Dh, edge, face)` with `Dh=edge+face` and `Ds=edge-face`.

The five-argument overload accepts the dimensionless defect
`epsilon=wedge.alpha/pi-1` as a precision carrier. It is useful when a defect
near machine precision was known before `wedge.alpha` was rounded; the value is
rejected unless it rounds back to the supplied wedge angle.

For supported Float32 and Float64 inputs, all four components retain the
promoted floating type of the inputs, including ForwardDiff values and seeds.
"""
function pec_wedge_face_edge(
    wedge::Wedge,
    delta::Real,
    k::Real,
    L::Real;
    convention::PhasorConvention=EXP_IWT,
)
    convention.sgn == +1 || throw(ArgumentError("only exp(+i*omega*t) is supported"))
    return _face_edge_result(_face_edge_parameters(wedge, delta, k, L))
end

function pec_wedge_face_edge(
    wedge::Wedge,
    delta::Real,
    k::Real,
    L::Real,
    epsilon::Real;
    convention::PhasorConvention=EXP_IWT,
)
    convention.sgn == +1 || throw(ArgumentError("only exp(+i*omega*t) is supported"))
    return _face_edge_result(_face_edge_parameters(wedge, delta, k, L, epsilon))
end

# The edge part vanishes at a flat wedge, where the modulus has a corner and its
# chain rule returns NaN. A wedge can only open from there, so the slopes follow
# from the component of the edge part along its direction at a small defect.
function _face_edge_score(parameters)
    n, epsilon, delta, eta, q, k, L, pi_hi = parameters
    edge = _face_edge_incident(parameters...)
    modulus = if _number_contains_ad(edge) && _primal_iszero(real(edge)) &&
                 _primal_iszero(imag(edge))
        defect = eps(pi_hi)
        direction = _face_edge_incident(
            1 + defect, defect, _primal_value(delta), pi_hi * defect,
            _primal_value(q), _primal_value(k), _primal_value(L), pi_hi,
        )
        real(conj(direction / abs(direction)) * edge)
    else
        abs(edge)
    end
    return sqrt(2 * (zero(k) + pi_hi)) * sqrt(k) * modulus
end

"""
    pec_wedge_intrinsic_score(wedge, delta, k, L)
    pec_wedge_intrinsic_score(wedge, delta, k, L, epsilon)

Return the dimensionless local candidate-edge score
`sqrt(2pi*k)*abs(edge)` from [`pec_wedge_face_edge`](@ref). This is a local
diagnostic; it is not a bound on the field error caused by removing an edge
from a complete object.
"""
function pec_wedge_intrinsic_score(
    wedge::Wedge,
    delta::Real,
    k::Real,
    L::Real;
    convention::PhasorConvention=EXP_IWT,
)
    convention.sgn == +1 || throw(ArgumentError("only exp(+i*omega*t) is supported"))
    return _face_edge_score(_face_edge_parameters(wedge, delta, k, L))
end

function pec_wedge_intrinsic_score(
    wedge::Wedge,
    delta::Real,
    k::Real,
    L::Real,
    epsilon::Real;
    convention::PhasorConvention=EXP_IWT,
)
    convention.sgn == +1 || throw(ArgumentError("only exp(+i*omega*t) is supported"))
    return _face_edge_score(_face_edge_parameters(wedge, delta, k, L, epsilon))
end
