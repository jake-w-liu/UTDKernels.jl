"""
Endpoint-uniform evaluation of a smooth finite straight-edge propagation
integral.

The scalar/componentwise model is

```
I = ∫ₐᵇ A(s) exp(-im*k*Φ(s)) ds,
Φ(s) = R_s(s) + R_p(s),
```

under the package's `exp(+im*ω*t)` phasor convention. The transformed local
amplitude is retained through quadratic order. Singular diffraction
coefficients, curved edges, vertices, and multiple stationary points require a
different canonical model.
"""

using SpecialFunctions: erfcx
using QuadGK: gauss

const _FINITE_EDGE_CANCELLATION_THRESHOLD = 1.0e-5

@inline function _finite_edge_validate_coordinate(value::Real, name::AbstractString)
    primal = _primal_value(value)
    isfinite(primal) || throw(ArgumentError("$name must be finite"))
    return value
end

@inline function _finite_edge_validate_positive(value::Real, name::AbstractString)
    primal = _primal_value(value)
    isfinite(primal) && primal > zero(primal) ||
        throw(ArgumentError("$name must be finite and positive"))
    return value
end

@inline function _finite_edge_validate_wavenumber(k::Real)
    primal = _primal_value(k)
    isfinite(primal) && primal > zero(primal) ||
        throw(ArgumentError("k must be finite and positive"))
    return _signed_integer(k)
end

@inline function _finite_edge_checked(value::Number, context::AbstractString)
    _number_isfinite(value) || throw(DomainError(value, "$context is non-finite"))
    return value
end

@inline function _finite_edge_pi(value::Real)
    primal_type = typeof(float(_primal_value(value)))
    return zero(value) + convert(primal_type, π)
end

"""
    FiniteEdgeGeometry(rho_s, rho_p, z_s, z_p)

Source and observer geometry relative to a straight edge axis. `rho_s` and
`rho_p` are positive transverse ranges; `z_s` and `z_p` are finite axial
coordinates. All quantities have units of length.
"""
struct FiniteEdgeGeometry{T<:Real}
    rho_s::T
    rho_p::T
    z_s::T
    z_p::T

    function FiniteEdgeGeometry(
        rho_s::Real,
        rho_p::Real,
        z_s::Real,
        z_p::Real,
    )
        _finite_edge_validate_positive(rho_s, "source transverse range rho_s")
        _finite_edge_validate_positive(rho_p, "observer transverse range rho_p")
        _finite_edge_validate_coordinate(z_s, "source axial coordinate z_s")
        _finite_edge_validate_coordinate(z_p, "observer axial coordinate z_p")
        promoted = promote(float(rho_s), float(rho_p), float(z_s), float(z_p))
        T = typeof(promoted[1])
        return new{T}(promoted...)
    end
end

"""Local derivatives of the exact propagation phase at its stationary point."""
struct FiniteEdgePhaseData{T<:Real}
    q::T
    c::T
    s0::T
    phi0::T
    phi2::T
    phi3::T
    phi4::T
    # The unscaled third and fourth derivatives may round to zero even
    # though the inverse map has finite, nonzero coefficients.
    ranges::Union{Nothing,NTuple{2,T}}
end

# Previously constructed data carry only the derivatives. Preserve both
# forms of the public constructor and use those derivatives in that case.
FiniteEdgePhaseData{T}(q,c,s0,phi0,phi2,phi3,phi4) where {T<:Real} =
    FiniteEdgePhaseData{T}(q,c,s0,phi0,phi2,phi3,phi4,nothing)
FiniteEdgePhaseData(q::T,c::T,s0::T,phi0::T,phi2::T,phi3::T,phi4::T) where {T<:Real} =
    FiniteEdgePhaseData{T}(q,c,s0,phi0,phi2,phi3,phi4)

"""
    FiniteEdgeAmplitude(A0, A1, A2)

Value and first two axial derivatives of the smooth physical amplitude at the
propagation stationary point.
"""
struct FiniteEdgeAmplitude{T<:Number}
    A0::T
    A1::T
    A2::T

    function FiniteEdgeAmplitude(A0::Number, A1::Number, A2::Number)
        _number_isfinite(A0) || throw(ArgumentError("finite-edge amplitude A0 must be finite"))
        _number_isfinite(A1) || throw(ArgumentError("finite-edge amplitude A1 must be finite"))
        _number_isfinite(A2) || throw(ArgumentError("finite-edge amplitude A2 must be finite"))
        promoted = promote(A0, A1, A2)
        T = typeof(promoted[1])
        return new{T}(promoted...)
    end
end

"""Inverse-phase coefficients and quadratic transformed-amplitude data."""
struct FiniteEdgeTransformData{T<:Real,C<:Number}
    alpha::T
    beta::T
    gamma::T
    G0::C
    G1::C
    G2::C
end

@inline function _finite_edge_length_scale(geometry::FiniteEdgeGeometry)
    return max(
        abs(_primal_value(geometry.rho_s)),
        abs(_primal_value(geometry.rho_p)),
        abs(_primal_value(geometry.z_p - geometry.z_s)),
    )
end

# At large ranges the transformed amplitude and Fresnel moments
# can overflow or underflow separately. Evaluate their entire product
# in the wide workspace, including all requested derivatives.
@inline function _finite_edge_long_ranges(g)
    r = min(_primal_value(g.rho_s), _primal_value(g.rho_p))
    T = typeof(r)
    return T <: Union{Float16,Float32,Float64} && r >= ldexp(one(T),exponent(floatmax(T))÷2-2)
end

@inline _finite_edge_range(rho, dz) = hypot(rho, dz)

"""
    finite_edge_distances(s, geometry) -> (R_s, R_p)

Return the source-to-edge and edge-to-observer ranges at axial coordinate `s`.
"""
function finite_edge_distances(s::Real, geometry::FiniteEdgeGeometry)
    _finite_edge_validate_coordinate(s, "edge coordinate s")
    rs = _finite_edge_range(geometry.rho_s, s - geometry.z_s)
    rp = _finite_edge_range(geometry.rho_p, s - geometry.z_p)
    _finite_edge_checked(rs, "source-to-edge range")
    _finite_edge_checked(rp, "edge-to-observer range")
    return rs, rp
end

function finite_edge_distances(s::AbstractArray{<:Real}, geometry::FiniteEdgeGeometry)
    all(value -> isfinite(_primal_value(value)), s) ||
        throw(DomainError(s, "edge coordinates s must be finite"))
    rs = _finite_edge_range.(geometry.rho_s, s .- geometry.z_s)
    rp = _finite_edge_range.(geometry.rho_p, s .- geometry.z_p)
    all(_number_isfinite, rs) || throw(DomainError(s, "source-to-edge ranges are non-finite"))
    all(_number_isfinite, rp) || throw(DomainError(s, "edge-to-observer ranges are non-finite"))
    return rs, rp
end

"""Exact propagation phase `Φ(s) = R_s(s) + R_p(s)`."""
function finite_edge_phase(s, geometry::FiniteEdgeGeometry)
    if s isa AbstractArray{<:Real} && !isconcretetype(eltype(s))
        # A dual coordinate can share an array with ordinary reals. Keep
        # its factored axial slope when the two range derivatives cancel.
        all(value -> isfinite(_primal_value(value)), s) ||
            throw(DomainError(s, "edge coordinates s must be finite"))
        return map(value -> finite_edge_phase(value, geometry), s)
    end
    rs, rp = finite_edge_distances(s, geometry)
    value = rs .+ rp
    if value isa Number
        return _finite_edge_checked(value, "finite-edge phase")
    end
    all(_number_isfinite, value) || throw(DomainError(s, "finite-edge phase is non-finite"))
    return value
end

# Compute the geometric constants in the precision of the evaluation.
@inline function _finite_edge_promote(g::FiniteEdgeGeometry{T}, values::Real...) where {T}
    R = promote_type(T, map(v -> typeof(_primal_value(v)), values)...)
    R === T && return g
    return FiniteEdgeGeometry(convert.(R, (g.rho_s, g.rho_p, g.z_s, g.z_p))...)
end

# Interpolate from the nearer axial endpoint. If the coordinate
# crosses zero, a compensated weighted sum keeps a small residual.
@inline function _finite_edge_axis(g)
    a, b, u, v = g.rho_s, g.rho_p, g.z_s, g.z_p
    if _primal_value(a) > _primal_value(b) ||
       (_primal_value(a) == _primal_value(b) && _primal_value(u) > _primal_value(v))
        a, b, u, v = b, a, v, u
    end
    if signbit(_primal_value(u)) != signbit(_primal_value(v))
        p = a*v
        if isfinite(_primal_value(p)) && isfinite(_primal_value(b*u))
            s = (fma(b, u, p) + fma(a, v, -p)) / (a+b)
            # A derivative of the numerator may overflow before division.
            _number_isfinite(s) && return s
        end
        # Separately rounded weights can shift an exact stationary zero
        # when a product overflows. Reuse the widened displacement.
        return -_finite_edge_offset_wide(zero(a), a, b, u, v)
    end
    return u + (a/(a+b)) * (v-u)
end

# Recover the displacement from the represented endpoints. Forming
# s - s₀ after rounding s₀ can erase it under a common translation.
@inline function _finite_edge_offset(s, g)
    t, a, b, u, v = promote(s, g.rho_s, g.rho_p, g.z_s, g.z_p)
    if _primal_value(a) > _primal_value(b) ||
       (_primal_value(a) == _primal_value(b) && _primal_value(u) > _primal_value(v))
        a, b, u, v = b, a, v, u
    end
    x, y = t-u, t-v
    # Also keep the low parts when small t disappears from both
    # differences, as on a long, nearly axial link straddling zero.
    ux, vy = t-x, t-y
    dx = (t-(x+ux)) + (ux-u)
    dy = (t-(y+vy)) + (vy-v)
    p = a*y
    q = fma(b,x,p)
    if isfinite(_primal_value(q)) && isfinite(_primal_value(p))
        numerator = fma(b,dx,fma(a,dy,q+fma(a,y,-p)))
        # If even the corrections cancel, rounding one of them first
        # can erase the distance between adjacent physical endpoints.
        n = _primal_value(numerator)
        if n isa Union{Float16,Float32,Float64} &&
           abs(n) < max(abs(_primal_value(b)*_primal_value(dx)), abs(_primal_value(a)*_primal_value(dy)))
            return _finite_edge_offset_wide(t, a, b, u, v)
        end
        offset = numerator / (a+b)
        _number_isfinite(offset) && return offset
    end
    return _finite_edge_offset_wide(t, a, b, u, v)
end

@noinline function _finite_edge_offset_wide(t, a, b, u, v)
    # Resolve both differences and products before cancellation. The
    # axial exponent span bounds the bits needed for either subtraction.
    exponents = map((t,u,v)) do z
        x = _primal_value(z)
        iszero(x) ? 0 : exponent(x)
    end
    bits = 3precision(_primal_value(t)) + maximum(exponents) - minimum(exponents)
    return _shadow_stable_wide_value(typeof(t), max(192,bits), "finite-edge displacement") do
        s, r, p, x, y = _faddeeva_widen_bigfloat.((t,a,b,u,v))
        (p*(s-x) + r*(s-y))/(r+p)
    end
end

# Radial and signed axial components of one leg's unit vector.
@inline _finite_edge_direction(rho, dz, r) = (rho/r, dz/r)

@inline function _finite_edge_slope(s, g, rs, rp)
    c, u = _finite_edge_direction(g.rho_s, s-g.z_s, rs)
    d, v = _finite_edge_direction(g.rho_p, s-g.z_p, rp)
    if signbit(_primal_value(u)) == signbit(_primal_value(v)) ||
       _primal_iszero(u) || _primal_iszero(v)
        return u + v
    end
    # Opposite slopes can round to +1 and -1 even away from s0.
    # With c=ρ_s/R_s and d=ρ_p/R_p, (u+v)(u-v)=(ud+vc)(ud-vc).
    # The small factor ud+vc equals (s-s0)(ρ_s+ρ_p)/(R_s R_p).
    x = _finite_edge_offset(s, g)
    return ((x*c)/rp + (x*d)/rs) * ((u*d - v*c)/(u-v))
end

"""Axial derivative `dΦ/ds` of the exact propagation phase."""
function finite_edge_phase_derivative(s::Real, geometry::FiniteEdgeGeometry)
    rs, rp = finite_edge_distances(s, geometry)
    value = _finite_edge_slope(s, geometry, rs, rp)
    return _finite_edge_checked(value, "finite-edge phase derivative")
end

function finite_edge_phase_derivative(
    s::AbstractArray{<:Real},
    geometry::FiniteEdgeGeometry,
)
    rs, rp = finite_edge_distances(s, geometry)
    value = _finite_edge_slope.(s, Ref(geometry), rs, rp)
    all(_number_isfinite, value) ||
        throw(DomainError(s, "finite-edge phase derivatives are non-finite"))
    return value
end

"""Partial derivative of `Φ(s)` with respect to `z_p` at fixed `s`."""
function finite_edge_phase_observer_derivative(
    s::Real,
    geometry::FiniteEdgeGeometry,
)
    _, rp = finite_edge_distances(s, geometry)
    _, value = _finite_edge_direction(geometry.rho_p, geometry.z_p - s, rp)
    return _finite_edge_checked(value, "observer-coordinate phase derivative")
end

function finite_edge_phase_observer_derivative(
    s::AbstractArray{<:Real},
    geometry::FiniteEdgeGeometry,
)
    _, rp = finite_edge_distances(s, geometry)
    value = last.(_finite_edge_direction.(geometry.rho_p, geometry.z_p .- s, rp))
    all(_number_isfinite, value) ||
        throw(DomainError(s, "observer-coordinate phase derivatives are non-finite"))
    return value
end

"""
    finite_edge_phase_data(geometry) -> FiniteEdgePhaseData

Return the stationary coordinate, stationary phase, and phase derivatives
through fourth order.
"""
function finite_edge_phase_data(geometry::FiniteEdgeGeometry{T}) where {T}
    rho_s = geometry.rho_s
    rho_p = geometry.rho_p
    z_s = geometry.z_s
    z_p = geometry.z_p
    rho_sum = rho_s + rho_p
    _finite_edge_checked(rho_sum, "sum of finite-edge transverse ranges")
    dz = z_p - z_s
    _finite_edge_checked(dz, "finite-edge axial separation")
    q = dz / rho_sum
    c = _finite_edge_range(one(T), q)
    s0 = _finite_edge_axis(geometry)
    phi0 = _finite_edge_range(rho_sum, dz)
    # Inverse stationary ranges keep the angular factors bounded.
    us, up = one(T)/(rho_s*c), one(T)/(rho_p*c)
    cosine, sine = inv(c), q/c
    phi2 = (us + up) * cosine * cosine
    diff = _primal_value(rho_s) <= _primal_value(rho_p) ?
        ((rho_s-rho_p)/rho_p)*us : ((rho_s-rho_p)/rho_s)*up
    phi3 = 3 * sine * diff * phi2
    phi4 = 3 * (2sine-cosine) * (2sine+cosine) * (diff^2 + us*up) * phi2
    _finite_edge_checked(q, "finite-edge phase datum q")
    _finite_edge_checked(c, "finite-edge phase datum c")
    _finite_edge_checked(s0, "finite-edge phase datum s0")
    _finite_edge_checked(phi0, "finite-edge phase datum phi0")
    _finite_edge_checked(phi2, "finite-edge phase datum phi2")
    _finite_edge_checked(phi3, "finite-edge phase datum phi3")
    _finite_edge_checked(phi4, "finite-edge phase datum phi4")
    _primal_value(phi2) > zero(_primal_value(phi2)) ||
        throw(DomainError(phi2, "finite-edge stationary point must be nondegenerate"))
    return FiniteEdgePhaseData{T}(q, c, s0, phi0, phi2, phi3, phi4, (rho_s,rho_p))
end

@inline function _finite_edge_geometric_inverse(q, c, ranges)
    # Expand the constant-path ellipse at Φ=Φ₀+t². The transverse
    # asymmetry D fixes the sign of β even when Φ''' underflows.
    # α² = 2c³ab/(a+b), β = qcD,
    # 8αγ = c²[1+3D²+4q²(2D²-1)].
    a,b = ranges
    forward = _primal_value(a) <= _primal_value(b)
    small,large = forward ? (a,b) : (b,a)
    # Differentiate through the small ratio. Dividing large by a+b
    # first can round the quotient to one and erase its derivative.
    ratio = small/large
    alpha = sqrt((2small)/(1+ratio)) * sqrt(c) * c
    D = if _primal_value(ratio) > 1/2
        (b-a)/(a+b)
    else
        magnitude = (1-ratio)/(1+ratio)
        forward ? magnitude : -magnitude
    end
    beta = (q*D)*c
    factor = (c/alpha)*(c/8)
    gamma = if abs(_primal_value(q)) <= 1
        # Keep the zeros at q=±1/2 for equal transverse ranges.
        factor*((1-2q)*(1+2q) + (3+8q^2)*D^2)
    else
        factor*(1+3D^2) + (factor*2q)*(2q*(2D^2-1))
    end
    return alpha,beta,gamma
end

@inline function _finite_edge_inverse_phase_coefficients(data::FiniteEdgePhaseData)
    # Use the ranges even when the derivatives themselves fit. For
    # example, ∂Φ₄/∂ρ can underflow one power of length before Φ₄.
    if data.ranges !== nothing
        return _finite_edge_geometric_inverse(data.q, data.c, data.ranges)
    end
    phi2 = data.phi2
    tiny = floatmin(typeof(_primal_value(phi2)))
    root = sqrt(phi2)
    alpha = sqrt(2 * one(phi2)) / root
    # Normalize before forming powers. At grazing φ₂³ may underflow
    # even when all inverse-phase coefficients are representable.
    d3 = (data.phi3 / phi2) / root
    d4 = (data.phi4 / phi2) / phi2
    if abs(_primal_value(data.phi4)) < tiny
        # If φ₄ itself is subnormal recover φ₄/φ₂² from the same ranges
        # using a³+b³=(a+b)((a+b)²-3ab) for a=1/ρs, b=1/ρp.
        d4 = 3 * (2data.q-1) * (2data.q+1) * (data.c*phi2*data.c - 3/data.phi0)
    end
    beta = -d3 / (3 * root)
    gamma = (alpha / 36) * (5d3^2 - 3d4)
    return alpha, beta, gamma
end

"""
    finite_edge_transform_data(data, amplitude) -> FiniteEdgeTransformData

Transform physical amplitude derivatives to the exact quadratic phase
coordinate.
"""
function finite_edge_transform_data(
    data::FiniteEdgePhaseData,
    amplitude::FiniteEdgeAmplitude,
)
    alpha, beta, gamma = _finite_edge_inverse_phase_coefficients(data)
    G0 = amplitude.A0 * alpha
    G1 = amplitude.A1 * alpha * alpha + 2 * amplitude.A0 * beta
    G2 = (one(alpha) / 2) * amplitude.A2 * alpha * alpha * alpha +
         3 * amplitude.A1 * alpha * beta + 3 * amplitude.A0 * gamma
    _finite_edge_checked(G0, "finite-edge transformed amplitude G0")
    _finite_edge_checked(G1, "finite-edge transformed amplitude G1")
    _finite_edge_checked(G2, "finite-edge transformed amplitude G2")
    return FiniteEdgeTransformData(alpha, beta, gamma, G0, G1, G2)
end

# Each leg can fit even when twice its length does not. Apply the
# same exact scale to both sums before taking their ratio.
@inline function _finite_edge_sum_ratio(a,b,r,p)
    num, den = a+b, r+p
    if _number_isfinite(num) && _number_isfinite(den)
        return num/den
    end
    return (a/2 + b/2)/(r/2 + p/2)
end

@inline function _finite_edge_root_sum(r,p)
    u = r+p
    _number_isfinite(u) && return sqrt(u)
    return 2sqrt(r/4+p/4)
end

# At the stationary point the two unit directions in the (ρ,z)
# plane are (cosine, ±sine). Write p for the projection of one leg
# onto its stationary direction. The transverse component is cosine*x
# with x=s-s0. Thus r-p = x² B² and B=cosine/√(r+p).
# For a leg pointing back past the normal use √(r-p)/|x| instead.
# Both forms avoid subtracting nearly equal lengths, even at grazing.
@inline function _finite_edge_leg_factor(r, p, x, cosine, near)
    if _primal_value(p) < 0 || (!near && _primal_value(p) < _primal_value(r)/2)
        return _finite_edge_root_sum(r,-p) / abs(x)
    end
    return cosine / _finite_edge_root_sum(r,p)
end

@inline function _finite_edge_factors(s, geometry, data, x, threshold)
    near = abs(_primal_value(x)) <= threshold * _finite_edge_length_scale(geometry)
    rs, rp = finite_edge_distances(s, geometry)
    cosine = inv(data.c)
    sine = data.q * cosine
    ps = cosine * geometry.rho_s + sine * (s-geometry.z_s)
    pp = cosine * geometry.rho_p - sine * (s-geometry.z_p)
    bs = _finite_edge_leg_factor(rs, ps, x, cosine, near)
    bp = _finite_edge_leg_factor(rp, pp, x, cosine, near)
    return bs, bp, rs, rp
end

# Halving a subnormal curvature can give zero even when the slope
# is normal. Derivatives of curvature can underflow earlier.
@inline function _finite_edge_needs_inverse(phi2)
    p = _primal_value(phi2)
    tiny = floatmin(typeof(p))
    return p < 2tiny || (_number_contains_ad(phi2) && p < 4sqrt(tiny))
end

# Near s₀, the curvature of t can be much smaller than the separate
# leg contributions. Combine the ranges before differentiating. With
# y=Φ²/Φ₀²−1 and w=x²/(Rs₀ Rp₀), the ellipse equation gives
# y=2η²w/(A+D), where D²=A²+B². The only odd term in A contains
# the radial difference explicitly. The dot denotes x*d/dx.
@inline function _finite_edge_local_map(x, g, data)
    c = data.c
    a, b = g.rho_s, g.rho_p
    u, v = x/(c*a), x/(c*b)
    asym = _primal_value(a) <= _primal_value(b) ? ((b-a)/b)*u : ((b-a)/a)*v
    odd = (data.q/c)*asym
    w = u*v
    A, B = 1 + (odd-w), (u+v)/c
    D = sqrt(A*A+B*B)
    U = A+D
    half = ((w/c)/c)/U
    M = sqrt(1+2half)
    dU = (odd-2w+B*B/U)/D
    dM = half*(2-dU)/(M*(M+1))
    if _finite_edge_needs_inverse(data.phi2)
        # ∂Φ₂ can round to zero while the derivative of t is normal.
        alpha = first(_finite_edge_geometric_inverse(data.q,c,(a,b)))
        divisor = alpha*sqrt((U/4)*(M+1))
        return x/divisor, (1-(dU+dM)/2)/divisor
    end
    factor = sqrt(data.phi2)/sqrt((U/2)*(M+1))
    return x*factor, factor*(1-(dU+dM)/2)
end

@inline _finite_edge_local_offset(x, g, data) =
    abs(_primal_value(x)) <= min(_primal_value(g.rho_s),_primal_value(g.rho_p))*_primal_value(data.c)/4

@inline function _finite_edge_phase_coordinate(
    s::Real,
    geometry::FiniteEdgeGeometry,
    data::FiniteEdgePhaseData,
    threshold_primal::Real,
)
    x = _finite_edge_offset(s, geometry)
    _scalar_exact_zero(x) && return zero(x)
    _finite_edge_local_offset(x, geometry, data) && return first(_finite_edge_local_map(x, geometry, data))
    bs, bp, _, _ = _finite_edge_factors(s, geometry, data, x, threshold_primal)
    # ps+pp=Φ₀. The signed coordinate remains smooth at x=0.
    return x * hypot(bs, bp)
end

"""
    finite_edge_phase_coordinate(s, geometry; cancellation_threshold=1e-5)

Return signed `t` satisfying `Φ(s)=Φ₀+t²`. Near the stationary point, an
exact rationalized identity avoids subtracting nearly equal phases.
"""
function finite_edge_phase_coordinate(
    s::Real,
    geometry::FiniteEdgeGeometry;
    cancellation_threshold::Real=_FINITE_EDGE_CANCELLATION_THRESHOLD,
)
    _finite_edge_validate_coordinate(s, "edge coordinate s")
    threshold_primal = _primal_value(cancellation_threshold)
    isfinite(threshold_primal) && threshold_primal >= zero(threshold_primal) ||
        throw(ArgumentError("cancellation_threshold must be finite and nonnegative"))
    geometry = _finite_edge_promote(geometry, s)
    data = finite_edge_phase_data(geometry)
    return _finite_edge_phase_coordinate(s, geometry, data, threshold_primal)
end

function finite_edge_phase_coordinate(
    s::AbstractArray{<:Real},
    geometry::FiniteEdgeGeometry;
    cancellation_threshold::Real=_FINITE_EDGE_CANCELLATION_THRESHOLD,
)
    all(value -> isfinite(_primal_value(value)), s) ||
        throw(ArgumentError("edge coordinates s must be finite"))
    threshold_primal = _primal_value(cancellation_threshold)
    isfinite(threshold_primal) && threshold_primal >= zero(threshold_primal) ||
        throw(ArgumentError("cancellation_threshold must be finite and nonnegative"))
    if !isconcretetype(eltype(s))
        # Each coordinate selects its own precision for the stationary data.
        return map(value -> finite_edge_phase_coordinate(value, geometry; cancellation_threshold), s)
    end
    promoted = _finite_edge_promote(geometry, zero(eltype(s)))
    data = finite_edge_phase_data(promoted)
    return map(
        value -> _finite_edge_phase_coordinate(
            value,
            promoted,
            data,
            threshold_primal,
        ),
        s,
    )
end

@inline function _finite_edge_coordinate_derivative(
    s::Real,
    geometry::FiniteEdgeGeometry,
    data::FiniteEdgePhaseData,
)
    x = _finite_edge_offset(s, geometry)
    if _scalar_exact_zero(x) && !_finite_edge_needs_inverse(data.phi2)
        return sqrt(data.phi2 / 2)
    end
    _finite_edge_local_offset(x, geometry, data) && return last(_finite_edge_local_map(x, geometry, data))
    bs, bp, rs, rp = _finite_edge_factors(
        s, geometry, data, x, _FINITE_EDGE_CANCELLATION_THRESHOLD,
    )
    # Each leg has (r-p)' = x B² (1+r₀/r). No subtraction of two
    # almost opposite directional cosines is needed for the slope.
    b = hypot(bs, bp)
    ds = bs * (bs/b) * (1 + data.c * geometry.rho_s / rs)
    dp = bp * (bp/b) * (1 + data.c * geometry.rho_p / rp)
    return (ds + dp) / 2
end


"""Derivative `dt/ds` of the exact finite-edge phase coordinate."""
function finite_edge_coordinate_derivative(s::Real, geometry::FiniteEdgeGeometry)
    _finite_edge_validate_coordinate(s, "edge coordinate s")
    geometry = _finite_edge_promote(geometry, s)
    data = finite_edge_phase_data(geometry)
    return _finite_edge_coordinate_derivative(s, geometry, data)
end

# Reducing a rounded π*z²/2 in radians destroys the phase at large z.
# Reduce each part of the exact square in half turns. Above 2^precision
# every representable input is an even integer.
@inline function _finite_edge_fresnel_phase(z::T) where {T<:Union{Float16,Float32,Float64}}
    abs(z) >= ldexp(one(T), precision(T)) && return complex(one(T))
    high = z * (z/2)
    high < floatmin(T) && return complex(one(T), (T(π)/2 * z) * z)
    low = fma(z, z/2, -high)
    return iszero(low) ? cispi(high) : cispi(high) * cispi(low)
end

@inline function _finite_edge_fresnel_phase(z::Real)
    p = _primal_value(z)
    _number_contains_ad(z) || return cispi(z * (z/2))
    # Separate the carrier from all derivative orders, including at
    # the exact integer turns of the primal.
    return _finite_edge_fresnel_phase(p) * cis(_finite_edge_pi(z) * (z-p) * (p+(z-p)/2))
end

"""
    finite_edge_fresnel_cs(z) -> (C, S)

Return the standard Fresnel integrals
`C(z)=∫₀ᶻ cos(πt²/2) dt` and `S(z)=∫₀ᶻ sin(πt²/2) dt`.
"""
function finite_edge_fresnel_cs(z::Real)
    _finite_edge_validate_coordinate(z, "Fresnel coordinate z")
    zf = float(z)
    primal = _primal_value(zf)
    pi_value = _finite_edge_pi(zf)
    if abs(primal) <= one(primal) / 4
        # Integrate the sine and cosine Taylor series term by term. This
        # avoids subtracting nearly equal quantities in the erfcx formula and
        # keeps the higher derivatives at the origin.
        phase = (pi_value / 2) * zf^2
        factor = -phase^2
        cos_term = sin_term = one(zf)
        C, S = one(zf), one(zf) / 3
        tolerance = eps(one(primal))
        minimum_steps = cld(_shadow_ad_depth(zf), 4)
        m = 0
        while true
            m += 1
            cos_term *= factor / ((2m-1) * (2m))
            sin_term *= factor / ((2m) * (2m+1))
            C += cos_term / (4m+1)
            S += sin_term / (4m+3)
            m >= minimum_steps &&
                max(abs(_primal_value(cos_term)), abs(_primal_value(sin_term))) <= tolerance && break
        end
        return zf * C, (zf * phase) * S
    end
    sign_value = primal < zero(primal) ? -one(zf) : one(zf)
    az = sign_value * zf
    one_value = one(zf)
    alpha = complex(one_value, -one_value) * sqrt(pi_value) / 2
    argument = alpha * az
    scaled = try
        erfcx(argument)
    catch err
        err isa MethodError || rethrow()
        throw(ArgumentError(
            "finite_edge_fresnel_cs does not support $(typeof(z)): " *
            "erfcx is unavailable for $(typeof(argument))",
        ))
    end
    prefactor = complex(one_value, one_value) / 2
    value = prefactor * (one_value - _finite_edge_fresnel_phase(az) * scaled)
    _finite_edge_checked(value, "finite-edge Fresnel integral")
    return sign_value * real(value), sign_value * imag(value)
end

@inline function _finite_edge_quadratic_cis(k::Real, x::Real)
    k, x = promote(float(k), float(x))
    k isa Union{Float32,Float64} && return _finite_edge_quadratic_cis(k, x)
    value = _cis_product(k, x, x)
    _number_contains_ad(value) || return value
    primal = complex(_primal_value(real(value)), _primal_value(imag(value)))
    carrier = _finite_edge_quadratic_cis(_primal_value(k), _primal_value(x))
    # Every Taylor coefficient of cis(phase) contains the same carrier.
    # Rotate the whole jet without altering the phase derivative factors.
    return carrier == primal ? value : (carrier / primal) * value
end

@inline function _finite_edge_quadratic_cis(k::T, x::T) where {T<:Union{Float32,Float64}}
    if abs(k*x*x) > one(T)
        carrier = _cis_large_binary_product((k,x,x), T)
        carrier === nothing || return carrier
    end
    return _cis_product(k, x, x)
end

function _finite_edge_local_moments(a, b, k, segment_width=nothing)
    short = segment_width !== nothing
    width = short ? segment_width : b-a
    R = typeof(_primal_value(k))
    depth = max(_shadow_ad_depth(a), _shadow_ad_depth(b), _shadow_ad_depth(k))
    nodes, weights = if R === BigFloat
        gauss(R, max(16, cld(precision(_primal_value(k)), 4)) + depth)
    else
        # Two derivatives raise the polynomial degree to at most six.
        # GL16 integrates this times a degree-25 phase approximation.
        # On the Bernstein ellipse of radius 7, |exp(-ikt²)| ≤ exp(600/49)
        # on these local intervals. The normalized quadrature error is at
        # most 4exp(600/49)/(6*7^25) < 1.04e-16 per unit polynomial norm.
        _cached_gauss_legendre_rule(16 + max(0, depth-2))
    end
    J0 = J1 = J2 = complex(zero(k))
    for j in eachindex(nodes, weights)
        u = (one(R) + R(nodes[j])) / 2
        weight = R(weights[j]) / 2
        # Keep the exponent linear in k. Differentiating two factors of
        # √k separately would cancel large terms in the second derivative.
        offset = width * u
        t = a + offset
        term = weight * cis(-(k * offset) * (a + t))
        J0 += term
        # A supplied span lies on one side of zero with less than
        # half a radian of phase change. The odd integrand cannot
        # cancel there, so the same rule gives its moment directly.
        short && (J1 += term * t)
        J2 += term * t^2
    end

    if !short
        midpoint = a/2 + b/2
        half_difference = (k * width) * midpoint
        J1 = midpoint * cis(-half_difference) * _sin_over_argument(half_difference)
    end
    phase = _finite_edge_quadratic_cis(-k, a)
    return (width * J0) * phase, (width * J1) * phase, (width * J2) * phase
end

# Two distinct physical endpoints can have the same rounded t. Use a
# divided difference of the ranges when both t's have the same sign.
# Write H=R-p, so RH'=(s-z)-p'R. Rationalizing R(b)-R(a) gives
#   H[b,a]=(R(a)H'(a)+R(b)H'(b))/(R(a)+R(b)).
# Sum this over the two legs and divide by t_a+t_b. The terms have
# one sign, including when the ordinary range slopes almost cancel.
function _finite_edge_segment_width(a, b, g, data, ta, tb)
    function terms(s, t)
        x = _finite_edge_offset(s, g)
        bs, bp, rs, rp = _finite_edge_factors(s, g, data, x, _FINITE_EDGE_CANCELLATION_THRESHOLD)
        weight = (t / (ta+tb)) / hypot(bs, bp)
        return bs * weight * bs, bp * weight * bp, rs, rp
    end
    sa, pa, rsa, rpa = terms(a, ta)
    sb, pb, rsb, rpb = terms(b, tb)
    function leg(u, v, r, p, r0)
        return u*_finite_edge_sum_ratio(r,r0,r,p) + v*_finite_edge_sum_ratio(p,r0,r,p)
    end
    slope = leg(sa, sb, rsa, rsb, g.rho_s*data.c) + leg(pa, pb, rpa, rpb, g.rho_p*data.c)
    left, right, _ = promote(a, b, slope)
    return (right-left)*slope
end

@inline function _finite_edge_segment_moments(a, b, k, g, data, ta, tb)
    u, v = _primal_value(ta), _primal_value(tb)
    scale = max(abs(u), abs(v))
    if scale > 0 && abs(v-u) <= scale/8
        width = _finite_edge_segment_width(a,b,g,data,ta,tb)
        root = sqrt(_primal_value(k))
        if root*abs(_primal_value(width)) <= (one(root)/4)/(root*scale)
            lo, hi, wave, h = promote(ta, tb, float(k), width)
            return _finite_edge_local_moments(lo,hi,wave,h), h, true
        end
    end
    return finite_edge_fresnel_moments(ta,tb,k), tb-ta, false
end

@inline function _finite_edge_fresnel_tail(scaled, carrier)
    x = scaled / sqrt(2 * one(scaled))
    # erfcx(x+ix) = w(-x+ix). Use the arbitrary-precision kernel
    # when the whole integral has been widened.
    _primal_value(x) isa BigFloat && return carrier*_null_wide_faddeeva(complex(-x,x))
    return carrier * _faddeeva_erfcx(complex(x, x))
end

# Near a whole turn, both rounded carriers can coincide. Three binary
# factors fit exactly in the wide products, even for the largest carriers.
function _finite_edge_carrier_difference(a::T, b::T, k::T) where {T<:AbstractFloat}
    return _shadow_stable_wide_value(Complex{T}, 192, "finite-edge phase difference") do
        x, y, w = BigFloat.((a,b,k))
        cis(-w*x*x) - cis(-w*y*y)
    end
end

"""
    finite_edge_fresnel_moments(t_a, t_b, k) -> (J0, J1, J2)

Return `J_n=∫[t_a,t_b] t^n exp(-im*k*t²) dt` for `n=0,1,2`.
"""
function finite_edge_fresnel_moments(t_a::Real, t_b::Real, k::Real)
    _finite_edge_validate_coordinate(t_a, "lower phase coordinate t_a")
    _finite_edge_validate_coordinate(t_b, "upper phase coordinate t_b")
    k = _finite_edge_validate_wavenumber(k)
    t_a, t_b, k = promote(float(t_a), float(t_b), float(k))
    if _primal_value(t_b) < _primal_value(t_a)
        return map(-, finite_edge_fresnel_moments(t_b, t_a, k))
    end
    moments = _finite_edge_ordered_moments(t_a, t_b, k)
    foreach(value -> _finite_edge_checked(value, "finite-edge Fresnel moment"), moments)
    return moments
end

function _finite_edge_ordered_moments(t_a::Real, t_b::Real, k::Real)
    root_k = sqrt(k)
    a_scaled, b_scaled = root_k * t_a, root_k * t_b
    width_scaled = root_k * (t_b - t_a)
    radius = max(abs(_primal_value(a_scaled)), abs(_primal_value(b_scaled)))
    if radius <= 1 || abs(_primal_value(width_scaled))*radius <= 1/4
        # At most one radian of phase variation across the interval. Use
        # a local quadrature for the even moments and the sinc identity for
        # the odd moment. Neither subtracts two nearly equal antiderivatives.
        return _finite_edge_local_moments(t_a, t_b, k)
    end
    # For t ≥ 0 the integral from t to ∞ is
    # B exp(-ik t²) erfcx(exp(iπ/4) √k t), B=(1-i)√(π/2)/(2√k).
    # Subtract the two tails directly on the same side of zero. Use
    # the original k and t for every carrier, including J1 and J2.
    e_a = _finite_edge_quadratic_cis(-k, t_a)
    e_b = _finite_edge_quadratic_cis(-k, t_b)
    neg_a = _primal_value(t_a) < 0
    neg_b = _primal_value(t_b) < 0
    tail_a = _finite_edge_fresnel_tail(neg_a ? -a_scaled : a_scaled, e_a)
    tail_b = _finite_edge_fresnel_tail(neg_b ? -b_scaled : b_scaled, e_b)
    base = sqrt(_finite_edge_pi(k) / 2) / (2 * root_k)
    diff = neg_b ? tail_b-tail_a : neg_a ? 2-tail_a-tail_b : tail_a-tail_b
    J0 = complex(base, -base) * diff
    # Across zero the endpoint phases can nearly coincide even when the
    # integrand winds many times. Factor b²-a² before taking the sinc.
    midpoint = t_a/2 + t_b/2
    delta = width_scaled * (root_k * midpoint)
    de = e_a - e_b
    J1 = if abs(_primal_value(delta)) <= 1/2
        ((t_b-t_a) * midpoint) * e_a * cis(-delta) * _sin_over_argument(delta)
    elseif k isa Union{Float32,Float64} &&
           max(abs(real(de)), abs(imag(de))) <= sqrt(eps(typeof(k)))
        de = _finite_edge_carrier_difference(t_a, t_b, k)
        width = t_b-t_a
        if abs(width) <= sqrt(eps(typeof(k))) * abs(midpoint)
            # The tails also nearly coincide. For the unmodulated tail g,
            # g(a)-g(b) = -width*g'(midpoint) to relative O((width/midpoint)^2).
            # Its derivative is i√π/2 times the Faddeeva derivative.
            u = abs(midpoint) * root_k / sqrt(2one(k))
            slope = (im * sqrt(_finite_edge_pi(k))/2) *
                    _faddeeva_scaled_derivative(complex(-u,u), 1)
            g = complex(base,-base) * (neg_a ? -tail_a : tail_a) * conj(e_a)
            J0 = de*g - e_b*width*slope
        end
        return J0, (-im*de/2)/k, (-im*(J0 + t_a*de - width*e_b)/2)/k
    else
        (-im*de/2)/k
    end
    J2 = (-im*(J0 - t_b*e_b + t_a*e_a)/2)/k
    return J0, J1, J2
end

# Integrate the series of exp(-ikt²) term by term on the local interval.
# The nth term is bounded by radius^n/n!. Leave an additional term for
# every stored differential order, including a zero primal displacement.
function _finite_edge_wide_moments(a, b, k)
    a, b, k = promote(a, b, k)
    x, y = -im*k*a*a, -im*k*b*b
    radius = _primal_value(k) * max(abs(_primal_value(a)), abs(_primal_value(b)))^2
    depth = _shadow_ad_depth(k)
    pa, pb = complex(a), complex(b)
    J0 = J1 = J2 = zero(pa)
    bound = one(radius)
    for n in 0:precision(BigFloat)+depth+8
        J0 += (pb - pa)/(2n+1)
        J1 += (pb*b - pa*a)/(2n+2)
        J2 += (pb*b*b - pa*a*a)/(2n+3)
        if n >= depth
            bound *= radius / (n+1-depth)
            bound <= eps(BigFloat)/8 && return J0, J1, J2
        end
        pa *= x/(n+1)
        pb *= y/(n+1)
    end
    throw(ArgumentError("finite-edge local series did not converge"))
end

# For a short segment, motions of its two transformed endpoints almost
# coincide. On an axial link the remaining endpoint term can then cancel
# with the derivative of the transformed amplitude. Repeat the full local
# integral with the original seeds, preserving the represented phase centre.
@noinline function _finite_edge_local_wide(f, a, b, k, g, amp, data, ::Type{C})::C where {C}
    P = typeof(_primal_value(real(zero(C))))
    phase = _primal_value(data.phi0)
    width = abs(P(_primal_value(b)) - P(_primal_value(a)))
    angular = log2(_primal_value(data.c))
    span = iszero(width) ? angular : log2(phase) - log2(width)
    lost = max(0, ceil(Int, angular + max(angular,span)))
    work = _shadow_phase_work_precision(log(_primal_value(k))+log(phase), P;
                                        cancellation_bits=lost)
    return _shadow_stable_wide_value(C, work, "finite-edge local integral") do
        u,v,w = _faddeeva_widen_bigfloat.((a,b,k))
        gw = FiniteEdgeGeometry(_faddeeva_widen_bigfloat.((g.rho_s,g.rho_p,g.z_s,g.z_p))...)
        aw = FiniteEdgeAmplitude(_faddeeva_widen_bigfloat.((amp.A0,amp.A1,amp.A2))...)
        f(u,v,w,gw,aw,BigFloat(phase))
    end
end

@noinline function _finite_edge_local_epm_wide(a, b, k, g, amp, order, data, native::C)::C where {C}
    wide = _finite_edge_local_wide(a,b,k,g,amp,data,C) do u,v,w,gw,aw,phase
        _finite_edge_epm_ordered(u,v,w,gw,aw,order,phase)
    end
    primal(z) = complex(_primal_value(real(z)), _primal_value(imag(z)))
    return (wide - primal(wide)) + primal(native)
end

"""
    finite_edge_epm(a, b, k, geometry, amplitude; order=2)

Evaluate the endpoint-uniform moment approximation on the physical interval
`[a,b]`. `amplitude` contains local physical derivatives at the propagation
stationary point. `order` is 0, 1, or 2.
"""
function finite_edge_epm(
    a::Real,
    b::Real,
    k::Real,
    geometry::FiniteEdgeGeometry,
    amplitude::FiniteEdgeAmplitude;
    order::Integer=2,
)
    _finite_edge_validate_coordinate(a, "lower endpoint a")
    _finite_edge_validate_coordinate(b, "upper endpoint b")
    k = _finite_edge_validate_wavenumber(k)
    order in (0, 1, 2) || throw(ArgumentError("order must be 0, 1, or 2"))
    if _primal_value(b) < _primal_value(a)
        return -finite_edge_epm(b, a, k, geometry, amplitude; order)
    end
    geometry = _finite_edge_promote(geometry, a, b, k)
    if _finite_edge_long_ranges(geometry)
        local_data = finite_edge_phase_data(geometry)
        C = typeof(complex(zero(geometry.rho_s)+zero(amplitude.A0)+zero(a)+zero(b)+zero(k)))
        return _finite_edge_local_wide(a,b,k,geometry,amplitude,local_data,C) do u,v,w,gw,aw,phase
            _finite_edge_epm_ordered(u,v,w,gw,aw,order,phase)
        end
    end
    return _finite_edge_epm_ordered(a,b,k,geometry,amplitude,order,nothing)
end

function _finite_edge_epm_ordered(a,b,k,geometry,amplitude,order,centre)
    data = finite_edge_phase_data(geometry)
    transformed = finite_edge_transform_data(data, amplitude)
    t_a = _finite_edge_phase_coordinate(
        a,
        geometry,
        data,
        _FINITE_EDGE_CANCELLATION_THRESHOLD,
    )
    t_b = _finite_edge_phase_coordinate(
        b,
        geometry,
        data,
        _FINITE_EDGE_CANCELLATION_THRESHOLD,
    )
    moments = if centre === nothing
        first(_finite_edge_segment_moments(a,b,k,geometry,data,t_a,t_b))
    elseif sqrt(_primal_value(k))*max(abs(_primal_value(t_a)),abs(_primal_value(t_b))) <= 1
        _finite_edge_wide_moments(t_a,t_b,k)
    else
        finite_edge_fresnel_moments(t_a,t_b,k)
    end
    coefficients = (transformed.G0, transformed.G1, transformed.G2)
    acc = zero(coefficients[1] * moments[1])
    @inbounds for n in 0:order
        acc += coefficients[n + 1] * moments[n + 1]
    end
    phi0 = centre === nothing ? data.phi0 : centre + (data.phi0 - _primal_value(data.phi0))
    result = _propagation_phase(k, phi0) * acc
    if centre === nothing && _number_contains_ad(geometry.rho_s) &&
       _primal_value(real(result)) isa Union{Float32,Float64}
        # Estimate the two losses by the link/segment length ratio and
        # inverse transverse direction cosine. Recover before half of
        # the available significand can be lost, independently of seed.
        scale = _primal_value(data.phi0)
        P = typeof(scale)
        width = abs(P(_primal_value(b)) - P(_primal_value(a)))
        radius = sqrt(_primal_value(k))*max(abs(_primal_value(t_a)),abs(_primal_value(t_b)))
        if radius <= 1 && width <= sqrt(eps(typeof(scale)))*scale*_primal_value(data.c)
            result = _finite_edge_local_epm_wide(a,b,k,geometry,amplitude,order,data,result)
        end
    end
    return _finite_edge_checked(result, "finite-edge EPM value")
end

"""
    finite_edge_stationary_phase(k, geometry, A0)

Return the leading infinite-edge stationary-phase value for amplitude `A0`.
"""
function finite_edge_stationary_phase(
    k::Real,
    geometry::FiniteEdgeGeometry,
    A0::Number,
)
    k = _finite_edge_validate_wavenumber(k)
    _number_isfinite(A0) ||
        throw(ArgumentError("stationary finite-edge amplitude A0 must be finite"))
    geometry = _finite_edge_promote(geometry, k)
    data = finite_edge_phase_data(geometry)
    pi_value = _finite_edge_pi(k + zero(data.phi0))
    alpha = first(_finite_edge_inverse_phase_coefficients(data))
    result = A0 * _propagation_phase(k, data.phi0) * cis(-pi_value / 4) *
             (alpha * (sqrt(pi_value)/sqrt(k + zero(data.phi2))))
    return _finite_edge_checked(result, "finite-edge stationary-phase value")
end

"""
    finite_edge_endpoint_derivative(endpoint, k, geometry, amplitude)

Return the EPM2 Leibniz derivative with respect to a moving upper endpoint.
For a moving lower endpoint, negate the returned value.
"""
function finite_edge_endpoint_derivative(
    endpoint::Real,
    k::Real,
    geometry::FiniteEdgeGeometry,
    amplitude::FiniteEdgeAmplitude,
)
    _finite_edge_validate_coordinate(endpoint, "finite-edge endpoint")
    k = _finite_edge_validate_wavenumber(k)
    geometry = _finite_edge_promote(geometry, endpoint, k)
    if _finite_edge_long_ranges(geometry)
        local_data = finite_edge_phase_data(geometry)
        C = typeof(complex(zero(geometry.rho_s)+zero(amplitude.A0)+zero(endpoint)+zero(k)))
        return _finite_edge_local_wide(endpoint,endpoint,k,geometry,amplitude,local_data,C) do u,v,w,gw,aw,phase
            value = finite_edge_endpoint_derivative(u,w,gw,aw)
            value*cis(w*(_primal_value(finite_edge_phase_data(gw).phi0)-phase))
        end
    end
    data = finite_edge_phase_data(geometry)
    transformed = finite_edge_transform_data(data, amplitude)
    t = _finite_edge_phase_coordinate(
        endpoint,
        geometry,
        data,
        _FINITE_EDGE_CANCELLATION_THRESHOLD,
    )
    polynomial = transformed.G0 + transformed.G1 * t + transformed.G2 * t^2
    result = _propagation_phase(k, data.phi0) * polynomial * _finite_edge_quadratic_cis(-k, t) *
             _finite_edge_coordinate_derivative(endpoint, geometry, data)
    return _finite_edge_checked(result, "finite-edge endpoint derivative")
end

"""
    finite_edge_parameter_derivative(
        a, b, k, geometry, amplitude,
        transformed_derivatives, phase0_derivative,
        lower_coordinate_derivative, upper_coordinate_derivative;
        order=2,
    )

Differentiate the endpoint-uniform approximation with respect to a smooth
scene parameter at fixed `k`. `transformed_derivatives` contains
`(dG0,dG1,dG2)`, `phase0_derivative` is `dΦ0`, and the final two arguments are
`dt_a` and `dt_b` for the physical endpoints. The caller may obtain these
quantities analytically, by automatic differentiation, or from a separately
validated local fit.
"""
function finite_edge_parameter_derivative(
    a::Real,
    b::Real,
    k::Real,
    geometry::FiniteEdgeGeometry,
    amplitude::FiniteEdgeAmplitude,
    transformed_derivatives::NTuple{3,<:Number},
    phase0_derivative::Real,
    lower_coordinate_derivative::Real,
    upper_coordinate_derivative::Real;
    order::Integer=2,
)
    _finite_edge_validate_coordinate(a, "lower endpoint a")
    _finite_edge_validate_coordinate(b, "upper endpoint b")
    k = _finite_edge_validate_wavenumber(k)
    _finite_edge_validate_coordinate(
        phase0_derivative,
        "stationary-phase parameter derivative",
    )
    _finite_edge_validate_coordinate(
        lower_coordinate_derivative,
        "lower endpoint-coordinate derivative",
    )
    _finite_edge_validate_coordinate(
        upper_coordinate_derivative,
        "upper endpoint-coordinate derivative",
    )
    all(_number_isfinite, transformed_derivatives) || throw(ArgumentError(
        "transformed-amplitude parameter derivatives must be finite",
    ))
    order in (0, 1, 2) || throw(ArgumentError("order must be 0, 1, or 2"))
    if _primal_value(b) < _primal_value(a)
        return -finite_edge_parameter_derivative(
            b,
            a,
            k,
            geometry,
            amplitude,
            transformed_derivatives,
            phase0_derivative,
            upper_coordinate_derivative,
            lower_coordinate_derivative;
            order,
        )
    end

    geometry = _finite_edge_promote(geometry, a, b, k)
    if _finite_edge_long_ranges(geometry)
        local_data = finite_edge_phase_data(geometry)
        C = typeof(complex(zero(geometry.rho_s)+zero(amplitude.A0)+zero(a)+zero(b)+zero(k)+
            zero(first(transformed_derivatives))+zero(phase0_derivative)+
            zero(lower_coordinate_derivative)+zero(upper_coordinate_derivative)))
        return _finite_edge_local_wide(a,b,k,geometry,amplitude,local_data,C) do u,v,w,gw,aw,phase
            d = _faddeeva_widen_bigfloat.(transformed_derivatives)
            dp,da,db = _faddeeva_widen_bigfloat.((phase0_derivative,lower_coordinate_derivative,upper_coordinate_derivative))
            value = finite_edge_parameter_derivative(u,v,w,gw,aw,d,dp,da,db;order)
            value*cis(w*(_primal_value(finite_edge_phase_data(gw).phi0)-phase))
        end
    end
    data = finite_edge_phase_data(geometry)
    transformed = finite_edge_transform_data(data, amplitude)
    t_a = _finite_edge_phase_coordinate(
        a,
        geometry,
        data,
        _FINITE_EDGE_CANCELLATION_THRESHOLD,
    )
    t_b = _finite_edge_phase_coordinate(
        b,
        geometry,
        data,
        _FINITE_EDGE_CANCELLATION_THRESHOLD,
    )
    moments, width, short = _finite_edge_segment_moments(a,b,k,geometry,data,t_a,t_b)
    coefficients = (transformed.G0, transformed.G1, transformed.G2)

    M = zero(coefficients[1] * moments[1])
    dM = zero(transformed_derivatives[1] * moments[1])
    endpoint_sum = zero(M * upper_coordinate_derivative)
    e_a = _finite_edge_quadratic_cis(-k, t_a)
    # Keep e_b-e_a and t_b^n-t_a^n separate on short intervals.
    delta = short ? (k * width) * (t_a/2 + t_b/2) : zero(k * width)
    e_b = short ? e_a * (-2im * sin(delta)) * cis(-delta) : _finite_edge_quadratic_cis(-k, t_b)
    @inbounds for n in 0:order
        coefficient = coefficients[n + 1]
        M += coefficient * moments[n + 1]
        dM += transformed_derivatives[n + 1] * moments[n + 1]
        if short
            step = n == 0 ? zero(width) : n == 1 ? width : width * (t_a+t_b)
            motion = upper_coordinate_derivative - lower_coordinate_derivative
            endpoint_sum += coefficient * (e_a * (t_a^n * motion + step * upper_coordinate_derivative) +
                            t_b^n * e_b * upper_coordinate_derivative)
        else
            endpoint_sum += coefficient * (t_b^n * e_b * upper_coordinate_derivative -
                            t_a^n * e_a * lower_coordinate_derivative)
        end
    end

    result = _propagation_phase(k, data.phi0) *
             (dM - im * k * phase0_derivative * M + endpoint_sum)
    return _finite_edge_checked(result, "finite-edge parameter derivative")
end
