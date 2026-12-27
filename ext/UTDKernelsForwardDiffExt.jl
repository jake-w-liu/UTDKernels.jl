"""
Package extension: ForwardDiff support for UTDKernels.

Provides a stable large-argument derivative rule for `F_utd(::Dual)` and forward-mode
AD rules for `erfcx(::Complex{Dual})` and `erfc(::Complex{Dual})` so transition
values, passive derivatives, bivariate
switches, and wedge coefficients can be differentiated through by ForwardDiff.

The complex derivative of erfcx is:
    d/dz erfcx(z) = 2z·erfcx(z) − 2/√π
"""
module UTDKernelsForwardDiffExt

import UTDKernels
import SpecialFunctions
import ForwardDiff: Dual, Tag, value, partials, Partials

# An empty output tuple carries no element type; use its corresponding primal.
@inline _shadow_output_partials(primal,p::Tuple{}) = Partials{0,typeof(primal)}(p)
@inline _shadow_output_partials(primal,p::Tuple) = Partials(p)

function UTDKernels._shadow_round_work_value(x::Dual{T,V,N}, bits::Int) where {T,V,N}
    primal = UTDKernels._shadow_round_work_value(value(x), bits)
    seeds = Partials{N,typeof(primal)}(ntuple(j -> UTDKernels._shadow_round_work_value(partials(x)[j], bits), Val(N)))
    return Dual{T}(primal, seeds)
end

# For fixed geometry the axial derivative can be far smaller than
# either directional cosine. Use the same factored slope at every AD order.
function UTDKernels.finite_edge_phase(s::Dual{T}, geometry::UTDKernels.FiniteEdgeGeometry{V}) where {T,V<:AbstractFloat}
    p = UTDKernels.finite_edge_phase(value(s), geometry)
    dp = UTDKernels.finite_edge_phase_derivative(value(s), geometry)
    return Dual{T}(p, dp * partials(s))
end

function UTDKernels.finite_edge_phase(s::AbstractArray{<:Dual}, geometry::UTDKernels.FiniteEdgeGeometry{V}) where {V<:AbstractFloat}
    return map(x -> UTDKernels.finite_edge_phase(x, geometry), s)
end

# A variation rotates the unit direction (c,u) by (c dζ-u dρ)/R.
# Differentiate the pair together. A quotient rule can round either
# nearly axial or nearly radial curvature to zero.
function UTDKernels._finite_edge_direction(rho, dz, r::Dual)
    a, z, R = promote(rho, dz, r)
    c, u = UTDKernels._finite_edge_direction(value(a), value(z), value(R))
    turn = c * partials(z) - u * partials(a)
    return typeof(R)(c, (-u/value(R))*turn), typeof(R)(u, (c/value(R))*turn)
end

# Use the same direction derivatives for the two ranges and for Φ₀.
# In each call the axial difference carries any active geometry tag.
function UTDKernels._finite_edge_range(rho, dz::Dual)
    a, z = promote(rho, dz)
    r = UTDKernels._finite_edge_range(value(a), value(z))
    c, u = UTDKernels._finite_edge_direction(value(a), value(z), r)
    return typeof(z)(r, c*partials(a) + u*partials(z))
end

# The derivative of (s-z)/R is ρ²/R³. This positive expression
# avoids subtracting nearly equal terms when both rays are axial.
function UTDKernels._finite_edge_slope(s::Dual{T}, g::UTDKernels.FiniteEdgeGeometry{V}, rs, rp) where {T,V<:AbstractFloat}
    r, p = value(rs), value(rp)
    slope = UTDKernels._finite_edge_slope(value(s), g, r, p)
    c, _ = UTDKernels._finite_edge_direction(g.rho_s, value(s)-g.z_s, r)
    d, _ = UTDKernels._finite_edge_direction(g.rho_p, value(s)-g.z_p, p)
    curvature = c^2/r + d^2/p
    return Dual{T}(slope, curvature * partials(s))
end

# For moving geometry, remove the same outer tag from every coordinate.
@inline function _edge_arguments(s, g)
    t, a, b, u, v = promote(s, g.rho_s, g.rho_p, g.z_s, g.z_p)
    geom = UTDKernels.FiniteEdgeGeometry(value(a), value(b), value(u), value(v))
    return t, geom, partials(a), partials(b), partials(u), partials(v)
end

function UTDKernels.finite_edge_phase(s::Real, geom::UTDKernels.FiniteEdgeGeometry{<:Dual})
    t, g, da, db, du, dv = _edge_arguments(s, geom)
    z = value(t)
    r, p = UTDKernels.finite_edge_distances(z, g)
    slope = UTDKernels._finite_edge_slope(z, g, r, p)
    c, u = UTDKernels._finite_edge_direction(g.rho_s, z-g.z_s, r)
    d, v = UTDKernels._finite_edge_direction(g.rho_p, z-g.z_p, p)
    # Keep a one-leg motion separate. Otherwise the short leg's
    # curvature can erase the long leg's mixed derivative in a Hessian.
    # Remove any common translation before adding the two directions.
    function axial(i)
        ds = partials(t)[i] - du[i]
        dp = partials(t)[i] - dv[i]
        UTDKernels._scalar_exact_zero(ds) && return v*dp
        UTDKernels._scalar_exact_zero(dp) && return u*ds
        return abs(UTDKernels._primal_value(u)) >= abs(UTDKernels._primal_value(v)) ?
            slope*ds + v*(du[i]-dv[i]) : slope*dp + u*(dv[i]-du[i])
    end
    seeds = _shadow_output_partials(z, ntuple(axial, Val(length(du)))) + c*da + d*db
    phase = z isa Dual ? UTDKernels.finite_edge_phase(z, g) : r+p
    return UTDKernels._finite_edge_checked(typeof(t)(phase, seeds), "finite-edge phase")
end

function UTDKernels.finite_edge_phase(s::AbstractArray{<:Real}, g::UTDKernels.FiniteEdgeGeometry{<:Dual})
    return map(x -> UTDKernels.finite_edge_phase(x,g), s)
end

function UTDKernels._finite_edge_slope(s::Real, geom::UTDKernels.FiniteEdgeGeometry{<:Dual}, rs, rp)
    t, g, da, db, du, dv = _edge_arguments(s, geom)
    r, p = value(rs), value(rp)
    slope = UTDKernels._finite_edge_slope(value(t), g, r, p)
    # Differentiate each directional cosine before summing the legs.
    function leg(a, u, R, dr, dz)
        c, v = UTDKernels._finite_edge_direction(a, value(t)-u, R)
        return (c/R) * (c*(partials(t)-dz) - v*dr)
    end
    return typeof(t)(slope, leg(g.rho_s,g.z_s,r,da,du) + leg(g.rho_p,g.z_p,p,db,dv))
end

function UTDKernels._finite_edge_phase_coordinate(
    s::Real, geom::UTDKernels.FiniteEdgeGeometry{<:Dual},
    data::UTDKernels.FiniteEdgePhaseData, threshold::Real,
)
    t, g, da, db, du, dv = _edge_arguments(s, geom)
    z = value(t)
    d = UTDKernels.finite_edge_phase_data(g)
    x = UTDKernels._finite_edge_offset(z, g)
    if UTDKernels._finite_edge_local_offset(x, g, d)
        offset = UTDKernels._finite_edge_offset(s, geom)
        return first(UTDKernels._finite_edge_local_map(offset, geom, data))
    end
    bs, bp, rs, rp = UTDKernels._finite_edge_factors(z, g, d, x, threshold)
    B = hypot(bs, bp)
    # Divide d(Φ-Φ₀) by 2t analytically. Both directional differences
    # contain x, so the result stays finite even at the stationary point.
    function leg(a, u, R, b, q, dr, dz)
        R0 = d.c*a
        axial = b*(b/B)*(1+R0/R)
        radial = UTDKernels._finite_edge_sum_ratio(z-u, q*a, R, R0) / (R*B) / d.c
        return axial*(partials(t)-dz) - radial*dr
    end
    seeds = leg(g.rho_s,g.z_s,rs,bs,d.q,da,du) + leg(g.rho_p,g.z_p,rp,bp,-d.q,db,dv)
    return typeof(t)(x*B, seeds/2)
end

# The derivative of C+iS is the integrand at the upper endpoint.
# Differentiating erfcx instead would mix a small tail derivative into
# a large phase derivative. Recursing on value(z) retains nested jets.
function UTDKernels.finite_edge_fresnel_cs(z::Dual{T,V,N}) where {T,V,N}
    c, s = UTDKernels.finite_edge_fresnel_cs(value(z))
    e = UTDKernels._finite_edge_fresnel_phase(value(z))
    return Dual{T}(c, real(e) * partials(z)), Dual{T}(s, imag(e) * partials(z))
end

# Move each endpoint separately. Differentiating the integration-by-parts
# formula for J₂ subtracts two unit terms near a stationary endpoint.
@inline function _edge_endpoint_increment(t::Dual, k)
    x = UTDKernels._primal_value(t)
    dt = t - x
    UTDKernels._scalar_exact_zero(dt) && return ntuple(_ -> complex(zero(t)), 3)
    if UTDKernels._shadow_ad_depth(t) == 1
        term = dt * UTDKernels._finite_edge_quadratic_cis(-UTDKernels._primal_value(k), x)
        return term, term*x, term*x*x
    end
    # A nested displacement has zero primal width. The local quadrature
    # integrates its polynomial in the differential, including mixed k jets.
    return UTDKernels._finite_edge_local_moments(x, t, k)
end

_edge_fixed_moments(x, y, k::Real) = UTDKernels._finite_edge_ordered_moments(x, y, k)

function _edge_fixed_moments(x, y, k::Dual{T}) where {T}
    w = value(k)
    lift(z, slope) = complex(Dual{T}(real(z), real(slope) * partials(k)),
                             Dual{T}(imag(z), imag(slope) * partials(k)))
    if all(UTDKernels._scalar_exact_zero, partials(k))
        return map(z -> lift(z, zero(z)), _edge_fixed_moments(x, y, w))
    end
    if sqrt(UTDKernels._primal_value(w)) * max(abs(x), abs(y)) <= 1
        # Here a recurrence would divide a cancellation by a small k.
        return UTDKernels._finite_edge_local_moments(x, y, k)
    end
    # ∂k Jn = -i J(n+2). In the recurrence write Eb-Ea=-2ik J1
    # and factor y^n-x^n to retain short and near-symmetric intervals.
    j0, j1, j2 = _edge_fixed_moments(x, y, w)
    eb = UTDKernels._finite_edge_quadratic_cis(-w, y)
    h2 = (y-x) * (y/2 + x/2)
    h3 = (y-x) * (x*x + x*y + y*y)
    d1 = (h2*eb - j1)/w - im*x*x*j1
    d2 = ((h3*eb - 3j2)/2)/w - im*x*x*x*j1
    return lift(j0, -im*j2), lift(j1, d1), lift(j2, d2)
end

function UTDKernels._finite_edge_ordered_moments(a::D, b::D, k::D) where {D<:Dual}
    x, y = UTDKernels._primal_value(a), UTDKernels._primal_value(b)
    da = _edge_endpoint_increment(a, k)
    db = _edge_endpoint_increment(b, k)
    fixed = _edge_fixed_moments(x, y, k)
    return ntuple(n -> fixed[n] + (db[n] - da[n]), Val(3))
end

# The logarithmic moment of the integral is its derivative in the order.
# The coordinate keeps its own partials, so mixed derivatives stay correct.
@inline _order_shift(mu::Dual{T,V}) where {T,V} = Dual{T}(zero(V), partials(mu))

function UTDKernels.continuous_order_transition(mu::Dual{T,V}, zeta::Number; kw...) where {T,V<:AbstractFloat}
    transition = UTDKernels.continuous_order_transition(value(mu), zeta; kw...)
    slope = UTDKernels._continuous_order_parameter_derivative(value(mu), zeta; transition, kw...)
    return transition + slope * _order_shift(mu)
end

function UTDKernels.scaled_continuous_order_transition(mu::Dual{T,V}, zeta::Real; kw...) where {T,V<:AbstractFloat}
    transition = UTDKernels.scaled_continuous_order_transition(value(mu), zeta; kw...)
    slope = real(UTDKernels._continuous_order_parameter_derivative(value(mu), zeta; scaled=true, transition, kw...))
    return transition + slope * _order_shift(mu)
end

# Differentiate F itself with the shared real derivative owner; its ordinary
# primal uses the scalar value evaluator. Unsafe original germs recover before
# derivative coefficients can underflow or overflow in native arithmetic.
function UTDKernels.F_utd(x::Dual{T,V,N}) where {T,V,N}
    primal = UTDKernels._primal_value(x)
    if UTDKernels._passive_supported_type(x) && isfinite(primal) && !iszero(primal) &&
       (primal > 0 || abs(primal) < UTDKernels._REAL_TRANSITION_GAUSSIAN_MINIMUM)
        UTDKernels._number_isfinite(x) || throw(DomainError(
            x, "transition coordinate and seeds must be finite",
        ))
        # Negative arguments keep the complex square root in the input
        # precision. The positive real kernel promotes before the root.
        native_type = primal < 0 ? UTDKernels._passive_base_type(x) : Float64
        native_power = primal < UTDKernels._REAL_TRANSITION_GAUSSIAN_MINIMUM ? 1 : 3
        risk, _ = UTDKernels._real_transition_work_parameters((x,), native_type; native_power)
        risk && return UTDKernels._real_transition_ad_value_wide(x, UTDKernels.F_utd(primal))
        if primal > 0
            f_value = UTDKernels.F_utd(value(x))
            argument = value(x) + zero(Float64)
            derivative = primal < UTDKernels._REAL_TRANSITION_GAUSSIAN_MINIMUM ?
                UTDKernels._transition_prime_from_value(f_value, argument) :
                UTDKernels.F_utd_prime(argument)
            seeds = partials(x)
            result = Complex(
                Dual{T}(real(f_value), _shadow_output_partials(real(f_value), ntuple(j -> real(derivative)*seeds[j], Val(N)))),
                Dual{T}(imag(f_value), _shadow_output_partials(imag(f_value), ntuple(j -> imag(derivative)*seeds[j], Val(N)))),
            )
            UTDKernels._number_isfinite(result) && return result
            return UTDKernels._real_transition_ad_value_wide(x, f_value)
        end
    end
    return UTDKernels._F_utd_erfcx(x)
end

@inline _erf_zero_seed(x::Real) = iszero(x)
@inline _erf_zero_seed(x::Dual) = _erf_zero_seed(value(x)) && all(_erf_zero_seed, partials(x))

# d/dz erfcx(z) = 2z·erfcx(z) − 2/√π. The subtraction costs a factor 2|z|^2, and
# it leaves only rounding noise from |z| near 1e8. At |z|>=8 the derivative
# of the algebraic asymptotic series avoids the subtraction: its terms
# (2m+1)!!/(2z^2)^m reach 1e-22 by m=32 at |z|=8 and fall until m is near |z|^2.
function _erfcx_partials(z_val, f_val, p_re, p_im, lanes::Val)
    re_primal = UTDKernels._primal_value(real(z_val))
    im_primal = UTDKernels._primal_value(imag(z_val))
    if hypot(re_primal, im_primal) < 8
        work = z_val
        value = f_val
        if re_primal isa Union{Float16,Float32}
            # The chain rule subtracts two O(1) terms. Re-evaluate the
            # primal in the wider workspace before that cancellation,
            # including any inner Duals, and round after applying seeds.
            work = UTDKernels._faddeeva_widen_float64(z_val)
            value = UTDKernels._faddeeva_erfcx(work)
        end
        two = oftype(real(work), 2)
        sqrt_pi = sqrt(oftype(real(work), π))
        derivative = two * work * value - two / sqrt_pi
        return ntuple(lanes) do i
            convert(typeof(z_val), derivative * complex(p_re[i], p_im[i]))
        end
    end

    # On both sides of the imaginary axis, split erfcx into the even
    # Gaussian and an odd part. The odd part's derivative is real on
    # the axis. At |Re z Im z| <= 1 its inverse-power series supplies
    # the algebraic contribution across the axis, without a jump in
    # the exponentially small imaginary derivative.
    near_axis = !iszero(re_primal) &&
                abs(re_primal) <= min(abs(im_primal), inv(abs(im_primal)))
    negligible = eps(typeof(re_primal)) / 8
    function asymptotic(work)
        scalar = real(work)
        # 1/z avoids forming z² at large magnitudes.
        inverse_z = inv(work)
        inverse = -(inverse_z * inverse_z) / oftype(scalar, 2)
        term = one(work)
        total = term
        for m in 1:32
            term *= (2m + 1) * inverse
            total += term
            scalar isa Dual || abs(term) <= negligible * abs(total) && break
        end
        factor = -total / sqrt(oftype(scalar, π))
        # Apply each live seed before the second inverse factor can underflow.
        algebraic = ntuple(i -> factor * ((complex(p_re[i], p_im[i]) * inverse_z) * inverse_z), lanes)
        re_primal > 0 && !near_axis && return algebraic

        # E(z)=2exp(z²)-E(-z) supplies the reflected term away from
        # the imaginary axis. Scale each active seed before narrowing.
        return UTDKernels._faddeeva_scaled_gaussian(im * work, 1) do gaussian
            correction = (iszero(re_primal) || near_axis) ? im * gaussian : 2im * gaussian
            ntuple(lanes) do i
                _erf_zero_seed(p_re[i]) && _erf_zero_seed(p_im[i]) && return convert(typeof(z_val), algebraic[i])
                return convert(typeof(z_val), algebraic[i] + correction * complex(p_re[i], p_im[i]))
            end
        end
    end

    near_axis || return asymptotic(z_val)
    # The real component of 1/z can underflow first when Re z is
    # subnormal, even when the final seeded tangent is representable.
    return setprecision(BigFloat, 256) do
        asymptotic(UTDKernels._faddeeva_widen_bigfloat(z_val))
    end
end

function SpecialFunctions.erfcx(z::Complex{Dual{T,V,N}}) where {T,V,N}
    # Primal evaluation
    z_val = Complex(value(real(z)), value(imag(z)))
    f_val = UTDKernels._faddeeva_erfcx(z_val)
    tangent = _erfcx_partials(z_val, f_val, partials(real(z)), partials(imag(z)), Val(N))
    dr = map(real, tangent)
    di = map(imag, tangent)

    return Complex(
        Dual{T}(real(f_val), _shadow_output_partials(real(f_val), dr)),
        Dual{T}(imag(f_val), _shadow_output_partials(imag(f_val), di)),
    )
end

function SpecialFunctions.erfc(z::Complex{Dual{T,V,N}}) where {T,V,N}
    z_val = Complex(value(real(z)), value(imag(z)))
    f_val = SpecialFunctions.erfc(z_val)
    scalar = real(z_val)
    two = oftype(scalar, 2)
    pi_value = oftype(scalar, π)
    p_re = partials(real(z))
    p_im = partials(imag(z))
    tangent = UTDKernels._faddeeva_scaled_gaussian(z_val, 0) do gaussian
        derivative = (-two / sqrt(pi_value)) * gaussian
        ntuple(Val(N)) do i
            _erf_zero_seed(p_re[i]) && _erf_zero_seed(p_im[i]) && return zero(z_val)
            return convert(typeof(z_val), derivative * complex(p_re[i], p_im[i]))
        end
    end
    return Complex(
        Dual{T}(real(f_val), _shadow_output_partials(real(f_val), map(real, tangent))),
        Dual{T}(imag(f_val), _shadow_output_partials(imag(f_val), map(imag, tangent))),
    )
end

# Real first-order rules avoid constructing a BigFloat nilpotent workspace
# for ordinary products. Complex Duals retain the parent's generic AD path;
# nested real Duals are handled below. Unsafe intermediates recover there.
@inline function _shadow_ordinary_product(a::V,b::V,result::V) where {V<:AbstractFloat}
    isfinite(result) || return false
    (iszero(a)||iszero(b)) && return iszero(result)
    return !iszero(result) && abs(result)>=floatmin(V)
end

function _shadow_first_order_lift(x::Dual{Tag,V,N},primal,derivative) where {Tag,V<:Union{Float32,Float64},N}
    seeds=partials(x)
    re=ntuple(i -> real(derivative)*seeds[i],Val(N))
    im=ntuple(i -> imag(derivative)*seeds[i],Val(N))
    safe=all(i -> _shadow_ordinary_product(real(derivative),seeds[i],re[i]) && _shadow_ordinary_product(imag(derivative),seeds[i],im[i]),1:N)
    safe || return nothing
    return Complex(Dual{Tag}(real(primal),_shadow_output_partials(real(primal),re)),Dual{Tag}(imag(primal),_shadow_output_partials(imag(primal),im)))
end

# A first-order real derivative needs F' and F'' only once. Nested or unsafe
# germs retain the generic canonical path and its bounded wide recovery.
function UTDKernels.F_utd_prime(
    x::Dual{Tag,V,N}; asymptotic_threshold::Real=64.0,
) where {Tag,V<:Union{Float32,Float64},N}
    point = UTDKernels._primal_value(x)
    threshold = UTDKernels._primal_value(asymptotic_threshold)
    if point >= UTDKernels._REAL_TRANSITION_GAUSSIAN_MINIMUM &&
       threshold in (UTDKernels.MIN_F_PRIME_ASYMPTOTIC_THRESHOLD, UTDKernels._LEGACY_F_PRIME_THRESHOLD)
        risk, _ = UTDKernels._real_transition_work_parameters((x,); native_power=3)
        if !risk
            coordinate = UTDKernels._faddeeva_widen_float64(x)
            derivatives = UTDKernels._real_transition_derivatives(value(coordinate))
            lifted = _shadow_first_order_lift(coordinate, derivatives[1], derivatives[2])
            lifted !== nothing && return lifted
        end
    end
    return invoke(UTDKernels.F_utd_prime, Tuple{Real}, x; asymptotic_threshold)
end

function UTDKernels.shadow_switch(x::Dual{Tag,V,N}) where {Tag,V<:Union{Float32,Float64},N}
    UTDKernels._number_isfinite(x) || throw(DomainError(x,"shadow coordinate and seeds must be finite"))
    xv=value(x)
    primal=UTDKernels.shadow_switch(xv)
    derivative=UTDKernels.shadow_sensitivity_kernel(xv)
    result=_shadow_first_order_lift(x,primal,derivative)
    return result===nothing ? (_shadow_ad_recover(Val(:switch),x)::Complex{Dual{Tag,V,N}}) : result
end

function UTDKernels.shadow_sensitivity_kernel(x::Dual{Tag,V,N}) where {Tag,V<:Union{Float32,Float64},N}
    UTDKernels._number_isfinite(x) || throw(DomainError(x,"shadow coordinate and seeds must be finite"))
    xv=value(x)
    primal=UTDKernels.shadow_sensitivity_kernel(xv)
    ar=2imag(primal);ai=-2real(primal)
    dr=ar*xv;di=ai*xv
    if _shadow_ordinary_product(ar,xv,dr) && _shadow_ordinary_product(ai,xv,di)
        result=_shadow_first_order_lift(x,primal,complex(dr,di))
        result===nothing || return result
    end
    return _shadow_ad_recover(Val(:kernel),x)::Complex{Dual{Tag,V,N}}
end

# Nested real rules propagate the analytic derivatives recursively. Per-leaf
# range and cancellation guards recover through the same bounded wide owner.
_shadow_nested_binary(::Type{Float32})=true
_shadow_nested_binary(::Type{Float64})=true
_shadow_nested_binary(::Type)=false
_shadow_nested_binary(::Type{Dual{T,V,N}}) where {T,V,N}=_shadow_nested_binary(V)

Base.@noinline function _shadow_nested_sum(a::V,b::V,c::V) where {V<:Union{Float32,Float64}}
    isfinite(c) || return false
    iszero(a) && iszero(b) && return iszero(c)
    iszero(c) && return false
    abs(c)>=floatmin(V) || return false
    # Reserve roundoff margin across nested products: recover when cancellation
    # can amplify local errors beyond the fourth-root-epsilon scale. The factor
    # 16 leaves room for product/addition errors at successive derivative levels.
    limit=16sqrt(sqrt(eps(V)))
    return signbit(a)==signbit(b) || abs(c)>limit*max(abs(a),abs(b))
end
Base.@noinline function _shadow_nested_sum(a::D,b::D,c::D) where {D<:Dual}
    _shadow_nested_sum(value(a),value(b),value(c)) || return false
    return all(i->_shadow_nested_sum(partials(a)[i],partials(b)[i],partials(c)[i]),eachindex(partials(c)))
end
Base.@noinline _shadow_nested_product(a::V,b::V,c::V) where {V<:Union{Float32,Float64}}=
    _shadow_ordinary_product(a,b,c)
Base.@noinline function _shadow_nested_product(a::D,b::D,c::D) where {D<:Dual}
    _shadow_nested_product(value(a),value(b),value(c)) || return false
    return all(eachindex(partials(c))) do i
        left=partials(a)[i]*value(b)
        right=value(a)*partials(b)[i]
        _shadow_nested_product(partials(a)[i],value(b),left) &&
        _shadow_nested_product(value(a),partials(b)[i],right) &&
        _shadow_nested_sum(left,right,partials(c)[i])
    end
end
function _shadow_nested_lift(x::Dual{T,V,N},primal,derivative) where {T,V<:Dual,N}
    seeds=partials(x)
    re=ntuple(i->real(derivative)*seeds[i],Val(N))
    im=ntuple(i->imag(derivative)*seeds[i],Val(N))
    all(i->_shadow_nested_product(real(derivative),seeds[i],re[i]) &&
        _shadow_nested_product(imag(derivative),seeds[i],im[i]),1:N) || return nothing
    return Complex(Dual{T}(real(primal),_shadow_output_partials(real(primal),re)),Dual{T}(imag(primal),_shadow_output_partials(imag(primal),im)))
end
# Avoid inferring the bounded wide workspace at every Dual nesting type.
# Supported binary callers assert the generic evaluator's coordinate type.
Base.@noinline Base.@nospecializeinfer _shadow_ad_recover(::Val{:switch}, @nospecialize(x))=invoke(UTDKernels.shadow_switch,Tuple{Number},x)
Base.@noinline Base.@nospecializeinfer _shadow_ad_recover(::Val{:kernel}, @nospecialize(x))=invoke(UTDKernels.shadow_sensitivity_kernel,Tuple{Number},x)
function UTDKernels.shadow_switch(x::Dual{T,V,N}) where {T,V<:Dual,N}
    UTDKernels._number_isfinite(x) || throw(DomainError(x,"shadow coordinate and seeds must be finite"))
    _shadow_nested_binary(V) || return _shadow_ad_recover(Val(:switch),x)
    v=value(x)
    primal=UTDKernels.shadow_switch(v)
    derivative=UTDKernels.shadow_sensitivity_kernel(v)
    result=_shadow_nested_lift(x,primal,derivative)
    return result===nothing ? (_shadow_ad_recover(Val(:switch),x)::Complex{Dual{T,V,N}}) : result
end
function UTDKernels.shadow_sensitivity_kernel(x::Dual{T,V,N}) where {T,V<:Dual,N}
    UTDKernels._number_isfinite(x) || throw(DomainError(x,"shadow coordinate and seeds must be finite"))
    _shadow_nested_binary(V) || return _shadow_ad_recover(Val(:kernel),x)
    v=value(x)
    primal=UTDKernels.shadow_sensitivity_kernel(v)
    ar=2imag(primal);ai=-2real(primal)
    dr=ar*v;di=ai*v
    if _shadow_nested_product(ar,v,dr) && _shadow_nested_product(ai,v,di)
        result=_shadow_nested_lift(x,primal,complex(dr,di))
        result===nothing || return result
    end
    return _shadow_ad_recover(Val(:kernel),x)::Complex{Dual{T,V,N}}
end

end # module
