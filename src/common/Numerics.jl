"""
Numerical tolerance constants.
"""

# Transition (shadow/reflection-boundary) detector tolerance.
# The gated quantities are dimensionless: a cosine g = cos((2nπNⱼ - βⱼ)/2)
# in the KP regime classification, and grazing angles φ' measured in radians on
# a wedge face. A point is in the transition zone only when this dimensionless
# quantity is genuinely degenerate (≈ 0). The floor for a well-conditioned
# dimensionless test in double precision is √eps, the standard relative tolerance
# below which the value is numerically indistinguishable from zero.
const NUMERICS_TRANSITION_TOL = sqrt(eps(Float64))
const DEFAULT_TRANSITION_TOL = NUMERICS_TRANSITION_TOL

@inline function _transition_tolerance(values::Real...)
    types = map(value -> typeof(float(_primal_value(value))), values)
    T = promote_type(types...)
    return sqrt(eps(T))
end

# MPFR returns a C long from frexp, including on 64-bit Windows where
# C long has 32 bits. Combining even three valid exponents can overflow it.
# Keep exponent arithmetic wide until the final scaling. MPFR's entire
# exponent span fits in a C long, so larger shifts necessarily saturate.
@inline _binary_parts(x) = frexp(x)
@inline function _binary_parts(x::BigFloat)
    m, e = frexp(x)
    return m, widen(e)
end
@inline _binary_shift(x, e) = ldexp(x, e)
# Use the native MPFR shift. Generic ldexp may form 2^e separately.
@inline _binary_shift(x::BigFloat, e) = ldexp(x, clamp(e, Clong))

# Extract the primal scalar from an AD number without depending on a particular
# differentiation package. This is used for discrete branch decisions; the
# differentiable arithmetic remains on the original number.
@inline function _primal_value(x::Real)
    hasproperty(x, :value) && return _primal_value(getproperty(x, :value))
    return x
end

# A complex difference may overflow even when the normalized error
# is small. A common binary scale preserves both the ratio and its floor.
@inline function _normalized_difference(value, reference, scale, floor)
    a, b, c = promote(float(value), float(reference), float(scale))
    R = typeof(_primal_value(real(a)))
    peak(x) = max(abs(_primal_value(real(x))), abs(_primal_value(imag(x))))
    if max(peak(a),peak(b),peak(c)) > floatmax(R)/4
        return abs(a/4 - b/4) / max(abs(c/4), floor/4)
    end
    return abs(a-b) / max(abs(c),floor)
end

# Exact seam identity must use the primal value, not a tolerance that would
# reclassify nearby periodic angles.
@inline _primal_iszero(x::Real) = iszero(_primal_value(x))

@inline function _scalar_allfinite(x::Real)
    isfinite(x) || return false
    if hasproperty(x, :partials)
        hasproperty(x, :value) &&
            !_scalar_allfinite(getproperty(x, :value)) && return false
        for partial in getproperty(x, :partials)
            _scalar_allfinite(partial) || return false
        end
    end
    return true
end

@inline _number_isfinite(x::Number) =
    _scalar_allfinite(real(x)) && _scalar_allfinite(imag(x))

@inline _scalar_contains_ad(x::Real) = hasproperty(x, :partials)
@inline _number_contains_ad(x::Number) =
    _scalar_contains_ad(real(x)) || _scalar_contains_ad(imag(x))

@inline function _validate_finite_number(x::Number, name::AbstractString)
    _number_isfinite(x) || throw(DomainError(x, "$name must be finite"))
    return x
end

@inline function _validate_wavenumber(k::Real)
    k_primal = _primal_value(k)
    isfinite(k_primal) && k_primal > zero(k_primal) ||
        throw(DomainError(k, "wavenumber k must be finite and positive"))
    return k
end

@inline function _validate_wavenumber(k::Complex)
    real_primal = _primal_value(real(k))
    _number_isfinite(k) && real_primal > zero(real_primal) ||
        throw(DomainError(k, "complex wavenumber k must be finite with positive real part"))
    return k
end

# Exact zero includes every AD coefficient; package versions can differ in
# whether their scalar iszero predicate inspects only the primal value.
function _scalar_exact_zero(x::Real)
    iszero(_primal_value(x)) || return false
    hasproperty(x,:partials) || return true
    return _scalar_exact_zero(getproperty(x,:value)) &&
        all(_scalar_exact_zero,getproperty(x,:partials))
end

@inline _scalar_exact_zero(x::Complex) =
    _scalar_exact_zero(real(x)) && _scalar_exact_zero(imag(x))

# Nonzero leaf exponent bounds are shared by Cartesian and phase products.
function _scalar_leaf_range(x::Real)
    if hasproperty(x,:partials)
        low,high=_scalar_leaf_range(getproperty(x,:value))
        for partial in getproperty(x,:partials)
            l,h=_scalar_leaf_range(partial)
            low=min(low,l);high=max(high,h)
        end
        return low,high
    end
    magnitude=abs(float(x))
    # Keep zero and nonzero leaves in the same exponent type, including
    # zero lanes in a Float32 seed.
    iszero(magnitude) && return (oftype(magnitude,Inf), oftype(magnitude,-Inf))
    level = log2(magnitude)
    return level, level
end

# For a finite binary product, fma recovers the part lost to rounding. A
# separate unit phasor applies that phase without adding it back to the high part.
@inline function _cis_finite_product(a, b, product)
    p = _primal_value(product)
    correction = fma(oftype(p, _primal_value(a)), oftype(p, _primal_value(b)), -p)
    carrier = cis(product)
    return iszero(correction) ? carrier : carrier * cis(correction)
end

@inline function _cis_large_binary_product(values, ::Type{P}) where {P<:AbstractFloat}
    # Float64 can represent every binary16/binary32 input exactly, including
    # product residuals that a narrow intermediate could round to zero.
    W = promote_type(P, Float64)
    a, b = W(_primal_value(values[1])), W(_primal_value(values[2]))
    ab = a * b
    isfinite(ab) || return nothing
    if length(values) == 2
        return Complex{P}(_cis_finite_product(a,b,ab))
    end
    c = W(_primal_value(values[3]))
    # (a*b)*c = ab*c + fma(a,b,-ab)*c. Factor the phasor into these
    # two exact products, retaining the low parts of both multiplications.
    high = ab * c
    isfinite(high) && abs(ab) >= ldexp(floatmin(W),precision(W)+2) || return nothing
    low_ab = fma(a,b,-ab)
    carrier = _cis_finite_product(ab,c,high)
    if !iszero(low_ab)
        carrier *= _cis_finite_product(low_ab,c,low_ab*c)
    end
    return Complex{P}(carrier)
end

# Keep the ordinary evaluator while product roundoff is below sqrt(eps) in
# radians. Restore the represented factors for larger or out-of-range phases.
function _cis_product(first::Real, second::Real, rest::Real...)
    values=(float(first),float(second),float.(rest)...)
    all(_number_isfinite,values) || throw(DomainError(values,"wave phase factors must be finite"))
    phase=prod(values)
    lost_nonzero=_primal_iszero(phase) && all(v->!_primal_iszero(v),values)
    ad_range_risk=false
    ad_work_bits=0
    differentiated = any(_number_contains_ad,values)
    if phase isa BigFloat && (lost_nonzero || !isfinite(phase))
        # A product below the MPFR range has a unit phasor to working
        # precision. Restore the combined exponent first, because a later
        # factor can still rescue an underflowing intermediate product.
        any(iszero, values) && return complex(one(phase), zero(phase))
        parts = _binary_parts.(BigFloat.(values))
        phase = _binary_shift(prod(Base.first,parts), sum(Base.last,parts))
        isfinite(phase) || throw(DomainError(phase, "wave phase exceeds the MPFR range"))
        return cis(phase)
    end
    if differentiated
        R=promote_type((typeof(float(_primal_value(v))) for v in values)...)
        ranges=_scalar_leaf_range.(values)
        low=minimum(Base.first,ranges);high=maximum(Base.last,ranges)
        degree=length(values)*(1+maximum(_shadow_ad_depth,values))
        ad_range_risk=(isfinite(low) && degree*low<log2(floatmin(R))+16) ||
            (isfinite(high) && degree*high>log2(floatmax(R))-16)
        span=isfinite(low) && isfinite(high) ? max(zero(high),high-low) : 0
        # Phase magnitude alone misses a tiny derivative between cancelling
        # large seed products. Budget precision from the original leaf span.
        stored=maximum(v->precision(float(_primal_value(v))),values)
        ad_work_bits=2stored+length(values)*span+64*(1+maximum(_shadow_ad_depth,values))
    end
    if _number_isfinite(phase) && !lost_nonzero && !ad_range_risk
        p = _primal_value(phase)
        if length(values) > 3 || abs(p) <= inv(sqrt(eps(one(p))))
            result=exp(im*phase)
            _number_isfinite(result) && return result
        elseif !differentiated || p isa BigFloat
            carrier = _cis_large_binary_product(values, typeof(p))
            if carrier !== nothing
                return differentiated ? carrier * exp(im*(phase-p)) : carrier
            end
        end
    end
    R=_shadow_binary_type(values...)
    C=typeof(complex(sum(zero(v) for v in values)))
    magnitudes=abs.(_primal_value.(values))
    bits=any(iszero,magnitudes) ? 192 :
        _shadow_phase_work_precision(sum(log,magnitudes),R)
    ad_work_bits<=_SHADOW_MAX_PHASE_WORK_BITS || throw(ArgumentError(
        "wave phase AD products exceed the bounded wide workspace"))
    bits=max(bits,ceil(Int,ad_work_bits))
    return _shadow_stable_wide_value(C,bits,"wave phase product") do
        exp(im*prod(_faddeeva_widen_bigfloat.(values)))
    end
end

# An unsigned integer wraps around when its sign changes.
@inline _signed_integer(x::Real) = x
@inline _signed_integer(x::Unsigned) = signed(widen(x))

function _propagation_phase(k::Real, s::Real)
    k = _signed_integer(k)
    k0, s0 = promote(float(_primal_value(k)), float(_primal_value(s)))
    high = -k0 * s0
    if k0 isa Union{Float16,Float32,Float64} && isfinite(high)
        low = fma(-k0, s0, -high)
        if !iszero(low)
            # The two floating-point arguments sum to the full represented
            # product. Reduce each before multiplying their unit phasors.
            target = cis(high) * cis(low)
            if !_number_contains_ad(k) && !_number_contains_ad(s)
                return target
            end
            germ = _cis_product(-k, s)
            centre = complex(_primal_value(real(germ)), _primal_value(imag(germ)))
            return centre == target ? germ : germ * (target / centre)
        end
    end
    return _cis_product(-k, s)
end

# Some supported AD packages compare only primal values in isequal. Wide
# recovery must stabilize every requested nilpotent coefficient instead.
# The residue of a cancelled sum has either sign, so +0 and -0 agree.
function _scalar_isequal_all(a::Real,b::Real)
    aa=hasproperty(a,:partials);bb=hasproperty(b,:partials)
    aa==bb || return false
    aa || return a==b || isequal(a,b)
    _scalar_isequal_all(getproperty(a,:value),getproperty(b,:value)) || return false
    pa,pb=getproperty(a,:partials),getproperty(b,:partials)
    length(pa)==length(pb) || return false
    return all(_scalar_isequal_all(x,y) for (x,y) in zip(pa,pb))
end
_number_isequal_all(a::Number,b::Number)=
    _scalar_isequal_all(real(a),real(b)) && _scalar_isequal_all(imag(a),imag(b))
_number_isequal_all(a::AbstractArray{<:Number},b::AbstractArray{<:Number})=
    axes(a)==axes(b) && all(_number_isequal_all(a[i],b[i]) for i in eachindex(a,b))
_number_isequal_all(a::NamedTuple,b::NamedTuple)=
    keys(a)==keys(b) && all(_number_isequal_all(x,y) for (x,y) in zip(values(a),values(b)))

# Two workspaces cannot agree on the digits of a coefficient that cancels to
# zero, because its rounding residue shrinks with the working precision. In
# the widest workspace accept such a coefficient if it vanishes in the output
# type, or if both residues are negligible against the largest coefficient of
# the same number, or against `scale`, the largest term of a sum. `bits` is the
# precision of the narrower workspace.
function _scalar_wide_leaves(x::Real)
    hasproperty(x,:partials) || return (x,)
    return (_scalar_wide_leaves(getproperty(x,:value))...,
            Iterators.flatten(_scalar_wide_leaves.(Tuple(getproperty(x,:partials))))...)
end
function _number_settled(value::Number,previous::Number,bits::Int;scale=nothing)
    a=(_scalar_wide_leaves(real(value))...,_scalar_wide_leaves(imag(value))...)
    b=(_scalar_wide_leaves(real(previous))...,_scalar_wide_leaves(imag(previous))...)
    bound=ldexp(BigFloat(scale===nothing ? maximum(abs,a) : scale),-(bits÷2))
    return all(((x,y),)->x==y || iszero(x) || max(abs(x),abs(y))<=bound,zip(a,b))
end

@inline function _sin_over_argument(value::Real)
    primal = abs(_primal_value(value))
    ad = _number_contains_ad(value)
    if (ad || float(primal) isa BigFloat) && primal < oftype(primal, 0.5)
        if ad && _passive_supported_type(value)
            risk, work = _real_transition_work_parameters(
                (value,), _passive_base_type(value); native_power=2,
            )
            if risk
                work <= _SHADOW_MAX_PHASE_WORK_BITS || throw(ArgumentError(
                    "sinc derivative seeds exceed the bounded $_SHADOW_MAX_PHASE_WORK_BITS-bit workspace",
                ))
                ordinary_primal = _sin_over_argument(_primal_value(value))
                converted = _shadow_stable_wide_value(typeof(value), work, "sinc derivatives") do
                    _sin_over_argument(_faddeeva_widen_bigfloat(value))
                end
                return (converted - _primal_value(converted)) + ordinary_primal
            end
        end
        depth = _shadow_ad_depth(value)
        bits = precision(float(primal))
        # On this bounded interval each power decreases by at least one bit.
        # Account for the actual radius and all stored derivative orders;
        # factorials only strengthen this analytic Taylor-remainder bound.
        decay = iszero(primal) ? 6 : max(1, -last(frexp(float(primal))))
        degree = depth + cld(bits + 16, decay)
        square = value * value
        term = one(value)
        total = term
        for order in 1:cld(degree, 2)
            term *= -square / ((2order) * (2order + 1))
            total += term
            # Higher powers are exactly nilpotent above the stored AD depth.
            iszero(primal) && 2order > depth && break
        end
        # Keep the ordinary binary scalar value while evaluating its analytic
        # derivatives without the cancelling sin(x)/x quotient rule.
        return ad ? (total - _primal_value(total)) + _sin_over_argument(_primal_value(value)) : total
    end
    if primal < oftype(primal, 0.01)
        square = value * value
        return one(value) + square * (
            -one(value) / 6 + square * (
                one(value) / 120 + square * (
                    -one(value) / 5040 + square / 362880
                )
            )
        )
    end
    return sin(value) / value
end
