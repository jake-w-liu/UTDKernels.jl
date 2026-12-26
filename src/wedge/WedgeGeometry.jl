"""
Wedge geometry helpers: angular differences, KP integers N_j, and
transition arguments a_j.
"""

# A narrower period can change the side of the pole before the
# subtraction promotes its result. Use the precision of the two angular
# operands for the whole expression. A wider k or L does not enter here.
@inline function _kp_angular_operand(x, y)
    a, b = _primal_value(x), _primal_value(y)
    if a isa Union{Float16,Float32} && b isa Union{Float32,Float64} && sizeof(a) < sizeof(b)
        return x + zero(b)
    end
    return x
end

@inline _kp_image_offset(beta, N, n, period_pi=π) =
    2 * _kp_angular_operand(n, beta) * period_pi * N - beta

# A mirror about a rounded face need not preserve the image period
# seen by a wider ray. This is a chart decision, independent of AD seeds.
@inline function _kp_face_period_differs(wedge, angle)
    alpha = _primal_value(wedge.alpha)
    alpha isa Union{Float16,Float32} || return false
    index = _primal_value(wedge_n(wedge))
    wider = _kp_angular_operand(index, angle)
    return typeof(wider) !== typeof(index) && wider*π != alpha
end

# With 0 ≤ φ,φ′ ≤ nπ, orders beyond ±2 are possible only if
# 2n < 1. Their phase can lose all fractional bits before sin or cot.
@inline _kp_high_order(N::Int) = N > 2 || N < -2
# At 2n ≤ 1 a nonzero image can reach β = 0. Immediately above
# 1/2, the first image can still lose half its digits or more in
# π - 2nπ. Use the same reduction on both sides of the cancellation.
@inline _kp_reciprocal_chart(h) = h <= 0.5 + sqrt(eps(Float64))
@inline _kp_reciprocal_chart(h::T) where {T<:Union{Float16,Float32}} =
    h <= T(0.5) + sqrt(eps(T))
# Do not form 2*n in a bounded rational type, even for low orders.
@inline _kp_reduce_image(N,n) = _kp_high_order(N) ||
    _primal_value(n) isa Rational || _kp_reciprocal_chart(_primal_value(n))

# significand(::BigFloat) uses the current precision, which may be
# lower than the precision stored in the opening. Compare the stored
# number directly to the exact power in its binade.
@inline _kp_binary_power(h) = significand(float(h)) == 1
@inline _kp_binary_power(h::BigFloat) = isfinite(h) && h > 0 && h == ldexp(one(h), exponent(h))
@inline _kp_binary_power(h::Rational) = h > 0 && ispow2(numerator(h)) && ispow2(denominator(h))

# Subtract the integer before converting a rational opening. In
# particular, (2m±1)n-s can vanish exactly for a nonbinary n. Rounding n
# first introduces a false endpoint larger than an arbitrarily small β.
@inline _kp_order_offset(k, h, s) = k*h-s
@inline _kp_order_offset(k, h::Rational, s) = BigFloat(big(k)*h-s)
@inline _kp_input_bits(x) = precision(float(x))
@inline _kp_input_bits(x::Rational) = max(precision(float(x)),
    ndigits(numerator(x); base=2), ndigits(denominator(x); base=2))

# Rounding a quotient near a half integer is unreliable once the image
# order is large. Compare β with the branch endpoints before division.
# This also distinguishes β of either sign at an exact half-period.
@noinline function _kp_wide_index(b, s, n)
    bits=max(256, 2max(_kp_input_bits(b),_kp_input_bits(n))+128)
    return setprecision(BigFloat,bits) do
        x,h=BigFloat(b),BigFloat(n)
        m=round(BigInt,(x/big(pi)+s)/(2h),RoundNearest)
        hn=n isa Rational ? n : h
        lo=_kp_order_offset(2m-1,hn,s)*pi
        hi=_kp_order_offset(2m+1,hn,s)*pi
        Int(x<lo || (x==lo && isodd(m)) ? m-1 :
            x>hi || (x==hi && isodd(m)) ? m+1 : m)
    end
end

# π + σβ − 2σnπN = σβ + π(1 − 2σnN). The product nN must
# not be rounded before the subtraction. When N no longer fits in
# the significand, keep the integer and the live variables wide.
@noinline function _kp_high_numerator(beta,s,N,n,pi_value=nothing,divide=false)
    C=promote_type(typeof(float(beta)),typeof(float(n)),Float64)
    # For M=1/(2n) integral, the reflection images at β=2α
    # have N=1+σM. Both offsets vanish on the represented period.
    # Use α/n only at that seam. Rounding the period anywhere else
    # moves ordinary rays, especially when α is subnormal.
    h0,b0=_primal_value(n),_primal_value(beta)
    endpoint = if pi_value===nothing && 0<h0<=0.5 && _kp_binary_power(h0)
        # Only the promoted angular type is needed. Even adding two
        # small rational angles can overflow their common denominator.
        angle,_=promote(float(h0),float(b0))
        opening=h0*_typed_pi(angle)
        abs(b0)==2opening ? opening/h0 : nothing
    else
        pi_value
    end
    if C === Float64 && !(h0 isa Rational || b0 isa Rational) && -(1<<53)<=N<=1<<53
        shift=fma(-2s*Float64(n),Float64(N),1.0)
        a=endpoint===nothing ? Float64(pi) : Float64(endpoint)
        value=fma(shift,a,s*Float64(beta))
        if iszero(shift) || abs(value)>sqrt(eps())*abs(shift*a)
            endpoint===nothing && (value=fma(shift,_face_edge_pi_tail(Float64),value))
            return C(divide ? value/(2Float64(n)) : value)
        end
    end
    # A rational can resolve a smaller distance from the image than
    # float(rational) records. Include its numerator and denominator.
    bits=max(256,2max(_kp_input_bits(h0),_kp_input_bits(b0))+128)
    answer = _shadow_stable_wide_value(C,bits,"KP image numerator") do
        b,h=_faddeeva_widen_bigfloat(beta),_faddeeva_widen_bigfloat(n)
        wide_pi=endpoint===nothing ? big(pi) : BigFloat(endpoint)
        wide_shift = if h0 isa Rational
            # Preserve dual perturbations while computing 1-2sNn exactly.
            -_kp_order_offset(2big(s)*N,h0,1) - 2s*(h-_primal_value(h))*N
        else
            1-2s*h*N
        end
        wide_value=s*b+wide_pi*wide_shift
        divide ? wide_value/(2h) : wide_value
    end
    return answer::C
end

"""
    kp_Nj(beta, sign_pm, n)

Compute the KP integer N that most nearly satisfies 2nπN - β = ±π.
Image selection rounds to the nearest integer, with ties to even,
independently of the rounding mode used for BigFloat arithmetic.

  - `beta`: angular difference (φ-φ' or φ+φ')
  - `sign_pm`: +1 for the "+" term, -1 for the "-" term
  - `n`: wedge parameter α/π

Returns: integer N
"""
function kp_Nj(beta::Real, sign_pm::Int, n::Real)
    # Condition: 2nπN - β = sign_pm · π  =>  N = (β + sign_pm·π) / (2nπ)
    h,b=_primal_value(n),_primal_value(beta)
    # For a half-plane the images are spaced by 4π. On |β| ≤ 4π
    # only two midpoints are reachable for either sign. The nearest
    # Float64 values of π and 3π lie immediately below each midpoint,
    # so strict comparisons select the exact order for all three binary
    # input formats, including represented ±π and their neighbors.
    if h == 2 && b isa Union{Float16,Float32,Float64} && abs(b) <= 4Float64(π)
        if sign_pm == 1
            return Int(b > Float64(π)) - Int(b < -3Float64(π))
        elseif sign_pm == -1
            return Int(b > 3Float64(π)) - Int(b < -Float64(π))
        end
    end
    R=promote_type(typeof(float(h)),typeof(float(b)),Float64)
    q = (R(b) + sign_pm * R(π)) / (2R(h)*R(π))
    try
        if isfinite(h) && h>0 && isfinite(b)
            # For a zero azimuth and a binary power opening, 1/(2n)
            # is exact. This includes the common flat-wedge tie.
            if iszero(b) && h isa Rational
                # Preserve an exact half-integer for any rational opening.
                return Int(div(big(sign_pm)*denominator(h), 2big(numerator(h)), RoundNearest))
            end
            if iszero(b) && _kp_binary_power(h)
                return round(Int,sign_pm/(2R(h)),RoundNearest)
            end
            err=8eps(R)*max(abs(q),inv(R(h)))
            if !isfinite(q) || 0.5-abs(q-round(q,RoundNearest))<=err
                return _kp_wide_index(b,sign_pm,h)
            end
        end
        return round(Int, q, RoundNearest)
    catch err
        if err isa InexactError || err isa OverflowError
            throw(DomainError(
                q,
                "KP branch index is non-finite or outside the representable Int range",
            ))
        end
        rethrow()
    end
end

"""
    kp_aj(beta, N, n)

Kouyoumjian–Pathak distance parameter:
    a = 2cos²((2nπN - β)/2)

This vanishes quadratically at the shadow/reflection boundary where
2nπN - β = ±π.
"""
function kp_aj(beta::Real, N::Int, n::Real)
    if _kp_reduce_image(N,n)
        s=N==0 ? (_primal_value(beta)<0 ? 1 : -1) : sign(N)
        t=sin(_kp_high_numerator(beta,s,N,n)/2)
        return (2t)*t
    end
    arg = _kp_image_offset(beta, N, n) / 2
    2 * cos(arg)^2
end

"""
    cotangent_arg(beta, sign_pm, n)

Cotangent argument ψ = (π ± β) / (2n) for the KP four-term structure.
"""
function cotangent_arg(beta::Real, sign_pm::Int, n::Real)
    angle = π + sign_pm * _kp_angular_operand(beta, n)
    # Scale in the promoted angular type, before doubling the opening.
    n isa Rational && return angle / (2 * (one(angle) * n))
    angle / (2 * n)
end

"""
    kp_four_terms(phi, phip, n)

Compute the four KP cotangent arguments ψ_j, the integers N_j,
and the distance parameters a_j.

Returns a NamedTuple with fields:
  - `psi`: `NTuple{4,<:Real}` (cotangent arguments)
  - `Nj`: `NTuple{4,Int}` (KP integers)
  - `aj`: `NTuple{4,<:Real}` (distance parameters)
  - `beta`: `NTuple{4,<:Real}` (angular differences for each term)
"""
kp_four_terms(phi::Real, phip::Real, n::Real) = _kp_four_terms(kp_aj, phi, phip, n)

function _kp_four_terms(distance, phi, phip, n)
    phi, phip = _signed_integer(phi), _signed_integer(phip)
    beta_minus = phi - phip
    beta_plus  = phi + phip

    # Term 1: (π + β⁻)/(2n), N from β⁻ + π condition
    psi1 = cotangent_arg(beta_minus, +1, n)
    N1   = kp_Nj(beta_minus, +1, n)
    a1   = distance(beta_minus, N1, n)

    # Term 2: (π - β⁻)/(2n), N from β⁻ - π condition
    psi2 = cotangent_arg(beta_minus, -1, n)
    N2   = kp_Nj(beta_minus, -1, n)
    a2   = distance(beta_minus, N2, n)

    # Term 3: (π + β⁺)/(2n), N from β⁺ + π condition
    psi3 = cotangent_arg(beta_plus, +1, n)
    N3   = kp_Nj(beta_plus, +1, n)
    a3   = distance(beta_plus, N3, n)

    # Term 4: (π - β⁺)/(2n), N from β⁺ - π condition
    psi4 = cotangent_arg(beta_plus, -1, n)
    N4   = kp_Nj(beta_plus, -1, n)
    a4   = distance(beta_plus, N4, n)

    return (
        psi  = (psi1, psi2, psi3, psi4),
        Nj   = (N1, N2, N3, N4),
        aj   = (a1, a2, a3, a4),
        beta = (beta_minus, beta_minus, beta_plus, beta_plus),
    )
end
