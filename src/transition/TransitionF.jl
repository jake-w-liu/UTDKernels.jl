"""
UTD transition function F(x) — Kouyoumjian–Pathak (1974), eq. (12).

Convention: exp(+iωt), outgoing waves ~ exp(−iks).

    F(x) = √(πx) · e^{+iπ/4} · erfcx(e^{+iπ/4}·√x)      (erfcx form)

This equals the KP transition function F_KP(x) directly (standard j = +i).

Properties:
  - F(x) → 1 as Re(x) → +∞  (GTD recovery)
  - F(x) → 0 as x → 0         (transition region)
"""

using SpecialFunctions: erfcx

function _F_utd_erfcx(x::Number)
    if x isa Real && isinf(_primal_value(x)) &&
       _primal_value(x) > zero(_primal_value(x))
        return one(Complex(x))
    end
    _number_isfinite(x) ||
        throw(DomainError(x, "transition argument x must be finite or +Inf on the real axis"))

    # The erfcx form is exact across the whole domain, including x → 0:
    # √(πx)·e^{+iπ/4}·erfcx(e^{+iπ/4}√x) → √0·erfcx(0) = 0 to machine precision for
    # arbitrarily small |x| (erfcx(0)=1 is non-degenerate). No small-argument
    # surrogate is used. The dropped-erfcx leading-order form √(πx)·e^{+iπ/4} has
    # relative error (2/√π)√x = O(√x) — ≈1.4e-4 at |x|=√eps, ~11 orders above
    # machine precision — so a √eps floor injected that truncation error plus a
    # ~1.4e-4 jump discontinuity for no benefit. AD note: the surrogate was not
    # Dual protection — erfcx(::Complex{Dual}) is supplied by the ForwardDiff
    # package extension. Large positive arguments use the stable analytic F'
    # rule to avoid cancellation in the erfcx chain rule. Exactly
    # at x=0 both forms share the identical safe_sqrt(x) branch-point
    # derivative, so removing the surrogate does not change AD behavior there.
    sqrtx = safe_sqrt(x)
    z = exp(+im * π/4) * sqrtx   # argument of erfcx
    xr = _primal_value(real(x))
    yi = _primal_value(imag(x))
    if _passive_supported_type(x) && !(x isa Real && xr >= 0) &&
       hypot(xr, yi) >= MIN_F_PRIME_ASYMPTOTIC_THRESHOLD
        # For E(z)=erfcx(z), z²=ix exactly. The inverse-power part of
        # sqrt(pi)*z*E(z) is common to both half-planes. On the upper bank
        # E(z)=2exp(ix)-E(-z); on the positive imaginary x-axis the
        # exponentially small term has half that coefficient. Use the
        # original x for its phase: squaring the rounded root can change
        # the answer by order one. Differentiating the inverse-power sum
        # also keeps the small slope when F is close to one.
        argument = complex(x) + zero(z)
        algebraic = _passive_asymptotic_bundle(argument).F
        multiplier = if xr < 0 && (yi > 0 || (iszero(yi) && !signbit(yi)))
            2
        elseif iszero(xr) && yi > 0
            1
        else
            0
        end
        iszero(multiplier) && return algebraic
        result = algebraic + multiplier * sqrt(π) * z * _transition_exp(im * argument)
        _number_isfinite(result) || throw(DomainError(
            x, "transition function is non-finite at the requested argument",
        ))
        return result
    end
    scaled_erfcx = try
        erfcx(z)
    catch err
        err isa MethodError || rethrow()
        throw(ArgumentError(
            "F_utd does not support $(typeof(x)): erfcx is unavailable for $(typeof(z))",
        ))
    end

    result = sqrt(π) * sqrtx * exp(+im * π/4) * scaled_erfcx
    _number_isfinite(result) || throw(DomainError(
        x,
        "transition function is non-finite at the requested argument",
    ))
    return result
end

"""
    F_utd(x::Number) -> Complex

Evaluate the UTD transition function at `x` (real or complex).
Finite positive Float32 and Float64 values use scaled real-axis polynomials
with ComplexF64 output. Other real inputs use the general erfcx representation.
The ForwardDiff extension
uses the shared stable analytic derivative from positive real `x=4` to avoid
cancellation in the erfcx product rule. Supported complex arguments on the passive sheet use
the small/direct/asymptotic backend. Outside it, large binary arguments use the
inverse-power expansion with its sheet-dependent exponential.

Throws `ArgumentError` when `SpecialFunctions.erfcx` has no method for the
scaled complex type derived from `x`. This currently includes finite
`BigFloat` inputs because complex-`BigFloat` erfcx is unavailable.
"""
F_utd(x::Number) = _F_utd_erfcx(x)

include("RealTransitionCoefficients.jl")

# F(r²)/r is analytic at zero. Use the same scaled function for the
# transition and for the finite product with a cotangent pole.
@inline function _real_transition_ratio(r)
    u = 2r - 1
    return complex(evalpoly(u, _UTD_ROOT_RE), evalpoly(u, _UTD_ROOT_IM))
end

# Restrict this real-axis specialization to ordinary machine floats. Dual
# numbers and complex continuations keep the analytic methods. Promote before
# taking the square root, preserving the existing ComplexF64 output contract.
function F_utd(x::Union{Float32,Float64})
    isfinite(x) && x > 0 || return _F_utd_erfcx(x)
    v = Float64(x)
    # For u=t², the Gaussian representation averages 1/(1-iu/x).
    # The errors in (1, 1/(2x)) are at most E[u²]/x² = 3/(4x²)
    # and E[u³]/x³ = 15/(8x³). From 2^28 they are below half an
    # ulp of each leading term. Divide once, even for subnormal tails.
    v >= 0x1p28 && return complex(1.0, 0.5/v)
    root = sqrt(v)
    if v <= 1
        # F(t²)/t is regular even at t=0. Factoring out t preserves the
        # small transition throughout the subnormal input range.
        return root * _real_transition_ratio(root)
    end

    # On the reciprocal axis t=1/√x, interpolate (Re F - 1)/t⁴ and
    # Im F/t² separately. The limits at t=0 are -3/4 and 1/2. Restoring
    # the inverse powers after evaluation preserves the imaginary tail.
    t = inv(root)
    if v < 4
        u = 4t - 3
        r, i = evalpoly(u, _UTD_NEAR_RE), evalpoly(u, _UTD_NEAR_IM)
    elseif v < 16
        u = 8t - 3
        r, i = evalpoly(u, _UTD_MID_RE), evalpoly(u, _UTD_MID_IM)
    else
        u = 8t - 1
        r, i = evalpoly(u, _UTD_FAR_RE), evalpoly(u, _UTD_FAR_IM)
    end
    y = inv(v)
    return complex(muladd(y*y, r, 1.0), y*i)
end
