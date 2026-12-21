"""
Branch-aware square-root utilities.

Mathematical kernels use the principal branch. Material-wave quantities use
the passive limiting-absorption value on the negative-real branch cut.
"""

"""
    safe_sqrt(x::Number)

Principal-branch square root. For real negative x, returns i√|x|.
This is the standard `sqrt` behavior in Julia, but we wrap it to make
the branch policy explicit.
"""
function safe_sqrt(x::Real)
    primal = _primal_value(x)
    if primal > zero(primal)
        return complex(sqrt(x))
    elseif primal < zero(primal)
        # Convert before negation so typemin(Int) cannot wrap. Real square
        # roots also avoid spurious ComplexDual range failures away from zero.
        working = float(x)
        return complex(zero(working), sqrt(-working))
    end
    # Preserve the principal branch-point behavior, signed zeros and NaNs.
    return sqrt(complex(x))
end

# Choose the square-root chart from scalar coordinates. A live zero
# can change sign with an AD seed even when the point is fixed.
function _axis_root(z)
    x, y = reim(z)
    yp = _primal_value(y)
    if iszero(yp)
        _primal_value(x) > 0 && return sqrt(z)
        # Continue from the selected bank of the negative real axis.
        w = sqrt(-z)
        return signbit(yp) ? complex(imag(w), -real(w)) : complex(-imag(w), real(w))
    end
    # On the imaginary axis both half-angle formulas are well conditioned.
    h = abs(z)
    scale = inv(sqrt(oftype(yp, 2)))
    return complex(sqrt(h+x)*scale, sign(yp)*sqrt(h-x)*scale)
end

# In wide recovery, write the root as its primal times √(1 + δ/p).
# The perturbation δ has zero primal, so its (n+1)st power vanishes
# at AD depth n. Collect the binomial terms over p^n before dividing:
# separate rounded divisions can destroy exact cancellation in a tangent.
function _wide_axis_root(z)
    x, y = _primal_value.(reim(z))
    p = iszero(x) ? y : x
    δ = (iszero(x) ? complex(imag(z), -real(z)) : z) - p
    n = _shadow_ad_depth(z)
    term = total = δ / 2
    for k in 2:n
        term = (term * δ) * (3 - 2k) / (2k)
        total = total * p + term
    end
    root = if iszero(x)
        h = sqrt(abs(y) / 2)
        complex(h, copysign(h, y))
    else
        sqrt(complex(x, y))
    end
    return root * (1 + total / p^n)
end

function safe_sqrt(z::Complex)
    _number_contains_ad(z) || return sqrt(z)
    x, y = _primal_value(real(z)), _primal_value(imag(z))
    isfinite(x) && isfinite(y) && (iszero(x) != iszero(y)) || return sqrt(z)
    work = if y isa Union{Float32,Float64}
        risk, bits = _real_transition_work_parameters(reim(z), typeof(y); native_power=2)
        if risk
            bits <= _SHADOW_MAX_PHASE_WORK_BITS || throw(ArgumentError(
                "square-root derivative seeds exceed the bounded wide workspace",
            ))
            _shadow_stable_wide_value(typeof(z), bits, "axis square root") do
                _wide_axis_root(_faddeeva_widen_bigfloat(z))
            end
        else
            _axis_root(z)
        end
    else
        _axis_root(z)
    end
    # Preserve the scalar root exactly, including at subnormal coordinates.
    base = complex(_primal_value(real(work)), _primal_value(imag(work)))
    return sqrt(complex(x, y)) - (base - work)
end

"""
    radiation_sqrt(x::Number)

Square root for material-wave longitudinal quantities under the package's
`exp(+iωt)` and `exp(-ik_z z)` conventions. Away from the negative-real branch
cut this is the principal square root. At an exactly negative-real argument it
returns the passive lower-bank limit, `-im * sqrt(abs(x))`, which is continuous
with passive material inputs whose imaginary part approaches zero from below.

This helper is intentionally separate from [`safe_sqrt`](@ref): transition
functions and other mathematical kernels still require the principal branch.
"""
@inline function radiation_sqrt(x::Number)
    root = safe_sqrt(x)
    real_x = _primal_value(real(x))
    imag_x = _primal_value(imag(x))
    root_imag = _primal_value(imag(root))
    if iszero(imag_x) && real_x < zero(real_x) && root_imag > zero(root_imag)
        # Julia's principal sqrt chooses the upper-bank value (+i√|x|) when the
        # imaginary part is +0. The passive exp(+iωt) limit approaches the cut
        # from Im(x)<0 and therefore requires the opposite sign.
        return -root
    end
    return root
end
