"""
Regime detection: classify observation points as lit, shadow, or transition.
"""

function _regime_signed_coordinate(u::Real)
    g = cos(u / 2)
    abs(_primal_value(g)) > 0.25 && return g
    # The nearest-integer KP branches put |u| ≤ 3π. Near any zero of
    # cos(u/2), use the signed offset from the represented angular boundary.
    pi_local = _typed_pi(u)
    third = abs(_primal_value(u)) > 2pi_local
    side = sign(_primal_value(u))
    centre = side * (third ? 3pi_local : pi_local)
    return (third ? side : -side) * sin((u - centre) / 2)
end

function _regime_argument(k, L, g)
    _scalar_exact_zero(g) && return zero(k) * zero(L) * zero(g)
    if L isa Real && isinf(_primal_value(L))
        _primal_iszero(g) && throw(DomainError(g,
            "the infinite-distance argument has no angular derivative at the boundary"))
        k isa Real && return k * L
        imag_part = _scalar_exact_zero(imag(k)) ? zero(imag(k)) : imag(k) * L
        return complex(real(k) * L, imag_part)
    end
    scale = float(k) * float(L)
    a = 2g^2
    value = scale * a
    R = typeof(float(_primal_value(real(value))))
    if _number_isfinite(value) && _primal_value(abs(scale)) >= floatmin(R) &&
       _primal_value(abs(a)) >= floatmin(R) && _primal_value(abs(value)) >= floatmin(R)
        return value
    end
    # k*L or g² can individually overflow or underflow even when their
    # product is representable. Preserve complex phase and live AD components.
    return setprecision(BigFloat, max(192, 4precision(R) + 32)) do
        gw = _faddeeva_widen_bigfloat(g)
        wide = _faddeeva_widen_bigfloat(k) * _faddeeva_widen_bigfloat(L) * (2gw^2)
        convert(typeof(value), wide)
    end
end

# Angles counted from the n-face exchange the two terms of β⁻ and those of β⁺.
@inline _kp_term_order(mirrored::Bool) = mirrored ? (2, 1, 4, 3) : (1, 2, 3, 4)

"""
    wedge_transition_args(wedge, ang, k, L; tol=nothing) -> NamedTuple

Compute the transition arguments and regime classification for each of the
four KP terms. With `tol=nothing`, the tolerance is `√eps(T)` for the promoted
primal angle type `T`. A numeric `tol` overrides it. `:transition` flags a
numerically degenerate boundary sample (cot pole coincident with a_j → 0), not
the physical kLa transition zone.

Returns a NamedTuple with:
- `gj`:     `NTuple{4,<:Real}` – signed quantities cos((2nπN_j - β_j)/2)
- `Xj`:     NTuple{4,<:Number} – transition arguments kL·a_j
- `regime`:  NTuple{4,Symbol} – :lit, :shadow, or :transition
"""
function wedge_transition_args(
    wedge::Wedge,
    ang::RayAngles,
    k::Number,
    L::Number;
    tol::Union{Nothing,Real} = nothing,
)
    k = _validate_wavenumber(k)
    _validate_effective_L(L)
    effective_tol = if tol === nothing
        _transition_tolerance(wedge.alpha, ang.phi, ang.phip)
    else
        requested_tol_primal = _primal_value(tol)
        isfinite(requested_tol_primal) &&
            requested_tol_primal >= zero(requested_tol_primal) ||
            throw(DomainError(tol, "transition tolerance must be finite and nonnegative"))
        tol
    end
    effective_tol_primal = _primal_value(effective_tol)
    n = wedge_n(wedge)
    phi, phip, mirrored = _effective_angles_for_kp(wedge, ang)

    terms = kp_four_terms(phi, phip, n)

    gj_vals = map(_kp_term_order(mirrored)) do j
        Nj = terms.Nj[j]
        bj = terms.beta[j]
        _kp_reduce_image(Nj,n) && return sin(_kp_transition_numerator(j,terms,n)/2)
        _regime_signed_coordinate(_kp_image_offset(bj, Nj, n))
    end

    Xj_vals = ntuple(4) do j
        _regime_argument(k, L, gj_vals[j])
    end

    regimes = ntuple(4) do j
        g = gj_vals[j]
        g_primal = _primal_value(g)
        if abs(g_primal) < effective_tol_primal
            :transition
        elseif g_primal > zero(g_primal)
            :lit
        else
            :shadow
        end
    end

    return (gj = gj_vals, Xj = Xj_vals, regime = regimes)
end
