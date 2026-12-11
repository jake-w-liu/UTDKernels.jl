"""
Dyadic application in the ray-fixed soft/hard basis.
"""

"""
    spreading_factor(s, sp)

UTD spreading factor A(s,s') = √(s'/(s(s+s'))) for a straight edge.
For plane-wave incidence (sp=Inf), returns 1/√s.
"""
function spreading_factor(s::Real, sp::Real)
    _validate_distance(s, "observer distance s")
    _validate_distance(sp, "source distance sp")
    isinf(s) && return zero(promote(s, sp)[1])
    if isinf(sp)
        return 1 / sqrt(s)
    end
    if sp >= s
        return inv(sqrt(s) * sqrt(1 + s / sp))
    end
    # When sp/s underflows, sqrt(sp)/s remains representable over a much wider
    # range than forming A^2 first.
    return (sqrt(sp) / s) / sqrt(1 + sp / s)
end

@inline _ldexp_number(z::Real, exponent::Int) = ldexp(z, exponent)
@inline _ldexp_number(z::Complex, exponent::Int) =
    complex(ldexp(real(z), exponent), ldexp(imag(z), exponent))
@inline _max_component(z::Number) = max(abs(real(z)), abs(imag(z)))

function _wedge_propagation_phase(k::Real, s::Real)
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

function _wedge_gain_scale(imag_k::T, s::T) where {T<:AbstractFloat}
    iszero(imag_k) && return (one(T), 0)
    gain = imag_k * s
    # Beyond this range no two binary amplitudes and straight-edge spreading
    # factor can compensate the gain. Keep zero input channels exactly zero.
    range = log(floatmax(T))
    gain > 8range && return (T(Inf), 0)
    gain < -8range && return (zero(T), 0)
    residual = fma(imag_k, s, -gain)
    if abs(gain) < range / 2
        return frexp(exp(gain) * exp(residual))
    end
    # Evaluate the exponential on a normal range; keep its binary exponent
    # separate until the input amplitudes and spreading have been combined.
    mantissa, exponent = frexp(exp(gain / 8))
    return (mantissa^8 * exp(residual), 8exponent)
end

function _spreading_binary_scale(s::T, sp::T) where {T<:AbstractFloat}
    isinf(sp) && return frexp(inv(sqrt(s)))
    if sp >= s
        return frexp(inv(sqrt(s) * sqrt(one(T) + s / sp)))
    end

    msp, esp = frexp(sqrt(sp))
    ms, es = frexp(s)
    mc, ec = frexp(inv(sqrt(one(T) + sp / s)))
    mantissa, correction = frexp((msp / ms) * mc)
    return mantissa, esp - es + ec + correction
end

function _scaled_field_product(
    x::Number,
    y::Number,
    phase::Number,
    scale_mantissa::Real,
    scale_exponent::Int,
)
    T = promote_type(
        typeof(float(real(x))), typeof(float(imag(x))),
        typeof(float(real(y))), typeof(float(imag(y))),
        typeof(float(real(phase))), typeof(float(imag(phase))),
        typeof(float(scale_mantissa)),
    )
    T in (Float16, Float32, Float64) || return nothing

    xc = Complex{T}(x)
    yc = Complex{T}(y)
    pc = Complex{T}(phase)
    (iszero(xc) || iszero(yc)) && return zero(xc * yc * pc)

    _, ex = frexp(_max_component(xc))
    _, ey = frexp(_max_component(yc))
    xn = _ldexp_number(xc, -ex)
    yn = _ldexp_number(yc, -ey)

    normalized = xn * yn * pc * T(scale_mantissa)
    _, en = frexp(_max_component(normalized))
    normalized = _ldexp_number(normalized, -en)
    return _ldexp_number(normalized, ex + ey + scale_exponent + en)
end

"""
    pec_wedge_apply_sh(Ds, Dh, Es_i, Eh_i, k, s, sp; convention=EXP_IWT)

Apply the PEC wedge diffraction dyadic in the soft/hard basis:

    E_s^d = Ds · E_s^i · A(s,s') · exp(-iks)
    E_h^d = Dh · E_h^i · A(s,s') · exp(-iks)

Returns (Es_d, Eh_d). For an infinitely distant observer (`s = Inf`), the
zero-amplitude limit is defined for real or passive complex wavenumbers
(`imag(k) <= 0` under `EXP_IWT`). Active complex wavenumbers are rejected
because their exponential growth has no zero far-distance limit.
"""
function pec_wedge_apply_sh(
    Ds::Number, Dh::Number,
    Es_i::Number, Eh_i::Number,
    k::Number, s::Real, sp::Real;
    convention::PhasorConvention = EXP_IWT,
)
    convention.sgn == +1 || error("Only exp(+iωt) convention is supported")
    _validate_finite_number(Ds, "soft diffraction coefficient Ds")
    _validate_finite_number(Dh, "hard diffraction coefficient Dh")
    _validate_finite_number(Es_i, "incident soft field Es_i")
    _validate_finite_number(Eh_i, "incident hard field Eh_i")
    _validate_wavenumber(k)
    _validate_distance(s, "observer distance s")
    _validate_distance(sp, "source distance sp")
    # For the exp(+iωt) convention, exp(-iks) decays or remains bounded as
    # s -> Inf only when imag(k) <= 0. An active complex wavenumber has
    # imag(k) > 0, so its exponential growth dominates the algebraic spreading
    # and the field does not have the zero limit used below.
    if isinf(s)
        imag_k = _primal_value(imag(k))
        imag_k <= zero(imag_k) || throw(DomainError(
            (k, s),
            "an infinitely distant observer is undefined for active complex wavenumber imag(k) > 0",
        ))
        # The spreading factor is then exactly zero in the limit. Return typed
        # zeros before multiplying the input amplitudes: otherwise two large but
        # finite inputs can overflow first and turn the result into Inf*0 = NaN.
        A = zero(promote(s, sp)[1])
        propagation_zero = zero(-im * A * k)
        return (
            zero(Ds) * zero(Es_i) * propagation_zero,
            zero(Dh) * zero(Eh_i) * propagation_zero,
        )
    end

    phase_factor = _wedge_propagation_phase(real(k), s)
    imag_k, s_eval, sp_eval = promote(float(imag(k)), float(s), float(sp))
    if s_eval isa Union{Float16,Float32,Float64}
        A_mantissa, A_exponent = _spreading_binary_scale(s_eval, sp_eval)
        gain_mantissa, gain_exponent = _wedge_gain_scale(imag_k, s_eval)
        mantissa = A_mantissa * gain_mantissa
        exponent = A_exponent + gain_exponent
        Es_d = _scaled_field_product(Ds, Es_i, phase_factor, mantissa, exponent)
        Eh_d = _scaled_field_product(Dh, Eh_i, phase_factor, mantissa, exponent)
        if Es_d !== nothing && Eh_d !== nothing
            return _checked_coefficients(Es_d, Eh_d)
        end
    end

    A = spreading_factor(s, sp)
    factor = A * phase_factor * exp(imag_k * s_eval)
    _number_isfinite(factor) || throw(DomainError(
        (k, s, sp),
        "propagation factor is non-finite at the requested parameters",
    ))
    return _checked_coefficients(Ds * Es_i * factor, Dh * Eh_i * factor)
end
