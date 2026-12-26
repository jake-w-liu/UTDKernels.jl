"""
Face-grazing continuation of the standard PEC four-term coefficient.

`pec_wedge_DsDh` is unchanged. This file adds a certified alternative path
that replaces the soft pairing G(φ−h)−G(φ+h) by an integral of G'.
"""

"""
    GrazingDomainError

Raised when a requested grazing continuation is outside its certified
branch-local domain or its quadrature does not converge, and no four-term
fallback was requested.
"""
struct GrazingDomainError <: Exception
    msg::String
end

Base.showerror(io::IO, e::GrazingDomainError) = print(io, "GrazingDomainError: ", e.msg)

"""
    GrazingIntervalReport

Certificate and diagnostics for one face-grazing continuation request.

Fields:

- `valid`: whether every analytic/domain condition is satisfied. Numerical
  quadrature convergence is checked separately by the evaluator.
- `face`: selected grazed face, `:o` or `:n`.
- `h`: nonnegative face-local source offset.
- `min_abs_sin_psi`: minimum cotangent-pole margin on the interval.
- `min_transition_argument`: minimum real transition argument ``kLa``.
- `signatures`: endpoint KP integer pairs for the two branch terms.
- `min_branch_distance`: minimum distance to a KP integer-branch boundary.
- `gprime_abs`: ``|G'(\\phi)|`` at the interval centre; diagnostic reports only.
- `degenerate_odd`: whether the centred odd coefficient is numerically degenerate.
- `reason`: empty for a valid request; otherwise the failed condition.
"""
struct GrazingIntervalReport
    valid::Bool
    face::Symbol
    h::Float64
    min_abs_sin_psi::Float64
    min_transition_argument::Float64
    signatures::Tuple{Tuple{Int,Int},Tuple{Int,Int}}
    min_branch_distance::Float64
    gprime_abs::Float64
    degenerate_odd::Bool
    reason::String
end

const _MAX_GAUSS_LEGENDRE_ORDER = 256

@inline function _validate_gauss_legendre_order(order::Int)
    1 <= order <= _MAX_GAUSS_LEGENDRE_ORDER || throw(ArgumentError(
        "Gauss–Legendre order must be between 1 and $(_MAX_GAUSS_LEGENDRE_ORDER)",
    ))
    return order
end

@inline function _validate_grazing_face(face::Symbol)
    face in (:auto, :o, :n) || throw(ArgumentError("face must be :auto, :o, or :n"))
    return face
end

# Report fields are Float64 diagnostics. Dual/other numbers contribute only
# their primal value so AD can pass through the continuation itself.
_primal_float(x::Integer) = Float64(x)
_primal_float(x::AbstractFloat) = Float64(x)
function _primal_float(x)
    hasproperty(x, :value) && return _primal_float(getproperty(x, :value))
    return Float64(real(x))
end

function gauss_legendre_nodes(order::Int)
    _validate_gauss_legendre_order(order)
    return _cached_gauss_legendre_rule(order; maximum_order=_MAX_GAUSS_LEGENDRE_ORDER)
end

function _phi_in_wedge(wedge::Wedge, ang::RayAngles)
    alpha = wedge.alpha
    phi = wrap_angle(ang.phi, alpha)
    if _primal_value(phi) <= DEFAULT_TRANSITION_TOL &&
       _primal_iszero(ang.phi - alpha)
        phi = phi + alpha
    end
    return phi
end

function _phip_from_faces(wedge::Wedge, ang::RayAngles)
    alpha = wedge.alpha
    phip = wrap_angle(ang.phip, alpha)
    # wrap_angle(α, α) = 0 aliases exact n-face incidence onto the o-face.
    # Recover the n-face offset from the unwrapped input, matching
    # `_effective_angles_for_kp`.
    near_n_raw = _primal_iszero(ang.phip - alpha)
    if _primal_value(phip) <= DEFAULT_TRANSITION_TOL && near_n_raw
        # Preserve the signed local source-angle tangent at the exact seam.
        # Snapping to `zero(phip)` gives the right value but erases ForwardDiff
        # partials and falsely reports a zero one-sided n-face derivative.
        return (alpha, alpha - ang.phip)
    end
    return (phip, alpha - phip)
end

"""
    grazing_local_angles(wedge, ang; face=:auto)

Map a request onto an o-face-measured pair `(φ_loc, h)` and the grazed face.
PEC n-face incidence is mirrored to the o-face of the same wedge. `face` may be
`:auto`, `:o`, or `:n`; `:auto` selects the nearer face. The returned named tuple
has fields `face`, `phi`, and `h`.
"""
function grazing_local_angles(wedge::Wedge, ang::RayAngles; face::Symbol=:auto)
    _validate_grazing_face(face)
    alpha = wedge.alpha
    phi = _phi_in_wedge(wedge, ang)
    h_o, h_n = _phip_from_faces(wedge, ang)
    chosen = face === :auto ?
             (_primal_value(h_n) < _primal_value(h_o) ? :n : :o) : face
    if chosen === :n
        return (face=:n, phi=alpha - phi, h=h_n)
    end
    return (face=:o, phi=phi, h=h_o)
end

function _term_N(beta::Real, sigma::Int, n::Real)
    return kp_Nj(beta, sigma, n)
end

function _branch_signature(beta::Real, n::Real)
    return (_term_N(beta, +1, n), _term_N(beta, -1, n))
end

@inline function _branch_local_transition_detuning(beta, sigma::Int, N::Int, n)
    _kp_reduce_image(N,n) && return _kp_high_numerator(beta,sigma,N,n,nothing,true)
    u = _kp_image_offset(beta, N, n)
    T = typeof(float(_primal_value(u)))
    πT = zero(u) + T(π)
    target = sigma == +1 ? πT : -πT
    return -sigma * (u - target) / (2 * n)
end

@inline function _transition_value_from_sqrt(sqrtX)
    z = exp(+im * π / 4) * sqrtX
    scaled_erfcx = try
        erfcx(z)
    catch err
        err isa MethodError || rethrow()
        throw(ArgumentError(
            "branch-local kernel does not support square-root argument " *
            "$(typeof(sqrtX)): erfcx is unavailable for $(typeof(z))",
        ))
    end
    F = sqrt(π) * sqrtX * exp(+im * π / 4) * scaled_erfcx
    _number_isfinite(F) || throw(DomainError(
        sqrtX,
        "transition function is non-finite at the requested square-root argument",
    ))
    return F
end

# On a remote image ψ = σNπ + δ. The parity cancels within a
# cotangent, but is needed when sines from different images multiply.
@inline function _grazing_isolated_angle(beta,s,N,alpha)
    b,a=_primal_value(beta),_primal_value(alpha)
    if b isa Float64 && a isa Float64 && abs(N)<maxintfloat(Float64) &&
       _grazing_term_is_reduced(b,s,a,N)
        # The public grazing kernel takes the represented opening α
        # as its input. At an isolated pole, rounding α/π first can
        # move the pole through the query. Keep the angular tangent.
        distance,nu=_grazing_pole_distance(b,s,a)
        if nu==s*N
            live=_grazing_with_primal(s*beta-2alpha*nu,distance)
            return (Float64(pi)*live)/(2alpha)
        end
    end
    return nothing
end

@inline function _grazing_image_angle(beta,s,N,n,alpha)
    d = _grazing_isolated_angle(beta,s,N,alpha)
    return d === nothing ? _kp_high_numerator(beta,s,N,n,nothing,true) : d
end

@inline function _grazing_sine(beta,s,n,alpha=n*pi)
    N=kp_Nj(beta,s,n)
    if _kp_reduce_image(N,n)
        d=_grazing_image_angle(beta,s,N,n,alpha)
        return isodd(N) ? -sin(d) : sin(d)
    end
    return sin(cotangent_arg(beta,s,n))
end

# A reduced binary64 pole takes the input α as exact. All factors of
# a single far-field identity must then use α, including its numerator.
# Mirrored and unresolved high orders retain the represented n.
@inline function _grazing_opening_pair(beta,n,alpha)
    b,a,h=_primal_value.((beta,alpha,n))
    b isa Float64 && a isa Float64 && !_kp_binary_power(h) || return false
    # On the phase scale, reducing a rounded opening shifts a pole by
    # O(eps/α). Widen when that can lose half the significant bits.
    # Distances to the nearest integers give min |π ± β − 2αN|/2α.
    u,v=Float64(pi)/(2a),b/(2a)
    abs(abs(u-round(u))-abs(v-round(v)))<=16sqrt(eps())*max(1.,u) || return false
    for s in (-1,1)
        N=kp_Nj(b,s,h)
        if abs(N)<maxintfloat(Float64) && _grazing_term_is_reduced(b,s,a,N) &&
           last(_grazing_pole_distance(b,s,a))==s*N
            return true
        end
    end
    return false
end

# Near a second zero (β ≈ α), forming sin(β/n) from a rounded quotient
# also loses the derivative. Keep φ ± h together through the reduction.
@inline function _grazing_far_chart(phi,h,n,alpha)
    _grazing_opening_pair(phi-h,n,alpha) && return :opening
    !_primal_iszero(h) && _grazing_opening_pair(phi+h,n,alpha) && return :opening
    p=_primal_value(phi/n)
    return abs(p)>1 && abs(sin(p))<=sqrt(eps(Float64)) &&
           !_kp_binary_power(_primal_value(n)) ? :index : :ordinary
end

@noinline function _grazing_far_identity(phi,h,n,alpha,chart,part)
    bits=max(256,2maximum(x->precision(float(_primal_value(x))),(phi,h,n,alpha))+128)
    return _shadow_stable_wide_value(typeof(phi+h+n),bits,"grazing far field") do
        p,t=_faddeeva_widen_bigfloat.((phi,h))
        r=chart===:opening ? _faddeeva_widen_bigfloat(alpha)/big(pi) : _faddeeva_widen_bigfloat(n)
        den(b)=sin((big(pi)+b)/(2r))*sin((big(pi)-b)/(2r))
        m=den(p-t)
        g=sin(big(pi)/r)/m
        part===:pair && return g
        part===:slope && return g*sin(p/r)/(2r*m)
        q=den(p+t)
        return part===:soft ? -g*sin(p/r)*sin(t/r)/q : g+sin(big(pi)/r)/q
    end
end

# The α-pole can lie inside an interval that misses the n-pole. Keep
# the centre and half-width separate until after the pole subtraction.
@noinline function _grazing_opening_bounds(phi,h,alpha,sigma,N)
    return setprecision(BigFloat,256) do
        p,t,a=BigFloat.(_primal_value.((phi,h,alpha)))
        d=big(pi)+sigma*p-2sigma*a*N
        Float64((d-sigma*t)*big(pi)/(2a)), Float64((d+sigma*t)*big(pi)/(2a))
    end
end

# G∞ = sin(π/n) / [sin(ψ+)sin(ψ−)]. Forming the numerator directly
# preserves its zero and the derivative of G∞ at a nondiffracting angle.
function _grazing_far_pair(beta,n,alpha,derivative)
    b,h,_=promote(beta,n,0.0)
    chart=_grazing_far_chart(b,zero(b),h,alpha)
    chart!==:ordinary && return complex(_grazing_far_identity(b,zero(b),h,alpha,chart,
                                                              derivative ? :slope : :pair))
    u,v=_grazing_sine(b,1,h,alpha),_grazing_sine(b,-1,h,alpha)
    (_primal_iszero(u) || _primal_iszero(v)) && throw(GrazingDomainError(
        "infinite-distance kernel is at a cotangent pole; use pec_wedge_DsDh"))
    # Each sine can be nonzero while their product rounds to zero.
    g=_stable_sin_pi_over_n(h)/u/v
    return complex(derivative ? g*sin(b/h)/(2h)/u/v : g)
end

# For a binary floating-point opening with integer 1/n, each
# incident pair has opposite offsets and identical transition factors.
# Its sum vanishes for every interior β, even when either term's
# derivative overflows. Retain the live n-dependence for opening jets.
@inline function _grazing_zero_pair(beta,n)
    _number_contains_ad(n) && return false
    n<=0.5 && _kp_binary_power(n) || return false
    _primal_iszero(beta) && throw(GrazingDomainError(
        "the branch-local kernel is at a separate UTD transition; use pec_wedge_DsDh"))
    return true
end

@inline function _grazing_subnormal(x)
    t = _primal_value(x)
    return t isa Union{Float16,Float32,Float64} && issubnormal(t)
end

# A negative physical difference is the exchange of two rays.
# Adding a full period can move the rounded angle across a pole.
# Only inputs outside the physical chart need periodic reduction.
@inline function _grazing_beta(beta,alpha)
    beta=_signed_integer(beta)
    b=_primal_value(beta)
    -_primal_value(alpha)<=b<0 && return -beta,-1
    return wrap_angle(beta,2alpha),1
end

# A low order can also require reduction. Rounding the two large
# factors independently leaves a spurious O(eps/δ²) term in G′.
# For a narrow opening the represented n defines the image. Use it
# for both factors and for the slope, even when β has more bits.
@inline function _grazing_term_phase(beta, sigma, N, n, alpha)
    if _kp_reduce_image(N,n)
        return _grazing_image_angle(beta,sigma,N,n,alpha), true
    end
    if _primal_value(n) isa Union{Float16,Float32} &&
       _primal_value(beta) isa Union{Float16,Float32,Float64}
        d = _branch_local_transition_detuning(beta, sigma, N, n)
        _primal_iszero(d) && throw(GrazingDomainError(
            "the branch-local kernel is at a separate UTD transition; use pec_wedge_DsDh"))
        return _kp_low_detuning(beta, sigma, N, n, Float64(_primal_value(beta)), 0.0), true
    end
    psi = cotangent_arg(beta,sigma,n)
    # Preserve the public pole at an exactly zero argument. At any
    # resolved, isolated pole use d = ψ - σNπ for both factors. Since
    # 2nd = π - σ(2αN - β), a = 2 sin²(nd) on either side of the pole.
    if !_primal_iszero(psi)
        d = _grazing_isolated_angle(beta,sigma,N,alpha)
        d === nothing || return d, true
    end
    return psi, false
end

"""
    two_term_kernel(beta, wedge, k, L)

G(β) = Σ_σ cot(ψ_σ) F(k L a_σ) on the current nearest-integer branch.

`beta` is reduced with the exact period `2wedge.alpha` before branch and
trigonometric evaluation, preserving accuracy for large finite angles.

`k` must be a valid positive-real-part wavenumber and `L` must be positive
(or `+Inf`). A separate transition or cotangent pole raises
[`GrazingDomainError`](@ref).
"""
function two_term_kernel(beta::Real, wedge::Wedge, k::Number, L::Number)
    _validate_wavenumber(k)
    _validate_effective_L(L)
    beta,_ = _grazing_beta(beta,wedge.alpha)
    n = wedge_n(wedge)
    _grazing_zero_pair(beta,n) && return complex(zero(beta)+zero(n)+zero(k)+zero(L)+0.0)
    isinf(L) && _kp_reciprocal_chart(_primal_value(n)) && return _grazing_far_pair(beta,n,wedge.alpha,false)
    function one_term(sigma::Int)
        N = kp_Nj(beta, sigma, n)
        psi, high = _grazing_term_phase(beta, sigma, N, n, wedge.alpha)
        a = high ? 2sin(n*psi)^2 : kp_aj(beta, N, n)
        if high && !_primal_iszero(psi) && abs(_primal_value(psi))<=0.25
            return _cot_F_regularized(psi,a,k,L;n,detuning=psi,transition_threshold=0.25)
        end
        kL = _kp_transition_scale(k, L)
        x = kL * a
        sψ = sin(psi)
        x_real_primal = _primal_value(real(x))
        tiny = k isa Real && L isa Real && (_grazing_subnormal(kL) || _grazing_subnormal(x))
        if tiny || !(x_real_primal > zero(x_real_primal)) || _primal_iszero(sψ)
            # A subnormal intermediate loses significant bits before the
            # square root, even when the root itself has normal magnitude.
            if k isa Real && L isa Real &&
               _primal_value(k) > zero(_primal_value(k)) &&
               _primal_value(L) > zero(_primal_value(L)) &&
               _primal_value(a) > zero(_primal_value(a)) && !_primal_iszero(sψ)
                k_eval, L_eval, a_eval = promote(float(k), float(L), float(a))
                sqrtX = _scaled_sqrt_product(k_eval, L_eval, a_eval)
                if !_primal_iszero(sqrtX)
                    detuning = _branch_local_transition_detuning(beta, sigma, N, n)
                    return _cot_F_regularized(psi, a, k, L; n, detuning)
                end
            end
            throw(GrazingDomainError(
                "the branch-local kernel is at a separate UTD transition; use pec_wedge_DsDh",
            ))
        end
        return (cos(psi) / sψ) * F_utd(x)
    end
    return one_term(+1) + one_term(-1)
end

# Accurately reduced arguments of one kernel-derivative term.
#
# Beside a shadow or reflection boundary one term of G' has a cotangent pole next to a
# transition zero. Its two products are large and cancel, so G' stays moderate, yet it
# needs psi and the transition detuning with small relative errors. The binary64 sums
# pi + sigma*beta and 2*n*pi*N - beta have small absolute errors only, which leaves a
# relative error near eps/delta^2 at a distance delta. With n = alpha/pi, two identities
# remove that loss and leave eps/delta:
#
#   psi - nu*pi   = (pi/(2*alpha)) * (pi + sigma*beta - 2*alpha*nu)
#   v - (2m+1)*pi = 2*alpha*N - beta - (2m+1)*pi =: w
#
# Each right-hand sum contains only the binary64 alpha and beta and a two-word pi, so
# two-word accumulation keeps the relative accuracy of a small result down to distances
# near the tail of that pi. The cotangent has period pi, a = 1 + cos(v) = 2*sin(w/2)^2,
# and sin(v) = -sin(w). Away from a boundary nothing cancels this way, and the
# branch-local arguments are kept because sin(u) stays exact where sin(w) with |w| near
# pi would not. At the window edge the unreduced error is about 16 eps, so the switch
# has no visible effect.
const _GRAZING_REDUCTION_WINDOW = 0.25
# Relative difference of the two pole distances below which the terms count as mirrored.
# Unequal distances at alpha = 0.979*pi differ by a factor of 27 and need the reduction;
# the mirrored rows that lost convergence with it differ by at most 4e-3.
const _GRAZING_MIRROR_TOLERANCE = 1 / 64

# Add one binary64 word to a two-word value. Cancellation can leave `hi` smaller than
# `lo`, so the renormalization uses the two-sum that does not depend on their order.
@inline function _grazing_accumulate(hi::Float64, lo::Float64, value::Float64)
    sum_value = hi + value
    shift = sum_value - hi
    error_term = (hi - (sum_value - shift)) + (value - shift)
    tail = error_term + lo
    total = sum_value + tail
    total_shift = total - sum_value
    return total, (sum_value - (total - total_shift)) + (tail - total_shift)
end

@inline function _grazing_accumulate_product(hi::Float64, lo::Float64, a::Float64, b::Float64)
    product = a * b
    hi, lo = _grazing_accumulate(hi, lo, product)
    return _grazing_accumulate(hi, lo, fma(a, b, -product))
end

# pi + sigma*beta - 2*alpha*nu as one binary64 number, with nu the nearest pole index.
@inline function _grazing_pole_distance(beta::Float64, sigma::Int, alpha::Float64)
    pi_hi, pi_lo = _face_edge_pi_parts(alpha)
    signed_beta = sigma * beta
    # The index only selects a period, so a binary64 estimate is enough.
    nu = round((pi_hi + signed_beta) / (2 * alpha))
    hi, lo = _grazing_accumulate(pi_hi, pi_lo, signed_beta)
    hi, _ = _grazing_accumulate_product(hi, lo, -2 * alpha, nu)
    return hi, nu
end

# v - (2m+1)*pi for the odd multiple nearest v. Any odd multiple satisfies the identities
# for a and sin(v), so a binary64 estimate of the nearest one is enough.
@inline function _grazing_transition_offset(beta::Float64, N::Int, alpha::Float64)
    pi_hi, pi_lo = _face_edge_pi_parts(alpha)
    odd = 2 * round((2 * alpha * N - beta) / (2 * pi_hi) - 0.5) + 1
    hi, lo = _grazing_accumulate_product(0.0, 0.0, 2 * alpha, Float64(N))
    hi, lo = _grazing_accumulate(hi, lo, -beta)
    hi, lo = _grazing_accumulate_product(hi, lo, -pi_hi, odd)
    hi, _ = _grazing_accumulate(hi, lo, -odd * pi_lo)
    return hi
end

# Distance of psi from its nearest pole, from binary64 arithmetic.
@inline function _grazing_pole_gap(beta::Float64, sigma::Int, alpha::Float64, pi_hi::Float64)
    position = (pi_hi + sigma * beta) / (2 * alpha)
    return abs(position - round(position)) * pi_hi
end

# Whether this term sits beside a boundary and its partner term does not mirror it.
#
# A selected term has nonzero two-word sums. An exact zero needs the low bits of the tail of
# pi to cancel, and only a beta below the rounding of pi can do that. Such a beta makes the
# two pole gaps equal, so the mirror clause below refuses it.
#
# The two pole distances sum to 2*(pi - alpha*m) and differ by 2*(beta - alpha*l) for
# integers m and l, so two nearly equal distances occur only near a nondiffracting angle
# alpha = pi/m or near beta = alpha*l, where G' is odd. The terms then nearly cancel.
# The branch-local arguments round to one value across nearby beta there, which gives the
# adaptive continuation a smooth integrand at tiny h. Reduced terms would expose rounding
# noise as scatter between its nodes, and the resulting refusal would send the router to
# the four-term form, which is far less accurate at tiny h. The branch-local arguments
# also return the exact cancellation at exact nondiffracting angles.
@inline function _grazing_term_is_reduced(beta::Float64, sigma::Int, alpha::Float64, N::Int)
    pi_hi = _face_edge_pi_parts(alpha)[1]
    gap = _grazing_pole_gap(beta, sigma, alpha, pi_hi)
    gap < _GRAZING_REDUCTION_WINDOW || return false
    mirror_gap = _grazing_pole_gap(beta, -sigma, alpha, pi_hi)
    abs(gap - mirror_gap) <= _GRAZING_MIRROR_TOLERANCE * max(gap, mirror_gap) && return false
    zero_position = (2 * alpha * N - beta) / (2 * pi_hi) - 0.5
    return abs(zero_position - round(zero_position)) * 2 * pi_hi < _GRAZING_REDUCTION_WINDOW
end

# Replace only the primal of an argument. An AD carrier keeps its partials, so the
# reduction changes no route, and the tangent of the reduced form keeps the relative
# accuracy of its small primal.
@inline _grazing_with_primal(generic::Float64, primal::Float64) = primal
@inline _grazing_with_primal(generic::Real, primal::Float64) =
    (generic - _primal_value(generic)) + primal

# Derivative of sin(x)/x on |x| ≤ 1/4. Consecutive terms have
# ratio −x²/(2j(2j+3)); retain the derivative orders carried by AD.
@inline function _grazing_sinc_prime(x)
    term=-x/3
    total=term
    for j in 1:(_shadow_ad_depth(x)+cld(precision(float(_primal_value(x)))+8,6))
        term *= -x*x/(2j*(2j+3))
        total += term
    end
    return total
end

# At a nonzero pole offset d, the two differentiated products are
# individually O(1/d). Differentiate their regular continuation instead.
# H=n cos(d) sinc(nd)/sinc(d) and d′=σ/(2n).
function _grazing_local_derivative(d,n,sigma,root)
    t=n*d
    side=_primal_value(d)<0 ? -1 : 1
    z=(1+im)*(root*(side*sin(t)))
    b,a=_sin_over_argument(t),_sin_over_argument(d)
    h=cos(d)*b/a
    dh=(-sin(d)*b+cos(d)*n*_grazing_sinc_prime(t)-h*_grazing_sinc_prime(d))/a
    value=erfcx(z)
    slope=2z*value-2/sqrt(π)
    return side*(1+im)*(sigma*sqrt(π)/2)*root*
           (dh*value+(1+im)*(side*n*h*root*cos(t))*slope)
end

"""
    two_term_kernel_derivative(beta, wedge, k, L)

dG/dβ on a fixed nearest-integer branch. Uses u' = −1 and a' = sin(u).
`beta` is reduced with period `2wedge.alpha` while retaining its local AD
tangent. Beside a shadow or reflection boundary whose partner term does not mirror
it, binary64 `wedge.alpha` and the reduced `beta` are taken as exact and the pole and
transition distances are formed from them with a two-word π. A `beta` outside the
period therefore carries the rounding of its reduction.
The certified derivative requires real `k` and `L`; use `pec_wedge_DsDh` for
complex media.
"""
function two_term_kernel_derivative(beta::Real, wedge::Wedge, k::Number, L::Number)
    if !(k isa Real && L isa Real)
        throw(GrazingDomainError(
            "kernel derivative requires real k and L; use pec_wedge_DsDh for complex media",
        ))
    end
    _validate_wavenumber(k)
    _validate_effective_L(L)

    beta,orientation = _grazing_beta(beta,wedge.alpha)
    n = wedge_n(wedge)
    _grazing_zero_pair(beta,n) && return complex(zero(beta)+zero(n)+zero(k)+zero(L)+0.0)
    isinf(L) && _kp_reciprocal_chart(_primal_value(n)) && return orientation*_grazing_far_pair(beta,n,wedge.alpha,true)
    beta_primal = _primal_value(beta)
    alpha_primal = _primal_value(wedge.alpha)
    # Other float types keep the branch-local arithmetic, because the two-word sums are
    # defined for binary64 words.
    reduce_arguments = beta_primal isa Float64 && alpha_primal isa Float64
    function one_term(sigma::Int)
        N = kp_Nj(beta, sigma, n)
        psi, high = _grazing_term_phase(beta, sigma, N, n, wedge.alpha)
        a = high ? 2sin(n*psi)^2 : kp_aj(beta, N, n)
        if high && !_primal_iszero(psi) && abs(_primal_value(psi))<=0.25
            root=sqrt(k+0.0)*sqrt(L+0.0)
            if abs(_primal_value(root*sin(n*psi)))<=sqrt(PASSIVE_LARGE_RADIUS/2)
                return _grazing_local_derivative(psi,n,sigma,root)
            end
        end
        sψ = sin(psi)
        if !(_primal_value(a) > 0) || _primal_iszero(sψ)
            throw(GrazingDomainError(
                "kernel derivative is singular/non-smooth at a separate UTD transition",
            ))
        end
        da = high ? sigma*sin(2*(n+0.0)*psi) : sin(_kp_image_offset(beta, N, n))
        if !high && reduce_arguments && _grazing_term_is_reduced(beta_primal, sigma, alpha_primal, N)
            distance, nu = _grazing_pole_distance(beta_primal, sigma, alpha_primal)
            detuning = _grazing_transition_offset(beta_primal, N, alpha_primal)
            # The carriers supply the tangents of the two sums; pi stays a constant.
            pole_numerator = _grazing_with_primal(
                sigma * beta - 2 * wedge.alpha * nu, distance,
            )
            psi = (_face_edge_pi_parts(alpha_primal)[1] * pole_numerator) / (2 * wedge.alpha)
            w = _grazing_with_primal(2 * wedge.alpha * N - beta, detuning)
            half_sine = sin(w / 2)
            a = 2 * half_sine * half_sine
            da = -sin(w)
            sψ = sin(psi)
        end
        dψ = sigma / (2 * (high ? n+0.0 : n))
        kL = _kp_transition_scale(k, L)
        x = kL * a
        if isinf(real(x))
            # Far-field limit L → ∞: F(x) → 1 and cot(ψ)·F'(x)·(kL)·a' → 0
            # because F'(x) ~ O(x^{-2}), so F'(kLa)·kL ~ 1/(kL·a²) → 0. Only the
            # −ψ'/sin²ψ term survives, giving the exact infinite-distance dG_∞/dβ.
            return complex(-dψ / (sψ * sψ))
        end
        cotψ = cos(psi) / sψ
        if _primal_iszero(x) || _grazing_subnormal(kL) || _grazing_subnormal(x)
            k_eval, L_eval, a_eval = promote(float(k), float(L), float(a))
            sqrtX = _scaled_sqrt_product(k_eval, L_eval, a_eval)
            !_primal_iszero(sqrtX) || throw(GrazingDomainError(
                "kernel derivative is singular/non-smooth at a separate UTD transition",
            ))
            # Recover √(kLa) before the small product loses precision.
            # From F'=(i+1/(2x))F-i and x'=kL·a', evaluate the exact rearrangement
            # F' x' = F a'/(2a) + i(kL)a'(F-1) without dividing by x.
            F = _transition_value_from_sqrt(sqrtX)
            dF_dβ = F * da / (2 * a) + im * kL * da * (F - one(F))
            return -dψ * F / (sψ * sψ) + cotψ * dF_dβ
        end

        # Preserve the established operation order at ordinary scales. Beside a
        # boundary the arguments above are reduced, and the underflow branch above
        # changes the arithmetic of this expression.
        F = F_utd(x)
        Fp = F_utd_prime(x)
        return -dψ * F / (sψ * sψ) + cotψ * Fp * kL * da
    end
    return orientation*(one_term(+1) + one_term(-1))
end

function _contains_lattice_point(lo::Real, hi::Real, offset::Real, period::Real)
    if lo > hi
        lo, hi = hi, lo
    end
    m_lo = ceil((lo - offset) / period)
    m_hi = floor((hi - offset) / period)
    return m_lo <= m_hi
end

function _distance_to_half_integer(q::Real)
    return abs((q - floor(q)) - 0.5)
end

function _minimum_term_margins(beta_lo, beta_hi, sigma::Int, n::Real, N::Int, kL,phi,h,alpha)
    # The certificate and the evaluated phase must use the same period.
    # A low-precision π can hide an exact pole at an interval endpoint.
    T = typeof(float(real(_kp_angular_operand(n, beta_lo))))
    πT = T(π)
    if _kp_reduce_image(N,n)
        # Keep both endpoints on N. A far-field interval can cross the
        # half-period branch cut but only a multiple of π is a pole.
        lo=_kp_high_numerator(beta_lo,sigma,N,n,nothing,true)
        hi=_kp_high_numerator(beta_hi,sigma,N,n,nothing,true)
        if _grazing_opening_pair(beta_lo,n,alpha) || _grazing_opening_pair(beta_hi,n,alpha)
            lo,hi=_grazing_opening_bounds(phi,h,alpha,sigma,N)
        end
        pole=_contains_lattice_point(lo,hi,zero(T),πT)
        d=min(abs(lo),abs(hi))
        m=pole ? zero(T) : min(abs(sin(lo)),abs(sin(hi)))
        a=pole ? zero(T) : 2sin((n+0.0)*d)^2
        gap=2n*max(zero(T),πT/2-max(abs(lo),abs(hi)))
        return m, iszero(a) ? zero(a) : kL*a, gap
    end
    psi_lo = (πT + sigma * beta_lo) / (2n)
    psi_hi = (πT + sigma * beta_hi) / (2n)
    u_lo = _kp_image_offset(beta_hi, N, n, πT)
    u_hi = _kp_image_offset(beta_lo, N, n, πT)
    # The normalized ψ can round one ulp away from a pole even when
    # the represented image numerator vanishes. Check it before division.
    min_sin = if u_lo <= sigma * πT <= u_hi ||
                 _contains_lattice_point(psi_lo, psi_hi, zero(T), πT)
        zero(T)
    else
        min(abs(sin(psi_lo)), abs(sin(psi_hi)))
    end

    min_a = if _contains_lattice_point(u_lo, u_hi, πT, 2πT)
        zero(T)
    else
        min(2 * cos(u_lo / 2)^2, 2 * cos(u_hi / 2)^2)
    end

    scale = 2n * πT
    q_lo = (beta_lo + sigma * πT) / scale
    q_hi = (beta_hi + sigma * πT) / scale
    branch_distance = if _contains_lattice_point(q_lo, q_hi, T(0.5), one(T))
        zero(T)
    else
        scale * min(_distance_to_half_integer(q_lo), _distance_to_half_integer(q_hi))
    end
    return min_sin, kL * min_a, branch_distance
end

function _empty_report(face::Symbol, h, reason::String)
    return GrazingIntervalReport(
        false, face, _primal_float(h), 0.0, 0.0, ((0, 0), (0, 0)), 0.0, 0.0, false, reason,
    )
end

@inline function _valid_grazing_margin(value::Real)
    value_primal = _primal_value(value)
    return !isnan(value_primal) && value_primal >= zero(value_primal)
end

@inline function _validate_grazing_margin(value::Real, name::AbstractString)
    _valid_grazing_margin(value) ||
        throw(DomainError(value, "$name must be nonnegative and not NaN"))
    return value
end

"""
    grazing_interval_report(wedge, ang, k, L;
        face=:auto,
        transition_margin=1e-3,
        x_margin=1e-8,
        branch_margin=64eps(Float64),
        gprime_reltol=1e-12,
        allow_interior=false,
        allow_infinite_L=false)

Certify that the local interval [φ−h, φ+h] stays inside (0, α), keeps both KP
integers fixed, and avoids cotangent poles and vanishing transition arguments.
This report certifies the analytic domain only; the production continuation
separately refines its quadrature to the requested numerical tolerance.
Invalid wavenumbers or safety margins return a report with `valid == false`.
`face` is `:auto`, `:o`, or `:n`. Interior wedges and `L=Inf` require their
corresponding `allow_*` opt-ins. Invalid `face` values raise `ArgumentError`.
"""
function grazing_interval_report(
    wedge::Wedge,
    ang::RayAngles,
    k::Number,
    L::Number;
    face::Symbol=:auto,
    transition_margin::Real=1.0e-3,
    x_margin::Real=1.0e-8,
    branch_margin::Real=64 * eps(Float64),
    gprime_reltol::Real=1.0e-12,
    allow_interior::Bool=false,
    allow_infinite_L::Bool=false,
)
    loc = grazing_local_angles(wedge, ang; face)
    return _interval_report_local(
        wedge, loc.phi, loc.h, loc.face, k, L;
        transition_margin, x_margin, branch_margin, gprime_reltol,
        allow_interior, allow_infinite_L,
    )
end

function _interval_report_local(
    wedge::Wedge,
    phi,
    h,
    face::Symbol,
    k,
    L;
    transition_margin::Real=1.0e-3,
    x_margin::Real=1.0e-8,
    branch_margin::Real=64 * eps(Float64),
    gprime_reltol::Real=1.0e-12,
    include_gprime::Bool=true,
    allow_interior::Bool=false,
    allow_infinite_L::Bool=false,
)
    alpha = wedge.alpha
    h_primal = _primal_value(h)
    if !(h_primal >= 0 && isfinite(h_primal))
        return _empty_report(face, 0, "h must be finite and nonnegative")
    end
    # The certificate margins (|sin ψ|, kL·a, branch distance) are real
    # comparisons and the soft path integrates F' (defined for real argument).
    # A complex-typed k or L cannot be ordered against the real margins, so a
    # complex request is refused here instead of crashing on `min`/`<`. The
    # complex-capable four-term baseline remains available via `pec_wedge_DsDh`.
    if !(k isa Real && L isa Real)
        return _empty_report(
            face, h,
            "continuation certificate requires real k and L; use pec_wedge_DsDh for complex media",
        )
    end
    k_primal = _primal_value(k)
    if !(isfinite(k_primal) && k_primal > zero(k_primal))
        return _empty_report(face, h, "continuation requires a finite positive wavenumber k")
    end
    for (value, name) in (
        (transition_margin, "transition_margin"),
        (x_margin, "x_margin"),
        (branch_margin, "branch_margin"),
        (gprime_reltol, "gprime_reltol"),
    )
        _valid_grazing_margin(value) ||
            return _empty_report(face, h, "$name must be nonnegative and not NaN")
    end
    # The paper method is stated for exterior wedges π < α ≤ 2π. The identity
    # Ds = C[G(φ−h) − G(φ+h)] = −C h ∫ G'(φ+hξ)dξ holds for any 0 < α ≤ 2π, and
    # the pole/branch/transition margins below certify correctness independent of
    # α, so the robust dispatcher enables interior wedges via `allow_interior`.
    alpha_primal = _angular_primal(alpha)
    alpha_lower_ok = allow_interior ? (alpha_primal > zero(alpha_primal)) :
                     (alpha_primal > _typed_pi(alpha))
    if !(alpha_lower_ok && alpha_primal <= _typed_two_pi(alpha))
        return _empty_report(
            face, h,
            allow_interior ? "continuation requires 0 < α ≤ 2π" :
                             "continuation requires an exterior wedge π < α ≤ 2π",
        )
    end
    # Finite positive L is the default; the far-field limit L = +Inf is a valid
    # continuation (F → 1, and the F' term k L a' → 0) enabled via
    # `allow_infinite_L`. A non-positive or NaN L is always refused.
    L_primal = _primal_value(L)
    L_ok = allow_infinite_L ?
        (L_primal > zero(L_primal) && !isnan(L_primal)) :
        (L_primal > zero(L_primal) && isfinite(L_primal))
    if !L_ok
        return _empty_report(face, h, allow_infinite_L ?
            "continuation requires a positive common L (finite or +Inf)" :
            "continuation requires a finite positive common L")
    end
    interval_lo = _primal_value(phi - h)
    interval_hi = _primal_value(phi + h)
    if interval_lo <= zero(interval_lo) || interval_hi >= alpha_primal
        return _empty_report(face, h, "interval leaves the exterior angular region")
    end
    n = wedge_n(wedge)
    # Reflection about the stored face replaces β by 2α-β. The image
    # period is 2nπ in the ray precision. If α was stored more narrowly,
    # this substitution can cross the pole. Only at the face seam does
    # the original four-term problem already use the mirrored coordinates.
    if face === :n && !iszero(h_primal) && _kp_face_period_differs(wedge, h_primal)
        return _empty_report(face, h, "mirroring would change the image period")
    end
    beta_lo = phi - h
    beta_hi = phi + h
    # In the infinite-distance F → 1 limit, the soft coefficient reduces to an F-free closed
    # form that does not use the KP integer N or the distance parameter a, so the
    # branch and transition-argument tests do not apply; only the cotangent-pole
    # exclusion and the in-domain interval remain relevant.
    farfield = isinf(L)
    sig_lo = _branch_signature(beta_lo, n)
    sig_hi = _branch_signature(beta_hi, n)
    signatures = (sig_lo, sig_hi)
    if !farfield && sig_lo != sig_hi
        return GrazingIntervalReport(
            false, face, _primal_float(h), 0.0, 0.0, signatures, 0.0, 0.0, false,
            "KP integer branch changes inside interval",
        )
    end

    # Certification concerns the closed interval of values. A dual
    # comparison can use a tangent to break a tie at either endpoint.
    # Keep the original live angles for quadrature and the derivative.
    lo, hi, index, center, span, opening = _primal_value.((beta_lo,beta_hi,n,phi,h,alpha))
    kL = _kp_transition_scale(k_primal, _primal_value(L))
    min_sin = Inf
    min_x = Inf
    min_branch = Inf
    for (idx, sigma) in enumerate((+1, -1))
        smin, xmin, bmin = _minimum_term_margins(
            lo, hi, sigma, index, sig_lo[idx], kL, center, span, opening)
        min_sin = min(min_sin, smin)
        if !farfield
            min_x = min(min_x, xmin)
            min_branch = min(min_branch, bmin)
        end
    end
    if !farfield &&
       _primal_value(min_branch) <= _primal_value(branch_margin)
        return GrazingIntervalReport(
            false, face, _primal_float(h), _primal_float(min_sin), _primal_float(min_x),
            signatures, _primal_float(min_branch), 0.0, false,
            "KP integer branch boundary is too close",
        )
    end
    if _primal_value(min_sin) <= _primal_value(transition_margin)
        return GrazingIntervalReport(
            false, face, _primal_float(h), _primal_float(min_sin), _primal_float(min_x),
            signatures, _primal_float(min_branch), 0.0, false,
            "cotangent pole is too close",
        )
    end
    if _primal_value(min_x) <= _primal_value(x_margin)
        return GrazingIntervalReport(
            false, face, _primal_float(h), _primal_float(min_sin), _primal_float(min_x),
            signatures, _primal_float(min_branch), 0.0, false,
            "transition argument is too small",
        )
    end

    # G'(φ) and G(φ) are diagnostic-only (the `gprime_abs`/`degenerate_odd`
    # fields). The production evaluator computes the soft integral from the
    # quadrature nodes and never reads them, so it requests `include_gprime=false`
    # to skip one derivative and one kernel evaluation per certified call.
    if !include_gprime
        return GrazingIntervalReport(
            true, face, _primal_float(h), _primal_float(min_sin), _primal_float(min_x),
            signatures, _primal_float(min_branch), NaN, false, "",
        )
    end
    gprime = two_term_kernel_derivative(phi, wedge, k, L)
    G0 = two_term_kernel(phi, wedge, k, L)
    gabs = abs(gprime)
    # Use a unit reference when both G and G' are near an exact symmetry zero.
    # Scaling only by |G| (or eps) classifies roundoff-sized derivative noise as
    # nondegenerate precisely when the coefficient-relative metric is undefined.
    gabs_primal = _primal_value(gabs)
    scale_primal = max(one(gabs_primal), _primal_value(abs(G0)))
    degenerate = gabs_primal <= _primal_value(gprime_reltol) * scale_primal
    return GrazingIntervalReport(
        true, face, _primal_float(h), _primal_float(min_sin), _primal_float(min_x),
        signatures, _primal_float(min_branch), _primal_float(gabs), degenerate, "",
    )
end

function _soft_continuation(wedge::Wedge, phi, h, k, L, order::Int)
    C = pec_wedge_prefactor(k, wedge_n(wedge))
    _scalar_exact_zero(h) && return zero(C)
    nodes, weights = gauss_legendre_nodes(order)
    # Seed the accumulator from the first quadrature node. This evaluates the
    # integrand exactly `order` times (no throwaway warm-up call at φ) and gives
    # `acc` the integrand's element type from the start, so a Dual argument does
    # not force a ComplexF64→Complex{Dual} widening on the first `+=`.
    acc = weights[1] * two_term_kernel_derivative(phi + h * nodes[1], wedge, k, L)
    for i in 2:length(nodes)
        acc += weights[i] * two_term_kernel_derivative(phi + h * nodes[i], wedge, k, L)
    end
    return -C * h * acc
end

@inline function _validate_quadrature_tolerances(rtol::Real, atol::Real)
    rtol_primal = _primal_value(rtol)
    atol_primal = _primal_value(atol)
    isfinite(rtol_primal) && rtol_primal > zero(rtol_primal) || throw(DomainError(
        rtol,
        "quadrature_rtol must be finite and positive",
    ))
    isfinite(atol_primal) && atol_primal >= zero(atol_primal) || throw(DomainError(
        atol,
        "quadrature_atol must be finite and nonnegative",
    ))
    return rtol_primal, atol_primal
end

@inline function _validate_max_quadrature_order(order::Int, max_order::Int)
    3 <= max_order <= _MAX_GAUSS_LEGENDRE_ORDER || throw(ArgumentError(
        "max_order must be between 3 and $(_MAX_GAUSS_LEGENDRE_ORDER)",
    ))
    order <= max_order || throw(ArgumentError("order must not exceed max_order"))
    return max_order
end

@inline function _quadrature_primal_isfinite(value::Number)
    return isfinite(_primal_value(real(value))) && isfinite(_primal_value(imag(value)))
end

"""
    _soft_continuation_adaptive(wedge, phi, h, k, L, order, rtol, atol, max_order)

Evaluate the soft continuation with successively refined Gauss–Legendre
orders. At each level, the highest-order estimate must agree with both the
starting and intermediate orders within
`atol + rtol * max(abs(fine), abs(intermediate), abs(coarse))`. Requiring both
comparisons prevents an accidental agreement between two rules from being
accepted as convergence. The comparisons use primal values so the returned
estimate retains its automatic-differentiation arithmetic.
"""
function _soft_continuation_adaptive(
    wedge::Wedge,
    phi,
    h,
    k,
    L,
    order::Int,
    rtol::Real,
    atol::Real,
    max_order::Int;
    trace::Union{Nothing,Vector{Int}}=nothing,
)
    rtol_primal, atol_primal = _validate_quadrature_tolerances(rtol, atol)
    _validate_gauss_legendre_order(order)
    _validate_max_quadrature_order(order, max_order)

    # Keep room for two independent checks. When the requested starting order
    # is already at (or immediately below) max_order, begin lower rather than
    # accepting an unchecked maximum-order value.
    coarse_order = order <= max_order - 2 ? order : max(1, max_order ÷ 2)
    trace !== nothing && push!(trace, coarse_order)
    coarse = _soft_continuation(wedge, phi, h, k, L, coarse_order)
    _quadrature_primal_isfinite(coarse) || throw(GrazingDomainError(
        "grazing continuation quadrature produced a non-finite estimate",
    ))

    while true
        proposed_order = min(max(2 * coarse_order, coarse_order + 2), max_order)
        # Do not leave a final one-order gap, where no distinct intermediate
        # rule would fit between the current and maximum orders.
        fine_order = max_order - proposed_order == 1 ? max_order : proposed_order
        intermediate_order = coarse_order + (fine_order - coarse_order) ÷ 2
        trace !== nothing && push!(trace, intermediate_order)
        intermediate = _soft_continuation(
            wedge, phi, h, k, L, intermediate_order,
        )
        _quadrature_primal_isfinite(intermediate) || throw(GrazingDomainError(
            "grazing continuation quadrature produced a non-finite estimate",
        ))
        trace !== nothing && push!(trace, fine_order)
        fine = _soft_continuation(wedge, phi, h, k, L, fine_order)
        _quadrature_primal_isfinite(fine) || throw(GrazingDomainError(
            "grazing continuation quadrature produced a non-finite estimate",
        ))
        error_estimate = max(
            _primal_value(abs(fine - coarse)),
            _primal_value(abs(fine - intermediate)),
        )
        scale = max(
            _primal_value(abs(fine)),
            _primal_value(abs(intermediate)),
            _primal_value(abs(coarse)),
        )
        tolerance = atol_primal + rtol_primal * scale
        error_estimate <= tolerance && return fine

        if fine_order == max_order
            increase_order = max_order < _MAX_GAUSS_LEGENDRE_ORDER ?
                "increase max_order up to $(_MAX_GAUSS_LEGENDRE_ORDER), " : ""
            throw(GrazingDomainError(
                "grazing continuation quadrature did not converge by max_order=$(max_order) " *
                "(refinement difference=$(error_estimate), tolerance=$(tolerance)); " *
                increase_order *
                "relax the quadrature tolerances, or use on_fail=:four_term",
            ))
        end
        coarse = fine
        coarse_order = fine_order
    end
end

"""
    _stable_sin_pi_over_n(n)

sin(π/n) evaluated by argument reduction. Writing 1/n = m + r with m the
nearest integer gives sin(π/n) = (−1)^m sin(π(1 − mn)/n); the reduced argument
π(1 − mn)/n stays small near every nondiffracting angle n ≈ 1/m, so the sine is
not formed from a rounded argument near a multiple of π. `m` is taken from the
primal value so the reduction is branch-local under AD.
"""
function _stable_sin_pi_over_n(n)
    h=_primal_value(n)
    if inv(h)>=min(maxintfloat(typeof(float(h))),typemax(Int))
        bits=max(256,2precision(h)+128)
        answer = _shadow_stable_wide_value(typeof(n),bits,"grazing period") do
            nw=_faddeeva_widen_bigfloat(n)
            order=round(BigInt,inv(_primal_value(nw)),RoundNearest)
            (iseven(order) ? 1 : -1)*sinpi((1-order*nw)/nw)
        end
        return answer::typeof(n)
    end
    m = round(Int, _primal_value(1 / n), RoundNearest)
    # fma keeps the residual 1 - m*n correctly rounded: a pre-rounded m*n would
    # inject an absolute error of order ulp(1) into a residual as small as
    # ~1e-9 near n = 1/m, destroying the reduction's relative accuracy.
    return (iseven(m) ? 1 : -1) * sin(π * fma(-m, n, one(n)) / n)
end

"""
    _farfield_pec_DsDh(wedge, phi, h, k)

Exact infinite-distance (L → ∞, F → 1) soft and hard coefficients on an o-face-measured pair
`(phi, h)`. With F ≡ 1 the paired cotangent difference collapses in closed form,
    Ds_∞ = C Σ_σ sin(σ h / n) / P_σ,   P_σ = sin ψ_σ(φ−h) · sin ψ_σ(φ+h),
so no quadrature is needed. The σ difference can itself cancel near
nondiffracting angles n ≈ 1/m, so the implementation evaluates the algebraically
equal factored product
    Ds_∞ = −C sin(π/n) sin(φ/n) sin(h/n) / (P₊ P₋),
forming every small factor directly: sin(h/n) is the vanishing offset factor
rather than a difference of cotangents, and sin(π/n) is reduced around the
nearest nondiffracting angle. The remaining condition is a genuine cotangent
pole (a shadow or reflection boundary), where the request is refused. The hard
coefficient is the subtraction-free sum `C [G_∞(φ−h) + G_∞(φ+h)]` and has the
same pole exclusion.
"""
function _farfield_pec_DsDh(wedge::Wedge, phi, h, k)
    n = wedge_n(wedge)
    C = pec_wedge_prefactor(k, n)
    if _kp_reciprocal_chart(_primal_value(n))
        nf,pf,hf,_=promote(n,phi,h,0.0)
        chart=_grazing_far_chart(pf,hf,nf,wedge.alpha)
        if chart!==:ordinary
            component(part)=C*_grazing_far_identity(pf,hf,nf,wedge.alpha,chart,part)
            return _checked_coefficients(component(:soft),component(:hard))
        end
        bm,bp=pf-hf,pf+hf
        u,v=_grazing_sine(bm,1,nf,wedge.alpha),_grazing_sine(bm,-1,nf,wedge.alpha)
        r,t=_grazing_sine(bp,1,nf,wedge.alpha),_grazing_sine(bp,-1,nf,wedge.alpha)
        any(_primal_iszero,(u,v,r,t)) && throw(GrazingDomainError(
            "infinite-distance kernel is at a cotangent pole; use pec_wedge_DsDh"))
        scale=C*_stable_sin_pi_over_n(nf)
        return _checked_coefficients(-scale*sin(pf/nf)*sin(hf/nf)/u/v/r/t,scale/u/v+scale/r/t)
    end
    n = _kp_angular_operand(n, phi)
    acc_g = zero(C)
    p_plus = zero(C)
    p_minus = zero(C)
    for sigma in (+1, -1)
        psim = (π + sigma * (phi - h)) / (2n)
        psip = (π + sigma * (phi + h)) / (2n)
        sm = sin(psim)
        sp = sin(psip)
        if _primal_iszero(sm) || _primal_iszero(sp)
            throw(GrazingDomainError(
                "infinite-distance kernel is at a cotangent pole; use pec_wedge_DsDh",
            ))
        end
        if sigma == 1
            p_plus = sm * sp
        else
            p_minus = sm * sp
        end
        acc_g += cos(psim) / sm + cos(psip) / sp
    end
    acc_ds =
        -_stable_sin_pi_over_n(n) * sin(phi / n) * sin(h / n) /
        (p_plus * p_minus)
    return _checked_coefficients(C * acc_ds, C * acc_g)
end

"""
    pec_wedge_DsDh_grazing(wedge, ang, k, L;
        order=8,
        quadrature_rtol=1e-11,
        quadrature_atol=0,
        max_order=256,
        on_fail=:error,
        check_domain=true,
        face=:auto,
        transition_margin=1e-3,
        x_margin=1e-8,
        branch_margin=64eps(Float64),
        allow_interior=false,
        allow_infinite_L=false,
        convention=EXP_IWT)

Continuation of the four-term PEC pairing in KP transition-function form, which
replaces the subtraction of two nearly equal kernel values by an integral of G'.

- Soft: Ds = −C h ∫_{-1}^{1} G'(φ + h ξ) dξ after the interval certificate.
- Hard: Dh = C [G(φ−h) + G(φ+h)], which has no odd-pair cancellation.
- `pec_wedge_DsDh` is left unchanged for the four-term comparison and for AD
  through the original pairing.

Keyword `on_fail` is `:error` (default) or `:four_term`. Impedance wedges and
unequal transition distances are refused. `L = Inf` is refused by default and
enabled through `allow_infinite_L=true`, which uses the exact far-field closed
form. A small G'(φ) is reported on `grazing_interval_report` but does not block
the integral. The interval report certifies branch-local analytic validity, not
quadrature accuracy. `order` is the starting Gauss–Legendre order. The evaluator
refines it until the highest-order estimate agrees with two lower-order checks
within the requested absolute and relative tolerances, or fails at
`max_order`. Orders must lie in `1:256`, `max_order` in `3:256`, and
`order <= max_order`.

The integrand G' is itself a sum of signed products. Close to a face or a
nondiffracting wedge angle that sum can cancel, so the relative error can rise
well above rounding even inside the certified domain. At grazing offsets the
unrearranged subtraction in [`pec_wedge_DsDh`](@ref) is usually much less accurate,
but neither route has a uniform relative-error guarantee.
"""
function pec_wedge_DsDh_grazing(
    wedge::Wedge,
    ang::RayAngles,
    k::Number,
    L::Number;
    kwargs...,
)
    ds, dh, _ = _pec_wedge_DsDh_grazing_impl(wedge, ang, k, L; kwargs...)
    return (ds, dh)
end

"""
    GrazingEvalInfo

Evaluation diagnostics returned by [`pec_wedge_DsDh_grazing_info`](@ref).

Fields:

- `face`: grazed face used by the evaluation (`:o` or `:n`).
- `h`: nonnegative face-local source offset used by the evaluation.
- `orders`: Gauss–Legendre orders evaluated by the adaptive soft continuation,
  in evaluation order; empty when no quadrature ran (exact grazing, the
  infinite-distance closed form, or a fallback before refinement).
- `accepted_order`: order of the returned estimate; 0 when no quadrature ran.
- `derivative_calls`: total number of `two_term_kernel_derivative` evaluations
  made by the adaptive soft continuation.
- `converged`: whether the returned soft coefficient came from a converged
  continuation (`false` when `on_fail=:four_term` returned the baseline).
- `report`: the `GrazingIntervalReport` certificate for the request.
"""
struct GrazingEvalInfo
    face::Symbol
    h::Float64
    orders::Vector{Int}
    accepted_order::Int
    derivative_calls::Int
    converged::Bool
    report::GrazingIntervalReport
end

"""
    pec_wedge_DsDh_grazing_info(wedge, ang, k, L; kwargs...) -> (Ds, Dh, info)

Identical evaluation to [`pec_wedge_DsDh_grazing`](@ref), additionally
returning a [`GrazingEvalInfo`](@ref) that records the quadrature orders
evaluated, the accepted order, the number of kernel-derivative calls, whether
the continuation converged, and the interval certificate. `info.orders` lists
each rule the adaptive refinement evaluated; `info.derivative_calls` is their
sum, the total number of `G'` evaluations behind the soft estimate.
"""
function pec_wedge_DsDh_grazing_info(
    wedge::Wedge,
    ang::RayAngles,
    k::Number,
    L::Number;
    kwargs...,
)
    trace = Int[]
    ds, dh, loc, report, converged, quadrature_ran =
        _pec_wedge_DsDh_grazing_impl(wedge, ang, k, L; trace, kwargs...)
    accepted = quadrature_ran && converged && !isempty(trace) ? last(trace) : 0
    info = GrazingEvalInfo(
        loc.face, _primal_float(loc.h), trace, accepted, sum(trace), converged, report,
    )
    return (ds, dh, info)
end

# Shared implementation of the certified continuation. Returns the coefficient
# pair plus evaluation metadata: `(Ds, Dh, loc, report, converged,
# quadrature_ran)`. `converged` is false only when `on_fail=:four_term`
# returned the four-term baseline. `trace`, when supplied, collects the
# quadrature orders evaluated by the adaptive soft continuation.
function _pec_wedge_DsDh_grazing_impl(
    wedge::Wedge,
    ang::RayAngles,
    k::Number,
    L::Number;
    order::Int=8,
    quadrature_rtol::Real=1.0e-11,
    quadrature_atol::Real=0.0,
    max_order::Int=_MAX_GAUSS_LEGENDRE_ORDER,
    on_fail::Symbol=:error,
    check_domain::Bool=true,
    face::Symbol=:auto,
    transition_margin::Real=1.0e-3,
    x_margin::Real=1.0e-8,
    branch_margin::Real=64 * eps(Float64),
    allow_interior::Bool=false,
    allow_infinite_L::Bool=false,
    convention::PhasorConvention=EXP_IWT,
    trace::Union{Nothing,Vector{Int}}=nothing,
)
    convention.sgn == +1 || error("Only exp(+iωt) convention is supported")
    on_fail in (:error, :four_term) ||
        throw(ArgumentError("on_fail must be :error or :four_term"))
    _validate_gauss_legendre_order(order)
    _validate_quadrature_tolerances(quadrature_rtol, quadrature_atol)
    _validate_max_quadrature_order(order, max_order)
    _validate_grazing_face(face)
    _validate_grazing_margin(transition_margin, "transition_margin")
    _validate_grazing_margin(x_margin, "x_margin")
    _validate_grazing_margin(branch_margin, "branch_margin")
    _validate_wavenumber(k)
    _validate_effective_L(L)
    loc = grazing_local_angles(wedge, ang; face)
    function fail_path(report)
        if on_fail === :four_term
            # Distinct bindings keep this closure from capturing and boxing
            # the outer evaluator's coefficients on every successful call.
            fallback_soft, fallback_hard = pec_wedge_DsDh(wedge, ang, k, L; convention)
            return (fallback_soft, fallback_hard, loc, report, false, false)
        end
        throw(GrazingDomainError(report.reason))
    end
    if isinf(L) && !allow_infinite_L
        report = _empty_report(:o, 0, "continuation requires a finite positive common L")
        return fail_path(report)
    end
    # A complex k or L has no certified continuation (the soft integrand F' is
    # real-argument and the margins are real). Route it through `on_fail` before
    # any certificate work so `:four_term` reaches the complex-capable baseline
    # and `:error` reports a typed domain error, even when `check_domain=false`.
    if !(k isa Real && L isa Real)
        report = _empty_report(
            :o, 0,
            "continuation requires real k and L; use pec_wedge_DsDh for complex media",
        )
        return fail_path(report)
    end

    report = _interval_report_local(
        wedge, loc.phi, loc.h, loc.face, k, L;
        transition_margin, x_margin, branch_margin, include_gprime=false,
        allow_interior, allow_infinite_L,
    )
    if check_domain && !report.valid
        return fail_path(report)
    end

    if isinf(L)
        # Infinite-distance F → 1 limit: exact cancellation-free closed form.
        ds, dh = _farfield_pec_DsDh(wedge, loc.phi, loc.h, k)
        return (ds, dh, loc, report, true, false)
    end
    C = pec_wedge_prefactor(k, wedge_n(wedge))
    if _scalar_exact_zero(loc.h)
        return (
            zero(C), 2 * C * two_term_kernel(loc.phi, wedge, k, L),
            loc, report, true, false,
        )
    end
    Ds = try
        _soft_continuation_adaptive(
            wedge, loc.phi, loc.h, k, L,
            order, quadrature_rtol, quadrature_atol, max_order;
            trace,
        )
    catch err
        if err isa GrazingDomainError && on_fail === :four_term
            ds, dh = pec_wedge_DsDh(wedge, ang, k, L; convention)
            return (ds, dh, loc, report, false, true)
        end
        rethrow()
    end
    gm = two_term_kernel(loc.phi - loc.h, wedge, k, L)
    gp = two_term_kernel(loc.phi + loc.h, wedge, k, L)
    ds, dh = _checked_coefficients(Ds, C * (gm + gp))
    return (ds, dh, loc, report, true, true)
end

function pec_wedge_DsDh_grazing(
    wedge::Wedge,
    ang::RayAngles,
    k::Number,
    Li::Real,
    Lro::Real,
    Lrn::Real;
    kwargs...,
)
    throw(ArgumentError(
        "Face-grazing continuation requires a common distance parameter L. " *
        "Unequal Li, Lro, Lrn can make the paired kernels disagree at h = 0. " *
        "Use pec_wedge_DsDh(wedge, ang, k, Li, Lro, Lrn) for the four-term evaluation.",
    ))
end

function pec_wedge_DsDh_grazing(iw::ImpedanceWedge, args...; kwargs...)
    throw(ArgumentError(
        "Face-grazing continuation is defined for the PEC pairing. " *
        "Impedance wedges weight reflection terms by Fresnel coefficients, " *
        "so the two-term kernels need not cancel. Use impedance_wedge_DsDh.",
    ))
end

"""
    pec_wedge_Ds_linear(wedge, ang, k, L; face=:auto)

Leading soft Taylor term −2 C h G'(φ). Comparison formula, not a replacement
for [`wedge_DsDh`](@ref). `face` is `:auto`, `:o`, or `:n`.
"""
function pec_wedge_Ds_linear(wedge::Wedge, ang::RayAngles, k::Number, L::Number; face::Symbol=:auto)
    loc = grazing_local_angles(wedge, ang; face)
    C = pec_wedge_prefactor(k, wedge_n(wedge))
    return -2 * C * loc.h * two_term_kernel_derivative(loc.phi, wedge, k, L)
end

# In the zero-image sector the two cotangents at β share a transition
# argument. Their sum is sin(π/n)/P(β), with
# P(β) = sin²(π/2n) - sin²(β/2n). Write β± = φ ± h.
# Both P₊ - P₋ and a₋ - a₊ contain the product of the face offsets.
# Retain it explicitly, even if the two β or the two cosines round alike.
function _pec_face_pair(n, phi, h, k, L)
    u, v = (phi-h)/2, (phi+h)/2
    cu, cv = cos(u), cos(v)
    p = sinpi(inv(2n))^2
    pm, pp = p - sin(u/n)^2, p - sin(v/n)^2
    dp = -sin(phi/n) * sin(h/n)
    sine = _stable_sin_pi_over_n(n)
    factor = pec_wedge_prefactor(one(k), n) * sine
    if isinf(_primal_value(L))
        s = factor / sqrt(k)
        return -(s * sin(phi/n)) * sin(h/n) / (pm*pp), s * (inv(pm) + inv(pp))
    end
    ap = 2cv^2
    if _primal_value(k*L*ap) < 4
        # For small kL factor out cos(β/2) analytically. Even the two
        # divided differences cancel as n → 2. The geometry numerator
        # cu*pp - cv*pm vanishes identically there, so difference each
        # trigonometric factor against its n=2 value before combining.
        t = (2-n)/(2n)
        dt(x) = 2cos(x*(1+t)/2) * sin(x*t/2)
        residual(x) = sin(π*t)/2 - sin(x*(1+t))*sin(x*t)
        dpm, dpp = residual(u), residual(v)
        dc = 2sin(phi/2)*sin(h/2)
        num = dc*dpp - cv*(dt(phi)*sin(h/n) + sin(phi/2)*dt(h))
        r = (1+im)*_scaled_sqrt_product(k, L, one(k))
        ep = _face_edge_erfcx(r*cv)
        de = _face_edge_erfcx_difference(r*cv, r*dc, ep)
        s = -sine * sqrt(L) / (2n)
        # cu/pm and cv/pp become exactly two at n=2. Differentiating
        # the unreduced ratios can mask a small transition derivative.
        rm, rp = 2/(1 + 2dpm/cu), 2/(1 + 2dpp/cv)
        ds = s * ((num/(pm*pp))*ep + rm*de)
        dh = s * (rm*(ep+de) + rp*ep)
        return ds, dh
    end
    am = 2cu^2
    da = 2sin(phi)*sin(h)
    bp = _face_edge_B(ap, k, L, Float64(π))
    db = _face_edge_B_difference(ap, am, da, k, L, bp, Float64(π))
    ds = (factor/pm) * (db + (dp/pp)*bp)
    dh = factor * ((bp+db)/pm + bp/pp)
    return ds, dh
end

# Near a flat screen the image can change within the pair. Evaluate
# the two image orders separately there. The same workspace protects
# the face product when it underflows before the spreading scale acts.
@noinline function _pec_face_wide(n, x, y, k, L)
    lost(t) = iszero(t) ? 0 : max(0, -exponent(t))
    root = isinf(_primal_value(L)) ? 1.0 :
           _scaled_sqrt_product(_primal_value(k), _primal_value(L), 1.0)
    bits = 224 + lost(_primal_value(x)) + lost(_primal_value(y)) + lost(root)
    C = typeof(complex(x))
    return ntuple(2) do index
        _shadow_stable_wide_value(C, bits, "grazing image pair") do
            m, phi, h, w = _faddeeva_widen_bigfloat.((n,x,y,k))
            l = isinf(_primal_value(L)) ? nothing : _faddeeva_widen_bigfloat(L)
            p = BigFloat(π)
            function term(b, sign)
                angle = (p+sign*b)/(2m)
                l === nothing && return cot(angle)/sqrt(w)
                j = kp_Nj(b, sign, m)
                a = 2cos(m*p*j - b/2)^2
                return cot(angle)*_face_edge_B(a, w, l, p)
            end
            g(b) = term(b, 1) + term(b, -1)
            left, right = g(phi-h), g(phi+h)
            c = -cis(-p/4)/(2m*sqrt(2p))
            c * (index == 1 ? left-right : left+right)
        end
    end
end

# A grazing interval may touch or cross β=0, where the derivative
# integral is not certified. Use the exact common-transition identity
# instead when the four terms share the zero-image branch.
function _pec_face_corner(wedge, ang, loc, k, L)
    a = _primal_value(wedge.alpha)
    f, g = _primal_value(loc.phi), _primal_value(loc.h)
    a isa Union{Float32,Float64} && f isa Union{Float32,Float64} &&
        g isa Union{Float32,Float64} && float(_primal_value(k)) isa Union{Float32,Float64} &&
        float(_primal_value(L)) isa Union{Float32,Float64} || return nothing
    # On φ+h ≤ π/2 and h ≤ 1/32 the erfcx step is below 1/8
    # throughout the small-argument series.
    0 <= g <= 1/32 && 0 <= f <= a && a > oftype(a,π) || return nothing
    _kp_face_period_differs(wedge, g) && return nothing
    # The two faces of a fixed half-plane coincide. Reflecting just
    # one ray interchanges the two pairs and reverses their signs.
    flip = f > a/2 && a == 2oftype(a,π) && _scalar_exact_zero(wedge.alpha-a)
    # Use the original o-face offset. Subtracting the already mirrored
    # angle from α again would erase offsets smaller than an ulp of α.
    phi = if !flip
        loc.phi
    elseif loc.face === :n
        _phi_in_wedge(wedge, ang)
    else
        wedge.alpha - loc.phi
    end
    extent = _primal_value(phi) + g
    extent <= π/2 || return nothing
    n, x, y, w, l, _ = promote(wedge_n(wedge), phi, loc.h, k, L, 0.0)
    # Compare against the KP period of the actual index. The rounded
    # opening minus π can differ appreciably from (n-1)π near n=1.
    limit = (_primal_value(n)-1)*π
    shifted = isfinite(_primal_value(l)) &&
              nextfloat(_primal_value(x)+_primal_value(y)) >= limit
    # Away from double grazing, use the certified continuation unless
    # this interval reaches the nearest KP image boundary.
    safe = limit + 2π*_primal_value(n)*64eps(Float64)
    shifted && _primal_value(x) > 1/32 &&
        _primal_value(x) - _primal_value(y) > safe && return nothing
    # The first correction can contain an extra factor sqrt(kL)
    # or a distance of one ulp from a flat or half-plane opening.
    # At a face retain the nonzero offset for the first derivative.
    offset(z) = iszero(_primal_value(z)) ? 1.0 : _primal_value(z)
    product = offset(x)*offset(y)
    root = sqrt(_primal_value(w))*sqrt(_primal_value(l))
    tiny = product * min(1.0,root) < 64floatmin(Float64)/eps(Float64)
    # The leading k derivative is proportional to cos²(β/2)/P(β),
    # constant in the flat limit. Widen when this costs over six bits.
    flat = _number_contains_ad(k) && !_scalar_exact_zero(k-_primal_value(k)) &&
           _primal_value(n)-1 + root < 1/64
    ds, dh = if shifted || flat || tiny
        _pec_face_wide(n, x, y, w, l)
    else
        _pec_face_pair(n, x, y, w, l)
    end
    return _checked_coefficients(ds, flip ? -dh : dh)
end


"""
    wedge_DsDh(wedge, ang, k, L; grazing_switch=1e-2, kwargs...) -> (Ds, Dh)

Robust wedge diffraction coefficients using the most accurate available method
for the request. This is the recommended entry point; the caller does not need
to know whether the incident or observation direction is near face grazing.

Routing:

- PEC `Wedge`, common real `L` (finite or `+Inf`): near incident- or
  observation-face grazing the soft
  coefficient of the four-term Kouyoumjian–Pathak form loses significance to
  cancellation. In the zero-image sector near a common face of an exterior
  wedge, the router factors the two differences algebraically. Elsewhere it
  tries the certified continuation ([`pec_wedge_DsDh_grazing`](@ref)). The
  four-term [`pec_wedge_DsDh`](@ref) remains the fallback and the value
  away from grazing.
  Interior and exterior wedges, both faces, and the infinite-distance limit `L = Inf`
  are handled.
- PEC `Wedge` with complex `k`/`L`: the complex-capable four-term
  [`pec_wedge_DsDh`](@ref). The real-argument continuation is unavailable, so a
  common complex distance can retain the grazing-cancellation risk.
- PEC `Wedge` with three genuinely unequal distances `Li, Lro, Lrn`: the
  four-term [`pec_wedge_DsDh`](@ref). If all three distances are equal and the
  standard PEC signs are used, this overload delegates to the common-distance
  router so it does not reintroduce the grazing cancellation.
- `ImpedanceWedge`: [`impedance_wedge_DsDh`](@ref); Fresnel-weighted reflection terms
  do not cancel at grazing.

`grazing_switch` (default `1e-2` rad) is the face offset below which the
continuation is attempted. Above it the four-term value is returned unchanged;
the certified overlap is checked by the test suite. `order` defaults to 8 and
is refined up to `max_order=256` using `quadrature_rtol=1e-11` and
`quadrature_atol=0`; `face` is `:auto`, `:o`, or `:n`. The returned `(Ds, Dh)`
are the soft and hard scalar coefficients.
"""
function wedge_DsDh(
    wedge::Wedge,
    ang::RayAngles,
    k::Number,
    L::Number;
    grazing_switch::Real=1.0e-2,
    order::Int=8,
    quadrature_rtol::Real=1.0e-11,
    quadrature_atol::Real=0.0,
    max_order::Int=_MAX_GAUSS_LEGENDRE_ORDER,
    transition_margin::Real=1.0e-3,
    x_margin::Real=1.0e-8,
    branch_margin::Real=64 * eps(Float64),
    face::Symbol=:auto,
    convention::PhasorConvention=EXP_IWT,
)
    convention.sgn == +1 || error("Only exp(+iωt) convention is supported")
    grazing_switch_primal = _primal_value(grazing_switch)
    isfinite(grazing_switch_primal) &&
        grazing_switch_primal >= zero(grazing_switch_primal) ||
        throw(DomainError(grazing_switch, "grazing_switch must be finite and nonnegative"))
    _validate_gauss_legendre_order(order)
    _validate_quadrature_tolerances(quadrature_rtol, quadrature_atol)
    _validate_max_quadrature_order(order, max_order)
    _validate_grazing_face(face)
    _validate_grazing_margin(transition_margin, "transition_margin")
    _validate_grazing_margin(x_margin, "x_margin")
    _validate_grazing_margin(branch_margin, "branch_margin")
    # The cancellation-free continuation applies to a real, positive common L
    # (finite or the +Inf infinite-distance limit). By reciprocity, the same
    # coalescing-pair loss occurs when the observation rather than the incident
    # direction approaches a face. Try both orientations and retain the original
    # four-term ordering only as the final fallback.
    if k isa Real && L isa Real &&
       _primal_value(L) > zero(_primal_value(L)) && !isnan(_primal_value(L))
        reciprocal_ang = RayAngles(ang.phip, ang.phi)
        for candidate_ang in (ang, reciprocal_ang)
            loc = grazing_local_angles(wedge, candidate_ang; face)
            _primal_value(loc.h) < grazing_switch_primal || continue
            if convention.sgn == +1 && isfinite(_primal_value(k)) && _primal_value(k) > 0
                result = _pec_face_corner(wedge, candidate_ang, loc, k, L)
                result === nothing || return result
            end
            # Finite L uses the requested certificate margin. The exact
            # infinite-distance form is valid up to an actual cotangent pole, so
            # it uses zero margin; a merely nearby pole must not force the
            # cancellation-prone four-term path.
            continuation_margin = isinf(L) ? zero(transition_margin) : transition_margin
            report = _interval_report_local(
                wedge, loc.phi, loc.h, loc.face, k, L;
                transition_margin=continuation_margin, x_margin, branch_margin,
                include_gprime=false, allow_interior=true, allow_infinite_L=true,
            )
            report.valid || continue
            return pec_wedge_DsDh_grazing(
                wedge, candidate_ang, k, L;
                order, quadrature_rtol, quadrature_atol, max_order,
                on_fail=:four_term, face,
                transition_margin=continuation_margin, x_margin, branch_margin,
                allow_interior=true, allow_infinite_L=true, convention,
            )
        end
    end
    return pec_wedge_DsDh(wedge, ang, k, L; convention)
end

"""
    wedge_DsDh(wedge, ang, k, Li, Lro, Lrn; kwargs...) -> (Ds, Dh)

Three-distance PEC form. Genuinely unequal incident-shadow and reflection
distances do not satisfy the common-kernel continuation identity, so the
four-term [`pec_wedge_DsDh`](@ref) is used. When all three distances are equal
and `Rs=-1`, `Rh=+1`, this method delegates to the common-distance router and
preserves its certified grazing continuation. Router controls such as
`order`, quadrature tolerances, `max_order`, `face`, and `grazing_switch` are
accepted only for that delegated case.
"""
function wedge_DsDh(
    wedge::Wedge,
    ang::RayAngles,
    k::Number,
    Li::Real,
    Lro::Real,
    Lrn::Real;
    Rs::Number=-1,
    Rh::Number=+1,
    grazing_switch::Real=1.0e-2,
    order::Int=8,
    quadrature_rtol::Real=1.0e-11,
    quadrature_atol::Real=0.0,
    max_order::Int=_MAX_GAUSS_LEGENDRE_ORDER,
    transition_margin::Real=1.0e-3,
    x_margin::Real=1.0e-8,
    branch_margin::Real=64 * eps(Float64),
    face::Symbol=:auto,
    convention::PhasorConvention=EXP_IWT,
)
    unit_value(z, sign) = _primal_value(real(z)) == sign && _primal_iszero(imag(z))
    if _primal_value(Li) == _primal_value(Lro) == _primal_value(Lrn) &&
       unit_value(Rs, -1) && unit_value(Rh, +1)
        common = wedge_DsDh(
            wedge, ang, k, Li;
            grazing_switch, order, quadrature_rtol, quadrature_atol, max_order,
            transition_margin, x_margin, branch_margin, face, convention,
        )
        a, b, c = promote(Li, Lro, Lrn)
        _number_isequal_all(a, b) && _number_isequal_all(a, c) &&
            _scalar_exact_zero(Rs + 1) && _scalar_exact_zero(Rh - 1) && return common
        # The distances or the signs agree in value but carry different
        # derivatives. The route and the value follow the common distance. The
        # two four-term sums below have the same value, and their difference
        # supplies the missing derivatives.
        moving = pec_wedge_DsDh(wedge, ang, k, Li, Lro, Lrn; Rs, Rh, convention)
        fixed = pec_wedge_DsDh(wedge, ang, k, Li, Li, Li; convention)
        tangent(z) = complex(real(z) - _primal_value(real(z)), imag(z) - _primal_value(imag(z)))
        return _checked_coefficients(common[1] + tangent(moving[1] - fixed[1]),
                                     common[2] + tangent(moving[2] - fixed[2]))
    end
    custom_router_controls =
        grazing_switch != 1.0e-2 || order != 8 ||
        quadrature_rtol != 1.0e-11 || quadrature_atol != 0.0 ||
        max_order != _MAX_GAUSS_LEGENDRE_ORDER ||
        transition_margin != 1.0e-3 || x_margin != 1.0e-8 ||
        branch_margin != 64 * eps(Float64) || face !== :auto
    custom_router_controls && throw(ArgumentError(
        "grazing router controls require equal Li, Lro, and Lrn with " *
        "Rs=-1 and Rh=+1; omit them for the generalized four-term evaluation",
    ))
    return pec_wedge_DsDh(wedge, ang, k, Li, Lro, Lrn; Rs, Rh, convention)
end

"""
    wedge_DsDh(iw::ImpedanceWedge, ang, k, L...; convention=EXP_IWT) -> (Ds, Dh)

Impedance wedge coefficients. Fresnel weighting changes the PEC odd pairing, so
the PEC continuation identity does not apply and [`impedance_wedge_DsDh`](@ref)
is used directly.
"""
function wedge_DsDh(
    iw::ImpedanceWedge,
    ang::RayAngles,
    k::Number,
    L::Number;
    convention::PhasorConvention=EXP_IWT,
)
    return impedance_wedge_DsDh(iw, ang, k, L; convention)
end

function wedge_DsDh(
    iw::ImpedanceWedge,
    ang::RayAngles,
    k::Number,
    Li::Real,
    Lro::Real,
    Lrn::Real;
    convention::PhasorConvention=EXP_IWT,
)
    return impedance_wedge_DsDh(iw, ang, k, Li, Lro, Lrn; convention)
end
