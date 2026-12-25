using Test
using ForwardDiff
using QuadGK: quadgk
using UTDKernels

# Independent oracles:
#   four-term pec_wedge_DsDh at well-conditioned h
#   exact Ds(0)=0
#   linear Taylor remainder O(h^3) at h=1e-16
#   ForwardDiff of F_utd
#   n-face PEC mirror of pec_wedge_DsDh
# Tolerances are a few ULPs of the weaker evaluation, or the known order.

function _rel(a, b; floor=1e-300)
    return abs(a - b) / max(abs(b), floor)
end

const W = Wedge(1.5π)
const PHI = 1.7
const K = 100.0
const L = 1.0

@testset "four-term API is unchanged at well-conditioned offset" begin
    ang = RayAngles(PHI, 1e-2)
    four = pec_wedge_DsDh(W, ang, K, L)
    graz = pec_wedge_DsDh_grazing(W, ang, K, L; order=8)
    @test _rel(graz[1], four[1]) < 5e-13
    @test _rel(graz[2], four[2]) < 5e-13
end

@testset "exact grazing parity" begin
    ds, dh = pec_wedge_DsDh_grazing(W, RayAngles(PHI, 0.0), K, L)
    @test ds == 0
    G = two_term_kernel(PHI, W, K, L)
    C = UTDKernels.pec_wedge_prefactor(K, wedge_n(W))
    @test _rel(dh, 2 * C * G) < 2e-15
end

@testset "continuation retains tiny-h soft coefficient" begin
    h = 1e-16
    ang = RayAngles(PHI, h)
    ref = pec_wedge_Ds_linear(W, ang, K, L)
    graz = pec_wedge_DsDh_grazing(W, ang, K, L; order=8)[1]
    four = pec_wedge_DsDh(W, ang, K, L)[1]
    # Linear remainder is O(h^3); at h=1e-16 that is far below binary64.
    @test _rel(graz, ref) < 1e-12
    @test _rel(four, ref) > 0.9
    @test four == 0 || _rel(four, ref) > 0.9
end

@testset "F' matches ForwardDiff and rejects the conjugate DE" begin
    for x in (1e-4, 0.1, 1.0, 10.0, 100.0)
        @test _rel(F_utd_prime(x), ForwardDiff.derivative(F_utd, x)) < 5e-12
    end
    x = 1.0
    wrong = (-im + 0.5 / x) * F_utd(x) + im
    @test _rel(F_utd_prime(x), wrong) > 0.1
end

@testset "transition asymptotic crossovers reject unvalidated ranges" begin
    # A 32-term inverse-power expansion is divergent when forced at small x;
    # delaying the calibrated switch instead exposes F-1 or the differential
    # equation to catastrophic large-x cancellation.
    @test_throws DomainError F_utd_minus_one(1.0; threshold=59.0)
    @test_throws DomainError F_utd_minus_one(1.0; threshold=61.0)
    @test_throws DomainError F_utd_prime(1.0; asymptotic_threshold=34.0)
    @test_throws DomainError F_utd_prime(1.0; asymptotic_threshold=36.0)

    @test F_utd_minus_one(60.0; threshold=60.0) == F_utd_minus_one(60.0)
    @test F_utd_prime(35.0; asymptotic_threshold=35.0) == F_utd_prime(35.0)

    # An exact rational must not keep its integers through the inverse powers.
    for x in (200//3, 1234567//10007)
        @test F_utd_minus_one(x) ≈ F_utd_minus_one(float(x)) rtol=4eps()
    end
    x = 1234567//4000037
    @test all(UTDKernels.FaceEdge.transition_derivatives(x) .≈
              UTDKernels.FaceEdge.transition_derivatives(float(x)))

    xlarge = 1.0e16
    @test F_utd_minus_one(xlarge) != 0
    @test F_utd_prime(xlarge) != 0
end

function _laplace_F_Fprime(x::Real)
    return setprecision(BigFloat, 192) do
        xb = BigFloat(x)
        rtol = BigFloat("1e-35")
        F, err_F = quadgk(
            s -> exp(-s) * sqrt(xb) / sqrt(complex(xb, -s)),
            zero(xb), BigFloat(Inf); rtol,
        )
        Fp, err_Fp = quadgk(
            s -> exp(-s) * (-im * s) /
                 (2sqrt(xb) * complex(xb, -s)^(BigFloat(3) / 2)),
            zero(xb), BigFloat(Inf); rtol,
        )
        @test err_F <= BigFloat("2e-34")
        @test err_Fp <= BigFloat("2e-30")
        return F, Fp
    end
end

@testset "F and F' match an independent Laplace-contour oracle" begin
    # Rotating the defining Fresnel tail gives
    # F(x)=sqrt(x)∫₀∞ exp(-s)/sqrt(x-is) ds. Differentiating this
    # nonoscillatory integral under the sign supplies an F' oracle that uses
    # neither the production differential equation nor its asymptotic series.
    # The non-round crossover probes include points where cancellation in the
    # differential-equation branch is locally largest on a dense independent
    # scan; they prevent a sparse endpoint-only check from missing that error.
    for x in (1e-4, 1.0, 10.0, 33.3, 34.25, 34.5, 35.0, 60.0, 100.0, 1e3, 1e6)
        Fref, Fpref = _laplace_F_Fprime(x)
        @test _rel(F_utd(x), Fref) < 5e-14
        derivative_error = _rel(F_utd_prime(x), Fpref)
        @test derivative_error < 2e-11
        # This point discriminates the cancellation-free series branch from
        # the former differential-equation branch by more than two orders of
        # magnitude; keep it as a mutation-sensitive crossover guard.
        x == 60.0 && @test derivative_error < 1e-13
    end
end

@testset "large-x transition series preserves Dual values and partials" begin
    x = 1e8
    xd = ForwardDiff.Dual(x, 1.0)
    dual_value(z) = complex(ForwardDiff.value(real(z)), ForwardDiff.value(imag(z)))
    dual_partial(z) = complex(ForwardDiff.partials(real(z))[1], ForwardDiff.partials(imag(z))[1])

    fm1d = F_utd_minus_one(xd)
    fpd = F_utd_prime(xd)
    @test _rel(dual_value(fm1d), F_utd_minus_one(x)) < 5e-15
    @test _rel(dual_value(fpd), F_utd_prime(x)) < 5e-15
    @test _rel(dual_partial(fm1d), F_utd_prime(x)) < 5e-15

    invx = inv(x)
    fpp = sum(
        m * (m + 1) * c * invx^(m + 2)
        for (m, c) in enumerate(UTDKernels.ASYM_F_COEFFS)
    )
    @test _rel(dual_partial(fpd), fpp) < 5e-15
end

@testset "Gauss-Legendre remainder constant" begin
    nodes1, weights1 = UTDKernels.gauss_legendre_nodes(1)
    nodes2, weights2 = UTDKernels.gauss_legendre_nodes(2)
    # For x^(2m), the rule error equals K_m times the constant (2m)th
    # derivative. These two exact monomial cases verify K_1=1/3 and K_2=1/135
    # without retaining a test-only error-constant helper in production code.
    @test 2 / 3 - sum(weights1 .* nodes1 .^ 2) == 2 * (1 / 3)
    @test 2 / 5 - sum(weights2 .* nodes2 .^ 4) ≈ 24 * (1 / 135) rtol=2eps()
    @test_throws ArgumentError UTDKernels.gauss_legendre_nodes(0)
    @test_throws ArgumentError UTDKernels.gauss_legendre_nodes(257)
end

@testset "Gauss-Legendre cache is complete under concurrent first use" begin
    orders = collect(129:160)
    lock(UTDKernels._GL_CACHE_LOCK)
    try
        for order in orders
            delete!(UTDKernels._GL_CACHE, order)
        end
    finally
        unlock(UTDKernels._GL_CACHE_LOCK)
    end

    tasks = map(orders) do order
        Threads.@spawn UTDKernels.gauss_legendre_nodes(order)
    end
    values = fetch.(tasks)
    @test length(values) == length(orders)
    @test all(length(values[i][1]) == orders[i] for i in eachindex(orders))
    @test all(haskey(UTDKernels._GL_CACHE, order) for order in orders)
end

function _gprime_oracle(beta::Float64, alpha::Float64, k::Float64, L::Float64)
    # Exact binary64 inputs, true pi, and the Laplace-contour F and F'. The sum loses
    # about (1/delta)^2 to cancellation next to a boundary, far less than these 192 bits.
    return setprecision(BigFloat, 192) do
        pi_big = BigFloat(pi)
        n = BigFloat(alpha) / pi_big
        b = BigFloat(beta)
        kL = BigFloat(k) * BigFloat(L)
        total = zero(Complex{BigFloat})
        for sigma in (+1, -1)
            psi = (pi_big + sigma * b) / (2n)
            N = round(Int, (b + sigma * pi_big) / (2n * pi_big))
            u = 2n * pi_big * N - b
            F, Fp = _laplace_F_Fprime(kL * 2cos(u / 2)^2)
            total += -(sigma / (2n)) * F / sin(psi)^2 + cot(psi) * Fp * kL * sin(u)
        end
        total
    end
end

@testset "explicit continuation refines a certified under-resolved interval" begin
    # This interval is analytically branch-local and nonsingular, but an
    # eight-point rule under-resolves the smooth derivative integral. The
    # endpoint-difference identity supplies an independent non-quadrature
    # oracle at this well-conditioned, wide source offset.
    n = 1.6539687349334904
    w = Wedge(n * π)
    phi = 4.02804029767394
    h = 0.8775252720571463
    k = 207.44406354583217
    Lc = 119.78766194605471
    ang = RayAngles(phi, h)

    report = grazing_interval_report(w, ang, k, Lc)
    @test report.valid

    fixed8 = UTDKernels._soft_continuation(w, phi, h, k, Lc, 8)
    endpoint_oracle = pec_wedge_DsDh(w, ang, k, Lc)[1]
    @test _rel(fixed8, endpoint_oracle) > 0.4

    adaptive = pec_wedge_DsDh_grazing(w, ang, k, Lc)[1]
    @test adaptive ≈ endpoint_oracle rtol=2e-12 atol=0

    err = try
        pec_wedge_DsDh_grazing(w, ang, k, Lc; max_order=32)
        nothing
    catch caught
        caught
    end
    @test err isa GrazingDomainError
    @test occursin("did not converge by max_order=32", sprint(showerror, err))
    @test pec_wedge_DsDh_grazing(
        w, ang, k, Lc; max_order=32, on_fail=:four_term,
    ) == pec_wedge_DsDh(w, ang, k, Lc)

    # Two rules can agree while the third disagrees. Beside a face the three estimates
    # differ by rounding scatter in G', which changes between platforms, so the tolerance
    # is placed between the two measured differences at run time. Each comparison must
    # then refuse on its own, and any platform exercises both directions.
    scatter_w = Wedge(1.0390058812615031π)
    scatter_phi = 1.2747149885471439e-5
    scatter_k = 43.580054896764899
    scatter_L = 0.39915166612174141
    agreeing_coarse = 0
    agreeing_intermediate = 0
    for offset in 1.6610605455177619e-7 .* range(0.5, 1.5; length=61)
        estimate(order) = UTDKernels._soft_continuation(
            scatter_w, scatter_phi, offset, scatter_k, scatter_L, order,
        )
        coarse, intermediate, fine = estimate(32), estimate(48), estimate(64)
        scale = max(abs(coarse), abs(intermediate), abs(fine))
        to_coarse = abs(fine - coarse) / scale
        to_intermediate = abs(fine - intermediate) / scale
        ratio = to_coarse / to_intermediate
        (isfinite(ratio) && (ratio < 1 / 4 || ratio > 4)) || continue
        @test_throws GrazingDomainError UTDKernels._soft_continuation_adaptive(
            scatter_w, scatter_phi, offset, scatter_k, scatter_L,
            32, sqrt(to_coarse * to_intermediate), 0.0, 64,
        )
        # A tolerance above both differences accepts the highest-order estimate.
        @test UTDKernels._soft_continuation_adaptive(
            scatter_w, scatter_phi, offset, scatter_k, scatter_L,
            32, 2max(to_coarse, to_intermediate), 0.0, 64,
        ) == fine
        ratio < 1 ? (agreeing_coarse += 1) : (agreeing_intermediate += 1)
    end
    @test agreeing_coarse > 0
    @test agreeing_intermediate > 0

    # This interval is well resolved. Unreduced kernel arguments gave errors of about
    # 5e-10 at every order, which scattered above rtol and forced a refusal. The bound is
    # the eps/delta level for the smallest pole distance on the interval, about 2e-3.
    resolved_w = Wedge(0.9792011511954588π)
    resolved_phi = 3.0151324569900564
    resolved_h = 3.140879302565167e-5
    resolved_k = 1.1058016758961298
    resolved_L = 0.44279522233999
    resolved = UTDKernels._soft_continuation_adaptive(
        resolved_w, resolved_phi, resolved_h, resolved_k, resolved_L, 8, 1.0e-11, 0.0, 64,
    )
    resolved_nodes, resolved_weights = UTDKernels.gauss_legendre_nodes(4)
    resolved_reference = setprecision(BigFloat, 192) do
        total = zero(Complex{BigFloat})
        for (node, weight) in zip(resolved_nodes, resolved_weights)
            total += weight * _gprime_oracle(
                resolved_phi + resolved_h * node, resolved_w.alpha, resolved_k, resolved_L,
            )
        end
        -UTDKernels.pec_wedge_prefactor(resolved_k, UTDKernels.wedge_n(resolved_w)) * resolved_h * total
    end
    @test Float64(abs(resolved - resolved_reference) / abs(resolved_reference)) < 1e-12

    # Refinement decisions inspect primal values only. The returned high-order
    # estimate must retain the Dual arithmetic through every refinement.
    f(x) = real(pec_wedge_DsDh_grazing(w, RayAngles(x, h), k, Lc)[1])
    ad = ForwardDiff.derivative(f, phi)
    step = 1.0e-6
    fd = (f(phi + step) - f(phi - step)) / (2step)
    @test isfinite(ad)
    @test ad ≈ fd rtol=2e-7 atol=2e-8
end

@testset "G' matches a central difference of G" begin
    δ = 1e-7
    fd = (
        -two_term_kernel(PHI + 2δ, W, K, L) +
        8 * two_term_kernel(PHI + δ, W, K, L) -
        8 * two_term_kernel(PHI - δ, W, K, L) +
        two_term_kernel(PHI - 2δ, W, K, L)
    ) / (12δ)
    @test _rel(two_term_kernel_derivative(PHI, W, K, L), fd) < 1e-8
end

@testset "kernel derivative keeps its accuracy beside a transition" begin
    # Boundaries beta0 = 2*alpha*N - sigma*pi cover both terms, poles with nu = 0 and
    # nu != 0, and nonzero N, including N = 3 at 0.18*pi, where 2*alpha*N is not exact in
    # binary64. At 0.19*pi the same product happens to be exact.
    # The bound is the eps/delta level with a prefactor measured
    # at up to about 50. Unreduced binary64 arguments give about eps/delta^2, which is
    # 1000 eps at delta = 1e-3 even with a prefactor of order one times 1e3.
    for (alpha, N, sigma) in (
        (1.5π, 0, -1), (1.5π, 1, +1), (0.7π, 0, -1), (0.7π, 1, +1),
        (1.9π, 0, -1), (1.9π, 1, +1), (0.18π, 3, +1),
    )
        w = Wedge(alpha)
        beta0 = 2w.alpha * N - sigma * π
        for delta in (1e-2, 1e-4), side in (-1, +1), kL in (1.0, 100.0)
            beta = beta0 + side * delta
            reference = _gprime_oracle(beta, w.alpha, kL, 1.0)
            value = two_term_kernel_derivative(beta, w, kL, 1.0)
            @test Float64(abs(value - reference) / abs(reference)) < 64eps(Float64) / delta
        end
    end

    # A two-word sum must keep the relative accuracy of its small result on either term,
    # at a nonzero pole index, with nonzero N, and with an inexact product 2*alpha*N.
    @test fma(2 * 0.18π, 3.0, -(2 * 0.18π * 3.0)) != 0
    for (alpha, N, sigma, nu) in (
        (1.5π, 0, -1, 0), (1.5π, 1, +1, 1), (0.7π, 1, +1, 1), (0.18π, 3, +1, 3),
    )
        for delta in (1e-9, 1e-12, 1e-14), side in (-1, +1)
            beta = 2alpha * N - sigma * π + side * delta
            distance, index = UTDKernels._grazing_pole_distance(beta, sigma, alpha)
            detuning = UTDKernels._grazing_transition_offset(beta, N, alpha)
            @test index == nu
            setprecision(BigFloat, 320) do
                pi_big = BigFloat(pi)
                alpha_big = BigFloat(alpha)
                beta_big = BigFloat(beta)
                exact_distance = pi_big + sigma * beta_big - 2alpha_big * nu
                exact_detuning = 2alpha_big * N - beta_big - sigma * pi_big
                @test Float64(abs(BigFloat(distance) - exact_distance) / abs(exact_distance)) <
                      4eps(Float64)
                @test Float64(abs(BigFloat(detuning) - exact_detuning) / abs(exact_detuning)) <
                      4eps(Float64)
            end
        end
    end

    w = Wedge(1.5π)
    # The exact binary64 pole stays a reported singularity of the public helper.
    @test_throws GrazingDomainError two_term_kernel_derivative(Float64(π), w, 3.0, 1.0)

    # G' is odd about beta = 0, and binary64 cannot separate the two terms below the
    # rounding of pi. The result stays small and does not throw, including at the tail of
    # pi, where a two-word sum would vanish. The true values here are below 1e-12.
    right_angle = Wedge(π / 2)
    for beta in (1e-20, 1e-16, 1.2246467991473532e-16)
        @test abs(two_term_kernel_derivative(beta, right_angle, 3.0, 1.0)) < 1e-12
    end
    # Far from a transition the exact zero of the branch-local sine survives.
    @test two_term_kernel_derivative(0.0, Wedge(2π), 3.0, 1.0) == 0

    # Mirrored terms near a nondiffracting angle keep the branch-local arguments. Their
    # rounding maps nearby beta to one value, so the continuation converges at tiny h and
    # the router need not fall back to the four-term form, which returned 1e-16 and 0 on
    # these rows. The references are from an independent 384-bit four-term evaluation.
    near_right_angle = Wedge(1.5707973267948965)
    for (phi, k, expected) in (
        (0.07853986633974483, 1e-3, 2.9882982543159933e-22 - 1.7927832791681888e-24im),
        (0.0011019999999998355, 1.0, 2.9888130943862903e-22 - 4.0012301220780928e-22im),
    )
        Ds, _ = wedge_DsDh(near_right_angle, RayAngles(phi, 1e-16), k, 1.0; face=:o)
        @test abs(Ds - expected) < 1e-3 * abs(expected)
    end
    # The rule selects by geometry: a lone boundary reduces, an unmatched boundary or a
    # term away from a transition does not.
    @test UTDKernels._grazing_term_is_reduced(π + 1e-3, -1, 1.5π, 0)
    @test !UTDKernels._grazing_term_is_reduced(π + 1e-3, +1, 1.5π, 1)
    @test !UTDKernels._grazing_term_is_reduced(1.1, -1, 1.5π, 0)
    @test !UTDKernels._grazing_term_is_reduced(0.05, -1, 1.5707973267948965, 0)
    # Each window acts alone. Here the detuning is 0.2 but psi is 0.33 from its pole.
    @test !UTDKernels._grazing_term_is_reduced(0.2π + 0.2, +1, 0.3π, 2)
    # Here psi is 0.16 from its pole but the detuning is 0.6.
    @test !UTDKernels._grazing_term_is_reduced(π - 0.6, -1, 1.9π, 0)
    # Both inside their windows, with the same wedges.
    @test UTDKernels._grazing_term_is_reduced(0.2π + 0.1, +1, 0.3π, 2)
    @test UTDKernels._grazing_term_is_reduced(π - 0.1, -1, 1.9π, 0)

    # AD carries the passive value and the tangent of the reduced form.
    beta = π + 1e-3
    passive = two_term_kernel_derivative(beta, w, 3.0, 1.0)
    dual = two_term_kernel_derivative(ForwardDiff.Dual(beta, 1.0), w, 3.0, 1.0)
    @test complex(ForwardDiff.value(real(dual)), ForwardDiff.value(imag(dual))) == passive
    for beta_t in (1.1, π + 0.05)
        @test ForwardDiff.derivative(b -> real(two_term_kernel_derivative(b, w, 3.0, 1.0)), beta_t) ≈
              ForwardDiff.derivative(
                  b -> ForwardDiff.derivative(c -> real(two_term_kernel(c, w, 3.0, 1.0)), b),
                  beta_t) rtol=1e-9
        # Tangent with respect to the wedge angle, against a central difference.
        ad_alpha = ForwardDiff.derivative(
            a -> real(two_term_kernel_derivative(beta_t, Wedge(a), 3.0, 1.0)), w.alpha)
        step = 1e-5
        fd_alpha = (real(two_term_kernel_derivative(beta_t, Wedge(w.alpha + step), 3.0, 1.0)) -
                    real(two_term_kernel_derivative(beta_t, Wedge(w.alpha - step), 3.0, 1.0))) / (2step)
        @test ad_alpha ≈ fd_alpha rtol=1e-6
    end

    # Second derivative through the wedge angle beside the boundary, where the tangent of
    # the pole distance needs its relative accuracy. A binary64 tangent gave a relative
    # error near 7e-4 here. The comparison is a central difference of the AD tangent.
    beta_second = π + 1e-3
    second(a) = ForwardDiff.derivative(
        x -> real(two_term_kernel_derivative(beta_second, Wedge(x), 100.0, 1.0)), a,
    )
    ad_second = ForwardDiff.derivative(second, w.alpha)
    fd_step = 1e-6
    fd_second = (second(w.alpha + fd_step) - second(w.alpha - fd_step)) / (2fd_step)
    @test ad_second ≈ fd_second rtol=1e-5

    # Other float types keep the generic route and agree with the binary64 value.
    single = two_term_kernel_derivative(1.1f0, Wedge(Float32(1.5π)), 3.0f0, 1.0f0)
    @test single ≈ two_term_kernel_derivative(1.1, w, 3.0, 1.0) rtol=1e-4
end

@testset "two-term helpers preserve periodicity at large angles" begin
    w = Wedge(1.5π)
    k = 8.0
    L = 1.7
    period = 2 * w.alpha
    for beta in (-1.0e18, -1.0e16, 1.0e12, 1.0e16, 1.0e18)
        reduced = mod(beta, period)
        @test two_term_kernel(beta, w, k, L) == two_term_kernel(reduced, w, k, L)
        @test two_term_kernel_derivative(beta, w, k, L) ==
              two_term_kernel_derivative(reduced, w, k, L)
    end

    beta = 1.0e16
    ad = ForwardDiff.derivative(b -> real(two_term_kernel(b, w, k, L)), beta)
    analytical = real(two_term_kernel_derivative(beta, w, k, L))
    @test ad ≈ analytical rtol=5e-13 atol=5e-13
end

@testset "n-face uses the PEC mirror of the o-face continuation" begin
    h = 1e-2
    ang_n = RayAngles(PHI, W.alpha - h)
    ang_m = RayAngles(W.alpha - PHI, h)
    four_n = pec_wedge_DsDh(W, ang_n, K, L)
    four_m = pec_wedge_DsDh(W, ang_m, K, L)
    @test _rel(four_n[1], four_m[1]) < 5e-13
    @test _rel(four_n[2], four_m[2]) < 5e-13
    graz_n = pec_wedge_DsDh_grazing(W, ang_n, K, L; face=:n, order=8)
    graz_m = pec_wedge_DsDh_grazing(W, ang_m, K, L; face=:o, order=8)
    @test _rel(graz_n[1], graz_m[1]) < 5e-13
    @test _rel(graz_n[2], graz_m[2]) < 5e-13
    @test grazing_local_angles(W, ang_n).face === :n

    # An exact bisector tie has one deterministic primal-value choice. Its
    # discrete face label must not depend on the ForwardDiff seed direction.
    mid = W.alpha / 2
    @test grazing_local_angles(W, RayAngles(PHI, mid)).face === :o
    for seed in (1.0, -1.0)
        dual_mid = ForwardDiff.Dual(mid, seed)
        @test grazing_local_angles(W, RayAngles(PHI, dual_mid)).face === :o
    end

    # Exact n-face seam: wrap_angle(α, α)=0 must not be treated as o-face h=0.
    ang_seam = RayAngles(PHI, W.alpha)
    loc_seam = grazing_local_angles(W, ang_seam)
    @test loc_seam.face === :n
    @test loc_seam.h == 0
    four_seam = pec_wedge_DsDh(W, ang_seam, K, L)
    graz_seam = pec_wedge_DsDh_grazing(W, ang_seam, K, L)
    @test graz_seam[1] == 0
    @test _rel(graz_seam[2], four_seam[2]) < 5e-13
end

@testset "certificate rejects face exit, branch change, and hidden transition" begin
    bad = Wedge(1.5π)
    @test_throws GrazingDomainError pec_wedge_DsDh_grazing(
        bad, RayAngles(0.02, 0.03), K, L,
    )
    four = pec_wedge_DsDh(bad, RayAngles(0.02, 0.03), K, L)
    fb = pec_wedge_DsDh_grazing(bad, RayAngles(0.02, 0.03), K, L; on_fail=:four_term)
    @test fb == four

    geom_w = Wedge(1.2π)
    phi = 0.5 * geom_w.alpha
    found = nothing
    for h in range(0.05, min(phi, geom_w.alpha - phi) * 0.95; length=200)
        r = grazing_interval_report(geom_w, RayAngles(phi, h), 20.0, 1.0;
            transition_margin=0.0, x_margin=0.0)
        if occursin("branch changes", r.reason)
            found = h
            break
        end
    end
    @test found !== nothing
    @test_throws GrazingDomainError pec_wedge_DsDh_grazing(
        geom_w, RayAngles(phi, found), 20.0, 1.0;
        transition_margin=0.0, x_margin=0.0,
    )

    wt = Wedge(1.5π)
    r = grazing_interval_report(wt, RayAngles(π + 1.0e-3, 1.0e-2), 50.0, 1.0;
        transition_margin=0.0, x_margin=1.0e-14)
    @test !r.valid
    @test r.min_transition_argument == 0.0
end

@testset "certificate validates wavenumber and safety parameters" begin
    ang = RayAngles(1.0, 1e-3)

    for k_bad in (Inf, NaN, 0.0, -1.0)
        report = grazing_interval_report(W, ang, k_bad, L)
        @test !report.valid
        @test occursin("finite positive wavenumber", report.reason)
        @test_throws DomainError two_term_kernel(PHI, W, k_bad, L)
        @test_throws DomainError pec_wedge_DsDh_grazing(W, ang, k_bad, L)
        @test_throws DomainError wedge_DsDh(W, ang, k_bad, L)
    end

    margin_cases = (
        ((transition_margin=NaN,), "transition_margin"),
        ((transition_margin=-1.0,), "transition_margin"),
        ((x_margin=NaN,), "x_margin"),
        ((x_margin=-1.0,), "x_margin"),
        ((branch_margin=NaN,), "branch_margin"),
        ((branch_margin=-1.0,), "branch_margin"),
        ((gprime_reltol=NaN,), "gprime_reltol"),
        ((gprime_reltol=-1.0,), "gprime_reltol"),
    )
    for (kwargs, name) in margin_cases
        report = grazing_interval_report(W, ang, K, L; kwargs...)
        @test !report.valid
        @test occursin(name, report.reason)
    end

    for kwargs in (
        (transition_margin=NaN,), (transition_margin=-1.0,),
        (x_margin=NaN,), (x_margin=-1.0,),
        (branch_margin=NaN,), (branch_margin=-1.0,),
    )
        @test_throws DomainError pec_wedge_DsDh_grazing(W, ang, K, L; kwargs...)
        @test_throws DomainError wedge_DsDh(W, ang, K, L; kwargs...)
    end

    # Zero margins disable only the positive safety buffer; they must still
    # reject an exact cotangent pole and zero transition argument.
    pole = grazing_interval_report(
        W,
        RayAngles(π + 1e-3, 1e-2),
        50.0,
        1.0;
        transition_margin=0.0,
        x_margin=0.0,
    )
    @test !pole.valid
    @test pole.min_abs_sin_psi == 0.0
    @test pole.min_transition_argument == 0.0
    @test occursin("cotangent pole", pole.reason)

    @test_throws ArgumentError pec_wedge_DsDh_grazing(W, ang, K, L; order=0)
    @test_throws ArgumentError wedge_DsDh(W, ang, K, L; order=0)
    @test_throws ArgumentError pec_wedge_DsDh_grazing(W, ang, K, L; order=257)
    @test_throws ArgumentError wedge_DsDh(W, ang, K, L; order=257)
    @test_throws ArgumentError pec_wedge_DsDh_grazing(W, ang, K, L; max_order=1)
    @test_throws ArgumentError pec_wedge_DsDh_grazing(W, ang, K, L; max_order=2)
    @test_throws ArgumentError wedge_DsDh(W, ang, K, L; max_order=257)
    @test_throws ArgumentError pec_wedge_DsDh_grazing(W, ang, K, L; order=16, max_order=8)
    for rtol in (0.0, -1.0, NaN, Inf)
        @test_throws DomainError pec_wedge_DsDh_grazing(
            W, ang, K, L; quadrature_rtol=rtol,
        )
        @test_throws DomainError wedge_DsDh(W, ang, K, L; quadrature_rtol=rtol)
    end
    for atol in (-1.0, NaN, Inf)
        @test_throws DomainError pec_wedge_DsDh_grazing(
            W, ang, K, L; quadrature_atol=atol,
        )
        @test_throws DomainError wedge_DsDh(W, ang, K, L; quadrature_atol=atol)
    end
    @test_throws ArgumentError pec_wedge_DsDh_grazing(W, ang, K, L; face=:bad)
    @test_throws ArgumentError wedge_DsDh(W, ang, K + 1.0im, L; face=:bad)
    for switch in (-1.0, NaN, Inf)
        @test_throws DomainError wedge_DsDh(W, ang, K, L; grazing_switch=switch)
    end
end

@testset "certificate labels depend only on primal geometry" begin
    w = Wedge(1.5π)
    phi = 1.7
    h = 0.03
    k = 20.0
    L = 1.2
    base = grazing_interval_report(
        w, RayAngles(phi, h), k, L; face=:o,
        transition_margin=0.0, x_margin=0.0, branch_margin=0.0,
    )
    @test base.valid

    margins = (
        (transition_margin=base.min_abs_sin_psi, x_margin=0.0, branch_margin=0.0),
        (transition_margin=0.0, x_margin=base.min_transition_argument, branch_margin=0.0),
        (transition_margin=0.0, x_margin=0.0, branch_margin=base.min_branch_distance),
    )
    for margin_kwargs in margins
        scalar = grazing_interval_report(
            w, RayAngles(phi, h), k, L; face=:o, margin_kwargs...,
        )
        @test !scalar.valid
        for seed in (1.0, -1.0)
            dual_h = ForwardDiff.Dual(h, seed)
            dual = grazing_interval_report(
                w, RayAngles(phi, dual_h), k, L; face=:o, margin_kwargs...,
            )
            @test dual.valid === scalar.valid
            @test dual.reason == scalar.reason
        end
    end

    gprime = UTDKernels.two_term_kernel_derivative(phi, w, k, L)
    G0 = UTDKernels.two_term_kernel(phi, w, k, L)
    boundary_reltol = abs(gprime) / max(1.0, abs(G0))
    scalar = grazing_interval_report(
        w, RayAngles(phi, h), k, L; face=:o,
        transition_margin=0.0, x_margin=0.0, branch_margin=0.0,
        gprime_reltol=boundary_reltol,
    )
    @test scalar.degenerate_odd
    for seed in (1.0, -1.0)
        dual_phi = ForwardDiff.Dual(phi, seed)
        dual = grazing_interval_report(
            w, RayAngles(dual_phi, h), k, L; face=:o,
            transition_margin=0.0, x_margin=0.0, branch_margin=0.0,
            gprime_reltol=boundary_reltol,
        )
        @test dual.degenerate_odd === scalar.degenerate_odd
    end
end

@testset "unequal L, impedance, and interior wedge are refused" begin
    ang = RayAngles(PHI, 1e-2)
    @test_throws ArgumentError pec_wedge_DsDh_grazing(W, ang, K, 1.0, 2.0, 3.0)
    iw = ImpedanceWedge(W.alpha, WedgeFaceMaterial(4.0 + 0.0im))
    @test_throws ArgumentError pec_wedge_DsDh_grazing(iw, ang, K, L)
    interior = Wedge(0.7π)
    @test_throws GrazingDomainError pec_wedge_DsDh_grazing(
        interior, RayAngles(0.3π, 1e-3), K, L,
    )
    @test pec_wedge_DsDh_grazing(
        interior, RayAngles(0.3π, 1e-3), K, L; on_fail=:four_term,
    ) == pec_wedge_DsDh(interior, RayAngles(0.3π, 1e-3), K, L)
    @test_throws GrazingDomainError pec_wedge_DsDh_grazing(W, ang, K, Inf)
end

@testset "complex k or L is refused cleanly, not by an internal MethodError" begin
    ang = RayAngles(PHI, 1e-2)
    # The four-term baseline handles complex media; the certified continuation
    # does not. Every complex-typed request (including a zero-imaginary Complex)
    # must yield a typed refusal and honour on_fail, never a raw MethodError.
    for (k, Lc) in (
        (Complex(K, 0.0), L),      # complex-typed k, zero imaginary
        (K + 1.0im, L),            # complex k, nonzero imaginary
        (K, Complex(L, 0.0)),      # complex-typed L, zero imaginary
        (K, L + 0.2im),            # complex L, nonzero imaginary
    )
        r = grazing_interval_report(W, ang, k, Lc)
        @test r.valid == false
        @test_throws GrazingDomainError two_term_kernel_derivative(PHI, W, k, Lc)
        @test_throws GrazingDomainError pec_wedge_Ds_linear(W, ang, k, Lc)
        @test_throws GrazingDomainError pec_wedge_DsDh_grazing(W, ang, k, Lc)
        @test pec_wedge_DsDh_grazing(W, ang, k, Lc; on_fail=:four_term) ==
              pec_wedge_DsDh(W, ang, k, Lc)
        # check_domain=false must still route through on_fail, not crash the
        # real-argument soft integrand.
        @test_throws GrazingDomainError pec_wedge_DsDh_grazing(
            W, ang, k, Lc; check_domain=false,
        )
        @test pec_wedge_DsDh_grazing(
            W, ang, k, Lc; check_domain=false, on_fail=:four_term,
        ) == pec_wedge_DsDh(W, ang, k, Lc)
    end
end

@testset "G' report is populated; tiny G' does not switch to four-term" begin
    r = grazing_interval_report(W, RayAngles(PHI, 1e-3), K, L)
    @test r.valid
    @test r.gprime_abs > 0
    @test r.degenerate_odd == false
    h = 1e-16
    graz = pec_wedge_DsDh_grazing(W, RayAngles(PHI, h), K, L)[1]
    @test graz != 0

    # For n=1/4 on this fixed branch, the two sigma terms cancel by symmetry,
    # so G and G' are zero. Roundoff-sized derivative noise must not be reported
    # as a nondegenerate coefficient-relative case.
    Wzero = Wedge(0.25π)
    rzero = grazing_interval_report(
        Wzero, RayAngles(0.1π, 1e-3), 37.0, 2.0; allow_interior=true,
    )
    @test rzero.valid
    @test rzero.degenerate_odd
end

@testset "AD through continuation vs finite difference; four-term AD remains" begin
    f_h(h) = abs(pec_wedge_DsDh_grazing(W, RayAngles(PHI, h), K, L; order=8)[1])
    h0 = 1e-3
    ad = ForwardDiff.derivative(f_h, h0)
    δ = 1e-8
    fd = (f_h(h0 + δ) - f_h(h0 - δ)) / (2δ)
    @test isfinite(ad)
    @test _rel(ad, fd) < 1e-5

    f_phi(phi) = abs(pec_wedge_DsDh(W, RayAngles(phi, 1e-2), K, L)[1])
    ad4 = ForwardDiff.derivative(f_phi, PHI)
    fd4 = (f_phi(PHI + 1e-7) - f_phi(PHI - 1e-7)) / 2e-7
    @test isfinite(ad4)
    @test _rel(ad4, fd4) < 1e-5
end

@testset "wedge_DsDh auto-routes to the most accurate method (exterior)" begin
    # Far from grazing: returns the four-term result unchanged.
    ang_far = RayAngles(PHI, 0.5)
    @test wedge_DsDh(W, ang_far, K, L) == pec_wedge_DsDh(W, ang_far, K, L)
    # Well-conditioned near grazing: matches four-term.
    ang_wc = RayAngles(PHI, 1e-2)
    a = wedge_DsDh(W, ang_wc, K, L)
    b = pec_wedge_DsDh(W, ang_wc, K, L)
    @test _rel(a[1], b[1]) < 5e-13
    @test _rel(a[2], b[2]) < 5e-13
    # Tiny grazing offset: keeps the soft coefficient (vs the O(h^3) linear
    # reference) while the four-term loses it to cancellation.
    h = 1e-16
    ref = pec_wedge_Ds_linear(W, RayAngles(PHI, h), K, L)
    auto = wedge_DsDh(W, RayAngles(PHI, h), K, L)[1]
    four = pec_wedge_DsDh(W, RayAngles(PHI, h), K, L)[1]
    @test _rel(auto, ref) < 1e-10
    @test four == 0 || _rel(four, ref) > 0.9
end

@testset "default router remains accurate across its near-grazing domain" begin
    # Deterministic low-discrepancy coverage over exterior angle, face offset,
    # observation angle, k, and L. The 64-point fixed rule is a stricter
    # reference than the router's default refinement tolerance in this domain.
    frac(x) = x - floor(x)
    accepted = 0
    worst = 0.0
    for j in 1:256
        n = 1.01 + 0.98 * frac(j * 0.6180339887498949)
        w = Wedge(n * π)
        h = 10.0^(-8 + 6 * frac(j * 0.4142135623730951))
        phi = h + (w.alpha - 2h) * (0.02 + 0.96 * frac(j * 0.7320508075688772))
        k = 10.0^(-2 + 6 * frac(j * 0.2718281828459045))
        Lc = 10.0^(-2 + 6 * frac(j * 0.1414213562373095))
        ang = RayAngles(phi, h)
        grazing_interval_report(w, ang, k, Lc).valid || continue

        accepted += 1
        routed = wedge_DsDh(w, ang, k, Lc)[1]
        fixed64 = UTDKernels._soft_continuation(w, phi, h, k, Lc, 64)
        discrepancy = _rel(routed, fixed64)
        worst = max(worst, discrepancy)
    end
    @test accepted >= 250
    @test worst < 1e-10
end

isdefined(@__MODULE__, :passive_wedge_oracle) ||
    include("support/passive_transition_oracle.jl")

@testset "Float32 azimuths preserve the represented opening and pair symmetry" begin
    w = Wedge(1.5f0 * Float32(π))
    x, y = 0.875f0, 0.125f0
    for k in (2f0^-12, (1f0-0.25f0im)*2f0^-12)
        pair = pec_wedge_DsDh(w, RayAngles(x,y), k, 1f0)
        ref = passive_wedge_oracle(big(π)*wedge_n(w), x, y, k, 1f0)
        @test pair[1] ≈ ref[1] rtol=1e-12
        @test pair[2] ≈ ref[2] rtol=1e-13
        @test iszero(first(pec_wedge_DsDh(w, RayAngles(x,0f0), k, 1f0)))
        @test iszero(first(pec_wedge_DsDh(w, RayAngles(0f0,y), k, 1f0)))
        @test pair == pec_wedge_DsDh(w, RayAngles(x,y), k, 1f0, 1f0, 1f0)
    end
    # The fourth image crosses a = 1/4 between represented azimuths.
    # A single native-width term here would dominate the soft difference.
    p, q = 2.418663f0, 0.00019538088f0
    for y in (prevfloat(q), q, nextfloat(q))
        ds, dh = pec_wedge_DsDh(w, RayAngles(p,y), 1f0, 1f0)
        ref = passive_wedge_oracle(big(π)*wedge_n(w), p, y, 1f0, 1f0)
        @test ds ≈ ref[1] rtol=0 atol=64eps(Float64)
        @test dh ≈ ref[2] rtol=0 atol=64eps(Float64)
    end
end

# Differentiate the unreduced cotangent and the distance independently.
# At a pole offset of one ulp these two products can each exceed 10^15.
function _isolated_pair_reference(beta, alpha, k, L)
    setprecision(BigFloat, 384) do
        p, b, a = big(π), BigFloat(beta), BigFloat(alpha)
        scale = Complex{BigFloat}(k) * BigFloat(L)
        g = gb = ga = zero(scale)
        for s in (-1, 1)
            N = round(Int, (b + s*p)/(2a))
            ψ, u = p*(p+s*b)/(2a), 2a*N-b
            f, _, fp, _ = passive_transition_oracle(2scale*cos(u/2)^2; digits=100)
            g += cot(ψ)*f
            v = cot(ψ)*fp*scale*sin(u)
            gb += -s*p*f/(2a*sin(ψ)^2) + v
            ga += ψ*f/(a*sin(ψ)^2) - 2N*v
        end
        return g, gb, ga
    end
end

@testset "Isolated image poles, passive media and small transition scales" begin
    for a in (0.7π, 1.5π), center in (Float64(π), 2a-π), side in (-1,1)
        b = nextfloat(center, side)
        k = side == 1 ? 1.0-0.25im : 1.0
        w = Wedge(a)
        g, gb, ga = _isolated_pair_reference(b, a, k, 1.0)
        @test two_term_kernel(b,w,k,1.0) ≈ g rtol=1e-13
        @test ForwardDiff.derivative(t->two_term_kernel(t,w,k,1.0),b) ≈ gb rtol=1e-13
        @test ForwardDiff.derivative(t->two_term_kernel(b,Wedge(t),k,1.0),a) ≈ ga rtol=1e-13
        if k isa Real
            @test two_term_kernel_derivative(b,w,k,1.0) ≈ gb rtol=1e-13
        end
    end
    b, w = 0.4, Wedge(1.5π)
    for (k,L) in ((1e-150,1e-173), (1f-22,1f-23))
        g, gb, _ = _isolated_pair_reference(b, w.alpha, k, L)
        @test two_term_kernel(b,w,k,L) ≈ g rtol=1e-13
        @test two_term_kernel_derivative(b,w,k,L) ≈ gb rtol=1e-13
        # At zero incidence angle both contributions to the hard field agree.
        c = -cis(-π/4)/(3sqrt(2π*Float64(k)))
        @test last(pec_wedge_DsDh(w,RayAngles(b,0.0),k,L)) ≈ 2c*g rtol=1e-13
    end
end


# At h below half a spacing the uncompensated four-term formula evaluates
# the same kernel twice. A compensated angular sum may recover part of the
# difference. Check the raw result on the scale of the pair, and require
# relative accuracy for each routed coefficient independently.
function _tiny_grazing_reference(w, phi, h, k, L)
    n = wedge_n(w)
    isfinite(L) && return passive_wedge_oracle(big(π)*n, phi, h, k, L)
    return setprecision(BigFloat, 384) do
        p, t, m = BigFloat(phi), BigFloat(h), BigFloat(n)
        g(x) = cot((big(π) - x)/(2m)) + cot((big(π) + x)/(2m))
        c = -cis(-big(π)/4)/(2m * sqrt(2big(π)*k))
        c*(g(p-t) - g(p+t)), c*(g(p-t) + g(p+t))
    end
end

@testset "wedge_DsDh keeps precision on interior wedges" begin
    Wi = Wedge(0.7π)
    phi = 0.35π
    a = wedge_DsDh(Wi, RayAngles(phi, 1e-2), K, L)
    b = pec_wedge_DsDh(Wi, RayAngles(phi, 1e-2), K, L)
    @test _rel(a[1], b[1]) < 5e-12
    @test _rel(a[2], b[2]) < 5e-12
    h = 1e-16
    ref = pec_wedge_Ds_linear(Wi, RayAngles(phi, h), K, L)
    auto = wedge_DsDh(Wi, RayAngles(phi, h), K, L)[1]
    four = pec_wedge_DsDh(Wi, RayAngles(phi, h), K, L)[1]
    @test _rel(auto, ref) < 1e-10
    soft, hard = _tiny_grazing_reference(Wi, phi, h, K, L)
    @test _rel(auto, soft) < 2e-13
    @test abs(four - soft) < 32eps() * abs(hard)
    uncorrected = two_term_kernel(phi-h, Wi, K, L) - two_term_kernel(phi+h, Wi, K, L)
    @test iszero(uncorrected) && !iszero(soft)
end

@testset "wedge_DsDh preserves reciprocal observation-face grazing" begin
    for (alpha, phi) in ((0.7π, 0.35π), (1.5π, PHI), (2π, 0.61π))
        w = Wedge(alpha)
        for Lval in (0.3, 1.0, Inf)
            h = 1.0e-16
            incident_grazing = wedge_DsDh(w, RayAngles(phi, h), K, Lval)
            observation_grazing = wedge_DsDh(w, RayAngles(h, phi), K, Lval)
            raw_observation = pec_wedge_DsDh(w, RayAngles(h, phi), K, Lval)

            @test _rel(observation_grazing[1], incident_grazing[1]) < 2e-13
            @test _rel(observation_grazing[2], incident_grazing[2]) < 2e-13
            ref = _tiny_grazing_reference(w, phi, h, K, Lval)
            @test phi - h == phi + h && !iszero(ref[1])
            for j in 1:2
                @test _rel(incident_grazing[j], ref[j]) < 2e-13
                @test _rel(observation_grazing[j], ref[j]) < 2e-13
                @test abs(raw_observation[j] - ref[j]) < 32eps() * abs(ref[2])
            end

            # Equal three-distance calls must retain the reciprocal continuation.
            @test wedge_DsDh(w, RayAngles(h, phi), K, Lval, Lval, Lval) ==
                  observation_grazing
        end
    end

    # A representable n-face offset uses the same reciprocal route.
    w = Wedge(1.5π)
    h_n = 1.0e-12
    inc_n = wedge_DsDh(w, RayAngles(PHI, w.alpha - h_n), K, L)
    obs_n = wedge_DsDh(w, RayAngles(w.alpha - h_n, PHI), K, L)
    @test _rel(obs_n[1], inc_n[1]) < 2e-13
    @test _rel(obs_n[2], inc_n[2]) < 2e-13

    # The reciprocal branch remains differentiable away from its discrete switch.
    f(h) = real(wedge_DsDh(W, RayAngles(h, PHI), K, L)[1])
    h0 = 1.0e-3
    ad = ForwardDiff.derivative(f, h0)
    fd = (f(h0 + 1.0e-8) - f(h0 - 1.0e-8)) / 2.0e-8
    @test isfinite(ad)
    @test _rel(ad, fd) < 1.0e-5
end

@testset "wedge_DsDh keeps precision in the infinite-distance limit L = Inf" begin
    a = wedge_DsDh(W, RayAngles(PHI, 1e-2), K, Inf)
    b = pec_wedge_DsDh(W, RayAngles(PHI, 1e-2), K, Inf)
    @test _rel(a[1], b[1]) < 5e-12
    @test _rel(a[2], b[2]) < 5e-12
    h = 1e-16
    ref = pec_wedge_Ds_linear(W, RayAngles(PHI, h), K, Inf)
    auto = wedge_DsDh(W, RayAngles(PHI, h), K, Inf)[1]
    four = pec_wedge_DsDh(W, RayAngles(PHI, h), K, Inf)[1]
    @test _rel(auto, ref) < 1e-9
    @test four == 0 || _rel(four, ref) > 0.9
end

@testset "wedge_DsDh dispatches non-continuation regimes to the right evaluator" begin
    ang = RayAngles(PHI, 1e-3)
    # Unequal distances: the three-distance four-term form (no grazing cancellation).
    @test wedge_DsDh(W, ang, K, 1.0, 2.5, 0.7) == pec_wedge_DsDh(W, ang, K, 1.0, 2.5, 0.7)
    # Impedance wedge: the impedance evaluator.
    iw = ImpedanceWedge(W.alpha, WedgeFaceMaterial(4.0 + 0.0im))
    @test wedge_DsDh(iw, ang, K, L) == impedance_wedge_DsDh(iw, ang, K, L)
    # Complex media: the complex-capable four-term (never a crash).
    @test wedge_DsDh(W, ang, K + 1.0im, L) == pec_wedge_DsDh(W, ang, K + 1.0im, L)

    # The three-distance overload must not reintroduce cancellation when its
    # three inputs are exactly the same common distance.
    tiny = RayAngles(PHI, 1e-16)
    common = wedge_DsDh(W, tiny, K, L)
    equal_three = wedge_DsDh(W, tiny, K, L, L, L)
    @test equal_three == common
    @test _rel(equal_three[1], pec_wedge_Ds_linear(W, tiny, K, L)) < 1e-10
    @test wedge_DsDh(W, tiny, K, L, L, L; order=4) ==
          wedge_DsDh(W, tiny, K, L; order=4)
    @test wedge_DsDh(W, tiny, K, L, L, L; quadrature_rtol=1e-9, max_order=64) ==
          wedge_DsDh(W, tiny, K, L; quadrature_rtol=1e-9, max_order=64)
    @test_throws ArgumentError wedge_DsDh(
        W, ang, K, 1.0, 2.5, 0.7; order=4,
    )
    @test_throws ArgumentError wedge_DsDh(
        W, ang, K, 1.0, 2.5, 0.7; quadrature_rtol=1e-9,
    )
end

@testset "wedge_DsDh is differentiable (finite and far-field)" begin
    for Lval in (L, Inf)
        f(h) = abs(wedge_DsDh(W, RayAngles(PHI, h), K, Lval)[1])
        h0 = 1e-3
        ad = ForwardDiff.derivative(f, h0)
        fd = (f(h0 + 1e-8) - f(h0 - 1e-8)) / 2e-8
        @test isfinite(ad)
        @test _rel(ad, fd) < 1e-5
    end
end

@testset "exact n-face continuation AD matches the interior one-sided limit" begin
    alpha = 1.5π
    w = Wedge(alpha)
    phi = 1.1
    k = 8.7
    step = 1.0e-6

    for Lval in (1.4, Inf), explicit_grazing in (false, true), projection in (real, imag)
        coefficient(x) = explicit_grazing ?
            pec_wedge_DsDh_grazing(
                w, RayAngles(phi, x), k, Lval; allow_infinite_L=true,
            )[1] :
            wedge_DsDh(w, RayAngles(phi, x), k, Lval)[1]
        f(x) = projection(coefficient(x))
        ad = ForwardDiff.derivative(f, alpha)
        one_sided = (f(alpha) - f(alpha - step)) / step
        @test isfinite(ad)
        @test ad ≈ one_sided rtol=3e-5 atol=2e-6
    end
end

@testset "pec_wedge_DsDh_grazing opt-in interior and far-field continuation" begin
    # Interior wedges are refused by default but available via allow_interior.
    Wi = Wedge(0.7π)
    ang_i = RayAngles(0.35π, 1e-2)
    @test_throws GrazingDomainError pec_wedge_DsDh_grazing(Wi, ang_i, K, L)
    gi = pec_wedge_DsDh_grazing(Wi, ang_i, K, L; allow_interior=true)
    fi = pec_wedge_DsDh(Wi, ang_i, K, L)
    @test _rel(gi[1], fi[1]) < 5e-12
    @test _rel(gi[2], fi[2]) < 5e-12
    # L = Inf is refused by default but available via allow_infinite_L.
    ang_f = RayAngles(PHI, 1e-2)
    @test_throws GrazingDomainError pec_wedge_DsDh_grazing(W, ang_f, K, Inf)
    gf = pec_wedge_DsDh_grazing(W, ang_f, K, Inf; allow_infinite_L=true)
    ff = pec_wedge_DsDh(W, ang_f, K, Inf)
    @test _rel(gf[1], ff[1]) < 5e-12
    @test _rel(gf[2], ff[2]) < 5e-12
end

@testset "infinite-distance limit uses the exact closed form, accurate near poles" begin
    # Ds_inf = C sum_sigma sin(sigma h/n) / [sin psi_sigma(phi-h) sin psi_sigma(phi+h)],
    # exact and cancellation-free; no quadrature and no wide pole fallback.
    # Tiny h: the closed form matches the O(h^3) linear limit while four-term collapses.
    h = 1e-16
    cf = wedge_DsDh(W, RayAngles(PHI, h), K, Inf)[1]
    ref = pec_wedge_Ds_linear(W, RayAngles(PHI, h), K, Inf)
    four = pec_wedge_DsDh(W, RayAngles(PHI, h), K, Inf)[1]
    @test _rel(cf, ref) < 1e-9
    @test four == 0 || _rel(four, ref) > 0.9
    # Near a cotangent pole (3e-3 away), where the finite-L quadrature would be
    # under-resolved, the closed form stays accurate at tiny h.
    n = 0.7
    Wp = Wedge(n * π)
    phi = (2n * π - π) - 3e-3   # psi_+ = pi pole at phi = 2 n pi - pi
    hn = 1e-10
    near = wedge_DsDh(Wp, RayAngles(phi, hn), K, Inf)[1]
    refn = pec_wedge_Ds_linear(Wp, RayAngles(phi, hn), K, Inf)
    @test isfinite(near) && near != 0
    @test _rel(near, refn) < 1e-6

    # The router must retain the exact closed form inside its ordinary finite-L
    # safety margin; only the pole itself requires fallback/refusal.
    h_tiny = 1e-16
    phi_tight = (2n * π - π) - 1e-4
    tight = wedge_DsDh(Wp, RayAngles(phi_tight, h_tiny), K, Inf)[1]
    C = UTDKernels.pec_wedge_prefactor(K, n)
    tight_ref = C * sum(
        sin(sigma * h_tiny / n) /
        (sin((π + sigma * (phi_tight - h_tiny)) / (2n)) *
         sin((π + sigma * (phi_tight + h_tiny)) / (2n)))
        for sigma in (+1, -1)
    )
    four_tight = pec_wedge_DsDh(Wp, RayAngles(phi_tight, h_tiny), K, Inf)[1]
    @test tight ≈ tight_ref rtol=2eps(Float64) atol=0
    @test _rel(four_tight, tight_ref) > 0.9
    # An exact cotangent pole inside the interval is refused, not silently wrong.
    @test_throws GrazingDomainError pec_wedge_DsDh_grazing(
        Wp, RayAngles(2n * π - π, 1e-3), K, Inf; allow_infinite_L=true, transition_margin=1e-2,
    )

    # The pole check is a primal-domain decision. A Dual tangent must not let
    # an exact zero sine denominator pass through as Inf/NaN coefficients.
    pole_wedge = Wedge(2π)
    pole_phi = 0.1
    pole_h = pole_phi + π
    @test_throws GrazingDomainError pec_wedge_DsDh_grazing(
        pole_wedge, RayAngles(pole_phi, pole_h), K, Inf;
        face=:o, allow_infinite_L=true, check_domain=false,
    )
    for seed in (1.0, -1.0)
        dual_h = ForwardDiff.Dual(pole_h, seed)
        @test_throws GrazingDomainError pec_wedge_DsDh_grazing(
            pole_wedge, RayAngles(pole_phi, dual_h), K, Inf;
            face=:o, allow_infinite_L=true, check_domain=false,
        )
    end
end

@testset "infinite-distance soft factorization stays accurate near nondiffracting n" begin
    # Reviewer stress case: n = 1 + 2^-40, phi = 1, h = 1e-16. The sigma-sum
    # evaluation loses ~5e-5 relative accuracy to subtraction between the two
    # sigma contributions; the factored product matches the independently
    # evaluated normalized coefficient to roundoff.
    n = 1 + 2.0^-40
    Wn = Wedge(n * π)
    phi = 1.0
    h = 1e-16
    ds, dh, info = pec_wedge_DsDh_grazing_info(
        Wn, RayAngles(phi, h), K, Inf; allow_infinite_L=true,
    )
    n_eff = UTDKernels.wedge_n(Wn)
    C = UTDKernels.pec_wedge_prefactor(K, n_eff)
    @test ds / C ≈ -4.0535660297703221e-28 rtol = 1e-12
    @test info.converged && isempty(info.orders) && info.derivative_calls == 0
    # The binary64 sigma-sum for the same geometry exhibits the residual
    # cancellation: it disagrees with the factored value by more than 1e-5
    # (the exact split of the error between the two orderings is incidental).
    sm1 = sin((π + (phi - h)) / (2n_eff))
    sp1 = sin((π + (phi + h)) / (2n_eff))
    sm2 = sin((π - (phi - h)) / (2n_eff))
    sp2 = sin((π - (phi + h)) / (2n_eff))
    direct = sin(h / n_eff) * (1 / (sm1 * sp1) - 1 / (sm2 * sp2))
    @test _rel(direct, ds / C) > 1e-5
    # Other nondiffracting angles n ≈ 1/m keep the same cancellation class;
    # verify against a BigFloat evaluation of the same factored algebra.
    for ntest in (0.5 + 2.0^-30, 1 / 3 + 2.0^-30)
        Wt = Wedge(ntest * π)
        nt = UTDKernels.wedge_n(Wt)
        phit = 0.4
        ht = 1e-12
        dst, _ = pec_wedge_DsDh_grazing(
            Wt, RayAngles(phit, ht), K, Inf;
            allow_infinite_L=true, allow_interior=true,
        )
        nb = BigFloat(nt)
        phib = BigFloat(phit)
        hb = BigFloat(ht)
        ppb = sin((π + (phib - hb)) / (2nb)) * sin((π + (phib + hb)) / (2nb))
        pmb = sin((π - (phib - hb)) / (2nb)) * sin((π - (phib + hb)) / (2nb))
        ref_ds = -sin(π / nb) * sin(phib / nb) * sin(hb / nb) / (ppb * pmb)
        Ct = UTDKernels.pec_wedge_prefactor(K, nt)
        @test _rel(dst / Ct, ref_ds) < 1e-14
        # sigma-sum still degrades measurably in binary64
        sm1t = sin((π + (phit - ht)) / (2nt))
        sp1t = sin((π + (phit + ht)) / (2nt))
        sm2t = sin((π - (phit - ht)) / (2nt))
        sp2t = sin((π - (phit + ht)) / (2nt))
        directt = sin(ht / nt) * (1 / (sm1t * sp1t) - 1 / (sm2t * sp2t))
        @test _rel(directt, ref_ds) > 1e-9
    end
end

@testset "adaptive evaluator diagnostics via pec_wedge_DsDh_grazing_info" begin
    # Finite-L converged path reports the refinement trace and agrees exactly
    # with the two-return-value evaluator.
    ds, dh, info = pec_wedge_DsDh_grazing_info(W, RayAngles(PHI, 1e-8), K, L)
    ds0, dh0 = pec_wedge_DsDh_grazing(W, RayAngles(PHI, 1e-8), K, L)
    @test (ds, dh) == (ds0, dh0)
    @test info.converged
    @test !isempty(info.orders)
    @test info.accepted_order == last(info.orders)
    @test info.accepted_order >= 8
    @test info.derivative_calls == sum(info.orders)
    @test info.report.valid
    @test info.face === :o
    @test info.h == 1e-8
    # Exact grazing h = 0: the closed-form limit runs no quadrature.
    dsz, dhz, info_z = pec_wedge_DsDh_grazing_info(W, RayAngles(PHI, 0.0), K, L)
    @test dsz == 0
    @test info_z.converged && isempty(info_z.orders) &&
          info_z.derivative_calls == 0 && info_z.accepted_order == 0
    # Infinite-distance closed form: no quadrature either.
    _, _, info_i = pec_wedge_DsDh_grazing_info(
        W, RayAngles(PHI, 1e-8), K, Inf; allow_infinite_L=true,
    )
    @test info_i.converged && isempty(info_i.orders) && info_i.derivative_calls == 0
    # Domain rejection with on_fail=:four_term reports converged=false and
    # returns the four-term baseline rather than a continuation estimate.
    ang_bad = RayAngles(PHI, PHI + 0.5)   # interval exits the exterior region
    dsf, dhf, info_f = pec_wedge_DsDh_grazing_info(
        W, ang_bad, K, L; on_fail=:four_term,
    )
    @test !info_f.converged && isempty(info_f.orders)
    @test info_f.report.valid == false
    @test (dsf, dhf) == pec_wedge_DsDh(W, ang_bad, K, L)
    # The default on_fail=:error still throws the typed domain error.
    @test_throws GrazingDomainError pec_wedge_DsDh_grazing_info(W, ang_bad, K, L)
end

@testset "transition method switch strictly inside the interval is invisible" begin
    # Preserve the historical stress interval and cover the current calibrated
    # Gaussian/series crossover, with both KP integer branches fixed.
    for target in (35.0, UTDKernels.MIN_F_PRIME_ASYMPTOTIC_THRESHOLD)
        n = UTDKernels.wedge_n(W)
        xterm(b) = K * L * UTDKernels.kp_aj(b, UTDKernels.kp_Nj(b, -1, n), n)
        lo, hi = 1.7, 2.35
        @test (xterm(lo) - target) * (xterm(hi) - target) < 0
        bstar = 0.5 * (lo + hi)
        for _ in 1:100
            mid = 0.5 * (lo + hi)
            if (xterm(mid) - target) * (xterm(hi) - target) < 0
                lo = mid
            else
                hi = mid
            end
            bstar = 0.5 * (lo + hi)
        end
        h = 3e-3
        phi = bstar + 0.35h   # off-center so the switch cannot coincide with a node
        ang = RayAngles(phi, h)
        ds, dh, info = pec_wedge_DsDh_grazing_info(W, ang, K, L)
        @test info.converged
        @test phi - h < bstar < phi + h
        nodes, _ = UTDKernels._cached_gauss_legendre_rule(info.accepted_order)
        node_beta = sort(phi .+ h .* nodes)
        spacing = minimum(diff(node_beta))
        @test minimum(abs.(node_beta .- bstar)) > 0.1 * spacing
        ref = UTDKernels._soft_continuation(W, phi, h, K, L, 256)
        @test _rel(ds, ref) < 1e-12
    end
end

@testset "n-face offset is limited to representable source angles" begin
    # W.alpha - 1e-16 rounds back to W.alpha, so the smallest representable
    # n-face offset is bounded below by the local ulp; the evaluator then
    # takes the exact h_n = 0 limit. This documents the input-precision floor
    # of the mirrored-face path, not a loss of accuracy at representable h.
    ang_round = RayAngles(PHI, W.alpha - 1e-16)
    loc = grazing_local_angles(W, ang_round; face=:n)
    @test loc.face === :n
    @test loc.h == 0
    h_rep = 1e-8
    ang_n = RayAngles(PHI, W.alpha - h_rep)
    ang_m = RayAngles(W.alpha - PHI, h_rep)
    dsn, dhn = pec_wedge_DsDh_grazing(W, ang_n, K, L; face=:n)
    dsm, dhm = pec_wedge_DsDh_grazing(W, ang_m, K, L; face=:o)
    # Both routes reduce to the same nominal local pair (alpha - PHI, h_rep),
    # but the n-face route recovers its offset as alpha - phip, whose binary64
    # rounding perturbs h by up to ~ulp(alpha)/h relatively. Compare each route
    # against a fixed high-order reference at its own recovered local pair.
    loc_n = grazing_local_angles(W, ang_n; face=:n)
    ref_n = UTDKernels._soft_continuation(W, loc_n.phi, loc_n.h, K, L, 256)
    ref_o = UTDKernels._soft_continuation(W, W.alpha - PHI, h_rep, K, L, 256)
    @test _rel(dsn, ref_n) < 1e-12
    @test _rel(dsm, ref_o) < 1e-12
    @test _rel(dsn, dsm) < 1e-6
    @test _rel(dhn, dhm) < 1e-12
end

# Keep the hot coefficient API allocation-free after the diagnostic API's
# metadata is added. The diagnostic entry point intentionally owns a trace.
function _grazing_router_allocations(wedge, angles, k, distance)
    wedge_DsDh(wedge, angles, k, distance)
    return @allocated wedge_DsDh(wedge, angles, k, distance)
end

@testset "grazing diagnostics preserve allocation-free coefficient routing" begin
    for h in (0.0, 1e-6, 0.2), distance in (7.0, Inf)
        angles = RayAngles(2.0, h)
        @test (@inferred wedge_DsDh(W, angles, 2pi, distance)) ==
              wedge_DsDh(W, angles, 2pi, distance)
        @test _grazing_router_allocations(W, angles, 2pi, distance) == 0
    end
end

@testset "Far-field pole, derivative and interval use the same opening" begin
    # The 60-degree wedge has two adjacent poles at its far face. At the
    # isolated pair take α itself. On the mirrored branch preserve n.
    for (a,opening) in ((pi/3,true),(pi/3+1e-7,false))
        w=Wedge(a)
        b=prevfloat(a)
        value,slope=setprecision(BigFloat,384) do
            n=opening ? BigFloat(a)/big(pi) : BigFloat(UTDKernels.wedge_n(w))
            psi(s)=(big(pi)+s*BigFloat(b))/(2n)
            sum(s->cot(psi(s)),(-1,1)), sum(s->-s*csc(psi(s))^2/(2n),(-1,1))
        end
        g(x)=real(two_term_kernel(x,w,4.,Inf))
        @test g(b)≈value rtol=8eps()
        @test two_term_kernel_derivative(b,w,4.,Inf)≈slope rtol=8eps()
        @test ForwardDiff.derivative(g,b)≈slope rtol=8eps()
    end

    w=Wedge(0.18pi)
    pole=6BigFloat(w.alpha)-big(pi)
    b=Float64(pole)
    @test b-eps(b)<pole<b+eps(b)
    report=grazing_interval_report(w,RayAngles(b,eps(b)),4.,Inf;
        allow_interior=true,allow_infinite_L=true,transition_margin=0.)
    @test !report.valid && iszero(report.min_abs_sin_psi)

    # Both endpoints round to the centre. Keep the half-width for the
    # four cotangents, as a perturbation smaller than an ulp still matters.
    p=nextfloat(6w.alpha-pi,6)
    h=0.4eps(p)
    soft,hard=setprecision(BigFloat,384) do
        n=BigFloat(w.alpha)/big(pi)
        pair(t)=sum(s->cot((big(pi)+s*t)/(2n)),(-1,1))
        c=-cispi(-big"0.25")/(2n*sqrt(8big(pi)))
        x,y=pair(BigFloat(p)-h),pair(BigFloat(p)+h)
        c*(x-y),c*(x+y)
    end
    ds,dh=pec_wedge_DsDh_grazing(w,RayAngles(p,h),4.,Inf;
        allow_interior=true,allow_infinite_L=true,transition_margin=0.)
    @test ds≈soft rtol=8eps()
    @test dh≈hard rtol=8eps()
end

@testset "Collapsed pole intervals, a single reduced endpoint and opening jets" begin
    w=Wedge(0.18pi)
    a=w.alpha
    pole=6BigFloat(a)-big(pi)
    b=Float64(pole)
    h=0.4eps(b)
    @test b-h==b==b+h
    @test BigFloat(b)-h<pole<BigFloat(b)+h
    rep=grazing_interval_report(w,RayAngles(b,h),4.,Inf;
        allow_interior=true,allow_infinite_L=true,transition_margin=0.)
    @test !rep.valid && iszero(rep.min_abs_sin_psi)

    # The lower endpoint alone approaches the order-three pole.
    h=.09
    p=b+h+6eps(b)
    soft,hard=setprecision(BigFloat,384) do
        r=BigFloat(a)/big(pi)
        pair(t)=sum(s->cot((big(pi)+s*t)/(2r)),(-1,1))
        c=-cispi(-big"0.25")/(2r*sqrt(8big(pi)))
        x,y=pair(BigFloat(p)-h),pair(BigFloat(p)+h)
        c*(x-y),c*(x+y)
    end
    ds,dh=pec_wedge_DsDh_grazing(w,RayAngles(p,h),4.,Inf;
        allow_interior=true,allow_infinite_L=true,transition_margin=0.)
    @test ds≈soft rtol=8eps()
    @test dh≈hard rtol=8eps()

    # For q=π(π+σβ)/(2α), d(cot q)/dα=q csc²(q)/α.
    u=nextfloat(6a-pi)
    g(t)=real(two_term_kernel(u,Wedge(t),4.,Inf))
    d,dd=setprecision(BigFloat,384) do
        x=BigFloat(a)
        q(s)=big(pi)*(big(pi)+s*BigFloat(u))/(2x)
        sum(s->q(s)*csc(q(s))^2/x,(-1,1)),
            sum(s->2q(s)*csc(q(s))^2*(q(s)*cot(q(s))-1)/x^2,(-1,1))
    end
    @test ForwardDiff.derivative(g,a)≈d rtol=16eps()
    @test ForwardDiff.derivative(t->ForwardDiff.derivative(g,t),a)≈dd rtol=16eps()

    # Keep opening dependence live while differentiating the exact
    # exchange cancellation at a binary submultiple of π.
    for n in (.5,.25,.125)
        α=n*pi
        β=.6α
        for distance in (1.,Inf)
            x=ForwardDiff.Dual(β,1.)
            r=Wedge(ForwardDiff.Dual(α,0.))
            @test iszero(two_term_kernel(x,r,4.,distance))
            @test iszero(two_term_kernel_derivative(x,r,4.,distance))
        end
        slope=ForwardDiff.derivative(t->real(two_term_kernel(β,Wedge(t),4.,Inf)),α)
        @test slope≈1/(n*sin(β/(2n)))^2 rtol=16eps()
    end
end

@testset "Far-field seam keeps the active precision" begin
    for bits in (128,256,512)
        setprecision(BigFloat,bits) do
            a=big(pi)/3
            w=Wedge(a)
            n=UTDKernels.wedge_n(w)
            b=prevfloat(a)
            g,d=setprecision(BigFloat,4bits+128) do
                q(s)=(big(pi)+s*b)/(2n)
                sum(s->cot(q(s)),(-1,1)), sum(s->-s*csc(q(s))^2/(2n),(-1,1))
            end
            @test two_term_kernel(b,w,4.,Inf)≈g rtol=8eps(BigFloat)
            @test two_term_kernel_derivative(b,w,4.,Inf)≈d rtol=8eps(BigFloat)
        end
    end
end

@testset "Two grazing rays retain the product of both offsets" begin
    # The oracle sums all four terms independently, including their KP
    # image indices. Use the represented angles, even at the rounded face.
    for T in (Float32, Float64), n in (1.5, 2.0)
        w = Wedge(T(n*π))
        a = w.alpha
        t = a - prevfloat(a)
        for (x, y) in ((T(5e-8), T(5e-8)), (eps(T)/16, t), (3t, 4t)),
                scale in (T(1e-18), T(2), T(1e4))
            for (phi, h, q, r, orient) in (
                (x, y, x, y, 1), (a-x, a-y, a-(a-x), a-(a-y), 1),
                (x, a-y, x, a-(a-y), -1),
            )
                orient == -1 && n != 2 && continue
                ref = passive_wedge_oracle(big(π)*wedge_n(w), q, r, scale, T(1.5))
                for ang in (RayAngles(phi,h), RayAngles(h,phi))
                    ds, dh = wedge_DsDh(w, ang, scale, T(1.5))
                    if iszero(q) || iszero(r)
                        # The two paired kernels coincide identically.
                        @test iszero(ds)
                    else
                        @test ds ≈ ref[1] rtol=128eps(T) atol=0
                    end
                    @test dh ≈ orient*ref[2] rtol=128eps(T) atol=0
                end
            end
        end
    end
    # The leading hard term is constant at n=2. Its angular derivative
    # first occurs at the next order in sqrt(kL).
    for k in (1e-38, 2.0, 1e4)
        x, y = 5e-8, 3e-8
        f(t) = RayAngles(x+t, y+0.3t)
        expected = setprecision(BigFloat, 448) do
            d = big"1e-32"
            g(t) = passive_wedge_oracle(2big(π), f(t).phi, f(t).phip, k, 1; digits=110)
            (g(d) .- g(-d)) ./ (2d)
        end
        for i in 1:2
            a = ForwardDiff.derivative(t -> wedge_DsDh(Wedge(2π), f(t), k, 1.0)[i], 0.0)
            @test a ≈ expected[i] rtol=512eps() atol=0
        end
    end
end

@testset "Soft frequency derivative at a nearly flat wedge" begin
    w = Wedge((1+1e-11)*π)
    x, h, k = 1e-11/8, 1e-11/9, 1e-18
    ref = setprecision(BigFloat, 512) do
        d = big"1e-25"
        g(t) = passive_wedge_oracle(big(π)*wedge_n(w), x, h, k*(1+t), 1; digits=125)[1]
        (g(d)-g(-d))/(2d)
    end
    dv = ForwardDiff.derivative(t -> wedge_DsDh(w, RayAngles(x,h), k*(1+t), 1.0)[1], 0.0)
    @test !iszero(ref) && isapprox(dv, ref; rtol=512eps(), atol=0)
end

@testset "Image switch and scale at double grazing" begin
    # This opening rounds nπ upwards. The reflected + image has already
    # changed at the represented n even though 2x < alpha - Float64(π).
    a = nextfloat(Float64(π), 2)
    b = (a - Float64(π) + (a/π - 1)*π)/4
    for (alpha, x, k, l) in ((a, b, 2.0, 1.5),
                              (2π, 1e-170, 1e-300, 1e300),
                              (2π, 1e-125, 1e-300, 1e130),
                              (1.5π, 1e-170, 4e-300, 1e300))
        w = Wedge(alpha)
        ref = setprecision(BigFloat, 1600) do
            passive_wedge_oracle(big(π)*wedge_n(w), x, x, k, l; digits=460)
        end
        ds, dh = wedge_DsDh(w, RayAngles(x,x), k, l)
        @test !iszero(ds) && isapprox(ds, ref[1]; rtol=128eps(), atol=0)
        @test dh ≈ ref[2] rtol=128eps() atol=0
    end
end

@testset "Representable far-field products below normal angle precision" begin
    t, h, k = nextfloat(0.0), 5e-8, 1e-300
    for w in (Wedge(1.5π), Wedge(2π))
        ref = setprecision(BigFloat, 1536) do
            n = BigFloat(wedge_n(w))
            p = BigFloat(π)
            g(b) = cot((p+b)/(2n)) + cot((p-b)/(2n))
            c = -cis(-p/4)/(2n*sqrt(2p*k))
            c*(g(BigFloat(t)-h)-g(BigFloat(t)+h))
        end
        for ang in (RayAngles(h,t), RayAngles(t,h))
            ds = first(wedge_DsDh(w, ang, k, Inf))
            @test !iszero(ds) && isapprox(ds, ref; rtol=128eps(), atol=0)
        end
    end
end

@testset "A fixed half-plane may carry a zero opening tangent" begin
    g(x) = RayAngles(5e-8+x, (2π-5e-8)+0.3x)
    for i in 1:2
        f(t) = wedge_DsDh(Wedge(2π), g(t), 2.0, 1.5)[i]
        h(t) = wedge_DsDh(Wedge(2π+zero(t)), g(t), 2.0, 1.5)[i]
        @test ForwardDiff.derivative(f, 0.0) ≈ ForwardDiff.derivative(h, 0.0) rtol=64eps() atol=0
    end
    w = Wedge(3.1730085801256913)
    ang = RayAngles(0.031415926535898184, 6.938893903907228e-18)
    exact = passive_wedge_oracle(big(π)*wedge_n(w), ang.phi, ang.phip, 2.0, 1.5)
    @test first(wedge_DsDh(w, ang, 2, 1.5)) ≈ exact[1] rtol=128eps() atol=0
end
