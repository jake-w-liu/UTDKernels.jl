using Test
using ForwardDiff
using UTDKernels

@testset "Generalized Li/Lro/Lrn wedge API" begin
    w = Wedge(3π / 2)
    k = 12.0
    L = 0.73

    for phi in (0.31, 0.77, 1.14, 1.92, 2.41)
        for phip in (0.25, 0.64, 1.33)
            ang = RayAngles(phi, phip)
            Ds0, Dh0 = pec_wedge_DsDh(w, ang, k, L)
            Ds1, Dh1 = pec_wedge_DsDh(w, ang, k, L, L, L)
            @test isapprox(Ds0, Ds1; rtol = 1e-12, atol = 1e-12)
            @test isapprox(Dh0, Dh1; rtol = 1e-12, atol = 1e-12)
        end
    end

    ang = RayAngles(0.9, 0.45)
    @test_throws DomainError pec_wedge_DsDh(w, ang, 0.0, L)
    @test_throws DomainError pec_wedge_DsDh(w, ang, -1.0, L)
    @test_throws DomainError pec_wedge_DsDh(w, ang, 0.0 + 0.0im, L)
    @test_throws DomainError pec_wedge_DsDh(w, ang, -1.0 + 0.0im, L)
    @test_throws DomainError pec_wedge_DsDh(w, ang, 0.0, L, L, L)
    @test_throws DomainError pec_wedge_DsDh(w, ang, -1.0, L, L, L)
    @test_throws DomainError wedge_transition_args(w, ang, 0.0, L)
    @test_throws DomainError pec_wedge_apply_sh(1.0, 1.0, 1.0, 1.0, 0.0, 1.0, Inf)
    @test_throws DomainError pec_wedge_DsDh(w, ang, k, 0.0)
    @test_throws DomainError pec_wedge_DsDh(w, ang, k, -1.0)
    @test_throws DomainError pec_wedge_DsDh(w, ang, k, 0.0 + 0.0im)
    Ds_inf, Dh_inf = pec_wedge_DsDh(w, ang, k, Inf)
    @test isfinite(real(Ds_inf)) && isfinite(imag(Ds_inf))
    @test isfinite(real(Dh_inf)) && isfinite(imag(Dh_inf))
    Ds_c, Dh_c = pec_wedge_DsDh(w, ang, k, L + 0.2im)
    @test isfinite(real(Ds_c)) && isfinite(imag(Ds_c))
    @test isfinite(real(Dh_c)) && isfinite(imag(Dh_c))

    @test_throws DomainError pec_wedge_DsDh(w, ang, k, 0.0, 1.0, 1.0)
    @test_throws DomainError pec_wedge_DsDh(w, ang, k, 1.0, -1.0, 1.0)
    @test_throws DomainError pec_wedge_DsDh(w, ang, k, 1.0, 1.0, 0.0)
end

@testset "A seed on a distance or a sign does not select another evaluation" begin
    lead(z) = complex(ForwardDiff.value(real(z)), ForwardDiff.value(imag(z)))
    slope(z) = complex(ForwardDiff.partials(real(z), 1), ForwardDiff.partials(imag(z), 1))
    k = 12.0
    # Next to a face the four-term soft sum cancels, so a changed route shows.
    for alpha in (2.2, 3π/2, 2π), h in (1e-6, 1e-12), side in (:o, :n), L in (0.73, Inf)
        w = Wedge(alpha)
        ang = side === :o ? RayAngles(0.9, h) : RayAngles(alpha - 0.9, alpha - h)
        plain = wedge_DsDh(w, ang, k, L, L, L)
        @test plain == wedge_DsDh(w, ang, k, L)
        for j in 1:3
            distances = ntuple(i -> ForwardDiff.Dual(L, i == j ? 1.0 : 0.0), 3)
            live = wedge_DsDh(w, ang, k, distances...)
            @test all(isapprox.(lead.(live), plain; rtol=1e-13))
            isinf(L) && continue
            four = pec_wedge_DsDh(w, ang, k, distances...)
            @test all(isapprox.(slope.(live), slope.(four); rtol=1e-13))
        end
        # Plain numbers may stand beside the live one.
        live = wedge_DsDh(w, ang, k, L, ForwardDiff.Dual(L, 1.0), L)
        @test lead.(live) == plain
        # The common distance moves all three together.
        common = ForwardDiff.Dual(L, 1.0)
        isinf(L) || @test wedge_DsDh(w, ang, k, common, common, common) == wedge_DsDh(w, ang, k, common)
        # Ds = I + Rs*R and Dh = I + Rh*R with R = (Dh-Ds)/2 at Rs=-1, Rh=1.
        reflected = (plain[2] - plain[1]) / 2
        live = wedge_DsDh(w, ang, k, L, L, L; Rs=ForwardDiff.Dual(-1.0, 1.0), Rh=ForwardDiff.Dual(1.0, -2.0))
        @test all(isapprox.(lead.(live), plain; rtol=1e-13))
        @test slope(live[1]) ≈ reflected rtol=1e-12
        @test slope(live[2]) ≈ -2reflected rtol=1e-12
    end
end
