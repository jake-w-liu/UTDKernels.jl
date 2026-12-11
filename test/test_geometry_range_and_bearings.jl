module GeometryRangeAndBearingsTests

using Test, UTDKernels, ForwardDiff, LinearAlgebra
import UTDKernels.CurvatureMeasure as C
import UTDKernels.CurvatureMeasure.MonostaticAssembly as M

@noinline alias_probe() = C.polygon_alias_sum(32,1,5.,.3;ell_max=6)

@testset "Hessian geometry retains representable projections and transition arguments" begin
    for T in (Float32, Float64)
        r1,r2,beta = T === Float32 ? (T(1e30),T(1e-30),T(1e-25)) : (T(1e300),T(1e-300),T(1e-200))
        for angle in (zero(T), beta, T(0.71)), (a,b) in ((r1,r2),(r2,r1))
            theta=BigFloat(angle)
            expected=T(inv(cos(theta)^2/BigFloat(a) + sin(theta)^2/BigFloat(b)))
            result=directional_effective_L(a,b,angle)
            @test result isa T
            @test result ≈ expected rtol=8eps(T) atol=nextfloat(zero(T))
        end
        k,delta,g = T === Float32 ? (T(1e-40),T(1e20),T(1e-19)) : (T(1e-320),T(1e100),T(1e-210))
        expected = T(BigFloat(k)*(BigFloat(delta)/BigFloat(g))^2/2)
        H = fill(one(T),1,1)
        f(t) = hessian_transition_argument(k,delta*t,H,[g])
        @test f(one(T)) ≈ expected rtol=6eps(T)
        @test f(-one(T)) ≈ expected rtol=6eps(T)
        @test ForwardDiff.derivative(f,one(T)) ≈ 2expected rtol=8eps(T)
    end
    angle=Float64(pi/2)
    @test ForwardDiff.derivative(r->directional_effective_L(r,2.,angle),2.) ≈
          cos(angle)^2 rtol=8eps()
end

@testset "Curvature accumulation retains finite weighted and cancelling fields" begin
    for T in (Float32,Float64)
        a=T(.7)*floatmax(T)
        delta=T(3)
        x=BigFloat(delta)
        n=1+x/big(pi)
        bias=tan(x/(2n))/(x/(2n))/n^2
        expected=T(x*bias*BigFloat(a))
        @test curvature_measure_sum([delta],[a];require_closed=false) ≈ expected rtol=6eps(T)
        for amplitudes in ([a,a,-a,-a], complex.([a,a,-a,-a],[a,a,-a,-a]))
            turns=fill(T(pi/2),4)
            @test iszero(debiased_curvature_measure_sum(turns,amplitudes))
            @test iszero(curvature_measure_sum(turns,amplitudes))
        end
        sample = T === Float32 ? T(1e10) : T(1e16)
        cancellation = complex.([sample,1,-sample],[-sample,2,sample])
        @test debiased_curvature_measure_sum(ones(T,3),cancellation;require_closed=false) == 1+2im
        @test_throws DomainError debiased_curvature_measure_sum([delta],[a];require_closed=false)
    end
end

@testset "Finite large bearings retain the discrete and continuous ray geometry" begin
    @test C.polygon_alias_sum(4,0,1f0,.4f0;ell_max=2) isa ComplexF64
    alias_probe()
    @test @allocated(alias_probe()) == 0
    for phi in (0.8,1e20,1e300,floatmax(Float64)), (N,z) in ((3,4.),(4,1.))
        # Exact Fourier phases at the represented bearing and ideal polygon nodes.
        expected=setprecision(BigFloat,1536) do
            step=2big(pi)/N
            ComplexF64(step*sum(cis(-BigFloat(z)*cos(step*j-BigFloat(phi))) for j in 0:N-1))
        end
        @test C.polygon_measure_sum(N,0,z,phi) ≈ expected rtol=3e-14 atol=3e-14
        @test C.polygon_alias_sum(N,0,z,phi;ell_max=12) ≈ expected rtol=5e-14 atol=3e-14
    end
    for phi in (1e20,1e300)
        bearing=Float64(rem2pi(phi,RoundNearest))
        @test C.smooth_polygon_sum(11,.7,phi) ≈ C.smooth_polygon_sum(11,.7,bearing) rtol=2e-14
        @test C.nonuniform_measure_sum(11,.7,phi) ≈ C.nonuniform_measure_sum(11,.7,bearing) rtol=2e-14
        @test M.monostatic_continuum_integrand(1.,3.,phi,2.)(.7) ≈
              M.monostatic_continuum_integrand(1.,3.,bearing,2.)(.7) rtol=2e-14
        @test M.cylinder_line_source_scattered(2.,1.,3.,phi,3.,.7;m_max=3) ≈
              M.cylinder_line_source_scattered(2.,1.,3.,bearing,3.,.7;m_max=3) rtol=2e-14
    end
end

@testset "Translated and nearly flat monostatic seams preserve their bearings" begin
    ox,oy = 1e15,3141592653589793.
    local_points = [eps(ox) -6eps(oy); 58eps(ox) -3eps(oy); eps(ox) 0.]
    for shift in ([0. 0.],[ox oy])
        points=local_points .+ shift
        observer=Tuple([4.,-12.] + vec(shift))
        seams=M.monostatic_seam_geometry(points,observer)
        center=vec(sum(BigFloat.(points),dims=1))/3
        angles=[Float64(atan(BigFloat(points[j,2])-center[2],BigFloat(points[j,1])-center[1])) for j in 1:3]
        @test [s.theta for s in seams] ≈ angles atol=4eps() rtol=0
    end
    for phi in (0.,.65,-.8), height in (1e-5,1e-12)
        points=[-1. 0.; 0. -height; 1. 0.; 1. 1.; -1. 1.]
        rotation=[cos(phi) -sin(phi); sin(phi) cos(phi)]
        vertices=points*rotation'
        obs=Tuple(rotation*[0.,-2.])
        seam=M.monostatic_seam_geometry(vertices,obs)[2]
        wide=BigFloat.(vertices)
        tangent=normalize(wide[2,:]-wide[1,:])+normalize(wide[3,:]-wide[2,:])
        normal=normalize([tangent[2],-tangent[1]])
        out=normalize(collect(BigFloat.(obs))-wide[2,:])
        expected=atan(normal[1]*out[2]-normal[2]*out[1],dot(normal,out))
        @test seam.eta ≈ Float64(expected) atol=5eps() rtol=0
    end
end

@testset "Monostatic phase retains the low part of a finite range product" begin
    for (k,rho) in ((1e12+.25,1e7+.75),(1e25,1e20),(1e200,1e50))
        expected=setprecision(BigFloat,1024) do
            ComplexF64(cis(-BigFloat(k)*BigFloat(rho))/sqrt(BigFloat(rho)))
        end
        @test M.incident_cylindrical_wave(k,rho) ≈ expected rtol=6eps()
        derivative=ForwardDiff.derivative(r->M.incident_cylindrical_wave(k,r),rho)
        @test derivative ≈ (-im*k-inv(2rho))*expected rtol=12eps()
    end
end

end
