module LargeFiniteCarrierTests

using Test, UTDKernels, ForwardDiff

function exact_carrier(factors)
    return setprecision(BigFloat,512) do
        cis(prod(BigFloat.(factors)))
    end
end

@testset "Finite large carriers use the exact product of represented factors" begin
    for (T,factors) in ((Float16,(Float16(177),Float16(30.5))),
                        (Float16,(Float16(33.625),Float16(99.5),Float16(.9375))),
                        (Float32,(Float32(1e7),Float32(1e7+3))),
                        (Float32,(Float32(1e7),Float32(1e7+3),Float32(.33))),
                        (Float64,(1e12+.25,1e7+.75)),
                        (Float64,(1e12+.25,1e7+.75,.375)),
                        (Float64,(Float32(246048),1e18+.5,Float32(.73))),
                        (Float64,(nextfloat(1e100),nextfloat(1e100),nextfloat(1e100))),
                        (Float64,(1e-300,1e20,1e300)),
                        (Float64,(1e200,1e200,1e-100)),
                        (Float64,(1e308,3.,.53)))
        for args in (factors, reverse(factors), (-first(factors),Base.tail(factors)...))
            reference=Complex{T}(exact_carrier(args))
            result=UTDKernels._cis_product(args...)
            @test result isa Complex{T}
            @test result ≈ reference rtol=8eps(T) atol=nextfloat(zero(T))
        end
    end
    setprecision(BigFloat,160) do
        args=(BigFloat("1.23456789123456789e39"),BigFloat("9.87654321987654321e50"),BigFloat(".91827364554637281"))
        for factors in (args,Base.front(args))
            @test abs(UTDKernels._cis_product(factors...)-exact_carrier(factors)) <= 12eps(BigFloat)
        end
    end
end

@testset "Public geometrical-optics incident ray retains finite range phase" begin
    k,range=1e12+.25,1e7+.75
    ray=first(UTDKernels.FaceEdge.wedge_go_terms(.4,.4,1.2,k,range,:soft))
    @test ray ≈ ComplexF64(exact_carrier((k,range))) rtol=6eps()
    for angle in (.45,.9)
        terms=UTDKernels.FaceEdge.wedge_go_terms(angle,.4,1.2,k,range,:soft)
        @test first(terms) ≈ ComplexF64(exact_carrier((k,range,cos(angle-.4)))) rtol=8eps()
    end
end

@testset "Large-product carrier first and second derivatives" begin
    for (a,b,c) in ((1e12+.25,1e7+.75,.375),(Float32(1e7),Float32(1e7+3),Float32(.33)))
        T=typeof(a)
        factor=inv(a*b)
        true_slope=BigFloat(a)*BigFloat(b)*BigFloat(factor)
        ref=exact_carrier((a,b,c))
        wave(t)=UTDKernels._cis_product(a,b,c+factor*t)
        first_derivative=ForwardDiff.derivative(wave,zero(T))
        second=ForwardDiff.derivative(t->ForwardDiff.derivative(wave,t),zero(T))
        @test first_derivative ≈ Complex{T}(im*true_slope*ref) rtol=12eps(T)
        @test second ≈ Complex{T}(-true_slope^2*ref) rtol=18eps(T)
        cancel(t)=UTDKernels._cis_product(a*(one(t)+t),b*(one(t)-t),c)
        @test iszero(ForwardDiff.derivative(cancel,zero(T)))
        @test ForwardDiff.derivative(t->ForwardDiff.derivative(cancel,t),zero(T)) ≈
              Complex{T}(-2im*BigFloat(a)*BigFloat(b)*BigFloat(c)*ref) rtol=18eps(T)
    end
end

@noinline pair(a,b)=UTDKernels._cis_product(a,b)
@noinline triple(a,b,c)=UTDKernels._cis_product(a,b,c)

@testset "Ordinary archived carriers and binary allocation bounds" begin
    for inputs in ((2.3,.4),(211.,.37,-.124),(4096.,1.3,.7),(1f0,.4f0,3f0),(Float16(3),Float16(.4)),(0.,1.7,-3.4))
        @test UTDKernels._cis_product(inputs...) === exp(im*prod(float.(inputs)))
    end
    a,b=1e12+.25,1e7+.75
    pair(3.,.4); triple(3.,.4,.6); pair(a,b); triple(a,b,.6)
    @test @allocated(pair(3.,.4)) == 0
    @test @allocated(triple(3.,.4,.6)) == 0
    @test @allocated(pair(a,b)) == 0
    @test @allocated(triple(a,b,.6)) == 0
end

end
