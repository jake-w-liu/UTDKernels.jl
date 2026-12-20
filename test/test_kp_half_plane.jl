using Test, UTDKernels

@noinline function half_plane_term_bytes(φ, φp, n)
    UTDKernels.kp_four_terms(φ, φp, n)
    return @allocated UTDKernels.kp_four_terms(φ, φp, n)
end

@testset "Half-plane image orders at odd multiples of π" begin
    setprecision(BigFloat, 256) do
        # The fast comparisons must agree with rounding the exact quotient,
        # even for the floats immediately adjacent to each transition.
        for T in (Float16, Float32, Float64), s in (-1, 1)
            for m in -5:5
                center = T(m * big(π))
                for β in (prevfloat(center), center, nextfloat(center))
                    reference = round(Int, (BigFloat(β) / big(π) + s) / 4)
                    @test UTDKernels.kp_Nj(β, s, T(2)) == reference
                end
            end
            for n in (prevfloat(T(2)), nextfloat(T(2)))
                for β in (-T(π), T(π), T(3π))
                    reference = round(Int, (BigFloat(β)/big(π) + s) / (2BigFloat(n)))
                    @test UTDKernels.kp_Nj(β, s, n) == reference
                end
            end
        end
    end
    if Base.JLOptions().compile_enabled != 3
        @test half_plane_term_bytes(Float64(π), 0., 2.) == 0
        @test half_plane_term_bytes(2π, Float64(π), 2.) == 0
    end
end
