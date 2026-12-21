# Unsigned ordering agrees with numerical ordering on nonnegative
# floats. Every negative bit pattern, NaN and infinity sorts at or above
# +Inf, so testing the extrema also validates the interior of the block.
@inline _transition_bits(x::Float32) = reinterpret(UInt32, x)
@inline _transition_bits(x::Float64) = reinterpret(UInt64, x)

@inline function _transition_block_interval(x::Array{T}, lo, hi) where T
    smallest, largest = _transition_bits(T(Inf)), _transition_bits(zero(T))
    @inbounds @simd for j in lo:hi
        bits = _transition_bits(x[j])
        smallest = min(smallest, bits)
        largest = max(largest, bits)
    end
    if iszero(smallest) || largest >= _transition_bits(T(Inf))
        return :mixed
    end
    a = _real_transition_interval(Float64(reinterpret(T, smallest)))
    b = _real_transition_interval(Float64(reinterpret(T, largest)))
    return a === b ? a : :mixed
end

# A separate loop for each fixed interval lets the compiler eliminate
# unused polynomials before vectorization.
@noinline function _transition_run!(dest, x, lo, hi, ::Val{interval}) where interval
    @inbounds @simd for j in lo:hi
        dest[j] = _positive_transition(Float64(x[j]), interval)
    end
    return nothing
end

# Amortize the range check while keeping mixed blocks near a change of
# polynomial short on a logarithmic sweep.
const _TRANSITION_BLOCK_SIZE = 32

function _transition_array!(dest, x)
    block = _TRANSITION_BLOCK_SIZE
    @inbounds for lo in 1:block:length(x)
        hi = min(lo+block-1, length(x))
        interval = _transition_block_interval(x, lo, hi)
        if interval === :series
            _transition_run!(dest, x, lo, hi, Val(:series))
        elseif interval === :root
            _transition_run!(dest, x, lo, hi, Val(:root))
        elseif interval === :near
            _transition_run!(dest, x, lo, hi, Val(:near))
        elseif interval === :middle
            _transition_run!(dest, x, lo, hi, Val(:middle))
        elseif interval === :far
            _transition_run!(dest, x, lo, hi, Val(:far))
        elseif interval === :moments
            _transition_run!(dest, x, lo, hi, Val(:moments))
        elseif interval === :leading
            _transition_run!(dest, x, lo, hi, Val(:leading))
        else
            for j in lo:hi
                dest[j] = F_utd(x[j])
            end
        end
    end
    return dest
end

"""
    F_utd!(dest, x)

Write `F_utd(x[i])` to each corresponding element of `dest` and return
`dest`. The input is an array of `Float32` or `Float64` and the output
has element type `ComplexF64`. The two arrays must have identical axes
and disjoint storage. Scalar domain errors propagate and may leave earlier
elements written. Dense arrays of nearby positive arguments can share
a vectorized polynomial evaluation.
"""
function F_utd!(dest::AbstractArray{ComplexF64}, x::AbstractArray{T}) where {T<:Union{Float32,Float64}}
    axes(dest) == axes(x) || throw(DimensionMismatch("output and input axes must match"))
    Base.mightalias(dest, x) && throw(ArgumentError("output must not alias the transition arguments"))
    if dest isa Array && x isa Array && isconcretetype(T) && length(x) >= _TRANSITION_BLOCK_SIZE
        return _transition_array!(dest, x)
    end
    for j in eachindex(dest, x)
        dest[j] = F_utd(x[j])
    end
    return dest
end
