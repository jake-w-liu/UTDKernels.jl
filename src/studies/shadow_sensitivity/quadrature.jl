function _panel_count(kappa::Real, span_root::Real,
                      phase_increment::Real, max_panels::Integer)
    # span_root = sqrt(high^2-low^2), evaluated without squaring either
    # endpoint. Compare square roots before forming the panel estimate.
    normalized = (sqrt(kappa) * span_root) / sqrt(phase_increment)
    isfinite(normalized) && normalized <= sqrt(float(max_panels)) ||
        throw(ArgumentError(
            "quadrature needs more than max_panels=$max_panels; narrow the " *
            "interval or increase phase_increment"))
    estimate = normalized^2
    estimate <= max_panels || throw(ArgumentError("quadrature panel estimate exceeds max_panels=$max_panels"))
    return max(8, ceil(Int, estimate))
end

function composite_phase_quadrature(
    amplitude,
    lo::Real,
    hi::Real,
    kappa::Real;
    phase_increment::Real=2.0,
    order::Integer=16,
    max_panels::Integer=DEFAULT_MAX_PANELS,
)
    l, h = UTDKernels._primal_value.((lo, hi))
    isfinite(lo) && isfinite(hi) && l < h || throw(ArgumentError(
        "quadrature requires finite lo < hi",
    ))
    _validate_positive(kappa, "kappa")
    _validate_positive(phase_increment, "phase_increment")
    1 <= order <= typemax(Int) || throw(ArgumentError("order must be a positive representable Int"))
    8 <= max_panels <= typemax(Int) || throw(ArgumentError("max_panels must be a representable Int of at least 8"))
    nodes, weights = gausslegendre(order)
    center = lo / 2 + hi / 2
    sample = _validate_finite(amplitude(center), "amplitude value")
    parameter = float(kappa)
    increment = float(phase_increment)
    sample_type = promote_type(typeof(sample), typeof(parameter), typeof(center))

    function side(a::Real, b::Real)
        # Use the primal sign to choose the side. At zero the original
        # endpoint carries the Leibniz boundary term, including its sign.
        positive = UTDKernels._primal_value(b) > 0
        low, high = positive ? (a, b) : (-b, -a)
        span_root = UTDKernels._scaled_sqrt_product(high-low, high, 1+low/high)
        panels = _panel_count(UTDKernels._primal_value(parameter),
                              UTDKernels._primal_value(span_root),
                              UTDKernels._primal_value(increment), max_panels)
        T = sample_type
        total = zero(T)
        for panel in 1:panels
            if positive
                left = panel == 1 ? low : hypot(low, span_root*sqrt((panel-1)/panels))
                right = panel == panels ? high : hypot(low, span_root*sqrt(panel/panels))
            else
                left = panel == 1 ? -high : -hypot(low, span_root*sqrt(1-(panel-1)/panels))
                right = panel == panels ? -low : -hypot(low, span_root*sqrt(1-panel/panels))
            end
            midpoint = (left + right) / 2
            halfwidth = (right - left) / 2
            subtotal = zero(T)
            for index in eachindex(nodes)
                y = midpoint + halfwidth * nodes[index]
                # Wide weights and phases must not change callback dispatch.
                value = amplitude(oftype(center, y))
                _validate_finite(value, "amplitude value")
                T = promote_type(T, typeof(value))
                subtotal += weights[index] *
                            scaled_kernel(y, parameter) * value
            end
            total += halfwidth * subtotal
        end
        return total, T
    end

    empty = (zero(sample_type), sample_type)
    neg, L = l < 0 ? side(float(lo), h <= 0 ? float(hi) : zero(center)) : empty
    pos, R = h > 0 ? side(l >= 0 ? float(lo) : zero(center), float(hi)) : empty
    result = convert(promote_type(L, R), neg + pos)
    return _finite_result(result, "composite phase integral")
end
