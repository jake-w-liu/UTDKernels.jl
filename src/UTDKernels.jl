module UTDKernels

using LinearAlgebra

# Common
include("common/Types.jl")
include("common/Numerics.jl")
include("common/AngleWrap.jl")
include("common/Branches.jl")
include("common/Quadrature.jl")

# Transition function
include("transition/FaddeevaCore.jl")
include("transition/TransitionF.jl")
include("transition/TransitionFPrime.jl")
include("transition/PassiveTransition.jl")
include("transition/BivariateTransition.jl")
include("transition/MultipoleTransition.jl")
include("transition/NullUniformMoments.jl")
include("transition/ContinuousOrderTransition.jl")

# Finite-edge endpoint-uniform integral
include("finite_edge/FiniteEdge.jl")

# Fresnel
include("fresnel/Fresnel.jl")

# Wedge
include("wedge/WedgeGeometry.jl")
include("wedge/WedgePEC.jl")
include("wedge/WedgeFaceEdge.jl")
include("wedge/WedgeDyadic.jl")
include("wedge/WedgeImpedance.jl")
include("wedge/WedgeGrazing.jl")
include("wedge/Regimes.jl")

# Curvature-measure seam limits
include("geometry/CurvatureMeasure.jl")
include("geometry/HessianMetric.jl")

# Distributional shadow-boundary sensitivity
include("sensitivity/ShadowBoundarySensitivity.jl")

# Maliuzhinets exact solution
include("maliuzhinets/MaliuzhinetsFunction.jl")
include("maliuzhinets/MaliuzhinetsExact.jl")

# Complete canonical study models and field assembly
include("geometry/StudyGeometry.jl")
include("studies/face_edge/FaceEdge.jl")
include("studies/curvature/CurvatureMeasure.jl")
include("studies/null_uniform/NullUniform.jl")
include("studies/shadow_sensitivity/ShadowSensitivity.jl")

# Utilities
include("utils/Diagnostics.jl")

# Public API
export FaceEdge, CurvatureMeasure, NullUniform, ShadowSensitivity
export PhasorConvention, EXP_IWT
export Wedge, wedge_n, wedge_nu
export RayAngles, Distances, effective_L
export wrap_angle
export F_utd, F_utd!, F_utd_prime, F_utd_minus_one
export F_utd_second, is_passive_transition_argument, passive_wavenumber
export PassiveSheetError
export bivariate_fresnel_transition, bivariate_mechanism_weights
export bivariate_transition_hessian
export MultipoleEvaluationInfo
export faddeeva_divided_difference, faddeeva_divided_difference_with_condition
export multipole_transition, multipole_transition_with_info
export faddeeva_moments, null_uniform_transition, shifted_null_transition
export continuous_order_transition, scaled_continuous_order_transition
export continuous_order_moment
export shadow_switch, shadow_sensitivity_kernel
export shadow_sensitivity_multiplier, shadow_sensitivity_pullback
export intrinsic_seam_coefficient
export curvature_measure_sum, debiased_curvature_measure_sum
export curvature_continuum_harmonic
export hessian_metric_q2, hessian_effective_L
export hessian_transition_coordinate, hessian_transition_argument
export directional_effective_L
export FiniteEdgeGeometry, FiniteEdgePhaseData
export FiniteEdgeAmplitude, FiniteEdgeTransformData
export finite_edge_distances, finite_edge_phase
export finite_edge_phase_derivative, finite_edge_phase_observer_derivative
export finite_edge_phase_data, finite_edge_transform_data
export finite_edge_phase_coordinate, finite_edge_coordinate_derivative
export finite_edge_fresnel_cs, finite_edge_fresnel_moments
export finite_edge_epm, finite_edge_endpoint_derivative
export finite_edge_parameter_derivative
export finite_edge_stationary_phase
export pec_wedge_DsDh, pec_wedge_apply_sh
export FaceEdgeDomainError, pec_wedge_face_edge, pec_wedge_intrinsic_score
export GrazingDomainError, GrazingIntervalReport, GrazingEvalInfo
export grazing_local_angles, grazing_interval_report
export two_term_kernel, two_term_kernel_derivative
export pec_wedge_DsDh_grazing, pec_wedge_DsDh_grazing_info, pec_wedge_Ds_linear
export wedge_DsDh
export WedgeFaceMaterial, ImpedanceWedge
export fresnel_te, fresnel_tm
export impedance_wedge_DsDh
export spreading_factor
export wedge_transition_args
export inspect_kp_terms
export psi_Phi, maliuzhinets_DsDh

end # module
