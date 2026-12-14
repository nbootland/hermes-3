#include <sstream>
#include <fstream>

#include "../include/precon_hooks.hxx"
#include <bout/boutcomm.hxx>
#include <mpi.h>
#include <bout/assert.hxx>
#include <bout/bout_types.hxx>
#include <bout/boutexception.hxx>
#include <bout/constants.hxx>
#include <bout/derivs.hxx>
#include <bout/difops.hxx>
#include <bout/field.hxx>
#include <bout/field3d.hxx>
#include <bout/fv_ops.hxx>
#include <bout/globals.hxx>
#include <bout/output.hxx>
#include <bout/output_bout_types.hxx>
#include <bout/solver.hxx>

#include "../include/component.hxx"
#include "../include/div_ops.hxx"
#include "../include/guarded_options.hxx"
#include "../include/hermes_build_config.hxx"
#include "../include/hermes_utils.hxx"
#include "../include/neutral_mixed.hxx"
#include "../include/permissions.hxx"

#include <algorithm>
#include <string>

using bout::globals::mesh;

using ParLimiter = hermes::Limiter;

namespace {
// Each flux can be limited by fraction of free-streaming, or by an explicit
// limit on the diffusion coefficient. This function blends the two.
void blend_explicit_limit_with_fraction_limit(Field3D& fraction_limited_coefficient,
                                              BoutReal flux_limit_explicit,
                                              BoutReal flux_limit_fraction) {
  if (flux_limit_explicit < 0.0) {
    return;
  }

  if (flux_limit_fraction >= 0.0) {
    fraction_limited_coefficient = fraction_limited_coefficient * flux_limit_explicit
                                   / (fraction_limited_coefficient + flux_limit_explicit);

  } else {
    fraction_limited_coefficient = flux_limit_explicit;
  }
}

// Take maximum flux and apply it with a smoothly varying limiter with a user-set sharpness
BoutReal apply_limiter(BoutReal unlimited, BoutReal max,
                       BoutReal flux_limiter_sharpness) {
  // If limiter is zero, return zero to avoid later division by zero
  if (max == 0.0) {
    return 0.0;
  }
  // If sharpness == 1, it reduces to cheaper form with no pow().
  if (flux_limiter_sharpness == 1.0) {
    return unlimited * max / (unlimited + max);
  } else {
    return unlimited
           * pow(1.0 + pow(unlimited / max, flux_limiter_sharpness),
                 -1.0 / flux_limiter_sharpness);
  }
}
} // namespace

NeutralMixed::NeutralMixed(const std::string& name, Options& alloptions, Solver* solver)
    : NamedComponent(name, {readWrite("species:{name}:{outputs}")}), name(name) {

  // Normalisations
  const Options& units = alloptions["units"];
  const BoutReal meters = units["meters"];
  const BoutReal seconds = units["seconds"];
  const BoutReal Nnorm = units["inv_meters_cubed"];
  const BoutReal Tnorm = units["eV"];
  const BoutReal Omega_ci = 1. / units["seconds"].as<BoutReal>();
  const BoutReal Cs0 = sqrt(SI::qe * Tnorm / SI::Mp);

  // Need to take derivatives in X for cross-field diffusion terms
  ASSERT0(mesh->xstart > 0);

  auto& options = alloptions[name];

  // Evolving variables e.g name is "h" or "h+"
  solver->add(Nn, std::string("N") + name);
  solver->add(Pn, std::string("P") + name);

  evolve_momentum = options["evolve_momentum"]
                        .doc("Evolve parallel neutral momentum?")
                        .withDefault<bool>(true);

  if (evolve_momentum) {
    solver->add(NVn, std::string("NV") + name);
  } else {
    output_warn.write(
        "WARNING: Not evolving neutral parallel momentum. NVn and Vn set to zero\n");
    NVn = 0.0;
    Vn = 0.0;
  }

  nonorthogonal_operators =
      options["nonorthogonal_operators"]
          .doc("Use nonorthogonal operators for radial transport? NOTE: may be broken")
          .withDefault<bool>(false);

  sheath_ydown = options["sheath_ydown"]
                     .doc("Enable wall boundary conditions at ydown")
                     .withDefault<bool>(true);

  sheath_yup = options["sheath_yup"]
                   .doc("Enable wall boundary conditions at yup")
                   .withDefault<bool>(true);

  zero_sheath_conductivity = options["zero_sheath_conductivity"]
                                 .doc("Prevents heat conduction through the sheath "
                                      "by zeroing the conductivity coefficient at "
                                      "the boundary. Applies only where sheath_ydown/ "
                                      "sheath_yup are enabled.")
                                 .withDefault<bool>(true);

  zero_sheath_viscosity = options["zero_sheath_viscosity"]
                              .doc("Prevents neutral viscosity through the sheath "
                                   "by zeroing the viscosity coefficient at "
                                   "the boundary. Applies only where sheath_ydown/ "
                                   "sheath_yup are enabled.")
                              .withDefault<bool>(true);

  density_floor = options["density_floor"]
                      .doc("A minimum density used when dividing NVn by Nn. "
                           "Normalised units.")
                      .withDefault(1e-8);

  freeze_low_density = options["freeze_low_density"]
                           .doc("Freeze evolution in low density regions?")
                           .withDefault<bool>(false);

  temperature_floor = options["temperature_floor"]
                          .doc("Low temperature scale for low_T_diffuse_perp")
                          .withDefault<BoutReal>(0.1)
                      / get<BoutReal>(alloptions["units"]["eV"]);

  pressure_floor = density_floor * temperature_floor;

  precondition = options["precondition"]
                     .doc("Enable preconditioning in neutral model?")
                     .withDefault<bool>(false);

  lax_flux =
      options["lax_flux"].doc("Enable stabilising lax flux?").withDefault<bool>(true);

  neutral_lmax = options["neutral_lmax"]
                     .doc("Maximum neutral mean free path in [m]. Used to calculate "
                          "collisionality floor.")
                     .withDefault(1.0)
                 / meters;

  limiter_gradient_floor_ratio =
      options["limiter_gradient_floor_ratio"]
          .doc("Ratio of the perpendicular gradient floor to the parallel one. "
               "The parallel floor is limiter_gradient_floor divided by this. "
               "Dimensionless. ")
          .withDefault(40.0);

  if (limiter_gradient_floor_ratio <= 0.0) {
    throw BoutException("limiter_gradient_floor_ratio must be positive, got {:g}",
                        limiter_gradient_floor_ratio);
  }

  limiter_gradient_floor =
      options["limiter_gradient_floor"]
          .doc("Floor for the perpendicular gradient in every limiter "
               "denominator in SI [1/m]. Higher values improve robustness "
               "in shallow gradients but may affect the answer. ")
          .withDefault(10.0)
      * meters;

  limiter_gradient_ceiling =
      options["limiter_gradient_ceiling"]
          .doc("Ceiling for the gradient in every limiter "
               "denominator in SI [1/m]. Lower values can improve robustness "
               "in steep gradients but may affect the answer. ")
          .withDefault(100.0)
      * meters;

  limiter_gradient_floor_par = limiter_gradient_floor / limiter_gradient_floor_ratio;

  flux_limit_adv = options["flux_limit"]
                       .doc("Limit diffusive fluxes to fraction of thermal speed. "
                            "Can be overridden for conduction and viscosity when "
                            "combined_limiters = false. "
                            "<0 means no limit applied.")
                       .withDefault(0.5);

  flux_limit_cond_perp =
      options["flux_limit_cond_perp"]
          .doc("Limit conductive perpendicular fluxes to fraction of free-streaming. "
               "Defaults to same as flux_limit. <0 means no limit applied.")
          .withDefault(flux_limit_adv);

  flux_limit_cond_par =
      options["flux_limit_cond_par"]
          .doc("Limit conductive parallel fluxes to fraction of free-streaming. Defaults "
               "to same as flux_limit_cond_perp. <0 means no limit "
               "applied.")
          .withDefault(flux_limit_cond_perp);

  flux_limit_visc_perp =
      options["flux_limit_visc_perp"]
          .doc("Limit viscous perpendicular fluxes to fraction of free-streaming. "
               "Defaults to same as flux_limit. <0 means no limit applied.")
          .withDefault(flux_limit_adv);

  flux_limit_visc_par =
      options["flux_limit_visc_par"]
          .doc("Limit viscous parallel fluxes to fraction of free-streaming. Defaults to "
               "same as flux_limit_visc_perp. <0 means no limit applied.")
          .withDefault(flux_limit_visc_perp);

  combined_limiters = options["combined_limiters"]
                          .doc("Derive kappa, eta limiters from Dnn? May be more "
                               "performant but less physically accurate.")
                          .withDefault<bool>(true);

  lag_limiter_gradient =
      options["lag_limiter_gradient"]
          .doc("Freeze the regularised gradients in the flux limiter denominators "
               "inside the solve, updating only at new timestep. "
               "Can improve performance by reducing nonlinearity. "
               "False by default. ")
          .withDefault<bool>(false);

  limiter_cache_time = 0.0;
  limiter_cache_valid = false;

  // Prevent viscosity and conduction specific options when limiters are combined
  if (combined_limiters) {
    for (const auto& key :
         {"flux_limit_cond_perp", "flux_limit_cond_par", "flux_limit_visc_perp",
          "flux_limit_visc_par", "conduction_limit", "viscosity_limit"}) {
      if (options.isSet(key)) {
        throw BoutException("{:s} has no effect when combined_limiters = true, because "
                            "conduction and viscosity inherit the Dnn limiter. Set "
                            "combined_limiters = false to control each channel.",
                            key);
      }
    }
  }

  flux_limiter_sharpness = options["flux_limiter_sharpness"]
                               .doc("Sharpness parameter for flux limiter. Higher values "
                                    "make the limiter more abrupt. Must be >0")
                               .withDefault(1.0);

  if (flux_limiter_sharpness <= 0.0) {
    throw BoutException("flux_limiter_sharpness must be > 0.0, got {:g}",
                        flux_limiter_sharpness);
  }

  diffusion_limit =
      options["diffusion_limit"]
          .doc("Upper limit on diffusion coefficient Dnn [m^2/s]. <0 means off")
          .withDefault(-1.0)
      / (meters * meters / seconds);

  conduction_limit = options["conduction_limit"]
                         .doc("Upper limit on conduction coefficient kappa_n "
                              "[W m^-1 eV^-1]. <0 means off")
                         .withDefault(-1.0)
                     / (SI::qe * Nnorm * meters * meters / seconds);

  viscosity_limit =
      options["viscosity_limit"]
          .doc("Upper limit on dynamic viscosity eta_n [Pa s] = [kg m^-1 s^-1]. "
               "<0 means off")
          .withDefault(-1.0)
      / (SI::Mp * Nnorm * meters * meters / seconds);

  neutral_viscosity = options["neutral_viscosity"]
                          .doc("Include neutral gas viscosity?")
                          .withDefault<bool>(true);

  neutral_conduction = options["neutral_conduction"]
                           .doc("Include neutral gas heat conduction?")
                           .withDefault<bool>(true);

  conduction_method = options["conduction_method"].withDefault(conduction_method);

  collisionality_override =
      options["collisionality_override"]
          .doc(
              "Paramter for overriding the neutral collision frequency in Dn for testing")
          .withDefault(-1.0);

  normalise_sources = options["normalise_sources"]
                          .doc("Normalise input sources?")
                          .withDefault<bool>(true);

  diffusion_collisions_mode = options["diffusion_collisions_mode"]
                                  .doc("Can be multispecies: all enabled collisions "
                                       "excl. IZ, or afn: CX, IZ and NN collisions")
                                  .withDefault<std::string>("afn");

  precon_level = options["precon_level"]
                     .doc("Neutral preconditioner: existing (upstream's, from "
                          "boutproject/hermes-3 PR 687; existing-pr687 is the same), "
                          "or a level of the neutral-phys-prec hierarchy: X1, "
                          "X2-D, X2-T, X2-Tc; X2-Tr = X2-T by radial line solves "
                          "(BOUT++ Laplacian, every z mode) instead of LaplaceXY; "
                          "likewise X1r, X2-Dr, X2-Tcr. X2-Dfr: X2-Dr with the "
                          "factor coefficients a, b per cell from the density "
                          "floor, a + b = 10/3, ab = (5/3) phi_n, phi_n = "
                          "1 - exp(-n / density_floor)")
                     .withDefault<std::string>("existing");
  precon_radial_solve = precon_level == "X1r" or precon_level == "X2-Dr" or precon_level == "X2-Dfr"
                        or precon_level == "X2-Tr" or precon_level == "X2-Tcr";
  precon_base = precon_radial_solve ? precon_level.substr(0, precon_level.size() - 1)
                                    : precon_level;
  precon_momentum = options["precon_momentum"]
                        .doc("Add the momentum solve (I - gamma X) to a level?")
                        .withDefault<bool>(false);
  const std::string precon_ac =
      options["precon_ac"]
          .doc("n != 0 part of the residual in a level's LaplaceXY solves: "
               "identity (passed through unchanged), drop (z-averaged "
               "solve only, as before), or perp (the pressure residual's "
               "n != 0 part solved per z mode with the existing (PR 687) "
               "perpendicular Schur inversion; momentum's passed through)")
          .withDefault<std::string>("identity");
  if (precon_ac != "identity" and precon_ac != "drop" and precon_ac != "perp") {
    throw BoutException("{}: unknown precon_ac '{}'", name, precon_ac);
  }
  const bool ac_identity = precon_ac == "identity";
  precon_ac_perp = precon_ac == "perp";
  precon_backsub =
      options["precon_backsub"]
          .doc("Back substitution of x_p into the n and NVn rows. default: "
               "picard for a level, pr687 for existing. picard: "
               "gamma Div(D n Grad(x_p/p)) (exact Picard block); pr687: "
               "gamma Div((D n/p) Grad x_p) (PR 687's, drops the Grad(1/p) "
               "part); pr687m: picard in n, pr687 in NVn; nom: picard in n, "
               "none in NVn")
          .withDefault<std::string>("default");
  if (precon_backsub != "default" and precon_backsub != "picard"
      and precon_backsub != "pr687" and precon_backsub != "pr687m"
      and precon_backsub != "nom") {
    throw BoutException("{}: unknown precon_backsub '{}'", name, precon_backsub);
  }
  precon_coefs =
      options["precon_coefs"]
          .doc("When the preconditioner's coefficients are taken from the state. "
               "default: frozen at the first call for each (t, gamma) in a level, "
               "the latest state at every call in existing. refresh: the latest "
               "state at every call. freeze: frozen per (t, gamma)")
          .withDefault<std::string>("default");
  if (precon_coefs != "default" and precon_coefs != "refresh" and precon_coefs != "freeze") {
    throw BoutException("{}: unknown precon_coefs '{}'", name, precon_coefs);
  }
  precon_lambda =
      options["precon_lambda"]
          .doc("Test only: existing's Schur operator, x - g k D Lap x - g (5/3) D "
               "Grad ln p . Grad x - g Div(D Grad ln p) x, k = 10/3 (5/3 without "
               "conduction). full: as PR 687. noadv: no Grad ln p . Grad x term. "
               "noreac: no Div(D Grad ln p) x term. diff: neither. cons: neither, "
               "and Div(k D Grad x) in place of k D Lap x. k53: k = 5/3")
          .withDefault<std::string>("full");
  if (precon_lambda != "full" and precon_lambda != "noadv" and precon_lambda != "noreac"
      and precon_lambda != "diff" and precon_lambda != "cons" and precon_lambda != "k53") {
    throw BoutException("{}: unknown precon_lambda '{}'", name, precon_lambda);
  }
  precon_x1_factor = options["precon_x1_factor"]
                         .doc("Test only: k in level X1's I - k gamma D(Dp) P^-1 (5/3 "
                              "as derived; 10/3 = PR 687's single-operator factor)")
                         .withDefault<BoutReal>(5. / 3);
  precon_exact =
      options["precon_exact"]
          .doc("Test only: solve the exact neutral Jacobian block (I - gamma J_dd) z = r "
               "by inner FGMRES, J_dd v by finite differences of the full RHS with "
               "the plasma frozen, preconditioned by precon_level. Use an outer "
               "flexible solver (solver:linear_solver = fgmres)")
          .withDefault<bool>(false);
  precon_exact_rtol = options["precon_exact_rtol"]
                          .doc("Inner FGMRES relative tolerance (CVODE-weighted norm)")
                          .withDefault<BoutReal>(1e-6);
  precon_exact_maxit = options["precon_exact_maxit"]
                           .doc("Inner FGMRES maximum iterations (no restart)")
                           .withDefault<int>(60);
  precon_exact_check = options["precon_exact_check"]
                           .doc("Number of preconditioner calls at which to print "
                                "linearity checks of the FD product")
                           .withDefault<int>(0);
  precon_exact_mode =
      options["precon_exact_mode"]
          .doc("Test only, with precon_exact. block: the whole neutral block "
               "(n, p, nv_par) exact. dd: upper block triangular with d = (n, nv_par): "
               "z_p by precon_level's pressure part, then z_d = A_dd^-1 (r_d + gamma "
               "J_dp z_p) exact, so only the pressure Schur approximation is inexact")
          .withDefault<std::string>("block");
  precon_diag_every = options["precon_diag_every"]
                          .doc("diag mode: diagnose every N-th preconditioner call")
                          .withDefault<int>(1);
  precon_diag_max = options["precon_diag_max"]
                        .doc("diag mode: number of calls to diagnose")
                        .withDefault<int>(4);
  precon_diag_k = options["precon_diag_k"]
                      .doc("diag mode: Arnoldi steps on (I - gamma J_dd) M^-1")
                      .withDefault<int>(20);
  precon_diag_probe = options["precon_diag_probe"]
                          .doc("diag mode, first diagnosed call: write gamma J v for v a "
                               "unit pressure perturbation (uniform in z) at each grid "
                               "cell 'x:y;x:y' (x with boundary cells, y without)")
                          .withDefault<std::string>("");
  if (precon_exact_mode != "block" and precon_exact_mode != "dd"
      and precon_exact_mode != "diag") {
    throw BoutException("{}: unknown precon_exact_mode '{}'", name, precon_exact_mode);
  }
  precon_forward = options["precon_forward"]
                       .doc("Add PR 687's forward step r_p -= (5/3) gamma "
                            "Div(D T r_n Grad ln p) to a level?")
                       .withDefault<bool>(false);
  precon_debug = options["precon_debug"]
                     .doc("Print LaplaceXY against radial solves of X2-T's first factor "
                          "(first calls only)")
                     .withDefault<int>(0);

  if (precondition
      and (precon_level == "existing" or precon_level == "existing-pr687"
           or precon_ac_perp or precon_radial_solve or precon_debug > 0)) {
    inv = Laplacian::create(&options["precon_laplace"]);

    inv->setInnerBoundaryFlags(INVERT_DC_GRAD | INVERT_AC_GRAD);
    inv->setOuterBoundaryFlags(INVERT_DC_GRAD | INVERT_AC_GRAD);
  }
  if (precondition and precon_level != "existing"
      and precon_level != "existing-pr687" and not precon_radial_solve) {
    int nfactors = 0;
    if (precon_level == "X1") {
      nfactors = 1;
    } else if (precon_level == "X2-D" or precon_level == "X2-Df" or precon_level == "X2-T"
               or precon_level == "X2-Tc") {
      nfactors = 2;
    } else {
      throw BoutException("{}: unknown precon_level '{}'", name, precon_level);
    }
    Options& lxy_options = options["precon_laplacexy"];
    if (!lxy_options["direct"].isSet()) {
      lxy_options["direct"] = true; // LU by MUMPS
    }
    for (int i = 0; i < nfactors; i++) {
      precon_factors.push_back(
          {LaplaceXY::create(mesh, &lxy_options), {}, {}, ac_identity});
    }
    if (precon_momentum) {
      precon_mom.solver = LaplaceXY::create(mesh, &lxy_options);
      precon_mom.ac_identity = ac_identity or precon_ac_perp;
    }
  }

  // Optionally output time derivatives
  output_ddt =
      options["output_ddt"].doc("Save derivatives to output?").withDefault<bool>(false);

  diagnose =
      options["diagnose"].doc("Save additional diagnostics?").withDefault<bool>(false);

  AA = options["AA"].doc("Particle atomic mass. Proton = 1").withDefault(1.0);

  if (normalise_sources) {
    density_norm = Nnorm * Omega_ci;
    pressure_norm = SI::qe * Nnorm * Tnorm * Omega_ci;
    momentum_norm = SI::Mp * Nnorm * Cs0 * Omega_ci;
  } else {
    density_norm = 1.0;
    pressure_norm = 1.0;
    momentum_norm = 1.0;
  }
  // Try to read the density source from the mesh
  // Units of particles per cubic meter per second
  density_source = 0.0;
  mesh->get(density_source, std::string("N") + name + "_src");
  // Allow the user to override the source
  density_source =
      alloptions[std::string("N") + name]["source"]
          .doc("Source term in ddt(N" + name + std::string("). Units [m^-3/s]"))
          .withDefault(density_source)
      / density_norm;

  // Try to read the pressure source from the mesh
  // Units of Pascals per second
  pressure_source = 0.0;
  mesh->get(pressure_source, std::string("P") + name + "_src");
  // Allow the user to override the source
  pressure_source = alloptions[std::string("P") + name]["source"]
                        .doc(std::string("Source term in ddt(P") + name
                             + std::string("). Units [N/m^2/s]"))
                        .withDefault(pressure_source)
                    / pressure_norm;
  // Try to read the momentum source from the mesh
  momentum_source = 0.0;
  mesh->get(momentum_source, fmt::format("NV{}_src", name));
  // Allow the user to override the source
  momentum_source =
      alloptions[fmt::format("NV{}", name)]["source"]
          .doc(fmt::format("Source term in ddt(NV{}). Units [kg m^-2 s^-2]", name))
          .withDefault(momentum_source)
      / momentum_norm;
  // need some normalisation convention here

  // Default base boundary condition definition
  ///////////////////////////////////////////////
  // Here we define boundary conditions for all relevant fields.
  // Note that here the BCs are only being *set*, not applied, which happens later
  // using field.applyBoundary().
  //
  // All diffusion coefficients are initially set to Neumann, allowing fluxes through boundaries
  // if the relevant variable has a gradient through the wall.
  //
  // All evolved variables are initially set to Neumann as well to prevent wall fluxes by default.
  //
  // If sheath_ydown or sheath_yup are true (default), parallel BCs are overridden.
  // Density is extrapolated, temperature and pressure are set to Neumann and velocity is set to zero.
  // The diffusion coefficients are then set to zero at the targets to prevent y boundary flux.
  //
  alloptions[std::string("Dnn") + name]["bndry_all"] =
      alloptions[std::string("Dnn") + name]["bndry_all"].withDefault("neumann");
  alloptions["kappa_" + name]["bndry_all"] =
      alloptions["kappa_" + name]["bndry_all"].withDefault(
          alloptions[std::string("Dnn") + name]["bndry_all"].as<std::string>());
  alloptions["eta_" + name]["bndry_all"] =
      alloptions["eta_" + name]["bndry_all"].withDefault(
          alloptions[std::string("Dnn") + name]["bndry_all"].as<std::string>());

  kappa_n_unlimited.setBoundary("kappa_" + name);
  kappa_n_perp.setBoundary("kappa_" + name);
  kappa_n_par.setBoundary("kappa_" + name);
  eta_n_unlimited.setBoundary("eta_" + name);
  eta_n_perp.setBoundary("eta_" + name);
  eta_n_par.setBoundary("eta_" + name);

  alloptions[std::string("T") + name]["bndry_all"] =
      alloptions[std::string("T") + name]["bndry_all"].withDefault("neumann");
  alloptions[std::string("P") + name]["bndry_all"] =
      alloptions[std::string("P") + name]["bndry_all"].withDefault("neumann");
  alloptions[std::string("N") + name]["bndry_all"] =
      alloptions[std::string("N") + name]["bndry_all"].withDefault("neumann");
  alloptions[std::string("V") + name]["bndry_all"] =
      alloptions[std::string("V") + name]["bndry_all"].withDefault("neumann");
  alloptions[std::string("NV") + name]["bndry_all"] =
      alloptions[std::string("NV") + name]["bndry_all"].withDefault("neumann");

  // Pick up BCs from input file
  Dnn.setBoundary(std::string("Dnn") + name);
  Tn.setBoundary(std::string("T") + name);
  Pn.setBoundary(std::string("P") + name);
  Nn.setBoundary(std::string("N") + name);
  Vn.setBoundary(std::string("V") + name);
  NVn.setBoundary(std::string("NV") + name);

  // All floored versions of variables get the same boundary as the original
  Pnlim.setBoundary(std::string("P") + name);
  logPnlim.setBoundary(std::string("P") + name);
  Nnlim.setBoundary(std::string("N") + name);

  // Product of Dnn and another parameter has same BC as Dnn - see eqns to see why this is
  // necessary
  DnnNn.setBoundary(std::string("Dnn") + name);
  DnnPn.setBoundary(std::string("Dnn") + name);
  DnnNVn.setBoundary(std::string("Dnn") + name);

  if (lag_limiter_gradient) {
    setPermissions(readOnly("time"));
  }

  substitutePermissions("name", {name});
  substitutePermissions(
      "outputs", {"AA", "density", "pressure", "temperature", "momentum", "velocity"});
}

void NeutralMixed::transform_impl(GuardedOptions& state) {

  mesh->communicate(Nn, Pn, NVn);

  Nn.clearParallelSlices();
  Pn.clearParallelSlices();
  NVn.clearParallelSlices();

  Nn = floor(Nn, 0.0);
  Pn = floor(Pn, 0.0);

  // Nnlim Used where division by neutral density is needed
  Nnlim = softFloor(Nn, density_floor);
  Tn = Pn / Nnlim;
  Tn.applyBoundary();

  Vn = NVn / (AA * Nnlim);
  Vn.applyBoundary();
  NVn.applyBoundary();

  /////////////////////////////////////////////////////
  // Parallel boundary conditions
  TRACE("Neutral boundary conditions");

  if (sheath_ydown) {
    for (RangeIterator r = mesh->iterateBndryLowerY(); !r.isDone(); r++) {
      for (int jz = 0; jz < mesh->LocalNz; jz++) {
        // Free boundary (constant gradient) density
        const BoutReal nnwall = std::max(
            0.5 * (3. * Nn(r.ind, mesh->ystart, jz) - Nn(r.ind, mesh->ystart + 1, jz)),
            0.0);

        const BoutReal tnwall = Tn(r.ind, mesh->ystart, jz);

        Nn(r.ind, mesh->ystart - 1, jz) = 2 * nnwall - Nn(r.ind, mesh->ystart, jz);

        // Zero gradient temperature, heat flux added later
        Tn(r.ind, mesh->ystart - 1, jz) = tnwall;

        // Set pressure consistent at the boundary
        // Pn(r.ind, mesh->ystart - 1, jz) =
        //     2. * nnwall * tnwall - Pn(r.ind, mesh->ystart, jz);

        // Zero-gradient pressure
        Pn(r.ind, mesh->ystart - 1, jz) = Pn(r.ind, mesh->ystart, jz);

        // No flow into wall
        Vn(r.ind, mesh->ystart - 1, jz) = -Vn(r.ind, mesh->ystart, jz);
        NVn(r.ind, mesh->ystart - 1, jz) = -NVn(r.ind, mesh->ystart, jz);
      }
    }
  }

  if (sheath_yup) {
    for (RangeIterator r = mesh->iterateBndryUpperY(); !r.isDone(); r++) {
      for (int jz = 0; jz < mesh->LocalNz; jz++) {
        // Free boundary (constant gradient) density
        const BoutReal nnwall = std::max(
            0.5 * (3. * Nn(r.ind, mesh->yend, jz) - Nn(r.ind, mesh->yend - 1, jz)), 0.0);

        const BoutReal tnwall = Tn(r.ind, mesh->yend, jz);

        Nn(r.ind, mesh->yend + 1, jz) = 2 * nnwall - Nn(r.ind, mesh->yend, jz);

        // Zero gradient temperature, heat flux added later
        Tn(r.ind, mesh->yend + 1, jz) = tnwall;

        // Zero-gradient pressure
        Pn(r.ind, mesh->yend + 1, jz) = Pn(r.ind, mesh->yend, jz);

        // No flow into wall
        Vn(r.ind, mesh->yend + 1, jz) = -Vn(r.ind, mesh->yend, jz);
        NVn(r.ind, mesh->yend + 1, jz) = -NVn(r.ind, mesh->yend, jz);
      }
    }
  }

  // Set values in the state
  auto localstate = state["species"][name];
  set(localstate["density"], Nn);
  set(localstate["AA"], AA); // Atomic mass
  set(localstate["pressure"], Pn);
  set(localstate["momentum"], NVn);
  set(localstate["velocity"], Vn);
  set(localstate["temperature"], Tn);
}

void NeutralMixed::finally(const Options& state) {
  const auto& localstate = state["species"][name];

  // extract auxiliary variables derived from
  // Nn, Pn, NVn, from the local state
  // and set boundary conditions on evolved quantities
  Tn = get<Field3D>(localstate["temperature"]);
  Vn = get<Field3D>(localstate["velocity"]);
  Pn = get<Field3D>(localstate["pressure"]);
  Nn = get<Field3D>(localstate["density"]);
  NVn = get<Field3D>(localstate["momentum"]);

  // Logarithms used to calculate perpendicular velocity
  // V_perp = -Dnn * ( Grad_perp(Nn)/Nn + Grad_perp(Tn)/Tn )
  //
  // Grad(Pn) / Pn = Grad(Tn)/Tn + Grad(Nn)/Nn
  //               = Grad(logTn + logNn)
  // Field3D logNn = log(Nn);
  // Field3D logTn = log(Tn);

  // Nnlim Used where division by neutral density is needed
  Nnlim = softFloor(Nn, density_floor);
  // Tnlim used where positivity of Tn is required
  const Field3D Tnlim = softFloor(Tn, temperature_floor);
  // Pnlim used where positivity of Pn is required
  Pnlim = softFloor(Pn, pressure_floor);
  logPnlim = log(Pnlim);
  logPnlim.applyBoundary();
  ///////////////////////////////////////////////////////
  // Calculate cross-field diffusion from collision frequency
  //
  //
  // Pseudo-collisionality. A collision frequency calculated from user-set
  // maximum neutral mean free path to use as a floor for neutral collisionality.
  const Field3D nu_pseudo_mfp = sqrt(Tnlim / AA) / neutral_lmax;

  if (collisionality_override > 0.0) {
    // user has set an override for collision frequency
    Dnn_unlimited = (Tn / AA) / collisionality_override;
  } else {
    if (localstate.isSet("collision_frequency")) {
      // Collisionality
      // Braginskii mode: plasma - self collisions and ei, neutrals - CX, IZ
      if (collision_names.empty()) { // Calculate only once - at the beginning

        if (diffusion_collisions_mode == "afn") {
          for (const auto& collision :
               localstate["collision_frequencies"].getChildren()) {

            const std::string collision_name = collision.second.name();

            if ( // Charge exchange
                (collisionSpeciesMatch(collision_name, name, "+", "cx", "partial")) or
                // Ionisation
                (collisionSpeciesMatch(collision_name, name, "+", "iz", "partial")) or
                // Neutral-neutral collisions
                (collisionSpeciesMatch(collision_name, name, name, "coll", "exact"))) {
              collision_names.push_back(collision_name);
            }
          }
          // Multispecies mode: all collisions and CX are included
        } else if (diffusion_collisions_mode == "multispecies") {
          for (const auto& collision :
               localstate["collision_frequencies"].getChildren()) {

            const std::string collision_name = collision.second.name();

            if ( // Charge exchange
                (collisionSpeciesMatch(collision_name, name, "", "cx", "partial")) or
                // Any collision (en, in, ee, ii, nn)
                (collisionSpeciesMatch(collision_name, name, "", "coll", "partial"))) {
              collision_names.push_back(collision_name);
            }
          }

        } else {
          throw BoutException("\ndiffusion_collisions_mode for {:s} must be either "
                              "multispecies or braginskii",
                              name);
        }

        if (collision_names.empty()) {
          throw BoutException("\tNo collisions found for {:s} in neutral_mixed for "
                              "selected collisions mode",
                              name);
        }

        // Write chosen collisions to log file
        output_info.write("\t{:s} neutral collisionality mode: '{:s}' using ", name,
                          diffusion_collisions_mode);
        for (const auto& collision : collision_names) {
          output_info.write("{:s} ", collision);
        }
        output_info.write("\n");
      }

      // Collect the collisionalities based on list of names
      nu = 0;
      for (const auto& collision_name : collision_names) {
        nu += GET_VALUE(Field3D, localstate["collision_frequencies"][collision_name]);
      }

      // Floor collisionality to avoid unphysically large Dnn at low plasma densities
      Field3D nu_floored = nu + nu_pseudo_mfp * exp(-nu / nu_pseudo_mfp);

      // Dnn = Vth^2 / sigma
      Dnn_unlimited = (Tnlim / AA) / nu_floored;
    } else {
      Dnn_unlimited = (Tnlim / AA) / nu_pseudo_mfp;
    }
  }

  // Heat conductivity
  // Note: This is kappa_n = (5/2) * Pn / (m * nu)
  //       where nu is the collision frequency used in Dnn
  kappa_n_unlimited = (5. / 2) * Dnn_unlimited * Nnlim;

  // Viscosity
  // Relationship between heat conduction and viscosity for neutral
  // gas Chapman, Cowling "The Mathematical Theory of Non-Uniform
  // Gases", CUP 1952 Ferziger, Kaper "Mathematical Theory of
  // Transport Processes in Gases", 1972
  // eta_n = (2. / 5) * m_n * kappa_n;
  eta_n_unlimited = AA * (2. / 5) * kappa_n_unlimited;

  // Assemble flux limits
  /////////////////////////////////////////////////
  // Limiter lagging: update the regularised gradients in the limiter
  // denominators only when the solver time advances.
  bool update_limiter_gradient = true;
  if (lag_limiter_gradient && state.isSet("time")) {
    const BoutReal solve_time = get<BoutReal>(state["time"]);
    const bool first_call = !limiter_cache_valid;
    const bool new_time = solve_time != limiter_cache_time;

    update_limiter_gradient = first_call || new_time;
    limiter_cache_time = solve_time;
    limiter_cache_valid = true;
  }

  Dnn = copy(Dnn_unlimited);
  kappa_n_perp = copy(kappa_n_unlimited);
  kappa_n_par = copy(kappa_n_unlimited);
  eta_n_perp = copy(eta_n_unlimited);
  eta_n_par = copy(eta_n_unlimited);

  // Take smooth absolute of a gradient and regularise with:
  // Smooth user-set ceiling, which aids robustness in transients.
  // Smooth floor to avoid division by zero.
  auto regularise_gradient = [&](const auto& g, BoutReal g_min,
                                 BoutReal g_max) -> Field3D {
    const Field3D g_sq = g * g;
    const BoutReal g_max_sq = SQ(g_max);
    const Field3D g_ceil = g_sq * g_max_sq / (g_sq + g_max_sq);
    const Field3D g_reg = sqrt(g_ceil + SQ(g_min));
    return g_reg;
  };

  // Mean speed in a non-drifting Maxwellian [Stangeby eq. 2.21, p.67]
  const Field3D vn_bar = sqrt(8.0 * Tnlim / (PI * AA));

  // Advection
  // Particle flux is (1/4)*vbar*Nn [Stangeby, under eq. 2.24, p.67];
  // the Nn factor enters at the operator through DnnNn.
  if (flux_limit_adv >= 0.0) {
    if (update_limiter_gradient) {
      grad_reg_adv = regularise_gradient(Grad_perp(logPnlim), limiter_gradient_floor,
                                         limiter_gradient_ceiling);
    }
    Dmax = flux_limit_adv * (1. / 4) * vn_bar / grad_reg_adv;
  }
  blend_explicit_limit_with_fraction_limit(Dmax, diffusion_limit, flux_limit_adv);

  if (!combined_limiters) {

    // Conduction
    // Heat flux is (1/2)*vbar*Pn. The Nn is here, and the Tn comes from the
    // denominator being grad(Tn)/Tn rather than grad(Tn).
    // perpendicular
    if (flux_limit_cond_perp >= 0.0) {
      if (update_limiter_gradient) {
        grad_reg_cond_perp = regularise_gradient(
            Grad_perp(Tn) / Tnlim, limiter_gradient_floor, limiter_gradient_ceiling);
      }
      kappa_n_max_perp =
          flux_limit_cond_perp * (1. / 2) * vn_bar * Nnlim / grad_reg_cond_perp;
    }
    blend_explicit_limit_with_fraction_limit(kappa_n_max_perp, conduction_limit,
                                             flux_limit_cond_perp);

    // parallel
    if (flux_limit_cond_par >= 0.0) {
      if (update_limiter_gradient) {
        grad_reg_cond_par = regularise_gradient(
            Grad_par(Tn) / Tnlim, limiter_gradient_floor_par, limiter_gradient_ceiling);
      }
      kappa_n_max_par =
          flux_limit_cond_par * (1. / 2) * vn_bar * Nnlim / grad_reg_cond_par;
    }
    blend_explicit_limit_with_fraction_limit(kappa_n_max_par, conduction_limit,
                                             flux_limit_cond_par);

    // Viscosity
    // Viscous momentum flux cannot exceed the pressure.
    // The regularisation is derived from the advection/conduction regularisation
    // using vn_bar, the mean thermal speed. This is necessary as viscosity uses
    // Grad_perp(Vn), which has units of [s^-1] as opposed to the conductivity
    // and advection which have [m^-1].

    // perpendicular
    if (flux_limit_visc_perp >= 0.0) {
      if (update_limiter_gradient) {
        grad_reg_visc_perp = regularise_gradient(
            Grad_perp(Vn) / vn_bar, limiter_gradient_floor, limiter_gradient_ceiling);
      }
      eta_n_max_perp = flux_limit_visc_perp * Pnlim / vn_bar / grad_reg_visc_perp;
    }
    blend_explicit_limit_with_fraction_limit(eta_n_max_perp, viscosity_limit,
                                             flux_limit_visc_perp);

    // parallel
    if (flux_limit_visc_par >= 0.0) {
      if (update_limiter_gradient) {
        grad_reg_visc_par = regularise_gradient(
            Grad_par(Vn) / vn_bar, limiter_gradient_floor_par, limiter_gradient_ceiling);
      }
      eta_n_max_par = flux_limit_visc_par * Pnlim / vn_bar / grad_reg_visc_par;
    }
    blend_explicit_limit_with_fraction_limit(eta_n_max_par, viscosity_limit,
                                             flux_limit_visc_par);
  }

  // Apply flux limits
  /////////////////////////////////////////////////
  // Apply the limiter to each diffusion coefficient
  BOUT_FOR(i, Dnn.getRegion("RGN_NOBNDRY")) {
    if (Dmax.isAllocated()) {
      Dnn[i] = apply_limiter(Dnn_unlimited[i], Dmax[i], flux_limiter_sharpness);
    }

    if (!combined_limiters) {

      if (kappa_n_max_perp.isAllocated()) {
        kappa_n_perp[i] = apply_limiter(kappa_n_unlimited[i], kappa_n_max_perp[i],
                                        flux_limiter_sharpness);
      }
      if (kappa_n_max_par.isAllocated()) {
        kappa_n_par[i] = apply_limiter(kappa_n_unlimited[i], kappa_n_max_par[i],
                                       flux_limiter_sharpness);
      }
      if (eta_n_max_perp.isAllocated()) {
        eta_n_perp[i] =
            apply_limiter(eta_n_unlimited[i], eta_n_max_perp[i], flux_limiter_sharpness);
      }
      if (eta_n_max_par.isAllocated()) {
        eta_n_par[i] =
            apply_limiter(eta_n_unlimited[i], eta_n_max_par[i], flux_limiter_sharpness);
      }
    }
  }

  // Communicate Dnn before potentially using it to derive kappa and eta
  mesh->communicate(Dnn);
  Dnn.clearParallelSlices();
  Dnn.applyBoundary();

  // If limiters are combined, derive conduction and viscosity from Dnn
  if (combined_limiters) {
    kappa_n_perp = (5. / 2) * (Nnlim * Dnn);
    eta_n_perp = (2. / 5) * AA * kappa_n_perp;
    kappa_n_par = copy(kappa_n_perp);
    eta_n_par = copy(eta_n_perp);

    // For diagnostics only:
    if (Dmax.isAllocated()) {
      kappa_n_max_perp = (5. / 2) * (Nnlim * Dmax);
      eta_n_max_perp = (2. / 5) * (AA * kappa_n_max_perp);
      kappa_n_max_par = copy(kappa_n_max_perp);
      eta_n_max_par = copy(eta_n_max_perp);
    }
  }

  // Apply boundary conditions
  // Note: these are defined using .setBoundary() in constructor
  mesh->communicate(kappa_n_unlimited);
  kappa_n_unlimited.clearParallelSlices();
  kappa_n_unlimited.applyBoundary();

  mesh->communicate(kappa_n_perp);
  kappa_n_perp.clearParallelSlices();
  kappa_n_perp.applyBoundary();

  mesh->communicate(kappa_n_par);
  kappa_n_par.clearParallelSlices();
  kappa_n_par.applyBoundary();

  mesh->communicate(eta_n_unlimited);
  eta_n_unlimited.clearParallelSlices();
  eta_n_unlimited.applyBoundary();

  mesh->communicate(eta_n_perp);
  eta_n_perp.clearParallelSlices();
  eta_n_perp.applyBoundary();

  mesh->communicate(eta_n_par);
  eta_n_par.clearParallelSlices();
  eta_n_par.applyBoundary();

  // Neutral diffusion parameters have the same boundary condition as Dnn
  DnnNn = Dnn * Nnlim;
  DnnPn = Dnn * Pnlim;
  DnnNVn = Dnn * NVn;

  DnnPn.applyBoundary();
  DnnNn.applyBoundary();
  DnnNVn.applyBoundary();

  // Hardcode sheath BCs
  // Override all diffusion coefficient BCs to be zero at targets if sheath is enabled.
  // Heat fluxes through the sheath are handled by the neutral_boundary component.
  auto zero_at_boundary = [&](Field3D& f) {
    // ydown boundary
    if (sheath_ydown) {
      for (RangeIterator r = mesh->iterateBndryLowerY(); !r.isDone(); r++) {
        for (int jz = 0; jz < mesh->LocalNz; jz++) {
          f(r.ind, mesh->ystart - 1, jz) = -f(r.ind, mesh->ystart, jz);
        }
      }
    }
    // yup boundary
    if (sheath_yup) {
      for (RangeIterator r = mesh->iterateBndryUpperY(); !r.isDone(); r++) {
        for (int jz = 0; jz < mesh->LocalNz; jz++) {
          f(r.ind, mesh->yend + 1, jz) = -f(r.ind, mesh->yend, jz);
        }
      }
    }
  };

  zero_at_boundary(Dnn);
  zero_at_boundary(DnnNn);
  zero_at_boundary(DnnPn);
  zero_at_boundary(DnnNVn);

  if (zero_sheath_conductivity) {
    zero_at_boundary(kappa_n_unlimited);
    zero_at_boundary(kappa_n_par);
    zero_at_boundary(kappa_n_perp);
  }

  if (zero_sheath_viscosity) {
    zero_at_boundary(eta_n_unlimited);
    zero_at_boundary(eta_n_perp);
    zero_at_boundary(eta_n_par);
  }

  // Sound speed appearing in Lax flux for advection terms
  sound_speed = 0;
  if (lax_flux) {
    if (state.isSet("fastest_wave")) {
      sound_speed = get<Field3D>(state["fastest_wave"]);
    } else {
      sound_speed = sqrt(Tn * (5. / 3) / AA);
    }
  }

  /////////////////////////////////////////////////////
  // Neutral density
  TRACE("Neutral density");
  ddt(Nn) = -FV::Div_par_mod<ParLimiter>(Nn, Vn, sound_speed,
                                         pf_adv_par_ylow); // Parallel advection

  // Perpendicular diffusion
  if (nonorthogonal_operators) {
    ddt(Nn) +=
        Div_a_Grad_perp_nonorthog(DnnNn, logPnlim, pf_adv_perp_xlow, pf_adv_perp_ylow);
  } else {
    ddt(Nn) += Div_a_Grad_perp_flows(DnnNn, logPnlim, pf_adv_perp_xlow, pf_adv_perp_ylow);
  }

  Sn = density_source; // Save for possible output
  if (localstate.isSet("density_source")) {
    Sn += get<Field3D>(localstate["density_source"]);
  }
  ddt(Nn) += Sn; // Always add density_source

  /////////////////////////////////////////////////////
  // Neutral pressure
  TRACE("Neutral pressure");

  ddt(Pn) = -(5. / 3)
                * FV::Div_par_mod<ParLimiter>( // Parallel advection
                    Pn, Vn, sound_speed, ef_adv_par_ylow)
            + (2. / 3) * Vn * Grad_par(Pn); // Work done

  // Perpendicular advection of pressure
  if (nonorthogonal_operators) {
    ddt(Pn) +=
        (5. / 3)
        * Div_a_Grad_perp_nonorthog(DnnPn, logPnlim, ef_adv_perp_xlow, ef_adv_perp_ylow);
  } else {
    ddt(Pn) +=
        (5. / 3)
        * Div_a_Grad_perp_flows(DnnPn, logPnlim, ef_adv_perp_xlow, ef_adv_perp_ylow);
  }

  // The factor here is 5/2 as we're advecting internal energy and pressure.
  ef_adv_par_ylow *= 5. / 2;
  ef_adv_perp_xlow *= 5. / 2;
  ef_adv_perp_ylow *= 5. / 2;

  if (neutral_conduction) {
    ddt(Pn) += (2. / 3)
               * Div_par_K_Grad_par_mod(kappa_n_par, Tn, // Parallel conduction
                                        ef_cond_par_ylow,
                                        false, // No conduction through target boundary
                                        conduction_method);

    // Perpendicular conduction
    if (nonorthogonal_operators) {
      ddt(Pn) += (2. / 3)
                 * Div_a_Grad_perp_nonorthog(kappa_n_perp, Tn, ef_cond_perp_xlow,
                                             ef_cond_perp_ylow);
    } else {
      ddt(Pn) +=
          (2. / 3)
          * Div_a_Grad_perp_flows(kappa_n_perp, Tn, ef_cond_perp_xlow, ef_cond_perp_ylow);
    }

    // The factor here is likely 3/2 as this is pure energy flow, but needs checking.
    ef_cond_perp_xlow *= 3. / 2;
    ef_cond_perp_ylow *= 3. / 2;
    ef_cond_par_ylow *= 3. / 2;
  }

  Sp = pressure_source;
  if (localstate.isSet("energy_source")) {
    Sp += (2. / 3) * get<Field3D>(localstate["energy_source"]);
  }
  ddt(Pn) += Sp;

  if (evolve_momentum) {

    /////////////////////////////////////////////////////
    // Neutral momentum
    TRACE("Neutral momentum");

    ddt(NVn) = -AA
                   * FV::Div_par_fvv<ParLimiter>( // Momentum flow
                       Nnlim, Vn, sound_speed)

               - Grad_par(Pn); // Pressure gradient

    // Perpendicular advection of momentum
    if (nonorthogonal_operators) {
      ddt(NVn) +=
          Div_a_Grad_perp_nonorthog(DnnNVn, logPnlim, mf_adv_perp_xlow, mf_adv_perp_ylow);
    } else {
      ddt(NVn) +=
          Div_a_Grad_perp_flows(DnnNVn, logPnlim, mf_adv_perp_xlow, mf_adv_perp_ylow);
    }

    if (neutral_viscosity) {
      // NOTE: The following viscosity terms are not (yet) balanced
      //       by a viscous heating term
      // Relationship between heat conduction and viscosity for neutral
      // gas Chapman, Cowling "The Mathematical Theory of Non-Uniform
      // Gases", CUP 1952 Ferziger, Kaper "Mathematical Theory of
      // Transport Processes in Gases", 1972
      // eta_n = (2. / 5) * kappa_n;

      Field3D viscosity_source = Div_par_K_Grad_par_mod( // Parallel viscosity
          eta_n_par, Vn, mf_visc_par_ylow,
          false, // No viscosity through target boundary
          conduction_method);

      // Perpendicular viscosity
      if (nonorthogonal_operators) {
        viscosity_source += Div_a_Grad_perp_nonorthog(eta_n_perp, Vn, mf_visc_perp_xlow,
                                                      mf_visc_perp_ylow);
      } else {
        viscosity_source +=
            Div_a_Grad_perp_flows(eta_n_perp, Vn, mf_visc_perp_xlow, mf_visc_perp_ylow);
      }

      ddt(NVn) += viscosity_source;
      ddt(Pn) += -(2. / 3) * Vn * viscosity_source;
    }
    Snv = momentum_source;
    if (localstate.isSet("momentum_source")) {
      Snv += get<Field3D>(localstate["momentum_source"]);
    }
    ddt(NVn) += Snv;

  } else {
    ddt(NVn) = 0;
    Snv = 0;
  }

  // Scale time derivatives
  if (state.isSet("scale_timederivs")) {
    Field3D scale_timederivs = get<Field3D>(state["scale_timederivs"]);
    ddt(Nn) *= scale_timederivs;
    ddt(Pn) *= scale_timederivs;
    ddt(NVn) *= scale_timederivs;
  }

  if (freeze_low_density) {
    // Apply a factor to time derivatives in low density regions.
    // Keep the sources and sinks, so that temperature and flow
    // equilibriates with the plasma through collisions.

    Field3D Nn_s, Pn_s, NVn_s;
    if (localstate.isSet("density_source")) {
      Nn_s = get<Field3D>(localstate["density_source"]);
    } else {
      Nn_s = 0.0;
    }
    if (localstate.isSet("energy_source")) {
      Pn_s = (2. / 3) * get<Field3D>(localstate["energy_source"]);
    } else {
      Pn_s = 0.0;
    }
    if (localstate.isSet("momentum_source")) {
      NVn_s = get<Field3D>(localstate["momentum_source"]);
    } else {
      NVn_s = 0.0;
    }

    for (auto& i : Nn.getRegion("RGN_NOBNDRY")) {
      // Local average density.
      // The purpose is to turn on evolution when nearby cells contain significant
      // density.
      const BoutReal meanNn =
          (1. / 6) * (2 * Nn[i] + Nn[i.xp()] + Nn[i.xm()] + Nn[i.yp()] + Nn[i.ym()]);
      const BoutReal factor = exp(-density_floor / meanNn);
      ddt(Nn)[i] = factor * ddt(Nn)[i] + (1. - factor) * Nn_s[i];
      ddt(Pn)[i] = factor * ddt(Pn)[i] + (1. - factor) * Pn_s[i];
      ddt(NVn)[i] = factor * ddt(NVn)[i] + (1. - factor) * NVn_s[i];
    }
  }

#if CHECKLEVEL >= 1
  for (auto& i : Nn.getRegion("RGN_NOBNDRY")) {
    if (!std::isfinite(ddt(Nn)[i])) {
      throw BoutException("ddt(N{}) non-finite at {}\n", name, i);
    }
    if (!std::isfinite(ddt(Pn)[i])) {
      throw BoutException("ddt(P{}) non-finite at {}\n", name, i);
    }
    if (!std::isfinite(ddt(NVn)[i])) {
      throw BoutException("ddt(NV{}) non-finite at {}\n", name, i);
    }
  }
#endif
}

void NeutralMixed::outputVars(Options& state) {
  // Normalisations
  auto Nnorm = get<BoutReal>(state["Nnorm"]);
  auto Tnorm = get<BoutReal>(state["Tnorm"]);
  auto Omega_ci = get<BoutReal>(state["Omega_ci"]);
  auto Cs0 = get<BoutReal>(state["Cs0"]);
  auto rho_s0 = get<BoutReal>(state["rho_s0"]);
  const BoutReal Pnorm = SI::qe * Tnorm * Nnorm;

  state[std::string("N") + name].setAttributes({{"time_dimension", "t"},
                                                {"units", "m^-3"},
                                                {"conversion", Nnorm},
                                                {"standard_name", "density"},
                                                {"long_name", name + " number density"},
                                                {"species", name},
                                                {"source", "neutral_mixed"}});

  state[std::string("P") + name].setAttributes({{"time_dimension", "t"},
                                                {"units", "Pa"},
                                                {"conversion", Pnorm},
                                                {"standard_name", "pressure"},
                                                {"long_name", name + " pressure"},
                                                {"species", name},
                                                {"source", "neutral_mixed"}});

  state[std::string("NV") + name].setAttributes(
      {{"time_dimension", "t"},
       {"units", "kg / m^2 / s"},
       {"conversion", SI::Mp * Nnorm * Cs0},
       {"standard_name", "momentum"},
       {"long_name", name + " parallel momentum"},
       {"species", name},
       {"source", "neutral_mixed"}});

  set_with_attrs(state[std::string("V") + name], Vn,
                 {{"time_dimension", "t"},
                  {"units", "m / s"},
                  {"conversion", Cs0},
                  {"standard_name", "velocity"},
                  {"long_name", name + " parallel velocity"},
                  {"source", "neutral_mixed"}});

  if (output_ddt) {
    set_with_attrs(
        state[std::string("ddt(N") + name + std::string(")")], ddt(Nn),
        {{"time_dimension", "t"},
         {"units", "m^-3 s^-1"},
         {"conversion", Nnorm * Omega_ci},
         {"long_name", std::string("Rate of change of ") + name + " number density"},
         {"source", "neutral_mixed"}});
    set_with_attrs(state[std::string("ddt(P") + name + std::string(")")], ddt(Pn),
                   {{"time_dimension", "t"},
                    {"units", "Pa s^-1"},
                    {"conversion", Pnorm * Omega_ci},
                    {"source", "neutral_mixed"}});
    set_with_attrs(state[std::string("ddt(NV") + name + std::string(")")], ddt(NVn),
                   {{"time_dimension", "t"},
                    {"units", "kg m^-2 s^-2"},
                    {"conversion", SI::Mp * Nnorm * Cs0 * Omega_ci},
                    {"source", "neutral_mixed"}});
  }
  if (diagnose) {
    set_with_attrs(state[std::string("T") + name], Tn,
                   {{"time_dimension", "t"},
                    {"units", "eV"},
                    {"conversion", Tnorm},
                    {"standard_name", "temperature"},
                    {"long_name", name + " temperature"},
                    {"source", "neutral_mixed"}});
    set_with_attrs(state[std::string("Dnn") + name], Dnn,
                   {{"time_dimension", "t"},
                    {"units", "m^2/s"},
                    {"conversion", Cs0 * Cs0 / Omega_ci},
                    {"standard_name", "diffusion coefficient"},
                    {"long_name", name + " diffusion coefficient"},
                    {"source", "neutral_mixed"}});
    set_with_attrs(state[fmt::format("Dnn{}_unlimited", name)], Dnn_unlimited,
                   {{"time_dimension", "t"},
                    {"units", "m^2/s"},
                    {"conversion", Cs0 * Cs0 / Omega_ci},
                    {"standard_name", "diffusion coefficient"},
                    {"long_name", name + " unlimited diffusion coefficient"},
                    {"source", "neutral_mixed"}});
    if (Dmax.isAllocated()) {
      set_with_attrs(state[fmt::format("Dnn{}_max", name)], Dmax,
                     {{"time_dimension", "t"},
                      {"units", "m^2/s"},
                      {"conversion", Cs0 * Cs0 / Omega_ci},
                      {"standard_name", "diffusion coefficient"},
                      {"long_name", name + " maximum diffusion coefficient"},
                      {"source", "neutral_mixed"}});
    }
    set_with_attrs(state[fmt::format("kappa_{}_unlimited", name)], kappa_n_unlimited,
                   {{"time_dimension", "t"},
                    {"units", "W / m / eV"},
                    {"conversion", (Pnorm * Omega_ci * SQ(rho_s0)) / Tnorm},
                    {"standard_name", "conductivity"},
                    {"long_name", name + " unlimited conductivity"},
                    {"source", "neutral_mixed"}});
    if (kappa_n_max_perp.isAllocated()) {
      set_with_attrs(state[fmt::format("kappa_{}_max_perp", name)], kappa_n_max_perp,
                     {{"time_dimension", "t"},
                      {"units", "W / m / eV"},
                      {"conversion", (Pnorm * Omega_ci * SQ(rho_s0)) / Tnorm},
                      {"standard_name", "conductivity"},
                      {"long_name", name + " maximum perpendicular conductivity"},
                      {"source", "neutral_mixed"}});
    }
    if (kappa_n_max_par.isAllocated()) {
      set_with_attrs(state[fmt::format("kappa_{}_max_par", name)], kappa_n_max_par,
                     {{"time_dimension", "t"},
                      {"units", "W / m / eV"},
                      {"conversion", (Pnorm * Omega_ci * SQ(rho_s0)) / Tnorm},
                      {"standard_name", "conductivity"},
                      {"long_name", name + " maximum parallel conductivity"},
                      {"source", "neutral_mixed"}});
    }
    set_with_attrs(state[fmt::format("kappa_{}_perp", name)], kappa_n_perp,
                   {{"time_dimension", "t"},
                    {"units", "W / m / eV"},
                    {"conversion", (Pnorm * Omega_ci * SQ(rho_s0)) / Tnorm},
                    {"standard_name", "conductivity"},
                    {"long_name", name + " perpendicular conductivity"},
                    {"source", "neutral_mixed"}});
    set_with_attrs(state[fmt::format("kappa_{}_par", name)], kappa_n_par,
                   {{"time_dimension", "t"},
                    {"units", "W / m / eV"},
                    {"conversion", (Pnorm * Omega_ci * SQ(rho_s0)) / Tnorm},
                    {"standard_name", "conductivity"},
                    {"long_name", name + " parallel conductivity"},
                    {"source", "neutral_mixed"}});
    set_with_attrs(state[fmt::format("eta_{}_unlimited", name)], eta_n_unlimited,
                   {{"time_dimension", "t"},
                    {"units", "Pa s"},
                    {"conversion", Pnorm / Omega_ci},
                    {"standard_name", "viscosity"},
                    {"long_name", name + " unlimited viscosity"},
                    {"source", "neutral_mixed"}});
    set_with_attrs(state[fmt::format("eta_{}_perp", name)], eta_n_perp,
                   {{"time_dimension", "t"},
                    {"units", "Pa s"},
                    {"conversion", Pnorm / Omega_ci},
                    {"standard_name", "viscosity"},
                    {"long_name", name + " perpendicular viscosity"},
                    {"source", "neutral_mixed"}});
    set_with_attrs(state[fmt::format("eta_{}_par", name)], eta_n_par,
                   {{"time_dimension", "t"},
                    {"units", "Pa s"},
                    {"conversion", Pnorm / Omega_ci},
                    {"standard_name", "viscosity"},
                    {"long_name", name + " parallel viscosity"},
                    {"source", "neutral_mixed"}});
    if (eta_n_max_perp.isAllocated()) {
      set_with_attrs(state[fmt::format("eta_{}_max_perp", name)], eta_n_max_perp,
                     {{"time_dimension", "t"},
                      {"units", "Pa s"},
                      {"conversion", Pnorm / Omega_ci},
                      {"standard_name", "viscosity"},
                      {"long_name", name + " maximum perpendicular viscosity"},
                      {"source", "neutral_mixed"}});
    }
    if (eta_n_max_par.isAllocated()) {
      set_with_attrs(state[fmt::format("eta_{}_max_par", name)], eta_n_max_par,
                     {{"time_dimension", "t"},
                      {"units", "Pa s"},
                      {"conversion", Pnorm / Omega_ci},
                      {"standard_name", "viscosity"},
                      {"long_name", name + " maximum parallel viscosity"},
                      {"source", "neutral_mixed"}});
    }
    set_with_attrs(state[std::string("SN") + name], Sn,
                   {{"time_dimension", "t"},
                    {"units", "m^-3 s^-1"},
                    {"conversion", Nnorm * Omega_ci},
                    {"standard_name", "density source"},
                    {"long_name", name + " number density source"},
                    {"source", "neutral_mixed"}});
    set_with_attrs(state[std::string("SP") + name], Sp,
                   {{"time_dimension", "t"},
                    {"units", "Pa s^-1"},
                    {"conversion", SI::qe * Tnorm * Nnorm * Omega_ci},
                    {"standard_name", "pressure source"},
                    {"long_name", name + " pressure source"},
                    {"source", "neutral_mixed"}});
    set_with_attrs(state[std::string("SNV") + name], Snv,
                   {{"time_dimension", "t"},
                    {"units", "kg m^-2 s^-2"},
                    {"conversion", SI::Mp * Nnorm * Cs0 * Omega_ci},
                    {"standard_name", "momentum source"},
                    {"long_name", name + " momentum source"},
                    {"source", "neutral_mixed"}});
    set_with_attrs(state[std::string("S") + name + std::string("_src")], density_source,
                   {{"time_dimension", "t"},
                    {"units", "m^-3 s^-1"},
                    {"conversion", Nnorm * Omega_ci},
                    {"standard_name", "density source"},
                    {"long_name", name + " number density source"},
                    {"species", name},
                    {"source", "neutral_mixed"}});
    set_with_attrs(state[std::string("P") + name + std::string("_src")], pressure_source,
                   {{"time_dimension", "t"},
                    {"units", "Pa s^-1"},
                    {"conversion", Pnorm * Omega_ci},
                    {"standard_name", "pressure source"},
                    {"long_name", name + " pressure source"},
                    {"species", name},
                    {"source", "neutral_mixed"}});

    ///////////////////////////////////////////////////
    // Parallel flow diagnostics

    // Particle flows due to advection
    if (pf_adv_perp_xlow.isAllocated()) {
      set_with_attrs(
          state[fmt::format("pf{}_adv_perp_xlow", name)], pf_adv_perp_xlow,
          {{"time_dimension", "t"},
           {"units", "s^-1"},
           {"conversion", rho_s0 * SQ(rho_s0) * Nnorm * Omega_ci},
           {"standard_name", "particle flow"},
           {"long_name", name + " radial component of perpendicular advection flow."},
           {"species", name},
           {"source", "neutral_mixed"}});
    }
    if (pf_adv_perp_ylow.isAllocated()) {
      set_with_attrs(
          state[fmt::format("pf{}_adv_perp_ylow", name)], pf_adv_perp_ylow,
          {{"time_dimension", "t"},
           {"units", "s^-1"},
           {"conversion", rho_s0 * SQ(rho_s0) * Nnorm * Omega_ci},
           {"standard_name", "particle flow"},
           {"long_name", name + " poloidal component of perpendicular advection flow."},
           {"species", name},
           {"source", "evolve_density"}});
    }
    if (pf_adv_par_ylow.isAllocated()) {
      set_with_attrs(state[fmt::format("pf{}_adv_par_ylow", name)], pf_adv_par_ylow,
                     {{"time_dimension", "t"},
                      {"units", "s^-1"},
                      {"conversion", rho_s0 * SQ(rho_s0) * Nnorm * Omega_ci},
                      {"standard_name", "particle flow"},
                      {"long_name", name + " parallel advection flow."},
                      {"species", name},
                      {"source", "evolve_density"}});
    }

    // Momentum flows due to advection
    if (mf_adv_perp_xlow.isAllocated()) {
      set_with_attrs(
          state[fmt::format("mf{}_adv_perp_xlow", name)], mf_adv_perp_xlow,
          {{"time_dimension", "t"},
           {"units", "N"},
           {"conversion", rho_s0 * SQ(rho_s0) * SI::Mp * Nnorm * Cs0 * Omega_ci},
           {"standard_name", "momentum flow"},
           {"long_name",
            name + " radial component of perpendicular momentum advection flow."},
           {"species", name},
           {"source", "evolve_momentum"}});
    }
    if (mf_adv_perp_ylow.isAllocated()) {
      set_with_attrs(
          state[fmt::format("mf{}_adv_perp_ylow", name)], mf_adv_perp_ylow,
          {{"time_dimension", "t"},
           {"units", "N"},
           {"conversion", rho_s0 * SQ(rho_s0) * SI::Mp * Nnorm * Cs0 * Omega_ci},
           {"standard_name", "momentum flow"},
           {"long_name",
            name + " poloidal component of perpendicular momentum advection flow."},
           {"species", name},
           {"source", "evolve_momentum"}});
    }
    // This one is awaiting flow implementation into Div_par_fvv

    // if (mf_adv_par_ylow.isAllocated()) {
    //   set_with_attrs(state[fmt::format("mf{}_adv_par_ylow", name)], mf_adv_par_ylow,
    //                {{"time_dimension", "t"},
    //                 {"units", "N"},
    //                 {"conversion", rho_s0 * SQ(rho_s0) * SI::Mp * Nnorm * Cs0 *
    //                 Omega_ci},
    //                 {"standard_name", "momentum flow"},
    //                 {"long_name", name + " parallel momentum advection flow. Note: May
    //                 be incomplete."},
    //                 {"species", name},
    //                 {"source", "evolve_momentum"}});
    // }

    // Momentum flows due to viscosity
    if (mf_visc_perp_ylow.isAllocated()) {
      set_with_attrs(
          state[fmt::format("mf{}_visc_perp_ylow", name)], mf_visc_perp_ylow,
          {{"time_dimension", "t"},
           {"units", "N"},
           {"conversion", rho_s0 * SQ(rho_s0) * SI::Mp * Nnorm * Cs0 * Omega_ci},
           {"standard_name", "momentum flow"},
           {"long_name", name + " poloidal component of perpendicular viscosity."},
           {"species", name},
           {"source", "evolve_momentum"}});
    }
    if (mf_visc_perp_xlow.isAllocated()) {
      set_with_attrs(
          state[fmt::format("mf{}_visc_perp_xlow", name)], mf_visc_perp_xlow,
          {{"time_dimension", "t"},
           {"units", "N"},
           {"conversion", rho_s0 * SQ(rho_s0) * SI::Mp * Nnorm * Cs0 * Omega_ci},
           {"standard_name", "momentum flow"},
           {"long_name", name + " radial component of perpendicular viscosity."},
           {"species", name},
           {"source", "evolve_momentum"}});
    }
    if (mf_visc_par_ylow.isAllocated()) {
      set_with_attrs(
          state[fmt::format("mf{}_visc_par_ylow", name)], mf_visc_par_ylow,
          {{"time_dimension", "t"},
           {"units", "N"},
           {"conversion", rho_s0 * SQ(rho_s0) * SI::Mp * Nnorm * Cs0 * Omega_ci},
           {"standard_name", "momentum flow"},
           {"long_name", name + " parallel viscosity."},
           {"species", name},
           {"source", "evolve_momentum"}});
    }

    // Energy flows due to advection
    if (ef_adv_perp_xlow.isAllocated()) {
      set_with_attrs(
          state[fmt::format("ef{}_adv_perp_xlow", name)], ef_adv_perp_xlow,
          {{"time_dimension", "t"},
           {"units", "W"},
           {"conversion", rho_s0 * SQ(rho_s0) * Pnorm * Omega_ci},
           {"standard_name", "power"},
           {"long_name", name + " radial component of perpendicular energy advection."},
           {"species", name},
           {"source", "evolve_pressure"}});
    }
    if (ef_adv_perp_ylow.isAllocated()) {
      set_with_attrs(
          state[fmt::format("ef{}_adv_perp_ylow", name)], ef_adv_perp_ylow,
          {{"time_dimension", "t"},
           {"units", "W"},
           {"conversion", rho_s0 * SQ(rho_s0) * Pnorm * Omega_ci},
           {"standard_name", "power"},
           {"long_name", name + " poloidal component of perpendicular energy advection."},
           {"species", name},
           {"source", "evolve_pressure"}});
    }
    if (ef_adv_par_ylow.isAllocated()) {
      set_with_attrs(state[fmt::format("ef{}_adv_par_ylow", name)], ef_adv_par_ylow,
                     {{"time_dimension", "t"},
                      {"units", "W"},
                      {"conversion", rho_s0 * SQ(rho_s0) * Pnorm * Omega_ci},
                      {"standard_name", "power"},
                      {"long_name", name + " parallel energy advection."},
                      {"species", name},
                      {"source", "evolve_pressure"}});
    }

    // Energy flows due to conduction
    if (ef_cond_perp_xlow.isAllocated()) {
      set_with_attrs(
          state[fmt::format("ef{}_cond_perp_xlow", name)], ef_cond_perp_xlow,
          {{"time_dimension", "t"},
           {"units", "W"},
           {"conversion", rho_s0 * SQ(rho_s0) * Pnorm * Omega_ci},
           {"standard_name", "power"},
           {"long_name", name + " radial component of perpendicular conduction."},
           {"species", name},
           {"source", "evolve_pressure"}});
    }
    if (ef_cond_perp_ylow.isAllocated()) {
      set_with_attrs(
          state[fmt::format("ef{}_cond_perp_ylow", name)], ef_cond_perp_ylow,
          {{"time_dimension", "t"},
           {"units", "W"},
           {"conversion", rho_s0 * SQ(rho_s0) * Pnorm * Omega_ci},
           {"standard_name", "power"},
           {"long_name", name + " poloidal component of perpendicular conduction."},
           {"species", name},
           {"source", "evolve_pressure"}});
    }
    if (ef_cond_par_ylow.isAllocated()) {
      set_with_attrs(state[fmt::format("ef{}_cond_par_ylow", name)], ef_cond_par_ylow,
                     {{"time_dimension", "t"},
                      {"units", "W"},
                      {"conversion", rho_s0 * SQ(rho_s0) * Pnorm * Omega_ci},
                      {"standard_name", "power"},
                      {"long_name", name + " parallel conduction."},
                      {"species", name},
                      {"source", "evolve_pressure"}});
    }
  }
}

namespace {
/// Copy of `a` whose guard cells at every x and y boundary are minus the
/// interior value, so the face value (a_i + a_g)/2, and so every flux
/// through the boundary, is zero
Field3D zeroFluxCoef(Field3D a) {
  mesh->communicate(a);
  for (int j = 0; j < mesh->LocalNy; j++) {
    for (int k = 0; k < mesh->LocalNz; k++) {
      if (mesh->firstX()) {
        a(mesh->xstart - 1, j, k) = -a(mesh->xstart, j, k);
      }
      if (mesh->lastX()) {
        a(mesh->xend + 1, j, k) = -a(mesh->xend, j, k);
      }
    }
  }
  for (RangeIterator r = mesh->iterateBndryLowerY(); !r.isDone(); r++) {
    for (int k = 0; k < mesh->LocalNz; k++) {
      a(r.ind, mesh->ystart - 1, k) = -a(r.ind, mesh->ystart, k);
    }
  }
  for (RangeIterator r = mesh->iterateBndryUpperY(); !r.isDone(); r++) {
    for (int k = 0; k < mesh->LocalNz; k++) {
      a(r.ind, mesh->yend + 1, k) = -a(r.ind, mesh->yend, k);
    }
  }
  return a;
}
} // namespace

Field3D NeutralMixed::PreconFactor::solve(const Field3D& r) const {
  const Field2D rhs = DC(r * in);
  Field3D z = Field3D{solver->solve(rhs, zeroFrom(rhs))} * out;
  if (ac_identity) {
    z += r - DC(r); // n != 0 part unchanged; zero when MZ = 1
  }
  return z;
}

void NeutralMixed::preconSetCoefs(BoutReal gamma) {
  const BoutReal a = (5 + std::sqrt(10.)) / 3;
  const BoutReal b = (5 - std::sqrt(10.)) / 3;
  const Field3D one{1.0};
  const Field3D T = Pnlim / Nnlim;

  // A, B, in and out of each factor (PreconFactor), in the order solved.
  // From derivation/discrete.md in the neutral-phys-prec project, with
  // D(a) f = Div_a_Grad_perp_flows(a, f) and a, b = (5 +- sqrt(10))/3:
  //   X1:    I - (5/3) gamma D(Dp) P^-1
  //   X2-D:  (I - a gamma D(D)) (I - b gamma D(D))
  //   X2-T:  (I - a gamma D(Dn) N^-1) (I - b gamma T D(Dn) P^-1)
  //   X2-Tc: (I - a gamma D(DT) T^-1) (I - b gamma T D(D/T))
  struct Coefs {
    Field3D A, B, in, out;
  };
  std::vector<Coefs> coefs;
  if (precon_base == "X1") {
    coefs = {{(-precon_x1_factor * gamma) * DnnPn, Pnlim, one, Pnlim}};
  } else if (precon_base == "X2-D") {
    coefs = {{(-a * gamma) * Dnn, one, one, one}, {(-b * gamma) * Dnn, one, one, one}};
  } else if (precon_base == "X2-Df") {
    // The gamma^2 term comes from eliminating n: conduction moves p when n
    // changes through T = P / Nnlim, Nnlim = softFloor(Nn), whose derivative is
    // phi_n = 1 - exp(-n / floor). So per cell a + b = 10/3, ab = (5/3) phi_n:
    // X2-D where n is well above the floor, X2-1 (b = 0) where it is floored
    Field3D af{emptyFrom(Nn)}, bf{emptyFrom(Nn)};
    BOUT_FOR(i, Nn.getRegion("RGN_ALL")) {
      const BoutReal phi = 1.0 - std::exp(-std::max(Nn[i], 0.0) / density_floor);
      const BoutReal q = std::sqrt(std::max(25.0 - 15.0 * phi, 0.0));
      af[i] = (5.0 + q) / 3;
      bf[i] = (5.0 - q) / 3;
    }
    coefs = {{(-gamma) * af * Dnn, one, one, one}, {(-gamma) * bf * Dnn, one, one, one}};
  } else if (precon_base == "X2-T") {
    coefs = {{(-a * gamma) * DnnNn, Nnlim, one, Nnlim},
             {(-b * gamma) * DnnNn, Nnlim, 1.0 / T, Pnlim}};
  } else { // X2-Tc
    coefs = {{(-a * gamma) * Dnn * T, T, one, T},
             {(-b * gamma) * Dnn / T, 1.0 / T, 1.0 / T, one}};
  }

  if (precon_radial_solve) {
    // Radial line solves (every toroidal mode) in place of LaplaceXY
    auto neumann = [](Field3D f) {
      mesh->communicate(f);
      f.applyBoundary("neumann");
      return f;
    };
    precon_radial.clear();
    for (const auto& c : coefs) {
      precon_radial.push_back({neumann(c.A), c.B, c.in, c.out});
    }
    if (precon_momentum) {
      precon_radial.push_back({neumann((-gamma) * DnnNn), Nnlim, one, Nnlim});
    }
    precon_an = zeroFluxCoef(DnnNn);
    precon_am = zeroFluxCoef(DnnNVn);
    return;
  }

  auto set = [](PreconFactor& f, const Coefs& c) {
    f.solver->setCoefs(DC(zeroFluxCoef(c.A)), DC(c.B));
    f.in = c.in;
    f.out = c.out;
  };
  for (std::size_t i = 0; i < coefs.size(); i++) {
    set(precon_factors[i], coefs[i]);
  }
  if (precon_momentum) {
    // I - gamma X, X = D(Dn) N^-1: the cross-field viscosity acting on NVn
    set(precon_mom, {(-gamma) * DnnNn, Nnlim, one, Nnlim});
  }
  precon_an = zeroFluxCoef(DnnNn);
  precon_am = zeroFluxCoef(DnnNVn);
}

void NeutralMixed::preconLevel(BoutReal time, BoutReal gamma) {
  // The coefficients are frozen at the state of the first call at each
  // time and gamma
  if (precon_coefs == "refresh" or time != precon_time or gamma != precon_gamma) {
    preconSetCoefs(gamma);
    precon_time = time;
    precon_gamma = gamma;
  }

  // Upper block-triangular, M~11 = I: z_p = S~^-1 r_p, then
  //   z_n = r_n + gamma D(Dn) P^-1 z_p
  //   z_m = M~22^-1 (r_m + gamma D(D nv) P^-1 z_p), M~22 = I or I - gamma X
  if (precon_forward) {
    Field3D DTdtN = Dnn * Tn * ddt(Nn);
    mesh->communicate(DTdtN);
    DTdtN.applyBoundary("neumann");
    ddt(Pn) -= (gamma * 5. / 3) * FV::Div_a_Grad_perp(DTdtN, logPnlim);
  }
  Field3D zp = ddt(Pn);
  const Field3D rp = zp;
  // X2-Tr: (B + div(A grad_perp)) w = in r, z = out w, by the BOUT++
  // Laplacian (radial, per z mode): d = A, c1 = 1, c2 = A gives div(A grad)
  auto radial = [this](const RadialFactor& f, const Field3D& r) {
    inv->setCoefA(f.B);
    inv->setCoefD(f.A);
    inv->setCoefC1(1.0);
    inv->setCoefC2(f.A);
    Field3D w = inv->solve(r * f.in);
    mesh->communicate(w);
    return Field3D{w * f.out};
  };
  if (precon_debug > 0 and precon_level == "X2-T") {
    // Same system both ways: (B + div(A grad)) w = DC(r), A = -a gamma Dn n, B = n
    precon_debug--;
    const BoutReal ca = (5 + std::sqrt(10.)) / 3;
    const Field3D A3 = (-ca * precon_gamma) * DnnNn;
    const Field2D rhs = DC(zp);
    const Field2D w_lxy = precon_factors[0].solver->solve(rhs, zeroFrom(rhs));
    Field3D Aneu = A3;
    mesh->communicate(Aneu);
    Aneu.applyBoundary("neumann");
    const Field3D w_rad = radial({Aneu, Nnlim, Field3D{1.0}, Field3D{1.0}}, Field3D{rhs});
    const Field2D w_diag = rhs / DC(Nnlim);
    auto mx = [](const Field2D& f) { return max(abs(f), true, "RGN_NOBNDRY"); };
    output.write("precon_debug {}: gamma {:e} |rhs| {:e} |w_lxy| {:e} |w_rad| {:e} "
                 "|w_lxy-w_rad| {:e} |w_rad-rhs/B| {:e} |w_lxy-rhs/B| {:e}\n",
                 name, precon_gamma, mx(rhs), mx(w_lxy), mx(DC(w_rad)),
                 mx(w_lxy - DC(w_rad)), mx(DC(w_rad) - w_diag), mx(w_lxy - w_diag));
  }
  if (precon_radial_solve) {
    if (precon_ac_perp) {
      // n = 0 only by the radial factors; n != 0 by the perp block below
      zp = radial(precon_radial[1], radial(precon_radial[0], DC(zp)));
      zp = DC(zp);
    } else {
      const std::size_t nfac = precon_radial.size() - (precon_momentum ? 1 : 0);
      for (std::size_t i = 0; i < nfac; i++) {
        zp = radial(precon_radial[i], zp);
      }
    }
  }
  for (const auto& f : precon_factors) {
    zp = f.solve(zp);
  }
  if (precon_ac_perp) {
    // Hybrid: the n != 0 part of the pressure residual through the existing
    // (PR 687) Schur inversion, which the Laplacian solves per z mode with
    // radial (x) and binormal (z) diffusion; the factors above solve n = 0
    const BoutReal schur_factor = neutral_conduction ? 10. / 3 : 5. / 3;
    inv->setCoefA(1 - gamma * FV::Div_a_Grad_perp(Dnn, logPnlim));
    inv->setCoefC1(-1. / ((gamma * 5. / 3) * Dnn));
    inv->setCoefC2(logPnlim);
    inv->setCoefD(-gamma * schur_factor * Dnn);
    const Field3D zac = inv->solve(rp - DC(rp));
    zp += zac - DC(zac);
  }

  Field3D fp = zp / Pnlim;
  mesh->communicate(fp);
  fp.applyBoundary("neumann");
  Field3D flow_xlow, flow_ylow;

  const bool bs687 = precon_backsub == "pr687";
  const bool bs687m = bs687 or precon_backsub == "pr687m";
  Field3D zpc;
  if (bs687m) {
    zpc = zp;
    mesh->communicate(zpc);
    zpc.applyBoundary("neumann");
  }
  ddt(Nn) += bs687 ? gamma * FV::Div_a_Grad_perp(DnnNn / Pnlim, zpc)
                   : gamma * Div_a_Grad_perp_flows(precon_an, fp, flow_xlow, flow_ylow);
  if (evolve_momentum) {
    Field3D rm = ddt(NVn);
    if (bs687m) {
      rm += gamma * FV::Div_a_Grad_perp(DnnNVn / Pnlim, zpc);
    } else if (precon_backsub != "nom") {
      rm += gamma * Div_a_Grad_perp_flows(precon_am, fp, flow_xlow, flow_ylow);
    }
    if (precon_momentum) {
      ddt(NVn) = precon_radial_solve ? radial(precon_radial.back(), rm) : precon_mom.solve(rm);
    } else {
      ddt(NVn) = rm;
    }
  }
  ddt(Pn) = zp;
}

void NeutralMixed::precon(const Options& state, BoutReal gamma) {
  if (!precondition) {
    return;
  }
  if (precon_exact and precon_exact_mode == "diag") {
    // Diagnostic: the level's answer is returned unchanged; selected calls also
    // write the error of the level against the exact neutral block (see preconExact)
    const bool pick = (precon_diag_calls++ % precon_diag_every == 0)
                      and precon_diag_done < precon_diag_max;
    if (pick) {
      precon_diag_done++;
      preconExact(state, gamma);
    } else {
      preconInner(state, gamma);
    }
  } else if (precon_exact) {
    preconExact(state, gamma);
  } else {
    preconInner(state, gamma);
  }
}

void NeutralMixed::preconInner([[maybe_unused]] const Options& state, BoutReal gamma) {
  if (precon_level != "existing" and precon_level != "existing-pr687") {
    preconLevel(get<BoutReal>(state["time"]), gamma);
    checkPreconFinite();
    return;
  }

  // existing (= existing-pr687): upstream's preconditioner, from
  // boutproject/hermes-3 PR 687
  const std::string bndry =
      "neumann"; // Previously Dirichlet was used here, but Neumann performs better
  const BoutReal schur_factor = neutral_conduction ? 10. / 3 : 5. / 3;

  // precon_coefs = freeze: the coefficients of the first call at each (t, gamma),
  // as the levels; otherwise the latest state. The locals hide the members.
  const bool frz = precon_coefs == "freeze";
  if (frz) {
    const BoutReal time = get<BoutReal>(state["time"]);
    auto& f = precon_frozen;
    if (time != f.time or gamma != f.gamma) {
      f = {copy(this->Dnn),    copy(this->Tn),    copy(this->logPnlim),
           copy(this->Pnlim),  copy(this->Nnlim), copy(this->DnnNn),
           copy(this->DnnNVn), time,              gamma};
    }
  }
  const Field3D& Dnn = frz ? precon_frozen.Dnn : this->Dnn;
  const Field3D& Tn = frz ? precon_frozen.Tn : this->Tn;
  const Field3D& logPnlim = frz ? precon_frozen.logPnlim : this->logPnlim;
  const Field3D& Pnlim = frz ? precon_frozen.Pnlim : this->Pnlim;
  const Field3D& Nnlim = frz ? precon_frozen.Nnlim : this->Nnlim;
  const Field3D& DnnNn = frz ? precon_frozen.DnnNn : this->DnnNn;
  const Field3D& DnnNVn = frz ? precon_frozen.DnnNVn : this->DnnNVn;

  // First matrix
  //   ( I   0)
  //   (-LE  I)

  Field3D DTdtN = Dnn * Tn * ddt(Nn);
  mesh->communicate(DTdtN);
  DTdtN.applyBoundary(bndry);

  ddt(Pn) -= (gamma * 5. / 3) * FV::Div_a_Grad_perp(DTdtN, logPnlim);

  // Second matrix: Invert Pshur
  //   (E^-1   0  )
  //   ( 0    P^-1)
  //
  // d Laplace_perp(x) + a x + (1/c1)Grad(c2) dot Grad_perp(x) = b
  {
    const std::string& v = precon_lambda;
    const bool reac = v == "full" or v == "noadv" or v == "k53";
    const bool adv = v == "full" or v == "noreac" or v == "k53";
    const BoutReal k = v == "k53" ? 5. / 3 : schur_factor;
    inv->setCoefA(reac ? Field3D{1 - gamma * FV::Div_a_Grad_perp(Dnn, logPnlim)}
                       : Field3D{1.0});
    if (v == "cons") {
      // Div(A Grad x) = A Lap x + Grad A . Grad x, A = -gamma k D
      Field3D A = (-gamma * k) * Dnn;
      mesh->communicate(A);
      A.applyBoundary("neumann");
      inv->setCoefD(A);
      inv->setCoefC1(1.0);
      inv->setCoefC2(A);
    } else {
      inv->setCoefC1(adv ? Field3D{-1. / ((gamma * 5. / 3) * Dnn)} : Field3D{1.0});
      inv->setCoefC2(adv ? logPnlim : Field3D{0.0});
      inv->setCoefD(-gamma * k * Dnn);
    }
  }

  // inv->setInnerBoundaryFlags(INVERT_DC_GRAD);
  // inv->setOuterBoundaryFlags(INVERT_DC_GRAD);

  ddt(Pn) = inv->solve(ddt(Pn));
  mesh->communicate(ddt(Pn));
  ddt(Pn).applyBoundary(bndry);

  // Third matrix: update Nn and NVn equations
  // ( I   E^-1U )
  // ( 0     I   )

  if (precon_backsub == "default" or precon_backsub == "pr687") {
    ddt(Nn) += gamma * FV::Div_a_Grad_perp(DnnNn / Pnlim, ddt(Pn));
    if (evolve_momentum) {
      ddt(NVn) += gamma * FV::Div_a_Grad_perp(DnnNVn / Pnlim, ddt(Pn));
    }
  } else {
    // Exact Picard block gamma Div(D n Grad(x_p / p)), as the levels use
    Field3D fp = ddt(Pn) / Pnlim;
    mesh->communicate(fp);
    fp.applyBoundary("neumann");
    Field3D flow_xlow, flow_ylow;
    ddt(Nn) += gamma * Div_a_Grad_perp_flows(zeroFluxCoef(DnnNn), fp, flow_xlow, flow_ylow);
    if (evolve_momentum) {
      if (precon_backsub == "pr687m") {
        ddt(NVn) += gamma * FV::Div_a_Grad_perp(DnnNVn / Pnlim, ddt(Pn));
      } else if (precon_backsub != "nom") {
        ddt(NVn) += gamma * Div_a_Grad_perp_flows(zeroFluxCoef(DnnNVn), fp, flow_xlow,
                                                   flow_ylow);
      }
    }
  }
  if (evolve_momentum and precon_momentum) {
    // Test only: X2-Tr's momentum solve (N - gamma Div(D n Grad)) on every z mode
    Field3D A = (-gamma) * DnnNn;
    mesh->communicate(A);
    A.applyBoundary("neumann");
    inv->setCoefA(Nnlim);
    inv->setCoefD(A);
    inv->setCoefC1(1.0);
    inv->setCoefC2(A);
    Field3D w = inv->solve(ddt(NVn));
    mesh->communicate(w);
    ddt(NVn) = w * Nnlim;
  }

  checkPreconFinite();
}

void NeutralMixed::checkPreconFinite() {
  for (auto& i : Nn.getRegion("RGN_NOBNDRY")) {
    if (!std::isfinite(ddt(Nn)[i])) {
      throw BoutException("Precon ddt(N{}) non-finite at {}\n", name, i);
    }
    if (!std::isfinite(ddt(Pn)[i])) {
      throw BoutException("Precon ddt(P{}) non-finite at {}\n", name, i);
    }
    if (evolve_momentum and !std::isfinite(ddt(NVn)[i])) {
      throw BoutException("Precon ddt(NV{}) non-finite at {}\n", name, i);
    }
  }
}

namespace {
/// The neutral unknowns (n, p, nv_par) as one vector, interior cells only
struct NVec {
  Field3D n, p, m;
};
Field3D interiorOf(const Field3D& f) {
  Field3D r = zeroFrom(f);
  for (const auto& i : f.getRegion("RGN_NOBNDRY")) {
    r[i] = f[i];
  }
  return r;
}
NVec axpy(BoutReal a, const NVec& x, const NVec& y) { // a x + y
  return {a * x.n + y.n, a * x.p + y.p, a * x.m + y.m};
}
NVec scale(BoutReal a, const NVec& x) { return {a * x.n, a * x.p, a * x.m}; }
} // namespace

void NeutralMixed::preconExact(const Options& state, BoutReal gamma) {
  // Exact neutral block: solve (I - gamma J_dd) z = r_d, J_dd the true Jacobian
  // of the neutral RHS with respect to the neutral variables, plasma frozen.
  // Inner flexible GMRES (right preconditioned by preconInner), products by
  // finite differences of the full RHS. Norms are CVODE's weighted ones.
  auto& H = hermes::preconHooks();
  if (!H.rhs) {
    throw BoutException("{}: precon_exact needs Hermes' preconditioner hooks", name);
  }
  const BoutReal time = get<BoutReal>(state["time"]);
  const bool mom = evolve_momentum;
  const int nloc = H.size();
  std::vector<BoutReal> U(nloc), Dsave(nloc);
  H.save_vars(U.data());
  H.save_derivs(Dsave.data());

  const Field3D zero = zeroFrom(Nn);
  auto take = [&](const Field3D& n, const Field3D& p, const Field3D& m) {
    return NVec{interiorOf(n), interiorOf(p), mom ? interiorOf(m) : zero};
  };
  const NVec r = take(ddt(Nn), ddt(Pn), mom ? ddt(NVn) : zero);
  const NVec u0 = take(Nn, Pn, mom ? NVn : zero);

  // CVODE's error weights 1/(rtol |u| + atol), per variable atol
  const BoutReal rtol = Options::root()["solver"]["rtol"].withDefault(1e-5);
  auto atolOf = [&](const std::string& var) {
    return Options::root()[var]["atol"].withDefault(
        Options::root()["solver"]["atol"].withDefault(1e-12));
  };
  const NVec w{1.0 / (rtol * abs(u0.n) + atolOf("N" + name)),
               1.0 / (rtol * abs(u0.p) + atolOf("P" + name)),
               mom ? Field3D{1.0 / (rtol * abs(u0.m) + atolOf("NV" + name))} : zero};
  BoutReal count = 0;
  {
    BoutReal c = 0;
    for (const auto& i : Nn.getRegion("RGN_NOBNDRY")) {
      c += mom ? 3 : 2;
    }
    MPI_Allreduce(&c, &count, 1, MPI_DOUBLE, MPI_SUM, BoutComm::get());
  }
  auto dot = [&](const NVec& a, const NVec& b) {
    BoutReal loc = 0, glob = 0;
    for (const auto& i : Nn.getRegion("RGN_NOBNDRY")) {
      loc += SQ(w.n[i]) * a.n[i] * b.n[i] + SQ(w.p[i]) * a.p[i] * b.p[i]
             + (mom ? SQ(w.m[i]) * a.m[i] * b.m[i] : 0.0);
    }
    MPI_Allreduce(&loc, &glob, 1, MPI_DOUBLE, MPI_SUM, BoutComm::get());
    return glob;
  };
  auto norm = [&](const NVec& a) { return std::sqrt(dot(a, a)); };

  // f_d(u) at the base state; this also returns the members (Dnn etc.) to it
  H.rhs(time);
  const NVec F0 = take(ddt(Nn), ddt(Pn), mom ? ddt(NVn) : zero);
  if (precon_level != "existing" and precon_level != "existing-pr687") {
    preconSetCoefs(gamma); // inner preconditioner's coefficients at the base state
    precon_time = time;
    precon_gamma = gamma;
  }

  int nrhs = 0;
  // A v = v - gamma J_dd v, J_dd v = (f_d(u + s v) - f_d(u)) / s, s = 1 / ||v||_WRMS
  auto fdJ = [&](const NVec& v, BoutReal s) {
    H.load_vars(U.data());
    Nn += s * v.n;
    Pn += s * v.p;
    if (mom) {
      NVn += s * v.m;
    }
    H.rhs(time);
    nrhs++;
    const NVec f = take(ddt(Nn), ddt(Pn), mom ? ddt(NVn) : zero);
    return scale(1.0 / s, axpy(-1.0, F0, f));
  };
  // Same increment factor as the outer Jv (BOUT jtimesScaled: factor / ||v||_WRMS;
  // factor 1 is CVODE's own difference quotient)
  const BoutReal sig_factor =
      Options::root()["solver"]["cvode_jtimes_sigma_factor"].withDefault(1.0);
  auto sigma = [&](const NVec& v) { return sig_factor * std::sqrt(count) / norm(v); };
  auto applyA = [&](const NVec& v) { return axpy(-gamma, fdJ(v, sigma(v)), v); };
  // Inner preconditioner: the configured level (or PR 687) acting on v
  auto applyM = [&](const NVec& v) {
    ddt(Nn) = v.n;
    ddt(Pn) = v.p;
    if (mom) {
      ddt(NVn) = v.m;
    }
    preconInner(state, gamma);
    return take(ddt(Nn), ddt(Pn), mom ? ddt(NVn) : zero);
  };

  if (precon_exact_check > 0) {
    // Linearity of the FD product: forward at s and 10 s, and backward at s
    const BoutReal s = sigma(r);
    const NVec j1 = fdJ(r, s), j10 = fdJ(r, 10 * s), jb = fdJ(r, -s);
    const BoutReal nj = norm(j1);
    output.write("precon_exact check {}: gamma {:e} |r| {:e} |Jr| {:e} "
                 "|J(s)-J(10s)|/|J| {:e} |J(s)-J(-s)|/|J| {:e} gamma|Jr|/|r| {:e}\n",
                 name, gamma, norm(r), nj, norm(axpy(-1.0, j10, j1)) / nj,
                 norm(axpy(-1.0, jb, j1)) / nj, gamma * nj / norm(r));
  }

  // FGMRES, no restart: solve A x = b, right preconditioned by M
  struct Solve {
    NVec x;
    int its;
    BoutReal beta, res;
  };
  auto finite = [&](const NVec& a) {
    const BoutReal d = dot(a, a);
    return std::isfinite(d) ? d : -1.0;
  };
  auto fgmres = [&](const NVec& b, auto&& A, auto&& M) {
    const int m = precon_exact_maxit;
    Solve out{{zero, zero, zero}, 0, norm(b), 0.0};
    out.res = out.beta;
    if (!(out.beta > 0)) {
      return out;
    }
    std::vector<NVec> V, Z;
    std::vector<std::vector<BoutReal>> Hm(m + 1, std::vector<BoutReal>(m, 0.0));
    std::vector<BoutReal> cs(m), sn(m), g(m + 1, 0.0);
    g[0] = out.beta;
    V.push_back(scale(1.0 / out.beta, b));
    for (int j = 0; j < m; j++) {
      Z.push_back(M(V[j]));
      NVec wv = A(Z[j]);
      if (precon_exact_check > 0) {
        output.write("  fgmres {}: |V|^2 {:e} |Z|^2 {:e} |AZ|^2 {:e}\n", j, finite(V[j]),
                     finite(Z[j]), finite(wv));
      }
      for (int i = 0; i <= j; i++) { // modified Gram-Schmidt
        Hm[i][j] = dot(wv, V[i]);
        wv = axpy(-Hm[i][j], V[i], wv);
      }
      const BoutReal hnext = norm(wv);
      Hm[j + 1][j] = hnext;
      for (int i = 0; i < j; i++) { // previous Givens rotations
        const BoutReal t = cs[i] * Hm[i][j] + sn[i] * Hm[i + 1][j];
        Hm[i + 1][j] = -sn[i] * Hm[i][j] + cs[i] * Hm[i + 1][j];
        Hm[i][j] = t;
      }
      const BoutReal d = std::sqrt(SQ(Hm[j][j]) + SQ(Hm[j + 1][j]));
      cs[j] = Hm[j][j] / d;
      sn[j] = Hm[j + 1][j] / d;
      Hm[j][j] = d;
      Hm[j + 1][j] = 0.0;
      g[j + 1] = -sn[j] * g[j];
      g[j] = cs[j] * g[j];
      out.its = j + 1;
      out.res = std::abs(g[j + 1]);
      if (out.res <= precon_exact_rtol * out.beta or j + 1 == m) {
        break;
      }
      V.push_back(scale(1.0 / hnext, wv));
    }
    std::vector<BoutReal> y(out.its);
    for (int i = out.its - 1; i >= 0; i--) {
      BoutReal t = g[i];
      for (int k = i + 1; k < out.its; k++) {
        t -= Hm[i][k] * y[k];
      }
      y[i] = t / Hm[i][i];
    }
    for (int i = 0; i < out.its; i++) {
      out.x = axpy(y[i], Z[i], out.x);
    }
    return out;
  };

  NVec x{zero, zero, zero};
  Solve sol;
  if (precon_exact_mode == "diag") {
    // e = A M^-1 r - r: the level's error on this residual against the exact
    // neutral block; then k Arnoldi steps on A M^-1 from r (Ritz values and, with
    // the basis, Ritz vectors offline). Written weighted (w * v), so the squares
    // of the stored values are each cell's share of the WRMS norm.
    const NVec z = applyM(r);
    const NVec e = axpy(-1.0, r, applyA(z));
    const int k = precon_diag_k;
    std::vector<NVec> V;
    std::vector<std::vector<BoutReal>> Hm(k + 1, std::vector<BoutReal>(k, 0.0));
    const BoutReal beta = norm(r);
    V.push_back(scale(1.0 / beta, r));
    int kk = 0;
    for (int j = 0; j < k; j++) {
      NVec wv = applyA(applyM(V[j]));
      for (int i = 0; i <= j; i++) {
        Hm[i][j] = dot(wv, V[i]);
        wv = axpy(-Hm[i][j], V[i], wv);
      }
      Hm[j + 1][j] = norm(wv);
      kk = j + 1;
      if (!(Hm[j + 1][j] > 1e-14 * beta)) {
        break;
      }
      if (j + 1 < k) {
        V.push_back(scale(1.0 / Hm[j + 1][j], wv));
      }
    }
    const std::string dir = Options::root()["datadir"].withDefault<std::string>("data");
    const int rank = BoutComm::rank();
    const int call = precon_diag_done;
    {
      const std::string base = fmt::format("{}/pdiag_c{}_r{}", dir, call, rank);
      Mesh* msh = Nn.getMesh();
      std::ofstream hdr(base + ".txt");
      hdr << fmt::format("t {:.12e}\ngamma {:.12e}\nk {}\nnx {}\nny {}\nnz {}\n"
                         "gx0 {}\ngy0 {}\nnorm_r {:.12e}\nnorm_e {:.12e}\n",
                         time, gamma, kk, msh->xend - msh->xstart + 1,
                         msh->yend - msh->ystart + 1, msh->LocalNz,
                         msh->getGlobalXIndex(msh->xstart),
                         msh->getGlobalYIndex(msh->ystart), beta, norm(e));
      hdr << "H";
      for (int i = 0; i <= kk; i++) {
        for (int j = 0; j < kk; j++) {
          hdr << fmt::format(" {:.15e}", Hm[i][j]);
        }
      }
      hdr << "\n";
      std::ofstream bin(base + ".bin", std::ios::binary);
      auto put = [&](const Field3D& f, const Field3D& wt) {
        for (int ix = msh->xstart; ix <= msh->xend; ix++) {
          for (int iy = msh->ystart; iy <= msh->yend; iy++) {
            for (int iz = 0; iz < msh->LocalNz; iz++) {
              const double v = f(ix, iy, iz) * wt(ix, iy, iz);
              bin.write(reinterpret_cast<const char*>(&v), sizeof v);
            }
          }
        }
      };
      const Field3D one = zeroFrom(Nn) + 1.0;
      put(r.n, w.n); put(r.p, w.p); put(r.m, w.m); // weighted r
      put(e.n, w.n); put(e.p, w.p); put(e.m, w.m); // weighted e
      put(u0.n, one); put(u0.p, one); put(u0.m, one); // state
      std::ofstream vb(base + ".V.bin", std::ios::binary);
      for (const auto& vv : V) {
        for (const auto* pr : {&vv.n, &vv.p, &vv.m}) {
          const Field3D& wt = pr == &vv.n ? w.n : (pr == &vv.p ? w.p : w.m);
          for (int ix = msh->xstart; ix <= msh->xend; ix++) {
            for (int iy = msh->ystart; iy <= msh->yend; iy++) {
              for (int iz = 0; iz < msh->LocalNz; iz++) {
                const float v = static_cast<float>((*pr)(ix, iy, iz) * wt(ix, iy, iz));
                vb.write(reinterpret_cast<const char*>(&v), sizeof v);
              }
            }
          }
        }
      }
    }
    if (call == 1 and !precon_diag_probe.empty()) {
      Mesh* msh = Nn.getMesh();
      std::stringstream ss(precon_diag_probe);
      std::string item;
      int ip = 0;
      H.load_vars(U.data());
      H.rhs(time); // base-state coefficients for the record
      const Field3D Db = copy(Dnn), Nb = copy(Nn), Pb = copy(Pn);
      while (std::getline(ss, item, ';')) {
        int gx = 0, gy = 0;
        if (std::sscanf(item.c_str(), "%d:%d", &gx, &gy) != 2) {
          throw BoutException("precon_diag_probe: bad cell '{}'", item);
        }
        NVec v{zeroFrom(Nn), zeroFrom(Nn), zeroFrom(Nn)}; // fresh data (zero is shared)
        for (int ix = msh->xstart; ix <= msh->xend; ix++) {
          for (int iy = msh->ystart; iy <= msh->yend; iy++) {
            if (msh->getGlobalXIndex(ix) == gx and msh->getGlobalYIndexNoBoundaries(iy) == gy) {
              for (int iz = 0; iz < msh->LocalNz; iz++) {
                v.p(ix, iy, iz) = 1.0;
              }
            }
          }
        }
        const NVec jv = scale(gamma, fdJ(v, sigma(v)));
        const NVec mv = applyM(v); // the level's answer for the same probe
        // p at the cell with toroidal profile cos(2 pi m z / nz): Rayleigh quotients of
        // gamma J, M^-1 and A M^-1 (weighted inner product)
        for (int mh : {0, 1, 4, 10, 20, 30, 38, 40}) {
          NVec u{zeroFrom(Nn), zeroFrom(Nn), zeroFrom(Nn)};
          for (int ix = msh->xstart; ix <= msh->xend; ix++) {
            for (int iy = msh->ystart; iy <= msh->yend; iy++) {
              if (v.p(ix, iy, 0) != 0.0) {
                for (int iz = 0; iz < msh->LocalNz; iz++) {
                  u.p(ix, iy, iz) = std::cos(2 * PI * mh * iz / msh->LocalNz);
                }
              }
            }
          }
          const BoutReal uu = dot(u, u);
          const NVec gj = scale(gamma, fdJ(u, sigma(u)));
          const NVec mu = applyM(u);
          const NVec amu = applyA(mu);
          output.write("probe {}:{} m {}: <u,gJu>/<u,u> {:+.4g}  <u,M^-1u>/<u,u> {:.4g}  "
                       "<u,AM^-1u>/<u,u> {:.4g}  |AM^-1u-u|/|u| {:.4g}\n",
                       gx, gy, mh, dot(u, gj) / uu, dot(u, mu) / uu, dot(u, amu) / uu,
                       norm(axpy(-1.0, u, amu)) / std::sqrt(uu));
        }
        std::ofstream pb(fmt::format("{}/pdiag_p{}_r{}.bin", dir, ip, rank), std::ios::binary);
        const Field3D one = zeroFrom(Nn) + 1.0;
        for (const Field3D* pr : std::initializer_list<const Field3D*>{&jv.n, &jv.p, &jv.m, &Db, &Nb, &Pb, &mv.n, &mv.p, &mv.m}) {
          for (int ix = msh->xstart; ix <= msh->xend; ix++) {
            for (int iy = msh->ystart; iy <= msh->yend; iy++) {
              for (int iz = 0; iz < msh->LocalNz; iz++) {
                const double val = (*pr)(ix, iy, iz);
                pb.write(reinterpret_cast<const char*>(&val), sizeof val);
              }
            }
          }
        }
        ip++;
      }
      H.load_vars(U.data());
      H.rhs(time); // members (Dnn) back to the base state
    }
    x = z;
    sol = Solve{z, kk, beta, norm(e)};
  } else if (precon_exact_mode == "block") {
    sol = fgmres(r, applyA, applyM);
    x = sol.x;
  } else {
    // dd: P = [[A_dd, A_dp], [0, S~]], d = (n, nv_par). z_p = S~^-1 r_p by the
    // level's pressure part (its n and nv_par outputs are discarded), then
    // A_dd z_d = r_d - A_dp z_p = r_d + gamma J_dp z_p, solved exactly
    auto onlyD = [&](const NVec& v) { return NVec{v.n, zero, v.m}; };
    const Field3D zp = applyM(NVec{zero, r.p, zero}).p;
    const NVec P0{zero, zp, zero};
    NVec bd = onlyD(r);
    if (norm(P0) > 0) {
      bd = axpy(gamma, onlyD(fdJ(P0, sigma(P0))), bd);
    }
    // A_dd v = v - gamma J_dd v (v has no p part); inner preconditioner: the
    // level's (n, nv_par) part, i.e. identity on n and the momentum solve
    auto Add = [&](const NVec& v) { return onlyD(applyA(v)); };
    auto Mdd = [&](const NVec& v) { return onlyD(applyM(NVec{v.n, zero, v.m})); };
    sol = fgmres(bd, Add, Mdd);
    x = NVec{sol.x.n, zp, sol.x.m};
  }
  if (precon_exact_check > 0) {
    precon_exact_check--;
  }
  output.write("precon_exact {}: t {:e} gamma {:e} its {} rhs {} |r| {:e} rel res {:e} sigf {:g}\n",
               name, time, gamma, sol.its, nrhs, sol.beta,
               sol.beta > 0 ? sol.res / sol.beta : 0.0, sig_factor);

  // Restore every variable, the members and all time derivatives (other
  // components' preconditioner output included), then return z
  H.load_vars(U.data());
  H.rhs(time);
  H.load_derivs(Dsave.data());
  ddt(Nn) = x.n;
  ddt(Pn) = x.p;
  if (mom) {
    ddt(NVn) = x.m;
  }
  checkPreconFinite();
}
