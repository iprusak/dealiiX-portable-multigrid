// Newton's method for hyperelasticity (Saint Venant-Kirchhoff or Ogden) on
// tetrahedra, with Portable::TetElasticityOperator: the driver of
// source/newton_elasticity for the beam [0, 4] x [0, 1] x [0, 1] with 5
// tetrahedra per cell of a 4 n x n x n grid, on a
// parallel::fullydistributed::Triangulation (slabs in x per rank). Clamped at
// x = 0, under the body force (0, 0, -g), in load steps lambda = 1/n, ..., 1.
//
//   ./program [degree in [1, 3] (default 2)] [n_subdivisions (default 4)]
//             [n_load_steps (default 4)] [g (default 3e-3)]
//             [cg_tolerance (default 1e-10, relative)]
//             [--stretch=d or dx,dy,dz] [--no-predictor] [options]
//
// --stretch=dx,dy,dz (one value: the same in all directions) replaces the
// clamping by symmetry conditions, u_d = 0 on the face at the lower bound in
// direction d, and prescribes u_d = d_d on the face at the upper bound: the
// macroscopic deformation gradient F = I + diag(d / L). In load steps, each
// added to all of u as the homogeneous deformation (--no-predictor: to the
// prescribed DoFs only); Newton then stops relative to |R_0| of the step. On
// this box the homogeneous deformation is the solution unless g != 0.
//
// --mesh=file.msh replaces the beam by a tetrahedral Gmsh mesh, refined
// n_subdivisions times; boundary ids by position on its bounding box: 0/1 at
// x_min/x_max, 2/3 y, 4/5 z, 6 elsewhere. Symmetry conditions as with
// --stretch, the faces at the upper bounds prescribed only with --stretch.
// --mesh-scale=s scales the coordinates of the mesh file (MeshScale of
// ExaDG's alveolar_tissue).
//
// --surface-tension=constant|wiechert with --time-step, --equilibration-time,
// --hold-steps, --surface-tension-value, --surface-tension-id and
// --surface-tension-tangent: the surface tension of source/newton_elasticity
// on the faces with boundary id 6 (Portable::SurfaceTensionOperator with
// QGaussSimplex<2>(degree + 1)); the preconditioner stays that of the
// material, the tangent is not symmetric with wiechert: --outer=gmres.
// --surfactant-scaling=s scales gamma_ref, gamma_eq, gamma_min, m_1 and m_2
// of the Wiechert model (SurfactantScaling of ExaDG's alveolar_tissue).
//
// --periodic, --gradient=H11,H12,...,H33 and --pinned-point=x,y,z with a mesh
// file, as source/newton_elasticity: u = H X + w with w periodic between
// opposite faces of the bounding box, in place of the symmetry conditions. The
// triangles on opposite faces have to match, as in a mesh of subdivided
// hexahedra. Needs g = 0. With --surface-tension: H in the surface operator
// too; the boundary ids are one more inside, --surface-tension-id counts as
// without --periodic.
//
// --deformation-path=t0:F0;t1:F1;... with a mesh file replaces the load steps
// and --stretch, as in source/newton_elasticity: F_k the diagonal of the
// macroscopic deformation gradient (one value: the same in all directions)
// or, with --periodic, all of it (F11,F12,...,F33, row-major), F(t) linear
// between the waypoints, steps at t = k dt up to the last waypoint, from
// F = I at t = 0; with --extrapolate the secant predictor of that driver.
// Newton stops relative to the first nonzero |R_0| of a step. Needs g = 0.
// With --periodic: H(t) = F(t) - I, nothing prescribed.
//
// Newton steps are damped as in that driver (--no-damping: J > 0 only); with
// damping --cg-abs counts only up to 0.1 of Newton's tolerance. A step that
// fails (J <= 0, no admissible Newton step, Newton not converged or, with
// damping, less than 5 % off |R| in 5 iterations, a linear solve of
// --cg-max=N iterations, default 100000) is repeated as 2, 4, ...
// substeps, at most --time-step-halvings=N times (default 6), as there. --amg-adaptive also
// rebuilds after a linear solve of 20 or more iterations that is slower than f times the reference.
//
// The materials, the stopping criteria and the options of the solver: see
// source/newton_elasticity (--macroscopic: P and the solid volume after
// each load step, with --surface-tension the surface part, the alveolar area
// and the mean surface tension); not here: --stretch-field (the stretch field
// is set up on the host), --pressure-*. --output: u after each
// load step, as output = 1 there; --output=N: after each N-th step (the step
// of --first-step not counted) and after the last one. --pmg is the
// polynomial multigrid of
// tangent_pmg_tet.h with the degrees p, p - 1, ..., 1.

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/timer.h>

#include <deal.II/distributed/fully_distributed_tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_description.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/read_write_vector.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>

#include <deal.II/numerics/vector_tools.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "../newton_elasticity/mixed_precision.h"
#include "../newton_elasticity/pinned_vertex.h"
#include <deal.II/numerics/data_out_faces.h>

#include "../newton_elasticity/solution_writer.h"
#include "../newton_elasticity/tangent_pmg_tet.h"
#include "operators/portable_surface_tension_operator.h"

using namespace dealii;

using Number     = double;
using VectorType = LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>;

// number type of the p-multigrid levels (CMake: NEWTON_ELASTICITY_PMG_NUMBER);
// float: own fine level in float, MueLu in AMGNumber
#ifndef NEWTON_ELASTICITY_PMG_NUMBER
#  define NEWTON_ELASTICITY_PMG_NUMBER double
#endif
using PMGNumber = NEWTON_ELASTICITY_PMG_NUMBER;

// number type of the MueLu matrix and hierarchy (CMake:
// NEWTON_ELASTICITY_AMG_NUMBER, float needs Tpetra with float)
#ifndef NEWTON_ELASTICITY_AMG_NUMBER
#  define NEWTON_ELASTICITY_AMG_NUMBER double
#endif
using AMGNumber = NEWTON_ELASTICITY_AMG_NUMBER;

// linearization data stored in float (CMake: NEWTON_ELASTICITY_LINEARIZATION_FLOAT);
// with float levels the float fine level shares the data of the double one
#ifdef PORTABLE_ELASTICITY_LINEARIZATION_SINGLE_PRECISION
constexpr bool linearization_float = true;
#else
constexpr bool linearization_float = false;
#endif

constexpr int dim = 3;

// E = 1, nu = 0.3
constexpr double nu = 0.3;



struct Options
{
  unsigned int   n_subdivisions  = 4;
  unsigned int   n_load_steps    = 4;
  double         g               = 3e-3;
  double         cg_tolerance    = 1e-10;
  double         cg_absolute     = 0.;
  double         newton_relative = 1e-10;
  double         newton_absolute = 0.;
  double         youngs_modulus  = 1.;
  unsigned int   cg_monitor      = 0;
  Tensor<1, dim> stretch;
  bool           predictor = true;
  std::string    material  = "svk";
  std::string    mesh_file;
  std::string    ogden_parameters;
  bool           pmg                  = false;
  bool           flexible_cg          = true;
  bool           gmres                = false;
  unsigned int   gmres_basis          = 50;
  bool           float_tangent        = false;
  double         coarse_tolerance     = 1e-3;
  CoarseSolver   coarse_solver        = CoarseSolver::cg;
  unsigned int   amg_every            = 1;
  std::string    amg_assembly         = "cells";
  double         first_step           = 1.;
  bool           extrapolate          = false;
  bool           damping              = true;
  unsigned int   time_step_halvings   = 6;
  unsigned int   cg_max               = 100000;
  bool           macroscopic          = false;
  unsigned int   output               = 0; // every N-th step, 0: none
  bool           output_only          = false; // with restart_read: output of that state, no solve
  double         amg_adaptive         = 0.;
  unsigned int   pmg_coarsest         = 1;
  bool           amg_timers           = false;
  bool           device_memory        = false;
  bool           amg_deterministic    = false;
  bool           smoother_eigenvalues = false;
  bool           coarse_from_fine     = false; // degree 1 level linearized at the fine F
  bool           coarse_state_check   = false; // J of the degree 1 state of the multigrid
  double         coarse_state_cells   = 0.;    // > 0: list the cells with |J1 - mean J| above it
  double         fine_j_cells[2]      = {0., 0.}; // lo < hi: list the cells with fine J outside
  unsigned int   residual_cells       = 0;        // > 0: print the cells with the largest residual
  bool           tangent_check        = false;    // K du against differences of R along du
  bool           cycle_breaker        = false;    // half a Newton step where |R| alternates
  bool           hybrid_damping       = false;    // undamped until |R| alternates or jumps
  double         surfactant_smoothing = 0.;       // > 0: isotherm slope blended for |Gamma - 1| below it
  bool           freeze_branches      = false;    // isotherm branch of each face fixed in a Newton solve
  unsigned int   restart_write        = 0;        // > 0: write the state after this step and stop
  unsigned int   restart_read         = 0;        // > 0: start after this step from its files
  double         accept_cycle         = 0.;       // > 0: a stalled |R| below this times the target converges
  double         jump_limit           = 0.;       // > 0: no Newton update with |R| above this times the last
  bool           predictor_check      = false;    // extrapolated guess only if its |R| is the smaller one
  unsigned int   restart_every        = 0;        // > 0: files of each N-th step, the run goes on
  std::vector<std::array<double, 4>> patches;     // x, y, z, radius: VTK of the cells around
  unsigned int   amg_eig_iterations   = 30;
  unsigned int   smoothing_degree     = 5;
  unsigned int   newton_max           = 30;
  double         mesh_scale           = 1.;

  // --surface-tension: none, constant or wiechert; time of load step k: k dt
  std::string        surface_tension       = "none";
  bool               surface_tangent       = true;
  double             surface_tension_value = 22.;
  types::boundary_id surface_tension_id    = 6;
  double             time_step             = 0.;
  double             equilibration_time    = 1.;
  unsigned int       hold_steps            = 0;
  double             surfactant_scaling    = 1.;
  // experiment: the surface tangent on the p-levels (1: fine, 2: all), in
  // the AMG matrix (1: all of it, 2: its positive part)
  unsigned int surface_pmg         = 0;
  bool         surface_pmg_diagonal = true;
  // the smoothers apply the positive semi-definite part of the surface tangent
  bool surface_pmg_positive = false;
  unsigned int surface_amg         = 0;
  std::string  surface_amg_assembly = "device";
  bool         coarse_matrix_check = false;

  bool                      periodic = false;
  Tensor<2, dim>            gradient;
  std::optional<Point<dim>> pinned_point;

  // --deformation-path: waypoints t_k and F_k
  std::vector<double>         path_times;
  std::vector<Tensor<2, dim>> path_deformations;
  bool                        path_is_diagonal = true;

  // the Chebyshev smoothers; --amg-param in the order given
  unsigned int             smoother_eig_iterations = 15;
  double                   smoothing_range         = 15.;
  std::vector<std::string> amg_parameters;
};



// F(t) of --deformation-path
Tensor<2, dim>
path_deformation(const Options &options, const double t)
{
  const std::vector<double>         &times = options.path_times;
  const std::vector<Tensor<2, dim>> &F     = options.path_deformations;
  if (t <= times.front())
    return F.front();
  if (t >= times.back())
    return F.back();
  unsigned int k = 0;
  while (t > times[k + 1])
    ++k;
  const double r = (t - times[k]) / (times[k + 1] - times[k]);
  return F[k] + r * (F[k + 1] - F[k]);
}

Tensor<1, dim>
diagonal(const Tensor<2, dim> &F)
{
  Tensor<1, dim> result;
  for (unsigned int d = 0; d < dim; ++d)
    result[d] = F[d][d];
  return result;
}



// Material: an AffineGradientMaterial with --periodic
// experiments on the kink of the Wiechert isotherm at Gamma = 1 (slope -m1
// below, -m2 above): --surfactant-smoothing=delta blends the slope linearly
// for |Gamma - 1| < delta (gamma is C^1, unchanged outside); --freeze-branches
// takes the line of the side stored for each face (the two agree at Gamma = 1)
template <typename Number>
struct RegularizedWiechertSurfaceTension
{
  Portable::WiechertSurfactant<Number>                                                        model;
  Kokkos::View<const Portable::SurfactantState<Number> *, MemorySpace::Default::kokkos_space> states;
  Number                                                                                      dt;
  Number                                                                                      smoothing;
  bool                                                                                        frozen;
  Kokkos::View<const signed char *, MemorySpace::Default::kokkos_space>                       side;

  DEAL_II_HOST_DEVICE void
  isotherm(const unsigned int face, const Number concentration, Number &gamma, Number &slope) const
  {
    const Number x = concentration - Number(1.);
    if (concentration >= model.concentration_max)
      {
        gamma = model.gamma_min;
        slope = Number(0.);
      }
    else if (frozen ? side(face) < 0 : x <= -smoothing)
      {
        gamma = model.gamma_eq - model.m1 * x;
        slope = -model.m1;
      }
    else if (frozen || x >= smoothing)
      {
        gamma = model.gamma_eq - model.m2 * x;
        slope = -model.m2;
      }
    else
      {
        const Number t = x + smoothing;
        const Number b = (model.m2 - model.m1) / (Number(2.) * smoothing);
        slope          = -model.m1 - b * t;
        gamma          = model.gamma_eq + model.m1 * smoothing - model.m1 * t - Number(0.5) * b * t * t;
      }
  }

  DEAL_II_HOST_DEVICE Number
  operator()(const unsigned int face, const Number area) const
  {
    Number gamma, slope;
    isotherm(face, model.advance(states(face), area, dt).concentration, gamma, slope);
    return gamma;
  }

  DEAL_II_HOST_DEVICE Number
  derivative(const unsigned int face, const Number area) const
  {
    const Portable::SurfactantUpdate<Number> update = model.advance(states(face), area, dt);
    Number                                   gamma, slope;
    isotherm(face, update.concentration, gamma, slope);
    return slope * update.derivative;
  }
};



template <int degree, typename Material>
int
run(const Options &options, const Material &material, const std::string &material_description)
{
  constexpr bool periodic = Portable::HasMacroscopicGradient<Material>::value;
  AssertThrow(periodic == options.periodic, ExcInternalError());
  AssertThrow(periodic || options.gradient.norm() == 0., ExcMessage("--gradient needs --periodic"));
  AssertThrow(!periodic || (!options.mesh_file.empty() && options.g == 0. && options.predictor &&
                            (options.gradient.norm() == 0. || options.stretch.norm() == 0.)),
              ExcMessage("--periodic needs --mesh and g = 0, one of --stretch and --gradient, and "
                         "no --no-predictor"));

  using Levels    = TetTangentLevels<Number, Material>;
  using FineLevel = typename Levels::template Operator<degree>;

  // the p-multigrid in PMGNumber: with float its own fine level, linearized
  // at u rounded to float
  constexpr bool mixed = !std::is_same_v<PMGNumber, Number>;
  using PMGMaterial    = typename RebindMaterial<Material, PMGNumber>::type;
  using PMGVector      = LinearAlgebra::distributed::Vector<PMGNumber, MemorySpace::Default>;
  using PMGFineLevel = typename TetTangentLevels<PMGNumber, PMGMaterial>::template Operator<degree>;
  using PMG          = TetTangentPMG<PMGNumber, PMGMaterial, Material>;
  const PMGMaterial pmg_material = RebindMaterial<Material, PMGNumber>::convert(material);
  // the float fine level reads the data the residual stores
  constexpr bool shared_data =
    mixed && linearization_float && FineLevel::Operator::n_linearization_components > 0;
  AssertThrow(!options.float_tangent || (mixed && options.pmg),
              ExcMessage("--tangent=float needs --pmg and levels in float"));

  const unsigned int    n_subdivisions = options.n_subdivisions;
  const unsigned int    n_load_steps   = options.n_load_steps;
  const double          g              = options.g;
  const double          cg_tolerance   = options.cg_tolerance;
  const unsigned int    cg_monitor     = options.cg_monitor;
  const Tensor<1, dim> &stretch        = options.stretch;

  // with --stretch or --deformation-path: symmetry, the faces at the upper
  // bounds are prescribed; with --mesh: symmetry
  const bool has_path    = !options.path_times.empty();
  const bool has_stretch = stretch.norm() != 0. || options.gradient.norm() != 0. || has_path;
  AssertThrow(periodic || options.path_is_diagonal,
              ExcMessage("--deformation-path: an F off the diagonal needs --periodic"));
  AssertThrow(!has_path || (!options.mesh_file.empty() && options.time_step > 0. &&
                            stretch.norm() == 0. && options.gradient.norm() == 0. &&
                            options.hold_steps == 0 && options.first_step >= 1. && options.g == 0.),
              ExcMessage("--deformation-path needs --mesh, --time-step and g = 0, and replaces "
                         "--stretch, --gradient, --hold-steps, --first-step"));
  const bool symmetry = has_stretch || !options.mesh_file.empty();

  const MPI_Comm     comm = MPI_COMM_WORLD;
  ConditionalOStream pcout(std::cout, Utilities::MPI::this_mpi_process(comm) == 0);

  // the whole run; time_setup: up to the first load step
  Timer  total_timer;
  double time_setup = 0.;

  // the parts of the setup, one after the other
  std::optional<SolverTimings::Scope> setup_timing(std::in_place, "setup"), setup_part;

  // beam: 5 tetrahedra per cell of the grid; boundary ids 0/1 at x_min/x_max,
  // 2/3 y, 4/5 z (mesh file: 6 elsewhere)
  // --periodic: one more, since 0 is the id of the outer faces of ghost cells
  static constexpr types::boundary_id first_id = periodic ? 1 : 0;
  BoundingBox<dim>             box({Point<dim>(), Point<dim>(4., 1., 1.)});
  Triangulation<dim>           serial;
  if (options.mesh_file.empty())
    {
      setup_part.emplace("setup: distributed triangulation");
      GridGenerator::subdivided_hyper_rectangle_with_simplices(serial,
                                                               {4 * n_subdivisions,
                                                                n_subdivisions,
                                                                n_subdivisions},
                                                               box.get_boundary_points().first,
                                                               box.get_boundary_points().second,
                                                               /*colorize*/ true);
    }
  else
    {
      setup_part.emplace("setup: mesh file");
      GridIn<dim>   grid_in(serial);
      std::ifstream in(options.mesh_file);
      AssertThrow(in, ExcMessage("cannot open " + options.mesh_file));
      grid_in.read_msh(in);
      if (options.mesh_scale != 1.)
        GridTools::scale(options.mesh_scale, serial);

      if (periodic && n_subdivisions > 0)
        {
          // one level: add_periodicity() fails on refined tetrahedra
          Triangulation<dim> refined;
          refined.copy_triangulation(serial);
          refined.refine_global(n_subdivisions);
          serial.clear();
          GridGenerator::flatten_triangulation(refined, serial);
        }
      else
        serial.refine_global(n_subdivisions);

      box              = GridTools::compute_bounding_box(serial);
      const double tol = 1e-8 * box.side_length(0);
      for (const auto &cell : serial.active_cell_iterators())
        for (const auto &face : cell->face_iterators())
          if (face->at_boundary())
            {
              face->set_boundary_id(first_id + 6);
              const Point<dim> c = face->center();
              for (unsigned int d = 0; d < dim; ++d)
                {
                  if (std::abs(c[d] - box.lower_bound(d)) < tol)
                    face->set_boundary_id(first_id + 2 * d);
                  else if (std::abs(c[d] - box.upper_bound(d)) < tol)
                    face->set_boundary_id(first_id + 2 * d + 1);
                }
            }
      setup_part.emplace("setup: distributed triangulation");
    }

  // slabs in x with the same number of cells per rank
  {
    const unsigned int                           n_ranks = Utilities::MPI::n_mpi_processes(comm);
    std::vector<std::pair<double, unsigned int>> cells;
    for (const auto &cell : serial.active_cell_iterators())
      cells.emplace_back(cell->center()[0], cell->active_cell_index());
    std::sort(cells.begin(), cells.end());
    std::vector<types::subdomain_id> subdomain(cells.size());
    for (std::size_t i = 0; i < cells.size(); ++i)
      subdomain[cells[i].second] = i * n_ranks / cells.size();
    for (const auto &cell : serial.active_cell_iterators())
      cell->set_subdomain_id(subdomain[cell->active_cell_index()]);
  }
  const auto add_periodicity = [](Triangulation<dim> &triangulation)
  {
    std::vector<GridTools::PeriodicFacePair<typename Triangulation<dim>::cell_iterator>> face_pairs;
    for (unsigned int d = 0; d < dim; ++d)
      GridTools::collect_periodic_faces(
        triangulation, first_id + 2 * d, first_id + 2 * d + 1, d, face_pairs);
    triangulation.add_periodicity(face_pairs);
  };
  // of the serial mesh: the cells behind a periodic face become ghost cells
  if (periodic)
    {
      // deal.II checks the matching, but not that there are faces
      const auto ids = serial.get_boundary_ids();
      for (unsigned int d = 0; d < dim; ++d)
        AssertThrow(std::count(ids.begin(), ids.end(), first_id + 2 * d) == 1,
                    ExcMessage("--periodic: no faces on the bounding box"));
      add_periodicity(serial);
    }
  parallel::fullydistributed::Triangulation<dim> tria(comm);
  tria.create_triangulation(
    TriangulationDescription::Utilities::create_description_from_triangulation(serial, comm));
  if (periodic)
    add_periodicity(tria);

  Point<dim> pinned_vertex;
  if (periodic)
    {
      pinned_vertex =
        find_pinned_vertex(tria, box, options.pinned_point ? *options.pinned_point : box.center());
      pcout << "periodic: w = 0 at the vertex " << pinned_vertex << std::endl;
    }

  setup_part.emplace("setup: DoFs and constraints");
  const FESystem<dim>  fe(FE_SimplexP<dim>{degree}, dim);
  const MappingFE<dim> mapping(FE_SimplexP<dim>{1});
  DoFHandler<dim>      dof_handler(tria);
  dof_handler.distribute_dofs(fe);

  const IndexSet locally_owned_dofs    = dof_handler.locally_owned_dofs();
  const IndexSet locally_relevant_dofs = DoFTools::extract_locally_relevant_dofs(dof_handler);

  // clamped at x = 0; with --stretch or --mesh symmetry, u_d = 0 on the face
  // at the lower bound in direction d, and with --stretch u_d prescribed on
  // the face at the upper bound, by the driver. --periodic: periodicity and the
  // pinned vertex, nothing prescribed. The same for every multigrid level.
  const auto level_setup = [&](const DoFHandler<dim>     &level_dof_handler,
                               AffineConstraints<Number> &level_constraints,
                               IndexSet                  &prescribed)
  {
    level_constraints.reinit(level_dof_handler.locally_owned_dofs(),
                             DoFTools::extract_locally_relevant_dofs(level_dof_handler));
    prescribed = IndexSet(level_dof_handler.n_dofs());
    if (periodic)
      {
        // right for tetrahedra, see tests/operators/periodicity_constraints_02;
        // not for hexahedra (base/periodicity_constraints.h)
        for (unsigned int d = 0; d < dim; ++d)
          DoFTools::make_periodicity_constraints(
            level_dof_handler, first_id + 2 * d, first_id + 2 * d + 1, d, level_constraints);
        constrain_pinned_vertex(level_dof_handler, box, pinned_vertex, level_constraints);
      }
    else if (!symmetry)
      VectorTools::interpolate_boundary_values(mapping,
                                               level_dof_handler,
                                               0,
                                               Functions::ZeroFunction<dim, Number>(dim),
                                               level_constraints);
    else
      for (unsigned int d = 0; d < dim; ++d)
        {
          ComponentMask mask(dim, false);
          mask.set(d, true);
          VectorTools::interpolate_boundary_values(mapping,
                                                   level_dof_handler,
                                                   2 * d,
                                                   Functions::ZeroFunction<dim, Number>(dim),
                                                   level_constraints,
                                                   mask);
          if (!has_stretch)
            continue;
          std::map<types::global_dof_index, Number> values;
          VectorTools::interpolate_boundary_values(mapping,
                                                   level_dof_handler,
                                                   2 * d + 1,
                                                   Functions::ConstantFunction<dim, Number>(1.,
                                                                                            dim),
                                                   values,
                                                   mask);
          for (const auto &[i, value] : values)
            prescribed.add_index(i);
        }
    level_constraints.close();
  };

  AffineConstraints<Number> constraints;
  IndexSet                  prescribed;
  level_setup(dof_handler, constraints, prescribed);

  SolverTimings::report_memory = options.device_memory;
  SolverTimings::memory("start");
  setup_part.emplace("setup: fine level operator");
  FineLevel fine_level(dof_handler, constraints, material, prescribed);
  SolverTimings::memory("after the fine level operator");

  setup_part.emplace("setup: p-multigrid");
  std::unique_ptr<PMG>          pmg;
  std::unique_ptr<PMGFineLevel> pmg_fine;
  AffineConstraints<PMGNumber>  pmg_constraints;
  // u and the vectors of the preconditioner in PMGNumber (mixed only)
  PMGVector u_pmg, src_pmg, dst_pmg;
  if (options.pmg)
    {
      const auto pmg_level_setup = [&](const DoFHandler<dim>        &level_dof_handler,
                                       AffineConstraints<PMGNumber> &level_constraints,
                                       IndexSet                     &level_prescribed)
      {
        if constexpr (mixed)
          {
            AffineConstraints<Number> level_constraints_number;
            level_setup(level_dof_handler, level_constraints_number, level_prescribed);
            level_constraints.copy_from(level_constraints_number);
          }
        else
          level_setup(level_dof_handler, level_constraints, level_prescribed);
      };
      pmg_constraints.copy_from(constraints);
      PMGFineLevel *pmg_fine_level = nullptr;
      if constexpr (mixed)
        {
          setup_part.emplace("setup: p-multigrid: fine level in float");
          pmg_fine =
            std::make_unique<PMGFineLevel>(dof_handler, pmg_constraints, pmg_material, prescribed);
          pmg_fine_level = pmg_fine.get();
          for (PMGVector *v : {&u_pmg, &src_pmg, &dst_pmg})
            pmg_fine->initialize_dof_vector(*v);
          setup_part.emplace("setup: p-multigrid");
        }
      else
        pmg_fine_level = &fine_level;
      pmg = std::make_unique<PMG>(*pmg_fine_level,
                                  pmg_constraints,
                                  prescribed,
                                  pmg_material,
                                  material,
                                  pmg_level_setup,
                                  options.smoothing_degree,
                                  options.coarse_tolerance,
                                  options.coarse_solver,
                                  options.pmg_coarsest);
      pmg->set_coarse_timers(options.amg_timers);
      pmg->set_coarse_deterministic(options.amg_deterministic);
      pmg->set_coarse_eigenvalue_iterations(options.amg_eig_iterations);
      pmg->set_coarse_parameters(options.amg_parameters);
      pmg->set_coarse_assembly(options.amg_assembly);
      pmg->report_smoother_eigenvalues    = options.smoother_eigenvalues;
      pmg->smoother_eigenvalue_iterations = options.smoother_eig_iterations;
      pmg->smoothing_range                = options.smoothing_range;
      pcout << "p-multigrid: degrees";
      for (unsigned int l = pmg->n_levels(); l-- > 0;)
        pcout << " " << pmg->degree(l);
      pcout << ", Chebyshev degree " << options.smoothing_degree << ", coarse "
            << (options.coarse_solver == CoarseSolver::cg ?
                  "CG to " + std::to_string(options.coarse_tolerance) :
                options.coarse_solver == CoarseSolver::amg_cg ?
                  "CG + MueLu to " + std::to_string(options.coarse_tolerance) :
                  std::string("MueLu V-cycle"))
            << ", outer "
            << (options.gmres       ? "GMRES" :
                options.flexible_cg ? "FCG" :
                                      "CG")
            << (mixed ? ", levels in float" : "") << ", AMG in "
            << (std::is_same_v<AMGNumber, float> ? "float" : "double")
            << (shared_data         ? ", linearization data in float, shared" :
                linearization_float ? ", linearization data in float" :
                                      "")
            << (options.float_tangent ? ", tangent solve in float" : "") << std::endl;
    }

  SolverTimings::memory("after the p-multigrid setup");
  setup_part.emplace("setup: vectors and masks");
  VectorType u, residual, du, force, free_mask, stretch_direction, u_previous, du_step;
  for (VectorType *v :
       {&u, &residual, &du, &force, &free_mask, &stretch_direction, &u_previous, &du_step})
    fine_level.initialize_dof_vector(*v);

  // stretch_direction: 1 on the DoFs of u_d at the upper bound in direction d;
  // free_mask: 0 on these and the constrained DoFs (the residual rows
  // evaluate_residual_and_linearize() sets to u)
  {
    LinearAlgebra::ReadWriteVector<Number> rw_mask(locally_owned_dofs),
      rw_stretch(locally_owned_dofs);
    for (const auto i : locally_owned_dofs)
      {
        const bool is_prescribed = prescribed.is_element(i);
        rw_mask(i)               = (constraints.is_constrained(i) || is_prescribed) ? 0. : 1.;
        rw_stretch(i)            = is_prescribed ? 1. : 0.;
      }
    free_mask.import_elements(rw_mask, VectorOperation::insert);
    stretch_direction.import_elements(rw_stretch, VectorOperation::insert);
  }

  // H = F - I at a load factor (--deformation-path: at time t)
  const auto macroscopic_gradient = [&](const double load, const double t)
  {
    Tensor<2, dim> H = load * options.gradient;
    if (has_path)
      H += path_deformation(options, t);
    for (unsigned int d = 0; d < dim; ++d)
      H[d][d] += has_path ? -1. : load * stretch[d] / box.side_length(d);
    return H;
  };
  Tensor<2, dim> H; // --periodic: of the current load step, of the material on all levels
  std::string coarse_state_text;
  unsigned int coarse_state_update = 0;
  // experiment (--coarse-from-fine): the stored data of the degree 1 level
  // from grad u of the fine u at its quadrature points, not from the
  // interpolated state
  if (pmg && options.coarse_from_fine)
    {
      if constexpr (degree == 2 && !periodic)
        {
          using CoarseLevel =
            typename TetTangentLevels<PMGNumber, PMGMaterial>::template Operator<1>;
          using Sampler = Portable::TetElasticityOperator<degree,
                                                          PMGNumber,
                                                          PMGMaterial,
                                                          Portable::default_tet_n_q_points<1>>;
          AssertThrow(pmg->n_levels() == 2 && Sampler::n_linearization_components > 0,
                      ExcMessage("--coarse-from-fine needs the levels 2, 1 and stored data."));
          auto *coarse = dynamic_cast<CoarseLevel *>(&pmg->level_operator(0));
          AssertThrow(coarse != nullptr, ExcInternalError());
          const auto sampler =
            std::make_shared<Sampler>(dof_handler,
                                      pmg_constraints,
                                      QGaussSimplex<dim>(2), // of degree 1
                                      pmg_material,
                                      prescribed);
          const auto sampler_residual = std::make_shared<PMGVector>();
          sampler->initialize_dof_vector(*sampler_residual);
          pmg->coarse_linearization =
            [coarse, sampler, sampler_residual](const PMGVector &u_fine, const PMGVector &state)
          {
            sampler->evaluate_residual_and_linearize(*sampler_residual, u_fine);
            coarse->linearize_shared(state, *sampler);
          };
          pcout << "p-multigrid: degree 1 level linearized at the fine deformation gradient"
                << std::endl;
        }
      else
        AssertThrow(false, ExcMessage("--coarse-from-fine: degree 2, not periodic."));
    }
  if (pmg && options.coarse_state_check)
        pmg->coarse_state_monitor = [&](const auto &state_1, const auto &u_fine)
        {
          // J = det(I + H + grad u) of the degree 1 state (one value per cell)
          // and of the fine state (4 points per cell)
          const DoFHandler<dim> &dof_handler_1 = pmg->level_dof_handler(0);
          const auto             to_host       = [&](const DoFHandler<dim> &dh, const auto &v)
          {
            using N = typename std::decay_t<decltype(v)>::value_type;
            LinearAlgebra::distributed::Vector<N, MemorySpace::Host> host(
              dh.locally_owned_dofs(), DoFTools::extract_locally_relevant_dofs(dh), comm);
            LinearAlgebra::ReadWriteVector<N> rw(dh.locally_owned_dofs());
            rw.import_elements(v, VectorOperation::insert);
            host.import_elements(rw, VectorOperation::insert);
            host.update_ghost_values();
            return host;
          };
          const auto                       host_1 = to_host(dof_handler_1, state_1);
          const auto                       host_p = to_host(dof_handler, u_fine);
          const QGaussSimplex<dim>         quadrature_1(1), quadrature_p(2);
          FEValues<dim>                    fe_values_1(mapping,
                                    dof_handler_1.get_fe(),
                                    quadrature_1,
                                    update_gradients);
          FEValues<dim>                    fe_values_p(mapping,
                                    dof_handler.get_fe(),
                                    quadrature_p,
                                    update_gradients | update_JxW_values);
          const FEValuesExtractors::Vector displacement(0);
          using N1 = typename std::decay_t<decltype(state_1)>::value_type;
          using Np = typename std::decay_t<decltype(u_fine)>::value_type;
          std::vector<Tensor<2, dim, N1>> gradients_1(1);
          std::vector<Tensor<2, dim, Np>> gradients_p(quadrature_p.size());
          const auto                      J_of = [&](const auto &gradient)
          {
            Tensor<2, dim> F = H;
            for (unsigned int i = 0; i < dim; ++i)
              {
                F[i][i] += 1.;
                for (unsigned int j = 0; j < dim; ++j)
                  F[i][j] += gradient[i][j];
              }
            return determinant(F);
          };
          // min J1, -max J1, min Jp, -max Jp, -max |J1 - mean Jp|
          std::array<double, 5> extrema{{1e300, 1e300, 1e300, 1e300, 0.}};
          // cells with J1 <= 0, J1 not finite, J1 < 0.5, |J1 - mean Jp| > 0.1
          std::array<double, 4> counts{{0., 0., 0., 0.}};
          // per rank: update, center, J1, mean, min and max of the fine J,
          // diameter, shortest edge, faces at the boundary, their ids
          std::ofstream cells_file;
          const bool list_fine = options.fine_j_cells[0] < options.fine_j_cells[1];
          if (options.coarse_state_cells > 0. || list_fine)
            {
              cells_file.open("coarse_state_cells." +
                                std::to_string(Utilities::MPI::this_mpi_process(comm)) + ".txt",
                              std::ios::app);
              cells_file << std::setprecision(8);
            }
          ++coarse_state_update;
          for (const auto &cell : dof_handler.active_cell_iterators())
            if (cell->is_locally_owned())
              {
                fe_values_1.reinit(cell->as_dof_handler_iterator(dof_handler_1));
                fe_values_1[displacement].get_function_gradients(host_1, gradients_1);
                const double J_1 = J_of(gradients_1[0]);
                fe_values_p.reinit(cell);
                fe_values_p[displacement].get_function_gradients(host_p, gradients_p);
                double mean = 0., volume = 0., min_p = 1e300, max_p = -1e300;
                for (unsigned int q = 0; q < quadrature_p.size(); ++q)
                  {
                    const double J_p = J_of(gradients_p[q]);
                    extrema[2]       = std::min(extrema[2], J_p);
                    extrema[3]       = std::min(extrema[3], -J_p);
                    min_p            = std::min(min_p, J_p);
                    max_p            = std::max(max_p, J_p);
                    mean += J_p * fe_values_p.JxW(q);
                    volume += fe_values_p.JxW(q);
                  }
                mean /= volume;
                if (cells_file.is_open() &&
                    ((options.coarse_state_cells > 0. &&
                      !(std::abs(J_1 - mean) <= options.coarse_state_cells)) ||
                     (list_fine && !(min_p >= options.fine_j_cells[0] &&
                                     max_p <= options.fine_j_cells[1]))))
                  {
                    cells_file << coarse_state_update << ' ' << cell->center() << ' ' << J_1 << ' '
                               << mean << ' ' << min_p << ' ' << max_p << ' ' << cell->diameter()
                               << ' ' << cell->minimum_vertex_distance();
                    unsigned int n_boundary = 0;
                    std::string  ids;
                    for (const unsigned int f : cell->face_indices())
                      if (cell->face(f)->at_boundary())
                        {
                          ++n_boundary;
                          ids += ' ' + std::to_string(cell->face(f)->boundary_id());
                        }
                    cells_file << ' ' << n_boundary << ids << '\n';
                  }
                if (!std::isfinite(J_1))
                  {
                    counts[1] += 1.;
                    continue;
                  }
                extrema[0] = std::min(extrema[0], J_1);
                extrema[1] = std::min(extrema[1], -J_1);
                extrema[4] = std::min(extrema[4], -std::abs(J_1 - mean));
                counts[0] += (J_1 <= 0.);
                counts[2] += (J_1 < 0.5);
                counts[3] += (std::abs(J_1 - mean) > 0.1);
              }
          std::array<double, 5> e;
          std::array<double, 4> c;
          MPI_Allreduce(extrema.data(), e.data(), 5, MPI_DOUBLE, MPI_MIN, comm);
          MPI_Allreduce(counts.data(), c.data(), 4, MPI_DOUBLE, MPI_SUM, comm);
          std::ostringstream text;
          text << std::setprecision(4) << " (degree 1 state: J " << e[0] << " to " << -e[1]
               << ", fine J " << e[2] << " to " << -e[3] << ", max |J1 - mean J| " << -e[4]
               << ", cells J1<=0 " << c[0] << " not finite " << c[1] << " J1<0.5 " << c[2]
               << " |J1 - mean J|>0.1 " << c[3] << ")";
          coarse_state_text = text.str();
          if (c[0] + c[1] > 0.)
            pcout << std::endl << "  degree 1 state inadmissible:" << coarse_state_text << std::endl;
        };
  const auto     set_macroscopic_gradient = [&](const Tensor<2, dim> &new_H)
  {
    if constexpr (periodic)
      {
        H = new_H;
        fine_level.set_macroscopic_gradient(H);
        if (pmg_fine)
          pmg_fine->set_macroscopic_gradient(H);
        if (pmg)
          pmg->set_macroscopic_gradient(H);
      }
    else
      (void)new_H;
  };

  // the stretch at load factor 1, the homogeneous deformation
  // u_d = d_d (x_d - x_min,d) / L_d: 0 on the symmetry faces, d_d on
  // the stretched ones; prescribing it on the faces only puts the whole
  // increment into the first layer of cells (--no-predictor)
  setup_part.emplace("setup: stretch field");
  VectorType stretch_increment;
  fine_level.initialize_dof_vector(stretch_increment);
  // --deformation-path: the fields u_d = x_d - x_min,d, one per direction
  // (--periodic: H has the homogeneous part)
  std::array<VectorType, dim> path_fields;
  if (has_path && !periodic)
    for (unsigned int d = 0; d < dim; ++d)
      {
        LinearAlgebra::distributed::Vector<Number, MemorySpace::Host> host(locally_owned_dofs,
                                                                           locally_relevant_dofs,
                                                                           comm);
        VectorTools::interpolate(mapping,
                                 dof_handler,
                                 VectorFunctionFromTensorFunctionObject<dim, Number>(
                                   [&](const Point<dim> &x)
                                   {
                                     Tensor<1, dim, Number> value;
                                     value[d] = x[d] - box.lower_bound(d);
                                     return value;
                                   }),
                                 host);
        constraints.set_zero(host);
        LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
        rw.import_elements(host, VectorOperation::insert);
        fine_level.initialize_dof_vector(path_fields[d]);
        path_fields[d].import_elements(rw, VectorOperation::insert);
        if (!options.predictor)
          path_fields[d].scale(stretch_direction);
      }
  else if (has_stretch && !periodic)
    {
      Tensor<1, dim> slope;
      for (unsigned int d = 0; d < dim; ++d)
        slope[d] = stretch[d] / box.side_length(d);

      LinearAlgebra::distributed::Vector<Number, MemorySpace::Host> host(locally_owned_dofs,
                                                                         locally_relevant_dofs,
                                                                         comm);
      VectorTools::interpolate(mapping,
                               dof_handler,
                               VectorFunctionFromTensorFunctionObject<dim, Number>(
                                 [&](const Point<dim> &x)
                                 {
                                   Tensor<1, dim, Number> value;
                                   for (unsigned int d = 0; d < dim; ++d)
                                     value[d] = slope[d] * (x[d] - box.lower_bound(d));
                                   return value;
                                 }),
                               host);
      constraints.set_zero(host);
      LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
      rw.import_elements(host, VectorOperation::insert);
      stretch_increment.import_elements(rw, VectorOperation::insert);
      if (!options.predictor)
        stretch_increment.scale(stretch_direction);
    }

  // F = (v, (0, 0, -g)), zero on the constrained DoFs
  setup_part.emplace("setup: body force");
  if (g != 0.)
    {
      LinearAlgebra::distributed::Vector<Number, MemorySpace::Host> force_host(
        locally_owned_dofs, locally_relevant_dofs, comm);
      Vector<Number> body_force(dim);
      body_force[dim - 1] = -g;
      VectorTools::create_right_hand_side(mapping,
                                          dof_handler,
                                          QGaussSimplex<dim>(degree + 1),
                                          Functions::ConstantFunction<dim, Number>(body_force),
                                          force_host,
                                          constraints);
      force_host.compress(VectorOperation::add);
      constraints.set_zero(force_host);
      LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
      rw.import_elements(force_host, VectorOperation::insert);
      force.import_elements(rw, VectorOperation::insert);
    }
  const double force_norm = force.l2_norm();

  // --surface-tension: the operator on the faces, the history of each face
  // (the equilibrium of the kinetics at the start) and the time of the current load step
  std::unique_ptr<Portable::SurfaceTensionOperator<dim, Number>> surface;
  Kokkos::View<Portable::SurfactantState<Number> *, MemorySpace::Default::kokkos_space>
                                             surfactant_states;
  const Portable::WiechertSurfactant<Number> surfactant = [&]()
  {
    Portable::WiechertSurfactant<Number> model;
    for (Number *value :
         {&model.gamma_ref, &model.gamma_eq, &model.gamma_min, &model.m1, &model.m2})
      *value *= options.surfactant_scaling;
    return model;
  }();
  const bool   wiechert       = options.surface_tension == "wiechert";
  double       time           = 0.;
  double       time_step      = options.time_step;
  double       reference_area = 0.;
  const double equilibrium_gamma =
    wiechert ? surfactant.equilibrium_surface_tension() : options.surface_tension_value;
  if (options.surface_tension != "none")
    {
      setup_part.emplace("setup: surface tension");
      surface = std::make_unique<Portable::SurfaceTensionOperator<dim, Number>>(
        mapping, dof_handler, first_id + options.surface_tension_id, degree + 1, &constraints);
      surface->compute_areas(u);
      reference_area    = surface->total_area();
      surfactant_states = decltype(surfactant_states)("surfactant states", surface->n_faces());
      surface->update_states(surfactant_states, surfactant, options.time_step, true);
      pcout << "surface tension: " << options.surface_tension << " on boundary id "
            << options.surface_tension_id << ", " << Utilities::MPI::sum(surface->n_faces(), comm)
            << " faces, area " << reference_area << ", gamma " << equilibrium_gamma
            << " after the equilibration time " << options.equilibration_time << ", time step "
            << options.time_step << ", "
            << (options.surface_tangent ? "consistent tangent" : "dead load");
      if (wiechert && options.surfactant_scaling != 1.)
        pcout << ", surfactant scaled by " << options.surfactant_scaling;
      if (wiechert && options.surfactant_smoothing > 0.)
        pcout << ", isotherm slope blended for |Gamma - 1| < " << options.surfactant_smoothing;
      if (wiechert && options.freeze_branches)
        pcout << ", isotherm branches frozen in a Newton solve";
      pcout << std::endl;
    }

  // experiment (--surface-pmg): the surface tension tangent in the smoothers
  // of the p-levels
  struct PMGSurface
  {
    std::unique_ptr<Portable::SurfaceTensionOperator<dim, PMGNumber>> owned;
    const Portable::SurfaceTensionOperator<dim, PMGNumber>           *op = nullptr;
    IndexSet                                                          prescribed;
    PMGVector                                                         mask, src, dst;

    // mask: 0 on the prescribed DoFs
    void
    prepare(const PMGVector &v)
    {
      if (mask.size() == 0)
        {
          mask.reinit(v, true);
          src.reinit(v, true);
          dst.reinit(v, true);
          const IndexSet                            owned = v.locally_owned_elements();
          LinearAlgebra::ReadWriteVector<PMGNumber> rw(owned);
          for (const auto i : owned)
            rw(i) = prescribed.is_element(i) ? 0. : 1.;
          mask.import_elements(rw, VectorOperation::insert);
        }
    }
  };
  std::vector<std::unique_ptr<PMGSurface>> pmg_surfaces;
  if (options.surface_pmg > 0)
    {
      AssertThrow(surface && pmg && options.surface_tangent,
                  ExcMessage("--surface-pmg needs --surface-tension, --pmg and its tangent"));
      const unsigned int n_levels = pmg->n_levels();
      for (unsigned int l = (options.surface_pmg == 2 ? 0 : n_levels - 1); l < n_levels; ++l)
        {
          auto      &s    = *pmg_surfaces.emplace_back(std::make_unique<PMGSurface>());
          const bool fine = (l + 1 == n_levels);
          if constexpr (!mixed)
            if (fine)
              s.op = surface.get();
          if (s.op == nullptr)
            {
              const DoFHandler<dim> &level_dofs = pmg->level_dof_handler(l);
              s.owned = std::make_unique<Portable::SurfaceTensionOperator<dim, PMGNumber>>(
                mapping,
                level_dofs,
                options.surface_tension_id,
                level_dofs.get_fe().degree + 1,
                &pmg->level_constraints(l));
              s.op = s.owned.get();
            }
          s.prescribed = pmg->level_prescribed(l);
          std::function<void(const PMGVector &)> linearize;
          if (s.owned)
            linearize = [&s, &surface](const PMGVector &u_level)
            { s.owned->linearize_from(*surface, u_level); };
          pmg->set_level_addition(
            l,
            [&s, positive = options.surface_pmg_positive](PMGVector &dst, const PMGVector &src)
            {
              const SolverTimings::Scope timing("CG: preconditioner: surface tension");
              s.prepare(src);
              s.src = src;
              s.src.scale(s.mask);
              s.dst = 0.;
              s.op->vmult_add(s.dst, s.src, positive);
              s.dst.scale(s.mask);
              dst += s.dst;
            },
            linearize,
            options.surface_pmg_diagonal ? std::function<void(PMGVector &)>(
                                             [&s](PMGVector &diagonal)
                                             {
                                               s.prepare(diagonal);
                                               s.dst = 0.;
                                               s.op->add_diagonal(s.dst);
                                               s.dst.scale(s.mask);
                                               diagonal += s.dst;
                                             }) :
                                           std::function<void(PMGVector &)>());
        }
      pcout << "surface tension tangent on " << pmg_surfaces.size() << " of " << n_levels
            << " p-levels (--surface-pmg"
            << (options.surface_pmg_positive ? "=positive, its positive part" : "") << ")"
            << std::endl;
    }

  // experiment (--surface-amg): gamma and dgamma/dS of the fine residual per face
  if (options.surface_amg > 0)
    {
      AssertThrow(surface && pmg && options.surface_tangent,
                  ExcMessage("--surface-amg needs --surface-tension, --pmg and its tangent"));
      pmg->set_coarse_surface_term(
        options.surface_tension_id,
        [&surface](std::vector<std::array<double, 2>> &tension, Tensor<2, dim> &H)
        {
          const auto values =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                surface->linearization_tension_values());
          tension.resize(values.extent(0));
          for (unsigned int f = 0; f < tension.size(); ++f)
            tension[f] = {{double(values(f, 0)), double(values(f, 1))}};
          H = surface->get_macroscopic_gradient();
        },
        options.surface_amg == 2);
      pmg->set_coarse_surface_assembly(options.surface_amg_assembly);
      pcout << "surface tension tangent in the AMG matrix (--surface-amg"
            << (options.surface_amg == 2 ? "=positive" : "") << "), assembly "
            << options.surface_amg_assembly << std::endl;
    }

  pcout << "Newton: " << material_description
        << " tetrahedra, mesh=" << (options.mesh_file.empty() ? "beam" : options.mesh_file)
        << " degree=" << degree << " cells=" << tria.n_global_active_cells()
        << " dofs=" << dof_handler.n_dofs() << " ranks=" << Utilities::MPI::n_mpi_processes(comm)
        << " g=" << g << " stretch=" << stretch;
  if (periodic)
    pcout << " periodic, H=" << macroscopic_gradient(1., 0.);
  pcout << (options.predictor ? "" : " (no predictor)") << " load_steps=" << n_load_steps
        << " first_step=" << options.first_step
        << (options.extrapolate ? " (extrapolated guess)" : "") << " cg_tolerance=" << cg_tolerance
        << " cg_absolute=" << options.cg_absolute << " newton=" << options.newton_relative
        << " (relative), " << options.newton_absolute << " (absolute)" << std::endl;
  if (has_path)
    {
      pcout << "deformation path (t: " << (options.path_is_diagonal ? "diagonal of F" : "F")
            << "):";
      for (unsigned int k = 0; k < options.path_times.size(); ++k)
        {
          pcout << (k > 0 ? ";" : "") << " " << options.path_times[k] << ": ";
          if (options.path_is_diagonal)
            pcout << diagonal(options.path_deformations[k]);
          else
            pcout << options.path_deformations[k];
        }
      pcout << std::endl;
    }

  const PreconditionIdentity identity;

  double       time_residual = 0., time_cg = 0.;
  unsigned int n_newton_total = 0, n_cg_total = 0, n_coarse_total = 0, n_step_cuts = 0,
               n_time_step_halvings = 0;

  // --amg-adaptive: CG iterations per digit of the first solve after the last
  // rebuild of the AMG hierarchy (0: none yet), and whether to rebuild next
  double       amg_reference_rate = 0.;
  bool         amg_rebuild_next   = true;
  unsigned int n_amg_rebuilds     = 0;

  const unsigned int     max_newton    = options.newton_max;
  constexpr unsigned int max_step_cuts = 10;

  // --freeze-branches: the side of Gamma = 1 of each face (-1 below, 1 above),
  // set from Gamma at the areas of the last residual; returns the number of
  // faces that changed
  Kokkos::View<signed char *, MemorySpace::Default::kokkos_space> surfactant_sides(
    "surfactant sides", surface ? surface->n_faces() : 0);
  const auto update_sides = [&]()
  {
    const auto states = Kokkos::create_mirror_view(surfactant_states);
    const auto areas  = Kokkos::create_mirror_view(surface->areas());
    const auto sides  = Kokkos::create_mirror_view(surfactant_sides);
    Kokkos::deep_copy(states, surfactant_states);
    Kokkos::deep_copy(areas, surface->areas());
    Kokkos::deep_copy(sides, surfactant_sides);
    unsigned long long changed = 0;
    for (std::size_t f = 0; f < sides.extent(0); ++f)
      {
        const signed char side =
          surfactant.advance(states(f), areas(f), Number(time_step)).concentration < Number(1.) ? -1 : 1;
        changed += side != sides(f);
        sides(f) = side;
      }
    Kokkos::deep_copy(surfactant_sides, sides);
    return Utilities::MPI::sum(changed, comm);
  };
  const auto branches_frozen = [&]()
  { return options.freeze_branches && wiechert && time >= options.equilibration_time; };

  // gamma while equilibrating (and for --surface-tension=constant after it)
  const auto ramped_gamma = [&]()
  {
    const double teq = options.equilibration_time;
    return equilibrium_gamma * (teq > 0. ? std::min(time / teq, 1.) : 1.);
  };

  // the surface tension at the current time: the history of the faces once
  // equilibrated (wiechert)
  const auto add_surface_tension = [&]()
  {
    const SolverTimings::Scope timing("residual + linearize: surface tension");
    surface->set_macroscopic_gradient(H);
    if (wiechert && time >= options.equilibration_time &&
        (options.surfactant_smoothing > 0. || options.freeze_branches))
      surface->add_residual(residual,
                            u,
                            RegularizedWiechertSurfaceTension<Number>{
                              surfactant,
                              surfactant_states,
                              Number(time_step),
                              Number(options.surfactant_smoothing),
                              options.freeze_branches,
                              surfactant_sides});
    else if (wiechert && time >= options.equilibration_time)
      surface->add_residual(residual,
                            u,
                            Portable::WiechertSurfaceTension<Number>{surfactant,
                                                                     surfactant_states,
                                                                     time_step});
    else
      surface->add_residual(residual, u, Portable::ConstantSurfaceTension<Number>{ramped_gamma()});
  };

  // R(u) - load F on the free DoFs; NaN where J <= 0 (Ogden)
  const auto compute_residual = [&](const double load)
  {
    const SolverTimings::Scope timing("residual + linearize");
    Timer                      timer;
    fine_level.linearize(residual, u);
    if (surface)
      add_surface_tension();
    residual.add(-load, force);
    residual.scale(free_mask);
    const double norm = residual.l2_norm();
    Kokkos::fence();
    time_residual += timer.wall_time();
    return norm;
  };

  // diagnostic (--residual-cells=N): the N cells with the largest
  // (sum of R_i^2 over their DoFs)^(1/2), with their centers and that over |R|;
  // then J of u at 4 points (min, max), the DoF with the largest |R_i| (its
  // component, support point, |R_i| / |R|) and per boundary face its id and
  // the area ratio ||cof(F) N|| at 3 points (min, max)
  const auto print_residual_cells = [&](const double norm)
  {
    using N = typename std::decay_t<decltype(residual)>::value_type;
    const auto to_host = [&](const auto &v)
    {
      LinearAlgebra::distributed::Vector<N, MemorySpace::Host> host(
        dof_handler.locally_owned_dofs(),
        DoFTools::extract_locally_relevant_dofs(dof_handler),
        comm);
      LinearAlgebra::ReadWriteVector<N> rw(dof_handler.locally_owned_dofs());
      rw.import_elements(v, VectorOperation::insert);
      host.import_elements(rw, VectorOperation::insert);
      host.update_ghost_values();
      return host;
    };
    const auto                host_r = to_host(residual);
    const auto                host_u = to_host(u);
    const FiniteElement<dim> &fe     = dof_handler.get_fe();
    std::vector<types::global_dof_index> dofs(fe.n_dofs_per_cell());
    using Cell = typename DoFHandler<dim>::active_cell_iterator;
    std::vector<std::pair<double, Cell>> sums;
    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          cell->get_dof_indices(dofs);
          double sum = 0.;
          for (const auto i : dofs)
            sum += double(host_r(i)) * double(host_r(i));
          sums.emplace_back(sum, cell);
        }
    const auto         larger = [](const auto &a, const auto &b) { return a.first > b.first; };
    const unsigned int n      = std::min<std::size_t>(options.residual_cells, sums.size());
    std::partial_sort(sums.begin(), sums.begin() + n, sums.end(), larger);
    sums.resize(n);

    // sum, center, J min max, DoF: component, point, |R_i|, faces, 4 x (id, a min, a max)
    constexpr unsigned int             n_numbers = 12 + 6 * 4;
    using Row                                    = std::array<double, n_numbers>;
    std::vector<Row>                   rows;
    const QGaussSimplex<dim>           quadrature(2);
    const QGaussSimplex<dim - 1>       face_quadrature(2);
    FEValues<dim>                      fe_values(mapping, fe, quadrature, update_gradients);
    FEFaceValues<dim>                  fe_face_values(mapping,
                                     fe,
                                     face_quadrature,
                                     update_gradients | update_normal_vectors);
    const FEValuesExtractors::Vector   displacement(0);
    std::vector<Tensor<2, dim, N>>     gradients(quadrature.size());
    std::vector<Tensor<2, dim, N>>     face_gradients(face_quadrature.size());
    const auto                         F_of = [&](const auto &gradient)
    {
      Tensor<2, dim> F = H;
      for (unsigned int i = 0; i < dim; ++i)
        {
          F[i][i] += 1.;
          for (unsigned int j = 0; j < dim; ++j)
            F[i][j] += gradient[i][j];
        }
      return F;
    };
    // the faces of the surface tension operator in its order; their history
    // and areas of the last residual
    const bool film = surface && wiechert && time >= options.equilibration_time;
    std::map<std::pair<unsigned int, unsigned int>, unsigned int> surface_faces;
    std::vector<Portable::SurfactantState<Number>>                host_states;
    std::vector<Number>                                           host_areas;
    if (film)
      {
        unsigned int n_surface_faces = 0;
        for (const auto &cell : dof_handler.active_cell_iterators())
          if (cell->is_locally_owned())
            for (const unsigned int f : cell->face_indices())
              if (cell->face(f)->at_boundary() &&
                  cell->face(f)->boundary_id() == first_id + options.surface_tension_id)
                surface_faces[{cell->active_cell_index(), f}] = n_surface_faces++;
        AssertDimension(n_surface_faces, surface->n_faces());
        const auto states = Kokkos::create_mirror_view(surfactant_states);
        Kokkos::deep_copy(states, surfactant_states);
        const auto areas = Kokkos::create_mirror_view(surface->areas());
        Kokkos::deep_copy(areas, surface->areas());
        for (unsigned int i = 0; i < n_surface_faces; ++i)
          {
            host_states.push_back(states(i));
            host_areas.push_back(areas(i));
          }
      }
    for (const auto &[sum, cell] : sums)
      {
        Row row;
        row.fill(0.);
        const Point<dim> center = cell->center();
        row[0]                  = sum;
        for (unsigned int d = 0; d < dim; ++d)
          row[1 + d] = center[d];
        fe_values.reinit(cell);
        fe_values[displacement].get_function_gradients(host_u, gradients);
        row[4] = 1e300;
        row[5] = -1e300;
        for (const auto &gradient : gradients)
          {
            const double J = determinant(F_of(gradient));
            row[4]         = std::min(row[4], J);
            row[5]         = std::max(row[5], J);
          }
        cell->get_dof_indices(dofs);
        unsigned int largest = 0;
        for (unsigned int i = 1; i < dofs.size(); ++i)
          if (std::abs(host_r(dofs[i])) > std::abs(host_r(dofs[largest])))
            largest = i;
        const Point<dim> point =
          mapping.transform_unit_to_real_cell(cell, fe.unit_support_point(largest));
        row[6] = fe.system_to_component_index(largest).first;
        for (unsigned int d = 0; d < dim; ++d)
          row[7 + d] = point[d];
        row[10]              = std::abs(host_r(dofs[largest]));
        unsigned int n_faces = 0;
        for (const unsigned int f : cell->face_indices())
          if (cell->face(f)->at_boundary())
            {
              fe_face_values.reinit(cell, f);
              fe_face_values[displacement].get_function_gradients(host_u, face_gradients);
              double a_min = 1e300, a_max = -1e300;
              for (unsigned int q = 0; q < face_quadrature.size(); ++q)
                {
                  const Tensor<1, dim> image =
                    transpose(adjugate(F_of(face_gradients[q]))) * fe_face_values.normal_vector(q);
                  a_min = std::min(a_min, image.norm());
                  a_max = std::max(a_max, image.norm());
                }
              row[12 + 3 * n_faces] = cell->face(f)->boundary_id();
              row[13 + 3 * n_faces] = a_min;
              row[14 + 3 * n_faces] = a_max;
              // Gamma_n, Gamma_{n+1} and the branch of advance(): 1 A, 2 B, 3 C, 4 D
              const auto face = surface_faces.find({cell->active_cell_index(), f});
              if (film && face != surface_faces.end())
                {
                  const auto  &old  = host_states[face->second];
                  const Number area = host_areas[face->second];
                  const Number next = surfactant.advance(old, area, Number(time_step)).concentration;
                  row[24 + 3 * n_faces] = old.concentration;
                  row[25 + 3 * n_faces] = next;
                  row[26 + 3 * n_faces] =
                    old.concentration < 1. ? (next < 1. ? 1 : 2) :
                                             ((area <= old.area || old.concentration * old.area >= area) ? 3 : 4);
                }
              ++n_faces;
            }
        row[11] = n_faces;
        rows.push_back(row);
      }
    std::vector<Row> all;
    for (const auto &part : Utilities::MPI::all_gather(comm, rows))
      all.insert(all.end(), part.begin(), part.end());
    std::sort(all.begin(), all.end(), [](const Row &a, const Row &b) { return a[0] > b[0]; });
    all.resize(std::min<std::size_t>(options.residual_cells, all.size()));
    pcout << std::setprecision(6);
    for (const Row &c : all)
      {
        pcout << "    residual cell " << c[1] << ' ' << c[2] << ' ' << c[3] << "  "
              << std::sqrt(c[0]) / norm << "  J " << c[4] << ' ' << c[5] << "  dof " << c[6]
              << " at " << c[7] << ' ' << c[8] << ' ' << c[9] << ' ' << c[10] / norm << "  faces";
        for (unsigned int f = 0; f < static_cast<unsigned int>(c[11]); ++f)
          {
            pcout << ' ' << c[12 + 3 * f] << ": " << c[13 + 3 * f] << ' ' << c[14 + 3 * f];
            if (c[26 + 3 * f] > 0.)
              pcout << " Gamma " << std::setprecision(9) << c[24 + 3 * f] << " -> " << c[25 + 3 * f]
                    << " branch " << "ABCD"[static_cast<unsigned int>(c[26 + 3 * f]) - 1]
                    << std::setprecision(6);
          }
        pcout << std::endl;
      }
  };

  // P (row-major) averaged over the box, F (its diagonal, --periodic:
  // row-major), the solid volume reference -> current
  const auto print_macroscopic = [&](const double load)
  {
    auto sums = fine_level.get_operator().integrate_stress(u);
    // + int gamma d||n*||/dF dS0 at the last residual, the converged u
    std::array<double, dim * dim + 2> surface_sums{};
    if (surface)
      {
        surface_sums = surface->integrate_stress();
        for (unsigned int i = 0; i < dim * dim; ++i)
          sums[i] += surface_sums[i];
      }
    double box_volume = 1.;
    for (unsigned int d = 0; d < dim; ++d)
      box_volume *= box.side_length(d);
    const std::streamsize precision = pcout.get_stream().precision();
    pcout << "  macroscopic: load " << std::scientific << std::setprecision(10) << load << " F";
    if (has_path && !periodic)
      pcout << " " << diagonal(path_deformation(options, time));
    else
      {
        const Tensor<2, dim> H = macroscopic_gradient(load, time);
        for (unsigned int d = 0; d < dim; ++d)
          for (unsigned int e = 0; e < dim; ++e)
            if (periodic || d == e)
              pcout << " " << H[d][e] + (d == e ? 1. : 0.);
      }
    pcout << " P";
    for (unsigned int i = 0; i < dim * dim; ++i)
      pcout << " " << sums[i] / box_volume;
    pcout << " solid volume " << sums[dim * dim] << " -> " << sums[dim * dim + 1];
    if (surface)
      pcout << " alveolar area " << reference_area << " -> " << surface_sums[dim * dim + 1]
            << " mean gamma " << surface_sums[dim * dim] / surface_sums[dim * dim + 1];
    pcout << std::defaultfloat << std::setprecision(precision) << std::endl;
  };

  // load factors 1/n, ..., 1; --first-step=f < 1 puts f/n in front (as the
  // quasi-static driver of ExaDG with f = 0.01)
  std::vector<double> loads;
  if (options.first_step < 1.)
    loads.push_back(options.first_step / n_load_steps);
  for (unsigned int step = 1; step <= n_load_steps; ++step)
    loads.push_back(static_cast<double>(step) / n_load_steps);
  // --hold-steps: lambda = 1 while the time goes on
  for (unsigned int step = 0; step < options.hold_steps; ++step)
    loads.push_back(1.);
  // --deformation-path: steps at k dt up to the last waypoint, no body force
  if (has_path)
    loads.assign(static_cast<unsigned int>(
                   std::ceil(options.path_times.back() / options.time_step - 1e-9)),
                 1.);
  Tensor<2, dim> path_applied = unit_symmetric_tensor<dim>(); // F in u
  Tensor<2, dim> path_last_increment;                         // dF of the last step (--extrapolate)

  // per load step, for the table at the end: the counters and times at its
  // start, closed at the start of the next step and after the last one
  struct StepRecord
  {
    double       load;
    unsigned int n_newton, n_cg, n_amg;
    double       time_solve, time_total;
  };
  std::vector<StepRecord> step_records;
  StepRecord              step_start{};
  const auto              step_counters = [&](const double load)
  {
    return StepRecord{load,
                      n_newton_total,
                      n_cg_total,
                      n_amg_rebuilds,
                      time_residual + time_cg,
                      total_timer.wall_time()};
  };
  const auto close_step = [&]()
  {
    const StepRecord now = step_counters(step_start.load);
    step_records.push_back({step_start.load,
                            now.n_newton - step_start.n_newton,
                            now.n_cg - step_start.n_cg,
                            now.n_amg - step_start.n_amg,
                            now.time_solve - step_start.time_solve,
                            now.time_total - step_start.time_total});
  };

  // after a converged step: the history of the faces from their areas in the
  // last residual (wiechert), and gamma, Gamma and the area
  const auto update_surface_tension = [&]()
  {
    const bool equilibrating = time < options.equilibration_time;
    // the film starts at the equilibration time (as ExaDG): the state is reset there too
    const bool reset = time <= options.equilibration_time + 1e-6 * time_step;
    pcout << "  surface tension: t = " << time;
    if (wiechert)
      {
        surface->update_states(surfactant_states, surfactant, time_step, reset);
        const auto summary = surface->summary(surfactant_states, surfactant);
        if (equilibrating)
          pcout << ", gamma " << ramped_gamma() << " (equilibrating)";
        else
          pcout << ", gamma " << summary.gamma_min << " ... " << summary.gamma_max << ", Gamma "
                << summary.concentration_min << " ... " << summary.concentration_max;
        pcout << ", area " << summary.area / reference_area << " S0" << std::endl;
      }
    else
      pcout << ", gamma " << ramped_gamma() << ", area " << surface->total_area() / reference_area
            << " S0" << std::endl;
  };
  double last_reference_norm = 0.;
  // the masked vectors of the surface tangent
  VectorType surface_src, surface_dst;
  if (surface && options.surface_tangent)
    {
      surface_src.reinit(free_mask);
      surface_dst.reinit(free_mask);
    }

  // --periodic: H X + w
  const auto u_on_host = [&](const double load)
  {
    return displacement_on_host(dof_handler,
                                mapping,
                                constraints,
                                u,
                                periodic,
                                macroscopic_gradient(load, time),
                                box.get_boundary_points().first);
  };
  SolutionWriter<dim, Number> writer(dof_handler, mapping);
  if (options.output)
    writer.write(u_on_host(0.), 0, 0.);

  setup_part.reset();
  setup_timing.reset();
  SolverTimings::memory("end of the setup");
  time_setup = total_timer.wall_time();
  // diagnostic (--restart-write=N, --restart-read=N): the state after step N
  // in restart.<rank>.bin, for a run with the same mesh, ranks and options
  // --restart-every=N: restart-<step>.<rank>.bin after each N-th step,
  // read by --restart-read=<step> before restart.<rank>.bin
  const std::string restart_rank = std::to_string(Utilities::MPI::this_mpi_process(comm)) + ".bin";
  const auto        step_restart_file = [&](const unsigned int step)
  { return "restart-" + std::to_string(step) + "." + restart_rank; };
  std::string restart_file = "restart." + restart_rank;
  if (options.restart_read > 0)
    {
      // the same choice on all ranks
      const bool found = std::ifstream(step_restart_file(options.restart_read)).good();
      if (Utilities::MPI::min(found ? 1 : 0, comm) == 1)
        restart_file = step_restart_file(options.restart_read);
    }
  const auto restart_scalars = [&](double load_applied, double load_last_increment)
  {
    std::vector<double> d;
    for (unsigned int i = 0; i < dim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        {
          d.push_back(path_applied[i][j]);
          d.push_back(path_last_increment[i][j]);
        }
    d.insert(d.end(), {load_applied, load_last_increment, last_reference_norm});
    return d;
  };
  const auto write_restart =
    [&](const unsigned int step,
        const double       load_applied,
        const double       load_last_increment,
        const std::string &restart_file)
  {
    std::ofstream out(restart_file, std::ios::binary);
    const auto    put = [&](const auto *data, const std::size_t n)
    {
      out.write(reinterpret_cast<const char *>(data), n * sizeof(*data));
    };
    const std::uint64_t header[3] = {step,
                                     locally_owned_dofs.n_elements(),
                                     surface ? surface->n_faces() : 0};
    put(header, 3);
    const auto scalars = restart_scalars(load_applied, load_last_increment);
    put(scalars.data(), scalars.size());
    for (const VectorType *v : {&u, &du_step})
      {
        LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
        rw.import_elements(*v, VectorOperation::insert);
        std::vector<Number> values;
        for (const auto i : locally_owned_dofs)
          values.push_back(rw(i));
        put(values.data(), values.size());
      }
    if (header[2] > 0)
      {
        const auto host = Kokkos::create_mirror_view(surfactant_states);
        Kokkos::deep_copy(host, surfactant_states);
        put(host.data(), host.extent(0));
      }
    AssertThrow(out.good(), ExcMessage("cannot write " + restart_file));
  };
  double restart_load_applied = 0., restart_load_last_increment = 0.;
  if (options.restart_read > 0)
    {
      std::ifstream in(restart_file, std::ios::binary);
      AssertThrow(in.good(), ExcMessage("cannot read " + restart_file));
      const auto get = [&](auto *data, const std::size_t n)
      {
        in.read(reinterpret_cast<char *>(data), n * sizeof(*data));
      };
      std::uint64_t header[3];
      get(header, 3);
      AssertThrow(header[0] == options.restart_read &&
                    header[1] == locally_owned_dofs.n_elements() &&
                    header[2] == (surface ? surface->n_faces() : 0),
                  ExcMessage(restart_file + " is of another step, partition or surface"));
      auto scalars = restart_scalars(0., 0.);
      get(scalars.data(), scalars.size());
      unsigned int k = 0;
      for (unsigned int i = 0; i < dim; ++i)
        for (unsigned int j = 0; j < dim; ++j)
          {
            path_applied[i][j]        = scalars[k++];
            path_last_increment[i][j] = scalars[k++];
          }
      restart_load_applied        = scalars[k++];
      restart_load_last_increment = scalars[k++];
      last_reference_norm         = scalars[k++];
      for (VectorType *v : {&u, &du_step})
        {
          std::vector<Number> values(locally_owned_dofs.n_elements());
          get(values.data(), values.size());
          LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
          std::size_t                            n = 0;
          for (const auto i : locally_owned_dofs)
            rw(i) = values[n++];
          v->import_elements(rw, VectorOperation::insert);
        }
      if (header[2] > 0)
        {
          const auto host = Kokkos::create_mirror_view(surfactant_states);
          get(host.data(), host.extent(0));
          Kokkos::deep_copy(surfactant_states, host);
        }
      AssertThrow(in.good(), ExcMessage(restart_file + " is too short"));
      pcout << "restart: the state after load step " << options.restart_read << ", |u| "
            << std::setprecision(12) << u.l2_norm() << std::setprecision(6) << std::endl;
    }

  // experiment (--output-only, with --restart-read=N): no solve; u of the
  // restart state and, with the surfactant film, Gamma and gamma at the nodes
  // of the film faces (mean over the adjacent faces, zero elsewhere), on the
  // cells in film_<N>.pvtu and on the film faces alone in surface_<N>.pvtu
  if (options.output_only)
    {
      AssertThrow(options.restart_read > 0, ExcMessage("--output-only needs --restart-read=N"));
      using HostVector = LinearAlgebra::distributed::Vector<Number, MemorySpace::Host>;
      const FE_SimplexP<dim> film_fe(degree);
      DoFHandler<dim>        film_dof_handler(tria);
      film_dof_handler.distribute_dofs(film_fe);
      HostVector concentration(film_dof_handler.locally_owned_dofs(),
                               DoFTools::extract_locally_relevant_dofs(film_dof_handler),
                               comm);
      HostVector tension(concentration), count(concentration);
      if (surface && wiechert)
        {
          const auto states = Kokkos::create_mirror_view(surfactant_states);
          Kokkos::deep_copy(states, surfactant_states);
          std::vector<types::global_dof_index> face_dofs(film_fe.n_dofs_per_face());
          unsigned int                         n = 0;
          // the faces in the order of the surface tension operator
          for (const auto &cell : film_dof_handler.active_cell_iterators())
            if (cell->is_locally_owned())
              for (const unsigned int f : cell->face_indices())
                if (cell->face(f)->at_boundary() &&
                    cell->face(f)->boundary_id() == first_id + options.surface_tension_id)
                  {
                    const Number Gamma = states(n++).concentration;
                    cell->face(f)->get_dof_indices(face_dofs);
                    for (const auto i : face_dofs)
                      {
                        concentration(i) += Gamma;
                        tension(i) += surfactant.surface_tension(Gamma);
                        count(i) += Number(1.);
                      }
                  }
          AssertDimension(n, surface->n_faces());
        }
      for (HostVector *v : {&concentration, &tension, &count})
        v->compress(VectorOperation::add);
      for (unsigned int i = 0; i < count.locally_owned_size(); ++i)
        for (HostVector *v : {&concentration, &tension})
          if (count.local_element(i) > Number(0.))
            v->local_element(i) /= count.local_element(i);
      concentration.update_ghost_values();
      tension.update_ghost_values();

      const auto            u_host = u_on_host(restart_load_applied);
      DataOut<dim>          data_out;
      DataOutBase::VtkFlags flags;
      flags.write_higher_order_cells = true;
      data_out.set_flags(flags);
      data_out.add_data_vector(dof_handler,
                               u_host,
                               std::vector<std::string>(dim, "u"),
                               std::vector<DataComponentInterpretation::DataComponentInterpretation>(
                                 dim, DataComponentInterpretation::component_is_part_of_vector));
      data_out.add_data_vector(film_dof_handler, concentration, "Gamma");
      data_out.add_data_vector(film_dof_handler, tension, "gamma");
      data_out.build_patches(mapping, degree, DataOut<dim>::curved_inner_cells);
      data_out.write_vtu_with_pvtu_record("./", "film", options.restart_read, comm, 2);
      if (surface)
        {
          // the faces of the surface tension operator only
          struct FilmFaces : DataOutFaces<dim>
          {
            types::boundary_id id;
            using Face = typename DataOutFaces<dim>::FaceDescriptor;
            Face
            skip(Face face)
            {
              while (face.first.state() == IteratorState::valid &&
                     face.first->face(face.second)->boundary_id() != id)
                face = DataOutFaces<dim>::next_face(face);
              return face;
            }
            Face
            first_face() override
            {
              return skip(DataOutFaces<dim>::first_face());
            }
            Face
            next_face(const Face &face) override
            {
              return skip(DataOutFaces<dim>::next_face(face));
            }
          } faces;
          faces.id = first_id + options.surface_tension_id;
          faces.set_flags(flags);
          faces.add_data_vector(dof_handler,
                                u_host,
                                std::vector<std::string>(dim, "u"),
                                std::vector<DataComponentInterpretation::DataComponentInterpretation>(
                                  dim, DataComponentInterpretation::component_is_part_of_vector));
          faces.add_data_vector(film_dof_handler, concentration, "Gamma");
          faces.add_data_vector(film_dof_handler, tension, "gamma");
          faces.build_patches(mapping, degree);
          faces.write_vtu_with_pvtu_record("./", "surface", options.restart_read, comm, 2);
        }
      const double n_film_nodes = count.l1_norm() > 0. ? [&]() {
        double n = 0.;
        for (unsigned int i = 0; i < count.locally_owned_size(); ++i)
          n += count.local_element(i) > Number(0.);
        return Utilities::MPI::sum(n, comm);
      }() : 0.;
      pcout << "output only: film_" << options.restart_read << ".pvtu, |u| " << std::setprecision(12)
            << u.l2_norm() << std::setprecision(6) << ", film nodes " << n_film_nodes << std::endl;
      return 0;
    }

  // diagnostic (--patch=x,y,z,r): the cells with centers within r in
  // patch<k>.<n>.<rank>.vtk with u, R and the free DoFs at the nodes, J per cell
  unsigned int n_patch_outputs = 0;
  const auto   write_patches   = [&](const std::string &what)
  {
    if (options.patches.empty())
      return;
    const auto to_host = [&](const VectorType &v)
    {
      LinearAlgebra::distributed::Vector<Number, MemorySpace::Host> host(
        locally_owned_dofs, DoFTools::extract_locally_relevant_dofs(dof_handler), comm);
      LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
      rw.import_elements(v, VectorOperation::insert);
      host.import_elements(rw, VectorOperation::insert);
      host.update_ghost_values();
      return host;
    };
    const auto                host_u = to_host(u), host_r = to_host(residual),
               host_free             = to_host(free_mask);
    const FiniteElement<dim> &fe     = dof_handler.get_fe();
    const unsigned int        n_nodes = fe.n_dofs_per_cell() / dim;
    AssertThrow(n_nodes == 4 || n_nodes == 10, ExcMessage("--patch: degree 1 or 2"));
    const QGaussSimplex<dim>             quadrature(2);
    FEValues<dim>                        fe_values(mapping, fe, quadrature, update_gradients);
    const FEValuesExtractors::Vector     displacement(0);
    std::vector<Tensor<2, dim, Number>>  gradients(quadrature.size());
    std::vector<types::global_dof_index> dofs(fe.n_dofs_per_cell());
    for (unsigned int k = 0; k < options.patches.size(); ++k)
      {
        const auto      &patch = options.patches[k];
        const Point<dim> center(patch[0], patch[1], patch[2]);
        std::ostringstream points, fields[3], cell_j;
        unsigned int       n_cells = 0;
        for (const auto &cell : dof_handler.active_cell_iterators())
          if (cell->is_locally_owned() && cell->center().distance(center) < patch[3])
            {
              cell->get_dof_indices(dofs);
              std::vector<std::array<double, 3 * dim>> node(n_nodes);
              std::vector<Point<dim>>                  position(n_nodes);
              for (unsigned int i = 0; i < dofs.size(); ++i)
                {
                  const auto [c, n] = fe.system_to_component_index(i);
                  position[n] = mapping.transform_unit_to_real_cell(cell, fe.unit_support_point(i));
                  node[n][c]           = host_u(dofs[i]);
                  node[n][dim + c]     = host_r(dofs[i]);
                  node[n][2 * dim + c] = host_free(dofs[i]);
                }
              for (unsigned int n = 0; n < n_nodes; ++n)
                {
                  points << position[n] << '\n';
                  for (unsigned int f = 0; f < 3; ++f)
                    fields[f] << node[n][f * dim] << ' ' << node[n][f * dim + 1] << ' '
                              << node[n][f * dim + 2] << '\n';
                }
              fe_values.reinit(cell);
              fe_values[displacement].get_function_gradients(host_u, gradients);
              double j_min = 1e300, j_max = -1e300;
              for (const auto &gradient : gradients)
                {
                  Tensor<2, dim> F = H;
                  for (unsigned int i = 0; i < dim; ++i)
                    {
                      F[i][i] += 1.;
                      for (unsigned int j = 0; j < dim; ++j)
                        F[i][j] += gradient[i][j];
                    }
                  j_min = std::min(j_min, determinant(F));
                  j_max = std::max(j_max, determinant(F));
                }
              cell_j << j_min << ' ' << j_max << '\n';
              ++n_cells;
            }
        if (n_cells == 0)
          continue;
        std::ofstream out("patch" + std::to_string(k) + "." + std::to_string(n_patch_outputs) +
                          "." + std::to_string(Utilities::MPI::this_mpi_process(comm)) + ".vtk");
        out << "# vtk DataFile Version 3.0\n" << what << "\nASCII\nDATASET UNSTRUCTURED_GRID\n"
            << "POINTS " << n_cells * n_nodes << " double\n" << points.str() << "CELLS " << n_cells
            << ' ' << n_cells * (n_nodes + 1) << '\n';
        for (unsigned int c = 0; c < n_cells; ++c)
          {
            out << n_nodes;
            for (unsigned int n = 0; n < n_nodes; ++n)
              out << ' ' << c * n_nodes + n;
            out << '\n';
          }
        out << "CELL_TYPES " << n_cells << '\n';
        for (unsigned int c = 0; c < n_cells; ++c)
          out << (n_nodes == 4 ? 10 : 24) << '\n';
        out << "POINT_DATA " << n_cells * n_nodes << '\n';
        const char *names[3] = {"u", "residual", "free"};
        for (unsigned int f = 0; f < 3; ++f)
          out << "VECTORS " << names[f] << " double\n" << fields[f].str();
        out << "CELL_DATA " << n_cells << "\nSCALARS J double 2\nLOOKUP_TABLE default\n"
            << cell_j.str();
      }
    pcout << "    patch output " << n_patch_outputs << ": " << what << std::endl;
    ++n_patch_outputs;
  };

  // the substeps of the current step and the one in work
  unsigned int   n_substeps = 1, substep = 0;
  bool           retry = false;
  Tensor<2, dim> path_applied_before;
  // load factor in u and its last increment
  double load_applied = restart_load_applied, load_last_increment = restart_load_last_increment;
  for (unsigned int step = options.restart_read + 1; step <= loads.size(); ++step)
    {
      // the load factor of a substep: linear over the step
      const double load_start = (step > 1) ? loads[step - 2] : 0.;
      const double load =
        (substep + 1 == n_substeps) ?
          loads[step - 1] :
          load_start + (loads[step - 1] - load_start) * (substep + 1) / n_substeps;
      if (step > options.restart_read + 1 && substep == 0 && !retry)
        close_step();
      time_step = options.time_step / n_substeps;
      time      = (substep + 1 == n_substeps) ?
                    step * options.time_step :
                    (step - 1) * options.time_step + (substep + 1) * time_step;
      if (substep == 0 && !retry)
        step_start = step_counters(has_path ? time : load);
      pcout << (n_substeps > 1 ? "  substep " + std::to_string(substep + 1) + " of " +
                                   std::to_string(n_substeps) + " of " :
                                 std::string())
            << "load step " << step;
      if (has_path && options.path_is_diagonal)
        pcout << ", F = diag(" << diagonal(path_deformation(options, time)) << ")";
      else if (has_path)
        pcout << ", F = (" << path_deformation(options, time) << ")";
      else
        pcout << ", lambda = " << load;
      if (surface)
        pcout << ", t = " << time;
      pcout << std::endl;

      // initial guess: the homogeneous deformation of the load increment, or
      // (--extrapolate, from the second step on) the last displacement
      // increment scaled by the ratio of the load increments; both give the
      // prescribed DoFs their new values
      const double load_increment = load - load_applied;
      set_macroscopic_gradient(macroscopic_gradient(load, time));
      const double last_increment = retry ? 0. : load_last_increment;
      if (has_path)
        {
          // the homogeneous deformation of dF = F(t) - F(t_prev);
          // --extrapolate: plus r (u_n - u_{n-1}), the homogeneous part then
          // only for dF - r dF_old
          const Tensor<2, dim> F  = path_deformation(options, time);
          const Tensor<2, dim> dF = F - path_applied;
          // no extrapolation in a repeated step or over a last increment of
          // round-off size
          double r = (options.extrapolate && !retry && path_last_increment.norm_square() > 0.) ?
                       scalar_product(dF, path_last_increment) / path_last_increment.norm_square() :
                       0.;
          if (!(std::abs(r) <= 100.))
            r = 0.;
          path_applied_before = path_applied;
          if (r != 0.)
            {
              du_step.sadd(-1., 1., u); // u_n - u_{n-1}
              u_previous = u;
              u.add(r, du_step);
            }
          else
            u_previous = u;
          if (!periodic)
            for (unsigned int d = 0; d < dim; ++d)
              u.add(dF[d][d] - r * path_last_increment[d][d], path_fields[d]);
          // experiment (--predictor-check): the guess without r (u_n - u_{n-1})
          // if its |R| is smaller (the last increment had a film face that
          // changed its branch: repeating it leaves the range of Newton)
          if (options.predictor_check && r != 0.)
            {
              const double extrapolated = compute_residual(load);
              u.add(-r, du_step);
              if (!periodic)
                for (unsigned int d = 0; d < dim; ++d)
                  u.add(r * path_last_increment[d][d], path_fields[d]);
              const double plain = compute_residual(load);
              if (std::isfinite(extrapolated) && !(plain < extrapolated))
                {
                  u.add(r, du_step);
                  if (!periodic)
                    for (unsigned int d = 0; d < dim; ++d)
                      u.add(-r * path_last_increment[d][d], path_fields[d]);
                }
              else
                pcout << "  guess without extrapolation: |R| = " << std::scientific
                      << std::setprecision(3) << plain << " (extrapolated " << extrapolated << ")"
                      << std::defaultfloat << std::endl;
            }
          path_applied        = F;
          path_last_increment = dF;
        }
      else if (options.extrapolate && step > 1 && load_increment > 0. && last_increment > 0.)
        {
          du_step.sadd(-1., 1., u); // u_n - u_{n-1}
          u_previous = u;
          u.add(load_increment / last_increment, du_step);
        }
      else
        {
          u_previous = u;
          u.add(load_increment, stretch_increment);
        }
      du_step             = u_previous;
      load_applied        = load;
      load_last_increment = load_increment;
      // the tolerance of the small first step is that of a regular step: its
      // own would be below round-off
      const double step_scale     = load_increment > 0. ? (1. / n_load_steps) / load_increment : 1.;
      double       reference_norm = step_scale * load * force_norm;

      double residual_norm = compute_residual(load);
      // a failed step is repeated with half the time step (load increment)
      const bool can_halve = n_substeps < (1u << std::min(options.time_step_halvings, 30u));
      bool       failed    = !std::isfinite(residual_norm);
      AssertThrow(!failed || can_halve,
                  ExcMessage("J <= 0 at the start of load step " + std::to_string(step) +
                             ": more load steps needed"));
      if (has_stretch)
        reference_norm = std::max(reference_norm, step_scale * residual_norm);
      // a hold step (--hold-steps): the tolerance of the last load step
      if (load_increment == 0. && step > 1)
        reference_norm = last_reference_norm;
      // --deformation-path: the first nonzero |R_0|, fixed
      if (has_path)
        reference_norm = (last_reference_norm > 0.) ? last_reference_norm : residual_norm;
      if (!failed)
        last_reference_norm = reference_norm;

      double       previous_norm = 0.;
      bool         converged     = false;
      unsigned int it            = 0;
      // |R| of the iterations of this step
      std::vector<double> residual_norms;
      // --hybrid-damping: this step is damped from here on
      bool hybrid_damped = false;
      // --freeze-branches: the sides at the first guess; after convergence
      // the sides are updated and the solve goes on until none changes
      // (at most 10 times); the |R| tests start again at pass_start
      unsigned int branch_passes = 0;
      std::size_t  pass_start    = 0;
      if (branches_frozen() && !failed)
        {
          update_sides();
          residual_norm = compute_residual(load);
          failed        = !std::isfinite(residual_norm);
        }
      for (; it <= max_newton && !failed; ++it)
        {
          if (options.residual_cells > 0)
            print_residual_cells(residual_norm);
          pcout << "  it " << std::setw(2) << it << "  |R| = " << std::scientific
                << std::setprecision(3) << residual_norm;
          if (it > 0)
            pcout << "  |R|/|R_prev|^2 = " << residual_norm / (previous_norm * previous_norm);
          pcout << std::defaultfloat;

          const double newton_target =
            std::max(options.newton_relative * reference_norm, options.newton_absolute);
          if (residual_norm <= newton_target)
            {
              pcout << std::endl;
              if (branches_frozen() && branch_passes < 10)
                {
                  const auto changed = update_sides();
                  if (changed > 0)
                    {
                      ++branch_passes;
                      residual_norm = compute_residual(load);
                      pcout << "        branches: " << changed << " faces change side, |R| = "
                            << std::scientific << std::setprecision(3) << residual_norm
                            << std::defaultfloat << std::endl;
                      residual_norms.push_back(residual_norm);
                      previous_norm = residual_norm;
                      pass_start    = it + 1;
                      hybrid_damped = false;
                      continue;
                    }
                }
              converged = true;
              break;
            }
          // damped steps that gain less than 5 % in 5 iterations: the step
          // fails at once (a nearly singular tangent, steps of 1/64 only)
          residual_norms.push_back(residual_norm);
          // experiment (--accept-cycle=f): |R| within f of the target and no
          // gain in 3 iterations (the jump of the film kinetics at Gamma = 1,
          // of the size k2 dt): converged
          if (options.accept_cycle > 0. && it >= pass_start + 5 &&
              residual_norm <= options.accept_cycle * newton_target &&
              *std::min_element(residual_norms.end() - 3, residual_norms.end()) >
                0.7 * *std::min_element(residual_norms.end() - 6, residual_norms.end() - 3))
            {
              pcout << std::endl
                    << "        |R| stalls within " << options.accept_cycle
                    << " of the target: accepted" << std::endl;
              converged = true;
              break;
            }
          if (options.damping && can_halve && it >= pass_start + 5 &&
              residual_norm > 0.95 * residual_norms[it - 5])
            {
              pcout << std::endl << "  Newton stagnates" << std::endl;
              failed = true;
              break;
            }

          residual *= -1.;
          // no more accuracy than Newton's stopping criterion needs; a damped
          // step has to reduce |R|: --cg-abs not above 0.1 of the target
          const double  cg_absolute = options.damping ?
                                        std::min(options.cg_absolute, 0.1 * newton_target) :
                                        options.cg_absolute;
          SolverControl control(
            options.cg_max,
            std::max({cg_tolerance * residual_norm, cg_absolute, 0.1 * newton_target}));
          // a solve that reaches --cg-max fails the step
          const auto attempt = [&](const auto &solve_call)
          {
            try
              {
                solve_call();
              }
            catch (const SolverControl::NoConvergence &)
              {
                if (!can_halve)
                  throw;
                failed = true;
              }
          };
          SolverCG<VectorType>         cg(control);
          SolverFlexibleCG<VectorType> fcg(control);
          SolverGMRES<VectorType>      gmres(
            control, typename SolverGMRES<VectorType>::AdditionalData(options.gmres_basis, true));
          SolverBase<VectorType> &solver =
            options.gmres                ? static_cast<SolverBase<VectorType> &>(gmres) :
            (pmg && options.flexible_cg) ? static_cast<SolverBase<VectorType> &>(fcg) :
                                           cg;
          if (cg_monitor > 0)
            solver.connect(
              [&](const unsigned int i, const double r, const VectorType &)
              {
                if (i % cg_monitor == 0)
                  pcout << std::endl
                        << "      CG " << std::setw(6) << i << "  |r| = " << std::scientific
                        << std::setprecision(3) << r << "  |r|/|r_0| = " << r / residual_norm
                        << std::defaultfloat;
                return SolverControl::success;
              });
          du = 0.;
          Timer timer;
          // the fine tangent as CG applies it, timed; + the surface tension
          // on the free DoFs
          struct TimedTangent
          {
            const FineLevel                                     &tangent;
            const Portable::SurfaceTensionOperator<dim, Number> *surface;
            const VectorType                                    &free_mask;
            VectorType                                          &surface_src, &surface_dst;

            void
            vmult(VectorType &dst, const VectorType &src) const
            {
              {
                const SolverTimings::Scope timing("CG: tangent, fine level");
                tangent.vmult(dst, src);
              }
              if (surface != nullptr)
                {
                  const SolverTimings::Scope timing("CG: tangent, surface tension");
                  surface_src = src;
                  surface_src.scale(free_mask);
                  surface_dst = 0.;
                  surface->vmult_add(surface_dst, surface_src);
                  surface_dst.scale(free_mask);
                  dst += surface_dst;
                }
            }
          };
          const TimedTangent timed_tangent{fine_level,
                                           (surface && options.surface_tangent) ? surface.get() :
                                                                                  nullptr,
                                           free_mask,
                                           surface_src,
                                           surface_dst};
          bool               rebuild_amg = false;
          if (pmg)
            {
              rebuild_amg =
                options.amg_adaptive > 0. ? amg_rebuild_next : (it % options.amg_every == 0);
              {
                const SolverTimings::Scope timing("update");
                if constexpr (mixed)
                  {
                    if constexpr (shared_data)
                      {
                        const SolverTimings::Scope timing(
                          "update: fine level in float, state + shared data");
                        convert_vector(u_pmg, u);
                        pmg_fine->linearize_shared(u_pmg, fine_level.get_operator());
                      }
                    else
                      {
                        const SolverTimings::Scope timing(
                          "update: fine level in float, state + linearize");
                        convert_vector(u_pmg, u);
                        pmg_fine->linearize(u_pmg);
                      }
                    pmg->update(u_pmg, rebuild_amg);
                  }
                else
                  pmg->update(u, rebuild_amg);
              }
              if (options.coarse_matrix_check && rebuild_amg)
                pcout << "  AMG matrix against the level 0 operator: relative difference "
                      << pmg->coarse_matrix_difference() << std::endl;
              if (n_cg_total == 0)
                SolverTimings::memory("after the first update of the preconditioner");
              if (rebuild_amg)
                {
                  amg_reference_rate = 0.;
                  amg_rebuild_next   = false;
                  ++n_amg_rebuilds;
                }
              pmg->n_coarse_iterations = 0;
              // the V-cycle in PMGNumber, the outer solver in Number
              struct MixedPreconditioner
              {
                const PMG &pmg;
                PMGVector &src, &dst;

                void
                vmult(VectorType &out, const VectorType &in) const
                {
                  {
                    const SolverTimings::Scope timing("CG: preconditioner: conversion");
                    convert_vector(src, in);
                  }
                  pmg.vmult(dst, src);
                  const SolverTimings::Scope timing("CG: preconditioner: conversion");
                  convert_vector(out, dst);
                }
              };
              const auto solve = [&](const auto &preconditioner)
              {
                if (options.gmres)
                  gmres.solve(timed_tangent, du, residual, preconditioner);
                else if (options.flexible_cg)
                  fcg.solve(timed_tangent, du, residual, preconditioner);
                else
                  cg.solve(timed_tangent, du, residual, preconditioner);
              };
              // --tangent=float: the outer CG in float on the float fine level
              const auto solve_float = [&]()
              {
                AssertThrow(!options.gmres, ExcMessage("--tangent=float: no --outer=gmres"));
                AssertThrow(timed_tangent.surface == nullptr,
                            ExcMessage("--tangent=float: no surface tension tangent"));
                struct TimedFloatTangent
                {
                  const PMGFineLevel &tangent;

                  void
                  vmult(PMGVector &dst, const PMGVector &src) const
                  {
                    const SolverTimings::Scope timing("CG: tangent, fine level");
                    tangent.vmult(dst, src);
                  }
                };
                {
                  const SolverTimings::Scope timing("CG: float tangent: conversion");
                  convert_vector(src_pmg, residual);
                }
                dst_pmg = 0.;
                SolverCG<PMGVector>         cg_float(control);
                SolverFlexibleCG<PMGVector> fcg_float(control);
                if (options.flexible_cg)
                  fcg_float.solve(TimedFloatTangent{*pmg_fine}, dst_pmg, src_pmg, *pmg);
                else
                  cg_float.solve(TimedFloatTangent{*pmg_fine}, dst_pmg, src_pmg, *pmg);
                const SolverTimings::Scope timing("CG: float tangent: conversion");
                convert_vector(du, dst_pmg);
              };
              const SolverTimings::Scope timing("CG");
              if constexpr (mixed)
                {
                  if (options.float_tangent)
                    attempt(solve_float);
                  else
                    attempt([&]() { solve(MixedPreconditioner{*pmg, src_pmg, dst_pmg}); });
                }
              else
                attempt([&]() { solve(*pmg); });
            }
          else
            {
              const SolverTimings::Scope timing("CG");
              if (options.gmres)
                attempt([&]() { gmres.solve(timed_tangent, du, residual, identity); });
              else
                attempt([&]() { cg.solve(timed_tangent, du, residual, identity); });
            }
          Kokkos::fence();
          time_cg += timer.wall_time();
          if (failed)
            {
              pcout << "  CG: no convergence in " << options.cg_max << " iterations" << std::endl;
              n_cg_total += control.last_step();
              break;
            }

          pcout << "  CG " << control.last_step();
          if (pmg && options.amg_adaptive > 0.)
            {
              const double digits =
                std::log10(control.initial_value() / std::max(control.last_value(), 1e-300));
              const double rate = control.last_step() / std::max(digits, 1e-3);
              // the reference from a solve over 3 digits; compared with it:
              // those and the long solves
              if (digits >= 3. && amg_reference_rate == 0.)
                amg_reference_rate = rate;
              else if ((digits >= 3. || control.last_step() >= 20) && amg_reference_rate > 0. &&
                       rate > options.amg_adaptive * amg_reference_rate)
                amg_rebuild_next = true;
              pcout << " [" << std::setprecision(3) << rate << " per digit"
                    << (rebuild_amg ? ", AMG rebuilt" : "") << "]" << std::setprecision(6);
            }
          if (pmg)
            {
              pcout << " (coarse CG " << pmg->n_coarse_iterations << ")";
              pcout << coarse_state_text;
              if (options.smoother_eigenvalues)
                {
                  pcout << " (smoother lambda_max";
                  for (unsigned int l = pmg->smoother_max_eigenvalue.size(); l-- > 1;)
                    pcout << " " << std::setprecision(8) << pmg->smoother_max_eigenvalue[l];
                  pcout << ")" << std::setprecision(6);
                }
              n_coarse_total += pmg->n_coarse_iterations;
            }
          pcout << std::endl;
          if (n_cg_total == 0)
            SolverTimings::memory("after the first linear solve");
          n_cg_total += control.last_step();
          ++n_newton_total;
          previous_norm = residual_norm;

          // diagnostic (--tangent-check), with K du = R the linear system:
          // linear: |K du - R| / |R|; curvature v.Kv / (|v| |Kv|) for v = du
          // and v.Kv / v.v for v = z, the entries of R above half its
          // largest, each total = volume + surface; for D = (R(u + e du) -
          // R(u)) / e: cos(D, K du) and |D -+ K du| / |K du| of the total,
          // the volume and the surface part; |R(u + s du)| / |R|
          if (options.tangent_check)
            {
              const VectorType R0 = residual;
              VectorType Kd(residual), Kd_volume(residual), Kd_surface(residual), z(residual),
                Kz(residual), Kz_volume(residual), D(residual);
              std::array<VectorType, 2> base, moved;
              for (auto *v : {&base[0], &base[1], &moved[0], &moved[1]})
                v->reinit(residual);
              const auto apply = [&](VectorType &total, VectorType &volume, const VectorType &v)
              {
                timed_tangent.vmult(total, v);
                total.scale(free_mask);
                fine_level.vmult(volume, v);
                volume.scale(free_mask);
              };
              // R of the volume and of the surface tension at u
              const auto parts = [&](std::array<VectorType, 2> &R)
              {
                fine_level.linearize(residual, u);
                residual.scale(free_mask);
                R[0] = residual;
                R[1] = 0.;
                if (surface)
                  {
                    residual = 0.;
                    add_surface_tension();
                    residual.scale(free_mask);
                    R[1] = residual;
                  }
              };
              apply(Kd, Kd_volume, du);
              Kd_surface = Kd;
              Kd_surface -= Kd_volume;
              {
                LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
                rw.import_elements(R0, VectorOperation::insert);
                const double largest = R0.linfty_norm();
                unsigned int n       = 0;
                for (const auto i : locally_owned_dofs)
                  if (std::abs(rw(i)) >= 0.5 * largest)
                    ++n;
                  else
                    rw(i) = 0.;
                z.import_elements(rw, VectorOperation::insert);
                apply(Kz, Kz_volume, z);
                const double zz = z * z, zKz = z * Kz, zKz_volume = z * Kz_volume;
                D = Kd;
                D -= R0;
                const double scale = du.l2_norm() * Kd.l2_norm();
                pcout << std::scientific << std::setprecision(3) << "    tangent check: |du| "
                      << du.l2_norm() << "  linear " << D.l2_norm() / R0.l2_norm()
                      << "  curvature du " << (du * Kd) / scale << " = " << (du * Kd_volume) / scale
                      << " + " << (du * Kd_surface) / scale << "  z ("
                      << Utilities::MPI::sum(n, comm) << " DoFs) " << zKz / zz << " = "
                      << zKz_volume / zz << " + " << (zKz - zKz_volume) / zz << std::endl;
              }
              parts(base);
              for (const double e : {1e-1, 1e-3})
                {
                  u.add(e, du);
                  parts(moved);
                  u.add(-e, du);
                  for (unsigned int k = 0; k < 2; ++k)
                    {
                      moved[k] -= base[k];
                      moved[k] /= e;
                    }
                  D = moved[0];
                  D += moved[1];
                  const double cosine = (D * Kd) / (D.l2_norm() * Kd.l2_norm());
                  const double sign   = cosine < 0. ? 1. : -1.;
                  D.add(sign, Kd);
                  moved[0].add(sign, Kd_volume);
                  moved[1].add(sign, Kd_surface);
                  pcout << "    tangent check: e " << e << "  cos " << std::fixed
                        << std::setprecision(6) << cosine << std::scientific << std::setprecision(3)
                        << "  mismatch " << D.l2_norm() / Kd.l2_norm() << "  volume "
                        << moved[0].l2_norm() / Kd_volume.l2_norm() << " (|K du| "
                        << Kd_volume.l2_norm() << ")  surface "
                        << moved[1].l2_norm() / Kd_surface.l2_norm() << " (|K du| "
                        << Kd_surface.l2_norm() << ")" << std::endl;
                }
              pcout << "    tangent check: |R(u + s du)|/|R|";
              const double norm = R0.l2_norm();
              for (const double s : {-0.125, -0.015625, 0.015625, 0.0625, 0.25, 0.5, 1.})
                {
                  u.add(s, du);
                  pcout << "  " << std::defaultfloat << s << ": " << std::scientific
                        << compute_residual(load) / norm;
                  u.add(-s, du);
                }
              pcout << std::defaultfloat << std::setprecision(6) << std::endl;
              residual = R0;
            }

          // u + s du with s = 1, 1/2, ... until J > 0 everywhere and, with
          // damping (as ExaDG's Newton solver), |R(s)| < (1 - s / 4) |R|
          // experiment (--cycle-breaker): |R| of period 2 (a kink of the
          // residual between two linearizations): half a step
          const auto repeats = [&](const unsigned int i)
          {
            return std::abs(residual_norms[i] - residual_norms[i - 2]) < 0.02 * residual_norms[i];
          };
          const bool cycle =
            options.cycle_breaker && it >= pass_start + 3 && repeats(it) && repeats(it - 1);
          if (cycle)
            pcout << "        |R| alternates: step length 0.5" << std::endl;
          // experiment (--hybrid-damping, with --no-damping): once |R|
          // alternates or is 50 times its smallest value of the step, the
          // rest of the step is damped against the largest of the last 3 |R|
          if (options.hybrid_damping && !hybrid_damped &&
              (cycle || residual_norms[it] >
                          50. * *std::min_element(residual_norms.begin() + pass_start,
                                                  residual_norms.end())))
            {
              hybrid_damped = true;
              pcout << "        hybrid: damped from here" << std::endl;
            }
          const double damping_reference =
            hybrid_damped ?
              *std::max_element(residual_norms.end() -
                                  std::min<std::size_t>(3, residual_norms.size() - pass_start),
                                residual_norms.end()) :
              previous_norm;
          double step_length = cycle ? 0.5 : 1.;
          u.add(step_length, du);
          residual_norm       = compute_residual(load);
          // experiment (--jump-limit=c): an update that takes |R| above c
          // times its last value has left the range of the linearization
          // (a film face that changes its branch): shorter step
          const auto jumps = [&]()
          {
            return options.jump_limit > 0. && residual_norm > newton_target &&
                   residual_norm > options.jump_limit * previous_norm;
          };
          const auto rejected = [&]()
          {
            return !std::isfinite(residual_norm) || jumps() ||
                   ((options.damping || hybrid_damped) && residual_norm > newton_target &&
                    !(residual_norm < (1. - 0.25 * step_length) * damping_reference));
          };
          for (unsigned int cut = 0; rejected(); ++cut)
            {
              AssertThrow(cut < max_step_cuts || can_halve,
                          ExcMessage("no admissible Newton step after " +
                                     std::to_string(max_step_cuts) + " step cuts"));
              if (cut == max_step_cuts)
                {
                  failed = true;
                  break;
                }
              const bool finite = std::isfinite(residual_norm);
              const bool jump   = finite && jumps();
              step_length *= 0.5;
              u.add(-step_length, du);
              residual_norm = compute_residual(load);
              ++n_step_cuts;
              pcout << "        " << (!finite ? "J <= 0" : jump ? "|R| jumps" : "|R| not reduced") << ": step length "
                    << step_length << std::endl;
            }
        }
      AssertThrow(converged || can_halve, ExcMessage("Newton did not converge"));
      if (!converged)
        {
          // back to the last converged state (u_previous), twice the substeps
          u            = u_previous;
          path_applied = path_applied_before;
          load_applied = load - load_increment;
          substep *= 2;
          n_substeps *= 2;
          retry = true;
          ++n_time_step_halvings;
          // the hierarchy of the failed step may be the reason
          amg_rebuild_next = true;
          pcout << "  step failed: " << n_substeps << " substeps" << std::endl;
          write_patches("failed: load step " + std::to_string(step) + ", " +
                        std::to_string(n_substeps / 2) + " substeps");
          --step;
          continue;
        }
      retry = false;
      write_patches("converged: load step " + std::to_string(step) + ", substep " +
                    std::to_string(substep + 1) + " of " + std::to_string(n_substeps));
      if (surface)
        update_surface_tension();
      if (++substep < n_substeps)
        {
          --step;
          continue;
        }
      n_substeps = 1;
      substep    = 0;
      if (options.macroscopic)
        print_macroscopic(load);
      // steps counted without the one of --first-step
      const unsigned int regular_step = step - (options.first_step < 1. ? 1 : 0);
      if (options.output > 0 &&
          (step == loads.size() || (regular_step > 0 && regular_step % options.output == 0)))
        writer.write(u_on_host(load), step, has_path ? time : load);
      if (options.restart_every > 0 && step % options.restart_every == 0)
        {
          // complete files only: written under another name first
          const std::string name = step_restart_file(step);
          write_restart(step, load_applied, load_last_increment, name + ".part");
          AssertThrow(std::rename((name + ".part").c_str(), name.c_str()) == 0,
                      ExcMessage("cannot rename " + name + ".part"));
          pcout << "  restart: files of load step " << step << std::endl;
        }
      if (step == options.restart_write)
        {
          write_restart(step, load_applied, load_last_increment, "restart." + restart_rank);
          pcout << "restart: written after load step " << step << ", |u| " << std::setprecision(12)
                << u.l2_norm() << std::setprecision(6) << std::endl;
          break;
        }
    }
  if (!loads.empty())
    close_step();

  pcout << "max |u| = " << (periodic ? u_on_host(1.).linfty_norm() : u.linfty_norm())
        << ", Newton iterations " << n_newton_total << ", CG iterations " << n_cg_total;
  if (pmg)
    pcout << ", coarse CG iterations " << n_coarse_total;
  if (pmg && options.coarse_solver != CoarseSolver::cg)
    pcout << ", coarse AMG assembly " << pmg->coarse_assemble_time() << " s, setup "
          << pmg->coarse_setup_time() << " s";
  pcout << ", step cuts " << n_step_cuts << ", time step halvings " << n_time_step_halvings
        << std::endl
        << "time: residual " << time_residual << " s, CG " << time_cg << " s ("
        << (n_cg_total > 0 ? 1e3 * time_cg / n_cg_total : 0.) << " ms per CG iteration)"
        << std::endl;
  {
    // solve: the Newton iterations, i.e. the residuals and the linear solves
    // with the update of the preconditioner (the AMG setup included); other:
    // what the load steps do besides
    const double time_total = total_timer.wall_time();
    const double time_solve = time_residual + time_cg;
    pcout << std::setprecision(4) << "time: total " << time_total << " s = setup " << time_setup
          << " s + solve " << time_solve << " s + other " << time_total - time_setup - time_solve
          << " s" << std::setprecision(6) << std::endl;
  }
  SolverTimings::print(pcout);

  // per load step; solve: residuals and linear solves with the update of the
  // preconditioner, other: the rest of the step
  pcout << "load steps:" << std::endl
        << "  step    lambda  Newton      CG  AMG built   solve [s]   other [s]" << std::endl;
  for (unsigned int i = 0; i < step_records.size(); ++i)
    {
      const StepRecord &r = step_records[i];
      pcout << std::setw(6) << i + 1 << std::setw(10) << std::setprecision(4) << r.load
            << std::setw(8) << r.n_newton << std::setw(8) << r.n_cg << std::setw(11) << r.n_amg
            << std::setw(12) << r.time_solve << std::setw(12) << r.time_total - r.time_solve
            << std::endl;
    }
  pcout << std::setprecision(6);
  if (pmg && options.coarse_solver != CoarseSolver::cg)
    {
      pcout << "AMG hierarchies built: " << n_amg_rebuilds << std::endl;
      // collective; only rank 0 writes
      if (options.amg_timers)
        pmg->print_coarse_timers(std::cout);
    }

  return 0;
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);

  Options             options;
  std::vector<char *> args;
  for (int i = 0; i < argc; ++i)
    {
      const std::string a = argv[i];
      if (a.rfind("--stretch=", 0) == 0)
        {
          std::vector<double> d;
          std::stringstream   stream(a.substr(10));
          for (std::string item; std::getline(stream, item, ',');)
            d.push_back(std::stod(item));
          AssertThrow(d.size() == 1 || d.size() == 3,
                      ExcMessage("--stretch needs one or three values"));
          for (unsigned int i = 0; i < dim; ++i)
            options.stretch[i] = d[d.size() == 1 ? 0 : i];
        }
      else if (a.rfind("--mesh=", 0) == 0)
        options.mesh_file = a.substr(7);
      else if (a == "--no-predictor")
        options.predictor = false;
      else if (a.rfind("--cg-monitor=", 0) == 0)
        options.cg_monitor = std::stoi(a.substr(13));
      else if (a.rfind("--material=", 0) == 0)
        options.material = a.substr(11);
      else if (a.rfind("--ogden=", 0) == 0)
        options.ogden_parameters = a.substr(8);
      else if (a.rfind("--youngs=", 0) == 0)
        options.youngs_modulus = std::stod(a.substr(9));
      else if (a.rfind("--newton-rel=", 0) == 0)
        options.newton_relative = std::stod(a.substr(13));
      else if (a.rfind("--newton-abs=", 0) == 0)
        options.newton_absolute = std::stod(a.substr(13));
      else if (a.rfind("--cg-abs=", 0) == 0)
        options.cg_absolute = std::stod(a.substr(9));
      else if (a.rfind("--first-step=", 0) == 0)
        options.first_step = std::stod(a.substr(13));
      else if (a == "--extrapolate")
        options.extrapolate = true;
      else if (a == "--no-damping")
        options.damping = false;
      else if (a.rfind("--time-step-halvings=", 0) == 0)
        options.time_step_halvings = std::stoi(a.substr(21));
      else if (a == "--macroscopic")
        options.macroscopic = true;
      else if (a == "--output")
        options.output = 1;
      else if (a.rfind("--output=", 0) == 0)
        {
          options.output = std::stoul(a.substr(9));
          AssertThrow(options.output > 0, ExcMessage("--output=N: N > 0"));
        }
      else if (a == "--pmg")
        options.pmg = true;
      else if (a == "--tangent=float")
        options.float_tangent = true;
      else if (a == "--tangent=double")
        options.float_tangent = false;
      else if (a == "--outer=cg" || a == "--outer=fcg" || a == "--outer=gmres")
        {
          options.flexible_cg = (a == "--outer=fcg");
          options.gmres       = (a == "--outer=gmres");
        }
      else if (a.rfind("--gmres-basis=", 0) == 0)
        options.gmres_basis = std::stoi(a.substr(14));
      else if (a.rfind("--cg-max=", 0) == 0)
        options.cg_max = std::stoi(a.substr(9));
      else if (a.rfind("--newton-max=", 0) == 0)
        options.newton_max = std::stoi(a.substr(13));
      else if (a.rfind("--mesh-scale=", 0) == 0)
        options.mesh_scale = std::stod(a.substr(13));
      else if (a.rfind("--surface-tension=", 0) == 0)
        {
          options.surface_tension = a.substr(18);
          AssertThrow(options.surface_tension == "none" || options.surface_tension == "constant" ||
                        options.surface_tension == "wiechert",
                      ExcMessage("--surface-tension: none, constant or wiechert"));
        }
      else if (a.rfind("--surface-tension-tangent=", 0) == 0)
        {
          const std::string value = a.substr(26);
          AssertThrow(value == "consistent" || value == "dead",
                      ExcMessage("--surface-tension-tangent: consistent or dead"));
          options.surface_tangent = (value == "consistent");
        }
      else if (a.rfind("--surface-tension-value=", 0) == 0)
        options.surface_tension_value = std::stod(a.substr(24));
      else if (a.rfind("--surface-tension-id=", 0) == 0)
        options.surface_tension_id = std::stoi(a.substr(21));
      else if (a == "--surface-amg" || a == "--surface-amg=full")
        options.surface_amg = 1;
      else if (a == "--surface-amg=positive")
        options.surface_amg = 2;
      else if (a.rfind("--surface-amg-assembly=", 0) == 0)
        options.surface_amg_assembly = a.substr(23);
      else if (a == "--coarse-matrix-check")
        options.coarse_matrix_check = true;
      else if (a == "--surface-pmg")
        options.surface_pmg = 1;
      else if (a == "--surface-pmg=all")
        options.surface_pmg = 2;
      else if (a == "--surface-pmg=positive")
        {
          options.surface_pmg          = 2;
          options.surface_pmg_positive = true;
        }
      else if (a == "--surface-pmg-diagonal=0")
        options.surface_pmg_diagonal = false;
      else if (a.rfind("--surfactant-scaling=", 0) == 0)
        options.surfactant_scaling = std::stod(a.substr(21));
      else if (a.rfind("--time-step=", 0) == 0)
        options.time_step = std::stod(a.substr(12));
      else if (a.rfind("--equilibration-time=", 0) == 0)
        options.equilibration_time = std::stod(a.substr(21));
      else if (a.rfind("--hold-steps=", 0) == 0)
        options.hold_steps = std::stoi(a.substr(13));
      else if (a.rfind("--deformation-path=", 0) == 0)
        {
          // t:F;t:F;... with F one value, the diagonal or all of it
          std::stringstream waypoints(a.substr(19));
          for (std::string waypoint; std::getline(waypoints, waypoint, ';');)
            {
              const auto colon = waypoint.find(':');
              AssertThrow(colon != std::string::npos,
                          ExcMessage("--deformation-path: waypoints t:F separated by ';'"));
              std::vector<double> F;
              std::stringstream   stream(waypoint.substr(colon + 1));
              for (std::string item; std::getline(stream, item, ',');)
                F.push_back(std::stod(item));
              AssertThrow(F.size() == 1 || F.size() == dim || F.size() == dim * dim,
                          ExcMessage("--deformation-path: 1, 3 or 9 values of F per waypoint"));
              Tensor<2, dim> deformation;
              for (unsigned int d = 0; d < dim; ++d)
                for (unsigned int e = 0; e < dim; ++e)
                  if (F.size() == dim * dim)
                    deformation[d][e] = F[d * dim + e];
                  else if (d == e)
                    deformation[d][e] = F[F.size() == 1 ? 0 : d];
              for (unsigned int d = 0; d < dim; ++d)
                for (unsigned int e = 0; e < dim; ++e)
                  if (d != e && deformation[d][e] != 0.)
                    options.path_is_diagonal = false;
              for (unsigned int d = 0; d < dim; ++d)
                AssertThrow(F.size() == dim * dim || deformation[d][d] > 0.,
                            ExcMessage("--deformation-path: F_dd > 0"));
              AssertThrow(determinant(deformation) > 0.,
                          ExcMessage("--deformation-path: det F > 0"));
              const double t = std::stod(waypoint.substr(0, colon));
              AssertThrow(options.path_times.empty() || t > options.path_times.back(),
                          ExcMessage("--deformation-path: increasing times"));
              options.path_times.push_back(t);
              options.path_deformations.push_back(deformation);
            }
          AssertThrow(options.path_times.size() >= 2,
                      ExcMessage("--deformation-path: at least two waypoints"));
        }
      else if (a == "--coarse=cg")
        options.coarse_solver = CoarseSolver::cg;
      else if (a == "--coarse=amg-cg")
        options.coarse_solver = CoarseSolver::amg_cg;
      else if (a == "--coarse=amg")
        options.coarse_solver = CoarseSolver::amg_vcycle;
      else if (a.rfind("--amg-every=", 0) == 0)
        options.amg_every = std::stoi(a.substr(12));
      else if (a.rfind("--amg-assembly=", 0) == 0)
        options.amg_assembly = a.substr(15);
      else if (a == "--coarse-from-fine")
        options.coarse_from_fine = true;
      else if (a.rfind("--pmg-coarsest=", 0) == 0)
        options.pmg_coarsest = std::stoi(a.substr(15));
      else if (a.rfind("--amg-adaptive=", 0) == 0)
        options.amg_adaptive = std::stod(a.substr(15));
      else if (a == "--amg-timers")
        options.amg_timers = true;
      else if (a == "--device-memory")
        options.device_memory = true;
      else if (a == "--amg-deterministic")
        options.amg_deterministic = true;
      else if (a.rfind("--amg-eig-iterations=", 0) == 0)
        options.amg_eig_iterations = std::stoi(a.substr(21));
      else if (a.rfind("--amg-param=", 0) == 0)
        options.amg_parameters.push_back(a.substr(12));
      else if (a == "--tangent-check")
        options.tangent_check = true;
      else if (a == "--cycle-breaker")
        options.cycle_breaker = true;
      else if (a == "--hybrid-damping")
        options.hybrid_damping = options.cycle_breaker = true;
      else if (a.rfind("--accept-cycle=", 0) == 0)
        options.accept_cycle = std::stod(a.substr(15));
      else if (a.rfind("--jump-limit=", 0) == 0)
        options.jump_limit = std::stod(a.substr(13));
      else if (a == "--predictor-check")
        options.predictor_check = true;
      else if (a.rfind("--surfactant-smoothing=", 0) == 0)
        options.surfactant_smoothing = std::stod(a.substr(23));
      else if (a == "--freeze-branches")
        options.freeze_branches = true;
      else if (a.rfind("--restart-write=", 0) == 0)
        options.restart_write = std::stoi(a.substr(16));
      else if (a == "--output-only")
        options.output_only = true;
      else if (a.rfind("--restart-read=", 0) == 0)
        options.restart_read = std::stoi(a.substr(15));
      else if (a.rfind("--restart-every=", 0) == 0)
        options.restart_every = std::stoi(a.substr(16));
      else if (a.rfind("--patch=", 0) == 0)
        {
          std::array<double, 4> d{};
          std::stringstream     stream(a.substr(8));
          unsigned int          n = 0;
          for (std::string item; n < 4 && std::getline(stream, item, ','); ++n)
            d[n] = std::stod(item);
          AssertThrow(n == 4, ExcMessage("--patch needs x,y,z,radius"));
          options.patches.push_back(d);
        }
      else if (a.rfind("--residual-cells=", 0) == 0)
        options.residual_cells = std::stoi(a.substr(17));
      else if (a.rfind("--fine-j-cells=", 0) == 0)
        {
          // lo,hi: with --coarse-state-check
          const std::string v     = a.substr(15);
          const auto        comma = v.find(',');
          AssertThrow(comma != std::string::npos, ExcMessage("--fine-j-cells=lo,hi"));
          options.coarse_state_check = true;
          options.fine_j_cells[0]    = std::stod(v.substr(0, comma));
          options.fine_j_cells[1]    = std::stod(v.substr(comma + 1));
        }
      else if (a == "--coarse-state-check")
        options.coarse_state_check = true;
      else if (a.rfind("--coarse-state-check=", 0) == 0)
        {
          options.coarse_state_check = true;
          options.coarse_state_cells = std::stod(a.substr(21));
        }
      else if (a == "--smoother-eigenvalues")
        options.smoother_eigenvalues = true;
      else if (a.rfind("--smoother-eig-iterations=", 0) == 0)
        options.smoother_eig_iterations = std::stoi(a.substr(26));
      else if (a.rfind("--smoothing-range=", 0) == 0)
        options.smoothing_range = std::stod(a.substr(18));
      else if (a.rfind("--coarse-tol=", 0) == 0)
        options.coarse_tolerance = std::stod(a.substr(13));
      else if (a.rfind("--smoothing-degree=", 0) == 0)
        options.smoothing_degree = std::stoi(a.substr(19));
      else if (a == "--periodic")
        options.periodic = true;
      else if (a.rfind("--gradient=", 0) == 0)
        {
          std::vector<double> H;
          std::stringstream   stream(a.substr(11));
          for (std::string item; std::getline(stream, item, ',');)
            H.push_back(std::stod(item));
          AssertThrow(H.size() == dim * dim, ExcMessage("--gradient needs nine values"));
          for (unsigned int i = 0; i < dim * dim; ++i)
            options.gradient[i / dim][i % dim] = H[i];
        }
      else if (a.rfind("--pinned-point=", 0) == 0)
        {
          std::vector<double> x;
          std::stringstream   stream(a.substr(15));
          for (std::string item; std::getline(stream, item, ',');)
            x.push_back(std::stod(item));
          AssertThrow(x.size() == dim, ExcMessage("--pinned-point needs three values"));
          options.pinned_point = Point<dim>(x[0], x[1], x[2]);
        }
      else
        args.push_back(argv[i]);
    }
  argc = args.size();
  argv = args.data();

  const int degree = (argc > 1) ? std::atoi(argv[1]) : 2;
  if (argc > 2)
    options.n_subdivisions = std::atoi(argv[2]);
  if (argc > 3)
    options.n_load_steps = std::atoi(argv[3]);
  if (argc > 4)
    options.g = std::atof(argv[4]);
  if (argc > 5)
    options.cg_tolerance = std::atof(argv[5]);

  AssertThrow(options.surface_tension == "none" || options.time_step > 0.,
              ExcMessage("--surface-tension needs --time-step=dt > 0"));
  AssertThrow(options.surface_tension == "none" || !options.mesh_file.empty(),
              ExcMessage("--surface-tension needs --mesh"));
  AssertThrow(options.surfactant_scaling > 0. && options.surfactant_scaling <= 1.,
              ExcMessage("--surfactant-scaling in (0, 1]"));
  AssertThrow(options.mesh_scale > 0., ExcMessage("--mesh-scale > 0"));

  const auto usage = [&]()
  {
    if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
      std::cerr << "usage: " << argv[0]
                << " [degree in [1, 3] (default 2)] [n_subdivisions (default 4)]"
                << " [n_load_steps (default 4)] [g (default 3e-3)]"
                << " [cg_tolerance (default 1e-10)]"
                << " [--stretch=d or dx,dy,dz] [--mesh=file.msh] [--no-predictor]"
                << " [--cg-monitor=N] [--material=svk|ogden]"
                << " [--ogden=mu1,alpha1,mu2,alpha2,kappa] [--pmg] [--outer=cg|fcg|gmres]"
                << " [--gmres-basis=N] [--tangent=float]"
                << " [--coarse=cg|amg-cg|amg] [--amg-every=K] [--amg-adaptive=f] [--pmg-coarsest=p] [--amg-timers]"
                << " [--device-memory] [--amg-assembly=cells|host|check]"
                << " [--amg-deterministic] [--amg-eig-iterations=N] [--amg-param=name=value]"
                << " [--coarse-state-check[=d]] [--fine-j-cells=lo,hi] [--residual-cells=N] [--tangent-check] [--cycle-breaker] [--hybrid-damping] [--accept-cycle=f] [--jump-limit=c] [--predictor-check] [--restart-write=N] [--restart-read=N] [--patch=x,y,z,r] [--smoother-eigenvalues] [--smoother-eig-iterations=N] [--smoothing-range=r]"
                << " [--coarse-tol=tol] [--smoothing-degree=k] [--youngs=E] [--newton-rel=tol]"
                << " [--newton-abs=tol] [--cg-abs=tol] [--first-step=f] [--extrapolate]"
                << " [--macroscopic] [--output=N] [--output-only] [--mesh-scale=s] [--newton-max=N] [--no-damping]"
                << " [--time-step-halvings=N] [--cg-max=N]"
                << " [--surface-tension=none|constant|wiechert] [--surface-tension-value=gamma]"
                << " [--surface-tension-id=id] [--surface-tension-tangent=consistent|dead]"
                << " [--surfactant-scaling=s] [--time-step=dt] [--equilibration-time=t]"
                << " [--hold-steps=N] [--deformation-path=t0:F0;t1:F1;...] [--periodic]"
                << " [--gradient=H11,H12,...,H33] [--pinned-point=x,y,z]" << std::endl;
    return 1;
  };

  const auto run_degree = [&](const auto &material, const std::string &description)
  {
    using Material = std::decay_t<decltype(material)>;
    switch (degree)
      {
        case 1:
          return run<1, Material>(options, material, description);
        case 2:
          return run<2, Material>(options, material, description);
        case 3:
          return run<3, Material>(options, material, description);
        default:
          return usage();
      }
  };
  // with the macroscopic gradient of --periodic
  const auto run_material = [&](const auto &material, const std::string &description)
  {
    using Material = std::decay_t<decltype(material)>;
    if (options.periodic)
      return run_degree(Portable::AffineGradientMaterial<dim, Number, Material>(material,
                                                                                Tensor<2, dim>()),
                        description);
    return run_degree(material, description);
  };

  if (options.material == "svk")
    {
      const double E           = options.youngs_modulus;
      const double lame_lambda = E * nu / ((1. + nu) * (1. - 2. * nu)),
                   lame_mu     = E / (2. * (1. + nu));
      const Portable::SaintVenantKirchhoffMaterial<dim, Number> material{lame_lambda, lame_mu};
      return run_material(material,
                          "SVK lambda=" + std::to_string(lame_lambda) +
                            " mu=" + std::to_string(lame_mu));
    }
  else if (options.material == "ogden")
    {
      Portable::OgdenMaterial<dim,
                              Number,
                              Portable::EigenSolver::closed_form,
                              Portable::OgdenLinearization::folded>
        material{6.24, 16.714, 935., 4.456, 2.1e4};
      if (!options.ogden_parameters.empty())
        {
          std::vector<double> p;
          std::stringstream   stream(options.ogden_parameters);
          for (std::string item; std::getline(stream, item, ',');)
            p.push_back(std::stod(item));
          if (p.size() != 5)
            return usage();
          material = {p[0], p[1], p[2], p[3], p[4]};
        }
      std::ostringstream description;
      description << "Ogden mu1=" << material.mu1 << " alpha1=" << material.alpha1
                  << " mu2=" << material.mu2 << " alpha2=" << material.alpha2
                  << " kappa=" << material.kappa;
      return run_material(material, description.str());
    }
  else
    return usage();
}
