// Portable::TetElasticityOperator::compute_linearized_off_diagonal(): the
// entries B[c][(c + 1) % 3] of the 3 x 3 node blocks of the linearized
// operator, against FEValues with Material::linearized_stress(grad u, .);
// 0 where one of the two DoFs is constrained. The setup of
// tet_elasticity_operator_04.

#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/distributed/fully_distributed_tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_description.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>

#include <deal.II/numerics/vector_tools.h>

#include <string>

#include "../tests.h"

#include "operators/portable_tet_elasticity_operator.h"

using namespace dealii;

constexpr int dim = 3;

using MaterialLinear = Portable::LinearElasticMaterial<dim, double>;
using MaterialSvk    = Portable::SaintVenantKirchhoffMaterial<dim, double>;

template <Portable::OgdenLinearization level>
using MaterialOgden =
  Portable::OgdenMaterial<dim, double, Portable::EigenSolver::closed_form, level>;

using HostVector   = LinearAlgebra::distributed::Vector<double, MemorySpace::Host>;
using DeviceVector = LinearAlgebra::distributed::Vector<double, MemorySpace::Default>;

// |grad u| < 0.2
class Displacement : public Function<dim>
{
public:
  Displacement()
    : Function<dim>(dim)
  {}

  double
  value(const Point<dim> &p, const unsigned int c) const override
  {
    return 0.05 * std::sin(2. * p[(c + 1) % dim] + p[(c + 2) % dim]) +
           0.03 * p[c] * p[(c + 1) % dim];
  }
};



template <int          degree,
          unsigned int nq,
          typename Material,
          Benchmark::TetLayout layout = Portable::default_tet_layout<degree>>
void
test(const std::string &name, const Material &material, const Quadrature<dim> &quadrature)
{
  const MPI_Comm comm = MPI_COMM_WORLD;

  // 135 tetrahedra, in blocks of consecutive cells per rank
  Triangulation<dim> serial;
  GridGenerator::subdivided_hyper_cube_with_simplices(serial, 3, 0., 1., true);
  GridTools::transform(
    [](const Point<dim> &p)
    {
      Point<dim> result = p;
      // the face x = 0 stays in its plane
      result[0] *= 1. + 0.05 * std::sin(2. * p[1]) * p[2];
      result[1] += 0.05 * std::sin(3. * p[2]) * p[0];
      result[2] += 0.05 * std::sin(2. * p[0]) * p[1];
      return result;
    },
    serial);
  const unsigned int n_ranks = Utilities::MPI::n_mpi_processes(comm);
  for (const auto &cell : serial.active_cell_iterators())
    cell->set_subdomain_id(cell->active_cell_index() * n_ranks / serial.n_active_cells());

  parallel::fullydistributed::Triangulation<dim> tria(comm);
  tria.create_triangulation(
    TriangulationDescription::Utilities::create_description_from_triangulation(serial, comm));

  const FESystem<dim> fe(FE_SimplexP<dim>{degree}, dim);
  DoFHandler<dim>     dof_handler(tria);
  dof_handler.distribute_dofs(fe);
  const MappingFE<dim> mapping(FE_SimplexP<dim>{1});

  const IndexSet            relevant = DoFTools::extract_locally_relevant_dofs(dof_handler);
  AffineConstraints<double> constraints(dof_handler.locally_owned_dofs(), relevant);
  // On more than one rank this also constrains DoFs on the outer faces of
  // the ghost cells, which are boundary faces of this rank's triangulation
  // with boundary id 0: none of them is a DoF of a locally owned cell.
  VectorTools::interpolate_boundary_values(
    mapping, dof_handler, 0, Functions::ZeroFunction<dim>(dim), constraints);
  constraints.close();

  using Operator = Portable::TetElasticityOperator<degree, double, Material, nq, layout>;
  Operator op(dof_handler, constraints, quadrature, material);

  // u with zero on the constrained DoFs
  HostVector u(dof_handler.locally_owned_dofs(), relevant, comm);
  VectorTools::interpolate(mapping, dof_handler, Displacement(), u);
  constraints.set_zero(u);
  u.update_ghost_values();

  HostVector         off_diagonal(dof_handler.locally_owned_dofs(), relevant, comm);
  FEValues<dim>      fe_values(mapping, fe, quadrature, update_gradients | update_JxW_values);
  const unsigned int n_dofs_per_cell = fe.n_dofs_per_cell();
  std::vector<types::global_dof_index> indices(n_dofs_per_cell);
  Vector<double>                       local(n_dofs_per_cell);
  const FEValuesExtractors::Vector     displacement(0);
  std::vector<Tensor<2, dim>>          gradients(quadrature.size());
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        fe_values.reinit(cell);
        fe_values[displacement].get_function_gradients(u, gradients);
        cell->get_dof_indices(indices);
        local = 0.;
        for (unsigned int q = 0; q < quadrature.size(); ++q)
          for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
            {
              const auto [c, b]    = fe.system_to_component_index(i);
              const unsigned int j = fe.component_to_system_index((c + 1) % dim, b);
              local(i) +=
                scalar_product(material.linearized_stress(gradients[q],
                                                          fe_values[displacement].gradient(i, q)),
                               fe_values[displacement].gradient(j, q)) *
                fe_values.JxW(q);
            }
        for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
          {
            const auto [c, b]    = fe.system_to_component_index(i);
            const unsigned int j = fe.component_to_system_index((c + 1) % dim, b);
            if (!constraints.is_constrained(indices[i]) && !constraints.is_constrained(indices[j]))
              off_diagonal(indices[i]) += local(i);
          }
      }
  off_diagonal.compress(VectorOperation::add);
  u.zero_out_ghost_values();

  DeviceVector u_device, result_device;
  op.initialize_dof_vector(u_device);
  op.initialize_dof_vector(result_device);
  HostVector host(u_device.get_partitioner()), result(u_device.get_partitioner());
  host.copy_locally_owned_data_from(u);
  u_device.import_elements(host, VectorOperation::insert);

  unsigned int n_constrained = 0;
  for (const auto index : dof_handler.locally_owned_dofs())
    if (constraints.is_constrained(index))
      ++n_constrained;

  const std::string layout_name = layout == Benchmark::TetLayout::benchmark ?
                                    "benchmark" :
                                    (layout == Benchmark::TetLayout::packed ? "packed" : "element");
  deallog << name << ", " << Operator::n_linearization_components
          << " numbers per point, degree = " << degree << ", n_q_points = " << nq << ", layout "
          << layout_name << ", cells = " << tria.n_global_active_cells()
          << ", dofs = " << dof_handler.n_dofs()
          << ", constrained = " << Utilities::MPI::sum(n_constrained, comm) << std::endl;

  // Ogden: exponent 16.7
  const double tolerance = (name.find("ogden") == 0) ? 1e-10 : 1e-12;
  op.evaluate_residual_and_linearize(result_device, u_device);
  op.compute_linearized_off_diagonal(result_device, u_device);
  result.import_elements(result_device, VectorOperation::insert);
  double error = 0., norm = 0.;
  for (const auto index : dof_handler.locally_owned_dofs())
    {
      error = std::max(error, std::abs(result(index) - off_diagonal(index)));
      norm  = std::max(norm, std::abs(off_diagonal(index)));
    }
  error = Utilities::MPI::max(error, comm);
  norm  = Utilities::MPI::max(norm, comm);
  if (norm > 0. && error < tolerance * norm)
    deallog << "off-diagonal OK" << std::endl;
  else
    deallog << "off-diagonal relative error " << error / norm << std::endl;
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  mpi_initlog();

  using Level = Portable::OgdenLinearization;
  using Benchmark::TetLayout;

  const MaterialLinear                            linear{1.7, 0.6};
  const MaterialSvk                               svk{1.7, 0.6};
  const MaterialOgden<Level::gradient>            ogden1{6.24, 16.714, 935., 4.456, 2.1e4};
  const MaterialOgden<Level::eigenvectors>        ogden2{6.24, 16.714, 935., 4.456, 2.1e4};
  const MaterialOgden<Level::stretches>           ogden3{6.24, 16.714, 935., 4.456, 2.1e4};
  const MaterialOgden<Level::stress_coefficients> ogden4{6.24, 16.714, 935., 4.456, 2.1e4};
  const MaterialOgden<Level::folded>              ogden5{6.24, 16.714, 935., 4.456, 2.1e4};

  const QGaussSimplex<dim> q6(2), q14(3), q35(4);

  test<2, 14>("linear", linear, q14);
  test<2, 14>("svk", svk, q14);
  test<2, 14>("ogden gradient", ogden1, q14);
  test<2, 14>("ogden eigenvectors", ogden2, q14);
  test<2, 14>("ogden stretches", ogden3, q14);
  test<2, 14>("ogden stress coefficients", ogden4, q14);
  test<2, 14>("ogden folded", ogden5, q14);

  test<1, 6>("svk", svk, q6);
  test<1, 6>("ogden folded", ogden5, q6);
  test<3, 35>("svk", svk, q35);
  test<3, 35>("ogden folded", ogden5, q35);
  test<3, 14>("ogden eigenvectors", ogden2, q14);

  test<2, 14, MaterialSvk, TetLayout::packed>("svk", svk, q14);
  test<2, 14, decltype(ogden5), TetLayout::packed>("ogden folded", ogden5, q14);
  test<2, 14, decltype(ogden4), TetLayout::benchmark>("ogden stress coefficients", ogden4, q14);
  test<1, 6, decltype(ogden5), TetLayout::packed>("ogden folded", ogden5, q6);
  test<3, 35, decltype(ogden5), TetLayout::element>("ogden folded", ogden5, q35);
}
