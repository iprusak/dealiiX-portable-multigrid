// PolynomialTransfer with periodicity constraints for FESystem(FE_Q(p), dim) on
// a box periodic in all directions, with one corner (so all of them) pinned.
// The constraints of the transfer have more fixed DoFs than those of the
// operators (as in TangentPMG): every third periodic master is prescribed, so
// that its slaves have no entries left. src is not periodic, and not zero on
// the fixed DoFs. On the host, without the class: P = the coarse function
// expanded by AffineConstraints::distribute(), FETools::interpolate() into the
// fine space, 0 on the constrained fine DoFs.
// - prolongate_and_add() against P u
// - restrict_and_add() against P^T v, column by column from unit vectors
// - interpolate() against FETools::interpolate() of the fine function with the
//   values of the masters, prescribed ones included, at their slaves

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_tools.h>

#include <deal.II/grid/grid_generator.h>

#include <deal.II/lac/vector.h>

#include <set>

#include "../tests.h"

#include "../operators/deformed_mesh_util.h"
#include "multigrid/portable_polynomial_transfer.h"
#include "operators/portable_elasticity_operator.h"
#include "operators/portable_elasticity_tangent_level_operator.h"

using namespace dealii;
using namespace deformed_mesh_test;

using Number     = double;
using VectorType = DeviceVectorType<Number>;

Vector<double>
to_host(const VectorType &vec, const IndexSet &owned)
{
  LinearAlgebra::ReadWriteVector<Number> rw(owned);
  rw.import_elements(vec, VectorOperation::insert);
  Vector<double> host(owned.size());
  for (const auto i : owned)
    host[i] = rw(i);
  return host;
}



double
relative_difference(Vector<double> a, const Vector<double> &b)
{
  a -= b;
  return a.l2_norm() / b.l2_norm();
}



// periodicity; with the pinned corner (constraints of the operators); with the
// prescribed masters as well (constraints of the transfer)
template <int dim>
void
make_constraints(const DoFHandler<dim>     &dof_handler,
                 AffineConstraints<Number> &periodicity,
                 AffineConstraints<Number> &constraints,
                 AffineConstraints<Number> &transfer_constraints)
{
  const IndexSet owned    = dof_handler.locally_owned_dofs();
  const IndexSet relevant = DoFTools::extract_locally_relevant_dofs(dof_handler);
  periodicity.reinit(owned, relevant);
  constraints.reinit(owned, relevant);
  for (unsigned int d = 0; d < dim; ++d)
    DoFTools::make_periodicity_constraints(dof_handler, 2 * d, 2 * d + 1, d, periodicity);
  periodicity.close();

  for (const auto &cell : dof_handler.active_cell_iterators())
    for (const unsigned int v : cell->vertex_indices())
      if (cell->vertex(v).norm() < 1e-12)
        for (unsigned int c = 0; c < dim; ++c)
          {
            const types::global_dof_index i = cell->vertex_dof_index(v, c);
            constraints.add_line(periodicity.is_constrained(i) ?
                                   (*periodicity.get_constraint_entries(i))[0].first :
                                   i);
          }
  constraints.merge(periodicity);
  constraints.close();

  std::set<types::global_dof_index> masters;
  for (const auto &line : constraints.get_lines())
    if (!line.entries.empty())
      masters.insert(line.entries[0].first);
  transfer_constraints.reinit(owned, relevant);
  transfer_constraints.merge(constraints);
  unsigned int counter = 0;
  for (const auto master : masters)
    if (counter++ % 3 == 0)
      transfer_constraints.add_line(master);
  transfer_constraints.close();
}



template <int dim, int p_coarse, int p_fine>
void
test(const unsigned int n_subdivisions)
{
  using Material = Portable::LinearElasticMaterial<dim, Number>;

  deallog << "dim = " << dim << ", p_coarse = " << p_coarse << ", p_fine = " << p_fine << std::endl;

  parallel::distributed::Triangulation<dim> triangulation(MPI_COMM_WORLD);
  GridGenerator::subdivided_hyper_cube(triangulation, n_subdivisions, 0., 1., true);

  const FESystem<dim> fe_coarse(FE_Q<dim>{p_coarse}, dim), fe_fine(FE_Q<dim>{p_fine}, dim);
  DoFHandler<dim>     dof_handler_coarse(triangulation), dof_handler_fine(triangulation);
  dof_handler_coarse.distribute_dofs(fe_coarse);
  dof_handler_fine.distribute_dofs(fe_fine);
  const IndexSet owned_coarse = dof_handler_coarse.locally_owned_dofs();
  const IndexSet owned_fine   = dof_handler_fine.locally_owned_dofs();

  AffineConstraints<Number> periodicity_coarse, constraints_coarse, transfer_coarse;
  AffineConstraints<Number> periodicity_fine, constraints_fine, transfer_fine, none;
  make_constraints(dof_handler_coarse, periodicity_coarse, constraints_coarse, transfer_coarse);
  make_constraints(dof_handler_fine, periodicity_fine, constraints_fine, transfer_fine);
  none.close();

  deallog << "n_dofs coarse = " << dof_handler_coarse.n_dofs()
          << ", fine = " << dof_handler_fine.n_dofs()
          << ", periodic slaves coarse = " << periodicity_coarse.n_constraints()
          << ", fine = " << periodicity_fine.n_constraints()
          << ", constrained coarse = " << constraints_coarse.n_constraints()
          << ", fine = " << constraints_fine.n_constraints()
          << ", with prescribed coarse = " << transfer_coarse.n_constraints()
          << ", fine = " << transfer_fine.n_constraints() << std::endl;

  const Material                                                      material{};
  const Portable::ElasticityOperator<dim, p_coarse, Number, Material> op_coarse(dof_handler_coarse,
                                                                                constraints_coarse,
                                                                                material,
                                                                                false);
  // as the levels of TangentPMG; prescribed DoFs do not matter here
  const Portable::ElasticityTangentLevelOperator<dim, p_fine, Number, Material> op_fine(
    dof_handler_fine, constraints_fine, material, IndexSet(dof_handler_fine.n_dofs()));

  Portable::PolynomialTransfer<dim, p_coarse, p_fine, Number> transfer;
  transfer.reinit(op_coarse, op_fine, transfer_coarse, transfer_fine);

  VectorType coarse, fine, result_coarse, result_fine;
  op_coarse.initialize_dof_vector(coarse);
  op_coarse.initialize_dof_vector(result_coarse);
  op_fine.initialize_dof_vector(fine);
  op_fine.initialize_dof_vector(result_fine);

  // not zero on the constrained DoFs
  fill_source(coarse, owned_coarse);
  fill_source(fine, owned_fine);

  const auto prolongate = [&](Vector<double> u)
  {
    transfer_coarse.distribute(u);
    Vector<double> result(dof_handler_fine.n_dofs());
    FETools::interpolate(dof_handler_coarse, u, dof_handler_fine, none, result);
    transfer_fine.set_zero(result);
    return result;
  };

  result_fine = 0.;
  transfer.prolongate_and_add(result_fine, coarse);
  report("prolongate_and_add",
         relative_difference(to_host(result_fine, owned_fine),
                             prolongate(to_host(coarse, owned_coarse))),
         1e-13);

  const Vector<double> v = to_host(fine, owned_fine);
  {
    Vector<double> reference(dof_handler_coarse.n_dofs());
    for (unsigned int j = 0; j < reference.size(); ++j)
      if (!transfer_coarse.is_constrained(j))
        {
          Vector<double> unit(reference.size());
          unit[j]      = 1.;
          reference[j] = prolongate(unit) * v;
        }
    result_coarse = 0.;
    transfer.restrict_and_add(result_coarse, fine);
    report("restrict_and_add",
           relative_difference(to_host(result_coarse, owned_coarse), reference),
           1e-13);
  }

  {
    Vector<double> periodic = v;
    for (const auto &line : constraints_fine.get_lines())
      if (!line.entries.empty())
        periodic[line.index] = v[line.entries[0].first];
    Vector<double> reference(dof_handler_coarse.n_dofs());
    FETools::interpolate(dof_handler_fine, periodic, dof_handler_coarse, none, reference);
    transfer.interpolate(result_coarse, fine);
    report("interpolate",
           relative_difference(to_host(result_coarse, owned_coarse), reference),
           1e-13);
  }
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);
  MPILogInitAll                    log;

  test<2, 1, 2>(4);
  test<2, 2, 4>(3);
  test<2, 2, 3>(4);
  test<3, 1, 2>(3);
  test<3, 2, 4>(2);
  test<3, 1, 3>(3);
}
