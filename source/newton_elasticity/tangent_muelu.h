#ifndef newton_elasticity_tangent_muelu_h
#define newton_elasticity_tangent_muelu_h

// MueLu (Tpetra) AMG for the tangent on the degree 1 level of the polynomial
// multigrid: the tangent at u is assembled on the host into a Tpetra matrix,
// smoothed aggregation with Chebyshev smoothing and a direct coarse solve,
// near null space = rigid body modes of the reference configuration. Needs a
// deal.II with Trilinos Tpetra + MueLu.

#include <deal.II/base/config.h>

#ifdef DEAL_II_TRILINOS_WITH_TPETRA_MUELU

#  include <deal.II/base/quadrature_lib.h>
#  include <deal.II/base/timer.h>

#  include <deal.II/dofs/dof_handler.h>
#  include <deal.II/dofs/dof_tools.h>

#  include <deal.II/fe/fe_values.h>
#  include <deal.II/fe/mapping_q.h>

#  include <deal.II/lac/affine_constraints.h>
#  include <deal.II/lac/dynamic_sparsity_pattern.h>
#  include <deal.II/lac/full_matrix.h>
#  include <deal.II/lac/la_parallel_vector.h>
#  include <deal.II/lac/read_write_vector.h>
#  include <deal.II/lac/sparsity_tools.h>
#  include <deal.II/lac/trilinos_tpetra_precondition.h>
#  include <deal.II/lac/trilinos_tpetra_sparse_matrix.h>
#  include <deal.II/lac/trilinos_tpetra_vector.h>

#  include <MueLu_VerboseObject.hpp>
#  include <Teuchos_FancyOStream.hpp>
#  include <Teuchos_ParameterList.hpp>
#  include <Teuchos_TimeMonitor.hpp>
#  include <Teuchos_oblackholestream.hpp>

#  include <functional>
#  include <memory>

#  include "base/portable_laplace_operator_base.h"
#  include "solver_timings.h"

DEAL_II_NAMESPACE_OPEN

// Adds to the values of a CRS matrix on the device. rows(i) and columns(i):
// the row and column of the matrix for the DoF index i of MatrixFree (owned
// DoFs first, then ghosts); -1: left out (constrained DoF); -2: a row of
// another rank or a column this rank does not have. Entries of rows of other
// ranks are kept as (global row, global column, value) for the host to hand
// them to the matrix, which sends them in compress() (as in deal.II PR 20460).
template <typename RowPtrView, typename EntriesView, typename ValuesView>
struct DeviceCrsAccess
{
  using Space      = MemorySpace::Default::kokkos_space;
  using IndexView  = Kokkos::View<int *, Space>;
  using GlobalView = Kokkos::View<types::global_dof_index *, Space>;

  IndexView   rows, columns;
  RowPtrView  row_ptr;
  EntriesView entries;
  ValuesView  values;

  GlobalView                        global_index;
  GlobalView                        other_rows, other_columns;
  Kokkos::View<double *, Space>     other_values;
  Kokkos::View<unsigned int, Space> n_other;
  unsigned int                      other_capacity;

  KOKKOS_INLINE_FUNCTION void
  add(const unsigned int row_dof, const unsigned int column_dof, const double value) const
  {
    const int row    = rows(row_dof);
    const int column = columns(column_dof);
    if (row == -1 || column == -1)
      return;
    if (row == -2)
      {
        if (value == 0.)
          return;
        const unsigned int slot = Kokkos::atomic_fetch_add(&n_other(), 1u);
        if (slot < other_capacity)
          {
            other_rows(slot)    = global_index(row_dof);
            other_columns(slot) = global_index(column_dof);
            other_values(slot)  = value;
          }
        return;
      }
    if (column < 0)
      return;
    for (auto k = row_ptr(row); k < row_ptr(row + 1); ++k)
      if (static_cast<int>(entries(k)) == column)
        {
          Kokkos::atomic_add(&values(k), static_cast<typename ValuesView::value_type>(value));
          return;
        }
  }
};



template <int dim, typename Number, typename Material>
class TangentMueLu
{
public:
  using VectorType = LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>;

  // constraints: those of the level and the prescribed DoFs, all homogeneous
  TangentMueLu(const DoFHandler<dim>           &dof_handler,
               const AffineConstraints<Number> &constraints,
               const Material                  &material);

  using LevelMatrixType = Portable::LaplaceOperatorBase<dim, VectorType>;

  // host: FEValues loop on the host; probe: one application of the level
  // operator per color of DoFs, the matrix values written on the device (one
  // rank only); check: both, with the largest difference printed
  // cells: the element matrices on the device, added to the matrix values
  // (rows of other ranks through the host); check_cells: host and cells
  enum class Assembly
  {
    host,
    probe,
    check,
    cells,
    check_cells
  };
  Assembly assembly = Assembly::host;

  // let MueLu time the parts of its setup (Teuchos::TimeMonitor)
  bool timers = false;

  // MueLu's aggregation with a result that does not depend on the run
  bool deterministic = false;

  // power iterations of MueLu's eigenvalue estimates, for its Chebyshev
  // smoothers and the prolongator smoothing (0: MueLu's default, 10)
  unsigned int eigenvalue_iterations = 0;

  // diagnostic, one rank: at each rebuild print the largest eigenvalue of
  // M^-1 A for M = the diagonal and M = the dim x dim blocks of the nodes
  // (power iteration on the host)
  bool block_diagonal_diagnostic = false;

  // further MueLu parameters, set after those of rebuild(): "name=value" or
  // "sublist>name=value"; value: true, false, an integer, a number or a string
  std::vector<std::string> extra_parameters;

  // the tangent at u as a matrix (level_operator: the matrix-free tangent,
  // linearized at u, for probe and check) and the hierarchy
  void
  rebuild(const VectorType &u, const LevelMatrixType *level_operator = nullptr);

  // one V-cycle on the free DoFs, identity on the constrained ones (as the
  // matrix-free operator)
  void
  vmult(VectorType &dst, const VectorType &src) const;

  double t_assemble = 0., t_setup = 0.;

  // the parts of rebuild(); public because nvcc does not take device lambdas
  // in private member functions
  void
  assemble_on_host(const VectorType &u);

  // colors of the DoFs and, sorted by the color of their column, the matrix
  // entries with their rows
  void
  setup_probing();

  void
  assemble_by_probing(const LevelMatrixType &level_operator);

  using MemorySpaceType = MemorySpace::Default;
  using MatrixType      = LinearAlgebra::TpetraWrappers::SparseMatrix<Number, MemorySpaceType>;
  using CrsMatrixType =
    std::remove_reference_t<decltype(std::declval<MatrixType &>().trilinos_matrix())>;
  using LocalMatrixType = typename CrsMatrixType::local_matrix_device_type;
  using CellAccess      = DeviceCrsAccess<typename LocalMatrixType::row_map_type,
                                     typename LocalMatrixType::index_type,
                                     decltype(std::declval<CrsMatrixType &>().getLocalValuesDevice(
                                       Tpetra::Access::OverwriteAll))>;

  // adds the element matrices of the level operator: set by the owner of the
  // operator, which knows its type
  std::function<void(const CellAccess &)> cell_assembler;

  // the index tables of CellAccess and the diagonal entries of the
  // constrained rows
  void
  setup_cells(const LevelMatrixType &level_operator);

  void
  assemble_by_cells(const LevelMatrixType &level_operator);

private:
  using TpetraVector    = LinearAlgebra::TpetraWrappers::Vector<Number, MemorySpaceType>;
  using AMGType = LinearAlgebra::TpetraWrappers::PreconditionAMGMueLu<Number, MemorySpaceType>;
  using MultiVector =
    LinearAlgebra::TpetraWrappers::TpetraTypes::MultiVectorType<Number, MemorySpaceType>;

  const DoFHandler<dim>           &dof_handler;
  const AffineConstraints<Number> &constraints;
  const Material                   material;
  const MappingQ<dim>              mapping;
  const QGauss<dim>                quadrature;
  const MPI_Comm                   comm;
  const IndexSet                   locally_owned_dofs;
  const IndexSet                   locally_relevant_dofs;

  // rigid body modes on the locally owned DoFs
  std::vector<std::vector<double>> modes;

  MatrixType           matrix;
  AMGType              amg;
  mutable TpetraVector src_tpetra, dst_tpetra;

  // 1 on the free DoFs, 0 on the constrained ones
  VectorType         free_mask;
  mutable VectorType masked_src;

  // probing: color of each DoF; entries [color_begin[c], color_begin[c + 1])
  // are those with a column of color c
  using DeviceSpace = MemorySpaceType::kokkos_space;
  unsigned int                              n_colors = 0;
  Kokkos::View<unsigned int *, DeviceSpace> dof_color;
  Kokkos::View<unsigned int *, DeviceSpace> entry_index;
  Kokkos::View<unsigned int *, DeviceSpace> entry_row;
  std::vector<unsigned int>                 color_begin;
  VectorType                                probe, response;

  // assembly by cells
  typename CellAccess::IndexView           cell_rows, cell_columns;
  typename CellAccess::GlobalView          cell_global_index;
  typename CellAccess::GlobalView          other_rows, other_columns;
  Kokkos::View<double *, DeviceSpace>      other_values;
  Kokkos::View<unsigned int, DeviceSpace>  n_other;
  unsigned int                             other_capacity = 0;
  Kokkos::View<std::size_t *, DeviceSpace> constrained_diagonal;
  bool                                     cells_ready = false;
};



template <int dim, typename Number, typename Material>
TangentMueLu<dim, Number, Material>::TangentMueLu(const DoFHandler<dim>           &dof_handler,
                                                  const AffineConstraints<Number> &constraints,
                                                  const Material                  &material)
  : dof_handler(dof_handler)
  , constraints(constraints)
  , material(material)
  , mapping(dof_handler.get_fe().degree)
  , quadrature(dof_handler.get_fe().degree + 1)
  , comm(dof_handler.get_mpi_communicator())
  , locally_owned_dofs(dof_handler.locally_owned_dofs())
  , locally_relevant_dofs(DoFTools::extract_locally_relevant_dofs(dof_handler))
{
  auto timing = std::make_unique<SolverTimings::Scope>("setup: p-multigrid: AMG matrix pattern");
  DynamicSparsityPattern dsp(locally_relevant_dofs);
  DoFTools::make_sparsity_pattern(dof_handler, dsp, constraints, false);
  SparsityTools::distribute_sparsity_pattern(dsp, locally_owned_dofs, comm, locally_relevant_dofs);
  matrix.reinit(locally_owned_dofs, locally_owned_dofs, dsp, comm);

  src_tpetra.reinit(locally_owned_dofs, comm);
  dst_tpetra.reinit(locally_owned_dofs, comm);

  free_mask.reinit(locally_owned_dofs, comm);
  masked_src.reinit(locally_owned_dofs, comm);
  {
    LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
    for (const auto i : locally_owned_dofs)
      rw(i) = constraints.is_constrained(i) ? 0. : 1.;
    free_mask.import_elements(rw, VectorOperation::insert);
  }

  // not zeroed on constrained DoFs: with a single constrained component per
  // node (symmetry), an aggregate could get a zero null space column
  timing = nullptr;
  timing = std::make_unique<SolverTimings::Scope>("setup: p-multigrid: rigid body modes");
  modes = DoFTools::extract_rigid_body_modes(mapping, dof_handler);
}



template <int dim, typename Number, typename Material>
void
TangentMueLu<dim, Number, Material>::assemble_on_host(const VectorType &u)
{
  // 1. u with ghost values on the host
  LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
  rw.import_elements(u, VectorOperation::insert);
  LinearAlgebra::distributed::Vector<Number, MemorySpace::Host> u_host(locally_owned_dofs,
                                                                       locally_relevant_dofs,
                                                                       comm);
  u_host.import_elements(rw, VectorOperation::insert);
  u_host.update_ghost_values();

  // 2. K_ij = (grad phi_i, dP(grad u; grad phi_j))
  const FiniteElement<dim> &fe = dof_handler.get_fe();
  FEValues<dim> fe_values(mapping, fe, quadrature, update_gradients | update_JxW_values);
  const FEValuesExtractors::Vector displacement(0);

  const unsigned int                   n = fe.n_dofs_per_cell();
  FullMatrix<Number>                   cell_matrix(n, n);
  std::vector<types::global_dof_index> dof_indices(n);
  std::vector<Tensor<2, dim, Number>>  grad_u(quadrature.size());
  std::vector<Tensor<2, dim, Number>>  grad_phi(n);

  matrix = 0.;
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        fe_values.reinit(cell);
        fe_values[displacement].get_function_gradients(u_host, grad_u);
        cell_matrix = 0.;
        for (const unsigned int q : fe_values.quadrature_point_indices())
          {
            for (unsigned int i = 0; i < n; ++i)
              grad_phi[i] = fe_values[displacement].gradient(i, q);
            for (unsigned int j = 0; j < n; ++j)
              {
                const Tensor<2, dim, Number> dP =
                  material.linearized_stress(grad_u[q], grad_phi[j]) * fe_values.JxW(q);
                for (unsigned int i = 0; i < n; ++i)
                  cell_matrix(i, j) += scalar_product(grad_phi[i], dP);
              }
          }
        cell->get_dof_indices(dof_indices);
        constraints.distribute_local_to_global(cell_matrix, dof_indices, matrix);
      }
  matrix.compress(VectorOperation::add);
}



template <int dim, typename Number, typename Material>
void
TangentMueLu<dim, Number, Material>::setup_probing()
{
  AssertThrow(Utilities::MPI::n_mpi_processes(comm) == 1,
              ExcMessage("Assembly by probing needs a coloring across the ranks: one rank only."));
  const SolverTimings::Scope timing("update: AMG assembly (probing): coloring, once");

  const auto        &crs     = matrix.trilinos_matrix();
  const auto         local   = crs.getLocalMatrixHost();
  const auto         row_ptr = local.graph.row_map;
  const auto         columns = local.graph.entries;
  const unsigned int n       = local.numRows();
  const unsigned int n_nz    = columns.extent(0);
  const auto         row_map = crs.getRowMap();
  const auto         col_map = crs.getColMap();

  // row and column of an entry as indices into the deal.II vectors
  std::vector<unsigned int> dof_of_row(n), dof_of_column(col_map->getLocalNumElements());
  for (unsigned int r = 0; r < n; ++r)
    dof_of_row[r] = locally_owned_dofs.index_within_set(row_map->getGlobalElement(r));
  for (unsigned int c = 0; c < dof_of_column.size(); ++c)
    dof_of_column[c] = locally_owned_dofs.index_within_set(col_map->getGlobalElement(c));
  std::vector<unsigned int> row_of_dof(n);
  for (unsigned int r = 0; r < n; ++r)
    row_of_dof[dof_of_row[r]] = r;

  // The nodes are colored in place of the DoFs: node k has the DoFs dim k ..
  // dim k + dim - 1 (as MueLu assumes with "number of equations"), and its
  // neighbors are the nodes of the columns of all its rows (constrained DoFs
  // have a row of their own). Two nodes with a common neighbor get different
  // colors (greedy; the pattern is symmetric), and the DoF (k, c) the color
  // dim color(k) + c. This visits (neighbors per node)^2 nodes per node,
  // dim^2 times fewer entries than a coloring of the DoFs.
  AssertThrow(n % dim == 0, ExcInternalError());
  const unsigned int        n_nodes = n / dim;
  const unsigned int        none    = numbers::invalid_unsigned_int;
  std::vector<unsigned int> node_begin(n_nodes + 1, 0), node_neighbors, seen_by(n_nodes, none);
  node_neighbors.reserve(n_nz / (dim * dim));
  for (unsigned int node = 0; node < n_nodes; ++node)
    {
      for (unsigned int c = 0; c < dim; ++c)
        {
          const unsigned int row = row_of_dof[dim * node + c];
          for (auto k = row_ptr(row); k < row_ptr(row + 1); ++k)
            {
              const unsigned int neighbor = dof_of_column[columns(k)] / dim;
              if (seen_by[neighbor] != node)
                {
                  seen_by[neighbor] = node;
                  node_neighbors.push_back(neighbor);
                }
            }
        }
      node_begin[node + 1] = node_neighbors.size();
    }

  std::vector<unsigned int> node_color(n_nodes, none);
  std::vector<unsigned int> taken_by;
  unsigned int              n_node_colors = 0;
  for (unsigned int node = 0; node < n_nodes; ++node)
    {
      for (unsigned int k = node_begin[node]; k < node_begin[node + 1]; ++k)
        {
          const unsigned int neighbor = node_neighbors[k];
          for (unsigned int l = node_begin[neighbor]; l < node_begin[neighbor + 1]; ++l)
            {
              const unsigned int c = node_color[node_neighbors[l]];
              if (c != none)
                taken_by[c] = node;
            }
        }
      unsigned int c = 0;
      while (c < n_node_colors && taken_by[c] == node)
        ++c;
      if (c == n_node_colors)
        {
          ++n_node_colors;
          taken_by.push_back(none);
        }
      node_color[node] = c;
    }
  n_colors = dim * n_node_colors;
  std::vector<unsigned int> color(n);
  for (unsigned int dof = 0; dof < n; ++dof)
    color[dof] = dim * node_color[dof / dim] + dof % dim;

  // entries by the color of their column
  color_begin.assign(n_colors + 1, 0);
  for (unsigned int k = 0; k < n_nz; ++k)
    ++color_begin[color[dof_of_column[columns(k)]] + 1];
  for (unsigned int c = 0; c < n_colors; ++c)
    color_begin[c + 1] += color_begin[c];

  Kokkos::View<unsigned int *, Kokkos::HostSpace> index_host("probing entry index", n_nz);
  Kokkos::View<unsigned int *, Kokkos::HostSpace> row_host("probing entry row", n_nz);
  Kokkos::View<unsigned int *, Kokkos::HostSpace> color_host("probing dof color", n);
  std::vector<unsigned int>                       next(color_begin.begin(), color_begin.end() - 1);
  for (unsigned int r = 0; r < n; ++r)
    for (auto k = row_ptr(r); k < row_ptr(r + 1); ++k)
      {
        const unsigned int position = next[color[dof_of_column[columns(k)]]]++;
        index_host(position)        = k;
        row_host(position)          = dof_of_row[r];
      }
  for (unsigned int dof = 0; dof < n; ++dof)
    color_host(dof) = color[dof];

  entry_index = Kokkos::create_mirror_view_and_copy(DeviceSpace(), index_host);
  entry_row   = Kokkos::create_mirror_view_and_copy(DeviceSpace(), row_host);
  dof_color   = Kokkos::create_mirror_view_and_copy(DeviceSpace(), color_host);
}



template <int dim, typename Number, typename Material>
void
TangentMueLu<dim, Number, Material>::assemble_by_probing(const LevelMatrixType &level_operator)
{
  if (n_colors == 0)
    {
      setup_probing();
      level_operator.initialize_dof_vector(probe);
      level_operator.initialize_dof_vector(response);
    }

  const unsigned int n      = probe.locally_owned_size();
  auto               values = matrix.trilinos_matrix().getLocalValuesDevice(Tpetra::Access::OverwriteAll);
  using ExecutionSpace      = DeviceSpace::execution_space;

  for (unsigned int c = 0; c < n_colors; ++c)
    {
      {
        const auto                          colors = dof_color;
        Kokkos::View<Number *, DeviceSpace> x(probe.get_values(), n);
        Kokkos::parallel_for(
          "TangentMueLu probe vector",
          Kokkos::RangePolicy<ExecutionSpace>(0, n),
          KOKKOS_LAMBDA(const unsigned int i) { x(i) = (colors(i) == c) ? Number(1.) : Number(0.); });
      }
      level_operator.vmult(response, probe);
      {
        const auto                                index = entry_index;
        const auto                                rows  = entry_row;
        Kokkos::View<const Number *, DeviceSpace> y(response.get_values(), n);
        Kokkos::parallel_for(
          "TangentMueLu matrix values",
          Kokkos::RangePolicy<ExecutionSpace>(color_begin[c], color_begin[c + 1]),
          KOKKOS_LAMBDA(const unsigned int t) { values(index(t)) = y(rows(t)); });
      }
    }
  Kokkos::fence();
}



template <int dim, typename Number, typename Material>
void
TangentMueLu<dim, Number, Material>::setup_cells(const LevelMatrixType &level_operator)
{
  const auto &crs     = matrix.trilinos_matrix();
  const auto  row_map = crs.getRowMap();
  const auto  col_map = crs.getColMap();

  // DoF indices of MatrixFree: those of the vectors of the level operator
  level_operator.initialize_dof_vector(probe);
  const auto        &partitioner = *probe.get_partitioner();
  const unsigned int n_owned     = partitioner.locally_owned_size();
  const unsigned int n_local     = n_owned + partitioner.n_ghost_indices();

  cell_rows            = typename CellAccess::IndexView("TangentMueLu cell rows", n_local);
  cell_columns         = typename CellAccess::IndexView("TangentMueLu cell columns", n_local);
  cell_global_index    = typename CellAccess::GlobalView("TangentMueLu cell global index", n_local);
  auto       rows_host = Kokkos::create_mirror_view(cell_rows);
  auto       columns_host = Kokkos::create_mirror_view(cell_columns);
  auto       global_host  = Kokkos::create_mirror_view(cell_global_index);
  const auto invalid =
    Teuchos::OrdinalTraits<typename CrsMatrixType::local_ordinal_type>::invalid();
  for (unsigned int i = 0; i < n_local; ++i)
    {
      const types::global_dof_index global = partitioner.local_to_global(i);
      global_host(i)                       = global;
      rows_host(i)                         = -1;
      columns_host(i)                      = -1;
      if (constraints.is_constrained(global))
        continue;
      rows_host(i)      = (i < n_owned) ? static_cast<int>(row_map->getLocalElement(global)) : -2;
      const auto column = col_map->getLocalElement(global);
      columns_host(i)   = (column != invalid) ? static_cast<int>(column) : -2;
    }
  Kokkos::deep_copy(cell_rows, rows_host);
  Kokkos::deep_copy(cell_columns, columns_host);
  Kokkos::deep_copy(cell_global_index, global_host);

  // an upper bound for the entries of rows of other ranks: per owned cell,
  // its free DoFs of other ranks times its free DoFs
  {
    std::vector<types::global_dof_index> dof_indices(dof_handler.get_fe().n_dofs_per_cell());
    std::size_t                          capacity = 0;
    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          cell->get_dof_indices(dof_indices);
          unsigned int n_free = 0, n_free_other = 0;
          for (const auto index : dof_indices)
            if (!constraints.is_constrained(index))
              {
                ++n_free;
                if (!locally_owned_dofs.is_element(index))
                  ++n_free_other;
              }
          capacity += static_cast<std::size_t>(n_free) * n_free_other;
        }
    AssertThrow(capacity < numbers::invalid_unsigned_int, ExcNotImplemented());
    other_capacity = capacity;
    other_rows     = typename CellAccess::GlobalView("TangentMueLu other rows", capacity);
    other_columns  = typename CellAccess::GlobalView("TangentMueLu other columns", capacity);
    other_values   = Kokkos::View<double *, DeviceSpace>("TangentMueLu other values", capacity);
    n_other        = Kokkos::View<unsigned int, DeviceSpace>("TangentMueLu n_other");
  }

  // constrained rows: a unit diagonal, as in the level operator
  const auto               local   = crs.getLocalMatrixHost();
  const auto               row_ptr = local.graph.row_map;
  const auto               columns = local.graph.entries;
  std::vector<std::size_t> diagonal;
  for (unsigned int r = 0; r < static_cast<unsigned int>(local.numRows()); ++r)
    {
      const auto global = row_map->getGlobalElement(r);
      if (!constraints.is_constrained(global))
        continue;
      for (auto k = row_ptr(r); k < row_ptr(r + 1); ++k)
        if (col_map->getGlobalElement(columns(k)) == global)
          diagonal.push_back(k);
    }
  Kokkos::View<std::size_t *, Kokkos::HostSpace> diagonal_host("constrained diagonal host",
                                                               diagonal.size());
  for (std::size_t i = 0; i < diagonal.size(); ++i)
    diagonal_host(i) = diagonal[i];
  constrained_diagonal = Kokkos::create_mirror_view_and_copy(DeviceSpace(), diagonal_host);
  cells_ready          = true;
}



template <int dim, typename Number, typename Material>
void
TangentMueLu<dim, Number, Material>::assemble_by_cells(const LevelMatrixType &level_operator)
{
  AssertThrow(cell_assembler, ExcMessage("Assembly by cells needs the cell assembler."));
  if (!cells_ready)
    setup_cells(level_operator);

  auto &crs = matrix.trilinos_matrix();
  Kokkos::deep_copy(n_other, 0u);
  {
    const auto local  = crs.getLocalMatrixDevice();
    auto       values = crs.getLocalValuesDevice(Tpetra::Access::OverwriteAll);
    Kokkos::deep_copy(values, 0.);

    cell_assembler(CellAccess{cell_rows,
                              cell_columns,
                              local.graph.row_map,
                              local.graph.entries,
                              values,
                              cell_global_index,
                              other_rows,
                              other_columns,
                              other_values,
                              n_other,
                              other_capacity});

    const auto diagonal = constrained_diagonal;
    Kokkos::parallel_for(
      "TangentMueLu constrained diagonal",
      Kokkos::RangePolicy<DeviceSpace::execution_space>(0, diagonal.extent(0)),
      KOKKOS_LAMBDA(const std::size_t i) { values(diagonal(i)) = 1.; });
    Kokkos::fence();
  }

  // the entries of rows of other ranks: to the matrix on the host, which
  // sends them in compress()
  if (Utilities::MPI::n_mpi_processes(comm) > 1)
    {
      const unsigned int n = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), n_other)();
      AssertThrow(n <= other_capacity, ExcInternalError());
      const auto range = Kokkos::make_pair(0u, n);
      const auto rows  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                            Kokkos::subview(other_rows, range));
      const auto columns =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                            Kokkos::subview(other_columns, range));
      const auto values = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                              Kokkos::subview(other_values, range));
      for (unsigned int k = 0; k < n; ++k)
        {
          const types::global_dof_index column = columns(k);
          const Number                  value  = values(k);
          matrix.add(rows(k), 1, &column, &value, false);
        }
      matrix.compress(VectorOperation::add);
    }
}



template <int dim, typename Number, typename Material>
void
TangentMueLu<dim, Number, Material>::rebuild(const VectorType &u, const LevelMatrixType *level_operator)
{
  Timer timer;
  AssertThrow(assembly == Assembly::host || level_operator != nullptr,
              ExcMessage("Assembly by probing needs the level operator."));

  const bool by_cells = (assembly == Assembly::cells || assembly == Assembly::check_cells);
  const bool check    = (assembly == Assembly::check || assembly == Assembly::check_cells);
  if (assembly == Assembly::host || check)
    {
      const SolverTimings::Scope timing("update: AMG assembly (host)");
      assemble_on_host(u);
    }
  if (assembly != Assembly::host)
    {
      // check: keep the values of the host assembly
      std::vector<Number> host_values;
      if (check)
        {
          const auto values = matrix.trilinos_matrix().getLocalValuesHost(Tpetra::Access::ReadOnly);
          host_values.assign(values.data(), values.data() + values.extent(0));
        }
      if (by_cells)
        {
          const SolverTimings::Scope timing("update: AMG assembly (cells)");
          assemble_by_cells(*level_operator);
        }
      else
        {
          const SolverTimings::Scope timing("update: AMG assembly (probing)");
          assemble_by_probing(*level_operator);
        }
      if (check)
        {
          // the constrained rows hold only their diagonal, scaled differently
          const auto  &crs     = matrix.trilinos_matrix();
          const auto   local   = crs.getLocalMatrixHost();
          const auto   values  = crs.getLocalValuesHost(Tpetra::Access::ReadOnly);
          const auto   row_ptr = local.graph.row_map;
          double       max_difference = 0., max_value = 0.;
          unsigned int n_constrained_rows = 0;
          for (unsigned int r = 0; r < static_cast<unsigned int>(local.numRows()); ++r)
            {
              if (constraints.is_constrained(crs.getRowMap()->getGlobalElement(r)))
                {
                  ++n_constrained_rows;
                  continue;
                }
              for (auto k = row_ptr(r); k < row_ptr(r + 1); ++k)
                {
                  max_difference = std::max(max_difference, std::abs(values(k) - host_values[k]));
                  max_value      = std::max(max_value, std::abs(host_values[k]));
                }
            }
          std::cout << "  AMG matrix, " << (by_cells ? "cells" : "probing")
                    << " against host assembly: largest entry " << max_value
                    << ", largest difference " << max_difference << " (" << n_constrained_rows
                    << " constrained rows left out)" << std::endl;
        }
    }
  t_assemble += timer.wall_time();

  if (block_diagonal_diagnostic)
    {
      AssertThrow(Utilities::MPI::n_mpi_processes(comm) == 1,
                  ExcMessage("The block diagonal diagnostic runs on one rank."));
      const auto  &crs     = matrix.trilinos_matrix();
      const auto   local   = crs.getLocalMatrixHost();
      const auto   row_map = crs.getRowMap();
      const auto   col_map = crs.getColMap();
      const size_t n       = local.numRows();
      // inverse diagonal and inverse nodal blocks; DoFs dim k .. dim k + dim - 1
      // belong to node k
      std::vector<double>                 inverse_diagonal(n, 1.);
      std::vector<Tensor<2, dim, double>> block(n / dim);
      for (size_t i = 0; i < n; ++i)
        {
          const auto gi = row_map->getGlobalElement(i);
          for (auto k = local.graph.row_map(i); k < local.graph.row_map(i + 1); ++k)
            {
              const auto gj = col_map->getGlobalElement(local.graph.entries(k));
              if (gi == gj)
                inverse_diagonal[i] = 1. / local.values(k);
              if (gi / dim == gj / dim)
                block[gi / dim][gi % dim][gj % dim] = local.values(k);
            }
        }
      for (auto &b : block)
        b = invert(b);

      const auto largest_eigenvalue = [&](const bool blocks)
      {
        std::vector<double> x(n), y(n);
        for (size_t i = 0; i < n; ++i)
          x[i] = 1. + 0.5 * std::sin(0.37 * static_cast<double>(i));
        double lambda = 0.;
        for (unsigned int it = 0; it < 300; ++it)
          {
            double norm_x = 0.;
            for (size_t i = 0; i < n; ++i)
              {
                double sum = 0.;
                for (auto k = local.graph.row_map(i); k < local.graph.row_map(i + 1); ++k)
                  sum += local.values(k) * x[local.graph.entries(k)];
                y[i] = sum;
                norm_x += x[i] * x[i];
              }
            // local row i = global row i on one rank
            double norm_y = 0.;
            if (blocks)
              for (size_t node = 0; node < n / dim; ++node)
                {
                  Tensor<1, dim, double> r;
                  for (unsigned int d = 0; d < dim; ++d)
                    r[d] = y[dim * node + d];
                  const Tensor<1, dim, double> z = block[node] * r;
                  for (unsigned int d = 0; d < dim; ++d)
                    y[dim * node + d] = z[d];
                }
            else
              for (size_t i = 0; i < n; ++i)
                y[i] *= inverse_diagonal[i];
            for (size_t i = 0; i < n; ++i)
              norm_y += y[i] * y[i];
            lambda = std::sqrt(norm_y / norm_x);
            for (size_t i = 0; i < n; ++i)
              x[i] = y[i] / std::sqrt(norm_y);
          }
        return lambda;
      };
      std::cout << "  AMG matrix (degree 1): largest eigenvalue with the diagonal "
                << largest_eigenvalue(false) << ", with the nodal blocks "
                << largest_eigenvalue(true) << std::endl;
    }
  SolverTimings::memory("before the AMG setup");
  auto timing = std::make_unique<SolverTimings::Scope>("update: AMG setup");
  timer.restart();

  // 3. hierarchy: dim DoFs per node, rigid body modes as near null space
  timer.restart();
  Teuchos::ParameterList list;
  list.set("multigrid algorithm", "sa");
  list.set("problem: symmetric", true);
  list.set("smoother: type", "CHEBYSHEV");
  list.sublist("smoother: params").set("smoother: sweeps", 2);
  list.set("coarse: type", "KLU2");
  list.set("coarse: max size", 2000);
  list.set("cycle type", "V");
  // MueLu times its factories only if it would also print them
  list.set("verbosity", timers ? "medium" : "none");
  if (timers)
    MueLu::VerboseObject::SetMueLuOStream(
      Teuchos::fancyOStream(Teuchos::rcp(new Teuchos::oblackholestream())));
  list.set("number of equations", dim);
  if (deterministic)
    list.set("aggregation: deterministic", true);
  if (eigenvalue_iterations > 0)
    {
      const int n = eigenvalue_iterations;
      list.sublist("smoother: params").set("chebyshev: eigenvalue max iterations", n);
      list.set("sa: eigenvalue estimate num iterations", n);
    }
  for (const std::string &parameter : extra_parameters)
    {
      const auto equals = parameter.rfind('=');
      AssertThrow(equals != std::string::npos,
                  ExcMessage("MueLu parameter without '=': " + parameter));
      std::string             name   = parameter.substr(0, equals);
      const std::string       value  = parameter.substr(equals + 1);
      Teuchos::ParameterList *target = &list;
      const auto              split  = name.find('>');
      if (split != std::string::npos)
        {
          target = &list.sublist(name.substr(0, split));
          name   = name.substr(split + 1);
        }
      char *end = nullptr;
      if (value == "true" || value == "false")
        target->set(name, value == "true");
      else if (std::strtol(value.c_str(), &end, 10), *end == '\0')
        target->set(name, static_cast<int>(std::strtol(value.c_str(), nullptr, 10)));
      else if (std::strtod(value.c_str(), &end), *end == '\0')
        target->set(name, std::strtod(value.c_str(), nullptr));
      else
        target->set(name, value);
    }

  Teuchos::RCP<MultiVector> nullspace =
    Teuchos::rcp(new MultiVector(matrix.trilinos_rcp()->getDomainMap(), modes.size()));
  {
    auto view = nullspace->getLocalViewHost(Tpetra::Access::OverwriteAll);
    for (unsigned int m = 0; m < modes.size(); ++m)
      for (unsigned int row = 0; row < modes[m].size(); ++row)
        view(row, m) = modes[m][row];
  }
  list.sublist("user data").set("Nullspace", nullspace);

  amg.initialize(matrix, list);
  t_setup += timer.wall_time();
}



template <int dim, typename Number, typename Material>
void
TangentMueLu<dim, Number, Material>::vmult(VectorType &dst, const VectorType &src) const
{
  using DeviceSpace    = MemorySpaceType::kokkos_space;
  const unsigned int n = src.locally_owned_size();

  // an aggregate holds whole nodes, so without the mask the V-cycle would
  // return values on the constrained components of partly constrained nodes
  masked_src = src;
  masked_src.scale(free_mask);

  // the locally owned DoFs of both vector types are in the same order
  {
    Kokkos::View<const Number *, DeviceSpace> in(masked_src.get_values(), n);
    auto out = src_tpetra.trilinos_vector().getLocalViewDevice(Tpetra::Access::OverwriteAll);
    Kokkos::deep_copy(Kokkos::subview(out, Kokkos::ALL(), 0), in);
  }

  {
    const SolverTimings::Scope timing("CG: preconditioner: AMG V-cycle: MueLu apply");
    amg.vmult(dst_tpetra, src_tpetra);
  }

  {
    auto in = dst_tpetra.trilinos_vector().getLocalViewDevice(Tpetra::Access::ReadOnly);
    Kokkos::View<Number *, DeviceSpace> out(dst.get_values(), n);
    Kokkos::deep_copy(out, Kokkos::subview(in, Kokkos::ALL(), 0));
  }

  // dst = mask * dst + (1 - mask) * src
  dst.scale(free_mask);
  dst += src;
  dst -= masked_src;
}

DEAL_II_NAMESPACE_CLOSE

#endif // DEAL_II_TRILINOS_WITH_TPETRA_MUELU

#endif
