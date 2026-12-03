#ifndef portable_nodal_block_jacobi_h
#define portable_nodal_block_jacobi_h

#include <deal.II/base/index_set.h>
#include <deal.II/base/memory_space.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe.h>

#include <deal.II/lac/la_parallel_vector.h>

#include <Kokkos_Core.hpp>

#include <array>
#include <unordered_map>
#include <vector>

DEAL_II_NAMESPACE_OPEN

namespace Portable
{
  // Block Jacobi with the dim x dim blocks of the nodes of a vector-valued
  // element with dim equal components (FESystem(FE_Q, dim)): the inverses of
  // the blocks, applied node by node on the device.
  template <int dim, typename number>
  class NodalBlockJacobi
  {
  public:
    using VectorType = LinearAlgebra::distributed::Vector<number, MemorySpace::Default>;
    using Space      = MemorySpace::Default::kokkos_space;

    // node_dofs(n, c): the locally owned index of component c at node n
    void
    reinit(const DoFHandler<dim> &dof_handler)
    {
      const FiniteElement<dim> &fe    = dof_handler.get_fe();
      const IndexSet            owned = dof_handler.locally_owned_dofs();
      AssertThrow(fe.n_components() == dim && owned.n_elements() % dim == 0, ExcNotImplemented());

      const unsigned int n_nodes = owned.n_elements() / dim;
      node_dofs = Kokkos::View<unsigned int *[dim], Space>("NodalBlockJacobi node_dofs", n_nodes);
      auto host = Kokkos::create_mirror_view(node_dofs);

      std::unordered_map<types::global_dof_index, unsigned int> node_of;
      std::vector<types::global_dof_index>                      dofs(fe.n_dofs_per_cell());
      const unsigned int n_scalar = fe.n_dofs_per_cell() / dim;
      for (const auto &cell : dof_handler.active_cell_iterators())
        if (cell->is_locally_owned())
          {
            cell->get_dof_indices(dofs);
            for (unsigned int b = 0; b < n_scalar; ++b)
              {
                const types::global_dof_index first = dofs[fe.component_to_system_index(0, b)];
                if (!owned.is_element(first) || node_of.count(first) > 0)
                  continue;
                const unsigned int node = node_of.size();
                node_of[first]          = node;
                for (unsigned int c = 0; c < dim; ++c)
                  host(node, c) = owned.index_within_set(dofs[fe.component_to_system_index(c, b)]);
              }
          }
      AssertThrow(node_of.size() == n_nodes, ExcInternalError());
      Kokkos::deep_copy(node_dofs, host);
      inverse_blocks =
        Kokkos::View<number *[dim][dim], Space>("NodalBlockJacobi inverse_blocks", n_nodes);
    }

    // columns[c']: the entry ((i, c), (i, c')) of the matrix at the DoF
    // (i, c); free: 1 at the free DoFs, 0 at those with a unit row and column
    void
    set_blocks(const std::array<VectorType, dim> &columns, const VectorType &free)
    {
      Kokkos::Array<const number *, dim> column_values;
      for (unsigned int c = 0; c < dim; ++c)
        column_values[c] = columns[c].get_values();
      const number *free_values = free.get_values();
      const auto    nodes       = node_dofs;
      const auto    inverse     = inverse_blocks;

      Kokkos::parallel_for(
        "NodalBlockJacobi invert blocks",
        Kokkos::RangePolicy<Space::execution_space>(0, nodes.extent(0)),
        KOKKOS_LAMBDA(const int n) {
          number a[dim][dim], inv[dim][dim];
          for (unsigned int c = 0; c < dim; ++c)
            for (unsigned int cc = 0; cc < dim; ++cc)
              {
                const number f_c  = free_values[nodes(n, c)];
                const number f_cc = free_values[nodes(n, cc)];
                a[c][cc]          = f_c * f_cc * column_values[cc][nodes(n, c)] +
                           ((c == cc) ? (number(1.) - f_c) : number(0.));
                inv[c][cc] = (c == cc) ? number(1.) : number(0.);
              }
          // Gauss-Jordan; the blocks are symmetric positive definite
          for (unsigned int p = 0; p < dim; ++p)
            {
              const number pivot = number(1.) / a[p][p];
              for (unsigned int k = 0; k < dim; ++k)
                {
                  a[p][k] *= pivot;
                  inv[p][k] *= pivot;
                }
              for (unsigned int r = 0; r < dim; ++r)
                if (r != p)
                  {
                    const number factor = a[r][p];
                    for (unsigned int k = 0; k < dim; ++k)
                      {
                        a[r][k] -= factor * a[p][k];
                        inv[r][k] -= factor * inv[p][k];
                      }
                  }
            }
          for (unsigned int c = 0; c < dim; ++c)
            for (unsigned int cc = 0; cc < dim; ++cc)
              inverse(n, c, cc) = inv[c][cc];
        });
      Kokkos::fence();

      // diagnostic: the largest |B_cc' - B_c'c| relative to the diagonal
      double asymmetry = 0.;
      Kokkos::parallel_reduce(
        "NodalBlockJacobi asymmetry",
        Kokkos::RangePolicy<Space::execution_space>(0, nodes.extent(0)),
        KOKKOS_LAMBDA(const int n, double &local) {
          for (unsigned int c = 0; c < dim; ++c)
            for (unsigned int cc = c + 1; cc < dim; ++cc)
              {
                const double upper = column_values[cc][nodes(n, c)];
                const double lower = column_values[c][nodes(n, cc)];
                const double scale = column_values[c][nodes(n, c)];
                const double value = Kokkos::abs(upper - lower) / Kokkos::abs(scale);
                if (free_values[nodes(n, c)] * free_values[nodes(n, cc)] > 0. && value > local)
                  local = value;
              }
        },
        Kokkos::Max<double>(asymmetry));
      max_asymmetry = asymmetry;

      double off_diagonal = 0.;
      Kokkos::parallel_reduce(
        "NodalBlockJacobi off-diagonal",
        Kokkos::RangePolicy<Space::execution_space>(0, nodes.extent(0)),
        KOKKOS_LAMBDA(const int n, double &local) {
          for (unsigned int c = 0; c < dim; ++c)
            for (unsigned int cc = c + 1; cc < dim; ++cc)
              {
                const double value = Kokkos::abs(double(column_values[cc][nodes(n, c)])) /
                                     Kokkos::abs(double(column_values[c][nodes(n, c)]));
                if (free_values[nodes(n, c)] * free_values[nodes(n, cc)] > 0. && value > local)
                  local = value;
              }
        },
        Kokkos::Max<double>(off_diagonal));
      max_off_diagonal = off_diagonal;
    }

    void
    vmult(VectorType &dst, const VectorType &src) const
    {
      number       *dst_values = dst.get_values();
      const number *src_values = src.get_values();
      const auto    nodes      = node_dofs;
      const auto    inverse    = inverse_blocks;

      Kokkos::parallel_for(
        "NodalBlockJacobi vmult",
        Kokkos::RangePolicy<Space::execution_space>(0, nodes.extent(0)),
        KOKKOS_LAMBDA(const int n) {
          number x[dim];
          for (unsigned int c = 0; c < dim; ++c)
            x[c] = src_values[nodes(n, c)];
          for (unsigned int c = 0; c < dim; ++c)
            {
              number sum = 0.;
              for (unsigned int cc = 0; cc < dim; ++cc)
                sum += inverse(n, c, cc) * x[cc];
              dst_values[nodes(n, c)] = sum;
            }
        });
      Kokkos::fence();
    }

    void
    Tvmult(VectorType &dst, const VectorType &src) const
    {
      vmult(dst, src);
    }

    Kokkos::View<unsigned int *[dim], Space> node_dofs;
    Kokkos::View<number *[dim][dim], Space>  inverse_blocks;
    double                                   max_asymmetry    = 0.;
    double                                   max_off_diagonal = 0.;
  };
} // namespace Portable

DEAL_II_NAMESPACE_CLOSE

#endif
