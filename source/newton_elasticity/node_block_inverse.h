#ifndef newton_elasticity_node_block_inverse_h
#define newton_elasticity_node_block_inverse_h

// The inverse of the 3 x 3 blocks between the components of a node, as the
// preconditioner of a Chebyshev smoother in place of the inverse diagonal.
// nodes(n, c): the local index of component c of the locally owned node n.
// A block B is stored as B[c][c] at the DoF (n, c) of one vector and
// B[c][(c + 1) % 3] at the DoF (n, c) of another.

#include <deal.II/base/config.h>

#include <deal.II/base/memory_space.h>
#include <deal.II/base/mpi.h>

#include <deal.II/lac/la_parallel_vector.h>

#include <Kokkos_Core.hpp>

#include <vector>

DEAL_II_NAMESPACE_OPEN

namespace internal
{
  // inverts the blocks in place; blocks that are not positive definite keep
  // their diagonal only
  template <typename Number>
  struct InvertNodeBlocks
  {
    Kokkos::View<const unsigned int *[3], MemorySpace::Default::kokkos_space> nodes;
    Number       *diagonal;     // in: 1 / B[c][c]
    Number       *off_diagonal; // in: B[c][(c + 1) % 3]
    const Number *free;         // 1, or 0 on constrained and prescribed DoFs

    KOKKOS_FUNCTION void
    operator()(const unsigned int n, unsigned int &n_diagonal) const
    {
      const unsigned int i0 = nodes(n, 0), i1 = nodes(n, 1), i2 = nodes(n, 2);

      const Number d0 = Number(1.) / diagonal[i0], d1 = Number(1.) / diagonal[i1],
                   d2  = Number(1.) / diagonal[i2];
      const Number o01 = off_diagonal[i0] * free[i0] * free[i1],
                   o12 = off_diagonal[i1] * free[i1] * free[i2],
                   o20 = off_diagonal[i2] * free[i2] * free[i0];

      const Number c00 = d1 * d2 - o12 * o12, c11 = d0 * d2 - o20 * o20, c22 = d0 * d1 - o01 * o01;
      const Number c01 = o20 * o12 - o01 * d2, c12 = o01 * o20 - d0 * o12,
                   c20 = o01 * o12 - o20 * d1;
      const Number det = d0 * c00 + o01 * c01 + o20 * c20;

      if (d0 > Number(0.) && c22 > Number(0.) && det > Number(0.))
        {
          const Number scale = Number(1.) / det;
          diagonal[i0]       = c00 * scale;
          diagonal[i1]       = c11 * scale;
          diagonal[i2]       = c22 * scale;
          off_diagonal[i0]   = c01 * scale;
          off_diagonal[i1]   = c12 * scale;
          off_diagonal[i2]   = c20 * scale;
        }
      else
        {
          off_diagonal[i0] = off_diagonal[i1] = off_diagonal[i2] = Number(0.);
          ++n_diagonal;
        }
    }
  };



  template <typename Number>
  struct ApplyNodeBlocks
  {
    Kokkos::View<const unsigned int *[3], MemorySpace::Default::kokkos_space> nodes;
    const Number                                                             *diagonal;
    const Number                                                             *off_diagonal;
    const Number                                                             *src;
    Number                                                                   *dst;

    KOKKOS_FUNCTION void
    operator()(const unsigned int n) const
    {
      const unsigned int i0 = nodes(n, 0), i1 = nodes(n, 1), i2 = nodes(n, 2);
      const Number       x0 = src[i0], x1 = src[i1], x2 = src[i2];
      const Number       o01 = off_diagonal[i0], o12 = off_diagonal[i1], o20 = off_diagonal[i2];
      dst[i0] = diagonal[i0] * x0 + o01 * x1 + o20 * x2;
      dst[i1] = o01 * x0 + diagonal[i1] * x1 + o12 * x2;
      dst[i2] = o20 * x0 + o12 * x1 + diagonal[i2] * x2;
    }
  };
} // namespace internal



template <typename Number>
class NodeBlockInverse
{
public:
  using VectorType     = LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>;
  using ExecutionSpace = MemorySpace::Default::kokkos_space::execution_space;

  // the local indices of the DoFs of the locally owned nodes, [3 n + c]
  void
  set_nodes(const std::vector<unsigned int> &node_dofs)
  {
    Kokkos::View<unsigned int *[3], MemorySpace::Default::kokkos_space> device(
      "NodeBlockInverse: nodes", node_dofs.size() / 3);
    const auto host = Kokkos::create_mirror_view(device);
    for (std::size_t n = 0; n < host.extent(0); ++n)
      for (unsigned int c = 0; c < 3; ++c)
        host(n, c) = node_dofs[3 * n + c];
    Kokkos::deep_copy(device, host);
    nodes = device;
  }

  // inverse_diagonal: 1 / B[c][c]; off_diagonal: B[c][(c + 1) % 3]; free: 1,
  // or 0 on the constrained and prescribed DoFs (their rows and columns of B
  // are those of the identity). Returns the number of nodes of all ranks
  // whose block is not positive definite and keeps its diagonal only.
  types::global_dof_index
  reinit(const VectorType &inverse_diagonal, const VectorType &off_diagonal, const VectorType &free)
  {
    AssertDimension(3 * nodes.extent(0), inverse_diagonal.locally_owned_size());
    diagonal.reinit(inverse_diagonal, true);
    off.reinit(inverse_diagonal, true);
    diagonal.copy_locally_owned_data_from(inverse_diagonal);
    off.copy_locally_owned_data_from(off_diagonal);

    unsigned int n_diagonal = 0;
    Kokkos::parallel_reduce("NodeBlockInverse: invert",
                            Kokkos::RangePolicy<ExecutionSpace>(0, nodes.extent(0)),
                            internal::InvertNodeBlocks<Number>{
                              nodes, diagonal.get_values(), off.get_values(), free.get_values()},
                            n_diagonal);
    return Utilities::MPI::sum<types::global_dof_index>(n_diagonal,
                                                        diagonal.get_mpi_communicator());
  }

  void
  vmult(VectorType &dst, const VectorType &src) const
  {
    Kokkos::parallel_for("NodeBlockInverse: vmult",
                         Kokkos::RangePolicy<ExecutionSpace>(0, nodes.extent(0)),
                         internal::ApplyNodeBlocks<Number>{nodes,
                                                           diagonal.get_values(),
                                                           off.get_values(),
                                                           src.get_values(),
                                                           dst.get_values()});
    Kokkos::fence();
  }

private:
  Kokkos::View<const unsigned int *[3], MemorySpace::Default::kokkos_space> nodes;
  VectorType                                                                diagonal, off;
};

DEAL_II_NAMESPACE_CLOSE

#endif
