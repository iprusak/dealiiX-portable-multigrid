// TangentPMG on tetrahedra with the inverse node blocks in the Chebyshev
// smoothers (smoother_block), CG with the inverse diagonal on degree 1: see
// tet_tangent_pmg_util.h

#include "tet_tangent_pmg_util.h"

int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  mpi_initlog();

  const MaterialSvk   svk{1.7, 0.6};
  const MaterialOgden ogden{6.24, 16.714, 935., 4.456, 2.1e4};

  // 13, 14, 27 and 47 iterations (inverse diagonal: 15, 17, 29 and 49)
  test<2>("svk", svk, 16, CoarseSolver::cg, 4, true);
  test<3>("svk", svk, 17, CoarseSolver::cg, 4, true);
  test<2>("ogden folded", ogden, 32, CoarseSolver::cg, 4, true);
  test<3>("ogden folded", ogden, 56, CoarseSolver::cg, 4, true);
}
