#ifndef portable_shape_data_in_closure_h
#define portable_shape_data_in_closure_h

#include <deal.II/base/config.h>

#include <deal.II/matrix_free/portable_matrix_free.h>

#include <Kokkos_Core.hpp>

DEAL_II_NAMESPACE_OPEN

namespace Portable
{
  // A batched local operator whose teams read the 1d shape values from the
  // kernel closure (on CUDA a kernel argument or the constant buffer) in
  // place of their copy in team memory: all threads of a team read the same
  // entry at a time. Not for the collocation gradients, which the threads
  // index by their own point. For measurements:
  // PORTABLE_ELASTICITY_SHAPE_DATA_IN_CLOSURE in ElasticityOperator.
  template <typename LocalOperator, typename Number, int n_values>
  class ShapeDataInClosure
  {
  public:
    static constexpr unsigned int n_q_points = LocalOperator::n_q_points;

    ShapeDataInClosure(const LocalOperator &local_operator, const Number *shape_values)
      : local_operator(local_operator)
    {
      for (int i = 0; i < n_values; ++i)
        this->shape_values[i] = shape_values[i];
    }

    template <typename DataType>
    DEAL_II_HOST_DEVICE void
    operator()(const DataType *data, const DeviceVector<Number> &src, DeviceVector<Number> &dst) const
    {
      using ViewType = decltype(data->shared_data[0].shape_values);

      const ViewType values(const_cast<Number *>(shape_values), n_values);
      data->shared_data[0].shape_values = values;
      if (data->n_dof_handler > 1)
        {
          data->shared_data[1].shape_values = values;
        }

      local_operator(data, src, dst);
    }

  private:
    LocalOperator local_operator;
    Number        shape_values[n_values];
  };
} // namespace Portable

DEAL_II_NAMESPACE_CLOSE

#endif
