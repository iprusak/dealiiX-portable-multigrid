#ifndef portable_shape_data_in_closure_h
#define portable_shape_data_in_closure_h

#include <deal.II/base/config.h>

#include <deal.II/matrix_free/portable_matrix_free.h>

#include <Kokkos_Core.hpp>

DEAL_II_NAMESPACE_OPEN

namespace Portable
{
  // A batched local operator whose teams read the 1d shape values and, with
  // with_co_gradients, the collocation gradients from the kernel closure
  // (on CUDA a kernel argument or the constant buffer) in place of their
  // copy in team memory. For measurements:
  // PORTABLE_ELASTICITY_SHAPE_DATA_IN_CLOSURE in ElasticityOperator.
  template <typename LocalOperator, typename Number, int n_values, int n_co_gradients, bool with_co_gradients>
  class ShapeDataInClosure
  {
  public:
    static constexpr unsigned int n_q_points = LocalOperator::n_q_points;

    ShapeDataInClosure(const LocalOperator &local_operator,
                       const Number        *shape_values,
                       const Number        *co_shape_gradients)
      : local_operator(local_operator)
    {
      for (int i = 0; i < n_values; ++i)
        this->shape_values[i] = shape_values[i];
      for (int i = 0; i < n_co_gradients; ++i)
        this->co_shape_gradients[i] = co_shape_gradients[i];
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
      if (with_co_gradients)
        {
          const ViewType co_gradients(const_cast<Number *>(co_shape_gradients), n_co_gradients);
          data->shared_data[0].co_shape_gradients = co_gradients;
          if (data->n_dof_handler > 1)
            {
              data->shared_data[1].co_shape_gradients = co_gradients;
            }
        }

      local_operator(data, src, dst);
    }

  private:
    LocalOperator local_operator;
    Number        shape_values[n_values];
    Number        co_shape_gradients[n_co_gradients];
  };
} // namespace Portable

DEAL_II_NAMESPACE_CLOSE

#endif
