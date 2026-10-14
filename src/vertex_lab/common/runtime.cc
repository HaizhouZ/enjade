// Metadata-only access to the native TVM Tensor view and pointer interfaces.
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/tensor.h>

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace ffi = tvm::ffi;
  ffi::reflection::GlobalDef()
      .def("vertex.tensor_view", [](ffi::Tensor tensor, ffi::Shape shape,
                                     ffi::Shape strides, int64_t offset) {
        TVM_FFI_CHECK(shape.size() == strides.size(), ValueError);
        int64_t last = offset;
        for (size_t i = 0; i < shape.size(); ++i) {
          TVM_FFI_CHECK(shape[i] >= 0 && strides[i] >= 0, ValueError);
          if (shape[i]) last += (shape[i] - 1) * strides[i];
        }
        int64_t extent = 0;
        if (tensor.numel()) {
          extent = 1;
          for (int i = 0; i < tensor.ndim(); ++i)
            extent += (tensor.shape()[i] - 1) * tensor.strides()[i];
        }
        bool empty = false;
        for (int64_t dim : shape) empty |= dim == 0;
        TVM_FFI_CHECK(offset >= 0 && (empty || last < extent), ValueError);
        return tensor.as_strided(shape, strides, offset);
      })
      .def("vertex.tensor_copy", [](ffi::Tensor source, ffi::Tensor destination,
                                     int64_t stream) {
        tvm::runtime::Tensor::CopyFromTo(
            source.GetDLTensorPtr(),
            const_cast<DLTensor*>(destination.GetDLTensorPtr()),
            reinterpret_cast<void*>(stream));
      })
      .def("vertex.tensor_pointer", [](ffi::Tensor tensor) {
        return reinterpret_cast<int64_t>(tensor.data_ptr()) + tensor.byte_offset();
      });
}
