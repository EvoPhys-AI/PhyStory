#include <torch/extension.h>

at::Tensor rope_rotate(at::Tensor input, at::Tensor frequencies, bool conjugate);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("rotate", &rope_rotate);
}
