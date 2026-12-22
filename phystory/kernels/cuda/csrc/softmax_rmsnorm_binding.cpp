#include <torch/extension.h>

std::vector<at::Tensor> softmax_rmsnorm_forward(at::Tensor x,double eps);

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) { m.def("forward",&softmax_rmsnorm_forward); }
