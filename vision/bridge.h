#pragma once
#include <cuda_runtime.h>
#include <string>
namespace qwengine::vision {
void encode(const std::string& dir,const std::string& rgb,void* dst);
void inject(float* X,void* features,int rows,cudaStream_t stream);
}
