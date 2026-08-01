#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>


// Hardware lvl warp reduction
__inline__ __device__ float warpReduceSum(float val){
    for(int offset = 16; offset>0; offset >>= 1){
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return  val;
}

// Block lvl reduction using shared mem
__inline__ __device__ float blockReduceSum(float val){
    static __shared__ float shared[32];

    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    val = warpReduceSum(val);

    if(lane == 0) shared[wid] = val;
    __syncthreads();

    val = (threadIdx.x<blockDim.x/32)? shared[lane]:0;
    if(wid==0) val = warpReduceSum(val);
    
    return val;
}

__device__ inline float gelu(float x){
    const float kAlpha = 0.7978845608f; //sqrt(2/pi)
    return 0.5f * x * (1.0f  +tanhf(kAlpha * (x + 0.044715f * x * x * x)));
}


__global__ void fused_layernorm_gelu_kernel(
    const float4* __restrict__ input,
    float4* __restrict__ output,
    int rows,
    int cols_vec
){

    // 1 block = 1 row
    int row = blockIdx.x;
    int tid = threadIdx.x;

    if (row >= rows || tid >= cols_vec) return;

    float4 in_val = input[row * cols_vec + tid];
    float local_sum = in_val.x + in_val.y + in_val.z + in_val.w;

    float sum = blockReduceSum(local_sum);

    __shared__ float s_mean;
    if(tid==0) s_mean = sum/(cols_vec*4);
    __syncthreads();

    float mean = s_mean;

    float diff_x = in_val.x - mean;
    float diff_y = in_val.y - mean;
    float diff_z = in_val.z - mean;
    float diff_w = in_val.w - mean;

    float local_var = (diff_x * diff_x) + (diff_y * diff_y) + 
                      (diff_z * diff_z) + (diff_w * diff_w);

    float var_sum = blockReduceSum(local_var);

    __shared__ float s_var;
    if(tid==0) s_var = var_sum/(cols_vec*4);
    __syncthreads();

    float epsilon = 1e-5f;
    float inv_std = rsqrtf(s_var+epsilon);
    float4 out_val;
    out_val.x = gelu((in_val.x - mean) * inv_std);
    out_val.y = gelu((in_val.y - mean) * inv_std);
    out_val.z = gelu((in_val.z - mean) * inv_std);
    out_val.w = gelu((in_val.w - mean) * inv_std);

    // Write all 4 floats back to memory instantly
    output[row * cols_vec + tid] = out_val;

}

torch::Tensor launch_fused_op(torch::Tensor input){
    auto output = torch::empty_like(input);
    
    int rows = input.size(0);
    int cols = input.size(1);

    int cols_vec = cols/4;

    int blocks = rows;

    int threads = cols_vec;


    fused_layernorm_gelu_kernel<<<blocks, threads>>>(
        reinterpret_cast<const float4*>(input.data_ptr<float>()),
        reinterpret_cast< float4*>(output.data_ptr<float>()),
        rows,
        cols_vec
    );

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
    m.def("run", &launch_fused_op, "Fused LayerNorm and GELU");
}