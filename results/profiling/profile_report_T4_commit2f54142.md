# DGPT profiling report (one micro-step, real training shapes)

## S0 — micro-batch 16 x 1024 (16,384 tokens), Tesla T4

| phase | ms | share of GPU step |
|---|---|---|
| forward | 236.72 | 30.2% |
| backward | 540.31 | 69.0% |
| optimizer | 6.43 | 0.8% |
| **GPU step** | 783.46 | |
| wall step (synchronised) | 783.35 | |

| forward region | ms | share of forward | CUDA memory held after (GiB) |
|---|---|---|---|
| embed | 0.46 | 0.2% | 0.023 |
| layers | 177.07 | 74.8% | 6.147 |
| head_loss | 59.34 | 25.1% | 6.205 |

Kernel time 796.152 ms/step vs wall 783.35 ms -> GPU busy 101.6%; kernel launches 3,486/step (0.213/token); peak memory 7.11 GiB.

| kernel category | ms / step | share of kernel time |
|---|---|---|
| elementwise/other | 330.836 | 41.6% |
| gemm | 142.278 | 17.9% |
| copy/cat/fill | 133.319 | 16.7% |
| attention | 105.113 | 13.2% |
| reduction/softmax/norm | 74.423 | 9.3% |
| optimizer | 10.183 | 1.3% |

| top-10 CUDA kernel (self time) | category | ms / step | share | calls / step |
|---|---|---|---|---|
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<a` | elementwise/other | 86.145 | 10.8% | 612 |
| `fmha_cutlassB_f16_aligned_64x64_k64_sm75(PyTorchMemEffAttention::AttentionBackwa` | attention | 80.781 | 10.2% | 16 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<fl` | elementwise/other | 57.053 | 7.2% | 289 |
| `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda` | copy/cat/fill | 53.799 | 6.8% | 346 |
| `turing_fp16_s1688gemm_fp16_128x128_ldg8_f2f_tn` | gemm | 47.916 | 6.0% | 112 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::float16_copy_kerne` | copy/cat/fill | 39.132 | 4.9% | 385 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<floa` | elementwise/other | 38.666 | 4.9% | 155 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<floa` | elementwise/other | 30.513 | 3.8% | 166 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::BUnaryFunctor<floa` | elementwise/other | 26.948 | 3.4% | 24 |
| `void at::native::(anonymous namespace)::cunn_SoftMaxForward<4, float, float, flo` | reduction/softmax/norm | 26.842 | 3.4% | 16 |

| top-10 operator (inclusive CUDA time; nested ops overlap) | ms / step | calls / step |
|---|---|---|
| `aten::mul` | 173.47 | 981 |
| `aten::mm` | 142.333 | 368 |
| `aten::linear` | 126.538 | 256 |
| `aten::copy_` | 114.738 | 888 |
| `aten::to` | 92.946 | 1165 |
| `aten::_to_copy` | 92.946 | 735 |
| `aten::_scaled_dot_product_efficient_attention_backward` | 82.598 | 16 |
| `aten::_efficient_attention_backward` | 82.598 | 16 |
| `aten::matmul` | 55.906 | 128 |
| `aten::add_` | 51.237 | 223 |

## S0 — micro-batch 8 x 1024 (8,192 tokens), Tesla T4

| phase | ms | share of GPU step |
|---|---|---|
| forward | 122.15 | 29.9% |
| backward | 279.64 | 68.5% |
| optimizer | 6.33 | 1.6% |
| **GPU step** | 408.12 | |
| wall step (synchronised) | 408.19 | |

| forward region | ms | share of forward | CUDA memory held after (GiB) |
|---|---|---|---|
| embed | 0.38 | 0.3% | 0.012 |
| layers | 91.9 | 75.2% | 3.127 |
| head_loss | 29.92 | 24.5% | 3.162 |

Kernel time 412.636 ms/step vs wall 408.19 ms -> GPU busy 101.1%; kernel launches 3,362/step (0.410/token); peak memory 4.05 GiB.

| kernel category | ms / step | share of kernel time |
|---|---|---|
| elementwise/other | 166.071 | 40.2% |
| gemm | 74.288 | 18.0% |
| copy/cat/fill | 68.453 | 16.6% |
| attention | 54.335 | 13.2% |
| reduction/softmax/norm | 39.518 | 9.6% |
| optimizer | 9.971 | 2.4% |

| top-10 CUDA kernel (self time) | category | ms / step | share | calls / step |
|---|---|---|---|---|
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<a` | elementwise/other | 44.047 | 10.7% | 612 |
| `fmha_cutlassB_f16_aligned_64x64_k64_sm75(PyTorchMemEffAttention::AttentionBackwa` | attention | 42.031 | 10.2% | 16 |
| `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda` | copy/cat/fill | 28.128 | 6.8% | 334 |
| `turing_fp16_s1688gemm_fp16_128x128_ldg8_f2f_tn` | gemm | 27.759 | 6.7% | 120 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<fl` | elementwise/other | 27.599 | 6.7% | 281 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::float16_copy_kerne` | copy/cat/fill | 20.072 | 4.9% | 369 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<floa` | elementwise/other | 19.448 | 4.7% | 143 |
| `turing_fp16_s1688gemm_fp16_128x128_ldg8_f2f_nn` | gemm | 16.445 | 4.0% | 80 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<floa` | elementwise/other | 15.3 | 3.7% | 166 |
| `turing_fp16_s1688gemm_fp16_256x128_ldg8_f2f_stages_32x1_nt` | gemm | 14.054 | 3.4% | 48 |

| top-10 operator (inclusive CUDA time; nested ops overlap) | ms / step | calls / step |
|---|---|---|
| `aten::mul` | 87.955 | 969 |
| `aten::mm` | 74.338 | 352 |
| `aten::linear` | 63.561 | 240 |
| `aten::copy_` | 59.272 | 856 |
| `aten::to` | 48.215 | 1129 |
| `aten::_to_copy` | 48.215 | 707 |
| `aten::_scaled_dot_product_efficient_attention_backward` | 42.945 | 16 |
| `aten::_efficient_attention_backward` | 42.945 | 16 |
| `aten::matmul` | 27.759 | 120 |
| `aten::add_` | 24.747 | 215 |

## L6 — micro-batch 8 x 1024 (8,192 tokens), Tesla T4

| phase | ms | share of GPU step |
|---|---|---|
| forward | 440.69 | 31.6% |
| backward | 948.26 | 68.0% |
| optimizer | 6.47 | 0.5% |
| **GPU step** | 1395.42 | |
| wall step (synchronised) | 1395.62 | |

| forward region | ms | share of forward | CUDA memory held after (GiB) |
|---|---|---|---|
| embed | 0.78 | 0.2% | 0.023 |
| prelude | 31.94 | 7.2% | 1.01 |
| pass0 | 77.14 | 17.5% | 3.031 |
| pass1 | 122.39 | 27.8% | 6.126 |
| pass2 | 121.68 | 27.6% | 9.2 |
| coda | 56.54 | 12.8% | 10.174 |
| head_loss | 29.7 | 6.7% | 10.15 |

| labelled op (forward only) | CUDA ms / step | calls / step |
|---|---|---|
| attnres_mix | 99.127 | 64 |
| msg_read | 36.796 | 32 |
| msg_gate | 54.803 | 32 |

Kernel time 1392.904 ms/step vs wall 1395.62 ms -> GPU busy 99.8%; kernel launches 15,247/step (1.861/token); peak memory 11.04 GiB.

| kernel category | ms / step | share of kernel time |
|---|---|---|
| elementwise/other | 818.868 | 58.8% |
| copy/cat/fill | 168.579 | 12.1% |
| reduction/softmax/norm | 148.667 | 10.7% |
| gemm | 143.259 | 10.3% |
| attention | 103.34 | 7.4% |
| optimizer | 10.191 | 0.7% |

| top-10 CUDA kernel (self time) | category | ms / step | share | calls / step |
|---|---|---|---|---|
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<a` | elementwise/other | 284.408 | 20.4% | 3195 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<fl` | elementwise/other | 236.249 | 17.0% | 2429 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<floa` | elementwise/other | 141.999 | 10.2% | 1524 |
| `fmha_cutlassB_f16_aligned_64x64_k64_sm75(PyTorchMemEffAttention::AttentionBackwa` | attention | 79.47 | 5.7% | 32 |
| `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda` | copy/cat/fill | 65.081 | 4.7% | 782 |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::f` | reduction/softmax/norm | 61.475 | 4.4% | 925 |
| `turing_fp16_s1688gemm_fp16_128x128_ldg8_f2f_tn` | gemm | 45.579 | 3.3% | 232 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::float16_copy_kerne` | copy/cat/fill | 45.241 | 3.2% | 785 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<floa` | elementwise/other | 43.179 | 3.1% | 539 |
| `void at::native::reduce_kernel<128, 4, at::native::ReduceOp<float, at::native::f` | reduction/softmax/norm | 39.462 | 2.8% | 480 |

| top-10 operator (inclusive CUDA time; nested ops overlap) | ms / step | calls / step |
|---|---|---|
| `aten::mul` | 487.906 | 5354 |
| `aten::add_` | 167.687 | 1826 |
| `aten::copy_` | 143.819 | 2380 |
| `aten::mm` | 140.593 | 912 |
| `aten::linear` | 113.771 | 592 |
| `aten::to` | 110.337 | 2959 |
| `aten::_to_copy` | 110.337 | 1571 |
| `aten::sum` | 108.826 | 1534 |
| `aten::_scaled_dot_product_efficient_attention_backward` | 81.29 | 32 |
| `aten::_efficient_attention_backward` | 81.29 | 32 |

## S0 (mb 8) vs S0 (mb 16), per token

- wall time per token: 1.04x
- kernel time per token: 1.04x
- kernel launches per token: 1.93x
- attention: 6.633 vs 6.416 us/token (1.03x)
- copy/cat/fill: 8.356 vs 8.137 us/token (1.03x)
- elementwise/other: 20.272 vs 20.193 us/token (1.00x)
- gemm: 9.068 vs 8.684 us/token (1.04x)
- optimizer: 1.217 vs 0.622 us/token (1.96x)
- reduction/softmax/norm: 4.824 vs 4.542 us/token (1.06x)

## L6 (mb 8) vs S0 (mb 16), per token

- wall time per token: 3.56x
- kernel time per token: 3.50x
- kernel launches per token: 8.75x
- attention: 12.615 vs 6.416 us/token (1.97x)
- copy/cat/fill: 20.578 vs 8.137 us/token (2.53x)
- elementwise/other: 99.959 vs 20.193 us/token (4.95x)
- gemm: 17.488 vs 8.684 us/token (2.01x)
- optimizer: 1.244 vs 0.622 us/token (2.00x)
- reduction/softmax/norm: 18.148 vs 4.542 us/token (4.00x)

