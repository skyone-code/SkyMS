/* 纯 FMA 旋转内核：不含任何内存访问、不含 shared memory、不含分支，
 * 只用来量"这套栈里 FFMA 到底能跑到多少 GFLOP/s"。
 * 每个线程 16 条独立累加链，避免依赖串行。 */
__attribute__((launch_bounds(256)))
extern "C" __global__ void fma_spin(float* out, int iters, float seed) {
  float a0 = seed, a1 = seed + 1.f, a2 = seed + 2.f, a3 = seed + 3.f;
  float a4 = seed + 4.f, a5 = seed + 5.f, a6 = seed + 6.f, a7 = seed + 7.f;
  float b0 = seed, b1 = seed + 1.f, b2 = seed + 2.f, b3 = seed + 3.f;
  float b4 = seed + 4.f, b5 = seed + 5.f, b6 = seed + 6.f, b7 = seed + 7.f;
  const float k = 1.0000001f;
  for (int i = 0; i < iters; ++i) {
    a0 = a0 * k + b0; a1 = a1 * k + b1; a2 = a2 * k + b2; a3 = a3 * k + b3;
    a4 = a4 * k + b4; a5 = a5 * k + b5; a6 = a6 * k + b6; a7 = a7 * k + b7;
    b0 = b0 * k + a0; b1 = b1 * k + a1; b2 = b2 * k + a2; b3 = b3 * k + a3;
    b4 = b4 * k + a4; b5 = b5 * k + a5; b6 = b6 * k + a6; b7 = b7 * k + a7;
  }
  const float s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7;
  if (s == 12345.678f) out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}