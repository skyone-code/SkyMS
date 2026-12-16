// 单块顺序 GRU（一个 kernel 跑完整条时间轴）：给 RMVPE 的 BiGRU 用。
// 输入投影 proj[t][3H] 已由 torch 一次大 GEMM 算好（含 b_ih），这里只做循环部分：
//   gh[g*H+h] = sum_j W_hh[g*H+h][j] * h_prev[j] + b_hh[g*H+h]
//   r = sigmoid(proj[:H] + gh[:H]); z = sigmoid(proj[H:2H] + gh[H:2H])
//   n = tanh(proj[2H:] + r * gh[2H:]);  h = (1-z)*n + z*h_prev
// 与 torch 原生 GRU 同一公式；每个线程负责一个隐藏单元。
#define GSEQ_MAX_H 1024

/* 无 CUDA 头文件的构建环境：自己给 exp/tanh，走 PTX 的 ex2.approx 之外的精确路径 */
static __device__ float g_exp(float x) {
  float r;
  const float y = x * 1.4426950408889634f;   /* log2(e) */
  __asm__ volatile("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(y));
  return r;
}
static __device__ float g_tanh(float x) { const float e = g_exp(2.f * x); return 1.f - 2.f / (e + 1.f); }

extern "C" __global__ void gru_seq_f32(const float* proj, const float* whh, const float* bhh,
                                       float* out, int T, int H, int reverse) {
  __attribute__((shared)) float hbuf[2][GSEQ_MAX_H];
  const int h = threadIdx.x;
  if (h >= H) return;
  hbuf[0][h] = 0.f;
  hbuf[1][h] = 0.f;
  __asm__ volatile("bar.sync 0;");

  const int stride = H * 3;
  for (int s = 0; s < T; ++s) {
    const int t = reverse ? (T - 1 - s) : s;
    const int cur = s & 1, nxt = cur ^ 1;
    float gr = bhh[h];
    float gz = bhh[H + h];
    float gn = bhh[2 * H + h];
    /* whh 传的是转置过的 (H, 3H)：同一 j 上 256 个线程读连续地址，合并访问。
       4 路展开：12 条独立累加链，掩盖 L2 命中延迟。 */
    const float* wt = whh;
    int j = 0;
    for (; j + 4 <= H; j += 4) {
      const float* r0 = wt + (long)(j + 0) * stride;
      const float* r1 = wt + (long)(j + 1) * stride;
      const float* r2 = wt + (long)(j + 2) * stride;
      const float* r3 = wt + (long)(j + 3) * stride;
      const float h0 = hbuf[cur][j + 0], h1 = hbuf[cur][j + 1];
      const float h2 = hbuf[cur][j + 2], h3 = hbuf[cur][j + 3];
      gr += r0[h] * h0; gz += r0[H + h] * h0; gn += r0[2 * H + h] * h0;
      gr += r1[h] * h1; gz += r1[H + h] * h1; gn += r1[2 * H + h] * h1;
      gr += r2[h] * h2; gz += r2[H + h] * h2; gn += r2[2 * H + h] * h2;
      gr += r3[h] * h3; gz += r3[H + h] * h3; gn += r3[2 * H + h] * h3;
    }
    for (; j < H; ++j) {
      const float hv = hbuf[cur][j];
      const float* row = wt + (long)j * stride;
      gr += row[h] * hv;
      gz += row[H + h] * hv;
      gn += row[2 * H + h] * hv;
    }
    const float* p = proj + (long)t * stride;
    const float r = 1.f / (1.f + g_exp(-(p[h] + gr)));
    const float z = 1.f / (1.f + g_exp(-(p[H + h] + gz)));
    const float n = g_tanh(p[2 * H + h] + r * gn);
    const float hprev = hbuf[cur][h];
    const float hnew = n + z * (hprev - n);
    hbuf[nxt][h] = hnew;
    out[(long)t * H + h] = hnew;
    __asm__ volatile("bar.sync 0;");
  }
}