// The reverse pass written by hand: the states of a run kept in one buffer, then walked back.
#include <cmath>
#include <cstdio>
#include <vector>

constexpr int N = 64, STEPS = 500;

int main() {
    std::vector<float> w(N * N), u(N, 0.125f), xs(STEPS * N, 0.5f);
    for (int i = 0; i < N; i++) w[i * N + i] = 0.875f;
    std::vector<float> hs((STEPS + 1) * N), gw(N * N), gu(N), g(N), back(N);
    float total = 0;
    for (int round = 0; round < 100; round++) {
        for (int t = 0; t < STEPS; t++) {
            const float *h = &hs[t * N];
            float *next = &hs[(t + 1) * N];
            for (int i = 0; i < N; i++) {
                float sum = 0;
                for (int j = 0; j < N; j++) sum += w[i * N + j] * h[j];
                next[i] = std::tanh(sum + u[i] * xs[t * N + i]);
            }
        }
        float loss = 0;
        for (int i = 0; i < N; i++) {
            float last = hs[STEPS * N + i];
            loss += last * last;
            g[i] = 2 * last;
        }
        std::fill(gw.begin(), gw.end(), 0.0f);
        std::fill(gu.begin(), gu.end(), 0.0f);
        for (int t = STEPS - 1; t >= 0; t--) {
            const float *h = &hs[t * N], *next = &hs[(t + 1) * N];
            std::fill(back.begin(), back.end(), 0.0f);
            for (int i = 0; i < N; i++) {
                float d = g[i] * (1 - next[i] * next[i]);
                gu[i] += d * xs[t * N + i];
                for (int j = 0; j < N; j++) {
                    gw[i * N + j] += d * h[j];
                    back[j] += d * w[i * N + j];
                }
            }
            g.swap(back);
        }
        total = loss + gw[3 * N + 5] + gu[2];
        for (int i = 0; i < N * N; i++) w[i] -= gw[i] * 0.0001f;
    }
    std::printf("%.3f\n", total);
}
