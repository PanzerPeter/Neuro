// The reverse pass written by hand: the state kept every 142 steps, and each stretch run again
// into one buffer before it is walked back.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

constexpr int N = 64, STEPS = 20000, EVERY = 142;

static void step(const std::vector<float> &w, const std::vector<float> &u, const float *h,
                 float *next) {
    for (int i = 0; i < N; i++) {
        float sum = 0;
        for (int j = 0; j < N; j++) sum += w[i * N + j] * h[j];
        next[i] = std::tanh(sum + u[i] * 0.5f);
    }
}

int main() {
    std::vector<float> w(N * N), u(N, 0.125f);
    for (int i = 0; i < N; i++) w[i * N + i] = 0.875f;
    std::vector<float> kept((STEPS / EVERY + 1) * N), hs((EVERY + 1) * N);
    std::vector<float> h(N), next(N), gw(N * N), gu(N), g(N), back(N);
    float total = 0;
    for (int round = 0; round < 4; round++) {
        std::fill(h.begin(), h.end(), 0.0f);
        for (int t = 0; t < STEPS; t++) {
            if (t % EVERY == 0) std::copy(h.begin(), h.end(), &kept[t / EVERY * N]);
            step(w, u, h.data(), next.data());
            h.swap(next);
        }
        float loss = 0;
        for (int i = 0; i < N; i++) {
            loss += h[i] * h[i];
            g[i] = 2 * h[i];
        }
        std::fill(gw.begin(), gw.end(), 0.0f);
        std::fill(gu.begin(), gu.end(), 0.0f);
        for (int s = (STEPS - 1) / EVERY; s >= 0; s--) {
            int count = std::min(EVERY, STEPS - s * EVERY);
            std::copy(&kept[s * N], &kept[s * N] + N, hs.begin());
            for (int t = 0; t < count; t++) step(w, u, &hs[t * N], &hs[(t + 1) * N]);
            for (int t = count - 1; t >= 0; t--) {
                const float *before = &hs[t * N], *after = &hs[(t + 1) * N];
                std::fill(back.begin(), back.end(), 0.0f);
                for (int i = 0; i < N; i++) {
                    float d = g[i] * (1 - after[i] * after[i]);
                    gu[i] += d * 0.5f;
                    for (int j = 0; j < N; j++) {
                        gw[i * N + j] += d * before[j];
                        back[j] += d * w[i * N + j];
                    }
                }
                g.swap(back);
            }
        }
        total = loss + gw[3 * N + 5] + gu[2];
        for (int i = 0; i < N * N; i++) w[i] -= gw[i] * 0.0001f;
    }
    std::printf("%.3f\n", total);
}
