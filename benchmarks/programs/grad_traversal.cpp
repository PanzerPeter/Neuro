// The reverse pass written by hand: the fold's partial needs no state but the running
// accumulator, kept per element, and the elementwise partials are one loop each.
#include <cstdio>
#include <vector>

constexpr int N = 1024 * 1024;

int main() {
    std::vector<float> w(N, 0.5f), a(N), b(N), accs(N), gw(N), ga(N), gb(N);
    const float k[4] = {0.5f, 0.25f, 2.0f, 0.999999f};
    float total = 0;
    for (int round = 0; round < 50; round++) {
        for (int i = 0; i < N; i++) a[i] = w[i] * w[i] * k[0] + w[i] * k[1];
        for (int i = 0; i < N; i++) b[i] = w[i] * a[i] * k[2];
        float acc = 0;
        for (int i = 0; i < N; i++) {
            accs[i] = acc;
            acc = acc * k[3] + b[i];
        }
        float gk[4] = {}, g = 1;
        for (int i = N - 1; i >= 0; i--) {
            gb[i] = g;
            gk[3] += g * accs[i];
            g *= k[3];
        }
        for (int i = 0; i < N; i++) {
            float d = gb[i] * k[2];
            gk[2] += gb[i] * (w[i] * a[i]);
            gw[i] = d * a[i];
            ga[i] = d * w[i];
        }
        for (int i = 0; i < N; i++) {
            float d = ga[i] * k[0];
            gk[0] += ga[i] * (w[i] * w[i]);
            gk[1] += ga[i] * w[i];
            gw[i] += ga[i] * k[1] + d * w[i] + d * w[i];
        }
        total = acc + gw[N - 1] + gk[0];
        for (int i = 0; i < N; i++) w[i] -= gw[i] * 0.0001f;
        if (gk[1] + gk[2] + gk[3] == 12345.0f) std::puts("");
    }
    std::printf("%.2f\n", total / 100000.0f);
}
