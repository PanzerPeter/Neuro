// The Hessian written by hand: the recurrence and its reverse pass once, keeping every state,
// then the tangent of both along each of the 16 directions.
#include <cmath>
#include <cstdio>
#include <vector>

constexpr int N = 16, STEPS = 2000;
using Row = double[N];

static void mix(const Row *a, const double *h, double *out) {
    for (int i = 0; i < N; i++) {
        double sum = 0;
        for (int j = 0; j < N; j++) sum += a[i][j] * h[j];
        out[i] = sum;
    }
}

static void mix_back(const Row *a, const double *v, double *out) {
    for (int j = 0; j < N; j++) out[j] = 0;
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) out[j] += a[i][j] * v[i];
}

int main() {
    Row a[N];
    double x[N];
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) a[i][j] = ((i * 5 + j * 3) % 7) * 0.02 - 0.04;
        x[i] = i * 0.05 - 0.3;
    }
    double total = 0;
    for (int round = 0; round < 30; round++) {
        std::vector<double> h((STEPS + 1) * N), d((STEPS + 1) * N), back((STEPS + 1) * N);
        double g[N] = {}, hessian[N][N] = {}, loss = 0, sum = 0;
        for (int t = 0; t < STEPS; t++) {
            double m[N];
            mix(a, &h[t * N], m);
            for (int i = 0; i < N; i++) h[(t + 1) * N + i] = std::tanh(m[i] + x[i]);
        }
        double *last = &back[STEPS * N];
        for (int i = 0; i < N; i++) {
            loss += h[STEPS * N + i] * h[STEPS * N + i];
            last[i] = 2 * h[STEPS * N + i];
        }
        for (int t = STEPS; t-- > 0;) {
            double s[N];
            for (int i = 0; i < N; i++) {
                const double y = h[(t + 1) * N + i];
                s[i] = back[(t + 1) * N + i] * (1 - y * y);
                g[i] += s[i];
            }
            mix_back(a, s, &back[t * N]);
        }
        for (int row = 0; row < N; row++) {
            for (int i = 0; i < N; i++) d[i] = 0;
            for (int t = 0; t < STEPS; t++) {
                double m[N];
                mix(a, &d[t * N], m);
                for (int i = 0; i < N; i++) {
                    const double y = h[(t + 1) * N + i];
                    d[(t + 1) * N + i] = (m[i] + (i == row)) * (1 - y * y);
                }
            }
            double v[N];
            for (int i = 0; i < N; i++) v[i] = 2 * d[STEPS * N + i];
            for (int t = STEPS; t-- > 0;) {
                double s[N];
                for (int i = 0; i < N; i++) {
                    const double y = h[(t + 1) * N + i], dy = d[(t + 1) * N + i];
                    s[i] = v[i] * (1 - y * y) - 2 * back[(t + 1) * N + i] * y * dy;
                    hessian[row][i] += s[i];
                }
                mix_back(a, s, v);
            }
        }
        for (double part : g) sum += part;
        total = loss + sum + hessian[3][5] + hessian[7][7];
        for (int i = 0; i < N; i++) x[i] -= g[i] * 0.001;
    }
    std::printf("%.6f\n", total);
}
