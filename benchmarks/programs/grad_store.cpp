// The reverse pass written by hand: the filter's output kept, its adjoint walked back in place.
#include <cstdio>
#include <vector>

constexpr int N = 1000000;

int main() {
    std::vector<float> x(N, 0.5f);
    const float a = 0.75f, b = 0.25f;
    float total = 0;
    for (int round = 0; round < 40; round++) {
        std::vector<float> y(N), gx(N), gy(N);
        y[0] = b * x[0];
        for (int i = 1; i < N; i++) y[i] = a * y[i - 1] + b * x[i];
        float loss = 0, ga = 0, gb = 0;
        for (int i = 0; i < N; i++) loss += y[i] * y[i];
        loss /= N;
        for (int i = 0; i < N; i++) gy[i] = 2 * y[i] / N;
        for (int i = N - 1; i > 0; i--) {
            float d = gy[i];
            ga += d * y[i - 1];
            gb += d * x[i];
            gx[i] += d * b;
            gy[i - 1] += d * a;
        }
        gx[0] += gy[0] * b;
        gb += gy[0] * x[0];
        total = loss + ga + gb + gx[N - 1] * 1000000.0f;
        for (int i = 0; i < N; i++) x[i] -= gx[i] * 0.5f;
    }
    std::printf("%.2f\n", total);
}
