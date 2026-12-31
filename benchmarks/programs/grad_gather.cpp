// The reverse pass written by hand: one buffer per tensor of the forward pass, the position of
// each row's largest element kept, and a scatter-add into the table's gradient.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

constexpr int VOCAB = 10000, DIM = 64, COUNT = 16384;

int main() {
    std::vector<float> table(VOCAB * DIM);
    for (int i = 0; i < VOCAB; i++)
        for (int j = 0; j < DIM; j++) table[i * DIM + j] = ((i * 7 + j * 13) % 64) * 0.125f - 4.0f;
    std::vector<int32_t> ids(COUNT);
    for (int i = 0; i < COUNT; i++) ids[i] = i * 7919 % VOCAB;
    float total = 0;
    for (int round = 0; round < 100; round++) {
        std::vector<float> rows(COUNT * DIM), kept(COUNT * DIM), g(VOCAB * DIM);
        std::vector<int32_t> top(COUNT);
        for (int i = 0; i < COUNT; i++)
            std::copy_n(&table[ids[i] * DIM], DIM, &rows[i * DIM]);
        for (int k = 0; k < COUNT * DIM; k++) kept[k] = rows[k] > 0.5f ? rows[k] : 0.0f;
        float tops = 0;
        for (int i = 0; i < COUNT; i++) {
            const float *row = &kept[i * DIM];
            top[i] = std::max_element(row, row + DIM) - row;
            tops += row[top[i]];
        }
        // Folded in lanes, as Neuro's reductions are, so that both are vectorized.
        float lanes[32] = {};
        for (int k = 0; k < COUNT * DIM; k += 32)
            for (int l = 0; l < 32; l++) lanes[l] += kept[k + l] * kept[k + l];
        float squares = 0;
        for (float lane : lanes) squares += lane;
        const float share = 2.0f / (COUNT * DIM);
        std::vector<float> back(COUNT * DIM);
        for (int k = 0; k < COUNT * DIM; k++) back[k] = kept[k] * share;
        for (int i = 0; i < COUNT; i++) back[i * DIM + top[i]] += 1.0f;
        for (int k = 0; k < COUNT * DIM; k++) back[k] = rows[k] > 0.5f ? back[k] : 0.0f;
        for (int i = 0; i < COUNT; i++)
            for (int j = 0; j < DIM; j++) g[ids[i] * DIM + j] += back[i * DIM + j];
        total = tops + squares / (COUNT * DIM) + *std::max_element(g.begin(), g.end()) + g[7919 * DIM + 5];
        for (int k = 0; k < VOCAB * DIM; k++) table[k] -= g[k] * 0.001f;
    }
    std::printf("%.1f\n", total / 1000.0f);
}
