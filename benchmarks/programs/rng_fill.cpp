// The rng_fill benchmark in plain C++: the same 4 rounds of a normal and a uniform float fill,
// drawn the way <random> offers, from one seeded std::mt19937_64, and the same checksum.

#include <cstdio>
#include <random>
#include <vector>
int main(){
    const int n=16777216;
    std::mt19937_64 gen(42);
    std::normal_distribution<float> normal(0.0f,1.0f);
    std::uniform_real_distribution<float> uniform(0.0f,1.0f);
    std::vector<float> z(n), u(n);
    double variance=0.0, mean=0.0;
    for(int r=0;r<4;r++){
        for(int i=0;i<n;i++) z[i]=normal(gen);
        for(int i=0;i<n;i++) u[i]=uniform(gen);
        double zz=0.0, uu=0.0;
        for(int i=0;i<n;i++) zz+=(double)(z[i]*z[i]);
        for(int i=0;i<n;i++) uu+=u[i];
        variance+=zz/n; mean+=uu/n;
    }
    printf("variance x100 = %.0f, mean x100 = %.0f\n", variance*25.0, mean*25.0);
}
