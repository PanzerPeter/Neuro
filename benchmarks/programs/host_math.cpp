// The host_math benchmark in plain C++: the same 40 rounds of the exact GELU, tanh and exp
// over a float vector, through the C library's erff, tanhf and expf, and the same checksum.

#include <cmath>
#include <cstdio>
#include <vector>
int main(){
    const int n=1048576;
    std::vector<float> x(n), gelu(n), squashed(n), grown(n);
    for(int i=0;i<n;i++) x[i]=(float)(i%8192)*0.001f-4.0f;
    double checksum=0.0;
    for(int r=0;r<40;r++){
        x[r]=x[r]+0.25f;
        for(int i=0;i<n;i++) gelu[i]=x[i]*(std::erf(x[i]*0.70710677f)+1.0f)*0.5f;
        for(int i=0;i<n;i++) squashed[i]=std::tanh(x[i]);
        for(int i=0;i<n;i++) grown[i]=std::exp(x[i]*0.5f);
        int at=(r*7919)%n;
        checksum+=(double)gelu[at]+(double)squashed[at+1]+(double)grown[at+2];
    }
    printf("checksum = %.3f\n", checksum);
}
