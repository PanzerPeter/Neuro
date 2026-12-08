// The row_reduce benchmark in plain C++: the same 200 rounds of a row sum and a row max
// over a [4096, 1024] float matrix, and the same checksum.

#include <cstdio>
#include <vector>
int main(){
    const int n=4096, m=1024;
    std::vector<float> x((size_t)n*m), sums(n), maxes(n);
    for(int i=0;i<n;i++) for(int j=0;j<m;j++) x[(size_t)i*m+j]=(float)((i*7+j*3)%4);
    long long checksum=0;
    for(int r=0;r<200;r++){
        x[(size_t)r*m+r]=5.0f;
        for(int i=0;i<n;i++){
            const float* row=&x[(size_t)i*m];
            float s=0.0f, mx=row[0];
            for(int j=0;j<m;j++){ s+=row[j]; if(row[j]>mx) mx=row[j]; }
            sums[i]=s; maxes[i]=mx;
        }
        checksum+=(long long)sums[r]+(long long)maxes[r+1];
    }
    printf("checksum = %lld\n", checksum);
}
