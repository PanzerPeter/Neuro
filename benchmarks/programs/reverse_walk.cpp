// Reverse-iteration throughput: fill a vector, then sweep it repeatedly from the
// last element with reverse iterators. Each element is weighted by how many came
// before it in the walk, so the result depends on the order, and the XOR against
// the outer counter stops the repeat loop from being folded.

#include <cstdio>
#include <vector>
long long work(int n){
    std::vector<long long> v;
    for(int i=0;i<n;i++) v.push_back((long long)i % 97);
    long long acc=0;
    for(long long r=0;r<7000;r++){
        long long k=0;
        for(auto it=v.rbegin(); it!=v.rend(); ++it){ acc+=(*it^r)*k; k++; }
    }
    return acc;
}
int main(){ printf("acc = %lld\n", work(50000)); }
