#include <chrono>
#include <cstring>
#include <iostream>
#include <random>
#define main photon_worker_main_for_sampling_probe
#include "../src/convert_unlock.cpp"
#undef main

int main() {
    int cases = 0;
    int path_fast = 0;
    int path_fallback = 0;
    std::mt19937 rng(1216);
    std::normal_distribution<float> norm;
    for (const size_t size : {3u,128u,513u,1024u,4096u,8192u,131072u}) {
        for (const int distribution : {0,1,2,3,4}) {
            std::vector<float> logits(size);
            for (size_t i=0;i<size;++i) {
                if (distribution==0) logits[i] = norm(rng);
                if (distribution==1) logits[i] = 5.f*norm(rng);
                if (distribution==2) logits[i] = 1.0f; // cutoff tie
                if (distribution==3) logits[i] = i%17 ? std::floor(2.f*norm(rng))
                    : -std::numeric_limits<float>::infinity();
                if (distribution==4) logits[i] = -std::log(float(i+1))*3.f;
            }
            for (const float tau : {0.001f,0.025f,0.2f,0.9f,0.999999f,1.f}) {
                for (const float temp : {0.35f,1.0f,1.9f}) {
                    TopPPartitionStats used;
                    const auto off=softmax_top_p(logits,temp,tau);
                    const auto on=softmax_top_p(logits,temp,tau,&used);
                    if (off.size()!=on.size() || std::memcmp(off.data(),on.data(),off.size()*sizeof(double))) {
                        std::cerr<<"probability mismatch: size "<<size<<" regime "<<distribution
                            <<" (top_p="<<tau<<",temp="<<temp<<")\n";
                        return 1;
                    }
                    path_fast += used.fast;
                    path_fallback += used.fallback;
                    ++cases;
                }
            }
        }
    }
    if (!path_fast || !path_fallback) return 2;
    std::cout << cases << " bitwise paired probability vectors. prefix="<<path_fast
              <<" fallback="<<path_fallback<<" no-cutoff="<<(cases-path_fast-path_fallback)<<"\n";
}
