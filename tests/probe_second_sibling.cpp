// Mechanism-level sanity check for the same stochastic helper used by the native worker.
#define main photon_worker_main_for_sibling_test
#include "../src/convert_unlock.cpp"
#undef main
#include <array>
#include <cmath>
#include <iostream>

int main() {
    constexpr int draws = 100000;
    const std::array<std::pair<std::vector<double>, std::vector<double>>, 4> cases{{
        {{.04, .08, .55, .33}, {.30, .25, .35, .10}},
        {{.42, .00, .52, .06}, {.03, .18, .55, .24}},
        {{.34, .17, .13, .36}, {1.0, .00, .00, .00}},
        {{.34, .17, .13, .36}, {.34, .17, .13, .36}},
    }};
    for (size_t c = 0; c < cases.size(); ++c) {
        const auto & [p, q] = cases[c];
        std::mt19937_64 rng(56004+c);
        std::uniform_real_distribution<double> unit(0.0,1.0);
        std::array<int,4> tally{};
        size_t proposed=0, accepted=0;
        for (int i=0; i<draws; ++i) {
            const auto first=sample_categorical(q,rng);
            const auto id = q[first] > 0 && unit(rng)*q[first] <= p[first]
                ? first : second_sibling_or_residual(p,q,first,rng,proposed,accepted);
            if (id<0 || id>=4) return 20;
            ++tally[id];
        }
        for (size_t i=0;i<tally.size();++i) {
            const auto err = std::abs(tally[i]-draws*p[i]);
            const auto sigma = std::sqrt(draws*p[i]*(1.0-p[i]));
            if (err>7*sigma+2 || (p[i]==0.0 && tally[i])) return 21;
            std::cout << tally[i] << ' ';
        }
        if ((c<2 && (!proposed || !accepted)) || (c>=2 && (proposed || accepted))) return 22;
        std::cout << "; proposed="<<proposed<<" accepted="<<accepted<<" / "<<draws<<'\n';
    }
}
