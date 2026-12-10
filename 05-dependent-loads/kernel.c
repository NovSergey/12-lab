#include <stddef.h>
#include <stdint.h>
uint64_t walk_serial(const uint64_t *next, const uint64_t *heads, size_t steps) {
    uint64_t sum = 0;
    for (size_t chain = 0; chain < 4; ++chain) {
        uint64_t index = heads[chain];
        for (size_t i = 0; i < steps; ++i) {
            index = next[index];
            sum += index;
        }
    }
    return sum;
}
uint64_t walk_four(const uint64_t *next, const uint64_t *heads, size_t steps) {
    uint64_t a = heads[0], b = heads[1], c = heads[2], d = heads[3];
    uint64_t sa = 0, sb = 0, sc = 0, sd = 0;
    for (size_t i = 0; i < steps; ++i) {
        a = next[a]; b = next[b]; c = next[c]; d = next[d];
        sa += a; sb += b; sc += c; sd += d;
    }
    return sa+sb+sc+sd;
}
