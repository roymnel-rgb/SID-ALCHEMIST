// Thin C ABI over libresidfp (cycle-exact MOS 6581 / 8580 emulation).
#include <cstddef>
#include <cstdint>
#include <new>
#include "residfp/residfp.h"

using reSIDfp::residfp;

static residfp *make(int model, double clock_hz, double rate, double curve)
{
    residfp *sid = nullptr;
    try {
        sid = new residfp();
        sid->setChipModel(model == 8580 ? reSIDfp::CSG8580 : reSIDfp::MOS6581);
        sid->setCombinedWaveforms(reSIDfp::AVERAGE);
        if (!sid->setSamplingParameters(clock_hz, reSIDfp::RESAMPLE, rate)) {
            delete sid;
            return nullptr;
        }
        if (model == 8580) sid->setFilter8580Curve(curve);
        else sid->setFilter6581Curve(curve);
        sid->reset();
    } catch (...) {
        delete sid;
        return nullptr;
    }
    return sid;
}

extern "C" {

void *sid_create(int model, double clock_hz, double rate, double curve)
{
    return make(model, clock_hz, rate, curve);
}
void sid_destroy(void *h) { delete static_cast<residfp *>(h); }
void sid_write(void *h, int reg, int val) { static_cast<residfp *>(h)->write(reg, (unsigned char)val); }
int sid_read(void *h, int reg) { return static_cast<residfp *>(h)->read(reg); }

// Advance the chip, appending samples to out. Returns the sample count, -1 on overflow.
long sid_clock(void *h, uint64_t cycles, short *out, long capacity)
{
    residfp *sid = static_cast<residfp *>(h);
    short tmp[4096];
    long n = 0;
    while (cycles) {
        unsigned int step = cycles > 2000 ? 2000u : (unsigned int)cycles;
        int got = sid->clock(step, tmp);
        if (n + got > capacity) return -1;
        for (int i = 0; i < got; i++) out[n++] = tmp[i];
        cycles -= step;
    }
    return n;
}

// Play a time-ordered register write stream, exactly as a C64 player routine would.
long sid_render(void *h, const uint64_t *cycle, const uint8_t *reg, const uint8_t *val,
                size_t n_events, uint64_t total_cycles, short *out, long capacity)
{
    residfp *sid = static_cast<residfp *>(h);
    uint64_t now = 0;
    long n = 0;
    for (size_t i = 0; i <= n_events; i++) {
        uint64_t target = i < n_events ? cycle[i] : total_cycles;
        if (target > total_cycles) target = total_cycles;
        if (target > now) {
            long got = sid_clock(h, target - now, out + n, capacity - n);
            if (got < 0) return -1;
            n += got;
            now = target;
        }
        if (i < n_events) sid->write(reg[i], val[i]);
    }
    return n;
}

}
