#pragma once

#include "dmrg/plan/memory.hpp"
#include "dmrg/plan/step_calls.hpp"
#include "dmrg/plan/step_output.hpp"

#include <limits>
#include <thrust/copy.h>
#include <thrust/fill.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

namespace vibemaquis::plan {

struct StepReuseRow {
    Word input = 0, source_first = 0, sources = 0, consumer_first = 0, consumer_count = 0;
    bool cached = false;
    bool operator==(const StepReuseRow&) const = default;
};
struct StepConsumerRow {
    Word target = 0, column = 0, coefficient = 0, transformed_column = 0;
    bool operator==(const StepConsumerRow&) const = default;
};
struct StepLaunchVariant {
    Word stage = 0, transpose_a = 0, transpose_b = 0, alpha = as_word(1.), beta = as_word(0.),
         stride_a = 0, stride_b = 0, stride_c = 0;
    VM_PLAN_FN bool operator==(const StepLaunchVariant&) const = default;
};
static_assert(sizeof(StepReuseRow) == 48 && sizeof(StepConsumerRow) == 32 &&
              sizeof(StepLaunchVariant) == 64);

struct StepCompleteRound {
    Word reader = 0, slot = 0, elements = 0;
    StepRankSet active{};
    Word first = 0, count = 0;
    bool operator==(const StepCompleteRound&) const = default;
};
struct StepOutputFrame {
    Word elements = 0, first = 0, count = 0;
    VM_PLAN_FN bool operator==(const StepOutputFrame&) const = default;
};
struct StepOutputSchedule {
    const Word *order = nullptr, *round = nullptr, *offset = nullptr;
    const StepOutputFrame* frames = nullptr;
    Word output_count = 0, frame_count = 0;
    const StepOutputRoute* routes = nullptr;
    const Word* active = nullptr;
    Word active_words = 0;
};
namespace step_schedule_detail {
inline constexpr Word index_limit = Word(std::numeric_limits<Index>::max());
inline constexpr Word integer_limit = Word(std::numeric_limits<int>::max());
struct VariantLess {
    VM_PLAN_FN bool operator()(const StepLaunchVariant& a, const StepLaunchVariant& b) const {
        const Word av[]{a.stage, a.transpose_a, a.transpose_b, a.alpha, a.beta},
            bv[]{b.stage, b.transpose_a, b.transpose_b, b.alpha, b.beta};
        for (unsigned i = 0; i < 5; ++i)
            if (av[i] != bv[i])
                return av[i] < bv[i];
        return false;
    }
};
} // namespace step_schedule_detail

// Pack whole producer batches into shared frames, regardless of reader or contributor set.
template <class Execution, class Scratch, class Arena>
StepOutputSchedule step_output_schedule(const Execution& x, const StepOutputRoute* routes,
                                        Word count, Word devices, const Word* active,
                                        Word active_words, Word base_cap, Word merged_cap,
                                        const StepCompleteRound* base, Word base_count,
                                        Scratch& scratch, Arena& arena) {
    if (!devices || !base_cap || merged_cap < base_cap ||
        count > Word(std::numeric_limits<Index>::max()) || base_count > count)
        throw std::invalid_argument("invalid home step output schedule extent");
    auto* bad = scratch.template get<Word>(1);
    x.zero(bad, sizeof(Word));
    each(x, Index(count), [=] VM_PLAN_FN(Index i) {
        if (Word(i) < base_count) {
            const auto batch = base[i];
            if (batch.reader >= devices || batch.first > count ||
                batch.count > count - batch.first ||
                (batch.elements > base_cap &&
                 (batch.count != 1 || batch.elements != routes[batch.first].target.rows *
                                                            routes[batch.first].target.cols)))
                atomic_max(bad, Word{1});
        }
        const auto r = routes[i];
        const auto set = r.active;
        const Word width = (devices - 1) / 64 + 1;
        const bool valid = set.first <= active_words && set.words <= active_words - set.first &&
                           (!set.words || set.words == width);
        if (!valid) {
            atomic_max(bad, Word{1});
            return;
        }
        const bool extra =
            set.words && devices % 64 && (active[set.first + set.words - 1] >> (devices % 64));
        if (r.target.owner >= devices || extra ||
            (r.target.cols && r.target.rows > gpu_home_none / r.target.cols) ||
            (!r.direct && r.active.count(active) &&
             (!r.target.present || !r.target.rows || !r.target.cols)))
            atomic_max(bad, Word{1});
    });
    if (x.read(bad))
        throw std::invalid_argument("complete home step output exceeds its canonical batch");
    auto* totals = scratch.template get<Word>(2);
    x.zero(totals, 2 * sizeof(Word));
    auto* batches = scratch.template get<StepOutputFrame>(Index(base_count));
    auto* network_order = scratch.template get<Word>(Index(count));
    auto* round = arena.template get<Word>(Index(count));
    auto* offset = arena.template get<Word>(Index(count));
    thrust::fill(x.policy(), round, round + count, gpu_home_none);
    x.zero(offset, Index(count * sizeof(Word)));
    each(x, 1, [=] VM_PLAN_FN(Index) {
        Word n = 0, position = 0;
        for (Word b = 0; b < base_count; ++b) {
            const auto source = base[b];
            if (source.active.count(active) == Word(source.active.contains(active, source.reader)))
                continue;
            if (!n || source.elements > merged_cap ||
                batches[n - 1].elements > merged_cap - source.elements) {
                batches[n] = {0, position, 0};
                ++n;
            }
            auto& target = batches[n - 1];
            Word at = target.elements;
            for (Word i = source.first; i < source.first + source.count; ++i) {
                const Word id = i;
                network_order[position++] = id;
                round[id] = n - 1;
                offset[id] = at;
                at += routes[id].target.rows * routes[id].target.cols;
            }
            target.elements = at;
            target.count += source.count;
        }
        totals[0] = n;
        totals[1] = position;
    });
    const auto sizes = x.read(totals, 2);
    auto* packed_order = arena.template get<Word>(Index(sizes[1]));
    auto* packed_batches = arena.template get<StepOutputFrame>(Index(sizes[0]));
    x.copy(packed_order, network_order, Index(sizes[1] * sizeof(Word)));
    x.copy(packed_batches, batches, Index(sizes[0] * sizeof(StepOutputFrame)));
    return {packed_order, round,  offset, packed_batches, sizes[1],
            sizes[0],     routes, active, active_words};
}

// Ephemeral numerical description emitted by a reuse/consumer visitor, never a command list.
struct StepGemmEmission {
    StepLaunchVariant variant;
    Word round = 0, batch = 0, m = 0, n = 0, k = 0, lda = 0, ldb = 0, ldc = 0, multiplicity = 1,
         write_key = gpu_home_none, write_stride = 0;
    const double *a = nullptr, *b = nullptr;
    double* c = nullptr;
};
struct StepDirectCalls {
    Calls calls;
    const StepLaunchVariant* variants = nullptr;
    Word variant_count = 0, entries = 0;
    double flops = 0;
};
namespace step_schedule_detail {
VM_PLAN_FN inline bool valid(const StepGemmEmission& g) {
    constexpr Word limit = integer_limit;
    return g.m && g.n && g.k && g.m <= limit && g.n <= limit && g.k <= limit && g.lda <= limit &&
           g.ldb <= limit && g.ldc <= limit && g.lda >= (g.variant.transpose_a ? g.k : g.m) &&
           g.ldb >= (g.variant.transpose_b ? g.n : g.k) && g.ldc >= g.m &&
           g.variant.transpose_a <= 1 && g.variant.transpose_b <= 1 && g.a && g.b && g.c;
}
struct Count {
    Word entries = 0;
    bool bad = false;
    VM_PLAN_FN void operator()(const StepGemmEmission& g) {
        if (!g.m || !g.n || !g.multiplicity)
            return;
        const Word blocks = GemmBlocks{g.m, g.n}.count(), limit = index_limit;
        if (!valid(g) || blocks > limit / g.multiplicity ||
            entries > limit - blocks * g.multiplicity) {
            bad = true;
            return;
        }
        entries += blocks * g.multiplicity;
    }
};
struct SaturatingAdd {
    VM_PLAN_FN Word operator()(Word a, Word b) const {
        constexpr Word limit = index_limit;
        return a > limit || b > limit - a ? limit + 1 : a + b;
    }
};
struct Fill {
    CallKey* keys;
    StepLaunchVariant* variants;
    const double **a, **b;
    double** c;
    Word *written, at;
    VM_PLAN_FN void operator()(const StepGemmEmission& g) {
        if (!g.m || !g.n || !g.multiplicity)
            return;
        const GemmBlocks blocks{g.m, g.n};
        for (Word tile = 0; tile < blocks.count(); ++tile) {
            const auto z = blocks[tile];
            for (Word j = 0; j < g.multiplicity; ++j) {
                auto variant = g.variant;
                variant.stride_a = variant.stride_b = variant.stride_c = 0;
                variants[at] = variant;
                keys[at] = {{g.round, g.batch, 0, 0, z.m, z.n, g.k, g.lda, g.ldb, g.ldc,
                             g.variant.transpose_b, g.variant.alpha}};
                a[at] =
                    g.a + j * g.variant.stride_a + (g.variant.transpose_a ? z.row * g.lda : z.row);
                b[at] = g.b + j * g.variant.stride_b +
                        (g.variant.transpose_b ? z.column : z.column * g.ldb);
                c[at] = g.c + j * g.variant.stride_c + z.row + z.column * g.ldc;
                written[at] = g.write_key == gpu_home_none ? reinterpret_cast<Word>(c[at])
                                                           : g.write_key + j * g.write_stride;
                ++at;
            }
        }
    }
};
} // namespace step_schedule_detail

// Emit directly into the common key/pointer tables; emit(i,sink) must be pure and device-callable.
template <class Execution, class Emitter, class Scratch, class Arena>
StepDirectCalls step_direct_calls(const Execution& x, Word units, Emitter emit, Scratch& scratch,
                                  Arena& arena) {
    if (units > Word(std::numeric_limits<Index>::max()))
        throw std::overflow_error("home step emission unit count overflows");
    auto* counts = scratch.template get<Word>(Index(units + 1));
    auto* first = scratch.template get<Word>(Index(units + 1));
    auto* bad = scratch.template get<Word>(1);
    x.zero(bad, sizeof(Word));
    x.zero(counts + units, sizeof(Word));
    each(x, Index(units), [=] VM_PLAN_FN(Index i) {
        step_schedule_detail::Count sink;
        emit(Word(i), sink);
        counts[i] = sink.entries;
        if (sink.bad)
            atomic_max(bad, Word{1});
    });
    const auto entries = thrust::reduce(x.policy(), counts, counts + units, Word{0},
                                        step_schedule_detail::SaturatingAdd{});
    if (x.read(bad) || entries > Word(std::numeric_limits<Index>::max()))
        throw std::invalid_argument("invalid home step GEMM emission or entry overflow");
    thrust::exclusive_scan(x.policy(), counts, counts + units + 1, first);
    auto* keys = scratch.template get<CallKey>(Index(entries));
    auto* variants = scratch.template get<StepLaunchVariant>(Index(entries));
    auto** a = scratch.template get<const double*>(Index(entries));
    auto** b = scratch.template get<const double*>(Index(entries));
    auto** c = scratch.template get<double*>(Index(entries));
    auto* written = scratch.template get<Word>(Index(entries));
    each(x, Index(units), [=] VM_PLAN_FN(Index i) {
        step_schedule_detail::Fill sink{keys, variants, a, b, c, written, first[i]};
        emit(Word(i), sink);
    });
    auto* unique = scratch.template get<StepLaunchVariant>(Index(entries));
    x.copy(unique, variants, Index(entries * sizeof(StepLaunchVariant)));
    thrust::sort(x.policy(), unique, unique + entries, step_schedule_detail::VariantLess{});
    const Word variant_count = Word(thrust::unique(x.policy(), unique, unique + entries) - unique);
    each(x, Index(entries), [=] VM_PLAN_FN(Index i) {
        Word lo = 0, hi = variant_count;
        const step_schedule_detail::VariantLess before;
        while (lo < hi) {
            const Word mid = lo + (hi - lo) / 2;
            if (before(unique[mid], variants[i]))
                lo = mid + 1;
            else
                hi = mid;
        }
        keys[i].w[2] = lo;
    });
    call_detail::assign_waves(x, keys, written, 0, Index(entries), scratch);
    StepDirectCalls result;
    auto* retained_variants = arena.template get<StepLaunchVariant>(Index(variant_count));
    x.copy(retained_variants, unique, Index(variant_count * sizeof(StepLaunchVariant)));
    result.variants = retained_variants;
    result.variant_count = variant_count;
    result.entries = entries;
    list_calls(x, keys, a, b, c, Index(entries), result.calls, scratch, false);
    auto** retained_a = arena.template get<const double*>(Index(entries));
    auto** retained_b = arena.template get<const double*>(Index(entries));
    auto** retained_c = arena.template get<double*>(Index(entries));
    x.copy(retained_a, result.calls.a, Index(entries * sizeof(double*)));
    x.copy(retained_b, result.calls.b, Index(entries * sizeof(double*)));
    x.copy(retained_c, result.calls.c, Index(entries * sizeof(double*)));
    result.calls.a = retained_a;
    result.calls.b = retained_b;
    result.calls.c = retained_c;
    for (std::size_t i = 0; i < result.calls.keys.size(); ++i) {
        const auto* k = result.calls.keys[i].w;
        result.flops +=
            2. * double(k[4]) * double(k[5]) * double(k[6]) * double(result.calls.count[i]);
    }
    return result;
}
} // namespace vibemaquis::plan
