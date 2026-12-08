#pragma once

#include "dmrg/plan/gpu_home_action_calls.hpp"

namespace vibemaquis::plan {
// Schedule offsets address the once-per-bond single and scalar caches.
struct GpuHomeReadPlacement {
    Word kind = 0, offset = 0; // 0 local, 1 cached single, 2 cached scalar.
};
struct GpuHomeCallBinding {
    const GpuHomeReadPlacement *a = nullptr, *b = nullptr;
    double* storage[2] = {};
    double *mix = nullptr, *cached_singles = nullptr, *cached_scalars = nullptr, *zero = nullptr;
    Word rank = 0, vector_elements = 0, mix_elements = 0, single_elements = 0, scalar_elements = 0,
         zero_elements = 0;
    // Unique rows sorted by (reader,original mix block,column,offset,leading dimension).
    Table mixed_columns;
};
namespace gpu_home_bind_detail {
VM_PLAN_FN inline bool contains(const double* base, Word size, const double* pointer, Word count) {
    const auto a = reinterpret_cast<std::uintptr_t>(base),
               p = reinterpret_cast<std::uintptr_t>(pointer);
    return p >= a && (p - a) % sizeof(double) == 0 && (p - a) / sizeof(double) <= size &&
           count <= size - (p - a) / sizeof(double);
}
VM_PLAN_FN inline Word extent(Word ld, Word rows, Word cols, Word* error) {
    if (!rows || !cols || ld < rows || (cols > 1 && ld > (gpu_home_none - rows) / (cols - 1))) {
        atomic_max(error, Word{1});
        return 0;
    }
    return ld * (cols - 1) + rows;
}
VM_PLAN_FN inline bool in_buffers(const NativeActionView& native, const ActionShare& share,
                                  const ActionArenas& at, const GpuHomeCallBinding& binding,
                                  const double* pointer, Word elements) {
    for (unsigned side = 0; side < 2; ++side)
        if (contains(binding.storage[side], native.layout[side].elements[binding.rank], pointer,
                     elements))
            return true;
    return contains(at[0], binding.vector_elements, pointer, elements) ||
           contains(at[1], binding.vector_elements, pointer, elements) ||
           contains(at[4], share.partial_elements, pointer, elements) ||
           contains(at[5], share.stage_elements, pointer, elements) ||
           contains(at[6], Word(share.weights_count), pointer, elements) ||
           contains(binding.mix, binding.mix_elements, pointer, elements) ||
           contains(binding.cached_singles, binding.single_elements, pointer, elements) ||
           contains(binding.cached_scalars, binding.scalar_elements, pointer, elements) ||
           contains(binding.zero, binding.zero_elements, pointer, elements);
}
VM_PLAN_FN inline Word operand(GpuHomeGemm& call, bool first, const NativeActionView& native,
                               const ActionShare& share, const ActionArenas& at,
                               const GpuHomeCallBinding& binding, GpuHomeReadPlacement placement,
                               Word* error) {
    const double* pointer = first ? call.a : call.b;
    Word leading = 0;
    const bool canonical = first ? call.canonical_a : call.canonical_b;
    const bool flat = first ? call.flat_a : call.flat_b;
    auto& ld = call.key.w[first ? 7 : 8];
    auto& transposed = call.key.w[first ? 2 : 10];
    const auto found = gpu_home_operand_at(native, at, pointer, call.slabs[first ? 0 : 1], error);
    if (found.present) {
        const auto& view = native.layout[found.side].member(found.slab, found.member);
        leading = view.present ? view.leading_dimension : 0;
        const bool interleaved = native.kind[found.side][found.slab] == 1;
        const bool projected = canonical && (native.kind[found.side][found.slab] == 2 ||
                                             native.kind[found.side][found.slab] == 4);
        if (found.column && !interleaved && !projected) {
            atomic_max(error, Word{2});
            return 0;
        }
        if (!view.present) {
            pointer = binding.zero;
            call.key.w[11] = as_word(0.0);
        } else {
            if (view.owner != binding.rank) {
                if (gpu_home_pair_family(Word(view.identity.family)) || !placement.kind ||
                    found.column) {
                    atomic_max(error, Word{3});
                    return 0;
                }
                const bool single = gpu_home_single_family(Word(view.identity.family));
                if ((placement.kind == 1) != single || placement.kind > 2) {
                    atomic_max(error, Word{4});
                    return 0;
                }
                pointer =
                    (single ? binding.cached_singles : binding.cached_scalars) + placement.offset;
            } else {
                if (placement.kind) {
                    atomic_max(error, Word{5});
                    return 0;
                }
                pointer = binding.storage[found.side] + view.offset +
                          found.column * view.leading_dimension;
            }
            call.key.w[11] = as_word(as_double(call.key.w[11]) * view.scale);
        }
        transposed ^= Word(view.transposed && !canonical);
        if (interleaved && !flat && view.present && call.key.w[1] == 2)
            ld = view.leading_dimension;
        if (!interleaved && !flat) {
            const Word rows = first ? (transposed ? call.key.w[6] : call.key.w[4])
                                    : (transposed ? call.key.w[5] : call.key.w[6]);
            ld = view.present ? view.leading_dimension : (rows ? rows : 1);
        }
    } else {
        if (placement.kind) {
            atomic_max(error, Word{6});
            return 0;
        }
        const auto address = reinterpret_cast<std::uintptr_t>(pointer),
                   base = reinterpret_cast<std::uintptr_t>(at[7]);
        if (address >= base && (address - base) / sizeof(double) < share.mix_elements) {
            const Word offset = (address - base) / sizeof(double);
            bool resolved = false;
            for (Index r = 0; r < share.mix_region_count; ++r) {
                const auto* region = share.mix_regions + r * 3;
                const auto* block =
                    native.action.mix_blocks + region[0] * action_detail::mix_block_words;
                const Word side = block[0] ? 0 : 1;
                const auto slab = action_detail::slab_dims(native.action, side, block[1]);
                const Word size = slab.rows * slab.cols * (region[2] - region[1]);
                if (offset < share.mix_region_at[r] || offset - share.mix_region_at[r] >= size)
                    continue;
                const Word local = region[1] + (offset - share.mix_region_at[r]) / slab.rows;
                const Word begin = native.mix_column_begin[region[0]],
                           end = native.mix_column_begin[region[0] + 1];
                if (begin != end && local >= end - begin) {
                    atomic_max(error, Word{7});
                    return 0;
                }
                const Word column = begin == end ? local : native.mix_columns[begin + local];
                const Word original = native.original_mix[region[0]];
                Word lo = 0, hi = Word(binding.mixed_columns.count);
                while (lo < hi) {
                    const Word m = lo + (hi - lo) / 2;
                    const auto* row = binding.mixed_columns.rows + m * 5;
                    const bool less =
                        row[0] < binding.rank ||
                        (row[0] == binding.rank &&
                         (row[1] < original || (row[1] == original && row[2] < column)));
                    if (less)
                        lo = m + 1;
                    else
                        hi = m;
                }
                if (lo >= Word(binding.mixed_columns.count)) {
                    atomic_max(error, Word{8});
                    return 0;
                }
                const auto* row = binding.mixed_columns.rows + lo * 5;
                if (row[0] != binding.rank || row[1] != original || row[2] != column) {
                    atomic_max(error, Word{8});
                    return 0;
                }
                leading = row[4];
                pointer = binding.mix + row[3];
                ld = row[4];
                resolved = true;
                break;
            }
            if (!resolved) {
                atomic_max(error, Word{9});
                return 0;
            }
        }
    }
    if (first)
        call.a = pointer;
    else
        call.b = pointer;
    return leading;
}
} // namespace gpu_home_bind_detail

// Canonical views, dependency placements and grouping stay on the supplied execution stream.
template <class Execution, class Arena>
Calls gpu_home_bind_calls(const Execution& execution, const NativeActionView& native,
                          const ActionShare& share, const ActionArenas& at,
                          GpuHomeActionCalls calls, const GpuHomeCallBinding& binding,
                          Arena& arena) {
    if (binding.rank >= native.layout[0].devices || binding.rank >= native.layout[1].devices ||
        binding.mixed_columns.width != 5 || calls.count < 0 ||
        (calls.count && (!binding.a || !binding.b)))
        throw std::invalid_argument("invalid home call binding geometry");
    auto* keys = arena.template get<CallKey>(calls.count);
    auto** a = arena.template get<const double*>(calls.count);
    auto** b = arena.template get<const double*>(calls.count);
    auto** c = arena.template get<double*>(calls.count);
    auto* errors = arena.template get<Word>(1);
    execution.zero(errors, sizeof(Word));
    each(execution, calls.count, [=] VM_PLAN_FN(Index i) {
        auto call = calls.at(i, native, at, errors);
        gpu_home_bind_detail::operand(call, true, native, share, at, binding, binding.a[i], errors);
        gpu_home_bind_detail::operand(call, false, native, share, at, binding, binding.b[i],
                                      errors);
        const auto* k = call.key.w;
        const Word ae = gpu_home_bind_detail::extent(k[7], k[2] ? k[6] : k[4], k[2] ? k[4] : k[6],
                                                     errors),
                   be = gpu_home_bind_detail::extent(k[8], k[10] ? k[5] : k[6], k[10] ? k[6] : k[5],
                                                     errors),
                   ce = gpu_home_bind_detail::extent(k[9], k[4], k[5], errors);
        if (!gpu_home_bind_detail::in_buffers(native, share, at, binding, call.a, ae) ||
            !gpu_home_bind_detail::in_buffers(native, share, at, binding, call.b, be) ||
            !gpu_home_bind_detail::in_buffers(native, share, at, binding, call.c, ce))
            atomic_max(errors, Word{10});
        keys[i] = call.key;
        a[i] = call.a;
        b[i] = call.b;
        c[i] = call.c;
    });
    if (const Word error = execution.read(errors))
        throw std::logic_error("invalid home call binding, canonical span, or buffer range: " +
                               std::to_string(error));
    Calls out;
    list_calls(execution, keys, a, b, c, calls.count, out, arena, true);
    return out;
}
extern template Calls gpu_home_bind_calls(const HostExecution&, const NativeActionView&,
                                          const ActionShare&, const ActionArenas&,
                                          GpuHomeActionCalls, const GpuHomeCallBinding&,
                                          HostArena&);
} // namespace vibemaquis::plan
