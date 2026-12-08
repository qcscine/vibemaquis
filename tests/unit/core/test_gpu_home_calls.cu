#include "dmrg/backend/cuda/gpu_node.hpp"
#include "dmrg/plan/gpu_home_action_bind.hpp"

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <set>
#include <tuple>

namespace {
using namespace vibemaquis::plan;
using vibemaquis::OperatorFamily;
template <class Execution, class Arena>
std::vector<GpuHomeGemm> emission_fixture(const Execution& execution, Arena& arena, unsigned test,
                                          double* data) {
    const auto upload = [&](const auto& values) {
        using T = typename std::decay_t<decltype(values)>::value_type;
        auto* out = arena.template get<T>(Index(values.size()));
        execution.copy(out, values.data(), Index(values.size() * sizeof(T)));
        return out;
    };
    const std::array<Word, 6> slab{0, 0, 2, 3, 4, 0};
    const std::array<Word, 2> begin{0, 4};
    std::array<MemberView, 4> members{};
    const std::array<unsigned, 1> kind{test == 1 ? 2U : test >= 5 && test <= 6 ? 3U : 4U};
    const std::array<Word, 1> tile_rows{5};
    for (Word m = 0; m < 4; ++m) {
        auto& view = members[m];
        view.present = !(test == 4 && m == 1);
        view.owner = 0;
        view.offset = 2 * m;
        view.rows = 2;
        view.cols = 3;
        view.leading_dimension = test == 3 ? 12 : 8;
        view.transposed = test == 1;
        view.scale = 1;
    }
    NativeActionView native;
    const std::array<Word, action_detail::part_words> part{};
    native.parts.parts = upload(part);
    native.parts.count = 1;
    native.action.slabs[0] = {upload(slab), 1, 6};
    native.layout[0].slab_begin = upload(begin);
    native.layout[0].members = upload(members);
    native.kind[0] = upload(kind);
    native.tile_rows[0] = upload(tile_rows);
    std::array<Word, 20> row{0, 5, 12, 2, 0, 0, 0, 5, 0, 2, 0, 8, 0, 5, 0, 5, 0, 1, 0, 0};
    unsigned phase = 1;
    if (test == 0 || test >= 7) {
        phase = 3;
        row[9] = 0;
        row[17] = 2;
        row[8] = 1;
        row[12] = 2;
        row[16] = 3;
        if (test >= 7) {
            row[18] = 3;
            row[19] = 6;
            row[2] = test == 7 ? 12 : 6;
        }
    } else if (test == 5) {
        phase = 2;
        row[1] = 3;
        row[2] = 10;
        row[3] = 7;
        row[5] = 2;
        row[9] = 5;
    } else if (test == 6) {
        phase = 2;
        row[1] = 3;
        row[2] = 5;
        row[3] = 7;
    }
    ActionShare share;
    share.chunks = 1;
    for (auto& first : share.chunk_first)
        first = {0, 0};
    share.chunk_first[phase - 1] = {0, 1};
    share.gemms[phase] = upload(row);
    share.gemm_count[phase] = 1;
    ActionArenas at{};
    at[0] = data + 64;
    at[2] = data;
    at[5] = data + 128;
    const auto calls = gpu_home_action_calls(execution, native, share, at, arena);
    auto* expanded = arena.template get<GpuHomeGemm>(calls.count);
    each(execution, calls.count,
         [=] VM_PLAN_FN(Index i) { expanded[i] = calls.at(i, native, at); });
    const auto result = execution.read(expanded, calls.count);
    execution.sync();
    return result;
}
void check_emission(vibemaquis::plan::DeviceExecution execution, vibemaquis::gpu_run::Arena& device,
                    double* data) {
    constexpr std::array<Index, 9> counts{2, 1, 1, 3, 4, 2, 1, 3, 2};
    for (unsigned test = 0; test < counts.size(); ++test) {
        HostArena host;
        const auto expected = emission_fixture(HostExecution{}, host, test, data);
        const auto actual = emission_fixture(execution, device, test, data);
        if (Index(expected.size()) != counts[test] || actual.size() != expected.size())
            throw std::runtime_error("GPU home emission fixture count differs at case " +
                                     std::to_string(test));
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const auto& a = actual[i];
            const auto& b = expected[i];
            if (!std::equal(a.key.w, a.key.w + 12, b.key.w) || a.a != b.a || a.b != b.b ||
                a.c != b.c || a.canonical_a != b.canonical_a || a.canonical_b != b.canonical_b ||
                a.flat_a != b.flat_a || a.flat_b != b.flat_b)
                throw std::runtime_error("Host/Device owner emitted descriptor differs");
        }
        const auto& call = actual.front();
        if (test == 1 &&
            (call.key.w[4] != 12 || call.key.w[5] != 5 || !call.key.w[10] || !call.canonical_a))
            throw std::runtime_error("fat canonical projection was not emitted");
        if (test == 3 && (actual[1].b != data + 8 || actual[2].c != data + 128 + 40))
            throw std::runtime_error(
                "noncompact projection used physical instead of virtual stride");
        if (test == 5 && (call.key.w[5] != 5 || actual[1].b != data + 128 + 35 || call.flat_a))
            throw std::runtime_error("canonical stage-2 tiles were not emitted");
    }
}
template <class Execution, class Arena>
Calls binding_fixture(const Execution& execution, Arena& arena, unsigned test, double* data) {
    const auto upload = [&](const auto& values) {
        using T = typename std::decay_t<decltype(values)>::value_type;
        auto* out = arena.template get<T>(Index(values.size()));
        execution.copy(out, values.data(), Index(values.size() * sizeof(T)));
        return out;
    };
    const std::array<Word, 6> slab{0, 0, 2, 3, 1, 0};
    const std::array<Word, 2> begin{0, 1}, elements{64, 64};
    MemberView view;
    view.owner = 0;
    view.offset = 0;
    view.rows = 3;
    view.cols = 2;
    view.leading_dimension = 3;
    view.transposed = true;
    view.scale = -2;
    view.present = true;
    view.identity.family = OperatorFamily::neutral_pair;
    if (test >= 2 && test <= 5) {
        view.rows = 2;
        view.cols = 3;
        view.leading_dimension = 2;
        view.transposed = false;
        view.scale = 3;
        view.owner = test == 5 ? 0 : 1;
        view.identity.family = test == 2   ? OperatorFamily::creation
                               : test == 3 ? OperatorFamily::normal_scalar
                                           : OperatorFamily::neutral_pair;
        view.present = test != 5;
    }
    if (test == 6)
        view.offset = 63;
    NativeActionView native;
    native.action.slabs[0] = {upload(slab), 1, 6};
    native.layout[0].slab_begin = upload(begin);
    native.layout[0].members = upload(std::array{view});
    for (unsigned side = 0; side < 2; ++side) {
        native.layout[side].devices = 2;
        native.layout[side].elements = upload(elements);
    }
    native.kind[0] = upload(std::array<unsigned, 1>{0});
    const ActionArenas at{data + 256, data + 512, data + 2000, data + 3000,
                          nullptr,    nullptr,    nullptr,     data + 4000};
    GpuHomeGemm call;
    call.key = {{2, 1, 0, 0, 2, 4, 3, 2, 3, 2, 0, as_word(1.0)}};
    call.a = at[2];
    call.b = at[0];
    call.c = at[1];
    if (test == 1) {
        call.canonical_a = true;
        call.key.w[4] = 3;
        call.key.w[6] = 2;
        call.key.w[8] = 2;
        call.key.w[9] = 3;
    }
    if (test == 9)
        call.key.w[9] = 1;
    GpuHomeReadPlacement placement;
    if (test >= 2 && test <= 4)
        placement = {test == 3 ? Word{2} : Word{1}, test == 3 ? Word{11} : Word{7}};
    ActionShare share;
    const std::array<Word, 8> mixblock{1, 0, 0, 1, 0, 0, 0, 0};
    const std::array<Word, 3> region{0, 0, 1};
    const std::array<Word, 2> region_at{0, 6}, mixbegin{0, 1};
    std::array<Word, 5> mix_column{0, 7, 3, 9, 2};
    if (test == 8)
        mix_column[2] = 4;
    if (test == 7 || test == 8) {
        native.action.mix_blocks = upload(mixblock);
        native.action.mix_blocks_count = 1;
        native.original_mix = upload(std::array<Word, 1>{7});
        native.mix_column_begin = upload(mixbegin);
        native.mix_columns = upload(std::array<Word, 1>{3});
        native.mix_count = 1;
        share.mix_regions = upload(region);
        share.mix_region_at = upload(region_at);
        share.mix_region_count = 1;
        share.mix_elements = 6;
        call.a = at[0];
        call.b = at[7];
        call.key = {{2, 1, 0, 0, 4, 3, 2, 4, 2, 4, 0, as_word(1.0)}};
    }
    GpuHomeCallBinding binding;
    binding.a = upload(std::array{placement});
    binding.b = upload(std::array{GpuHomeReadPlacement{}});
    binding.rank = 0;
    binding.vector_elements = 128;
    binding.storage[0] = data + 64;
    binding.storage[1] = data + 192;
    binding.mix = data + 768;
    binding.cached_singles = data + 1024;
    binding.cached_scalars = data + 1280;
    binding.zero = data + 1536;
    binding.mix_elements = binding.single_elements = binding.scalar_elements =
        binding.zero_elements = 64;
    binding.mixed_columns = {upload(mix_column), 1, 5};
    auto* blocks = upload(std::array{GpuHomeCallBlock{call, 1}});
    each(execution, 1,
         [=] VM_PLAN_FN(Index) { blocks[0] = gpu_home_decode_block(blocks[0], native, at); });
    const GpuHomeActionCalls calls{blocks, upload(std::array<Word, 2>{0, 1}),
                                   upload(std::array<Index, 1>{0}), 1, 1};
    return gpu_home_bind_calls(execution, native, share, at, calls, binding, arena);
}
void check_binding(DeviceExecution execution, vibemaquis::gpu_run::Arena& device, double* data) {
    for (unsigned test = 0; test < 10; ++test) {
        HostArena host;
        Calls expected, actual;
        bool he = false, de = false;
        try {
            expected = binding_fixture(HostExecution{}, host, test, data);
        } catch (const std::logic_error&) {
            he = true;
        }
        try {
            actual = binding_fixture(execution, device, test, data);
        } catch (const std::logic_error&) {
            de = true;
        }
        const bool reject = test == 4 || test == 6 || test == 8 || test == 9;
        if (he != reject || de != reject)
            throw std::runtime_error("GPU home canonical binding rejection differs");
        if (reject)
            continue;
        if (actual.keys.size() != 1 || expected.keys.size() != 1 ||
            actual.count != expected.count || actual.first != expected.first ||
            !std::equal(actual.keys[0].w, actual.keys[0].w + 12, expected.keys[0].w))
            throw std::runtime_error("GPU home canonical Host/Device key differs");
        const auto a = execution.read(actual.a, 1), b = execution.read(actual.b, 1);
        const auto c = execution.read(actual.c, 1);
        if (a[0] != expected.a[0] || b[0] != expected.b[0] || c[0] != expected.c[0] ||
            actual.keys[0].w[0] != 2)
            throw std::runtime_error("GPU home canonical Host/Device pointer differs");
        const auto* k = actual.keys[0].w;
        if (test == 0 && (a[0] != data + 64 || k[2] != 1 || k[7] != 3 || as_double(k[11]) != -2))
            throw std::runtime_error("canonical transpose/scale binding failed");
        if (test == 1 && (k[2] != 0 || k[7] != 3))
            throw std::runtime_error("canonical flag did not preserve requested transpose");
        if (test == 2 && a[0] != data + 1031)
            throw std::runtime_error("single cache binding failed");
        if (test == 3 && a[0] != data + 1291)
            throw std::runtime_error("scalar cache binding failed");
        if (test == 5 && (a[0] != data + 1536 || as_double(k[11]) != 0))
            throw std::runtime_error("absent canonical zero binding failed");
        if (test == 7 && b[0] != data + 777)
            throw std::runtime_error("persistent mixed reader binding failed");
    }
}
} // namespace

TEST_CASE("GPU home call emission and bindings match the host reference",
          "[cuda][gpu-homes][calls]") {
    using namespace vibemaquis;
    using namespace plan;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        SKIP("no CUDA device");
    gpu_run::Node node({0}, nullptr);
    gpu_run::Workers workers(node);
    workers.run([&](gpu_run::Gpu& gpu) {
        const auto stream = gpu.stream;
        {
            gpu_run::Arena device(stream);
            HostArena host;
            const DeviceExecution execution{stream};
            const Word large = max_gemm_extent + 1;
            double* data = device.get<double>(Index(2 * large + 64));
            check_emission(execution, device, data);
            check_binding(execution, device, data);
            std::array<CallKey, 5> keys{};
            for (auto& k : keys)
                k = CallKey{{0, 1, 0, 0, 2, 2, 2, 2, 2, 2, 0, as_word(1.0)}};
            keys[0].w[10] = 1;
            keys[2].w[11] = as_word(-1.0);
            keys[4] = CallKey{{0, 2, 0, 0, 1, large, 1, 1, large, 1, 1, as_word(1.0)}};
            const std::array<const double*, 5> a{data, data + 1, data + 2, data + 3, data};
            const std::array<const double*, 5> b{data + 16, data + 20, data + 24, data + 28,
                                                 data + 16};
            const std::array<double*, 5> c{data + 32, data + 36, data + 40, data + 44,
                                           data + large + 32};
            Calls expected;
            list_calls(HostExecution{}, keys.data(), a.data(), b.data(), c.data(), 5, expected,
                       host, true);
            auto* dk = device.get<CallKey>(5);
            auto** da = device.get<const double*>(5);
            auto** db = device.get<const double*>(5);
            auto** dc = device.get<double*>(5);
            execution.copy(dk, keys.data(), Index(sizeof(keys)));
            execution.copy(da, a.data(), Index(sizeof(a)));
            execution.copy(db, b.data(), Index(sizeof(b)));
            execution.copy(dc, c.data(), Index(sizeof(c)));
            Calls actual;
            list_calls(execution, dk, da, db, dc, 5, actual, device, true);
            if (actual.keys.size() != expected.keys.size() || actual.count != expected.count ||
                actual.first != expected.first)
                throw std::runtime_error("device GPU home grouping differs from host");
            const Index entries = actual.first.back() + actual.count.back();
            const auto aa = execution.read(actual.a, entries),
                       bb = execution.read(actual.b, entries);
            const auto cc = execution.read(actual.c, entries);
            for (std::size_t r = 0; r < actual.keys.size(); ++r) {
                for (unsigned w = 0; w < 12; ++w)
                    if (actual.keys[r].w[w] != expected.keys[r].w[w])
                        throw std::runtime_error("device GPU home key differs from host");
                using Triple = std::tuple<std::uintptr_t, std::uintptr_t, std::uintptr_t>;
                std::multiset<Triple> x, y;
                for (Index i = actual.first[r]; i < actual.first[r] + actual.count[r]; ++i) {
                    x.emplace(reinterpret_cast<std::uintptr_t>(aa[i]),
                              reinterpret_cast<std::uintptr_t>(bb[i]),
                              reinterpret_cast<std::uintptr_t>(cc[i]));
                    y.emplace(reinterpret_cast<std::uintptr_t>(expected.a[i]),
                              reinterpret_cast<std::uintptr_t>(expected.b[i]),
                              reinterpret_cast<std::uintptr_t>(expected.c[i]));
                }
                if (x != y)
                    throw std::runtime_error("device GPU home pointer batch differs from host");
            }
        }
        cuda_detail::check(cudaStreamSynchronize(stream), "complete call-list check");
    });
    SUCCEED("Host/device calls and independent fixtures match");
}
