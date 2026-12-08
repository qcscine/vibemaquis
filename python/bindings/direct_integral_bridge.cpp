#include "direct_integral_bridge.hpp"
#include "dmrg/api/operation_timing.hpp"

#include "binding_helpers.hpp"
#include "bindings.hpp"

#include "abstract.h"
#include "boolobject.h"
#include "bytesobject.h"
#include "complexobject.h"
#include "dmrg/api/application.hpp"
#include "dmrg/support/checked_size.hpp"
#include "dmrg/support/errors.hpp"
#include "floatobject.h"
#include "frontend/configuration.hpp"
#include "frontend/human_progress.hpp"
#include "frontend/multi_root_progress.hpp"
#include "io/direct_integrals.hpp"
#include "longobject.h"
#include "nanobind/nanobind.h"
#include "nanobind/stl/string.h"
#include "pybuffer.h"
#include "pyerrors.h"
#include "pyport.h"
#include "unicodeobject.h"
#include "vibemaquis/dmrg.hpp"

#include <cstddef>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <new>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace nb = nanobind;
namespace detail = vibemaquis::dmrg_detail;
using binding_detail::exact_long;
using binding_detail::finite_real;
using binding_detail::type_error;
using binding_detail::value_error;

namespace {

static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

class BufferView {
public:
    BufferView(const nb::handle& object, std::string_view name) : name_(name) {
        if (PyObject_GetBuffer(object.ptr(), &view_, PyBUF_FORMAT | PyBUF_STRIDES) != 0) {
            PyErr_Clear();
            throw type_error(std::string(name_) + " must export a direct PEP 3118 buffer");
        }
        active_ = true;
        try {
            if (view_.format == nullptr || view_.itemsize <= 0)
                throw type_error(std::string(name_) +
                                 " must expose a scalar numeric buffer format");
            if (view_.ndim <= 0 || view_.shape == nullptr || view_.strides == nullptr)
                throw value_error(std::string(name_) + " must expose shape and strides");
            if (view_.suboffsets != nullptr)
                for (int i = 0; i < view_.ndim; ++i)
                    if (view_.suboffsets[i] >= 0)
                        throw type_error(std::string(name_) + " indirect buffers are unsupported");
            parse_format();
        } catch (...) {
            PyBuffer_Release(&view_);
            active_ = false;
            throw;
        }
    }
    BufferView(const BufferView&) = delete;
    BufferView& operator=(const BufferView&) = delete;
    ~BufferView() {
        if (active_)
            PyBuffer_Release(&view_);
    }

    bool requires_owned_copy(bool allow_fortran) const noexcept {
        if (code_ != 'd' || view_.itemsize != static_cast<Py_ssize_t>(sizeof(double)) ||
            !native_endian_)
            return true;
        if (view_.buf != nullptr &&
            reinterpret_cast<std::uintptr_t>(view_.buf) % alignof(double) != 0U)
            return true;
        return PyBuffer_IsContiguous(&view_, 'C') == 0 &&
               (!allow_fortran || PyBuffer_IsContiguous(&view_, 'F') == 0);
    }

    detail::StridedDoubleView view() const {
        detail::StridedDoubleView result;
        result.data = view_.buf;
        result.readonly = view_.readonly != 0;
        result.byte_length = checked_size(view_.len, "byte length");
        for (int i = 0; i < view_.ndim; ++i) {
            result.shape.push_back(checked_size(view_.shape[i], "shape"));
            result.byte_strides.push_back(static_cast<std::int64_t>(view_.strides[i]));
        }
        return result;
    }

    std::vector<double> copy_to_owned() const {
        require_nonoverlapping();
        std::size_t count = 1U;
        for (int axis = 0; axis < view_.ndim; ++axis) {
            const auto extent = checked_size(view_.shape[axis], "shape");
            if (extent == 0U)
                throw value_error(std::string(name_) + " buffer has an empty axis");
            if (count > std::numeric_limits<std::size_t>::max() / extent)
                throw value_error(std::string(name_) + " element count overflows");
            count *= extent;
        }
        const auto item_size = checked_size(view_.itemsize, "item size");
        if (count > std::numeric_limits<std::size_t>::max() / item_size ||
            checked_size(view_.len, "byte length") != count * item_size)
            throw value_error(std::string(name_) +
                              " byte length does not match its shape and dtype");
        (void)detail::checked_vector_bytes<double>(count,
                                                   std::string(name_) + " conversion buffer");
        std::vector<double> result;
        try {
            result.resize(count);
        } catch (const std::bad_alloc&) {
            throw detail::ValidationError(std::string(name_) +
                                          " conversion buffer allocation failed");
        } catch (const std::length_error&) {
            throw detail::ValidationError(std::string(name_) +
                                          " conversion buffer exceeds container capacity");
        }
        for (std::size_t flat = 0; flat < count; ++flat) {
            std::size_t remaining = flat;
            Py_ssize_t offset = 0;
            for (int axis = view_.ndim - 1; axis >= 0; --axis) {
                const auto extent = checked_size(view_.shape[axis], "shape");
                const auto index = remaining % extent;
                remaining /= extent;
                if (index != 0U) {
                    const auto stride = view_.strides[axis];
                    const auto magnitude = stride < 0 ? -stride : stride;
                    if (magnitude == 0 ||
                        index > static_cast<std::size_t>(PY_SSIZE_T_MAX / magnitude))
                        throw value_error(std::string(name_) + " buffer offset overflows");
                    const auto delta = static_cast<Py_ssize_t>(index) * magnitude;
                    if ((stride >= 0 && offset > PY_SSIZE_T_MAX - delta) ||
                        (stride < 0 && offset < PY_SSIZE_T_MIN + delta))
                        throw value_error(std::string(name_) + " buffer offset overflows");
                    offset += stride < 0 ? -delta : delta;
                }
            }
            result[flat] = scalar(static_cast<const std::byte*>(view_.buf) + offset);
            if (!std::isfinite(result[flat]))
                throw value_error(std::string(name_) +
                                  " contains a nonfinite value at flat index " +
                                  std::to_string(flat));
        }
        return result;
    }

private:
    void parse_format() {
        std::string_view format(view_.format);
        char order = '@';
        if (!format.empty() &&
            (format.front() == '@' || format.front() == '=' || format.front() == '<' ||
             format.front() == '>' || format.front() == '!')) {
            order = format.front();
            format.remove_prefix(1);
        }
        if (format.size() != 1U ||
            std::string_view("bBhHiIlLqQnNefd").find(format.front()) == std::string_view::npos)
            throw type_error(std::string(name_) +
                             " must have a real numeric scalar dtype (bool, complex, object, and "
                             "structured dtypes are unsupported)");
        code_ = format.front();
        const bool little = order == '<' || (order != '>' && order != '!' &&
                                             std::endian::native == std::endian::little);
        little_endian_ = little;
        native_endian_ = little == (std::endian::native == std::endian::little);
        const auto size = view_.itemsize;
        const bool valid = ((code_ == 'b' || code_ == 'B') && size == 1) ||
                           ((code_ == 'h' || code_ == 'H' || code_ == 'e') && size == 2) ||
                           ((code_ == 'i' || code_ == 'I' || code_ == 'f') && size == 4) ||
                           ((code_ == 'q' || code_ == 'Q' || code_ == 'd') && size == 8) ||
                           ((code_ == 'l' || code_ == 'L') && (size == 4 || size == 8)) ||
                           ((code_ == 'n' || code_ == 'N') && native_endian_ &&
                            size == static_cast<Py_ssize_t>(sizeof(Py_ssize_t)));
        if (!valid)
            throw type_error(std::string(name_) +
                             " has an unsupported numeric buffer format/itemsize combination");
    }

    void require_nonoverlapping() const {
        struct Axis {
            std::size_t stride;
            std::size_t extent;
        };
        std::vector<Axis> axes;
        try {
            axes.reserve(static_cast<std::size_t>(view_.ndim));
        } catch (const std::bad_alloc&) {
            throw detail::ValidationError(std::string(name_) +
                                          " conversion metadata allocation failed");
        } catch (const std::length_error&) {
            throw detail::ValidationError(std::string(name_) +
                                          " conversion metadata exceeds container capacity");
        }
        for (int axis = 0; axis < view_.ndim; ++axis) {
            if (view_.shape[axis] < 0 ||
                view_.strides[axis] == std::numeric_limits<Py_ssize_t>::min())
                throw value_error(std::string(name_) + " shape or stride is out of range");
            const auto extent = static_cast<std::size_t>(view_.shape[axis]);
            const auto stride = static_cast<std::size_t>(
                view_.strides[axis] < 0 ? -view_.strides[axis] : view_.strides[axis]);
            if (extent > 1U)
                axes.push_back({stride, extent});
        }
        std::sort(axes.begin(), axes.end(),
                  [](const Axis& a, const Axis& b) { return a.stride < b.stride; });
        std::size_t span = checked_size(view_.itemsize, "item size");
        for (const auto axis : axes) {
            if (axis.stride < span)
                throw value_error(std::string(name_) + " buffer elements overlap");
            if (axis.extent - 1U > (std::numeric_limits<std::size_t>::max() - span) / axis.stride)
                throw value_error(std::string(name_) + " buffer span overflows");
            span += (axis.extent - 1U) * axis.stride;
        }
    }

    std::uint64_t bits(const std::byte* data) const {
        std::uint64_t result = 0U;
        const auto size = checked_size(view_.itemsize, "item size");
        for (std::size_t i = 0; i < size; ++i) {
            const auto source = little_endian_ ? i : size - i - 1U;
            result |= static_cast<std::uint64_t>(std::to_integer<unsigned char>(data[source]))
                      << (8U * i);
        }
        return result;
    }

    double scalar(const std::byte* data) const {
        const auto raw = bits(data);
        if (code_ == 'f')
            return static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(raw)));
        if (code_ == 'd')
            return std::bit_cast<double>(raw);
        if (code_ == 'e') {
            const auto sign = (raw & 0x8000U) != 0U ? -1.0 : 1.0;
            const auto exponent = static_cast<unsigned>((raw >> 10U) & 0x1fU);
            const auto fraction = static_cast<unsigned>(raw & 0x3ffU);
            if (exponent == 0U)
                return sign * std::ldexp(static_cast<double>(fraction), -24);
            if (exponent == 31U)
                return fraction == 0U ? sign * std::numeric_limits<double>::infinity()
                                      : std::numeric_limits<double>::quiet_NaN();
            return sign * std::ldexp(static_cast<double>(1024U + fraction),
                                     static_cast<int>(exponent) - 25);
        }
        const bool signed_value = std::string_view("bhilqn").find(code_) != std::string_view::npos;
        const auto width = static_cast<unsigned>(8 * view_.itemsize);
        if (!signed_value)
            return static_cast<double>(raw);
        std::uint64_t extended = raw;
        if (width < 64U && ((raw >> (width - 1U)) & 1U) != 0U)
            extended |= ~((std::uint64_t{1} << width) - 1U);
        return static_cast<double>(std::bit_cast<std::int64_t>(extended));
    }

    static std::size_t checked_size(Py_ssize_t value, std::string_view kind) {
        if (value < 0 ||
            static_cast<unsigned long long>(value) > std::numeric_limits<std::size_t>::max())
            throw value_error(std::string(kind) + " is out of range");
        return static_cast<std::size_t>(value);
    }

    std::string_view name_;
    Py_buffer view_{};
    char code_ = '\0';
    bool little_endian_ = true;
    bool native_endian_ = true;
    bool active_ = false;
};

std::size_t positive_size(const nb::handle& value, std::string_view name) {
    const auto result = exact_long(value, name);
    if (result <= 0)
        throw value_error(std::string(name) + " must be positive");
    return static_cast<std::size_t>(result);
}

std::string exact_string(const nb::handle& value, std::string_view name) {
    if (!PyUnicode_Check(value.ptr()))
        throw type_error(std::string(name) + " must be exactly str");
    return nb::cast<std::string>(value);
}
std::vector<int> exact_ints(const nb::handle& value, std::string_view name) {
    Py_buffer buffer{};
    if (PyObject_CheckBuffer(value.ptr()) != 0 &&
        PyObject_GetBuffer(value.ptr(), &buffer, PyBUF_STRIDES) == 0) {
        const bool one_dimensional = buffer.ndim == 1;
        bool indirect = false;
        if (buffer.suboffsets != nullptr)
            for (int axis = 0; axis < buffer.ndim; ++axis)
                indirect = indirect || buffer.suboffsets[axis] >= 0;
        PyBuffer_Release(&buffer);
        if (indirect)
            throw type_error(std::string(name) + " indirect buffers are unsupported");
        if (!one_dimensional)
            throw value_error(std::string(name) + " buffer must be one-dimensional");
    } else {
        PyErr_Clear();
    }
    std::vector<int> result;
    try {
        for (const auto& item : nb::borrow<nb::iterable>(value)) {
            const auto number = exact_long(item, name);
            if (number < std::numeric_limits<int>::min() ||
                number > std::numeric_limits<int>::max())
                throw value_error(std::string(name) + " entry is out of range");
            result.push_back(static_cast<int>(number));
        }
    } catch (const nb::python_error&) {
        throw type_error(std::string(name) +
                         " must be an iterable or one-dimensional buffer of integers");
    }
    return result;
}
detail::StridedDoubleView owned_view(const BufferView& source, std::vector<double>& owner) {
    auto metadata = source.view();
    owner = source.copy_to_owned();
    detail::StridedDoubleView result;
    result.data = owner.data();
    result.shape = std::move(metadata.shape);
    try {
        result.byte_strides.resize(result.shape.size());
    } catch (const std::bad_alloc&) {
        throw detail::ValidationError("conversion stride allocation failed");
    } catch (const std::length_error&) {
        throw detail::ValidationError("conversion stride allocation exceeds container capacity");
    }
    std::size_t stride = sizeof(double);
    for (std::size_t step = 0; step < result.shape.size(); ++step) {
        const auto axis = result.shape.size() - step - 1U;
        if (stride > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
            throw value_error("copied buffer stride exceeds the C++ representation");
        result.byte_strides[axis] = static_cast<std::int64_t>(stride);
        if (result.shape[axis] > 0U &&
            stride > std::numeric_limits<std::size_t>::max() / result.shape[axis])
            throw value_error("copied buffer size overflows");
        stride *= result.shape[axis];
    }
    result.readonly = true;
    result.byte_length = owner.size() * sizeof(double);
    return result;
}

detail::DirectIntegralInput direct_metadata(const nb::object& norb, const nb::object& nelec,
                                            const nb::object& ms2, const nb::object& orbsym,
                                            const nb::object& group_name,
                                            const vibemaquis::DMRGOpts& opts) {
    detail::DirectIntegralInput input;
    const auto n = positive_size(norb, "norb");
    const auto electrons = exact_long(nelec, "nelec");
    const auto projection_twice = exact_long(ms2, "ms2");
    if (electrons < 0 || electrons > std::numeric_limits<int>::max() ||
        projection_twice < std::numeric_limits<int>::min() ||
        projection_twice > std::numeric_limits<int>::max())
        throw value_error("integer metadata is outside its supported range");
    // As for an FCIDUMP: no spin given is |MS2|.
    const int spin_twice = opts.sector.spin_twice.value_or(
        static_cast<int>(projection_twice < 0 ? -projection_twice : projection_twice));
    if (spin_twice < 0)
        throw value_error("integer metadata is outside its supported range");

    input.norb = n;
    input.nelec = static_cast<int>(electrons);
    input.ms2 = static_cast<int>(projection_twice);
    input.orbsym = exact_ints(orbsym, "orbsym");
    input.group_name = exact_string(group_name, "group_name");
    input.target_spin_twice = spin_twice;

    return input;
}

vibemaquis::DMRGOpts prepare_direct_opts(const nb::object& h1e, const nb::object& eri,
                                         const nb::object& norb, const nb::object& nelec,
                                         const nb::object& ms2, const nb::object& ecore,
                                         const nb::object& orbsym, const nb::object& group_name,
                                         vibemaquis::DMRGOpts opts) {
    opts.source = vibemaquis::FcidumpText{""};
    auto input = direct_metadata(norb, nelec, ms2, orbsym, group_name, opts);
    input.ecore = finite_real(ecore, "ecore");
    opts.sector.spin_twice = input.target_spin_twice;

    BufferView h1_view(h1e, "h1e");
    BufferView eri_view(eri, "eri");
    const bool copied = h1_view.requires_owned_copy(true) || eri_view.requires_owned_copy(false);
    std::vector<double> h1_owner;
    std::vector<double> eri_owner;
    if (copied) {
        input.h1e = owned_view(h1_view, h1_owner);
        input.eri = owned_view(eri_view, eri_owner);
    } else {
        input.h1e = h1_view.view();
        input.eri = eri_view.view();
    }
    auto canonical = detail::canonicalize_direct_integrals(input);
    vibemaquis::detail::DMRGFrontendAccess::attach_direct_input(opts, std::move(canonical));
    return opts;
}

// Hands each complete line to a Python text stream's write, taking the GIL: the solver reports
// progress from its own thread while the run has released it. The first failed write is kept
// and the run stopped, to be raised once the GIL is back.
class PythonLineBuffer : public std::streambuf {
public:
    explicit PythonLineBuffer(nb::object stream) : stream_(std::move(stream)) {}
    nb::object error = nb::none();

protected:
    int overflow(int character) override {
        if (character == traits_type::eof())
            return traits_type::not_eof(character);
        line_.push_back(static_cast<char>(character));
        if (character == '\n')
            write_line();
        return character;
    }
    std::streamsize xsputn(const char* text, std::streamsize count) override {
        for (std::streamsize i = 0; i < count; ++i)
            overflow(traits_type::to_int_type(text[i]));
        return count;
    }
    int sync() override {
        write_line();
        return 0;
    }

private:
    void write_line() {
        if (line_.empty())
            return;
        const nb::gil_scoped_acquire acquire;
        try {
            stream_.attr("write")(nb::str(line_.data(), line_.size()));
        } catch (nb::python_error& failure) {
            if (error.is_none())
                error = nb::borrow(failure.value());
            line_.clear();
            throw std::runtime_error("Python progress stream failed");
        }
        line_.clear();
    }
    nb::object stream_;
    std::string line_;
};

vm::frontend::Verbosity progress_verbosity(const std::string& name) {
    if (name == "sweep")
        return vm::frontend::Verbosity::sweep;
    if (name == "site")
        return vm::frontend::Verbosity::site;
    if (name == "timing")
        return vm::frontend::Verbosity::timing;
    throw value_error("verbosity must be sweep, site or timing");
}

} // namespace

void register_direct_integral_bridge(nb::module_& module) {
    module.def(
        "_run_integrals",
        [](const nb::object& h1e, const nb::object& eri, const nb::object& norb,
           const nb::object& nelec, const nb::object& ms2, const nb::object& ecore,
           const nb::object& orbsym, const nb::object& group_name, const nb::object& opts_object,
           const nb::object& progress, const nb::object& verbosity) -> nb::tuple {
            vibemaquis::dmrg_detail::OperationScope operation(vibemaquis::OperationPhase::input);
            auto verbosity_level = vm::frontend::Verbosity::sweep;
            {
                const auto verbosity_name = exact_string(verbosity, "verbosity");
                if (!progress.is_none())
                    verbosity_level = progress_verbosity(verbosity_name);
            }
            // The solver controls are those of an ordinary direct run; the integrals and
            // their metadata are this adapter's input.
            auto opts = direct_dmrg_opts(opts_object, "direct integrals");
            vibemaquis::DMRGResult result;
            if (!vibemaquis::detail::DMRGFrontendAccess::validate_controls(opts, result)) {
                vibemaquis::dmrg_detail::record_operation(result, operation.snapshot());
                return nb::make_tuple(std::move(result), nb::none());
            }
            opts = prepare_direct_opts(h1e, eri, norb, nelec, ms2, ecore, orbsym, group_name,
                                       std::move(opts));
            // The CLI's live progress tables (sweeps, bonds or timings) on a Python stream.
            std::optional<vm::frontend::ResolvedConfiguration> shown;
            std::optional<PythonLineBuffer> buffer;
            std::optional<std::ostream> output;
            std::optional<vm::frontend::HumanProgress> human;
            std::optional<vm::frontend::MultiRootProgressNormalizer> normalizer;
            if (!progress.is_none()) {
                shown.emplace(opts);
                shown->verbosity = verbosity_level;
                const auto& input = vibemaquis::detail::DMRGFrontendAccess::prepared_input(opts);
                shown->source_norb = input->integrals.norb;
                shown->source_nelec = input->integrals.nelec;
                buffer.emplace(progress);
                output.emplace(&*buffer);
                human.emplace(*shown, *output);
                if (opts.nroots > 1U)
                    normalizer.emplace(opts.excited_method);
                opts.progress_callback = [&](const vibemaquis::ProgressEvent& event) {
                    std::optional<vibemaquis::ProgressContext> context;
                    if (normalizer)
                        context = normalizer->normalize(event);
                    human->consume(event, context);
                };
            }
            {
                nb::gil_scoped_release release;
                result =
                    vibemaquis::detail::DMRGFrontendAccess::run_validated(opts, std::move(result));
                if (output)
                    output->flush();
            }
            vibemaquis::dmrg_detail::record_operation(result, operation.snapshot());
            return nb::make_tuple(std::move(result), buffer ? buffer->error : nb::none());
        },
        nb::arg("h1e").none(), nb::arg("eri").none(), nb::kw_only(), nb::arg("norb").none(),
        nb::arg("nelec").none(), nb::arg("ms2").none(), nb::arg("ecore").none(),
        nb::arg("orbsym").none(), nb::arg("group_name").none(), nb::arg("opts").none(),
        nb::arg("progress") = nb::none(), nb::arg("verbosity").none() = "sweep");
}
