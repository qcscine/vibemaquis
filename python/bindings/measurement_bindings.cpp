#include "Python.h"
#include "abstract.h"
#include "binding_helpers.hpp"
#include "bindings.hpp"
#include "boolobject.h"
#include "bytearrayobject.h"
#include "bytesobject.h"
#include "object.h"
#include "pybuffer.h"
#include "pyerrors.h"
#include "pyport.h"
#include "pytypedefs.h"
#include "tupleobject.h"
#include "unicodeobject.h"
#include "vibemaquis/dmrg.hpp"

#include <cstddef>
#include <exception>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace binding_detail;
using vibemaquis::DenseRDMTensor;
using vibemaquis::DMRGResult;
using vibemaquis::OrbQInfo;
using vibemaquis::OrbQInfoConvention;
using vibemaquis::OrbQInfoTensor;
using vibemaquis::PackedRDM3;
using vibemaquis::RDM12;
using vibemaquis::RDMIndex;
using vibemaquis::WF;

namespace {
struct BufferMetadata {
    std::vector<Py_ssize_t> shape;
    std::vector<Py_ssize_t> strides;
};

bool buffer_is_contiguous(const BufferMetadata& metadata, bool row_major) noexcept {
    if (std::find(metadata.shape.begin(), metadata.shape.end(), 0) != metadata.shape.end())
        return true;
    Py_ssize_t expected_stride = static_cast<Py_ssize_t>(sizeof(double));
    for (std::size_t step = 0; step < metadata.shape.size(); ++step) {
        const auto axis = row_major ? metadata.shape.size() - step - 1 : step;
        const auto extent = metadata.shape[axis];
        if (extent > 1 && metadata.strides[axis] != expected_stride)
            return false;
        if (extent > 0 && expected_stride > std::numeric_limits<Py_ssize_t>::max() / extent)
            return false;
        expected_stride *= extent;
    }
    return true;
}

bool requests_buffer_flag(int flags, int request) noexcept {
    return (flags & request) == request;
}

// Exported extents and byte strides of a tensor: its own, or one dimension of packed values.
struct BufferLayout {
    std::vector<std::size_t> shape, strides;
};
template <typename Tensor>
BufferLayout buffer_layout(const Tensor& tensor) {
    const auto shape = tensor.shape();
    const auto strides = tensor.byte_strides();
    return {{shape.begin(), shape.end()}, {strides.begin(), strides.end()}};
}
BufferLayout buffer_layout(const PackedRDM3& tensor) {
    return {{tensor.values().size()}, {sizeof(double)}};
}

template <typename Tensor>
int tensor_get_buffer(PyObject* exporter, Py_buffer* view, int flags) noexcept {
    try {
        const auto& tensor = *nb::inst_ptr<Tensor>(exporter);
        const auto values = tensor.values();
        const auto layout = buffer_layout(tensor);
        const auto& shape = layout.shape;
        const auto& byte_strides = layout.strides;
        if (shape.size() != byte_strides.size()) {
            PyErr_SetString(PyExc_BufferError, "tensor shape and strides are inconsistent");
            return -1;
        }
        if (shape.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            PyErr_SetString(PyExc_BufferError, "tensor rank exceeds Python buffer limits");
            return -1;
        }

        auto metadata = std::make_unique<BufferMetadata>();
        metadata->shape.reserve(shape.size());
        metadata->strides.reserve(byte_strides.size());
        for (const auto extent : shape)
            metadata->shape.push_back(checked_py_size(extent));
        for (const auto stride : byte_strides)
            metadata->strides.push_back(checked_py_size(stride));

        const bool c_contiguous = buffer_is_contiguous(*metadata, true);
        const bool f_contiguous = buffer_is_contiguous(*metadata, false);
        if ((requests_buffer_flag(flags, PyBUF_C_CONTIGUOUS) && !c_contiguous) ||
            (requests_buffer_flag(flags, PyBUF_F_CONTIGUOUS) && !f_contiguous) ||
            (requests_buffer_flag(flags, PyBUF_ANY_CONTIGUOUS) && !c_contiguous && !f_contiguous)) {
            PyErr_SetString(PyExc_BufferError, "tensor does not satisfy requested contiguity");
            return -1;
        }

        if (PyBuffer_FillInfo(view, exporter, const_cast<double*>(values.data()),
                              checked_py_size(values.size_bytes()), 1, flags) != 0)
            return -1;
        if (flags != PyBUF_SIMPLE) {
            view->itemsize = static_cast<Py_ssize_t>(sizeof(double));
            view->format = (flags & PyBUF_FORMAT) != 0 ? const_cast<char*>("d") : nullptr;
            if ((flags & PyBUF_ND) != 0) {
                view->ndim = static_cast<int>(metadata->shape.size());
                view->shape = metadata->shape.data();
            }
            view->strides =
                requests_buffer_flag(flags, PyBUF_STRIDES) ? metadata->strides.data() : nullptr;
            view->suboffsets = nullptr;
        }
        view->internal = metadata.release();
        return 0;
    } catch (const std::bad_alloc&) {
        PyErr_NoMemory();
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_BufferError, error.what());
    } catch (...) {
        PyErr_SetString(PyExc_BufferError, "failed to export tensor buffer");
    }
    return -1;
}

void tensor_release_buffer(PyObject*, Py_buffer* view) noexcept {
    delete static_cast<BufferMetadata*>(view->internal);
    view->internal = nullptr;
}

PyType_Slot dense_rdm_tensor_slots[] = {
    {Py_bf_getbuffer, reinterpret_cast<void*>(&tensor_get_buffer<DenseRDMTensor>)},
    {Py_bf_releasebuffer, reinterpret_cast<void*>(&tensor_release_buffer)},
    {0, nullptr},
};

PyType_Slot packed_rdm3_slots[] = {
    {Py_bf_getbuffer, reinterpret_cast<void*>(&tensor_get_buffer<PackedRDM3>)},
    {Py_bf_releasebuffer, reinterpret_cast<void*>(&tensor_release_buffer)},
    {0, nullptr},
};

PyType_Slot orb_q_info_tensor_slots[] = {
    {Py_bf_getbuffer, reinterpret_cast<void*>(&tensor_get_buffer<OrbQInfoTensor>)},
    {Py_bf_releasebuffer, reinterpret_cast<void*>(&tensor_release_buffer)},
    {0, nullptr},
};

std::vector<RDMIndex> python_selected_indices(const nb::handle& indices) {
    auto* raw_iterator = PyObject_GetIter(indices.ptr());
    if (raw_iterator == nullptr) {
        PyErr_Clear();
        throw nb::type_error("indices must be an iterable of tuples");
    }
    auto iterator = nb::steal<nb::object>(raw_iterator);
    std::vector<RDMIndex> result;
    while (auto* raw_item = PyIter_Next(iterator.ptr())) {
        auto item = nb::steal<nb::object>(raw_item);
        if (!PyTuple_Check(item.ptr()))
            throw nb::type_error("each selected particle RDM index must be a tuple");
        const auto length = PyTuple_GET_SIZE(item.ptr());
        if (length != 6 && length != 8)
            throw nb::value_error("selected particle RDM index tuples must have length 6 or 8");
        auto append = [&]<std::size_t Size>() {
            std::array<std::size_t, Size> axes{};
            for (std::size_t axis = 0; axis < Size; ++axis) {
                auto* value = PyTuple_GET_ITEM(item.ptr(), static_cast<Py_ssize_t>(axis));
                if (PyBool_Check(value) || !PyIndex_Check(value))
                    throw nb::type_error(
                        "selected particle RDM indices must be integers, not bool");
                auto integer = nb::steal<nb::object>(PyNumber_Index(value));
                if (!integer.is_valid())
                    throw nb::python_error();
                axes[axis] = PyLong_AsSize_t(integer.ptr());
                if (PyErr_Occurred()) {
                    PyErr_Clear();
                    throw nb::value_error(
                        "selected particle RDM indices must be non-negative and fit size_t");
                }
            }
            result.emplace_back(axes);
        };
        if (length == 6)
            append.template operator()<6>();
        else
            append.template operator()<8>();
    }
    if (PyErr_Occurred())
        throw nb::python_error();
    return result;
}

// A non-string iterable of real numbers (a list, tuple or NumPy array), or None for none.
std::vector<double> python_reals(const nb::handle& value, const std::string& name) {
    if (value.is_none())
        return {};
    const auto not_reals = name + " must be a non-string iterable of real numbers or None";
    if (PyUnicode_Check(value.ptr()) || PyBytes_Check(value.ptr()) ||
        PyByteArray_Check(value.ptr()))
        throw nb::type_error(not_reals.c_str());
    auto* raw_iterator = PyObject_GetIter(value.ptr());
    if (raw_iterator == nullptr) {
        PyErr_Clear();
        throw nb::type_error(not_reals.c_str());
    }
    const auto iterator = nb::steal<nb::object>(raw_iterator);
    const auto real = nb::module_::import_("numbers").attr("Real");
    std::vector<double> result;
    while (auto* raw_item = PyIter_Next(iterator.ptr())) {
        const auto item = nb::steal<nb::object>(raw_item);
        if (PyBool_Check(item.ptr()) || !nb::isinstance(item, real))
            throw nb::type_error((name + " must contain only real numbers, not bool").c_str());
        try {
            result.push_back(nb::cast<double>(item));
        } catch (const nb::cast_error&) {
            throw nb::type_error((name + " must contain values representable as float").c_str());
        }
    }
    if (PyErr_Occurred())
        throw nb::python_error();
    return result;
}

} // namespace

void register_measurement_bindings(nb::module_& module) {
    nb::enum_<OrbQInfoConvention>(
        module, "OrbQInfoConvention",
        "Convention used to reduce orbital quantum-information observables.")
        .value("SU2_MULTIPLET_AVERAGE", OrbQInfoConvention::su2_multiplet_average,
               "Average over the SU(2) spin multiplet.");
    nb::class_<DenseRDMTensor>(module, "DenseRDMTensor",
                               "Immutable row-major binary64 particle-RDM tensor.",
                               nb::type_slots(dense_rdm_tensor_slots))
        .def_prop_ro("valid", &DenseRDMTensor::valid, "Whether measured storage is present.")
        .def_prop_ro("particle_rank", &DenseRDMTensor::particle_rank,
                     "Particle rank, or zero when invalid.")
        .def_prop_ro("norbitals", &DenseRDMTensor::norbitals, "Number L of spatial orbitals.")
        .def_prop_ro(
            "shape", [](const DenseRDMTensor& value) { return tuple_copy(value.shape()); },
            "Tensor extents: (L,L) or (L,L,L,L).")
        .def_prop_ro(
            "byte_strides",
            [](const DenseRDMTensor& value) { return tuple_copy(value.byte_strides()); },
            "Row-major byte strides.");
    nb::class_<PackedRDM3>(module, "PackedRDM3",
                           "Immutable symmetric packed spin-traced 3-RDM in input orbital order.",
                           nb::type_slots(packed_rdm3_slots))
        .def_prop_ro("valid", &PackedRDM3::valid, "Whether measured storage is present.")
        .def_prop_ro("norbitals", &PackedRDM3::norbitals, "Number L of spatial orbitals.")
        .def_prop_ro(
            "values",
            [](const nb::object& self) {
                return nb::module_::import_("numpy").attr("asarray")(self);
            },
            "Read-only zero-copy packed values.")
        .def(
            "__getitem__",
            [](const PackedRDM3& value, const nb::handle& index) {
                if (!PyTuple_Check(index.ptr()) || PyTuple_GET_SIZE(index.ptr()) != 6)
                    throw nb::type_error("a packed 3-RDM index is a tuple of six orbitals");
                std::array<std::size_t, 6> axes{};
                for (std::size_t axis = 0; axis < axes.size(); ++axis) {
                    auto* item = PyTuple_GET_ITEM(index.ptr(), static_cast<Py_ssize_t>(axis));
                    if (PyBool_Check(item) || !PyIndex_Check(item))
                        throw nb::type_error("packed 3-RDM indices must be integers, not bool");
                    auto integer = nb::steal<nb::object>(PyNumber_Index(item));
                    if (!integer.is_valid())
                        throw nb::python_error();
                    axes[axis] = PyLong_AsSize_t(integer.ptr());
                    if (PyErr_Occurred()) {
                        PyErr_Clear();
                        throw nb::index_error("packed 3-RDM indices must be non-negative");
                    }
                }
                try {
                    return value(axes[0], axes[1], axes[2], axes[3], axes[4], axes[5]);
                } catch (const std::out_of_range& error) {
                    throw nb::index_error(error.what());
                }
            },
            nb::arg("index"), "One element (t, u, v, x, y, z).")
        .def(
            "to_dense",
            [](const PackedRDM3& value) {
                nb::gil_scoped_release release;
                return value.to_dense();
            },
            "Expand to a rank-three dense tensor of shape (L,)*6.");
    nb::class_<OrbQInfoTensor>(module, "OrbQInfoTensor",
                               "Immutable row-major binary64 orbital-information tensor.",
                               nb::type_slots(orb_q_info_tensor_slots))
        .def_prop_ro("valid", &OrbQInfoTensor::valid, "Whether measured storage is present.")
        .def_prop_ro(
            "shape", [](const OrbQInfoTensor& value) { return tuple_copy(value.shape()); },
            "Tensor extents: (L,) or (L,L).")
        .def_prop_ro(
            "byte_strides",
            [](const OrbQInfoTensor& value) { return tuple_copy(value.byte_strides()); },
            "Row-major byte strides.");
    nb::class_<vibemaquis::SchmidtSector>(
        module, "SchmidtSector", "One prefix charge sector of a bond's spin-averaged spectrum.")
        .def_ro("spin_twice", &vibemaquis::SchmidtSector::spin_twice, "Twice the prefix spin.")
        .def_ro("particle_number", &vibemaquis::SchmidtSector::particle_number,
                "Prefix electron count.")
        .def_ro("irrep", &vibemaquis::SchmidtSector::irrep,
                "Prefix irrep, 1-8 in the FCIDUMP ORBSYM (Molpro) numbering.")
        .def_prop_ro(
            "weights",
            [](const vibemaquis::SchmidtSector& value) { return tuple_copy(value.weights); },
            "Descending weights per member of each multiplet.");
    nb::class_<vibemaquis::SchmidtSpectrum>(
        module, "SchmidtSpectrum", "Spectrum, stored dimensions and entropy of one internal cut.")
        .def_ro("reduced_dim", &vibemaquis::SchmidtSpectrum::reduced_dim,
                "Number of stored multiplets, including zero weights.")
        .def_ro("full_dim", &vibemaquis::SchmidtSpectrum::full_dim,
                "Number of magnetic substates, including zero weights.")
        .def_ro("entropy", &vibemaquis::SchmidtSpectrum::entropy,
                "Left-block entropy with natural logarithms.")
        .def_prop_ro(
            "sectors",
            [](const vibemaquis::SchmidtSpectrum& value) { return tuple_copy(value.sectors); },
            "Prefix charge sectors and weights.");
    module.def(
        "_schmidt_spectrum",
        [](const WF& wavefunction, const nb::handle& execution) {
            const auto on = execution_value(execution);
            std::vector<vibemaquis::SchmidtSpectrum> spectra;
            {
                nb::gil_scoped_release release;
                spectra = vibemaquis::schmidt_spectrum(wavefunction, on);
            }
            return tuple_copy(spectra);
        },
        nb::arg("wf"), nb::arg("execution") = nb::none());
    nb::class_<OrbQInfo>(module, "OrbQInfo",
                         "Immutable orbital quantum-information result in input orbital order.")
        .def_prop_ro("valid", &OrbQInfo::valid, "Whether the complete measurement is present.")
        .def_prop_ro("norbitals", &OrbQInfo::norbitals, "Number L of spatial orbitals.")
        .def_prop_ro("symmetry", &OrbQInfo::symmetry, "Wavefunction symmetry backend.")
        .def_prop_ro("convention", &OrbQInfo::convention, "Measurement convention.")
        .def_prop_ro("total_spin_twice", &OrbQInfo::total_spin_twice,
                     "Total 2S for SU(2), otherwise None.")
        .def_prop_ro("s1", &OrbQInfo::s1, "One-orbital entropy with shape (L,).")
        .def_prop_ro("s2", &OrbQInfo::s2, "Two-orbital entropy with shape (L,L).")
        .def_prop_ro("mutual_info", &OrbQInfo::mutual_info,
                     "Half mutual information with shape (L,L).")
        .def_prop_ro(
            "fiedler_order",
            [](const OrbQInfo& value) { return tuple_copy(value.fiedler_order()); },
            "Zero-based Fiedler permutation in original FCIDUMP order.");

    module.def(
        "_compress",
        [](const WF& wavefunction, const nb::handle& bond_dim, const nb::handle& execution) {
            const auto cap = exact_long(bond_dim, "bond_dim");
            if (cap <= 0)
                throw nb::value_error("bond_dim must be positive");
            nb::gil_scoped_release release;
            return vibemaquis::compress(wavefunction, static_cast<std::size_t>(cap),
                                        execution_value(execution));
        },
        nb::arg("wf"), nb::arg("bond_dim"), nb::arg("execution") = nb::none(),
        "Return a normalized copy after one SVD truncation sweep.");
    module.def(
        "_rdm1",
        [](const WF& wavefunction, const nb::handle& execution) {
            nb::gil_scoped_release release;
            return vibemaquis::rdm1(wavefunction, execution_value(execution));
        },
        nb::arg("wf"), nb::arg("execution") = nb::none(),
        "Measure a dense spin-traced spatial 1-RDM.");
    module.def(
        "_rdm2",
        [](const WF& wavefunction, const nb::handle& execution) {
            nb::gil_scoped_release release;
            return vibemaquis::rdm2(wavefunction, execution_value(execution));
        },
        nb::arg("wf"), nb::arg("execution") = nb::none(),
        "Measure a dense spin-traced spatial 2-RDM.");
    module.def(
        "_rdm12",
        [](const WF& wavefunction, const nb::handle& execution) {
            std::optional<RDM12> value;
            {
                nb::gil_scoped_release release;
                value = vibemaquis::rdm12(wavefunction, execution_value(execution));
            }
            return nb::make_tuple(std::move(value->rdm1), std::move(value->rdm2));
        },
        nb::arg("wf"), nb::arg("execution") = nb::none(),
        "Measure dense spin-traced spatial 1- and 2-RDMs.");
    module.def(
        "_rdm3",
        [](const WF& wavefunction, const nb::handle& execution) {
            nb::gil_scoped_release release;
            return vibemaquis::rdm3(wavefunction, execution_value(execution));
        },
        nb::arg("wf"), nb::arg("execution") = nb::none(),
        "Measure the packed spin-traced spatial 3-RDM.");
    module.def(
        "_rdm3_fock",
        [](const WF& wavefunction, const nb::handle& fock_diagonal, const nb::handle& execution) {
            if (fock_diagonal.is_none())
                throw nb::type_error("fock_diagonal must be a real sequence");
            auto energies = python_reals(fock_diagonal, "fock_diagonal");
            std::optional<vibemaquis::RDM3Fock> value;
            {
                nb::gil_scoped_release release;
                value = vibemaquis::rdm3_fock(wavefunction, energies, execution_value(execution));
            }
            return nb::make_tuple(std::move(value->rdm3), std::move(value->fock_contracted_rdm4));
        },
        nb::arg("wf"), nb::arg("fock_diagonal").none(), nb::arg("execution") = nb::none(),
        "Measure the packed 3-RDM and the 4-RDM contracted with a diagonal Fock operator.");
    module.def(
        "_overlap",
        [](const WF& bra, const WF& ket, const nb::handle& execution) {
            nb::gil_scoped_release release;
            return vibemaquis::overlap(bra, ket, execution_value(execution));
        },
        nb::arg("bra"), nb::arg("ket"), nb::arg("execution") = nb::none(),
        "Return the real normalized overlap <bra|ket> / sqrt(<bra|bra><ket|ket>).");
    module.def(
        "_transition_rdm12",
        [](const WF& bra, const WF& ket, const nb::handle& execution) {
            std::optional<RDM12> value;
            {
                nb::gil_scoped_release release;
                value = vibemaquis::transition_rdm12(bra, ket, execution_value(execution));
            }
            return nb::make_tuple(std::move(value->rdm1), std::move(value->rdm2));
        },
        nb::arg("bra"), nb::arg("ket"), nb::arg("execution") = nb::none(),
        "Measure dense spin-traced spatial transition 1- and 2-RDMs <bra|...|ket>.");
    module.def(
        "_transition_rdm3",
        [](const WF& bra, const WF& ket, const nb::handle& execution) {
            nb::gil_scoped_release release;
            return vibemaquis::transition_rdm3(bra, ket, execution_value(execution));
        },
        nb::arg("bra"), nb::arg("ket"), nb::arg("execution") = nb::none(),
        "Measure the packed spin-traced spatial transition 3-RDM <bra|...|ket>.");
    module.def(
        "_transition_rdm3_fock",
        [](const WF& bra, const WF& ket, const nb::handle& fock_diagonal,
           const nb::handle& execution) {
            if (fock_diagonal.is_none())
                throw nb::type_error("fock_diagonal must be a real sequence");
            auto energies = python_reals(fock_diagonal, "fock_diagonal");
            std::optional<vibemaquis::RDM3Fock> value;
            {
                nb::gil_scoped_release release;
                value = vibemaquis::transition_rdm3_fock(bra, ket, energies,
                                                         execution_value(execution));
            }
            return nb::make_tuple(std::move(value->rdm3), std::move(value->fock_contracted_rdm4));
        },
        nb::arg("bra"), nb::arg("ket"), nb::arg("fock_diagonal").none(),
        nb::arg("execution") = nb::none(),
        "Measure the packed transition 3-RDM and the Fock-contracted transition 4-RDM.");
    module.def(
        "_selected_rdms",
        [](const WF& wavefunction, const nb::handle& indices, const nb::handle& execution) {
            auto index_copy = python_selected_indices(indices);
            std::vector<double> values;
            {
                nb::gil_scoped_release release;
                values =
                    vibemaquis::selected_rdms(wavefunction, index_copy, execution_value(execution));
            }
            return tuple_copy(values);
        },
        nb::arg("wf"), nb::arg("indices").none(), nb::arg("execution") = nb::none(),
        "Measure request-ordered selected SU(2) rank-3/rank-4 RDM elements.");
    module.def(
        "_orb_q_info",
        [](const WF& wavefunction, const nb::handle& execution) {
            nb::gil_scoped_release release;
            return vibemaquis::orb_q_info(wavefunction, execution_value(execution));
        },
        nb::arg("wf"), nb::arg("execution") = nb::none(),
        "Measure orbital quantum information and a Fiedler ordering.");
    module.def(
        "_result_rdm1",
        [](const DMRGResult& result, const nb::handle& weights, const nb::handle& execution) {
            auto weight_copy = python_reals(weights, "weights");
            nb::gil_scoped_release release;
            return vibemaquis::rdm1(result, weight_copy, execution_value(execution));
        },
        nb::arg("result"), nb::arg("weights").none(), nb::arg("execution") = nb::none(),
        "Measure a weighted root-ensemble spatial 1-RDM.");
    module.def(
        "_result_rdm2",
        [](const DMRGResult& result, const nb::handle& weights, const nb::handle& execution) {
            auto weight_copy = python_reals(weights, "weights");
            nb::gil_scoped_release release;
            return vibemaquis::rdm2(result, weight_copy, execution_value(execution));
        },
        nb::arg("result"), nb::arg("weights").none(), nb::arg("execution") = nb::none(),
        "Measure a weighted root-ensemble spatial 2-RDM.");
    module.def(
        "_result_rdm12",
        [](const DMRGResult& result, const nb::handle& weights, const nb::handle& execution) {
            auto weight_copy = python_reals(weights, "weights");
            std::optional<RDM12> value;
            {
                nb::gil_scoped_release release;
                value = vibemaquis::rdm12(result, weight_copy, execution_value(execution));
            }
            return nb::make_tuple(std::move(value->rdm1), std::move(value->rdm2));
        },
        nb::arg("result"), nb::arg("weights").none(), nb::arg("execution") = nb::none(),
        "Measure weighted root-ensemble spatial 1- and 2-RDMs.");
}
