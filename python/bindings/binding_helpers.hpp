#pragma once

#include <nanobind/nanobind.h>

#include <cmath>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace binding_detail {

namespace nb = nanobind;

// These helpers create Python objects and therefore require the caller to hold the GIL.
inline std::string filesystem_path_text(const nb::object& path) {
    const auto result = nb::module_::import_("os").attr("fspath")(path);
    if (!PyUnicode_Check(result.ptr()))
        throw nb::type_error("path must resolve to str, not bytes");
    return nb::cast<std::string>(result);
}

inline nb::builtin_exception type_error(const std::string& message) {
    return nb::type_error(message.c_str());
}

inline nb::builtin_exception value_error(const std::string& message) {
    return nb::value_error(message.c_str());
}

// The value through the integer protocol (operator.index); bool is rejected.
inline nb::object integer_object(const nb::handle& value, std::string_view name) {
    if (PyBool_Check(value.ptr()))
        throw type_error(std::string(name) + " must be an integer, not bool");
    auto* indexed = PyNumber_Index(value.ptr());
    if (indexed == nullptr) {
        PyErr_Clear();
        throw type_error(std::string(name) + " must implement the integer protocol");
    }
    return nb::steal<nb::object>(indexed);
}

inline long long exact_long(const nb::handle& value, std::string_view name) {
    const auto indexed = integer_object(value, name);
    int overflow = 0;
    const auto result = PyLong_AsLongLongAndOverflow(indexed.ptr(), &overflow);
    if (overflow != 0 || PyErr_Occurred()) {
        PyErr_Clear();
        throw value_error(std::string(name) + " is out of range");
    }
    return result;
}

// A finite double through the real-number protocol; bool, complex, str and bytes are rejected.
inline double finite_real(const nb::handle& value, std::string_view name) {
    if (PyBool_Check(value.ptr()) || PyComplex_Check(value.ptr()) || PyUnicode_Check(value.ptr()) ||
        PyBytes_Check(value.ptr()))
        throw type_error(std::string(name) + " must implement the real-number protocol");
    auto* converted = PyNumber_Float(value.ptr());
    if (converted == nullptr) {
        PyErr_Clear();
        throw type_error(std::string(name) + " must implement the real-number protocol");
    }
    const auto holder = nb::steal<nb::object>(converted);
    const double result = PyFloat_AsDouble(holder.ptr());
    if (PyErr_Occurred()) {
        PyErr_Clear();
        throw value_error(std::string(name) + " is out of range");
    }
    if (!std::isfinite(result))
        throw value_error(std::string(name) + " must be finite");
    return result;
}

inline Py_ssize_t checked_py_size(std::size_t value) {
    if (value > static_cast<std::size_t>(std::numeric_limits<Py_ssize_t>::max()))
        throw nb::value_error("value exceeds Python size range");
    return static_cast<Py_ssize_t>(value);
}

template <typename T>
nb::tuple tuple_copy(std::span<const T> values) {
    nb::tuple result = nb::steal<nb::tuple>(PyTuple_New(checked_py_size(values.size())));
    for (std::size_t i = 0; i < values.size(); ++i) {
        auto item = nb::cast(values[i]);
        PyTuple_SET_ITEM(result.ptr(), checked_py_size(i), item.release().ptr());
    }
    return result;
}

template <typename T>
nb::tuple tuple_copy(const std::vector<T>& values) {
    return tuple_copy(std::span<const T>(values));
}

template <typename Owner, typename Member>
void readonly(nb::class_<Owner>& binding, const char* name, Member Owner::* member,
              const char* doc) {
    binding.def_prop_ro(name, [member](const Owner& value) { return value.*member; }, doc);
}

} // namespace binding_detail
