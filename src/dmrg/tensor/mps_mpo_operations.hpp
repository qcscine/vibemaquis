#pragma once

#include <cstddef>
#include <functional>

namespace vibemaquis {

template <class Function>
void for_each_bond(bool left_to_right, std::size_t length, Function&& function) {
    if (length < 2U)
        return;
    if (left_to_right) {
        for (std::size_t bond = 0; bond + 1U < length; ++bond)
            std::invoke(function, bond);
    } else {
        for (std::size_t bond = length - 1U; bond-- > 0U;)
            std::invoke(function, bond);
    }
}

} // namespace vibemaquis
