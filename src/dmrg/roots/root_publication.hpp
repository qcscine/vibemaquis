#pragma once

#include "dmrg/tensor/wf_state.hpp"

#include "vibemaquis/dmrg.hpp"

#include <vector>

namespace vibemaquis::detail {

class RootPublication {
public:
    static void publish(DMRGResult& output, std::vector<dmrg_detail::StateCapture> captures,
                        double root_order_tolerance);
};

} // namespace vibemaquis::detail
