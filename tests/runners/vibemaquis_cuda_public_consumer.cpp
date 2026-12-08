#include <vibemaquis/dmrg.hpp>

#include <iostream>

int main() {
    vibemaquis::DMRGOpts opts{
        vibemaquis::FcidumpText{"&FCI NORB=3, NELEC=2, MS2=0, ORBSYM=1,1,1, ISYM=1 &END\n"
                                " -1.0 1 1 0 0\n"
                                " -1.0 2 2 0 0\n"
                                " 0.5 3 3 0 0\n"
                                " 0.0 0 0 0 0\n"},
        vibemaquis::Su2Sector{0}};
    opts.max_bond_dims = {4U};
    opts.max_sweeps = 4U;
    opts.davidson_max_iterations = 32U;
    opts.davidson_tol = 1.0e-12;
    opts.execution.backend = vibemaquis::Backend::CUDA;
    opts.execution.gpu_devices = {0U};

    const auto result = vibemaquis::run(opts);
    if (!vibemaquis::succeeded(result.status) || result.roots.size() != 1U ||
        !result.roots.front().wf) {
        std::cerr << result.message << '\n';
        return 1;
    }
    return 0;
}
