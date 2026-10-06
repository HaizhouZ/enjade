// Read-only reference: call the local MotoSim headers on a common 3x2 F.
#include "motosim/math/shell_psd.hpp"
#include "motosim/math/shell_stable_neo_hookean.hpp"

extern "C" int membrane_reference(const double* f, double mu, double lambda,
                                  double* force_gradient, double* exact,
                                  double* projected) {
    double h[6][6];
    if (!motosim::shell_neo_hookean_derivatives(f, mu, lambda, force_gradient, h))
        return 1;
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            exact[6 * i + j] = h[i][j];
    if (!motosim::shell_project_psd(h)) return 2;
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            projected[6 * i + j] = h[i][j];
    return 0;
}
