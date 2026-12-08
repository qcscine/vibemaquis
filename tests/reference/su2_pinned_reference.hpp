#pragma once
// Test-only independent oracle. Formula provenance: Messiah QM II C.21/C.36 (Racah 3j/6j
// sums); the 9j from its recoupling definition (CG products); pinned QCMaquis
// WignerWrapper/mod_coupling/set_coupling for the adopted normalisation.
#include <algorithm>
#include <cmath>
namespace vm::test_reference::su2 {
inline constexpr char qcmaquis_commit[] = "59635575f69eabb14cb04c1492226a5fa6c4bf41";
inline constexpr char qcmaquis_source[] =
    "qcmaquis/src/framework/dmrg/block_matrix/symmetry/gsl_coupling.h:105-204";
inline bool tri(int a, int b, int c) {
    return a >= 0 && b >= 0 && c >= 0 && !((a + b + c) & 1) && c >= std::abs(a - b) && c <= a + b;
}
inline long double fac(int n) {
    return n < 0 ? 0 : std::exp(std::lgammal((long double)n + 1));
}
inline int sgn(int n) {
    return (n & 1) ? -1 : 1;
}
inline long double delta(int a, int b, int c) {
    if (!tri(a, b, c))
        return 0;
    return std::sqrt(fac((a + b - c) / 2) * fac((a - b + c) / 2) * fac((-a + b + c) / 2) /
                     fac((a + b + c) / 2 + 1));
}
inline long double wigner_3j(int a, int b, int c, int ma, int mb, int mc) {
    if (ma + mb + mc || !tri(a, b, c) || std::abs(ma) > a || std::abs(mb) > b || std::abs(mc) > c ||
        ((a + ma) & 1) || ((b + mb) & 1) || ((c + mc) & 1))
        return 0;
    int lo = std::max({0, (b - c - ma) / 2, (a - c + mb) / 2});
    int hi = std::min({(a + b - c) / 2, (a - ma) / 2, (b + mb) / 2});
    long double p = sgn((a - b - mc) / 2) * delta(a, b, c) *
                    std::sqrt(fac((a + ma) / 2) * fac((a - ma) / 2) * fac((b + mb) / 2) *
                              fac((b - mb) / 2) * fac((c + mc) / 2) * fac((c - mc) / 2));
    long double zsum = 0;
    for (int z = lo; z <= hi; ++z)
        zsum += (long double)sgn(z) /
                (fac(z) * fac((a + b - c) / 2 - z) * fac((a - ma) / 2 - z) * fac((b + mb) / 2 - z) *
                 fac((c - b + ma) / 2 + z) * fac((c - a - mb) / 2 + z));
    return p * zsum;
}
inline long double cg(int a, int ma, int b, int mb, int c, int mc) {
    if (ma + mb != mc)
        return 0;
    return sgn((mc + a - b) / 2) * std::sqrt((long double)c + 1) * wigner_3j(a, b, c, ma, mb, -mc);
}
inline long double wigner_6j(int a, int b, int c, int d, int e, int f) {
    long double p = delta(a, b, c) * delta(a, e, f) * delta(d, b, f) * delta(d, e, c);
    if (p == 0)
        return 0;
    int x1 = (a + b + c) / 2, x2 = (a + e + f) / 2, x3 = (d + b + f) / 2, x4 = (d + e + c) / 2;
    int y1 = (a + b + d + e) / 2, y2 = (b + c + e + f) / 2, y3 = (a + c + d + f) / 2;
    long double zsum = 0;
    for (int z = std::max({x1, x2, x3, x4}); z <= std::min({y1, y2, y3}); ++z)
        zsum += (long double)sgn(z) * fac(z + 1) /
                (fac(z - x1) * fac(z - x2) * fac(z - x3) * fac(z - x4) * fac(y1 - z) * fac(y2 - z) *
                 fac(y3 - z));
    return p * zsum;
}
// 9j from its definition: the overlap of the coupling schemes ((a b)c, (d e)f; i) and
// ((a d)g, (b e)h; i), six CG coefficients at total projection i, over the root of the
// intermediate dimensions (c+1)(f+1)(g+1)(h+1).
inline long double wigner_9j(int a, int b, int c, int d, int e, int f, int g, int h, int i) {
    if (!tri(a, b, c) || !tri(d, e, f) || !tri(g, h, i) || !tri(a, d, g) || !tri(b, e, h) ||
        !tri(c, f, i))
        return 0;
    long double overlap = 0;
    for (int ma = -a; ma <= a; ma += 2)
        for (int mb = -b; mb <= b; mb += 2)
            for (int md = -d; md <= d; md += 2) {
                const int me = i - ma - mb - md;
                if (std::abs(me) > e || ((e + me) & 1))
                    continue;
                overlap += cg(a, ma, b, mb, c, ma + mb) * cg(d, md, e, me, f, md + me) *
                           cg(c, ma + mb, f, md + me, i, i) * cg(a, ma, d, md, g, ma + md) *
                           cg(b, mb, e, me, h, mb + me) * cg(g, ma + md, h, mb + me, i, i);
            }
    return overlap / std::sqrt((long double)(c + 1) * (f + 1) * (g + 1) * (h + 1));
}
inline long double racah(int a, int b, int c, int d, int e, int f) {
    return sgn((a + b + c + d) / 2) * wigner_6j(a, b, e, d, c, f);
}
inline int phase(int a, int b, int c) {
    return sgn((a + b - c) / 2);
}
inline long double mod_coupling(int a, int b, int c, int d, int e, int f, int g, int h, int i) {
    return std::sqrt((long double)(g + 1) * (h + 1) * (c + 1) * (f + 1)) *
           wigner_9j(a, b, c, d, e, f, g, h, i);
}
struct SetCoupling {
    long double value[4];
};
inline SetCoupling set_coupling(int a, int b, int c, int d, int e, int f, int g, int h, int i,
                                long double init) {
    const long double p = std::sqrt((long double)(i + 1) * (a + 1) / ((g + 1) * (c + 1))) * init;
    return {{tri(a, b, c) ? p * mod_coupling(a, b, c, d, e, f, g, h, i) : 0,
             tri(a, 2, c) ? p * mod_coupling(a, 2, c, d, e, f, g, h, i) : 0,
             tri(a, b, c) ? p * mod_coupling(a, b, c, d, e, f, g, 2, i) : 0,
             tri(a, 2, c) ? p * mod_coupling(a, 2, c, d, e, f, g, 2, i) : 0}};
}
} // namespace vm::test_reference::su2
