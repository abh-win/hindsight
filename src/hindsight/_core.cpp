// C++ kernels: portfolio backtest with drift-aware turnover costs, and a threaded
// moving-average-crossover parameter sweep that uses prefix sums (O(1) per MA value).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>

namespace py = pybind11;
using darr = py::array_t<double, py::array::c_style | py::array::forcecast>;
using iarr = py::array_t<long long, py::array::c_style | py::array::forcecast>;

// prices, weights: (T, N). weights[t] is decided with information up to and including bar t and
// is held from the close of bar t to the close of bar t+1, so a position can never earn the
// return of the bar it was computed on. Cost = (fee + slippage) * traded notional, where traded
// notional is measured against the drifted previous weights.
// Returns (net_ret, gross_ret, turnover), each length T (bar 0 has no return).
py::tuple backtest(darr prices, darr weights, double cost_bps, double borrow_bps_per_bar) {
    auto p = prices.unchecked<2>();
    auto w = weights.unchecked<2>();
    const ssize_t T = p.shape(0), N = p.shape(1);
    if (w.shape(0) != T || w.shape(1) != N) throw std::runtime_error("shape mismatch");
    darr net({T}), gross({T}), turn({T});
    auto n = net.mutable_unchecked<1>();
    auto g = gross.mutable_unchecked<1>();
    auto tu = turn.mutable_unchecked<1>();
    std::vector<double> cur(N, 0.0), drift(N, 0.0);
    const double c = cost_bps * 1e-4, b = borrow_bps_per_bar * 1e-4;
    double carry_gross = 0.0, carry_borrow = 0.0;  // earned over (t-1, t] by the book held at t-1
    for (ssize_t t = 0; t < T; ++t) {
        double traded = 0.0, shortn = 0.0;
        for (ssize_t i = 0; i < N; ++i) {
            double wi = std::isfinite(w(t, i)) ? w(t, i) : 0.0;
            cur[i] = wi;
            traded += std::fabs(wi - drift[i]);
            if (wi < 0) shortn -= wi;
        }
        g(t) = carry_gross;
        n(t) = carry_gross - carry_borrow - c * traded;
        tu(t) = traded;
        if (t + 1 >= T) break;
        double r = 0.0;
        for (ssize_t i = 0; i < N; ++i) {
            double p0 = p(t, i), p1 = p(t + 1, i);
            double ri = (p0 > 0 && std::isfinite(p0) && std::isfinite(p1)) ? p1 / p0 - 1.0 : 0.0;
            r += cur[i] * ri;
            drift[i] = cur[i] * (1.0 + ri);
        }
        double gr = 1.0 + r;
        if (gr > 1e-12)
            for (ssize_t i = 0; i < N; ++i) drift[i] /= gr;
        carry_gross = r;
        carry_borrow = b * shortn;
    }
    return py::make_tuple(net, gross, turn);
}

// Sharpe grid for long/flat MA crossover over every (fast, slow) pair with fast < slow.
// Signal at bar t = (SMA_fast[t] > SMA_slow[t]); held over (t, t+1]; cost per position flip.
darr sweep_ma(darr price, iarr fasts, iarr slows, double cost_bps, double bars_per_year,
              int n_threads) {
    auto p = price.unchecked<1>();
    auto f = fasts.unchecked<1>();
    auto s = slows.unchecked<1>();
    const ssize_t T = p.shape(0), F = f.shape(0), S = s.shape(0);
    std::vector<double> cs(T + 1, 0.0), ret(T, 0.0);
    for (ssize_t t = 0; t < T; ++t) {
        cs[t + 1] = cs[t] + p(t);
        if (t > 0) ret[t] = p(t) / p(t - 1) - 1.0;
    }
    darr out({F, S});
    auto o = out.mutable_unchecked<2>();
    const double c = cost_bps * 1e-4;
    auto work = [&](ssize_t lo, ssize_t hi) {
        for (ssize_t k = lo; k < hi; ++k) {
            ssize_t fi = k / S, si = k % S;
            long long fw = f(fi), sw = s(si);
            if (fw >= sw || fw < 1) {
                o(fi, si) = std::nan("");
                continue;
            }
            double sum = 0, sum2 = 0;
            ssize_t cnt = 0;
            int pos_prev = 0;
            for (ssize_t t = sw - 1; t + 1 < T; ++t) {
                double mf = (cs[t + 1] - cs[t + 1 - fw]) / fw;
                double ms = (cs[t + 1] - cs[t + 1 - sw]) / sw;
                int pos = mf > ms ? 1 : 0;
                double r = pos * ret[t + 1] - c * (pos != pos_prev ? 1.0 : 0.0);
                pos_prev = pos;
                sum += r;
                sum2 += r * r;
                ++cnt;
            }
            double m = sum / cnt, var = sum2 / cnt - m * m;
            o(fi, si) = var > 0 ? m / std::sqrt(var) * std::sqrt(bars_per_year) : std::nan("");
        }
    };
    {
        py::gil_scoped_release rel;
        const ssize_t total = F * S;
        int nt = std::max(1, n_threads);
        std::vector<std::thread> th;
        for (int i = 0; i < nt; ++i) {
            ssize_t lo = total * i / nt, hi = total * (i + 1) / nt;
            th.emplace_back(work, lo, hi);
        }
        for (auto& x : th) x.join();
    }
    return out;
}

PYBIND11_MODULE(_core, m) {
    m.doc() = "hindsight C++ kernels";
    m.def("backtest", &backtest, py::arg("prices"), py::arg("weights"), py::arg("cost_bps") = 0.0,
          py::arg("borrow_bps_per_bar") = 0.0);
    m.def("sweep_ma", &sweep_ma, py::arg("price"), py::arg("fasts"), py::arg("slows"),
          py::arg("cost_bps") = 0.0, py::arg("bars_per_year") = 252.0, py::arg("n_threads") = 1);
}
