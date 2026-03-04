#include <iostream>
#include <string>
#include <cmath>
#include <chrono>
#include "../third_party/json.hpp"

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

using json = nlohmann::json;

struct HOResult {
  double E0;
  double E_end;
  double drift_max_abs;
  int steps;
  double dt;
};

static inline double energy(double x, double v, double omega) {
  return 0.5 * (v*v + (omega*omega) * (x*x));
}

static HOResult simulate_ho_rk4(double omega, double x0, double v0, double dt, int steps) {
  double x = x0, v = v0;
  const double E0 = energy(x, v, omega);
  double drift_max = 0.0;
  auto acc = [&](double x_) { return -(omega*omega) * x_; };

  for (int i = 0; i < steps; i++) {
    double k1x = v;               double k1v = acc(x);
    double x2 = x + 0.5*dt*k1x;   double v2 = v + 0.5*dt*k1v;
    double k2x = v2;              double k2v = acc(x2);
    double x3 = x + 0.5*dt*k2x;   double v3 = v + 0.5*dt*k2v;
    double k3x = v3;              double k3v = acc(x3);
    double x4 = x + dt*k3x;       double v4 = v + dt*k3v;
    double k4x = v4;              double k4v = acc(x4);

    x += (dt/6.0) * (k1x + 2*k2x + 2*k3x + k4x);
    v += (dt/6.0) * (k1v + 2*k2v + 2*k3v + k4v);

    double Ei = energy(x, v, omega);
    double drift = std::abs(Ei - E0);
    if (drift > drift_max) drift_max = drift;
  }

  HOResult r;
  r.E0 = E0; r.E_end = energy(x, v, omega);
  r.drift_max_abs = drift_max; r.steps = steps; r.dt = dt;
  return r;
}

// 升级点 1：新增 category 字段，让 Python 能快速分类错误
static json make_error(int id, const std::string& code, const std::string& category, const std::string& message) {
  return json{
    {"id", id}, 
    {"error", {{"code", code}, {"category", category}, {"message", message}}}
  };
}

static json handle_request(const json& req) {
  int id = req.value("id", -1);
  if (id < 0) return make_error(-1, "ERR_BAD_REQUEST", "REQUEST", "missing id");

  std::string method = req.value("method", "");
  
  // 升级点 2：增加节点能力查询接口 (为后续接入大模型和异构硬件调度铺路)
  if (method == "get_capabilities") {
#ifdef _WIN32
    int pid = _getpid();
#else
    int pid = getpid();
#endif
    json result = {
      {"protocol", "jsonl-stdin-stdout-v1"},
      {"pid", pid},
      {"supports_fp64", true},
      {"backends", {"cpu"}}, 
      {"kernels", {"ho_energy_drift_rk4"}}
    };
    return json{{"id", id}, {"result", result}};
  }

  if (method!= "run_kernel") return make_error(id, "ERR_UNKNOWN_METHOD", "REQUEST", "method must be run_kernel or get_capabilities");

  json params = req.value("params", json::object());
  std::string kernel = params.value("kernel", "");
  std::string dtype = params.value("dtype", "");

  // 严格的精度防线：如果不是 FP64，打上 DTYPE 错误标签
  if (dtype!= "float64") return make_error(id, "ERR_UNSUPPORTED_DTYPE", "DTYPE", "only float64 is supported in this server");

  if (kernel == "ho_energy_drift_rk4") {
    double omega = params.value("omega", 1.0);
    double x0 = params.value("x0", 1.0);
    double v0 = params.value("v0", 0.0);
    double dt = params.value("dt", 0.01);
    int steps = params.value("steps", 1000);

    // 参数防线：如果参数不合理，打上 PARAMS 错误标签
    if (!(dt > 0.0) || steps <= 0) {
        return make_error(id, "ERR_BAD_PARAMS", "PARAMS", "dt must be > 0 and steps must be > 0");
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    HOResult r = simulate_ho_rk4(omega, x0, v0, dt, steps);
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    json result = {
      {"kernel", kernel}, {"dtype", "float64"}, {"omega", omega}, {"x0", x0}, {"v0", v0},
      {"dt", r.dt}, {"steps", r.steps}, {"E0", r.E0}, {"E_end", r.E_end},
      {"drift_max_abs", r.drift_max_abs}, {"runtime_ms", ms}
    };
    return json{{"id", id}, {"result", result}};
  }
  return make_error(id, "ERR_UNKNOWN_KERNEL", "KERNEL", "unknown kernel: " + kernel);
}

int main() {
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    try {
      json req = json::parse(line);
      json resp = handle_request(req);
      std::cout << resp.dump() << "\n";
      std::cout.flush();
    } catch (const std::exception& e) {
      json resp = make_error(-1, "ERR_PARSE", "PARSE", e.what());
      std::cout << resp.dump() << "\n";
      std::cout.flush();
    }
  }
  return 0;
}