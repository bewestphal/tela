#include "check.h"
#include "plan/plan.h"

using namespace h3;

int main() {
  return check::run("plan_spark_layers", [] {
    plan::Settings settings;
    plan::set(settings, "spark", "on");
    plan::set(settings, "spark-dense-layers", "2");
    plan::set(settings, "spark-warmup", "0");
    plan::set(settings, "spark-min-rows", "256");
    layout::Layout layout;
    layout.rows = 8192;
    layout.segments.push_back({0, layout.rows, layout::Kind::video, 8, 32, 32});
    for (int step : {0, 1}) {
      for (int block : {0, 1, 2, 49}) {
        const plan::Position pos{step, 2, block, &layout};
        check::require(plan::is_dense_step(settings, pos) == (block < 2), "unexpected Spark layer selection");
      }
    }
    for (const char* value : {"-1", "51"}) {
      auto error = check::error_of([&] { plan::set(settings, "spark-dense-layers", value); });
      check::require(error.find("spark-dense-layers") != std::string::npos, "invalid dense layer count accepted");
    }
  });
}
