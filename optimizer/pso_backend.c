#include "optimizer.h"
#include "pso_comm.h"

int pso_backend_run(struct optim_problem *problem,
                    const struct optimizer_config *cfg,
                    struct optimizer_result *result) {
    if (!problem || !cfg || !result) return -1;
    if (problem->dimension != PSO_CFG_DIMENSION) return -1;

    struct pso_context pso_ctx = {0};
    pso_ctx.config.population = cfg->population;
    pso_ctx.problem           = problem;
    pso_ctx.algo_ops          = &standard_pso_algo_ops;

    if (execute_pso_algorithm(&pso_ctx) != PSO_SUCCESS) return -1;

    for (int dim = 0; dim < problem->dimension; dim++) {
        result->position[dim] = pso_ctx.global_best.position[dim];
    }
    result->value = pso_ctx.global_best.value;
    return 0;
}