#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include "optim_problem.h"
#define OPTIM_MAX_DIM 8

typedef enum {
    OPTIMIZER_PSO = 1,
    OPTIMIZER_GA = 2
} optimizer_type;

struct optimizer_result {
    double position[OPTIM_MAX_DIM];
    double value;
};

struct optimizer_config { int population; };
struct optimizer_result { double position[OPTIM_MAX_DIM]; double value; };
// typedef int (*optimizer_fn)(struct optim_problem *, const struct optimizer_config *, struct optimizer_result *);
int optimizer_run(optimizer_type type, struct optim_problem *problem,
                  const struct optimizer_config *cfg, struct optimizer_result *result);
int pso_backend_run(struct optim_problem *problem,
                    const struct optimizer_config *cfg, struct optimizer_result *result);
#endif // OPTIMIZER_H