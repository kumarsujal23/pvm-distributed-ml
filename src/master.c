#include <stdio.h>
#include <stdlib.h>
#include "pvm3.h"

#define NUM_TASKS 6
#define MSGTAG_PARAMS 1
#define MSGTAG_RESULT 2

int main() {
    int mytid, tids[NUM_TASKS];
    int i, n_spawned;
    float best_acc = -1.0;
    float best_C   = 0.0;
    int   best_iter = 0;

    // Hyperparameter grid: C and max_iter
    float Cs[]      = {0.01, 0.1, 1.0, 10.0, 100.0, 1000.0};
    int   iters[]   = {100,  200, 300, 500,   750,   1000  };

    mytid = pvm_mytid();
    printf("Master TID: %d\n", mytid);
    printf("Sending %d hyperparameter combinations to slaves...\n\n", NUM_TASKS);

    n_spawned = pvm_spawn("slave", (char **)0, PvmTaskHost, "10.145.12.84", 3, tids);
    n_spawned += pvm_spawn("slave", (char **)0, PvmTaskHost, "kumar-IdeaPad-3-15IAU7", 3, tids+3);
    printf("Spawned %d slave tasks\n\n", n_spawned);

    // Send each slave its hyperparameters
    for (i = 0; i < n_spawned; i++) {
        pvm_initsend(PvmDataDefault);
        pvm_pkfloat(&Cs[i],   1, 1);
        pvm_pkint(&iters[i],  1, 1);
        pvm_send(tids[i], MSGTAG_PARAMS);
        printf("Sent to slave %d -> C=%.4f, max_iter=%d\n", i, Cs[i], iters[i]);
    }

    printf("\nWaiting for results...\n\n");

    // Collect results from all slaves
    for (i = 0; i < n_spawned; i++) {
        float C, acc;
        int   max_iter;
        pvm_recv(-1, MSGTAG_RESULT);
        pvm_upkfloat(&C,        1, 1);
        pvm_upkint(&max_iter,   1, 1);
        pvm_upkfloat(&acc,      1, 1);
        printf("Result received -> C=%.4f  max_iter=%d  accuracy=%.4f\n", C, max_iter, acc);
        if (acc > best_acc) {
            best_acc  = acc;
            best_C    = C;
            best_iter = max_iter;
        }
    }

    printf("\n========== BEST HYPERPARAMETERS ==========\n");
    printf("C=%.4f   max_iter=%d   accuracy=%.4f\n", best_C, best_iter, best_acc);
    printf("==========================================\n");

    pvm_exit();
    return 0;
}

