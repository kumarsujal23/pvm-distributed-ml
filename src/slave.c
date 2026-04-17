#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include "pvm3.h"

#define MSGTAG_PARAMS 1
#define MSGTAG_RESULT 2

int main() {
    int   mytid, parent;
    float C, accuracy;
    int   max_iter;
    char  cmd[512];
    char  result_file[64];
    FILE *fp;

    mytid  = pvm_mytid();
    parent = pvm_parent();
    printf("Slave TID: %d started\n", mytid);

    // Receive hyperparameters
    pvm_recv(parent, MSGTAG_PARAMS);
    pvm_upkfloat(&C,        1, 1);
    pvm_upkint(&max_iter,   1, 1);
    printf("Slave %d: received C=%.4f, max_iter=%d\n", mytid, C, max_iter);

    // Run python training script
    snprintf(result_file, sizeof(result_file), "/tmp/pvm_result_%d.txt", mytid);
    snprintf(cmd, sizeof(cmd),
        "python3 /home/%s/pvm_ml_project/train.py %.6f %d %s",
        getenv("USER"), C, max_iter, result_file);
    system(cmd);
    printf("Slave %d: done training, waiting so you can see me!\n", mytid);
    fflush(stdout);
    sleep(30);


    // Read accuracy result
    fp = fopen(result_file, "r");
    if (fp) {
        fscanf(fp, "%f", &accuracy);
        fclose(fp);
    } else {
        accuracy = 0.0;
        printf("Slave %d: ERROR - could not read result file!\n", mytid);
    }

    printf("Slave %d: final accuracy=%.4f\n", mytid, accuracy);

    // Send result back to master
    pvm_initsend(PvmDataDefault);
    pvm_pkfloat(&C,        1, 1);
    pvm_pkint(&max_iter,   1, 1);
    pvm_pkfloat(&accuracy, 1, 1);
    pvm_send(parent, MSGTAG_RESULT);

    pvm_exit();
    return 0;
}
