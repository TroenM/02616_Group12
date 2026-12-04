#!/bin/bash
#BSUB -J div_48_f64_conv[5-5]
#BSUB -o outputs/convergence/div_48_f64_conv_%J_%I.out
#BSUB -e outputs/convergence/div_48_f64_conv_%J_%I.err

#BSUB -q hpcintro
#BSUB -R "select[model==XeonE5_2650v4]"
#BSUB -W 01:30
#BSUB -R "rusage[mem=1GB]"
#BSUB -n 48
#BSUB -R "span[ptile=24]"

NS=(32 64 128 256 512)
MAXITS=(5000 15000 50000 150000 250000)

source modules.sh
source .venv/bin/activate

cd src/disjoint_boundaries

BASH_IDX=$((LSB_JOBINDEX - 1))

mpirun -n 48 --map-by ppr:12:package --bind-to core --report-bindings \
  python main.py -N ${NS[$BASH_IDX]} --tol 1e-3 --maxit ${MAXITS[$BASH_IDX]} \
  --tag conv --mapping 48_full --impl 4_full_sockets --dtype float64 --outdir ../../results/