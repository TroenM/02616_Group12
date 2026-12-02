#!/bin/bash
#BSUB -J div_64_eq_conv[4-5]
#BSUB -o outputs/convergence/div_64_eq_conv_%J_%I.out
#BSUB -e outputs/convergence/div_64_eq_conv_%J_%I.err

#BSUB -q hpcintro
#BSUB -R "select[model==XeonE5_2650v4]"
#BSUB -W 03:55
#BSUB -R "rusage[mem=2GB]"
#BSUB -n 96
#BSUB -R "span[ptile=24]"

NS=(256 384 512 768 1024)

source modules.sh
source .venv/bin/activate

cd src/disjoint_boundaries

BASH_IDX=$((LSB_JOBINDEX - 1))
MAP=8:package

mpirun -n 64 --map-by ppr:${MAP} --bind-to core --report-bindings \
  python main.py -N ${NS[$BASH_IDX]} --tol 1e-4 --maxit 100000 --tag conv --mapping \
  64_even --impl float64 --dtype float64 --outdir ../../results/
