NS=(200 300 400 500 600 700)
MAXIT=200
P=24

mkdir -p outputs
mkdir -p outputs/test_1x24_vs_2x12
mkdir -p results/test_1x24_vs_2x12

for N in "${NS[@]}"; do
  # wall time: ~30 min per iteration on 1 core, divided by P, plus margin
  MIN=$((MAXIT / P + 15))
  WALL=$(printf "%02d:%02d" $((MIN / 60)) $((MIN % 60)))
  # memory per core: ~6 GB total at N=500, split over P ranks, plus 1 GB
  MEM=$((6000 / P + 1000))

  bsub <<JOB
#!/bin/bash
#BSUB -J one_full_N${N}_P${P}[1-1]
#BSUB -o outputs/test_1x24_vs_2x12/one_full_N${N}_P${P}_%J_%I.out
#BSUB -e outputs/test_1x24_vs_2x12/one_full_N${N}_P${P}_%J_%I.err
#BSUB -q hpcintro
#BSUB -R "select[model==XeonE5_2650v4]"
#BSUB -W ${WALL}
#BSUB -R "rusage[mem=${MEM}MB]"
#BSUB -n 24
#BSUB -R "span[ptile=24]"

source modules.sh
source .venv/bin/activate
cd src/disjoint_boundaries

REP=\$((LSB_JOBINDEX - 1))
echo "$LSB_MCPU_HOSTS"    
mpirun -n ${P} python3 main.py -N ${N} --maxit ${MAXIT} --tol 0 --tag size_scale --outdir ../../results/test_1x24_vs_2x12/ --mapping one_full
JOB

  bsub <<JOB
#!/bin/bash
#BSUB -J two_halves_N${N}_P${P}[1-1]
#BSUB -o outputs/test_1x24_vs_2x12/two_halves_N${N}_P${P}_%J_%I.out
#BSUB -e outputs/test_1x24_vs_2x12/two_halves_N${N}_P${P}_%J_%I.err
#BSUB -q hpcintro
#BSUB -R "select[model==XeonE5_2650v4]"
#BSUB -W ${WALL}
#BSUB -R "rusage[mem=${MEM}MB]"

# Reserve two machines
#BSUB -n 48
#BSUB -R "span[ptile=24]"

source modules.sh
source .venv/bin/activate
cd src/disjoint_boundaries


REP=\$((LSB_JOBINDEX - 1))
echo "$LSB_MCPU_HOSTS"    
mpirun -n 24 --map-by socket --report-bindings python3 main.py -N ${N} --maxit ${MAXIT} --tol 0 --tag size_scale --outdir ../../results/test_1x24_vs_2x12/ --mapping two_halves
JOB

done
