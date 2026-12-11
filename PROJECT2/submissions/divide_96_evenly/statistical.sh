N=1000
MAXIT=200
#PS=(1 2 4 8 12 24 48 64 80 96)
PS=(96)
# package = socket; socket 0 = cpus 0-11, socket 1 = cpus 12-23
# 12 RANKS DOES NOT WORK!! It just distributes all 3 ranks on socket1 and none on socket2 :^(
#MAPS=(1:node 1:node 1:node 1:package 3:node 3:package 6:package 8:package 10:package 12:package)
MAPS=(12:package)

mkdir -p outputs
mkdir -p results/divide_96_evenly

for i in "${!PS[@]}"; do
    P=${PS[$i]}
    MAP=${MAPS[$i]}
    # wall time: ~30 min per iteration on 1 core, divided by P, plus margin
    MIN=$(( 30 * MAXIT / P + 15 ))
    WALL=$(printf "%02d:%02d" $(( MIN / 60 )) $(( MIN % 60 )))

# always reserve 4 full nodes (96 cores) so placement is identical and nodes are not shared
bsub <<JOB
#!/bin/bash
#BSUB -J strong_N${N}_P${P}[1-5]
#BSUB -o outputs/strong_N${N}_P${P}_%J_%I.out
#BSUB -e outputs/strong_N${N}_P${P}_%J_%I.err
#BSUB -q hpcintro
#BSUB -R "select[model==XeonE5_2650v4]"
#BSUB -W 02:59
#BSUB -R "rusage[mem=2000MB]"
#BSUB -n 96
#BSUB -R "span[ptile=24]"

source modules.sh
source .venv/bin/activate
cd src/disjoint_boundaries

REP=\$((LSB_JOBINDEX - 1))
echo "\$LSB_MCPU_HOSTS"
mpirun -n ${P} --map-by ppr:${MAP} --bind-to core --report-bindings \
    python3 main.py -N ${N} --maxit ${MAXIT} --tol 0 --tag scaling --rep \$REP --outdir ../../results/divide_96_evenly/
JOB
done

