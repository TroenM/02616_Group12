N=1000
MAXIT=200
# PS=(1 2 4 8 12 24 48 64)
PS=(64)
# MPI.Compute_dims(P, 3) for each P, passed explicitly with --dim so the rankfile matches
#DIMS=("1,1,1" "2,1,1" "2,2,1" "2,2,2" "3,2,2" "4,3,2" "4,4,3" "4,4,4")
DIMS=("4,4,4")

mkdir -p outputs
mkdir -p results/divide_64_sausage

for i in "${!PS[@]}"; do
    P=${PS[$i]}
    # wall time: ~30 min per iteration on 1 core, divided by P, plus margin
    MIN=$(( 30 * MAXIT / P + 15 ))
    WALL=$(printf "%02d:%02d" $(( MIN / 60 )) $(( MIN % 60 )))

# reserve 4 full nodes (96 cores) so placement is identical and nodes are not shared
{ cat <<JOB
#!/bin/bash
#BSUB -J strong_N${N}_P${P}_saus[1-5]
#BSUB -o outputs/strong_N${N}_P${P}_saus_%J_%I.out
#BSUB -e outputs/strong_N${N}_P${P}_saus_%J_%I.err
#BSUB -q hpcintro
#BSUB -R "select[model==XeonE5_2650v4]"
#BSUB -W 02:59
#BSUB -R "rusage[mem=2000MB]"
#BSUB -n 96
#BSUB -R "span[ptile=24]"
N=${N}; MAXIT=${MAXIT}; P=${P}; DIMS=${DIMS[$i]}
JOB
cat <<'JOB'

source modules.sh
source .venv/bin/activate
cd src/disjoint_boundaries
REP=$((LSB_JOBINDEX - 1))
echo "$LSB_MCPU_HOSTS"

# Rankfile: rank r sits at (x,y,z) in the Cartesian grid (row-major).
# Node: halve the first two even axes -> each node gets a 2x2 "column" of the grid.
# Socket: first half of a node's ranks on socket 0 (cpus 0-11), rest on socket 1 (cpus 12-23).
IFS=, read -r -a D <<< "$DIMS"
S=(); for a in 0 1 2; do (( D[a] % 2 == 0 && ${#S[@]} < 2 )) && S+=($a); done
HOSTS=($(echo $LSB_HOSTS | tr ' ' '\n' | uniq))
NLOC=$(( P >> ${#S[@]} )); H=$(( (NLOC + 1) / 2 )); CNT=(0 0 0 0)
RF=/tmp/rankfile_${LSB_JOBID}_${LSB_JOBINDEX}
for ((r = 0; r < P; r++)); do
    c=($(( r / (D[1]*D[2]) )) $(( r / D[2] % D[1] )) $(( r % D[2] )))
    node=0; for a in "${S[@]}"; do node=$(( node*2 + c[a]*2/D[a] )); done
    k=${CNT[node]}; CNT[node]=$((k + 1))
    echo "rank $r=${HOSTS[node]} slot=$(( k < H ? k : 12 + k - H ))"
done > $RF
cat $RF

mpirun -n $P --map-by rankfile:file=$RF --bind-to core --report-bindings \
    python3 main.py -N $N --maxit $MAXIT --dim $DIMS --tol 0 --tag scaling --rep $REP --outdir ../../results/divide_64_sausage/
JOB
} | bsub
done
