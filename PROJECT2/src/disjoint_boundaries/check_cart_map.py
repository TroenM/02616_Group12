import json
import os
from time import perf_counter, sleep

import numpy as np
# Need to import njit before mpi to avoid segfaults


from disjoint_boundaries.arguments import get_args # isort: skip
from disjoint_boundaries.functions import jacobi_iteration, FunctionHandler # isort: skip
from disjoint_boundaries.mpi_helper import (
    create_comm_datatypes,
) # isort: skip

from mpi4py import MPI  # isort: skip

# Read arguments
t_setup = -perf_counter()
args = get_args()
NUM_DECOMPS_PER_AXIS = args.dim
Nx, Ny, Nz = args.nodes
MAXIT = args.maxit
TOL = args.tol
REORDER = args.reorder

# Define cartesian communicator
comm = MPI.COMM_WORLD
dims = MPI.Compute_dims(comm.Get_size(), NUM_DECOMPS_PER_AXIS)
cart_comm = comm.Create_cart(dims, periods=[False] * 3, reorder=REORDER)
rank = cart_comm.rank
P = cart_comm.Get_size()
coords = cart_comm.Get_coords(rank)

if rank == 0:
    print(f"{MAXIT=}, {TOL=}, {dims=}, {Nx=}")

sleep(comm.rank)
print(f"World comm: {comm.rank} -> Cart: {rank}")

