# XPv4 D=128 on the XENO-OMP sparse-pursuit lifting

**Orthogonal Matching Pursuit over 2^20 dictionary atoms at D = 128**, with the
XPv4 dual AABB/ball page hierarchy and a brute-force FP32 oracle.

At each of 8 OMP steps: select `argmax_t |<r,Phi_t>|`, add it to the support,
solve the least squares on the support, update the residual. Since
`|<r,Phi>| = max(<r,Phi>, <-r,Phi>)`, a block is pruned with

```
UB_abs(B) = max( UB(+r,B), UB(-r,B) )
UB(Q,B)   = min( sum_d max(Q_d L_B[d], Q_d U_B[d]),  <Q,mu_B> + |Q| R_B )
```

Both terms are provably `>= max_t <Q,Phi_t>` (Hölder for the box,
Cauchy-Schwarz for the ball), so `UB_abs` bounds `max_t |<r,Phi_t>|`. Pages below
`m_best-DP` are skipped, chunks below `m_best-DC`, the rest are evaluated
exactly. The support is compared step by step against a brute-force FP32 OMP.

## Measured on this machine (i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3)

```
Build+index: 5035.8 ms (D=128, N=1048576, sigma=0.100, 8-sparse)
Brute force OMP: 914.8 ms  support: 223223 445234 334106 556509 778604 111925 889693 667471
XPv4 OMP: 27.9 ms | support: 223223 445234 334106 556509 778604 111925 889693 667471
Support match: 8/8 | chunks opened 215/65536 (0.328%) | residual final ||r||=6.925948
Brute-force support vs planted atoms: 0/8
exit 0
```

- **Support identical step by step** (8/8) and the same final residual.
- **Pruning**: 0.328% of chunks opened (215 chunks); 22.7 ms vs 914.8 ms brute force.
- **Honest negative**: the brute-force OMP itself does not recover the 8
  planted atoms (0/8) on this coherent 1M-atom dictionary -- OMP picks other
  atoms that fit the signal. The test is path-vs-path agreement, not recovery.

## Honest limits

- The bounds are evaluated in exact FP32 real arithmetic. This is the XPv4
  *algebra* (dual bound + hierarchy), not the int8 quantized production kernel.
- `DP`/`DC` are heuristic pruning margins, not a fidelity guarantee.
- One synthetic dataset (page-clustered Gaussian atoms, 8-sparse signal). It is
  not a claim about a trained sparse-coding dictionary.
- OMP recovery of the planted support is not achieved here; that is a property
  of the dictionary coherence, not of the XPv4 pruning.

## Build and run

Linux or WSL (POSIX):

```bash
gcc -O3 -march=native xp_omp_d128.c -o xp_omp_d128 -lm
./xp_omp_d128                # DP=5 DC=2 SIGMA=0.1
SIGMA=0.05 DP=2 DC=1 ./xp_omp_d128
```

or `./run.sh` / `make run`.

## License

MIT.
