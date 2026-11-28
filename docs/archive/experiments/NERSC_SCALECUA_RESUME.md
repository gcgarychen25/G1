# Perlmutter continuation of the ScaleCUA pilot

The first job restores update 3 and stops at update 4. The second job restores update 4 and stops at update 9. Commitments to the optimizer, sampling order, batch size, and 27-update learning-rate schedule are encoded in the existing checkpoint identity. `stop_after_step` controls the exit after a successful update while leaving that schedule intact. Each bounded segment keeps every optimizer checkpoint.

Stage the repository, pinned base directory, exact native export, and full parent checkpoint on Perlmutter scratch. The archived baseline configuration supplies the base file hashes. Clone CUA-Lite at the recorded revision if a later recipe requires native parser generation. The manifest pilot verifies the native export and does not run that parser generation stage.

Build the container from `scripts/nersc/Containerfile` and migrate it with `podman-hpc migrate` so compute nodes can access it. Prepare a new run directory with the original config, staged native export, target update, and internal time limit.

```sh
python3 scripts/nersc/prepare-pilot-config.py ORIGINAL_CONFIG NATIVE_EXPORT RUN_DIR \
  --target 4 --seconds 4200

sbatch --parsable --account GPU_ACCOUNT --time 01:30:00 scripts/nersc/train-pilot.slurm \
  REPOSITORY RUN_DIR/config.json CHECKPOINT_3 CHECKPOINT_3_SHA256 IMAGE
```

The job verifies the parent checkpoint directory hash and the pinned base weights. It uses one A100 80 GB under the shared QoS. Slurm wall time bounds GPU allocation usage. Keep the newest complete `checkpoint-N` directory with its optimizer, scheduler, RNG, trainer state, and identity together. Verify its hash before restarting from it in a new run directory. Use the `adapter` directory for inference and retain the `checkpoint-N` directory for further training. Archive the data manifest, resolved configs, package list, Slurm job IDs and accounting, and the full checkpoint outside scratch for durable storage.

The step-9 adapter is intended for the existing frozen Modal ten-task evaluation. Compare it to the archived base and step-6 results using the same rollout protocol.
