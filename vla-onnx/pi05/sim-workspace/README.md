# pi0.5 on simulator recordings: the `~/pi05-sim` workspace

Scripts that run the excavator fine-tune ([../../kaivuriprokkis/RTC_TRAINING.md](../../kaivuriprokkis/RTC_TRAINING.md))
on a DGX Spark. They expect to be in `~/pi05-sim`, next to the data, caches and logs:

```bash
mkdir -p ~/pi05-sim && cp -r env.sh scripts dashboard ~/pi05-sim/
~/pi05-sim/scripts/setup_all.sh      # uv, the repositories, OpenPI's environment
~/pi05-sim/scripts/fetch_base.sh     # pi05_base weights
~/pi05-sim/scripts/image.sh          # Docker image of the exporter
```

| Script | Use |
|---|---|
| `pc_encode.sh NAME` | on the simulator PC: shrink a recording and send it to the Spark |
| `new_set.sh RECORDING SHORT` | arrived episodes to a training set and a held-out set |
| `long_run.sh DATASET EXP` | train; start it in tmux: `tmux -L pi05 new-session -d -s EXP "bash ~/pi05-sim/scripts/long_run.sh DATASET EXP"` |
| `stop_run.sh EXP [now]` | end after the next checkpoint, or at once |
| `export_run.sh DATASET EXP STEP BUNDLE` | checkpoint to a checked bundle |
| `dashboard.sh start\|stop\|status` | training curves |

## Dashboard

TensorBoard at <http://localhost:6006>, on the Spark only. `long_run.sh` starts it; it stays up after the training.
It reads `logs/train-*.log` and shows loss, held-out loss per checkpoint, gradient norm, seconds per step and free
memory for every run. It has its own environment:

```bash
source ~/pi05-sim/env.sh; cd ~/pi05-sim/dashboard
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python tensorboard tensorboardX
```
