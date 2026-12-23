#!/usr/bin/env bash
# dashboard.sh [start|stop|status]   training curves at http://localhost:6006, on this machine only
# long_run.sh starts it. It reads logs/train-*.log and stays up after the training; `stop` ends it.
set -euo pipefail
source ~/pi05-sim/env.sh; D=$P/dashboard; T=(tmux -L pi05-dashboard); URL=http://localhost:6006
up() { "${T[@]}" has-session -t =dashboard 2>/dev/null; }
case ${1:-start} in
    start)
        if up; then echo "already running: $URL"; exit; fi
        rm -rf "$D/tb"; mkdir -p "$D/tb"  # generated from the logs at every start
        "${T[@]}" new-session -d -s dashboard -n reader \
            "nice -n 10 '$D/.venv/bin/python' '$D/train_log_to_tb.py' '$P/logs' '$D/tb' --follow 20 2>&1 | tee '$D/reader.log'"
        "${T[@]}" new-window -d -t =dashboard: -n web \
            "nice -n 10 '$D/.venv/bin/tensorboard' --logdir '$D/tb' --host 127.0.0.1 --port 6006 --reload_interval 20 2>&1 | tee '$D/web.log'"
        echo "starting: $URL" ;;
    stop) if up; then "${T[@]}" kill-session -t =dashboard; echo stopped; else echo "not running"; fi ;;
    status) if up; then "${T[@]}" list-windows -t =dashboard -F '#{window_name} running'; echo "$URL"; else echo "not running"; fi ;;
    *) sed -n 2,3p "$0"; exit 2 ;;
esac
