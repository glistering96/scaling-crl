#!/usr/bin/env python3
"""
Real-time TensorBoard logger for TSP training.
Monitors metrics.jsonl and eval_metrics.jsonl, logs to TensorBoard.
"""
import json
import time
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
import argparse


def tail_file(filepath, start_pos=0):
    """Read new lines from file."""
    with open(filepath, 'r') as f:
        f.seek(start_pos)
        lines = f.readlines()
        new_pos = f.tell()
    return lines, new_pos


def monitor_and_log(run_dir, log_dir='tensorboard_logs'):
    """Monitor training and log to TensorBoard."""
    run_path = Path(run_dir)
    metrics_file = run_path / 'metrics.jsonl'
    eval_file = run_path / 'eval_metrics.jsonl'
    
    writer = SummaryWriter(log_dir)
    print(f"TensorBoard logging to: {log_dir}")
    print(f"Monitoring: {run_dir}")
    print(f"View at: http://localhost:6006")
    print("\nPress Ctrl+C to stop\n")
    
    metrics_pos = 0
    eval_pos = 0
    
    try:
        while True:
            # Log training metrics
            if metrics_file.exists():
                lines, metrics_pos = tail_file(metrics_file, metrics_pos)
                for line in lines:
                    try:
                        data = json.loads(line.strip())
                        step = int(data.get('envsteps', 0))
                        
                        # Log all training metrics
                        for key, value in data.items():
                            if isinstance(value, (int, float)) and key != 'envsteps':
                                writer.add_scalar(f'training/{key}', value, step)
                    except (json.JSONDecodeError, ValueError):
                        pass
            
            # Log eval metrics
            if eval_file.exists():
                lines, eval_pos = tail_file(eval_file, eval_pos)
                for line in lines:
                    try:
                        data = json.loads(line.strip())
                        epoch = int(data.get('epoch', 0))
                        
                        # Log all eval metrics
                        for key, value in data.items():
                            if isinstance(value, (int, float)) and key != 'epoch':
                                writer.add_scalar(f'eval/{key}', value, epoch)
                    except (json.JSONDecodeError, ValueError):
                        pass
            
            writer.flush()
            time.sleep(2)  # Check every 2 seconds
            
    except KeyboardInterrupt:
        print("\nStopping TensorBoard logger...")
        writer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_dir', type=str, help='Training run directory')
    parser.add_argument('--log_dir', type=str, default='tensorboard_logs', 
                        help='TensorBoard log directory')
    args = parser.parse_args()
    
    if args.run_dir:
        run_dir = args.run_dir
    else:
        # Auto-detect latest run
        runs = sorted(Path('.').glob('tsp_*'), key=lambda p: p.stat().st_mtime, reverse=True)
        if not runs:
            print("No training run found!")
            exit(1)
        run_dir = str(runs[0])
    
    monitor_and_log(run_dir, args.log_dir)
