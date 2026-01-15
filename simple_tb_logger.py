#!/usr/bin/env python3
"""
Simple TensorBoard logger that parses training.log
"""
import re
import time
import ast
import numpy as np
from torch.utils.tensorboard import SummaryWriter

def parse_metrics_from_log(log_file='training.log'):
    """Parse metrics from training log."""
    pattern = r"epoch (\d+) out of \d+ complete\. metrics: ({.*})"
    
    with open(log_file, 'r') as f:
        content = f.read()
    
    matches = re.findall(pattern, content)
    return matches

def safe_eval_metrics(metrics_str):
    """Safely evaluate metrics string, handling JAX Array() representations."""
    # Replace Array(..., dtype=...) with just the value
    cleaned = re.sub(r'Array\(([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)[^)]*\)', r'\1', metrics_str)
    # Now evaluate the cleaned string
    return ast.literal_eval(cleaned)

def main():
    writer = SummaryWriter('tensorboard_logs')
    print("TensorBoard logger started")
    print("Monitoring: training.log")
    print("View at: http://localhost:6006")
    print("\\nPress Ctrl+C to stop\\n")
    
    last_epoch = -1
    
    try:
        while True:
            matches = parse_metrics_from_log()
            
            for epoch_str, metrics_str in matches:
                epoch = int(epoch_str)
                
                if epoch <= last_epoch:
                    continue
                
                last_epoch = epoch
                
                # Parse metrics dict
                try:
                    metrics = safe_eval_metrics(metrics_str)
                    
                    # Log training metrics
                    step = int(metrics.get('training/envsteps', epoch * 1000000))
                    for key, value in metrics.items():
                        if isinstance(value, (int, float, np.number)):
                            writer.add_scalar(key, float(value), step)
                    
                    print(f"Logged epoch {epoch}, step {step}")
                    writer.flush()
                except Exception as e:
                    print(f"Error parsing epoch {epoch}: {e}")
            
            time.sleep(5)  # Check every 5 seconds
            
    except KeyboardInterrupt:
        print("\\nStopping...")
        writer.close()

if __name__ == '__main__':
    main()
