#!/bin/bash
# Complete TensorBoard monitoring setup

echo "Starting TensorBoard monitoring for TSP training..."
echo ""

# Start TensorBoard server in background
tensorboard --logdir=tensorboard_logs --port=6006 --bind_all &
TB_PID=$!
echo "TensorBoard server started (PID: $TB_PID)"
echo "Dashboard: http://localhost:6006"
echo ""

# Wait for TensorBoard to start
sleep 2

# Start logger
echo "Starting metrics logger..."
python tensorboard_logger.py

# Cleanup on exit
kill $TB_PID 2>/dev/null
