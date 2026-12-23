#!/bin/bash

JOB=25834.master
PIPE_PID=2780410
TRAIN_PID=2207376

(
echo "========================================================"
echo "        Reviewer-1 H100 Resource Contention Report"
echo "========================================================"
date

echo
echo "================ PBS JOB =================="
qstat -fx $JOB

echo
echo "================ SYSTEM LOAD =================="
uptime

echo
top -b -n1 | head -30

echo
echo "================ NVIDIA SMI =================="
nvidia-smi

echo
echo "================ GPU PROCESS MONITOR =================="
nvidia-smi pmon -c 1

echo
echo "================ GPU TELEMETRY (10 sec) =================="
nvidia-smi dmon -s pucmt -d 1 -c 10

echo
echo "================ PIPELINE PROCESS =================="
ps -fp $PIPE_PID

echo
echo "================ TRAINING PROCESS =================="
ps -fp $TRAIN_PID

echo
echo "================ CHILD PROCESSES =================="
ps --ppid $TRAIN_PID -f

echo
echo "================ CPU AFFINITY =================="
taskset -pc $TRAIN_PID

echo
echo "================ TRAINING LOG =================="
tail -40 Reviewer1Logs.txt

echo
echo "================ EXPERIMENT PROGRESS =================="
tail -10 logs/reviewer_pipeline_summary.csv 2>/dev/null

echo
echo "================ ITERATION METRICS =================="
tail -5 logs/iteration_metrics.csv 2>/dev/null

) > reviewer1_resource_report.txt

echo
echo "Report saved as:"
pwd
echo "reviewer1_resource_report.txt"
