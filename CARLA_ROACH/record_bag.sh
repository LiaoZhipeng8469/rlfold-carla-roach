#!/bin/bash

# record topic
# TOPICS="/camera/image_raw /dvs/events"
TOPICS="/rosout"

DURATION=10 # record time duration 10(s)
PREFIX="rosbag_record"

# output dir
OUTPUT_DIR="$HOME/rosbag_records"
mkdir -p $OUTPUT_DIR

echo "start rosbag,every${DURATION}sec record${DURATION}sec bagfile..."

while true; do
    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    
    OUTPUT_FILE="${OUTPUT_DIR}/${PREFIX}_${TIMESTAMP}.bag"
    
    echo "Start: ${OUTPUT_FILE}"
    rosbag record --duration=$DURATION -O $OUTPUT_FILE $TOPICS
    
    if [ $? -eq 0 ]; then
        echo "Success: ${OUTPUT_FILE}"
    else
        echo "Failed: ${OUTPUT_FILE}"
    fi
    
    echo "Wait ${DURATION}sec, before next record ..."
    sleep $DURATION
done