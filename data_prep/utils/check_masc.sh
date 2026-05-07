#!/bin/bash

# Get the paths to the folders from the arguments
audio_folder="$1"
subtitle_folder="$2"

# Check if both arguments are provided
if [ -z "$audio_folder" ] || [ -z "$subtitle_folder" ]; then
    echo "Usage: $0 <audio_folder> <subtitle_folder>"
    exit 1
fi

# Check for missing subtitle files (videos that do not have captions)
for audio_file in "$audio_folder"/*.wav; do
    # Extract the base ID from the audio file (without the .wav extension)
    base_id=$(basename "$audio_file" .wav)

    # Check if the corresponding subtitle file exists
    if [ ! -f "$subtitle_folder/$base_id.ar.vtt" ]; then
        echo "Missing subtitle for: $base_id.wav"
    fi
done

# Check for missing audio files (captions that do not have videos)
for subtitle_file in "$subtitle_folder"/*.ar.vtt; do
    # Extract the base ID from the subtitle file (without the .ar.vtt extension)
    base_id=$(basename "$subtitle_file" .ar.vtt)

    # Check if the corresponding audio file exists
    if [ ! -f "$audio_folder/$base_id.wav" ]; then
        echo "Missing audio for: $base_id.ar.vtt"
    fi
done
