#!/usr/bin/env bash
set -e
rm -rf deploy && mkdir -p deploy/data/Flicker8k_Dataset

# code + index
cp -r src embeddings deploy/
rm -rf deploy/src/__pycache__ deploy/src/ui/__pycache__

# only the 1,000 indexed images
while read -r name; do
  cp "data/Flicker8k_Dataset/$name" deploy/data/Flicker8k_Dataset/
done < data/Flickr_8k.testImages.txt

cp deploy_files/README.md deploy_files/requirements.txt deploy/
echo "deploy/ ready: $(ls deploy/data/Flicker8k_Dataset | wc -l) images"
