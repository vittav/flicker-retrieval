#!/usr/bin/env bash
set -e
mkdir -p data && cd data
curl -LO https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_Dataset.zip
curl -LO https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip
unzip -q Flickr8k_Dataset.zip && unzip -q Flickr8k_text.zip
rm Flickr8k_Dataset.zip Flickr8k_text.zip
