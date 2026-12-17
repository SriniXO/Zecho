#!/usr/bin/env bash
# One-time setup on a fresh Ubuntu 24.04 EC2 instance. Run as the default `ubuntu` user:
#   curl -fsSL https://raw.githubusercontent.com/SriniXO/Zecho/main/deploy/aws/setup.sh | bash
# First run: installs Docker, adds swap, clones the repo and writes deploy/aws/.env for you to fill in.
# Second run (after filling in .env): builds and starts the backend.
set -euo pipefail

if ! command -v docker > /dev/null; then
  sudo apt-get update
  sudo apt-get install -y docker.io docker-compose-v2 git
fi

# bge-m3 + Qdrant are tight on a 4 GB instance: 2 GB of swap as a safety margin.
if ! swapon --show | grep -q /swapfile; then
  sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab > /dev/null
fi

cd "$HOME"
[ -d Zecho ] || git clone https://github.com/SriniXO/Zecho.git
cd Zecho && git pull --ff-only && cd deploy/aws

if [ ! -f .env ]; then
  cp .env.example .env
  ip=$(curl -fsS https://checkip.amazonaws.com)
  sed -i "s/^DOMAIN=[^ ]*/DOMAIN=${ip//./-}.sslip.io/" .env
  echo
  echo "Now fill in LLM_API_KEY and HF_TOKEN:  nano ~/Zecho/deploy/aws/.env"
  echo "Then run this script again."
  exit 0
fi

grep -qE '^LLM_API_KEY=[^ ]+' .env && grep -qE '^HF_TOKEN=[^ ]+' .env \
  || { echo "LLM_API_KEY and HF_TOKEN must be set in ~/Zecho/deploy/aws/.env"; exit 1; }

sudo docker compose up -d --build
domain=$(grep -oP '^DOMAIN=\K[^ ]+' .env)
echo
echo "Building and starting (first time ~10-15 min). Follow it with:  sudo docker compose -f ~/Zecho/deploy/aws/docker-compose.yml logs -f"
echo "When ready:  https://$domain/health  shows \"ready\": true"
