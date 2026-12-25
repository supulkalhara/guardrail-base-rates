export DOCKER_CONFIG="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)/.docker"
export DOCKER_HOST="unix://$HOME/.colima/default/docker.sock"
# model weights live outside the repository (about 9 GB)
export GB_CACHE="${GB_CACHE:-$HOME/.cache/guardrail-bench}"
