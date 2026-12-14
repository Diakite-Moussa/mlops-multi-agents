#!/usr/bin/env bash
# Crée les comptes MinIO dédiés aux agents (idempotent : on peut le relancer).
# Usage : bash scripts/setup_agent_accounts.sh   (MinIO démarré, Docker lancé)
set -euo pipefail
export MSYS_NO_PATH_CONV=1            # Git Bash sous Windows ne doit pas réécrire les chemins « /policies »
cd "$(dirname "$0")/.."

# charge .env (tr -d '\r' retire les fins de ligne Windows qui casseraient les valeurs)
set -a; source <(tr -d '\r' < .env); set +a

PORT="${MINIO_ENDPOINT##*:}"
POLICIES_DIR="$(pwd -W 2>/dev/null || pwd)/infra/minio/policies"

# mc tourne dans un conteneur jetable ; MC_HOST_local définit l'alias « local » (compte root)
mc() {
  docker run --rm \
    --add-host=host.docker.internal:host-gateway \
    -e "MC_HOST_local=http://${MINIO_ROOT_USER}:${MINIO_ROOT_PASSWORD}@host.docker.internal:${PORT}" \
    -v "${POLICIES_DIR}:/policies:ro" \
    "${MC_IMAGE:-local/mc}" "$@"
}

create_agent() {   # create_agent <nom> <utilisateur> <mot de passe>
  local name="$1" user="$2" password="$3"
  echo "== agent ${name} =="
  mc admin user add local "$user" "$password"
  mc admin policy create local "agent-${name}" "//policies/agent-${name}.json"
  mc admin policy attach local "agent-${name}" --user "$user" || echo "(politique déjà attachée)"
}

create_agent data "${AGENT_DATA_USER:?AGENT_DATA_USER manquant dans .env}" \
                  "${AGENT_DATA_PASSWORD:?AGENT_DATA_PASSWORD manquant dans .env}"
create_agent training "${AGENT_TRAINING_USER:?AGENT_TRAINING_USER manquant dans .env}" \
                      "${AGENT_TRAINING_PASSWORD:?AGENT_TRAINING_PASSWORD manquant dans .env}"


create_agent qa "${AGENT_QA_USER:?AGENT_QA_USER manquant dans .env}" \
                "${AGENT_QA_PASSWORD:?AGENT_QA_PASSWORD manquant dans .env}"
create_agent release "${AGENT_RELEASE_USER:?AGENT_RELEASE_USER manquant dans .env}" \
                     "${AGENT_RELEASE_PASSWORD:?AGENT_RELEASE_PASSWORD manquant dans .env}"
echo "terminé."