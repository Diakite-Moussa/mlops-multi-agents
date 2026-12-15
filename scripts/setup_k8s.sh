#!/usr/bin/env bash
# Configure Minikube, le registre Docker local (:5050), le RBAC et génère logs/release.kubeconfig.
# Usage : bash scripts/setup_k8s.sh
set -euo pipefail
export MSYS_NO_PATH_CONV=1
cd "$(dirname "$0")/.."

set -a; source <(tr -d '\r' < .env); set +a

NAMESPACE="${K8S_SERVING_NAMESPACE:-mlops-serving}"
KUBECONFIG_OUT="${RELEASE_KUBECONFIG:-logs/release.kubeconfig}"
REGISTRY_PORT=5050

echo "== 1. Cluster Minikube =="
if ! minikube status >/dev/null 2>&1; then
  minikube start --driver=docker
fi
kubectl config use-context minikube >/dev/null

echo "== 2. Registre Docker local (localhost:${REGISTRY_PORT}) =="
if ! docker ps -a --format '{{.Names}}' | grep -qx 'mlops-registry'; then
  docker run -d --restart=unless-stopped -p "${REGISTRY_PORT}:5000" --name mlops-registry registry:2 >/dev/null
else
  docker start mlops-registry >/dev/null || true
fi
docker network connect minikube mlops-registry 2>/dev/null || true
REG_IP="$(docker inspect -f '{{.NetworkSettings.Networks.minikube.IPAddress}}' mlops-registry)"

docker rm -f mlops-registry-bridge >/dev/null 2>&1 || true
docker run -d --restart=unless-stopped \
  --name mlops-registry-bridge \
  --network container:minikube \
  alpine/socat "TCP-LISTEN:${REGISTRY_PORT},fork,reuseaddr" "TCP:${REG_IP}:5000" >/dev/null

echo "== 3. Namespace, RBAC et Secret MinIO =="
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/rbac.yaml

kubectl -n "${NAMESPACE}" create secret generic minio-serving-credentials \
  --from-literal="MINIO_USER=${AGENT_RELEASE_USER:?AGENT_RELEASE_USER manquant}" \
  --from-literal="MINIO_PASSWORD=${AGENT_RELEASE_PASSWORD:?AGENT_RELEASE_PASSWORD manquant}" \
  --dry-run=client -o yaml | kubectl apply -f -

echo "== 4. Génération du kubeconfig restreint (${KUBECONFIG_OUT}) =="
mkdir -p "$(dirname "${KUBECONFIG_OUT}")"
SERVER="$(kubectl config view --raw --minify --flatten -o jsonpath='{.clusters[0].cluster.server}')"
CA_DATA="$(kubectl config view --raw --minify --flatten -o jsonpath='{.clusters[0].cluster.certificate-authority-data}')"
TOKEN="$(kubectl -n "${NAMESPACE}" create token agent-release --duration=168h)"

cat > "${KUBECONFIG_OUT}" <<EOF
apiVersion: v1
kind: Config
clusters:
  - name: minikube-restricted
    cluster:
      certificate-authority-data: ${CA_DATA}
      server: ${SERVER}
contexts:
  - name: agent-release-context
    context:
      cluster: minikube-restricted
      namespace: ${NAMESPACE}
      user: agent-release
current-context: agent-release-context
users:
  - name: agent-release
    user:
      token: ${TOKEN}
EOF

echo "== 5. Vérification RBAC (moindre privilège) =="
CAN_DEPLOY="$(kubectl --kubeconfig "${KUBECONFIG_OUT}" auth can-i create deployments -n "${NAMESPACE}" || true)"
CAN_KUBESYS="$(kubectl --kubeconfig "${KUBECONFIG_OUT}" auth can-i list pods -n kube-system || true)"
echo "Déployer dans ${NAMESPACE} : ${CAN_DEPLOY} (attendu : yes)"
echo "Lire kube-system          : ${CAN_KUBESYS} (attendu : no)"
if [ "${CAN_DEPLOY}" != "yes" ] || [ "${CAN_KUBESYS}" != "no" ]; then
  echo "ERREUR : vérification RBAC échouée" >&2
  exit 1
fi
echo "terminé."