# Kubernetes Deployment, Health Probes & Scaling Evidence (Bonus)

**Roll Number:** `22I-1271`  
**Timestamp (UTC):** `2026-12-05T07:02:00Z`  
**Cluster:** Kind (`kindest/node:v1.36.1`, cluster name `nvda-22i-1271`, namespace `nvda-22i-1271`)  
**Image:** `ghcr.io/ahmedhanbal/nvda-22i-1271:latest`

---

## 1. Manifests Applied
- `k8s/namespace.yaml` — Isolated namespace `nvda-22i-1271`
- `k8s/configmap.yaml` — Environment configuration (`ROLL_NO=22I-1271`, `DATA_MODE=offline`, `DATASET_PATH=/app/data/nvda.csv`)
- `k8s/secret.example.yaml` — Secret template (zero credentials committed)
- `k8s/deployment.yaml` — `Deployment/nvda-api` with CPU/memory requests & limits, **Startup Probe** (`/health`), **Readiness Probe** (`/ready`), and **Liveness Probe** (`/health`)
- `k8s/service.yaml` — `Service/nvda-api` (`NodePort 30080 -> 8000`) load-balancing across ready replicas
- `k8s/hpa.yaml` — `HorizontalPodAutoscaler/nvda-api-hpa` (`minReplicas: 1`, `maxReplicas: 4`, CPU target `70%`)

---

## 2. Verified Health Probes (`kubectl -n nvda-22i-1271 describe deployment nvda-api`)
```text
Replicas:               3 desired | 3 updated | 3 total | 3 available | 0 unavailable
    Image:      ghcr.io/ahmedhanbal/nvda-22i-1271:latest
    Liveness:   http-get http://:http/health delay=15s timeout=5s period=15s #success=1 #failure=3
    Readiness:  http-get http://:http/ready delay=10s timeout=5s period=10s #success=1 #failure=6
    Startup:    http-get http://:http/health delay=5s timeout=5s period=5s #success=1 #failure=24
  Progressing    True    NewReplicaSetAvailable
  Available      True    MinimumReplicasAvailable
```

## 3. Verified Scale-Up (`1 -> 3` Replicas) & All-Pod Probe Checks
Command:
```bash
kubectl -n nvda-22i-1271 scale deployment/nvda-api --replicas=3
kubectl -n nvda-22i-1271 rollout status deployment/nvda-api --timeout=180s
kubectl -n nvda-22i-1271 get pods,deployment,svc,endpoints,hpa -o wide
```

Observed output:
```text
deployment.apps/nvda-api scaled
deployment "nvda-api" successfully rolled out

NAME                           READY   STATUS    RESTARTS   AGE   IP           NODE
pod/nvda-api-976bf9d79-2txcz   1/1     Running   0          38s   10.244.0.8   nvda-22i-1271-control-plane
pod/nvda-api-976bf9d79-59lsd   1/1     Running   0          38s   10.244.0.9   nvda-22i-1271-control-plane
pod/nvda-api-976bf9d79-mck4h   1/1     Running   0          41s   10.244.0.7   nvda-22i-1271-control-plane

NAME                       READY   UP-TO-DATE   AVAILABLE   AGE   IMAGES
deployment.apps/nvda-api   3/3     3            3           10m   ghcr.io/ahmedhanbal/nvda-22i-1271:latest

NAME               TYPE       CLUSTER-IP     PORT(S)          SELECTOR
service/nvda-api   NodePort   10.96.116.39   8000:30080/TCP   app=nvda-api

NAME                 ENDPOINTS
endpoints/nvda-api   10.244.0.7:8000,10.244.0.8:8000,10.244.0.9:8000

NAME                                               REFERENCE             MINPODS   MAXPODS   REPLICAS
horizontalpodautoscaler.autoscaling/nvda-api-hpa   Deployment/nvda-api   1         4         3
```

Direct probe checks on all 3 pods and ClusterIP service DNS (`http://nvda-api.nvda-22i-1271.svc.cluster.local:8000/ready`):
```text
=== POD nvda-api-976bf9d79-2txcz ===
{"status":"ok","roll_no":"22I-1271"}
{"ready":true,"model_version":"nvda-v1"}
=== POD nvda-api-976bf9d79-59lsd ===
{"status":"ok","roll_no":"22I-1271"}
{"ready":true,"model_version":"nvda-v1"}
=== POD nvda-api-976bf9d79-mck4h ===
{"status":"ok","roll_no":"22I-1271"}
{"ready":true,"model_version":"nvda-v1"}
=== SERVICE ROUTING CHECK ===
{"ready":true,"model_version":"nvda-v1"}
```

## 4. Verified Scale-Down (`3 -> 2` Replicas)
```text
deployment.apps/nvda-api scaled
deployment "nvda-api" successfully rolled out

NAME                       READY   UP-TO-DATE   AVAILABLE   AGE
deployment.apps/nvda-api   2/2     2            2           10m
```

> **Operational Note for Replay Mode:** Horizontal scaling (`replicas > 1`) is demonstrated for stateless read/inference availability in offline mode. During single-writer central replay (`DATA_MODE=replay`), run `replicas: 1` (or back `/evidence` with a `ReadWriteMany` PVC + leader election) so only one agent instance polls and writes receipts per event.
