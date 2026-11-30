# ClearML Setup and Troubleshooting

## Overview

This guide documents the working setup flow for deploying ClearML on the server, including the fixes required for writable host paths and the corrected Elasticsearch configuration.

The goal is to bring up a stable ClearML stack with these core services:

- Web UI
- API server
- File server
- MongoDB
- Redis
- Elasticsearch
- Agent services

---

## Runtime URLs

Once the stack is healthy, the main local endpoints are:

- Web UI: `http://127.0.0.1:8080`
- API server: `http://127.0.0.1:8008`
- File server: `http://127.0.0.1:8081`

If using VS Code port forwarding, the UI can usually be opened through:

- `http://localhost:8080`

---

## Prerequisites

Make sure the following are available on the host:

- Docker daemon running
- Docker Compose v2 available
- Sudo access
- Writable host paths for ClearML persistent data

Useful checks:

```bash
which docker
docker --version
sudo /snap/bin/docker compose version
```

---

## Create Writable Host Paths

The default ClearML compose setup often assumes `/opt/clearml/...` host paths. On this server, `/opt` was effectively unusable for volume creation, so the mounts were moved to writable home-directory paths.

Create the directories:

```bash
mkdir -p ~/clearml-data/logs
mkdir -p ~/clearml-data/config
mkdir -p ~/clearml-data/data/fileserver
mkdir -p ~/clearml-data/data/elastic_7
mkdir -p ~/clearml-data/data/mongo_4/db
mkdir -p ~/clearml-data/data/mongo_4/configdb
mkdir -p ~/clearml-data/data/redis
mkdir -p ./runtime/clearml/agent
```

Set ownership and permissions:

```bash
sudo chown -R "$(id -u):$(id -g)" ~/clearml-data
sudo chown -R "$(id -u):$(id -g)" ./runtime/clearml
chmod -R u+rwX ~/clearml-data
chmod -R u+rwX ./runtime/clearml
```

---

## Kernel Setting for Elasticsearch

Set `vm.max_map_count` before starting the stack:

```bash
sudo sysctl -w vm.max_map_count=262144
```

Persist it:

```bash
echo "vm.max_map_count=262144" | sudo tee -a /etc/sysctl.conf
```

---

## Docker Compose Notes

The following warnings were seen and are not the main blocker:

- unset `CLEARML_HOST_IP`
- unset API keys and git credentials for agent services
- obsolete `version` field in compose

These can be cleaned up later, but they were not the root cause of the failed startup.

---

## Corrected Elasticsearch Block

Use this exact Elasticsearch service block in `docker-compose.yml`:

```yaml
  elasticsearch:
    container_name: clearml-elastic
    hostname: elasticsearch
    image: docker.elastic.co/elasticsearch/elasticsearch:7.17.9
    restart: unless-stopped

    environment:
      - discovery.type=single-node
      - ES_JAVA_OPTS=-Xms512m -Xmx512m
      - bootstrap.memory_lock=true
      - cluster.name=clearml
      - node.name=clearml
      - xpack.security.enabled=false
      - http.compression=true
      - http.compression_level=7
      - cluster.routing.allocation.node_initial_primaries_recoveries=500
      - cluster.routing.allocation.disk.watermark.low=500mb
      - cluster.routing.allocation.disk.watermark.high=500mb
      - cluster.routing.allocation.disk.watermark.flood_stage=500mb
      - reindex.remote.whitelist=*.*

    ulimits:
      memlock:
        soft: -1
        hard: -1
      nofile:
        soft: 65536
        hard: 65536

    volumes:
      - ~/clearml-data/data/elastic_7:/usr/share/elasticsearch/data

    networks:
      backend:
        aliases:
          - elasticsearch
```

### Why this block matters

This fixed two important problems:

1. Elasticsearch was downgraded from 8.x to 7.17.9 for a more stable setup on this machine.
2. The `hostname` and `backend` alias ensured the service name `elasticsearch` became resolvable by other containers.

---

## Recommended Apiserver Network Block

The API server should expose an alias as well:

```yaml
    networks:
      backend:
        aliases:
          - apiserver
      frontend:
```

This helps internal container-to-container resolution for services that need to reach `http://apiserver:8008`.

---

## Volume Path Replacements

Replace problematic `/opt/clearml/...` host mounts with writable paths under `~/...`.

### Example replacements

- `/opt/clearml/logs` → `~/clearml-data/logs`
- `/opt/clearml/config` → `~/clearml-data/config`
- `/opt/clearml/data/fileserver` → `~/clearml-data/data/fileserver`
- `/opt/clearml/data/elastic_7` → `~/clearml-data/data/elastic_7`
- `/opt/clearml/data/mongo_4/db` → `~/clearml-data/data/mongo_4/db`
- `/opt/clearml/data/mongo_4/configdb` → `~/clearml-data/data/mongo_4/configdb`
- `/opt/clearml/data/redis` → `~/clearml-data/data/redis`
- `/opt/clearml/agent` → `./runtime/clearml/agent`

---

## Agent Services Mount Fix

The agent-services block should mount a writable host directory instead of `/opt/clearml/agent`.

Example relevant lines:

```yaml
      CLEARML_AGENT_DOCKER_HOST_MOUNT: "./runtime/clearml/agent:/root/.clearml"
```

and

```yaml
    volumes:
      - /var/run/docker.sock:/var/run/docker.sock
      - ./runtime/clearml/agent:/root/.clearml
```

---

## Clean Restart Procedure

From the ClearML compose directory:

```bash
cd ~/clearml-server
sudo /snap/bin/docker compose down -v
sudo /snap/bin/docker network prune -f
sudo /snap/bin/docker compose up -d
```

---

## Validation Checks

### Check container status

```bash
sudo /snap/bin/docker ps
```

Expected core containers:

- `clearml-elastic`
- `clearml-apiserver`
- `clearml-fileserver`
- `clearml-webserver`
- `clearml-mongo`
- `clearml-redis`
- `clearml-agent-services`

### Check Docker DNS resolution

```bash
sudo /snap/bin/docker exec -it clearml-apiserver getent hosts elasticsearch
sudo /snap/bin/docker exec -it clearml-fileserver getent hosts apiserver
```

Expected style of result:

```bash
172.x.x.x elasticsearch
172.x.x.x apiserver
```

### Check endpoints

```bash
curl -I http://127.0.0.1:8080
curl -v http://127.0.0.1:8008/debug.ping
curl -v http://127.0.0.1:8081/
```

### Check logs

```bash
sudo /snap/bin/docker logs --tail=100 clearml-apiserver
sudo /snap/bin/docker logs --tail=100 clearml-fileserver
```

---

## Health Expectations

A healthy startup should show:

- Web UI returns `200 OK`
- `apiserver` logs progress beyond early initialization
- no repeated `failed connecting to ElasticSearch service`
- no repeated `api_server is misconfigured`
- `fileserver` can reach `apiserver`

---

## Common Failure Modes

### 1. `/opt/clearml` mount failure

Symptom:

```text
read-only file system
```

Fix:
Move host volume paths to writable directories under `~/...`.

### 2. Elasticsearch fails to initialize

Symptom:

```text
failed connecting to ElasticSearch service
```

Fixes:
- set `vm.max_map_count`
- use Elasticsearch `7.17.9`
- ensure hostname and backend alias are set

### 3. Fileserver says API server is misconfigured

Symptom:

```text
ValueError: Connection Error: it seems *api_server* is misconfigured
```

Usually caused by:
- API server not fully up
- Elasticsearch dependency not healthy
- missing internal DNS resolution

### 4. Static UI loads but backend is broken

Symptom:
- `8080` shows HTML
- `8008` or `8081` reset/refuse connections

Meaning:
- frontend is up
- backend startup is incomplete or unhealthy

---

## Suggested Project Configuration Update

If the project config still points ClearML to an old port such as `6006`, update it to the actual runtime values:

```yaml
visualization:
  clearml:
    enabled: true
    host: "127.0.0.1"
    web_port: 8080
    api_port: 8008
    files_port: 8081
    web_url: "http://127.0.0.1:8080"
    api_url: "http://127.0.0.1:8008"
    files_url: "http://127.0.0.1:8081"
```

---

## Next Step After Infra Is Healthy

Once the stack is stable, proceed to central application integration by creating a reusable module such as:

```text
services/side_channel_core/src/monitoring/clearml_integration.py
```

That module should handle:

- task init and close
- config tracking
- scalar metric logging
- artifact upload
- array and JSON logging
- use across train, test, validate, sweeps, and reruns

---

## Quick Command Summary

```bash
sudo sysctl -w vm.max_map_count=262144

echo "vm.max_map_count=262144" | sudo tee -a /etc/sysctl.conf

mkdir -p ~/clearml-data/logs
mkdir -p ~/clearml-data/config
mkdir -p ~/clearml-data/data/fileserver
mkdir -p ~/clearml-data/data/elastic_7
mkdir -p ~/clearml-data/data/mongo_4/db
mkdir -p ~/clearml-data/data/mongo_4/configdb
mkdir -p ~/clearml-data/data/redis
mkdir -p ./runtime/clearml/agent

sudo chown -R "$(id -u):$(id -g)" ~/clearml-data
sudo chown -R "$(id -u):$(id -g)" ./runtime/clearml
chmod -R u+rwX ~/clearml-data
chmod -R u+rwX ./runtime/clearml

cd ~/clearml-server
sudo /snap/bin/docker compose down -v
sudo /snap/bin/docker network prune -f
sudo /snap/bin/docker compose up -d
```

