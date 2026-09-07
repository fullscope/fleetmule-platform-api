#!/usr/bin/env bash
#
# Run a one-off command against a deployed environment, as an ECS task.
#
# Reuses the API task definition, so the command runs on the deployed image with
# the same secrets and environment Terraform wrote to SSM — the database it talks
# to is the real one. This is the mechanism the deploy already uses for Alembic
# migrations (.github/workflows/deploy.yml); this script is the same thing with
# the command left to the caller.
#
#   scripts/ecs_run_oneoff.sh staging    python -m scripts.backfill_roadside_scores
#   scripts/ecs_run_oneoff.sh production python -m scripts.backfill_roadside_scores
#   scripts/ecs_run_oneoff.sh production python -m scripts.backfill_roadside_scores --execute
#
# It waits for the task, prints its CloudWatch logs, and exits with the task's
# own exit code — so a dry run's output is what you see on your terminal.
#
# Needs AWS credentials for the target account. Set FORCE=1 to skip the
# production confirmation prompt (for use from CI, not from a laptop).
set -euo pipefail

ENV_NAME="${1:-}"
shift || true

case "$ENV_NAME" in
  staging|production) ;;
  *)
    echo "usage: $0 <staging|production> <command...>" >&2
    exit 2
    ;;
esac

if [ "$#" -eq 0 ]; then
  echo "error: no command given" >&2
  echo "usage: $0 <staging|production> <command...>" >&2
  exit 2
fi

CLUSTER="fleetmule-platform-${ENV_NAME}"
SERVICE="fleetmule-platform-${ENV_NAME}-api"

echo "environment : ${ENV_NAME}"
echo "cluster     : ${CLUSTER}"
echo "command     : $*"

if [ "$ENV_NAME" = "production" ] && [ "${FORCE:-0}" != "1" ]; then
  printf 'This runs against PRODUCTION data. Type the environment name to continue: '
  read -r CONFIRM
  [ "$CONFIRM" = "production" ] || { echo "aborted"; exit 1; }
fi

# The running service is the source of truth for image, secrets and networking:
# describing it avoids hardcoding a revision that a deploy has since replaced.
TASK_DEF_ARN=$(aws ecs describe-services --cluster "$CLUSTER" --services "$SERVICE" \
  --query 'services[0].taskDefinition' --output text)
aws ecs describe-task-definition --task-definition "$TASK_DEF_ARN" \
  --query taskDefinition > /tmp/oneoff-task-def.json

# Override only the command. Everything else — image, secrets, environment — is
# whatever the service is running, so this cannot drift from the deployed app.
# The command is built as JSON separately rather than with jq's --args: that
# flag's positional handling competes with the file argument, and getting it
# wrong would silently register a task with the wrong command.
CMD_JSON=$(printf '%s\n' "$@" | jq -R . | jq -s -c .)
jq --argjson cmd "$CMD_JSON" '
    .containerDefinitions[0].command = $cmd
    | del(.taskDefinitionArn, .revision, .status, .requiresAttributes,
          .compatibilities, .registeredAt, .registeredBy)' \
  /tmp/oneoff-task-def.json > /tmp/oneoff-registered.json

echo "registering : $(jq -c '.containerDefinitions[0].command' /tmp/oneoff-registered.json)"

ONEOFF_ARN=$(aws ecs register-task-definition \
  --cli-input-json file:///tmp/oneoff-registered.json \
  --query 'taskDefinition.taskDefinitionArn' --output text)

NETWORK=$(aws ecs describe-services --cluster "$CLUSTER" --services "$SERVICE" \
  --query 'services[0].networkConfiguration.awsvpcConfiguration' --output json)
SUBNETS=$(echo "$NETWORK" | jq -c '.subnets')
GROUPS=$(echo "$NETWORK" | jq -c '.securityGroups')

TASK_ARN=$(aws ecs run-task \
  --cluster "$CLUSTER" \
  --task-definition "$ONEOFF_ARN" \
  --launch-type FARGATE \
  --platform-version LATEST \
  --network-configuration "{\"awsvpcConfiguration\":{\"subnets\":${SUBNETS},\"securityGroups\":${GROUPS},\"assignPublicIp\":\"ENABLED\"}}" \
  --query 'tasks[0].taskArn' --output text)

echo "task        : ${TASK_ARN}"
echo "waiting…"
aws ecs wait tasks-stopped --cluster "$CLUSTER" --tasks "$TASK_ARN"

# The command's output is the reason to run it, so fetch the logs rather than
# leaving the operator to find them in the console.
LOG_GROUP=$(jq -r '.containerDefinitions[0].logConfiguration.options["awslogs-group"]' /tmp/oneoff-task-def.json)
LOG_PREFIX=$(jq -r '.containerDefinitions[0].logConfiguration.options["awslogs-stream-prefix"]' /tmp/oneoff-task-def.json)
CONTAINER=$(jq -r '.containerDefinitions[0].name' /tmp/oneoff-task-def.json)
TASK_ID="${TASK_ARN##*/}"

echo "--- logs ---"
aws logs get-log-events \
  --log-group-name "$LOG_GROUP" \
  --log-stream-name "${LOG_PREFIX}/${CONTAINER}/${TASK_ID}" \
  --query 'events[].message' --output text 2>/dev/null || echo "(no logs yet: ${LOG_GROUP})"

EXIT_CODE=$(aws ecs describe-tasks --cluster "$CLUSTER" --tasks "$TASK_ARN" \
  --query 'tasks[0].containers[0].exitCode' --output text)
echo "--- exit ${EXIT_CODE} ---"
[ "$EXIT_CODE" = "0" ] || exit 1
