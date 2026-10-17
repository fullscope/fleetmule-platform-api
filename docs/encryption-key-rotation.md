# Rotating the Fernet key (`APP_ENCRYPTION_KEY`)

Secrets at rest — SSNs, integration tokens and webhook secrets, payment cards,
connector and MCP client secrets, inbox channel secrets, portal logins and the
account 2FA seed — are Fernet ciphertext under one platform key. This is how to
replace that key, on a schedule or because it leaked.

## What holds the key

Every process that reads or writes those columns, and all of them on the same
database, so all of them change together:

| Host | SSM parameter |
|---|---|
| fm-api API, Celery worker and beat, browser worker | `/fleetmule-platform-api/<env>/APP_ENCRYPTION_KEY` |
| fm-tgbot (production) | the same parameter |
| fleetmule-driver-api | `/fleetmule-driver-api/<env>/APP_ENCRYPTION_KEY` |

Operators cannot read these parameters; the steps below are run by someone who
can write them.

## Before you start

- **Every host above runs a fleetmule-core release that reads
  `APP_ENCRYPTION_KEYS`** (ENG-1085 or later). A host on an older release reads
  only `APP_ENCRYPTION_KEY`, so it cannot read anything written under the new
  key: it reads the stored secret as an error.
- **Every task definition above passes `APP_ENCRYPTION_KEYS`** from an SSM
  parameter of its own, beside `APP_ENCRYPTION_KEY`. That is a one-time change
  in fleetmule-infra (the API, worker, browser-worker and bot task definitions,
  and driver-api's), made before the first rotation; until it is, the steps
  below have nowhere to write the list.
- Generate the new key somewhere nothing logs it:
  `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`.

`APP_ENCRYPTION_KEYS` is a comma-separated list, newest first. The first key
encrypts; any key in it decrypts. When it is set, `APP_ENCRYPTION_KEY` is not
read, which is what lets a host still on an older release keep reading the
single key during the steps below.

## Steps

Each step is: write the parameters, then restart **every** host above and wait
until no task from before the restart is still running. Moving on while one is
leaves a task that cannot read what the others write.

1. **Teach every host the new key.** `APP_ENCRYPTION_KEYS=<old>,<new>`. The old
   key still encrypts, so nothing is written yet that a task without the new
   key cannot read.
2. **Encrypt with the new key.** `APP_ENCRYPTION_KEYS=<new>,<old>`.
3. **Re-encrypt what is stored.** As a one-off task on the API's task
   definition, from fleetmule-platform-api:

   ```bash
   scripts/ecs_run_oneoff.sh production fleetmule-core-encrypt-columns --rotate
   scripts/ecs_run_oneoff.sh production fleetmule-core-encrypt-columns --rotate --commit
   scripts/ecs_run_oneoff.sh production fleetmule-core-encrypt-columns --rotate
   ```

   The first run is a dry run: it prints, per column, how many tokens it would
   rotate. The last must show **0 rotated and 0 undecryptable in every
   column**; run `--commit` again until it does (a secret saved during the run
   is counted as changed and left for the next). `--commit` writes in one
   transaction, so every row it rotates stays locked until the run ends and the
   app's writes to those rows wait: run it off-peak. The output names columns
   and row ids, never a value. It also reports `not yet encrypted` plaintext in
   `EncryptedString` columns: that is `fleetmule-core-encrypt-columns
   --commit`'s job, not a reason to stop.

   An **undecryptable** row holds a token no configured key reads. The app
   cannot read it either; it needs the key it was written under, and removing
   the old key will not make it worse. Find out which key that is before
   step 4.
4. **Remove the old key.** `APP_ENCRYPTION_KEYS=<new>` and
   `APP_ENCRYPTION_KEY=<new>`.

Short-lived ciphertext outside the database expires on its own between steps
2 and 4 and needs nothing: the connector access-token cache in Redis (ten
minutes at most) and the PKCE verifier inside a connector's OAuth state (ten
minutes).

## When the key leaked

Run the same steps without waiting between them beyond the restarts. Rotation
protects what is written from now on and what is stored once step 3 is done;
whoever held the old key could already read everything encrypted under it, so
the secrets themselves — integration tokens, webhook secrets, connector
credentials — have to be revoked at each provider as well.

## Where it is implemented

All in fleetmule-core, which this app runs at its pinned release:

- `fleetmule_core/db/encryption.py` — `EncryptionService` over `MultiFernet`,
  `configured_keys`.
- `fleetmule_core/db/encrypt_columns.py` — the command. The columns it walks are
  found from the models: every `EncryptedString` column, and every column whose
  `info` carries `FERNET_CIPHERTEXT` or `FERNET_IN_JSON`. A new column holding
  ciphertext needs one of the three, or it keeps the old key in use.
  fleetmule-core's `tests/test_encryption_rotation.py` pins the list, and
  fails on a column named `*_encrypted`, or read through a `*_decrypted`
  property, that has none.
