# PROPOSAL: Paginate Unbounded List Endpoints

**GitHub Issue:** fleetmule/fleetmule-platform-api#231
**Status:** Proposal
**Priority:** P4 Performance
**Scope:** Backend (fleetmule-api)

## Problem

Multiple list endpoints return unbounded result sets (`response_model=list[X]`) without pagination. Large carriers with thousands of drivers, inspections, and maintenance records will trigger slow queries and large JSON payloads.

## Audit Results (2026-05-07)

### High Risk (100-10,000+ possible results)

| Endpoint | File | Est. Max | Impact |
|----------|------|----------|--------|
| `GET /compliance/inspections` | compliance.py | 10,000+ | FMCSA data, unbounded |
| `GET /compliance/crashes` | compliance.py | 1,000+ | FMCSA data, unbounded |
| `GET /{carrier_id}/members` | carriers.py | 1,000+ | Large org teams |
| `GET /{vehicle_id}/maintenance-records` | fleet_maintenance.py | 1,000+ | Historical records |
| `GET /{vehicle_id}/dvir-reports` | fleet_maintenance.py | 1,000+ | Daily reports accumulate |
| `GET /global-templates` | esign.py | 1,000+ | All templates, admin only |

### Medium Risk (50-500 possible results)

| Endpoint | File | Est. Max |
|----------|------|----------|
| `GET /{vehicle_id}/odometer-history` | fleet_maintenance.py | 500 |
| `GET /maintenance-alerts` | fleet_maintenance.py | 500 |
| `GET /{inspection_id}/violations` | compliance.py | 500 |
| `GET /{driver_id}/violations` | compliance.py | 500 |
| `GET /memories` | molly_memories.py | 500 |

### Already Paginated (reference)

- `list_candidates` — `FleetPage[CandidateListItem]` with `SortParams`
- `list_drivers` — `FleetPage[DriverListItem]` with `SortParams`
- `list_documents` — `FleetPage[DocumentRead]` with `SortParams`
- `list_conversations` — limit/offset params
- `list_messages` — limit/offset params

## Proposed Fix

### Phase 1: High-risk endpoints (2-3 hours)
1. Replace `response_model=list[X]` with `response_model=FleetPage[X]`
2. Add `sort: SortParams = Depends()` parameter
3. Apply `.offset()` + `.limit()` to existing queries
4. Default page size: 50, max: 200

### Phase 2: Medium-risk endpoints (1-2 hours)
5. Same pattern for medium-risk endpoints
6. Add `size` cap of 200 to all remaining unbounded endpoints

### Phase 3: Frontend updates (2-3 hours)
7. Update affected frontend tables/lists to use paginated API responses
8. Add pagination controls where missing

## Migration Notes

- **Breaking change**: Responses change from `[item, ...]` to `{ items: [...], total: N, page: N, size: N }`
- **Mitigation**: Frontend must be updated in lockstep; coordinate backend+frontend PRs
- **Backward compat option**: Accept `?paginate=true` query param, default to legacy behavior for one release cycle

## Alternatives

1. **Cursor-based pagination** — Better for real-time data but more complex; use for chat/messages (already done)
2. **Hard limit only** — Add `.limit(200)` without full pagination; quick but masks data from users
3. **Stream response** — Use `StreamingResponse` for large exports; orthogonal to pagination
