# PROPOSAL: Mask SSN in Public Application Endpoints

**GitHub Issue:** fleetmule/fleetmule-platform-api#219
**Status:** Proposal
**Priority:** P1 Security Enhancement
**Scope:** Backend (fleetmule-api) + Frontend (fleetmule-web)

## Problem

Public application endpoints (`/api/v1/public/apply/:token/...`) return the full decrypted SSN in API responses. The `_build_app_response()` function in `public.py` includes:

```python
if app.ssn_decrypted:
    res["ssn"] = app.ssn_decrypted  # Full SSN: "123-45-6789"
```

This means:
1. Anyone with the application token URL can view the full SSN via DevTools
2. SSN travels in plaintext over HTTPS (encrypted in transit, but visible in browser)
3. SSN stored in browser memory, history, and any logging proxies
4. Multiple export endpoints also return full SSN (lines 1273, 1339, 3390)

**Note:** The admin/carrier endpoints in `candidates.py` already properly mask to last 4 digits using `_ssn_last_four()`.

## Proposed Change

### Backend
1. In `_build_app_response()`, return masked SSN: `res["ssn"] = mask_ssn(app.ssn_decrypted)` -> `"***-**-6789"`
2. Add a `has_ssn` boolean field so the frontend knows whether SSN has been entered
3. Keep accepting full SSN on save (POST/PATCH) - no change needed
4. For PDF/consent generation (internal use), continue using full decrypted SSN (never sent to browser)

### Frontend
1. Display masked SSN in read-only contexts
2. SSN input field: if SSN exists, show placeholder "***-**-6789" with a "Re-enter to change" UX
3. Only send SSN in save request when the user explicitly re-enters it

## Why It's Worth It

- Eliminates PII exposure through application token links
- Aligns public endpoints with the existing admin endpoint pattern
- Compliance improvement for SOC 2 / FMCSA data handling requirements
- Low UX impact - applicants rarely need to see their full SSN after entering it

## Migration Cost

- **Backend:** ~2 hours (modify `_build_app_response`, add `has_ssn` field, update tests)
- **Frontend:** ~3 hours (update SSN field component, handle masked display, conditional save)
- **Testing:** ~2 hours (integration tests for masked responses, form submission)
- **Risk:** Low - backward compatible with graceful degradation

## Alternatives

1. **Do nothing:** Accept the current behavior as intentional (applicant viewing own SSN)
2. **Server-side session guard:** Only return full SSN within N minutes of initial SSN entry, then mask
3. **Separate "reveal" endpoint:** Require explicit action to view full SSN (like password managers)
