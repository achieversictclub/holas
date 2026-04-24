# Uganda Insights Sentinel — Full Project Audit (February 2026)

## Scope & Method

This audit is based on the file snapshots you provided:

- `package.json`
- `next.config.js`
- `src/app/layout.tsx`
- `src/app/page.tsx`
- `src/app/api/momo/request-to-pay/route.ts`

Because the full repository tree and source files were not available in this workspace, findings below are **evidence-based from the supplied excerpts** and prioritized for implementation sequencing.

---

## Executive Summary

The project has a strong UI foundation and modern stack alignment (Next.js 14 + React 18), but the backend payment route currently has a **critical trust violation**: it records payments as `completed` immediately, without visible payment-provider verification or server-side validation controls. This is the primary security and financial integrity risk.

Primary priorities:

1. **Stop auto-completing payments in API route** and move to a verified async lifecycle.
2. **Add strict input validation and abuse controls** (schema validation + throttling).
3. **Harden config and operational observability** (runtime env checks + structured logs).
4. **Clean dead client code and externalize economic indicators** to dynamic data sources.

---

## Findings by Severity

## 🔴 Critical

### 1) Payment route marks transactions as completed without proof-of-payment verification
**Evidence:** `src/app/api/momo/request-to-pay/route.ts` inserts records with `status: 'completed'` immediately after accepting request JSON.

**Risk:**
- Fraud vector (any caller can request arbitrary `phone/amount` and have it recorded as paid).
- Reconciliation drift with real MoMo provider records.
- Potential revenue leakage and incident response overhead.

**Required fix:**
- Replace optimistic status with a safe state machine:
  - `initiated` → `pending_provider_confirmation` → `completed | failed | expired`
- Persist provider request ID / reference.
- Verify via callback webhook + signed payload (or polling with provider transaction ID).
- Enforce idempotency keys per client request.

---

## 🟠 High

### 2) Missing request payload validation and sanitization in payment endpoint
**Evidence:** Raw `await req.json()` destructuring with no schema checks.

**Risk:**
- Invalid amounts (negative, non-numeric, absurd max).
- Bad phone formats and dirty data.
- Expanded attack surface (unexpected payload shapes).

**Required fix:**
- Use runtime schema (e.g., Zod) with strict constraints:
  - `phone`: normalized E.164 format for supported countries.
  - `amount`: finite positive decimal, bounded min/max.
- Reject unknown fields.
- Return typed error responses (`400`, `422`) with stable codes.

### 3) No visible authentication/authorization on sensitive money API route
**Evidence:** Route snippet shows no auth checks before payment insertion.

**Risk:**
- Unauthorized internal/external calls.
- Scripted abuse / fake request floods.

**Required fix:**
- Require authenticated principal (session/JWT/service token).
- Add role/permission checks.
- Apply API throttling and bot resistance (rate limit by IP + subject).

---

## 🟡 Medium

### 4) Economic indicators are hardcoded in homepage content
**Evidence:** `GDP: 6.3% | CBR: 9.75%` and static UI indicators in `src/app/page.tsx`.

**Risk:**
- Stale intelligence signals in a platform marketed as “Sentinel”.
- Reduced stakeholder trust when values drift from official releases.

**Recommended fix:**
- Move indicators to server-fetched data with timestamp and source metadata.
- Display `as_of` date clearly.
- Add stale-data fallback badge (e.g., “last updated 14 days ago”).

### 5) Unused imports in homepage component
**Evidence:** `useState`, `useEffect` imported but not used.

**Risk:**
- Build lint noise and maintainability degradation.

**Recommended fix:**
- Remove unused imports and enable CI lint gates.

---

## 🟢 Low

### 6) Next.js image domain policy uses deprecated key shape for modern versions
**Evidence:** `images.domains` present in `next.config.js`.

**Risk:**
- Future migration friction and less explicit control compared to `remotePatterns`.

**Recommended fix:**
- Move to `images.remotePatterns` with protocol/hostname restrictions.

### 7) Metadata and branding consistency opportunities
**Evidence:** `layout.tsx` metadata is concise but minimal for SEO/share cards.

**Recommended fix:**
- Extend with `openGraph`, `twitter`, canonical metadata, and product-specific descriptors.

---

## Security Posture Snapshot

| Control Area | Current Snapshot (from excerpts) | Target State |
|---|---|---|
| Payment Integrity | Auto-complete on insert | Verified lifecycle with provider callback + reconciliation |
| Input Validation | None shown | Strict runtime schema validation |
| AuthN/AuthZ | None shown on payment route | Required authenticated access + permissions |
| Abuse Prevention | None shown | IP+identity rate limiting and anomaly alerts |
| Secret Handling | Env forwarding configured | Runtime checks + fail-fast for missing critical secrets |
| Auditability | Basic DB insert path | Correlation IDs + structured logs + immutable event trail |

---

## 30/60/90 Day Remediation Plan

### Day 0–30 (Stabilize)
- Refactor payment API to default `pending` status only.
- Add Zod (or equivalent) schema validation and typed error payloads.
- Add auth middleware and route-level authorization.
- Add basic throttling and idempotency keys.

### Day 31–60 (Harden)
- Implement provider callback verification (signature/HMAC).
- Add transaction reconciliation job and mismatch alerts.
- Add structured logging with correlation IDs and audit dashboard.

### Day 61–90 (Operational Excellence)
- Migrate indicators to live source pipelines.
- Add SLOs for payment success latency and reconciliation freshness.
- Add security tests (fuzzing payloads, auth bypass tests, replay tests).

---

## Suggested Engineering Backlog (Implementation-ready)

1. **`feat(payments): introduce payment status machine`**
2. **`feat(api): add request schema validation for momo request-to-pay`**
3. **`feat(security): add authz + rate limiting on payment routes`**
4. **`feat(observability): correlation IDs and structured event logs`**
5. **`refactor(ui): load macro indicators from server data source`**
6. **`chore(frontend): remove unused React imports and enforce lint in CI`**
7. **`chore(next): migrate image config to remotePatterns`**

---

## Final Assessment

The platform is promising at the UX layer, but payment integrity controls must be corrected before production-scale usage. The current route behavior can create false-positive payment states and accounting risk. Once lifecycle verification, validation, and auth controls are implemented, the system will be significantly closer to enterprise-grade reliability for sovereign intelligence workflows.
