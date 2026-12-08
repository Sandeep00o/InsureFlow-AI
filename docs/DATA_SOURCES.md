# Official Insurance Data Sources

InsureFlow AI uses an allowlist-enforced, SSRF-protected source registry (`sources` table) seeded with official regulatory and insurer portals.

## Seeded Official Sources

| Source Name | URL | Domain | Category | Jurisdiction | Notes |
|---|---|---|---|---|---|
| IRDAI Handbook on Indian Insurance Statistics | `https://irdai.gov.in/handbook-of-indian-insurance` | `irdai.gov.in` | `industry_statistics` | India | Official statistical publication; never used for individual policy coverage clauses. |
| Department of Financial Services – Acts and Policies | `https://financialservices.gov.in/act-and-policies/3485` | `financialservices.gov.in` | `regulatory` | India | Ministry of Finance repository hosting official IRDAI regulations PDFs. |
| Insurance Act 1938 and IRDAI Act 1999 | `https://financialservices.gov.in/insurance-act-1938-and-insurance-regulatory-and-development-authority-act-1999` | `financialservices.gov.in` | `regulatory` | India | Statutory legislative PDFs and notifications. |
| HDFC ERGO Health Policy Wordings | `https://www.hdfcergo.com/download/policy-wordings/health` | `www.hdfcergo.com` | `insurer_policy` | India | Official HDFC ERGO public health policy wordings repository (serves PDFs from `customer-portal-assets.hdfcergo.com`). |
| HDFC ERGO Download Centre | `https://www.hdfcergo.com/Download` | `www.hdfcergo.com` | `insurer_policy` | India | Official HDFC ERGO public download portal (wordings, CIS, brochures). |
| HDFC ERGO Policy Wording Portal | `https://ams.hdfcergo.com/Documents/Policywording` | `ams.hdfcergo.com` | `insurer_policy` | India | Legacy/archive portal URL; checked safely with graceful error handling if DNS/host is unreachable. |

## Adding a New Official Source

1. Ensure the source's domain (or parent domain) is verified as an official regulator or insurer domain and included in `ALLOWED_SOURCE_DOMAINS` in `backend/app/config.py` (or `.env`).
2. Register the source via the **Knowledge Sources** UI tab or `POST /api/sources`.
3. `validate_url_security` verifies HTTPS/HTTP scheme, domain allowlisting, DNS/IP non-private SSRF protection (including RFC 6052 NAT64 unwrapping), `robots.txt` compliance, and safe redirect validation.

## Refreshing & Importing Documents

- **Automated Discovery**: `POST /api/sources/{source_id}/discover` parses links on the registered page and ranks `.pdf` links.
- **Automated Sync**: `POST /api/sources/{source_id}/sync?max_documents=3` downloads validated PDFs (`%PDF-` magic bytes, PyMuPDF page-level text check), deduplicates via SHA-256, and classifies each document.
- **Manual Official PDF Import**: When a portal uses dynamic JavaScript rendering or complex pagination, use the **Manual Official PDF Import** form or `POST /api/sources/{source_id}/import-url` with the direct allowlisted PDF URL.

## Known Licensing & Access Considerations

- All acquisition respects `robots.txt`, configurable request timeouts (`REQUEST_TIMEOUT_SECONDS`), max download limits (`MAX_DOWNLOAD_SIZE_MB`), and per-domain rate limiting (`SOURCE_RATE_LIMIT_SECONDS`).
- Authenticated portals, CAPTCHAs, and paywalls are never bypassed.
- Acquired documents remain subject to the publishing authority's or insurer's copyright and terms of use.
