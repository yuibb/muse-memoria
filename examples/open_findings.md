# 所見台帳（サンプル open_findings.md）

## Pending verification

- [Removed phrase check] status: pending_verification
  target: memory/derived/SUMMARY.md
  expect_absent: already removed phrase
  expires: 2026-12-15
- [Within grace period] status: pending_verification
  target: memory/derived/SUMMARY.md
  expect_absent: pending zombie phrase
  expires: 2026-12-15
- [Expired zombie] status: pending_verification
  target: memory/derived/SUMMARY.md
  expect_absent: expired zombie phrase
  expires: 2026-12-05
