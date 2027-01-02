# Buddy-MLIR Governance

## 1. Overview

Buddy-MLIR is an open compiler framework connecting PyTorch, MLIR, and diverse hardware for compiler research, hardware-software co-design, and reproducible model execution. This document explains how the `buddy-compiler/buddy-mlir` project is organized and how decisions are made.

## 2. Roles

- **Chair:** Coordinates the project, delegates tasks, plans succession, and makes final technical decisions after community discussion. A **Vice Chair** may also be appointed to share these duties.
- **Maintainer:** Maintains assigned areas of the codebase and helps with code review, testing, documentation, compatibility, and releases.
- **Contributor:** Anyone who contributes code, docs, tests, reviews, bug reports, or ideas. Everyone is welcome to propose and discuss changes.

### Current Team

**@zhanghb97** serves as Chair. Code ownership follows [CODEOWNERS](CODEOWNERS):

| GitHub ID | Role & Scope |
| --- | --- |
| @zhanghb97 | Chair; overall coordination and default owner; frontend, midend, and backend |
| @R-Tars | Maintainer; frontend and midend |
| @WuXintong123 | Maintainer; midend and backend |

## 3. How Decisions Are Made

- **Routine PRs:** Must pass CI checks.
- **Major changes:** Big changes to architecture, team membership, or support policies require at least **7 days** of public discussion in an Issue or RFC, followed by a clear decision (with reasons) from the Chair or Vice Chair. Silence does not count as approval.
- **Stable releases:** Release packages must pass a clean install test plus basic import, CLI, and model checks. Each release publishes its dependencies, supported platforms, and test results.

## 4. Becoming a Maintainer

Consistent contributors who show sound technical judgment and good teamwork can be nominated by a Maintainer or directly by the Chair. Non-code work—such as documentation, reviews, and testing—counts just as much as code.

Once the candidate accepts, the nomination stays open for **7 days** of public feedback. The Chair and Vice Chair then confirm the appointment and update this document, [CODEOWNERS](CODEOWNERS), and repository permissions.

## 5. Stepping Down

- **Stepping down voluntarily:** Maintainers can step down anytime and remain credited for their work.
- **Inactivity:** If a maintainer has been inactive for **6 months** (reviews, docs, and mentoring all count as active; planned leave pauses the clock), we will reach out and give them at least **30 days** to reply, with a reminder 7 days before the deadline.
- **Handover:** Within **7 days** of stepping down, ongoing work is handed over, this file and [CODEOWNERS](CODEOWNERS) are updated, and write access is removed (with shared credentials rotated if needed).

## 6. Resolving Disagreements

- **Technical disagreements:** Discuss them openly in public channels. Unresolved issues are settled by the Chair, Vice Chair, and Maintainers—or by a simple majority vote among maintainers if consensus cannot be reached. Decisions can be revisited if new evidence comes up.
- **Serious violations:** Removing someone for severe misconduct or long-term unavailability requires an independent review and at least **14 days** for the person to respond.

## 7. Project Independence

Project roles belong to individuals, not their employers or sponsors. Employment, sponsorship, or donations do not grant special control. This document does not transfer any assets or place Buddy-MLIR under a foundation.

## 8. Code of Conduct & Security

- **Code of Conduct:** Everyone participating in Buddy-MLIR is expected to follow our [Code of Conduct](CODE_OF_CONDUCT.md) (Contributor Covenant 2.0) and [Contributing Guide](CONTRIBUTING.md). Report conduct issues privately to **hongbin2019@iscas.ac.cn**; project leaders will review reports fairly and protect your privacy.
- **Security:** Report security vulnerabilities privately to **hongbin2019@iscas.ac.cn** as described in [SECURITY.md](SECURITY.md), separate from conduct reports or technical discussions.

## 9. Updating This Document

Adopting this document requires **7 days** of public review and agreement from current repository owners, the Chair, and at least two maintainers. Future updates require a pull request with at least **14 days** for public discussion, followed by updating related docs and permissions.

## 10. Using AI Tools

AI tools are welcome for coding, testing, reviews, docs, and summaries, under a few practical rules:

- **Humans stay accountable:** A real person must understand, verify, and take responsibility for everything they submit. Note major AI assistance (tool and scope) in your PR; minor spelling or wording fixes don't need disclosure.
- **Real tests and clean licenses:** Compiler changes still require regression tests and trusted reference checks. Never fake test runs, benchmarks, or citations—clearly note any checks you did not run—and make sure AI-assisted output respects open-source licenses.
- **People decide, not AI:** AI holds no maintainer role or vote. It cannot approve releases, change permissions, or make team decisions, and contributors are never penalized based solely on "AI detector" scores.
- **Protect private data and bots:** Do not send secrets, private code, unpatched vulnerabilities, or personal data to external AI services without permission. Any automated bot running in the project needs a human owner, minimal permissions, usage limits, and an off switch (privileged access requires an RFC).
