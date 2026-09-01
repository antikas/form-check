# Form Check - project context

## Context authority

This file owns runtime-neutral project context. Provider-specific files import it and contain mechanics only.

Read `README.md` and `CONTRIBUTING.md` before changing analysis or reporting behaviour.

## Project boundary

This public repository provides deterministic, local video analysis for selected lifting movements. It uses ordinary video and local pose estimation to produce coaching feedback.

The project does not provide medical diagnosis. Claims must stay within the supported camera angles, lifts, and evidence described in the public documentation.

## Change rules

- Keep video processing local unless the user explicitly chooses an external service.
- Preserve deterministic calculations and make confidence or visibility limits explicit.
- Do not add personal training history, private application code, credentials, or private source context.
- Keep the packaged Claude skill aligned with the public command surface.
- Use the documented focused checks for code changes. Instruction-only changes need import, scope, and public-safety checks.

## Publication relationship

The private `calpr` repository is the complete application source. This repository is its curated open projection and must remain independently usable.
