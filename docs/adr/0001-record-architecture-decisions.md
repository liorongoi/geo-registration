# 1. Record architecture decisions

Date: 2026-12-09 · Status: accepted

## Context

The plan, the SRS and the architecture document set the design. Choices made while building
need a place where the reason is kept next to the code.

## Decision

Each significant decision gets a short numbered Markdown file in `docs/adr/`: context,
decision, consequences. A superseded decision is kept and marked as such.

## Consequences

Reviewers can see why, not only what. Changing a decision means a new ADR.
