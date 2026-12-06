# Incident Response Runbook

This runbook defines how Northwind Robotics handles production incidents affecting Atlas Fleet Controller and customer telemetry.

## Severity levels and escalation

A P1 incident is a complete outage, confirmed data loss, or an active safety risk. P1 incidents must be escalated to the on-call incident commander within 15 minutes of detection. A P2 incident is a major degradation with a workaround; it must be escalated within 60 minutes. A P3 incident is a minor issue and is handled on the next business day.

The incident commander owns communication and decision-making during a P1. The technical lead diagnoses the system, and the communications lead posts updates to the public status page every 30 minutes until the incident is resolved.

## Resolution and learning

A postmortem is required for every P1 and P2 incident. The postmortem draft is due within 5 business days of resolution. It must include a timeline, customer impact, root cause, detection gaps and assigned corrective actions. Postmortems are blameless: the goal is system improvement, not individual punishment.

## On-call expectations

The primary on-call engineer acknowledges a page within 5 minutes. The secondary on-call engineer is a backup and joins automatically if the primary does not acknowledge within 10 minutes. On-call rotations run for one week, starting Monday at 09:00 Pacific Time. Runbooks and dashboards must be reviewed during every rotation handoff.
