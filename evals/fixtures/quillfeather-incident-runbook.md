# Quillfeather Labs Incident Response Runbook

This runbook covers production incidents affecting the Tidewatch cloud service and the sensor fleet.

## Severity levels

SEV1 means flood alerts are not being delivered to customers, or customer data has been exposed. The on-call engineer must acknowledge a SEV1 page within 5 minutes. SEV2 means a major feature is degraded, such as dashboards failing to load, while alerts still flow. A SEV2 page must be acknowledged within 20 minutes. SEV3 covers minor defects with a workaround and is handled during business hours.

## Roles

The first responder becomes incident commander until they hand the role over explicitly. The incident commander coordinates and does not debug. A separate communications lead writes customer updates. For a SEV1, the first public status page update is due within 30 minutes of acknowledgement, and further updates follow every hour until resolution.

## Escalation

If the primary on-call engineer does not acknowledge a page in time, the pager moves to the secondary. If the secondary also misses it, the head of platform engineering is called directly by phone.

## On-call rotation

The rotation changes every Monday at noon. Each on-call week earns a stipend of 250 euros, and any engineer paged between midnight and six in the morning may start work late the next day.

## After the incident

Every SEV1 and SEV2 requires a written post-incident review within five working days. Reviews are blameless: they describe what the system allowed to happen, not who made a mistake. Each action item gets one named owner and a due date.

## Known failure modes

The most frequent cause of delayed alerts is a backlog in the message queue named heron-ingest. Scaling the alert workers to twelve replicas usually clears it. Never purge the queue, because unprocessed readings cannot be recovered from the sensors after they are sent.
