# Failed integration event replay

Before replaying an event, identify the original event identifier and verify whether the downstream system has already applied it. Replaying without this check can duplicate state changes.

If the event has not been applied, copy it to the controlled replay queue with the same business identifier and a new attempt identifier. Replay a single message first, observe the acknowledgement and compare the resulting state. Do not bulk replay while the downstream dependency remains unhealthy.

Close the incident only after the dead-letter count stops growing, sampled records reconcile and the replay evidence is attached to the incident timeline.
