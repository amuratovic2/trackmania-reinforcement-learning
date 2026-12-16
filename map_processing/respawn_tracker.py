class RespawnTracker:

    def __init__(self, segment_tracker):
        self.tracker = segment_tracker
        self.reset()

    def reset(self):
        self.previous_respawns = 0
        self.previous_checkpoint = 0

        self.checkpoint_segments = {
            0: self.tracker.start_segment
        }

        self.last_event = None

    def before_update(self, telemetry):
        self.last_event = None

        respawns = telemetry["min_respawns"]
        checkpoint = telemetry["cur_checkpoint"]

        respawned = respawns > self.previous_respawns

        if respawned:
            old_segment = self.tracker.current_segment

            target = self.checkpoint_segments.get(
                checkpoint
            )

            self.last_event = {
                "type": "respawn",
                "count": respawns,
                "checkpoint": checkpoint,
                "old_segment": old_segment,
                "target_segment": target
            }

            if target is not None:
                self.tracker.reset(target)

        self.previous_respawns = respawns

        return self.last_event

    def after_update(self, telemetry, segment):
        checkpoint = telemetry["cur_checkpoint"]

        # Save the segment when a new respawn
        # checkpoint becomes active.
        if checkpoint != self.previous_checkpoint:
            if segment is not None:
                if self.last_event is None:
                    self.checkpoint_segments[
                        checkpoint
                    ] = segment

                    self.previous_checkpoint = checkpoint

                    return {
                        "type": "checkpoint_saved",
                        "checkpoint": checkpoint,
                        "segment": segment
                    }

        return None
