"""Constants describing conservative swept projection bounds."""

from enjade.core.geometry.wide_bvh.spec import (
    SEGMENT_END,
    SEGMENT_RADIUS,
    SEGMENT_START,
    SEGMENT_WIDTH,
)


class SegmentBounds:
    """Extra columns following the analytic swept box in search_delta."""

    start = SEGMENT_START
    end = SEGMENT_END
    radius = SEGMENT_RADIUS
    width = SEGMENT_WIDTH
