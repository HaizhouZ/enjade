"""Same compiled local kernel on original versus physically reordered inputs."""

from check_compact_cached import main


if __name__ == "__main__":
    main(layout_only=True)
