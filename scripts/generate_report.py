"""Regenerate the canonical V2 report, README, and V2 charts."""

if __package__:
    from .generate_v2_report import main
else:
    from generate_v2_report import main


if __name__ == "__main__":
    main()
